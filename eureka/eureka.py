import hydra
from omegaconf import OmegaConf
import numpy as np 
import json
import logging 
import matplotlib.pyplot as plt
import os
import re
import subprocess
from pathlib import Path
import shutil
import sys

from preferences.metrics import read_metrics
from preferences.tasks import profile as preference_profile
from preferences.workflow import select as preference_select
from utils.local_llm import generate_rewards
from utils.misc import * 
from utils.file_utils import find_files_with_substring, load_tensorboard_logs
from utils.create_task import create_task
from utils.extract_task_code import *

EUREKA_ROOT_DIR = os.getcwd()
ISAAC_ROOT_DIR = f"{EUREKA_ROOT_DIR}/../isaacgymenvs/isaacgymenvs"

@hydra.main(config_path="cfg", config_name="config", version_base="1.1")
def main(cfg):
    if cfg.max_parallel_training < 1:
        raise ValueError("max_parallel_training must be at least 1")

    preferences = cfg.preferences
    if preferences.mode not in ("none", "text", "once", "every_n", "bt"):
        raise ValueError("preferences.mode must be none, text, once, every_n, or bt")
    if preferences.mode != "none":
        preference_profile(cfg.env.task)
        if (not preferences.seeds or (preferences.mode != "text" and
                (preferences.every_n < 1 or preferences.max_candidates < 2))):
            raise ValueError("Use every_n >= 1, max_candidates >= 2, and at least one rollout seed")
        if len(set(preferences.seeds)) != len(preferences.seeds) or preferences.rollout_steps < 1:
            raise ValueError("Rollout seeds must be unique and rollout_steps must be positive")
        data_dir = Path(preferences.data_dir).expanduser()
        if not data_dir.is_absolute():
            data_dir = Path(EUREKA_ROOT_DIR).parent / data_dir
        preferences.data_dir = str(data_dir.resolve())

    workspace_dir = Path.cwd()
    logging.info(f"Workspace: {workspace_dir}")
    logging.info(f"Project Root: {EUREKA_ROOT_DIR}")

    task = cfg.env.task
    task_description = cfg.env.description
    suffix = cfg.suffix
    model = cfg.model
    logging.info(f"Using LLM: {model}")
    logging.info("Task: " + task)
    logging.info("Task description: " + task_description)

    env_name = cfg.env.env_name.lower()
    env_parent = next((folder for folder in ("isaac", "bidex", "dexterity")
                       if Path(EUREKA_ROOT_DIR, "envs", folder, f"{env_name}.py").is_file()), None)
    if env_parent is None:
        raise FileNotFoundError(f"No environment source found for {env_name}")
    task_file = f'{EUREKA_ROOT_DIR}/envs/{env_parent}/{env_name}.py'
    task_obs_file = f'{EUREKA_ROOT_DIR}/envs/{env_parent}/{env_name}_obs.py'
    shutil.copy(task_obs_file, f"env_init_obs.py")
    task_code_string  = file_to_string(task_file)
    task_obs_code_string  = file_to_string(task_obs_file)
    output_file = f"{ISAAC_ROOT_DIR}/tasks/{env_name}{suffix.lower()}.py"

    # Loading all text prompts
    prompt_dir = f'{EUREKA_ROOT_DIR}/utils/prompts'
    initial_system = file_to_string(f'{prompt_dir}/initial_system.txt')
    code_output_tip = file_to_string(f'{prompt_dir}/code_output_tip.txt')
    code_feedback = file_to_string(f'{prompt_dir}/code_feedback.txt')
    initial_user = file_to_string(f'{prompt_dir}/initial_user.txt')
    signature_file = 'table_setting_reward_signature.txt' if task == 'FrankaTableSetting' else 'reward_signature.txt'
    reward_signature = file_to_string(f'{prompt_dir}/{signature_file}')
    policy_feedback = file_to_string(f'{prompt_dir}/policy_feedback.txt')
    execution_error_feedback = file_to_string(f'{prompt_dir}/execution_error_feedback.txt')

    initial_system = initial_system.format(task_reward_signature_string=reward_signature) + code_output_tip
    initial_user = initial_user.format(task_obs_code_string=task_obs_code_string, task_description=task_description)
    messages = [{"role": "system", "content": initial_system}, {"role": "user", "content": initial_user}]

    task_code_string = task_code_string.replace(task, task+suffix)
    # Create Task YAML files
    create_task(ISAAC_ROOT_DIR, cfg.env.task, cfg.env.env_name, suffix)

    DUMMY_FAILURE = -10000.
    max_successes = []
    max_successes_reward_correlation = []
    execute_rates = []
    best_code_paths = []
    max_success_overall = DUMMY_FAILURE
    max_success_reward_correlation_overall = DUMMY_FAILURE
    max_reward_code_path = None 
    
    incumbent = None
    resume = None
    start_iteration = 0
    preference_run_id = workspace_dir.name
    if preferences.resume_from and preferences.mode == "none":
        raise ValueError("Resume requires an enabled preference mode")
    if preferences.resume_from:
        resume_path = Path(preferences.resume_from).expanduser()
        if not resume_path.is_absolute():
            resume_path = Path(EUREKA_ROOT_DIR).parent / resume_path
        resume = json.loads(resume_path.read_text())
        if task == "FrankaTableSetting" and resume.get("task_version") != preference_profile(task)["schema"]:
            raise ValueError("Table-setting task version changed. Start a new run; old boundary checkpoints use different physics and metrics.")
        if resume["task"] != task or resume["suffix"] != suffix or resume["sample"] != cfg.sample:
            raise ValueError("Resume requires the same task, suffix, and sample count")
        saved_settings = dict(resume["preference_settings"])
        saved_settings.setdefault("include_previous_winner", True)
        if saved_settings != {
            key: value for key, value in OmegaConf.to_container(preferences).items()
            if key not in ("resume_from", "wait_timeout_seconds", "graphics_device_id")
        }:
            raise ValueError("Resume requires the same preference settings")
        start_iteration = resume["iteration"]
        preference_run_id = resume["run_id"]
        incumbent = resume.get("incumbent")
        messages = resume["messages"]
        max_successes = resume["max_successes"]
        execute_rates = resume["execute_rates"]
        max_successes_reward_correlation = resume["correlations"]
        best_code_paths = resume["best_code_paths"]
        max_success_overall = resume["best_score"]
        max_success_reward_correlation_overall = resume["best_correlation"]
        max_reward_code_path = resume["best_path"]
        logging.info("Resuming completed candidate training from %s", resume_path)
        if cfg.iteration <= start_iteration:
            raise ValueError("iteration must include the paused round")

    # Eureka generation loop
    for iter in range(start_iteration, cfg.iteration):
        if resume is not None and iter == start_iteration:
            candidates = resume["candidates"]
            responses = resume["responses"]
        else:
            # Get Eureka response
            logging.info(f"Iteration {iter}: Generating {cfg.sample} samples with {model}")
            responses, usage = generate_rewards(
                cfg.llm_base_url, model, messages, cfg.temperature, cfg.sample, cfg.llm_max_tokens,
                cfg.llm_timeout_seconds
            )

            if cfg.sample == 1:
                logging.info(f"Iteration {iter}: LLM Output:\n%s", responses[0]["message"]["content"])

            logging.info(
                "Iteration %s: Prompt Tokens: %s, Completion Tokens: %s, Total Tokens: %s",
                iter, usage["prompt_tokens"], usage["completion_tokens"], usage["total_tokens"],
            )

            response_ids = []
            rl_runs = []
            for response_id in range(cfg.sample):
                if len(rl_runs) >= cfg.max_parallel_training:
                    rl_runs[-cfg.max_parallel_training].wait()

                response_cur = responses[response_id]["message"]["content"]
                logging.info(f"Iteration {iter}: Processing Code Run {response_id}")

                # # Regex patterns to extract python code enclosed in LLM response
                # patterns = [
                #     r'```python(.*?)```',
                #     r'```(.*?)```',
                #     r'"""(.*?)"""',
                #     r'""(.*?)""',
                #     r'"(.*?)"',
                # ]
                # for pattern in patterns:
                #     code_string = re.search(pattern, response_cur, re.DOTALL)
                #     if code_string is not None:
                #         code_string = code_string.group(1).strip()
                #         break
                # code_string = response_cur if not code_string else code_string

                # # Remove unnecessary imports
                # lines = code_string.split("\n")
                # for i, line in enumerate(lines):
                #     if line.strip().startswith("def "):
                #         code_string = "\n".join(lines[i:])
                
                # Extract Python code from the LLM response.
                fenced_match = re.search(
                    r"```(?:python)?[ \t]*\n?(.*?)(?:```|$)",
                    response_cur,
                    re.DOTALL | re.IGNORECASE,
                )

                if fenced_match:
                    code_string = fenced_match.group(1).strip()
                else:
                    logging.warning("Could not find Python code in LLM response.")
                    continue

                # Remove unnecessary imports.
                lines = code_string.split("\n")
                for i, line in enumerate(lines):
                    if line.strip().startswith("def "):
                        code_string = "\n".join(lines[i:])
                        break
                
                with open(f"env_iter{iter}_response{response_id}_raw.txt", "w") as f:
                    f.write(response_cur)

                with open(f"env_iter{iter}_response{response_id}_extracted.py", "w") as f:
                    f.write(code_string)
                    
                # Add the Eureka Reward Signature to the environment code
                # try:
                #     gpt_reward_signature, input_lst = get_function_signature(code_string)
                # except Exception as e:
                #     logging.info(f"Iteration {iter}: Code Run {response_id} cannot parse function signature!")
                #     continue
                try:
                    gpt_reward_signature, input_lst = get_function_signature(code_string)
                except Exception as e:
                    logging.exception(
                        "Iteration %s: Code Run %s failed to parse function signature: %s: %s",
                        iter, response_id, type(e).__name__, e
                    )
                    continue

                response_ids.append(response_id)
                reward_signature = [
                    f"self.rew_buf[:], self.rew_dict = {gpt_reward_signature}",
                    f"self.extras['gpt_reward'] = self.rew_buf.mean()",
                    f"for rew_state in self.rew_dict: self.extras[rew_state] = self.rew_dict[rew_state].mean()",
                ]
                if task == "FrankaTableSetting":
                    reward_signature.insert(0, "self.eureka_reward = True")
                indent = " " * 8
                reward_signature = "\n".join([indent + line for line in reward_signature])
                if "def compute_reward(self)" in task_code_string:
                    task_code_string_iter = task_code_string.replace("def compute_reward(self):", "def compute_reward(self):\n" + reward_signature)
                elif "def compute_reward(self, actions)" in task_code_string:
                    task_code_string_iter = task_code_string.replace("def compute_reward(self, actions):", "def compute_reward(self, actions):\n" + reward_signature)
                else:
                    raise NotImplementedError

                # Save the new environment code when the output contains valid code string!
                with open(output_file, 'w') as file:
                    file.writelines(task_code_string_iter + '\n')
                    file.writelines("from typing import Tuple, Dict" + '\n')
                    file.writelines("import math" + '\n')
                    file.writelines("import torch" + '\n')
                    file.writelines("from torch import Tensor" + '\n')
                    if "@torch.jit.script" not in code_string:
                        code_string = "@torch.jit.script\n" + code_string
                    file.writelines(code_string + '\n')

                with open(f"env_iter{iter}_response{response_id}_rewardonly.py", 'w') as file:
                    file.writelines(code_string + '\n')

                # Copy the generated environment code to hydra output directory for bookkeeping
                shutil.copy(output_file, f"env_iter{iter}_response{response_id}.py")

                # Find the freest GPU to run GPU-accelerated RL
                set_freest_gpu()
            
                # Execute the python file with flags
                rl_filepath = f"env_iter{iter}_response{response_id}.txt"
                with open(rl_filepath, 'w') as f:
                    process = subprocess.Popen([sys.executable, '-u', f'{ISAAC_ROOT_DIR}/train.py',
                                                'hydra/output=subprocess',
                                                f'task={task}{suffix}', f'wandb_activate={cfg.use_wandb}',
                                                f'wandb_entity={cfg.wandb_username}', f'wandb_project={cfg.wandb_project}',
                                                f'headless={not cfg.capture_video}', f'capture_video={cfg.capture_video}', 'force_render=False',
                                                f'max_iterations={cfg.max_iterations}'],
                                                stdout=f, stderr=f)
                block_until_training(rl_filepath, process=process, log_status=True, iter_num=iter, response_id=response_id)
                rl_runs.append(process)
        
            # Keep original response IDs after parse failures and reject incomplete training.
            candidates = []
            for response_id, rl_run in zip(response_ids, rl_runs):
                rl_run.communicate()
                log_path = f"env_iter{iter}_response{response_id}.txt"
                try:
                    metrics, score, correlation = read_metrics(log_path, rl_run.returncode)
                except (ValueError, OSError, KeyError) as exc:
                    logging.warning("Iteration %s candidate %s rejected: %s", iter, response_id, exc)
                    continue
                epoch_freq = max(len(metrics.get("gt_reward", [])) // 5, 1)
                content = policy_feedback.format(epoch_freq=epoch_freq)
                for metric, values in metrics.items():
                    if "/" in metric or metric in ("gt_reward", "gpt_reward"):
                        continue
                    name = "task_score" if metric == "consecutive_successes" else metric
                    sampled = [f"{value:.2f}" for value in values[::epoch_freq][:5]]
                    content += (f"{name}: {sampled}, Max: {np.max(values):.2f}, "
                                f"Mean: {np.mean(values):.2f}, Min: {np.min(values):.2f} \n")
                content += code_feedback + code_output_tip
                candidates.append({
                    "response_id": response_id, "score": score, "correlation": correlation,
                    "content": content, "log_path": str(Path(log_path).resolve()),
                    "code_path": str(Path(f"env_iter{iter}_response{response_id}.py").resolve()),
                })

        # Old boundary checkpoints carry current response IDs but no incumbent.
        for candidate in candidates:
            candidate.setdefault("response_text", responses[candidate["response_id"]]["message"]["content"])
            candidate.setdefault("iteration", iter + 1)
            candidate.setdefault("run_id", preference_run_id)

        retain_incumbent = (preferences.mode not in ("none", "text") and
                            preferences.include_previous_winner and incumbent is not None)
        if not candidates and not retain_incumbent:
            execute_rates.append(0.)
            max_successes.append(DUMMY_FAILURE)
            max_successes_reward_correlation.append(DUMMY_FAILURE)
            best_code_paths.append(None)
            logging.info("All candidates failed. Inspect env_iter%s_response*.txt.", iter)
            continue

        if preferences.mode != "none":
            state = {
                "task_version": preference_profile(task)["schema"],
                "task": task, "suffix": suffix, "sample": cfg.sample, "iteration": iter,
                "run_id": preference_run_id, "messages": messages, "candidates": candidates,
                "responses": responses, "incumbent": incumbent, "max_successes": max_successes,
                "execute_rates": execute_rates, "correlations": max_successes_reward_correlation,
                "best_code_paths": best_code_paths, "best_score": max_success_overall,
                "best_correlation": max_success_reward_correlation_overall, "best_path": max_reward_code_path,
                "preference_settings": {key: value for key, value in OmegaConf.to_container(preferences).items()
                                        if key not in ("resume_from", "wait_timeout_seconds", "graphics_device_id")},
            }
            pending = workspace_dir / f"preference_checkpoint_iter{iter}.json"
            temporary = pending.with_suffix(".tmp")
            temporary.write_text(json.dumps(state, indent=2))
            temporary.replace(pending)
            logging.info("Preference boundary checkpoint: %s", pending)

        preference_feedback = ""
        if preferences.mode != "none":
            winner, preference_feedback = preference_select(
                preferences, iter, candidates, output_file, ISAAC_ROOT_DIR,
                task, suffix, preference_run_id, incumbent=incumbent,
            )
            incumbent = winner if preferences.mode != "text" else None
        else:
            winner = max(candidates, key=lambda candidate: candidate["score"])
        best_sample_idx = winner["response_id"]
        best_content = winner["content"] + "\n" + preference_feedback
        max_success = winner["score"]
        max_success_reward_correlation = winner["correlation"]
        execute_rate = len(candidates) / cfg.sample

        # Preference scores from changing models are not comparable across rounds.
        # Pairwise modes use the latest winner; base/text retain the best task score.
        if preferences.mode not in ("none", "text") or max_success > max_success_overall:
            max_success_overall = max_success
            max_success_reward_correlation_overall = max_success_reward_correlation
            max_reward_code_path = winner["code_path"]

        execute_rates.append(execute_rate)
        max_successes.append(max_success)
        max_successes_reward_correlation.append(max_success_reward_correlation)
        best_code_paths.append(winner["code_path"])

        logging.info(f"Iteration {iter}: Max Success: {max_success}, Execute Rate: {execute_rate}, Max Success Reward Correlation: {max_success_reward_correlation}")
        logging.info("Iteration %s: Selected generation %s from iteration %s",
                     iter, best_sample_idx, winner["iteration"])
        logging.info(f"Iteration {iter}: LLM Output Content:\n" +  winner["response_text"] + "\n")
        logging.info(f"Iteration {iter}: User Content:\n" + best_content + "\n")
            
        # Plot the success rate
        fig, axs = plt.subplots(2, figsize=(6, 6))
        fig.suptitle(f'{cfg.env.task}')

        x_axis = np.arange(len(max_successes))

        axs[0].plot(x_axis, np.array(max_successes))
        axs[0].set_title("Max Success")
        axs[0].set_xlabel("Iteration")

        axs[1].plot(x_axis, np.array(execute_rates))
        axs[1].set_title("Execute Rate")
        axs[1].set_xlabel("Iteration")

        fig.tight_layout(pad=3.0)
        plt.savefig('summary.png')
        plt.close(fig)
        np.savez('summary.npz', max_successes=max_successes, execute_rates=execute_rates, best_code_paths=best_code_paths, max_successes_reward_correlation=max_successes_reward_correlation)

        if len(messages) == 2:
            messages += [{"role": "assistant", "content": winner["response_text"]}]
            messages += [{"role": "user", "content": best_content}]
        else:
            assert len(messages) == 4
            messages[-2] = {"role": "assistant", "content": winner["response_text"]}
            messages[-1] = {"role": "user", "content": best_content}

        # Save dictionary as JSON file
        with open('messages.json', 'w') as file:
            json.dump(messages, file, indent=4)
    
    # Evaluate the best reward code many times
    if max_reward_code_path is None: 
        logging.info("All iterations of code generation failed, aborting...")
        logging.info("Please double check the output env_iter*_response*.txt files for repeating errors!")
        exit()
    logging.info(f"Task: {task}, Max Training Success {max_success_overall}, Correlation {max_success_reward_correlation_overall}, Best Reward Code Path: {max_reward_code_path}")
    if cfg.num_eval == 0:
        shutil.copy(max_reward_code_path, output_file)
        logging.info("Final evaluation skipped (num_eval=0).")
        return
    logging.info(f"Evaluating best reward code {cfg.num_eval} times")
    shutil.copy(max_reward_code_path, output_file)
    
    eval_runs = []
    for i in range(cfg.num_eval):
        if len(eval_runs) >= cfg.max_parallel_training:
            eval_runs[-cfg.max_parallel_training].wait()

        set_freest_gpu()
        
        # Execute the python file with flags
        rl_filepath = f"reward_code_eval{i}.txt"
        with open(rl_filepath, 'w') as f:
            process = subprocess.Popen([sys.executable, '-u', f'{ISAAC_ROOT_DIR}/train.py',
                                        'hydra/output=subprocess',
                                        f'task={task}{suffix}', f'wandb_activate={cfg.use_wandb}',
                                        f'wandb_entity={cfg.wandb_username}', f'wandb_project={cfg.wandb_project}',
                                        f'headless={not cfg.capture_video}', f'capture_video={cfg.capture_video}', 'force_render=False', f'seed={i}',
                                        ],
                                        stdout=f, stderr=f)

        block_until_training(rl_filepath, process=process)
        eval_runs.append(process)

    reward_code_final_successes = []
    reward_code_correlations_final = []
    for i, rl_run in enumerate(eval_runs):
        rl_run.communicate()
        rl_filepath = f"reward_code_eval{i}.txt"
        with open(rl_filepath, 'r') as f:
            stdout_str = f.read() 
        try:
            _, max_success, correlation = read_metrics(rl_filepath, rl_run.returncode)
        except (ValueError, OSError, KeyError) as exc:
            logging.warning("Final evaluation %s rejected: %s", i, exc)
            continue
        reward_code_final_successes.append(max_success)
        reward_code_correlations_final.append(correlation)

    logging.info(f"Final Success Mean: {np.mean(reward_code_final_successes)}, Std: {np.std(reward_code_final_successes)}, Raw: {reward_code_final_successes}")
    logging.info(f"Final Correlation Mean: {np.mean(reward_code_correlations_final)}, Std: {np.std(reward_code_correlations_final)}, Raw: {reward_code_correlations_final}")
    np.savez('final_eval.npz', reward_code_final_successes=reward_code_final_successes, reward_code_correlations_final=reward_code_correlations_final)


if __name__ == "__main__":
    main()