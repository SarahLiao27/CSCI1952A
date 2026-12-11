# Eureka: Human-Level Reward Design via Coding Large Language Models (ICLR 2024)

<div align="center">

[[Website]](https://eureka-research.github.io)
[[arXiv]](https://arxiv.org/abs/2310.12931)
[[PDF]](https://eureka-research.github.io/assets/eureka_paper.pdf)

[![Python Version](https://img.shields.io/badge/Python-3.8-blue.svg)](https://github.com/eureka-research/Eureka)
[<img src="https://img.shields.io/badge/Framework-PyTorch-red.svg"/>](https://pytorch.org/)
[![GitHub license](https://img.shields.io/github/license/eureka-research/Eureka)](https://github.com/eureka-research/Eureka/blob/main/LICENSE)
______________________________________________________________________

https://github.com/eureka-research/Eureka/assets/21993118/1abb960d-321a-4de9-b311-113b5fc53d4a



![](images/eureka.png)
</div>

Large Language Models (LLMs) have excelled as high-level semantic planners for sequential decision-making tasks. However, harnessing them to learn complex low-level manipulation tasks, such as dexterous pen spinning, remains an open problem. We bridge this fundamental gap and present Eureka, a **human-level** reward design algorithm powered by LLMs. Eureka exploits the remarkable zero-shot generation, code-writing, and in-context improvement capabilities of state-of-the-art LLMs, such as GPT-4, to perform in-context evolutionary optimization over reward code. The resulting rewards can then be used to acquire complex skills via reinforcement learning. Eureka generates reward functions that outperform expert human-engineered rewards without any task-specific prompting or pre-defined reward templates. In a diverse suite of 29 open-source RL environments that include 10 distinct robot morphologies, Eureka outperforms human expert on **83\%** of the tasks leading to an average normalized improvement of **52\%**. The generality of Eureka also enables a new gradient-free approach to reinforcement learning from human feedback (RLHF), readily incorporating human oversight to improve the quality and the safety of the generated rewards in context. Finally, using Eureka rewards in a curriculum learning setting, we demonstrate for the first time a simulated five-finger Shadow Hand capable of performing pen spinning tricks, adeptly manipulating a pen in circles at human speed. 

# Installation
Eureka requires Python ≥ 3.8. We have tested on Ubuntu 20.04 and 22.04.

1. Create a new conda environment with:
    ```
    conda create -n eureka python=3.8
    conda activate eureka
    ```

2. Install IsaacGym (tested with `Preview Release 4/4`). Follow the [instruction](https://developer.nvidia.com/isaac-gym) to download the package.
```	
tar -xvf IsaacGym_Preview_4_Package.tar.gz
cd isaacgym/python
pip install -e .
(test installation) python examples/joint_monkey.py
```

3. Install Eureka
```
git clone https://github.com/eureka-research/Eureka.git
cd Eureka; pip install -e .
cd isaacgymenvs; pip install -e .
cd ../rl_games; pip install -e .
```

4. Start [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) with vLLM in a separate environment on a compatible Linux GPU host. Keep the server running while Eureka runs.
```bash
pip install vllm
vllm serve Qwen/Qwen3.8-27B --host 127.0.0.1 --max-model-len 32768
```

Eureka connects to `http://127.0.0.1:8000/v1` by default and requires no OpenAI API key. Use `llm_base_url=http://HOST:PORT/v1` if the inference server is reachable at a different address. Use `model=NAME` if the server exposes Qwen under a different model name. The inference server and Isaac Gym each need sufficient GPU memory.

# Getting Started

Navigate to the `eureka` directory and run:
```
python eureka.py env={environment} iteration={num_iterations} sample={num_samples}
```
- `{environment}` is the task to perform. Options are listed in `eureka/cfg/env`.
- `{num_samples}` is the number of reward samples to generate per iteration. Default value is `3`.
- `{num_iterations}` is the number of Eureka iterations to run. Default value is `1`.


Below are some example commands to try out Eureka:
```
python eureka.py env=shadow_hand sample=4 iteration=2
```
```
python eureka.py env=humanoid sample=16 iteration=5
```
Each run will create a timestamp folder in `eureka/outputs` that saves the Eureka log as well as all intermediate reward functions and associated policies.

Other command line parameters can be found in `eureka/cfg/config.yaml`. The list of supported environments can be found in `eureka/cfg/env`.

# Eureka Pen Spinning Demo
We have released Eureka pen spinning policy in `isaacgymenvs/isaacgymenvs/checkpoints`. Try visualizing it with the following command:
```
cd isaacgymenvs/isaacgymenvs
python train.py test=True headless=False force_render=True task=ShadowHandSpin checkpoint=checkpoints/EurekaPenSpinning.pth
```
Note that this script use the default Isaac Gym renderer and not the Omniverse rendering in the paper videos.

# Running Eureka on a New Environment
1. Create a new IsaacGym environment; instructions can be found in [here](isaacgymenvs/docs/framework.md).
2. Verify that standard RL works for your new environment.
```
cd isaacgymenvs/isaacgymenvs
python train.py task=YOUR_NEW_TASK
```
3. Create a new yaml file `your_new_task.yaml` in `eureka/cfg/env`:
```
env_name: your_new_task
task: YOUR_NEW_TASK 
description: ...
```
4. Construct the raw environment code that will serve as context for Eureka as well as the skeleton environment code on which the Eureka reward will be appended to:
```
cd eureka/utils
python prune_env.py your_new_task
```

5. Try out Eureka!
```
python eureka.py env=your_new_task
```

# Acknowledgement
We thank the following open-sourced projects:
- Our environments are from [IsaacGym](https://github.com/NVIDIA-Omniverse/IsaacGymEnvs) and [DexterousHands](https://github.com/PKU-MARL/DexterousHands/).
- Our RL training code is based on [rl_games](https://github.com/Denys88/rl_games).


# License
This codebase is released under [MIT License](LICENSE).

# Citation
If you find our work useful, please consider citing us!

```bibtex
@article{ma2023eureka,
  title   = {Eureka: Human-Level Reward Design via Coding Large Language Models},
  author  = {Yecheng Jason Ma and William Liang and Guanzhi Wang and De-An Huang and Osbert Bastani and Dinesh Jayaraman and Yuke Zhu and Linxi Fan and Anima Anandkumar},
  year    = {2023},
  journal = {arXiv preprint arXiv: Arxiv-2310.12931}
}
```

Disclaimer: This project is strictly for research purposes, and not an official product from NVIDIA.


# Optional human preferences

Preference collection runs locally on Oscar's shared filesystem. The default
`preferences.mode=none` uses task-score selection without recording preference
rollouts or waiting for people. Enable review for `env=humanoid`, `env=shadow_hand_door_close_inward`, or
`env=franka_table_setting` using the same modes below (with the task’s base
Isaac Gym configuration files installed).

Install video encoding support once in the **eureka** Conda environment:

```bash
conda activate eureka
python -m pip install 'imageio[ffmpeg]>=2.19,<3'
```

From the repository root, create Slurm's output directory before submission:

```bash
mkdir -p log-eureka log-VLLM
# Ordinary Eureka
sbatch submit_batch.sh preferences.mode=none

# Review after iteration 1, then use the learned BT model for later iterations
sbatch submit_batch.sh env=humanoid sample=8 iteration=5 max_iterations=1000 \
  max_parallel_training=1 preferences.mode=once

# Review every two iterations; use BT between review rounds when enough labels exist
sbatch submit_batch.sh env=humanoid sample=8 iteration=5 max_iterations=1000 \
  max_parallel_training=1 preferences.mode=every_n preferences.every_n=2

# Review door-closing candidates after every iteration
sbatch submit_batch.sh env=shadow_hand_door_close_inward sample=8 iteration=5 \
  max_iterations=1000 max_parallel_training=1 \
  preferences.mode=every_n preferences.every_n=1

# Use a previously learned preference model without human gates
sbatch submit_batch.sh env=humanoid preferences.mode=bt
```

Other Eureka arguments, including `num_eval=0` to skip final evaluation, can be
passed to `sbatch`. Preference recording is independent of `capture_video`;
keep that training-video option false. The batch script requests two GPUs and
the system RAM specified by `#SBATCH --mem` (override with `sbatch --mem=64G`). Waiting for labels keeps the allocation alive and counts
against its walltime. Choose a walltime sufficient for training and review.

## Comparing base, text-only, and pairwise + text

Use identical task, sample count, iteration count, model, and training budget in
all three runs. The active batch launch defaults to base Eureka and accepts
command-line overrides. For example:

```bash
# Base Eureka: task-score selection and automatic reflection
sbatch --mem=64G submit_batch.sh env=franka_table_setting preferences.mode=none

# Text-only: task-score selection, automatic reflection, and reviewer comments
sbatch --mem=64G submit_batch.sh env=franka_table_setting preferences.mode=text

# Pairwise + text: human selection and comments after every iteration
sbatch --mem=64G submit_batch.sh env=franka_table_setting \
  preferences.mode=every_n preferences.every_n=1
```

In `preferences.mode=text`, Eureka records only the highest task-scoring valid
candidate of each iteration, for every configured rollout seed. Open the same
review interface, choose the **Text** round, watch the seed videos, enter a
reviewer ID and a nonempty behavioral comment, click **Save feedback**, then
**Finish review and resume training**. Comments supplement the automatic training
statistics in the next Qwen prompt; they do not replace them. Up to 1,200 characters
of reviewer comments enter that prompt; full comments remain saved and exported.
The last iteration also collects feedback, although no further generation uses it.

Text mode always requests review each iteration with a valid candidate. It ignores
`every_n`, `max_candidates`, `include_previous_winner`, `use_bt`, and `min_bt_labels`
for selection. It never creates pairwise votes, trains a BT model, or uses existing
BT models. Like base Eureka, the final reward is the highest task-scoring selected
reward across iterations. If all candidates fail, it skips that iteration as base
Eureka does. A playback failure stops at the recoverable boundary rather than
silently choosing a lower-scoring candidate.

Text rounds and comments are stored separately from pairwise labels in the same
SQLite database. Existing datasets migrate automatically. You may use separate
`EUREKA_PREFERENCE_DIR` directories per condition to keep review queues separate;
point the review server at the same directory used by that job. Preserve rollout
features and checkpoints so both conditions can later be scored by one frozen BT
model. Text comments themselves provide no BT training labels.

Text review uses the same boundary checkpoint and `wait_timeout_seconds` behavior.
Resume with `preferences.mode=text`, the original settings, and
`preferences.resume_from=.../preference_checkpoint_iter<N>.json`. Completed reviews
reuse saved comments and participants; pending reviews preserve the selected policy.
Waiting holds the Slurm allocation and consumes walltime.

## Review interface

In a separate **VS Code Remote terminal on Oscar** (the VS Code host is fine),
start the server using the same checkout and shared dataset:

```bash
cd ~/CSCI1952A/eureka
conda activate eureka
python -m preferences.server --data ../preference-data --port 8765
```

Forward port **8765** in VS Code's **Ports** panel and open the forwarded URL.
The server binds only to localhost. Keep this port forwarding private. It is
a collaborator review tool, with reviewer IDs rather than account authentication.
One server per dataset is sufficient; multiple reviewers can use that server.

Enter a consistent reviewer ID, play the two videos, select **A**, **B**, or
**Tie**, optionally write a comment, and click **Save preference**. The same
reviewer can edit a saved label while a round is pending. After every pair has
at least one saved label, click **Finish round and resume training**. This
locks the round. Wait until all intended reviewers have submitted before
finishing. A browser refresh preserves saved labels.

The training log prints the pending round and dataset location. If the interface
is empty, training has not published a comparison round yet. The page polls for
new rounds automatically.

## Recording, selection, and BT

Each enabled iteration records the **top three new valid candidates by task score**,
or fewer if fewer trained successfully. Change this with
`preferences.max_candidates=3`. With `preferences.include_previous_winner=true`
(the default), the previous iteration's selected policy also competes. Its saved
checkpoint and matching clips are reused; recording settings that differ create
new versioned clips. Set this option false to compare only new candidates. Every recorded candidate is replayed from its
saved best checkpoint (or latest checkpoint if no best was saved) using the same
seeds, by default `preferences.seeds=[123,456]`. These are fresh deterministic
evaluation rollouts, one environment at a time, recorded for `preferences.rollout_steps=300` steps (about five seconds at
60 Hz). Policies that fall reset and continue within the same clip.

Recording uses a headless Isaac Gym camera sensor, not a desktop screen grab.
Vulkan and the NVIDIA graphics driver must work on the compute node. Camera
playback defaults to graphics device 0 when the process has a single CUDA-visible
GPU. Do not derive this ordinal from the physical GPU index in
`CUDA_VISIBLE_DEVICES`. GPU/Vulkan enumeration may still require a site-specific
override through `preferences.graphics_device_id`.
Check `preference-data/rollouts/*/playback.log` if recording fails.

Three new candidates and two seeds yield six comparisons in the first round.
Later rounds add the previous winner, giving four candidates and twelve
comparisons. Every candidate pair is compared at each seed, with A/B ordering
alternated and candidate metrics hidden. Humans select the winner by mean
pairwise preference score (win=1, tie=0.5). Each pair has equal weight even if
reviewer counts differ. Ties retain the previous winner when it is among the
highest-scoring candidates, then use stable candidate-ID order. The incumbent
can win repeatedly; all-new-candidate failure retains it without a labeling gate. With only one recorded candidate, the run continues
without a labeling gate and logs task-score selection.

After human review, a regularized **linear Bradley–Terry model** is fitted to
completed labels for the selected task and feature schema in the shared dataset.
Each task has a separate model. For Humanoid, it scores behavior using
18 fixed trajectory-summary features: means and standard deviations of torso
height, root velocities, planar speed, uprightness, angular speed, and action
energy, plus mean episode length as a fraction of the clip and terminations per second. It uses neither candidate
IDs nor task scores as input. Ties are soft targets of 0.5.

Door-closing uses means and standard deviations of handle separation, each
hand’s distance from its handle, door joint angle and speed, action energy, and
hand joint speed, plus the same episode statistics (18 features total). Its
recordings include both door joints, the door root state, palm and handle
positions, 417 observations, and 52 actions. A close, centered camera looks toward the door from behind
both hands with a 60-degree horizontal field of view. Camera versions refresh
clips for new rounds while published reviews retain their original videos. The review question asks about smooth, reliable closing.
Humanoid and door labels can share a data directory; fitting filters them by task
and schema. Use `preferences.data_dir=preference-data/door-close` if you want a
separate review queue as well.

On iterations without human review, BT selects among the new recorded shortlist
and previous winner using one frozen model version
once at least `preferences.min_bt_labels=6` labels exist; otherwise selection
falls back to task score across the same participants. Model versions, task/BT/human scores, incumbent participation, and the winner's
original iteration and candidate ID are saved in `preference_selection_iter*.json`. Comments are saved verbatim and a bounded
excerpt is sent to Qwen as behavioral feedback. Comments are not BT features.

Preference-enabled runs advance the **selected winner from each round**, and
use the latest round's winner for final evaluation. Ordinary runs retain the
highest task-scoring reward across rounds. This avoids comparing raw BT scores
from changing model versions. This implementation ranks candidates; it does not
yet learn a PBRR transition correction. A small preference dataset can overfit.
Use fresh human judgments on held-out rollouts to assess model quality. Fixed-duration Humanoid recordings use feature schema `humanoid-root-v2`,
and door recordings use `shadow-hand-door-close-inward-v1`;
older first-episode clips and labels remain stored but are excluded from the
new BT fit. A resume records new versioned clips instead of reusing old ones.

## Saved data and interrupted reviews

The shared `preference-data/` directory (ignored by Git) contains:

- `preferences.sqlite3`: trajectory IDs, round status, pairings, reviewer IDs,
  choices, comments, and versioned BT parameters.
- `rollouts/<trajectory-id>/rollout.mp4`: the displayed trajectory.
- `transitions.npz`: aligned root states, next root states, observations,
  next observations, policy actions, proxy rewards, dones, seed, and timestep.
  Episode IDs separate resets. Terminal next states are saved before explicit
  reset, so the dataset contains no artificial transition across episode boundaries.
- `rollout.json`, `reward.py`, and `playback.log`: features, seed/horizon,
  source checkpoint, reward source, and recording diagnostics.

The UI's **Export dataset** downloads all database tables as JSON. Keep the
rollout directory with the export to retain its videos and transition arrays.
The shared database should be on a filesystem supporting SQLite/POSIX file
locking. Use one review server and back up the entire dataset directory.

At each preference boundary, Eureka writes
`preference_checkpoint_iter<N>.json` into its timestamped output directory.
If Slurm ends while waiting, the collected labels remain available to the review
server. Finish labeling, then start a replacement job with the same task,
sample count, suffix, preference settings, and total iteration count:

```bash
sbatch submit_batch.sh env=humanoid sample=8 iteration=5 max_iterations=1000 \
  max_parallel_training=1 preferences.mode=once \
  preferences.resume_from=eureka/outputs/eureka/RUN/preference_checkpoint_iter0.json
```

Replace `RUN` with the original timestamp. Keep the original output directory,
checkpoints, and shared dataset. Boundary checkpoints also retain the incumbent's
reward code, checkpoint, original Qwen response, training feedback, and trajectory
IDs. Published review rounds keep their original participants and comparisons on
resume. Legacy checkpoints without incumbent state start carrying the selected
winner after their next completed selection; existing labels and completed rounds
remain intact. Resume reuses completed candidate training and
registered rollouts at that boundary. Complete unregistered artifacts are also
recovered after validating metadata, transition shapes, and video frame counts.
Dedicated recording subprocesses exit after closing output files, avoiding
Isaac Gym native teardown during interpreter shutdown; later iterations proceed normally. This
checkpoint does not resume a PPO process interrupted mid-training.

Checks for the preference data path and selection regressions can be run with:

```bash
PYTHONPATH=eureka python -m unittest discover -s tests -v
```


## Table-setting task v2

The Eureka template and direct Isaac Gym task are identical before reward injection.
The task YAML specifies a floor-mounted base at `[1,0,0]`, a downward-facing open
gripper reset pose, and action scale 2.0. Movable objects start at x=0.35,
closer to the robot while remaining outside the target region. The finger-pad center is used as the
end-effector position. The 47-D policy observation layout remains the same, but its
end-effector position now refers to the pads rather than the wrist link.

The table-specific reward prompt exposes object states, gripper position and
orientation, total finger opening, actions, per-object lift history, and tabletop
height. Qwen can reward approach, grasp, lift, transport, release, and retraction.
The generated reward continues to drive PPO; direct task runs have a sparse
success reward. There is no guarantee that any particular generated reward solves
the manipulation task; validate its component logs and policy rollouts.

A successful episode requires both fork and cup to have been lifted at least 3 cm
clear of the tabletop, then placed within the target region. Their collision bounds
must be supported within 8 mm of the tabletop and wholly inside the table's XY
footprint. Both must be upright and slow, with conservative non-overlapping XY
bounds and minimum planar center distances. The finger-pad center must withdraw
at least 6 cm from both collision-bound centers. All final-placement requirements
must hold for 60 consecutive steps (about one second). Objects falling more than
15 cm below the tabletop end the episode as failures. No preferred left/right
arrangement is built into the task score.

Support is checked geometrically, not with a contact-force sensor. Fork geometry
uses a conservative bounding box; cup geometry uses a cylinder. Bounding-footprint
separation is conservative and may reject close arrangements that would be physically
non-overlapping. `supportHeightTolerance`, `requireLift`, `liftHeight`,
`releaseDistance`, `successHoldSteps`, and `successWindow` are configurable in the
base task YAML. Use identical settings in all experimental conditions.

`episode_success_rate` measures successful episodes among the last 1,000 completed
episodes (or all completed episodes before that many exist), including timeouts and
falls as failures. It is preserved across episode resets. Eureka selects using the
latest logged episode rate, rather than its historical peak. Per-condition metrics
`placement_on_table`, `placement_inside`, `placement_upright`, `placement_settled`,
`placement_separated`, `placement_released`, and `placement_lifted` help diagnose
failures. This rolling training statistic is not a separate held-out policy evaluation.

Start fresh table-setting runs after this update. Old table-setting boundary
checkpoints are rejected because their physics, reward interface and metric differ.
Old policy checkpoints are also not valid comparison baselines for this setup.
The rollout schema is now `franka-table-setting-manipulation-v2`; existing old labels
and models remain stored but are excluded from the new table BT fit. Humanoid and
door schemas are unchanged. The two table-setting base YAML files are explicitly allowed by `.gitignore`
so they can be committed; Qwen-suffixed copies remain ignored and are generated
at runtime.


### Qwen request timeout

`llm_timeout_seconds=1200` controls the HTTP read timeout for each candidate request.
Slow local generation can exceed the old five-minute limit, especially with
`llm_max_tokens=4096`. It is independent of `max_iterations` and applies separately
to each of the sequential candidate requests. On a timeout, inspect
`log-VLLM/vllm-<job-id>.log` to distinguish slow generation from a crashed/stalled
server. Increase the timeout only when the engine is still progressing. For smoke
runs, `llm_max_tokens=2048 llm_timeout_seconds=1200` gives code more time without
requesting an unnecessarily long completion. The batch server defaults to an
8,192-token context, configurable with `QWEN_MAX_MODEL_LEN`; prompt and completion
must fit together. Reflection prompts can be longer than initial prompts.


### Door reward input names

Door closing and table setting have separate reward-interface prompts. Door root
orientation/velocity attributes are `object_rot`, `object_linvel`, and
`object_angvel`; the table-style names `object_quat`, `object_lin_vel`, and
`object_ang_vel` do not exist on the door task. The door prompt recommends panel
joint angles, handle/palm/fingertip positions, and actions. Generated argument
names are checked against the environment source before training is launched.
If older runs failed with `AttributeError: object_quat`, regenerate candidates
with the corrected prompts; raising output limits or training epochs cannot fix
that interface mismatch. Local regression checks remain ignored by Git.


### Shared rules and task-specific reward inputs

Every task's system prompt is built by `utils/prompt_utils.py` in the same order:
role (`initial_system.txt`), mandatory TorchScript rules (`torchscript_rules.txt`),
output rules (`code_output_tip.txt`), then its reward-input specification.
Door closing uses `door_close_reward_signature.txt`; table setting uses
`table_setting_reward_signature.txt`; other tasks use the generic
`reward_signature.txt`, which asks for exact attributes from their environment.
Task-specific files describe input names, shapes, units, and meanings. They do
not replace the shared rules or define their own output format. Adding another
task input file cannot bypass the common sections. All tasks return one complete
Python code block, with analysis kept silent. Reflection feedback follows that
same format. On resume, the system message is rebuilt from current files while
saved reward/reflection history and completed human reviews are retained.


## Retrospective BT comparison plots on Oscar

The manifest `eureka/cfg/bt_comparison.json` identifies the seven historical run
folders, the two door pairwise sessions, rollout seeds 123/456, and 300-step clips.
It freezes final model 5 from `preference-data-humanoid-pair` for Humanoid and final
model 6 from `preference-data-door-2` for door closing. Both models have 54 labels.
The same model rescoring is applied to all methods and iterations within its task.
Stored online BT scores are not used and no model is refitted.

From the repository root on Oscar:

```bash
mkdir -p log-eureka
sbatch submit_bt_comparison.sh
```

This job uses one GPU, four CPUs, and 48 GB RAM for checkpoint playback only.
It does not launch Qwen or train policies. Existing saved preference/text features
are reused; selected baseline checkpoints are replayed for the same two seeds.
The saved policy configurations and generated environment source are restored in
an isolated package under the output folder, so existing training task files and
preference databases are not overwritten. Original databases are opened read-only.
The path resolver handles renamed timestamp folders and copied account prefixes.

Outputs under `bt-comparison/`:

- `humanoid_bt_scores.png` and `.pdf`
- `door_closing_bt_scores.png` and `.pdf`
- `iteration_scores.csv`, `rollout_scores.csv`, frozen model JSON files, and the manifest
- `replays/` with new baseline clips, numeric transitions, and playback logs

The line is the mean score over seeds; shading is the seed range, not a confidence
interval over independent training runs. These are selected-policy scores at each
iteration, rather than the highest BT score among all candidates. The door pairwise
resume boundary at iteration 4 is deduplicated, and its retained original winner
appears at each iteration. Humanoid text-only iterations 2 and 3 failed to produce
valid policies, so they are shown as gaps rather than zero or imputed scores.
BT scales differ between task models, so compare methods within each figure.
The evaluator was learned from the pairwise run's own labels; this is retrospective
model assessment, not held-out evidence of human preference.

To inspect data readiness without a GPU, activate the eureka environment, change
into `eureka/`, and run `python -m preferences.compare_runs --audit`. To rerun just
plotting after playback has finished, run the module without `--replay-missing`.
Use `--output` for a new destination or `--manifest` for another run grouping.
Missing baseline features cause an actionable error instead of an incomplete graph.
Completed playback is cached, so rerunning a failed job reuses valid artifacts.
No test files are tracked in Git.
