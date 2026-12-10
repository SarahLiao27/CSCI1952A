import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from preferences import bt
from preferences.store import Store
from preferences.workflow import human_round, select
from preferences.metrics import read_metrics
from preferences.artifacts import load_rollout
from preferences.tasks import profile
from utils.misc import block_until_training


class PreferenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = Store(self.temp.name)
        for name, value in (("slow", 0), ("fast", 1)):
            self.store.register_trajectory({
                "id": name, "candidate": name, "task": "Humanoid",
                "video": name + ".mp4", "transitions": name + ".npz",
                "features": [value] * 18, "metadata": {"schema": "humanoid-root-v2"},
            })
        self.store.create_round("r1", "Humanoid", 1, [("slow", "fast")])
        with self.store.connect() as db:
            self.pair = db.execute("SELECT id FROM pairs").fetchone()["id"]

    def test_vote_upsert_comments_tie_and_close(self):
        with self.assertRaises(ValueError):
            self.store.finish_round("r1")
        self.store.vote(self.pair, "reviewer", "tie", "Both are acceptable")
        self.store.vote(self.pair, "reviewer", "b", "B stays upright")
        with self.store.connect() as db:
            votes = db.execute("SELECT * FROM votes").fetchall()
        self.assertEqual(len(votes), 1)
        self.assertEqual(votes[0]["comment"], "B stays upright")
        self.assertEqual(self.store.finish_round("r1"), "fast")
        with self.assertRaises(ValueError):
            self.store.vote(self.pair, "late", "a", "")
        self.assertEqual(self.store.trajectory("fast")["features"], [1] * 18)

    def test_bt_generalizes_to_new_features_and_versions(self):
        self.store.vote(self.pair, "reviewer", "b", "")
        self.store.finish_round("r1")
        first = bt.fit(self.store, "Humanoid")
        version, model = self.store.latest_model("Humanoid")
        self.assertEqual(first, version)
        self.assertGreater(bt.score(model, [0.9] * 18), bt.score(model, [0.1] * 18))
        self.assertGreater(bt.fit(self.store, "Humanoid"), first)
        self.assertEqual(self.store.latest_model("Ant"), (None, None))

    def test_tie_has_no_directional_bt_signal(self):
        self.store.vote(self.pair, "r", "tie", "")
        self.store.finish_round("r1")
        bt.fit(self.store, "Humanoid")
        self.assertTrue(np.allclose(self.store.latest_model("Humanoid")[1]["weights"], 0))

    def test_schedule(self):
        config = SimpleNamespace(mode="once", every_n=2)
        self.assertTrue(human_round(config, 0))
        self.assertFalse(human_round(config, 1))
        config.mode = "every_n"
        self.assertFalse(human_round(config, 0))
        self.assertTrue(human_round(config, 1))
        config.mode = "none"
        self.assertFalse(human_round(config, 1))

    def test_incomplete_metrics_and_missing_gt_do_not_crash(self):
        log = Path(self.temp.name) / "train.txt"
        log.write_text("Tensorboard Directory: /events\n")
        with self.assertRaises(ValueError):
            read_metrics(log, -9)
        with patch("preferences.metrics.load_tensorboard_logs", return_value={"gt_reward": []}):
            with self.assertRaises(ValueError):
                read_metrics(log, 0)
        with patch("preferences.metrics.load_tensorboard_logs",
                   return_value={"consecutive_successes": [1, 2], "gpt_reward": [4, 4]}):
            _, score, corr = read_metrics(log, 0)
        self.assertEqual(score, 2)
        self.assertEqual(corr, 0)

    def test_startup_wait_stops_when_child_dies_without_traceback(self):
        log = Path(self.temp.name) / "killed.txt"
        log.write_text("native allocation failed")
        block_until_training(str(log), process=SimpleNamespace(poll=lambda: -9))

    def _main_fixture(self):
        import ast
        import logging
        import os
        import shutil
        import sys
        from utils.extract_task_code import get_function_signature

        source = Path("eureka/eureka.py").read_text()
        main = next(node for node in ast.parse(source).body
                    if isinstance(node, ast.FunctionDef) and node.name == "main")
        main.decorator_list = []
        root = Path(self.temp.name)
        project = root / "eureka"
        environment = project / "envs/isaac"
        environment.mkdir(parents=True)
        (environment / "humanoid.py").write_text("class Humanoid:\n    def compute_reward(self):\n        pass\n")
        (environment / "humanoid_obs.py").write_text("# observations")
        prompts = project / "utils/prompts"
        prompts.mkdir(parents=True)
        for name in ("initial_system", "code_output_tip", "code_feedback", "initial_user",
                     "reward_signature", "policy_feedback", "execution_error_feedback"):
            (prompts / (name + ".txt")).write_text("")
        isaac = root / "isaac"
        (isaac / "tasks").mkdir(parents=True)
        responses = [{"message": {"content": text}} for text in (
            "invalid", "```python\ndef compute_reward(x): return x\n```",
            "```python\ndef compute_reward(x): return x * 2\n```")]
        process = Mock(returncode=0)
        plot = Mock()
        plot.subplots.return_value = (Mock(), [Mock(), Mock()])
        def metrics(path, returncode):
            return {"consecutive_successes": np.array([1.0])}, (
                2.0 if "response2" in path else 1.0), 0.0

        namespace = {
            "Path": Path, "os": os, "sys": sys, "shutil": shutil, "json": json,
            "np": np, "logging": logging, "re": __import__("re"), "plt": plot,
            "subprocess": SimpleNamespace(Popen=Mock(return_value=process)),
            "EUREKA_ROOT_DIR": str(project), "ISAAC_ROOT_DIR": str(isaac),
            "file_to_string": lambda path: Path(path).read_text(),
            "create_task": Mock(), "set_freest_gpu": Mock(), "block_until_training": Mock(),
            "get_function_signature": get_function_signature, "read_metrics": metrics,
            "preference_profile": profile,
            "generate_rewards": lambda *args: (responses, dict.fromkeys(
                ("prompt_tokens", "completion_tokens", "total_tokens"), 1)),
        }
        exec(compile(ast.Module(body=[main], type_ignores=[]), "<main regression>", "exec"), namespace)
        cfg = SimpleNamespace(
            max_parallel_training=1, preferences=SimpleNamespace(mode="none", resume_from=None),
            env=SimpleNamespace(task="Humanoid", env_name="humanoid", description="run"),
            suffix="Qwen", model="test", sample=3, iteration=1, temperature=0.7,
            llm_base_url="http://local", llm_max_tokens=100, max_iterations=5, capture_video=False,
            use_wandb=False, wandb_username="", wandb_project="", num_eval=0,
        )
        workspace = root / "run"
        workspace.mkdir()
        return namespace, cfg, workspace, isaac, responses

    def test_text_main_keeps_task_selection_and_injects_comments(self):
        import os
        namespace, cfg, workspace, isaac, responses = self._main_fixture()
        cfg.preferences = SimpleNamespace(mode="text", resume_from=None, data_dir=self.temp.name,
            seeds=[123], rollout_steps=300, include_previous_winner=True)
        cfg.iteration = 2
        namespace["OmegaConf"] = SimpleNamespace(to_container=lambda config: vars(config))
        def selection(config, iteration, candidates, *args, **kwargs):
            self.assertIsNone(kwargs["incumbent"])
            winner = dict(max(candidates, key=lambda candidate: candidate["score"]))
            return winner, "Human textual feedback: Keep the hands low."
        namespace["preference_select"] = Mock(side_effect=selection)
        def metrics(path, returncode):
            score = 5.0 if "iter0_response2" in path else 1.0
            return {"consecutive_successes": np.array([score])}, score, 0.0
        namespace["read_metrics"] = metrics
        previous = Path.cwd()
        os.chdir(workspace)
        try:
            namespace["main"](cfg)
            self.assertEqual(namespace["preference_select"].call_count, 2)
            messages = json.loads(Path("messages.json").read_text())
            self.assertIn("Keep the hands low.", messages[-1]["content"])
            self.assertEqual((isaac / "tasks/humanoidqwen.py").read_text(),
                             Path("env_iter0_response2.py").read_text())
            self.assertTrue(Path("preference_checkpoint_iter1.json").exists())
        finally:
            os.chdir(previous)

    def test_table_reward_injection_and_old_resume_version_guard(self):
        import os
        namespace, cfg, workspace, isaac, responses = self._main_fixture()
        project = Path(namespace["EUREKA_ROOT_DIR"])
        (project / "envs/isaac/franka_table_setting.py").write_text(
            "class FrankaTableSetting:\n    def compute_reward(self, actions):\n        pass\n")
        (project / "envs/isaac/franka_table_setting_obs.py").write_text("# table observation")
        (project / "utils/prompts/table_setting_reward_signature.txt").write_text("# task-specific inputs")
        cfg.env = SimpleNamespace(task="FrankaTableSetting", env_name="franka_table_setting", description="set table")
        previous = Path.cwd()
        os.chdir(workspace)
        try:
            namespace["main"](cfg)
            emitted = (isaac / "tasks/franka_table_settingqwen.py").read_text()
            self.assertIn("self.eureka_reward = True", emitted)
            cfg.preferences = SimpleNamespace(mode="text", data_dir=self.temp.name,
                seeds=[123], rollout_steps=300, resume_from=str(workspace / "old.json"))
            Path("old.json").write_text(json.dumps({"task": "FrankaTableSetting"}))
            with self.assertRaisesRegex(ValueError, "Start a new run"):
                namespace["main"](cfg)
        finally:
            os.chdir(previous)

    def test_main_loads_bidex_door_task_with_preferences_optional(self):
        import os
        namespace, cfg, workspace, isaac, responses = self._main_fixture()
        project = Path(namespace["EUREKA_ROOT_DIR"])
        source = project / "envs/bidex"
        source.mkdir()
        name = "shadow_hand_door_close_inward"
        (source / (name + ".py")).write_text(
            "class ShadowHandDoorCloseInward:\n    def compute_reward(self):\n        pass\n")
        (source / (name + "_obs.py")).write_text("# door observations")
        cfg.env = SimpleNamespace(task="ShadowHandDoorCloseInward", env_name=name,
                                  description="close the door")
        previous = Path.cwd()
        os.chdir(workspace)
        try:
            namespace["main"](cfg)
            self.assertEqual(Path("env_init_obs.py").read_text(), "# door observations")
            self.assertIn("class ShadowHandDoorCloseInwardQwen",
                          (isaac / "tasks" / (name + "qwen.py")).read_text())
        finally:
            os.chdir(previous)

    def test_main_preserves_response_ids_after_parse_failure(self):
        import os
        namespace, cfg, workspace, isaac, responses = self._main_fixture()
        previous = Path.cwd()
        os.chdir(workspace)
        try:
            namespace["main"](cfg)
            messages = json.loads(Path("messages.json").read_text())
            self.assertEqual(messages[-2]["content"], responses[2]["message"]["content"])
            self.assertTrue((isaac / "tasks/humanoidqwen.py").read_text().endswith(
                "@torch.jit.script\ndef compute_reward(x): return x * 2\n"))
        finally:
            os.chdir(previous)

    def test_main_keeps_old_response_and_checkpoint_when_new_samples_fail(self):
        import os
        namespace, cfg, workspace, isaac, responses = self._main_fixture()
        cfg.iteration = 2
        cfg.preferences = SimpleNamespace(
            mode="every_n", every_n=1, max_candidates=3, seeds=[123, 456],
            rollout_steps=300, data_dir=self.temp.name, include_previous_winner=True,
            resume_from=None,
        )
        namespace["OmegaConf"] = SimpleNamespace(to_container=lambda obj: vars(obj).copy())
        usage = dict.fromkeys(("prompt_tokens", "completion_tokens", "total_tokens"), 1)
        namespace["generate_rewards"] = Mock(side_effect=[
            (responses, usage), ([{"message": {"content": "invalid"}}] * 3, usage)])
        selections = []
        def choose(config, iteration, candidates, *args, incumbent=None):
            if iteration == 0:
                winner = dict(candidates[-1], candidate_id="iteration1-response2",
                              checkpoint="checkpoint.pth", trajectory_ids=["a", "b"])
            else:
                self.assertEqual(candidates, [])
                self.assertEqual(incumbent["response_text"], responses[2]["message"]["content"])
                winner = incumbent
            selections.append(winner)
            return winner, "Human feedback"
        namespace["preference_select"] = choose
        previous = Path.cwd()
        os.chdir(workspace)
        try:
            namespace["main"](cfg)
            self.assertEqual(len(selections), 2)
            messages = json.loads(Path("messages.json").read_text())
            self.assertEqual(messages[-2]["content"], responses[2]["message"]["content"])
            boundary = json.loads(Path("preference_checkpoint_iter1.json").read_text())
            self.assertEqual(boundary["incumbent"]["candidate_id"], "iteration1-response2")
            self.assertEqual(boundary["incumbent"]["checkpoint"], "checkpoint.pth")
            self.assertEqual(boundary["incumbent"]["trajectory_ids"], ["a", "b"])
            self.assertEqual(boundary["incumbent"]["content"], selections[0]["content"])

            # A new job resumes the old incumbent without regenerating candidates.
            namespace["generate_rewards"] = Mock(side_effect=AssertionError("regenerated"))
            cfg.preferences.resume_from = str(workspace / "preference_checkpoint_iter1.json")
            resumed = workspace / "resumed"
            resumed.mkdir()
            os.chdir(resumed)
            namespace["main"](cfg)
            restored = json.loads(Path("messages.json").read_text())
            self.assertEqual(restored[-2]["content"], responses[2]["message"]["content"])

            # Legacy checkpoints did not save the new setting or incumbent.
            legacy = json.loads((workspace / "preference_checkpoint_iter0.json").read_text())
            legacy.pop("incumbent")
            legacy["preference_settings"].pop("include_previous_winner")
            legacy_path = workspace / "legacy.json"
            legacy_path.write_text(json.dumps(legacy))
            cfg.preferences.resume_from = str(legacy_path)
            cfg.iteration = 1
            legacy_run = workspace / "legacy-resumed"
            legacy_run.mkdir()
            os.chdir(legacy_run)
            namespace["main"](cfg)
            self.assertEqual(json.loads(Path("messages.json").read_text())[-2]["content"],
                             responses[2]["message"]["content"])
        finally:
            os.chdir(previous)

    def test_rollout_initializes_actions_before_observations(self):
        import importlib.util
        import sys

        class Initialized(Exception):
            pass

        env = SimpleNamespace(
            num_envs=1, envs=[object()], device="cpu", gym=Mock(),
            reset_idx=Mock(), zero_actions=lambda: np.zeros((1, 21)),
        )
        env.gym.create_camera_sensor.return_value = 0

        def pre_step(actions):
            env.actions = actions

        def observations():
            self.assertTrue(hasattr(env, "actions"))
            np.testing.assert_equal(env.actions, np.zeros((1, 21)))
            raise Initialized()

        env.pre_physics_step = pre_step
        env.compute_observations = observations
        player = SimpleNamespace(env=env, restore=Mock())
        runner = SimpleNamespace(create_player=lambda: player)
        fake_gymapi = SimpleNamespace(CameraProperties=lambda: SimpleNamespace())
        fake_torch = SimpleNamespace(tensor=lambda *args, **kwargs: args[0], long="long")
        spec = importlib.util.spec_from_file_location("rollout_under_test", "eureka/preferences/rollout.py")
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"isaacgym": SimpleNamespace(gymapi=fake_gymapi),
                                      "torch": fake_torch}):
            spec.loader.exec_module(module)
            with self.assertRaises(Initialized):
                module.record(runner, SimpleNamespace(
                    checkpoint="test.pth", preference_record_dir=self.temp.name))

    def test_fixed_clip_continues_after_falls_and_preserves_terminal_transitions(self):
        import contextlib
        import importlib.util
        import sys

        class Tensor(np.ndarray):
            def detach(self):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return np.asarray(self)

        def tensor(value):
            return np.asarray(value, dtype=float).view(Tensor)

        env = SimpleNamespace(
            num_envs=1, envs=[object()], device="cpu", gym=Mock(),
            dt=1/60, control_freq_inv=1, sim=object(),
            root_states=tensor(np.zeros((1, 13))), obs_buf=tensor(np.zeros((1, 108))),
            zero_actions=lambda: tensor(np.zeros((1, 21))),
        )
        def reset(ids):
            env.root_states[:] = 0
            env.root_states[0, 2] = 1
            env.root_states[0, 6] = 1
        env.reset_idx = reset
        env.pre_physics_step = lambda actions: setattr(env, "actions", actions)
        env.compute_observations = Mock()
        env.gym.create_camera_sensor.return_value = 0
        env.gym.get_camera_image.return_value = np.zeros((480, 640, 4), dtype=np.uint8)
        action = tensor(np.ones((1, 21)))
        def step(environment, actions):
            env.root_states[0, 0] += 1
            return None, [1.0], [env.root_states[0, 0] == 2], {}
        player = SimpleNamespace(
            env=env, restore=Mock(), env_reset=lambda env: None, get_batch_size=Mock(),
            is_rnn=False, get_action=lambda obs, deterministic: action, env_step=step,
        )
        fake_torch = SimpleNamespace(
            tensor=lambda *args, **kwargs: args[0], long="long", no_grad=contextlib.nullcontext)
        fake_gymapi = SimpleNamespace(
            CameraProperties=lambda: SimpleNamespace(), Vec3=lambda *args: args, IMAGE_COLOR=0)
        spec = importlib.util.spec_from_file_location("rollout_under_test", "eureka/preferences/rollout.py")
        module = importlib.util.module_from_spec(spec)
        frames = []
        writer = SimpleNamespace(append_data=lambda frame: frames.append(frame.shape))
        with patch.dict(sys.modules, {"isaacgym": SimpleNamespace(gymapi=fake_gymapi),
                                      "torch": fake_torch}):
            spec.loader.exec_module(module)
            with patch.object(module.imageio, "get_writer",
                              return_value=contextlib.nullcontext(writer)):
                module.record(SimpleNamespace(create_player=lambda: player), SimpleNamespace(
                    checkpoint="test.pth", preference_record_dir=self.temp.name,
                    preference_steps=5, seed=123))
        data = np.load(Path(self.temp.name) / "transitions.npz", allow_pickle=False)
        self.assertEqual(len(frames), 5)
        np.testing.assert_array_equal(data["episode_ids"], [0, 0, 1, 1, 2])
        np.testing.assert_array_equal(data["dones"], [False, True, False, True, False])
        self.assertEqual(data["next_states"][1, 0], 2)
        self.assertEqual(data["states"][2, 0], 0)
        metadata = json.loads((Path(self.temp.name) / "rollout.json").read_text())
        self.assertEqual(metadata["episodes"], 3)
        self.assertAlmostEqual(metadata["duration_seconds"], 5/60)

    def test_validated_artifacts_reject_partial_video_and_transitions(self):
        import imageio.v2 as imageio

        directory = Path(self.temp.name)
        metadata = {"schema": "humanoid-root-v2", "seed": 42, "steps": 3,
                    "max_steps": 3, "checkpoint": "policy.pth", "dt": 1/30,
                    "features": [0.0] * 18}
        (directory / "rollout.json").write_text(json.dumps(metadata))
        arrays = {key: np.zeros((3, width)) for key, width in (
            ("states", 13), ("next_states", 13), ("actions", 21),
            ("observations", 108), ("next_observations", 108))}
        arrays.update(proxy_rewards=np.zeros(3), dones=np.zeros(3), episode_ids=np.zeros(3),
                      seed=42, dt=1/30)
        np.savez_compressed(directory / "transitions.npz", **arrays)
        def video(frames):
            with imageio.get_writer(str(directory / "rollout.mp4"), fps=30) as writer:
                for _ in range(frames):
                    writer.append_data(np.zeros((32, 32, 3), dtype=np.uint8))
        video(3)
        self.assertEqual(load_rollout(directory, 42, 3, "policy.pth")["steps"], 3)
        with self.assertRaises(ValueError):
            load_rollout(directory, 43, 3, "policy.pth")
        video(2)
        with self.assertRaises(ValueError):
            load_rollout(directory, 42, 3, "policy.pth")
        video(3)
        arrays["next_states"] = np.zeros((2, 13))
        np.savez_compressed(directory / "transitions.npz", **arrays)
        with self.assertRaises(ValueError):
            load_rollout(directory, 42, 3, "policy.pth")

    def test_workflow_gate_bt_and_resume_without_replaying(self):
        directory = Path(self.temp.name)
        code = directory / "reward.py"
        code.write_text("# reward")
        network = directory / "nn"
        network.mkdir()
        (network / "HumanoidQwen.pth").write_text("checkpoint")
        log = directory / "train.txt"
        log.write_text(f"Network Directory: {network}\n")
        candidates = [{"response_id": i, "score": float(10-i), "code_path": str(code),
                       "log_path": str(log)} for i in range(2)]
        config = SimpleNamespace(
            mode="once", every_n=1, max_candidates=3, seeds=[42], rollout_steps=20,
            data_dir=str(directory / "data"), wait_timeout_seconds=10,
            use_bt=True, min_bt_labels=1, graphics_device_id=0,
        )
        def playback(command, **kwargs):
            self.assertIn(f"graphics_device_id={config.graphics_device_id}", command)
            folder = Path(next(x.split("=", 1)[1] for x in command
                               if x.startswith("+preference_record_dir=")))
            value = 1 if "candidate-001" in str(folder) else 0
            (folder / "rollout.json").write_text(json.dumps({
                "schema": "humanoid-root-v2", "features": [value] * 18,
                "seed": 42, "max_steps": config.rollout_steps, "checkpoint": str(network / "HumanoidQwen.pth"),
            }))
            (folder / "rollout.mp4").write_bytes(b"test video")
            (folder / "transitions.npz").write_bytes(b"test transitions")
            # Simulate a native teardown crash after complete artifact publication.
            return SimpleNamespace(returncode=-11)

        original_round = Store.round
        def reviewed(store, round_id):
            state = original_round(store, round_id)
            if state and state["status"] == "pending":
                with store.connect() as db:
                    pair = db.execute("SELECT * FROM pairs WHERE round_id=?", (round_id,)).fetchone()
                side = "a" if "candidate-001" in pair["a"] else "b"
                store.vote(pair["id"], "tester", side, "Better posture")
                store.finish_round(round_id)
                state = original_round(store, round_id)
            return state

        output = directory / "task.py"
        # Selection files belong in the caller's run directory.
        def saved_metadata(folder, *args):
            return json.loads((folder / "rollout.json").read_text())

        with patch("preferences.workflow.subprocess.run", side_effect=playback) as playback_process, \
             patch.object(Store, "round", reviewed), \
             patch("preferences.workflow.load_rollout", side_effect=saved_metadata):
            # A small chdir avoids writing test selection files into the checkout.
            import os
            previous = Path.cwd()
            os.chdir(directory)
            try:
                chosen, feedback = select(config, 0, candidates, output, "/isaac", "Humanoid", "Qwen", "run")
                self.assertEqual(chosen["response_id"], 1)
                self.assertIn("Better posture", feedback)
                with patch("preferences.workflow.subprocess.run", side_effect=AssertionError("replayed")):
                    self.assertEqual(select(config, 0, candidates, output, "/isaac",
                                            "Humanoid", "Qwen", "run")[0]["response_id"], 1)
                incumbent = chosen
                calls = playback_process.call_count
                chosen, _ = select(config, 1, candidates, output, "/isaac", "Humanoid", "Qwen",
                                   "run", incumbent=incumbent)
                self.assertEqual(chosen["candidate_id"], incumbent["candidate_id"])
                self.assertEqual(playback_process.call_count, calls + 2)
                self.assertEqual(chosen["trajectory_ids"], incumbent["trajectory_ids"])
                config.rollout_steps = 25
                calls = playback_process.call_count
                changed, _ = select(config, 2, [], output, "/isaac", "Humanoid", "Qwen",
                                    "run", incumbent=incumbent)
                self.assertEqual(playback_process.call_count, calls + 1)
                self.assertNotEqual(changed["trajectory_ids"], incumbent["trajectory_ids"])
                self.assertTrue(Store(config.data_dir).trajectory(incumbent["trajectory_ids"][0]))
                self.assertEqual(chosen["response_id"], 1)
                self.assertEqual(json.loads(Path("preference_selection_iter1.json").read_text())["method"], "bt")
            finally:
                os.chdir(previous)


class TextFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.store = Store(self.root / "data")
        self.config = SimpleNamespace(mode="text", data_dir=str(self.store.root),
            seeds=[123, 456], rollout_steps=300, graphics_device_id=0,
            wait_timeout_seconds=1, use_bt=True, include_previous_winner=True)
        self.candidates = [dict(response_id=i, score=score, response_text=f"code {i}",
                                content=f"training feedback {i}") for i, score in enumerate([1, 9, 3])]
        previous = Path.cwd()
        os = __import__("os")
        os.chdir(self.root)
        self.addCleanup(os.chdir, previous)

    def record(self, config, store, candidate, *args):
        candidate = dict(candidate)
        records = []
        for seed in config.seeds:
            identity = f"{candidate['candidate_id']}-seed-{seed}"
            record = store.trajectory(identity)
            if record is None:
                record = dict(id=identity, candidate=candidate["candidate_id"], task="Humanoid",
                    video=identity+".mp4", transitions=identity+".npz", features=[0]*18,
                    metadata={"schema": "humanoid-root-v2", "seed": seed})
                store.register_trajectory(record)
            records.append(record)
        candidate["trajectory_ids"] = [r["id"] for r in records]
        return candidate, records

    def test_text_selection_comments_resume_and_no_bt(self):
        original = Store.round
        def reviewed(store, round_id):
            result = original(store, round_id)
            if result and result["status"] == "pending":
                store.save_text(round_id, "reviewer", "Keep the hands low.")
                store.finish_round(round_id)
                result = original(store, round_id)
            return result
        with patch("preferences.workflow._record_candidate", side_effect=self.record) as recording, patch.object(
                Store, "round", reviewed), patch("preferences.workflow.bt.fit") as fit, patch(
                "preferences.workflow.bt.score") as score:
            winner, feedback = select(self.config, 0, self.candidates, "task.py", "/isaac",
                "Humanoid", "Qwen", "run", incumbent=dict(candidate_id="older", score=100))
            self.assertEqual(winner["response_id"], 1)
            self.assertEqual(recording.call_count, 1)
            self.assertIn("Keep the hands low.", feedback)
            self.assertEqual(winner["response_text"], "code 1")
            result = json.loads(Path("preference_selection_iter0.json").read_text())
            self.assertEqual(result["selection_method"], "task_score")
            self.assertEqual(len(result["trajectory_ids"]), 2)
            self.assertIsNone(result["model_id"])
            # Published review keeps its policy and comments even if retry inputs differ.
            again, repeated = select(self.config, 0, [dict(response_id=2, score=1000)],
                "task.py", "/isaac", "Humanoid", "Qwen", "run")
            self.assertEqual(again["candidate_id"], winner["candidate_id"])
            self.assertEqual(repeated, feedback)
            fit.assert_not_called()
            score.assert_not_called()
        with self.store.connect() as db:
            for table in ("pairs", "votes", "models"):
                self.assertEqual(db.execute("SELECT COUNT(*) FROM "+table).fetchone()[0], 0)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM rounds").fetchone()[0], 1)
        self.assertEqual(self.store.training_rows("Humanoid"), [])

    def test_comments_required_updatable_and_locked_on_finish(self):
        participant = dict(candidate_id="best", trajectory_ids=[])
        self.store.create_text_round("text", "Humanoid", 1, participant)
        with self.assertRaises(ValueError):
            self.store.finish_round("text")
        for reviewer, comment in (("", "comment"), ("r", "  "), ("r", "x"*4001)):
            with self.assertRaises(ValueError):
                self.store.save_text("text", reviewer, comment)
        self.store.save_text("text", "r", "first")
        self.store.save_text("text", "r", "revised")
        self.assertEqual(len(self.store.text_comments("text")), 1)
        self.assertEqual(self.store.text_comments("text")[0]["comment"], "revised")
        self.assertEqual(self.store.finish_round("text"), "best")
        self.assertEqual(self.store.finish_round("text"), "best")
        with self.assertRaises(ValueError):
            self.store.save_text("text", "r", "late")

    def test_pending_review_timeout_preserves_participant(self):
        with patch("preferences.workflow._record_candidate", side_effect=self.record), patch(
                "preferences.workflow.time.monotonic", side_effect=[0, 2]):
            with self.assertRaises(TimeoutError):
                select(self.config, 0, self.candidates, "task.py", "/isaac", "Humanoid", "Qwen", "run")
        with self.store.connect() as db:
            saved = dict(db.execute("SELECT * FROM rounds").fetchone())
        self.assertEqual(saved["status"], "pending")
        self.assertEqual(json.loads(saved["participants"])[0]["response_id"], 1)

    def test_recording_failure_does_not_select_lower_task_score(self):
        with patch("preferences.workflow._record_candidate", side_effect=ValueError("camera failed")) as record:
            with self.assertRaisesRegex(RuntimeError, "resume the preference boundary checkpoint"):
                select(self.config, 0, self.candidates, "task.py", "/isaac", "Humanoid", "Qwen", "run")
            self.assertEqual(record.call_args.args[2]["response_id"], 1)
        with self.store.connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM rounds").fetchone()[0], 0)

    def test_text_http_routes_state_export_and_finish(self):
        import io
        from preferences.server import handler
        self.store.create_text_round("http-review", "Humanoid", 1,
                                     dict(candidate_id="best", trajectory_ids=[]))
        request = object.__new__(handler(self.store))
        request.send_json = Mock()
        request.send_error = Mock()
        def post(path, body):
            data = json.dumps(body).encode()
            request.path = path
            request.headers = {"X-Preference-UI": "1", "Content-Length": str(len(data))}
            request.rfile = io.BytesIO(data)
            request.do_POST()
            return request.send_json.call_args
        result = post("/api/finish", {"round_id": "http-review"})
        self.assertEqual(result.args[1], 400)
        result = post("/api/text", dict(round_id="http-review", annotator="r", comment="Move slowly"))
        self.assertEqual(result.args[0], {"saved": True})
        request.path = "/api/state?reviewer=r"
        request.do_GET()
        state = request.send_json.call_args.args[0]
        self.assertEqual(state["rounds"][0]["mode"], "text")
        self.assertEqual(state["text_comments"][0]["comment"], "Move slowly")
        request.path = "/api/export"
        request.do_GET()
        self.assertEqual(len(request.send_json.call_args.args[0]["text_comments"]), 1)
        result = post("/api/finish", {"round_id": "http-review"})
        self.assertEqual(result.args[0], {"winner": "best"})
        result = post("/api/text", dict(round_id="http-review", annotator="r", comment="late"))
        self.assertEqual(result.args[1], 400)

    def test_legacy_database_migration_preserves_pairs(self):
        import sqlite3
        old = self.root / "old"
        old.mkdir()
        with sqlite3.connect(str(old / "preferences.sqlite3")) as db:
            db.execute("CREATE TABLE rounds (id TEXT PRIMARY KEY, task TEXT, iteration INTEGER, status TEXT, winner TEXT, created TEXT)")
            db.execute("INSERT INTO rounds VALUES ('legacy','Humanoid',1,'complete','a','today')")
        store = Store(old)
        self.assertEqual(store.round("legacy")["mode"], "pairwise")
        self.assertEqual(store.round("legacy")["winner"], "a")
        store.create_text_round("new", "Humanoid", 2, dict(candidate_id="b"))
        self.assertEqual(store.round("new")["mode"], "text")


class TableSettingTaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import ast
        import torch
        import yaml
        cls.torch = torch
        cls.task_path = Path('eureka/envs/isaac/franka_table_setting.py').resolve()
        cls.source = cls.task_path.read_text()
        tree = ast.parse(cls.source)
        definition = next(n for n in tree.body if isinstance(n, ast.ClassDef))
        definition.bases = []  # Exercise real task methods without loading Isaac Gym.
        def quat_apply(q, v):
            t = 2 * torch.cross(q[..., :3], v, dim=-1)
            return v + q[..., 3:] * t + torch.cross(q[..., :3], t, dim=-1)
        cls.quat_apply = staticmethod(quat_apply)
        namespace = dict(torch=torch, quat_apply=quat_apply)
        exec(compile(ast.Module(body=[definition], type_ignores=[]), str(cls.task_path), 'exec'), namespace)
        cls.Task = namespace['FrankaTableSetting']
        cls.config = yaml.safe_load(Path('isaacgymenvs/isaacgymenvs/cfg/task/FrankaTableSetting.yaml').read_text())

    def env(self, n=3):
        t = self.torch
        e = object.__new__(self.Task)
        e.num_envs = n; e.device = 'cpu'; e.table_top_z = .6
        e.table_center = (.4, 0, .56); e.table_length = 1.; e.table_width = .9
        e.target_x_min = .42; e.target_x_max = .78; e.target_y_min = -.3; e.target_y_max = .3
        e.support_height_tolerance = .008; e.require_lift = True; e.lift_height = .03
        e.release_distance = .06; e.upright_cos_threshold = .9
        e.max_linear_speed = .1; e.max_angular_speed = .8
        e.min_plate_fork_distance = .17; e.min_plate_cup_distance = .16; e.min_fork_cup_distance = .12
        e.object_pos = t.tensor([[[.5, -.25, .606], [.65, -.05, .602], [.65, .22, .6]]]).repeat(n, 1, 1)
        e.object_quat = t.tensor([0., 0., 0., 1.]).repeat(n, 3, 1)
        e.object_lin_vel = t.zeros(n, 3, 3); e.object_ang_vel = t.zeros(n, 3, 3)
        e.gripper_pos = t.tensor([[.85, -.3, .8]]).repeat(n, 1)
        e.object_lifted = t.ones(n, 2, dtype=t.bool)
        e.success_hold_count = t.zeros(n, dtype=t.long); e.success_hold_steps = 2
        e.progress_buf = t.zeros(n, dtype=t.long); e.max_episode_length = 500
        e.reset_buf = t.zeros(n, dtype=t.long); e.successes = t.zeros(n)
        e.gt_rew_buf = t.zeros(n); e.rew_buf = t.zeros(n); e.consecutive_successes = t.zeros(1)
        e.success_window = 3; e.episode_outcomes = t.zeros(3)
        e.outcome_cursor = e.outcome_count = e.completed_episodes = e.successful_episodes = 0
        e.extras = {}; e.actions = t.zeros(n, 9)
        return e

    def test_floor_hover_tilt_movement_and_overlap_are_invalid(self):
        t = self.torch
        e = self.env()
        self.assertTrue(e._basic_placement_validity().all().item())
        e.object_pos[0, 1:, 2] -= .6
        e.object_pos[1, 1:, 2] += .1
        e.object_quat[2, 2] = t.tensor([2**-.5, 0., 0., 2**-.5])
        self.assertFalse(e._basic_placement_validity().any().item())
        e = self.env()
        e.object_lin_vel[0, 1, 0] = .2
        e.object_pos[1, 1, :2] = e.object_pos[1, 0, :2]
        e.target_x_max = 1.0
        e.object_pos[2, 1, 0] = .86  # center on table, fork footprint over edge
        self.assertFalse(e._basic_placement_validity().any().item())

    def test_lift_release_and_hold_are_required(self):
        e = self.env()
        e.object_lifted[0] = False
        e.gripper_pos[1] = e.object_pos[1, 2] + self.torch.tensor([0., 0., .045])
        e.compute_reward(None)
        self.assertEqual(e.successes.tolist(), [0., 0., 0.])
        e.compute_reward(None)
        self.assertEqual(e.successes.tolist(), [0., 0., 1.])
        # Lift detection uses the lowest collision point, not arbitrary root Z.
        e = self.env(1); e.object_lifted[:] = False
        e.object_pos[:, 1:, 2] += .05
        e.compute_reward(None)
        self.assertTrue(e.object_lifted.all().item())
        self.assertEqual(e.successes.item(), 0.)

    def test_completed_episode_rate_survives_resets_and_counts_failures(self):
        e = self.env()
        e.success_hold_count[0] = 1  # succeeds now
        e.object_pos[1:, 1:, 2] -= .6  # two failures now
        e.compute_reward(None)
        self.assertAlmostEqual(e.consecutive_successes.item(), 1/3, places=6)
        self.assertEqual(e.completed_episodes, 3)
        self.assertEqual(e.successful_episodes, 1)
        e.successes.zero_(); e.success_hold_count.zero_(); e.reset_buf.zero_()
        e.object_pos[:, 1:, 2] = self.torch.tensor([.602, .6])
        e.compute_reward(None)  # no new episodes finish yet
        self.assertEqual(e.completed_episodes, 3)
        self.assertAlmostEqual(e.consecutive_successes.item(), 1/3, places=6)
        e.compute_reward(None)  # three successes replace the three old outcomes
        self.assertEqual(e.completed_episodes, 6)
        self.assertAlmostEqual(e.consecutive_successes.item(), 1.)

    def test_learned_reward_is_not_overwritten_and_direct_reward_is_defined(self):
        e = self.env(1)
        e.eureka_reward = True; e.rew_buf[:] = 7
        e.compute_reward(None)
        self.assertEqual(e.rew_buf.item(), 7.)
        e.eureka_reward = False
        e.compute_reward(None)
        self.assertEqual(e.rew_buf.item(), 1.)

    def test_template_runtime_obs_and_config_are_consistent(self):
        import ast
        runtime = Path('isaacgymenvs/isaacgymenvs/tasks/franka_table_setting.py').read_text()
        self.assertEqual(self.source, runtime)
        obs_tree = ast.parse(Path('eureka/envs/isaac/franka_table_setting_obs.py').read_text())
        template_tree = ast.parse(self.source)
        def obs_method(tree):
            cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
            return next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'compute_observations')
        self.assertEqual(ast.dump(obs_method(obs_tree)), ast.dump(obs_method(template_tree)))
        self.assertEqual(self.Task.NUM_OBS, profile('FrankaTableSetting')['observations'])
        self.assertEqual(self.config['env']['robotBasePosition'], [1., 0., 0.])
        self.assertEqual(self.config['env']['successHoldSteps'], 60)
        self.assertTrue(self.config['env']['requireLift'])

    def test_terminal_observation_is_not_reset_in_post_step(self):
        e = self.env(1)
        e.reset_buf[:] = 1
        e.compute_observations = Mock(); e.compute_reward = Mock(); e.reset_idx = Mock()
        e.post_physics_step()
        e.reset_idx.assert_not_called()
        e.compute_observations.assert_called_once()
        e.compute_reward.assert_called_once()

    def test_reward_inputs_have_expected_shapes(self):
        t = self.torch; e = self.env(2)
        e.gym = Mock(); e.sim = object()
        e.root_state_tensor = t.zeros(6, 13); e.root_state_tensor[:, 6] = 1
        e.object_actor_indices = t.arange(6).reshape(2, 3)
        e.env_origins = t.tensor([[0., 0., 0.], [10., 20., 0.]])
        e.root_state_tensor[:, :3] = (e.object_pos + e.env_origins[:, None, :]).reshape(6, 3)
        e.rigid_body_states = t.zeros(2, 3, 13); e.rigid_body_states[:, :, 6] = 1
        e.rigid_body_states[:, :, :3] = e.env_origins[:, None, :]
        e.hand_handle = 0; e.lfinger_handle = 1; e.rfinger_handle = 2
        e.franka_dof_pos = t.zeros(2, 9); e.franka_dof_pos[:, 7:] = .04
        e.franka_dof_vel = t.zeros(2, 9); e.franka_dof_lower_limits = -t.ones(9)
        e.franka_dof_upper_limits = t.ones(9); e.dof_vel_scale = .1
        obs = e.compute_observations()
        self.assertEqual(tuple(obs.shape), (2, 47))
        self.assertEqual(tuple(e.gripper_pos.shape), (2, 3))
        self.assertEqual(tuple(e.gripper_quat.shape), (2, 4))
        t.testing.assert_close(e.gripper_opening, t.tensor([.08, .08]))
        t.testing.assert_close(e.gripper_pos[0], e.gripper_pos[1])

    def test_initial_objects_are_supported_but_not_already_successful(self):
        e = self.env(1); cfg = self.config["env"]
        e.object_lifted[:] = False
        e.object_pos[0,0] = self.torch.tensor([cfg["initialPlateX"],cfg["initialPlateY"],.606])
        for i, y in enumerate(cfg["initialMovableObjectY"]):
            e.object_pos[0,i+1] = self.torch.tensor([cfg["initialMovableObjectX"],y,.603 if i==0 else .6])
        checks = e._placement_checks()
        self.assertTrue(checks["on_table"].item())
        self.assertTrue(checks["separated"].item())
        self.assertFalse(checks["inside"].item())
        self.assertFalse(e._basic_placement_validity().item())

    def test_reset_pose_kinematics_points_gripper_down_above_table(self):
        from xml.etree import ElementTree as ET
        cfg = self.config["env"]
        q = cfg["robotDefaultDofPos"]
        def rotation(axis, angle):
            a = np.asarray(axis, dtype=float); a /= np.linalg.norm(a)
            x,y,z = a; c=np.cos(angle); t=np.sin(angle); v=1-c
            return np.array([[x*x*v+c,x*y*v-z*t,x*z*v+y*t],
                             [y*x*v+z*t,y*y*v+c,y*z*v-x*t],
                             [z*x*v-y*t,z*y*v+x*t,z*z*v+c]])
        poses = {"panda_link0": np.diag([-1.,-1.,1.,1.])}
        poses["panda_link0"][:3,3] = cfg["robotBasePosition"]
        root = ET.parse('isaacgymenvs/assets/urdf/franka_description/robots/franka_panda.urdf').getroot()
        i = 0
        for joint in root.findall('joint'):
            parent = joint.find('parent').get('link'); child = joint.find('child').get('link')
            if parent not in poses:
                continue
            origin = joint.find('origin')
            xyz = list(map(float,origin.get('xyz','0 0 0').split())) if origin is not None else [0]*3
            rpy = list(map(float,origin.get('rpy','0 0 0').split())) if origin is not None else [0]*3
            transform = np.eye(4); transform[:3,3] = xyz
            transform[:3,:3] = rotation([0,0,1],rpy[2]) @ rotation([0,1,0],rpy[1]) @ rotation([1,0,0],rpy[0])
            if joint.get('type') != 'fixed':
                limits = joint.find('limit')
                self.assertGreaterEqual(q[i],float(limits.get('lower')))
                self.assertLessEqual(q[i],float(limits.get('upper')))
                axis = np.array(list(map(float,joint.find('axis').get('xyz').split())))
                motion = np.eye(4)
                if joint.get('type') == 'prismatic':
                    motion[:3,3] = axis*q[i]
                else:
                    motion[:3,:3] = rotation(axis,q[i])
                transform = transform @ motion; i += 1
            poses[child] = poses[parent] @ transform
        left, right = poses['panda_leftfinger'], poses['panda_rightfinger']
        pad = (left[:3,3]+right[:3,3])/2 + left[:3,2]*.04
        self.assertLess(left[2,2],-.99)
        top = cfg['table']['center'][2]+cfg['table']['thickness']/2
        self.assertGreater(pad[2],top+.03)
        self.assertLess(pad[2],top+.1)

    def test_manipulation_reward_compiles_and_preserves_batch(self):
        import importlib.util
        from utils.extract_task_code import get_function_signature
        code = """import torch
from typing import Dict, Tuple
@torch.jit.script
def compute_reward(object_pos: torch.Tensor, object_quat: torch.Tensor,
    object_lin_vel: torch.Tensor, object_ang_vel: torch.Tensor,
    gripper_pos: torch.Tensor, gripper_quat: torch.Tensor,
    gripper_opening: torch.Tensor, actions: torch.Tensor,
    object_lifted: torch.Tensor, table_top_z: float
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    temperature = 0.1
    reach = torch.exp(-torch.norm(gripper_pos-object_pos[:,1], dim=-1)/temperature)
    energy = torch.sum(actions*actions, dim=-1)
    return reach-0.01*energy, {"reach": reach, "energy": energy}
"""
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory)/'reward_example.py'; file.write_text(code)
            spec = importlib.util.spec_from_file_location('table_reward_example', file)
            module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
            for n in (1, 5):
                e = self.env(n)
                e.gripper_quat = self.torch.tensor([0.,0.,0.,1.]).repeat(n,1)
                e.gripper_opening = self.torch.full((n,), .08)
                _, inputs = get_function_signature(code)
                reward, components = module.compute_reward(*(getattr(e, name) for name in inputs))
                self.assertEqual(tuple(reward.shape), (n,))
                self.assertTrue(all(tuple(value.shape)==(n,) for value in components.values()))

    def test_metric_reader_uses_latest_episode_rate_not_peak(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory)/'log.txt'; log.write_text('Tensorboard Directory: /events')
            with patch('preferences.metrics.load_tensorboard_logs', return_value={
                    'episode_success_rate': [0., 1., .25], 'consecutive_successes': [1.,1.,1.]}):
                _, score, _ = read_metrics(log, 0)
        self.assertEqual(score, .25)


if __name__ == "__main__":
    unittest.main()
