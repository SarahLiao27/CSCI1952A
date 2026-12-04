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
            "invalid", "def compute_reward(x): return x", "def compute_reward(x): return x * 2")]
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


if __name__ == "__main__":
    unittest.main()
