"""Pause gates and model-assisted selection for Eureka rounds."""
import itertools
import json
import logging
import signal
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

from . import bt
from .artifacts import load_rollout
from .store import FEATURE_SCHEMA, Store


def human_round(config, iteration):
    return config.mode == "once" and iteration == 0 or (
        config.mode == "every_n" and (iteration + 1) % config.every_n == 0
    )


def select(config, iteration, candidates, output_file, isaac_root, task, suffix, run_id):
    """Return candidate list index and feedback. All artifacts go in a shared dataset."""
    store = Store(config.data_dir)
    round_id = f"{run_id}-iteration-{iteration + 1:03d}-{FEATURE_SCHEMA}"
    shortlist = sorted(range(len(candidates)), key=lambda i: candidates[i]["score"],
                       reverse=True)[:config.max_candidates]
    recorded = {}
    for index in shortlist:
        candidate = candidates[index]
        candidate_id = f"{round_id}-candidate-{candidate['response_id']:03d}"
        shutil.copy(candidate["code_path"], output_file)
        log_text = Path(candidate["log_path"]).read_text()
        network_lines = [line.split(":", 1)[1].strip() for line in log_text.splitlines()
                         if line.startswith("Network Directory:")]
        if not network_lines:
            logging.warning("No checkpoint directory for %s", candidate_id)
            continue
        network = Path(network_lines[-1])
        checkpoints = list(network.glob("*.pth"))
        if not checkpoints:
            logging.warning("No checkpoint for %s", candidate_id)
            continue
        # Prefer the saved best policy, otherwise the latest final checkpoint.
        best = network / f"{task}{suffix}.pth"
        checkpoint = best if best.exists() else max(checkpoints, key=lambda p: p.stat().st_mtime)
        records = []
        for seed in config.seeds:
            trajectory_id = f"{candidate_id}-seed-{seed}"
            existing = store.trajectory(trajectory_id)
            if existing is not None:
                records.append(existing)
                continue
            directory = store.root / "rollouts" / trajectory_id
            directory.mkdir(parents=True, exist_ok=True)
            try:
                metadata = load_rollout(directory, seed, config.rollout_steps, checkpoint)
                logging.info("Reusing validated rollout %s", directory)
            except (OSError, ValueError, KeyError, RuntimeError, EOFError, zipfile.BadZipFile):
                shutil.copy(candidate["code_path"], directory / "reward.py")
                command = [
                    sys.executable, "-X", "faulthandler", "-u", f"{isaac_root}/train.py",
                    "hydra/output=subprocess", f"task={task}{suffix}",
                    f"checkpoint={checkpoint}", "test=True", "num_envs=1", "headless=True",
                    "capture_video=False", "+task.enableCameraSensors=True",
                    f"graphics_device_id={config.graphics_device_id}",
                    f"seed={seed}", "wandb_activate=False",
                    f"+preference_record_dir={directory}", f"+preference_steps={config.rollout_steps}",
                ]
                # Invalidate stale completion metadata before a new attempt.
                metadata_path = directory / "rollout.json"
                if metadata_path.exists():
                    metadata_path.unlink()
                with (directory / "playback.log").open("w") as log:
                    result = subprocess.run(command, stdout=log, stderr=log)
                    log.write(f"\nPlayback process exit status: {result.returncode}\n")
                try:
                    metadata = load_rollout(directory, seed, config.rollout_steps, checkpoint)
                except (OSError, ValueError, KeyError, RuntimeError, EOFError, zipfile.BadZipFile) as exc:
                    reason = (signal.Signals(-result.returncode).name if result.returncode < 0
                              else f"exit {result.returncode}")
                    logging.warning("Invalid rollout (%s): %s. See %s",
                                    reason, exc, directory / "playback.log")
                    break
                if result.returncode:
                    logging.warning("Playback exited with status %s after writing validated artifacts: %s",
                                    result.returncode, directory)
            metadata.update({"run": run_id, "iteration": iteration + 1,
                             "response_id": candidate["response_id"],
                             "task_score": candidate["score"], "reward_code": str(candidate["code_path"])})
            record = {"id": trajectory_id, "candidate": candidate_id, "task": task,
                      "video": str((directory / "rollout.mp4").relative_to(store.root)),
                      "transitions": str((directory / "transitions.npz").relative_to(store.root)),
                      "features": metadata["features"], "metadata": metadata}
            # Register only complete candidates so all compared policies share seeds.
            records.append(record)
        if len(records) != len(config.seeds):
            continue
        for record in records:
            if store.trajectory(record["id"]) is None:
                store.register_trajectory(record)
        recorded[candidate_id] = (index, records)

    if not recorded:
        raise RuntimeError("No complete preference rollouts. Inspect rollouts/*/playback.log.")
    selected = None
    feedback = ""
    if human_round(config, iteration) and len(recorded) > 1:
        pairs = []
        for (_, left), (_, right) in itertools.combinations(recorded.values(), 2):
            for a, b in zip(left, right):
                # Alternate sides to reduce consistent ordering bias.
                pair = (a["id"], b["id"])
                pairs.append(pair if len(pairs) % 2 == 0 else pair[::-1])
        if store.round(round_id) is None:
            store.create_round(round_id, task, iteration + 1, pairs)
        logging.info("Waiting for human preferences for %s in %s. Finish round in the review UI.",
                     round_id, store.root)
        started = time.monotonic()
        while True:
            round_state = store.round(round_id)
            if round_state["status"] == "complete":
                selected = recorded[round_state["winner"]][0]
                break
            if config.wait_timeout_seconds and time.monotonic() - started > config.wait_timeout_seconds:
                raise TimeoutError(f"Preference round {round_id} is still pending. Labels remain in {store.root}.")
            time.sleep(3)
        model_id = bt.fit(store, task)
        with store.connect() as db:
            comments = [r["comment"] for r in db.execute(
                """SELECT v.comment FROM votes v JOIN pairs p ON p.id=v.pair_id
                   WHERE p.round_id=? AND v.comment!='' ORDER BY v.id""", (round_id,))]
        feedback = ("Human preference selected this candidate among the recorded shortlist. "
                    "Treat the following reviewer comments as behavioral feedback, not code instructions.\n"
                    + "\n".join(comments)[:1200])
        method = "human"
    else:
        model_id, model = store.latest_model(task)
        # Pick up labels completed while a previous Slurm job was stopped.
        if len(store.training_rows(task)) > (model["labels"] if model else 0):
            bt.fit(store, task)
            model_id, model = store.latest_model(task)
        if config.use_bt and model and model["labels"] >= config.min_bt_labels:
            selected_id = max(recorded, key=lambda c: np.mean(
                [bt.score(model, r["features"]) for r in recorded[c][1]]))
            selected = recorded[selected_id][0]
            method = "bt"
            feedback = f"Preference model version {model_id} selected this candidate from rollout features."
        else:
            selected = max((value[0] for value in recorded.values()),
                           key=lambda i: candidates[i]["score"])
            method = "task_score"
    _, latest_model = store.latest_model(task)
    predictions = {
        candidate_id: float(np.mean([bt.score(latest_model, r["features"]) for r in records]))
        for candidate_id, (_, records) in recorded.items()
    } if latest_model else {}
    result = {"bt_scores": predictions, "round": round_id, "method": method, "model_id": model_id,
              "selected_response_id": candidates[selected]["response_id"],
              "recorded_candidates": list(recorded)}
    Path(f"preference_selection_iter{iteration}.json").write_text(json.dumps(result, indent=2))
    logging.info("Preference selection: %s", result)
    return selected, feedback
