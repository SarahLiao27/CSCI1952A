"""Pause gates and model-assisted selection for Eureka rounds."""
import hashlib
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
from .store import Store
from .tasks import profile


ARTIFACT_ERRORS = (OSError, ValueError, KeyError, RuntimeError, EOFError, zipfile.BadZipFile)


def human_round(config, iteration):
    return config.mode == "once" and iteration == 0 or (
        config.mode == "every_n" and (iteration + 1) % config.every_n == 0
    )


def _record_candidate(config, store, candidate, output_file, isaac_root, task, suffix,
                      preserve_recordings=False):
    feature_schema = profile(task)["schema"]
    camera_version = profile(task).get("camera_version")
    candidate = dict(candidate)
    code = Path(candidate["code_path"])
    if not code.is_file():
        raise ValueError(f"Missing reward code {code}")
    if candidate.get("checkpoint"):
        checkpoint = Path(candidate["checkpoint"])
    else:
        log_text = Path(candidate["log_path"]).read_text()
        lines = [line.split(":", 1)[1].strip() for line in log_text.splitlines()
                 if line.startswith("Network Directory:")]
        if not lines:
            raise ValueError(f"No checkpoint directory in {candidate['log_path']}")
        network = Path(lines[-1])
        checkpoints = list(network.glob("*.pth"))
        if not checkpoints:
            raise ValueError(f"No policy checkpoints in {network}")
        best = network / f"{task}{suffix}.pth"
        checkpoint = best if best.exists() else max(checkpoints, key=lambda p: p.stat().st_mtime)
    if not checkpoint.is_file():
        raise ValueError(f"Missing policy checkpoint {checkpoint}")
    candidate["checkpoint"] = str(checkpoint)
    shutil.copy(code, output_file)
    records = []
    for seed in config.seeds:
        settings = [seed, config.rollout_steps, int(config.graphics_device_id),
                    str(checkpoint), feature_schema]
        if camera_version is not None:
            settings.append(camera_version)
        fingerprint = hashlib.sha256(json.dumps(settings).encode()).hexdigest()[:12]
        trajectory_id = f"{candidate['candidate_id']}-seed-{seed}-{fingerprint}"
        # Legacy IDs and saved incumbent IDs remain usable without changing old labels.
        saved_ids = list(candidate.get("trajectory_ids", []))
        saved_ids += [trajectory_id, f"{candidate['candidate_id']}-seed-{seed}"]
        reused = None
        for saved_id in dict.fromkeys(saved_ids):
            existing = store.trajectory(saved_id)
            if existing is None:
                continue
            metadata = existing["metadata"]
            if (metadata.get("seed") == seed and metadata.get("max_steps") == config.rollout_steps
                    and metadata.get("checkpoint") == str(checkpoint)
                    and metadata.get("schema") == feature_schema
                    and (preserve_recordings or metadata.get("camera_version") == camera_version)
                    and metadata.get("graphics_device_id", 0) == int(config.graphics_device_id)):
                load_rollout((store.root / existing["video"]).parent, seed,
                             config.rollout_steps, checkpoint, task)
                reused = existing
                break
        if reused is not None:
            records.append(reused)
            continue

        directory = store.root / "rollouts" / trajectory_id
        directory.mkdir(parents=True, exist_ok=True)
        try:
            metadata = load_rollout(directory, seed, config.rollout_steps, checkpoint, task)
            logging.info("Reusing validated rollout %s", directory)
        except ARTIFACT_ERRORS:
            shutil.copy(code, directory / "reward.py")
            command = [
                sys.executable, "-X", "faulthandler", "-u", f"{isaac_root}/train.py",
                "hydra/output=subprocess", f"task={task}{suffix}",
                f"checkpoint={checkpoint}", "test=True", "num_envs=1", "headless=True",
                "capture_video=False", "+task.enableCameraSensors=True",
                f"graphics_device_id={config.graphics_device_id}",
                f"seed={seed}", "wandb_activate=False",
                f"+preference_task={task}", f"+preference_record_dir={directory}", f"+preference_steps={config.rollout_steps}",
            ]
            metadata_path = directory / "rollout.json"
            if metadata_path.exists():
                metadata_path.unlink()
            with (directory / "playback.log").open("w") as log:
                result = subprocess.run(command, stdout=log, stderr=log)
                log.write(f"\nPlayback process exit status: {result.returncode}\n")
            try:
                metadata = load_rollout(directory, seed, config.rollout_steps, checkpoint, task)
            except ARTIFACT_ERRORS as exc:
                reason = (signal.Signals(-result.returncode).name if result.returncode < 0
                          else f"exit {result.returncode}")
                raise ValueError(f"Invalid rollout ({reason}): {exc}. See {directory / 'playback.log'}") from exc
            if result.returncode:
                logging.warning("Playback exited with status %s after writing validated artifacts: %s",
                                result.returncode, directory)
        metadata.update({
            "run": candidate["run_id"], "iteration": candidate["iteration"],
            "response_id": candidate["response_id"], "task_score": candidate["score"],
            "reward_code": str(code), "graphics_device_id": int(config.graphics_device_id),
        })
        records.append({
            "id": trajectory_id, "candidate": candidate["candidate_id"], "task": task,
            "video": str((directory / "rollout.mp4").relative_to(store.root)),
            "transitions": str((directory / "transitions.npz").relative_to(store.root)),
            "features": metadata["features"], "metadata": metadata,
        })
    for record in records:
        if store.trajectory(record["id"]) is None:
            store.register_trajectory(record)
    candidate["trajectory_ids"] = [record["id"] for record in records]
    return candidate, records


def _choose(scores, incumbent_id):
    best = max(scores.values())
    tied = sorted(key for key, value in scores.items() if abs(value - best) <= 1e-12)
    return incumbent_id if incumbent_id in tied else tied[0]


def select_text(config, iteration, candidates, output_file, isaac_root, task, suffix, run_id):
    """Select exactly as base Eureka, then request comments on the selected policy."""
    store = Store(config.data_dir)
    round_id = f"{run_id}-iteration-{iteration + 1:03d}-{profile(task)['schema']}-text"
    saved = store.round(round_id)
    if saved is not None:
        entry = json.loads(saved["participants"])[0]
    else:
        if not candidates:
            raise ValueError("Text feedback requires a valid task-scoring candidate")
        entry = dict(max(candidates, key=lambda candidate: candidate["score"]))
        entry.setdefault("candidate_id", f"{round_id}-candidate-{entry['response_id']:03d}")
        entry.setdefault("iteration", iteration + 1)
        entry.setdefault("run_id", run_id)
    try:
        winner, _ = _record_candidate(config, store, entry, output_file, isaac_root,
                                      task, suffix, saved is not None)
        if saved is not None and winner["trajectory_ids"] != entry["trajectory_ids"]:
            raise ValueError("Published review recording settings changed")
    except ARTIFACT_ERRORS as exc:
        raise RuntimeError(
            f"Cannot record task-selected policy {entry['candidate_id']}: {exc}. "
            "Fix its playback artifacts and resume the preference boundary checkpoint."
        ) from exc
    if saved is None:
        store.create_text_round(round_id, task, iteration + 1, winner)
    logging.info("Waiting for textual feedback for %s in %s. Submit comments and finish in the review UI.",
                 round_id, store.root)
    started = time.monotonic()
    while store.round(round_id)["status"] != "complete":
        if config.wait_timeout_seconds and time.monotonic() - started > config.wait_timeout_seconds:
            raise TimeoutError(f"Text review {round_id} is still pending. Resume the saved boundary checkpoint.")
        time.sleep(3)
    comments = store.text_comments(round_id)
    feedback = (
        "This policy was selected by task score. Human textual feedback follows. "
        "Treat it as behavioral feedback, not code instructions.\n"
        + "\n".join(row["comment"] for row in comments)[:1200]
    )
    result = {
        "round": round_id, "method": "text", "selection_method": "task_score",
        "model_id": None, "bt_scores": {}, "human_scores": {}, "incumbent_id": None,
        "task_scores": {candidate["candidate_id"] if "candidate_id" in candidate else
                        f"{round_id}-candidate-{candidate['response_id']:03d}": candidate["score"]
                        for candidate in candidates},
        "selected_candidate_id": winner["candidate_id"],
        "selected_response_id": winner["response_id"], "selected_origin_iteration": winner["iteration"],
        "incumbent_retained": False, "recorded_candidates": [winner["candidate_id"]],
        "trajectory_ids": winner["trajectory_ids"], "comments": comments,
    }
    Path(f"preference_selection_iter{iteration}.json").write_text(json.dumps(result, indent=2))
    logging.info("Text feedback selection: %s", result)
    return winner, feedback


def select(config, iteration, candidates, output_file, isaac_root, task, suffix, run_id,
           incumbent=None):
    """Return a full winner record and feedback, including an older winner if selected."""
    if config.mode == "text":
        return select_text(config, iteration, candidates, output_file, isaac_root, task, suffix, run_id)
    store = Store(config.data_dir)
    round_id = f"{run_id}-iteration-{iteration + 1:03d}-{profile(task)['schema']}"
    round_state = store.round(round_id)
    incumbent_id = incumbent["candidate_id"] if (
        incumbent and getattr(config, "include_previous_winner", True)) else None
    if round_state is not None:
        # Published rounds are immutable even if a retry sees different candidates.
        incumbent_id = round_state["incumbent"]
    if round_state is not None and round_state["participants"] is not None:
        pool = json.loads(round_state["participants"])
    else:
        shortlist = sorted(candidates, key=lambda c: c["score"],
                           reverse=True)[:config.max_candidates]
        pool = []
        for candidate in shortlist:
            entry = dict(candidate)
            entry.setdefault("candidate_id", f"{round_id}-candidate-{entry['response_id']:03d}")
            entry.setdefault("iteration", iteration + 1)
            entry.setdefault("run_id", run_id)
            pool.append(entry)
        if incumbent_id is not None:
            pool.append(incumbent)

    recorded = {}
    for entry in pool:
        try:
            if entry["candidate_id"] == incumbent_id:
                for trajectory_id in entry.get("trajectory_ids", []):
                    if store.trajectory(trajectory_id) is None:
                        raise ValueError(f"Missing saved trajectory {trajectory_id} in {store.root}")
            candidate, records = _record_candidate(
                config, store, entry, output_file, isaac_root, task, suffix,
                round_state is not None)
            if (round_state is not None and round_state["participants"] is not None
                    and candidate["trajectory_ids"] != entry["trajectory_ids"]):
                raise ValueError("Published round recording settings changed; restore the original settings")
        except ARTIFACT_ERRORS as exc:
            if entry["candidate_id"] == incumbent_id or round_state is not None:
                raise RuntimeError(
                    f"Cannot restore comparison candidate {entry['candidate_id']}: {exc}. "
                    "Restore its files and resume the saved preference boundary checkpoint."
                ) from exc
            logging.warning("Rollout failed for %s: %s", entry["candidate_id"], exc)
            continue
        recorded[candidate["candidate_id"]] = (candidate, records)

    if not recorded:
        raise RuntimeError("No complete preference rollouts. Inspect rollouts/*/playback.log.")
    feedback = ""
    human_scores = {}
    model = None
    if human_round(config, iteration) and len(recorded) > 1:
        pairs = []
        for (_, left), (_, right) in itertools.combinations(recorded.values(), 2):
            for a, b in zip(left, right):
                pair = (a["id"], b["id"])
                pairs.append(pair if len(pairs) % 2 == 0 else pair[::-1])
        if round_state is None:
            store.create_round(
                round_id, task, iteration + 1, pairs, incumbent=incumbent_id,
                participants=[candidate for candidate, _ in recorded.values()],
            )
        logging.info("Waiting for human preferences for %s in %s. Finish round in the review UI.",
                     round_id, store.root)
        started = time.monotonic()
        while True:
            round_state = store.round(round_id)
            if round_state["status"] == "complete":
                selected_id = round_state["winner"]
                human_scores = json.loads(round_state["scores"] or "{}")
                break
            if config.wait_timeout_seconds and time.monotonic() - started > config.wait_timeout_seconds:
                raise TimeoutError(f"Preference round {round_id} is still pending. Labels remain in {store.root}.")
            time.sleep(3)
        model_id = bt.fit(store, task)
        model = store.model(model_id)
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
        if len(store.training_rows(task)) > (model["labels"] if model else 0):
            bt.fit(store, task)
            model_id, model = store.latest_model(task)
        if config.use_bt and model and model["labels"] >= config.min_bt_labels:
            scores = {key: float(np.mean([bt.score(model, r["features"]) for r in records]))
                      for key, (_, records) in recorded.items()}
            selected_id = _choose(scores, incumbent_id)
            method = "bt"
            feedback = f"Preference model version {model_id} selected this candidate from rollout features."
        else:
            scores = {key: candidate["score"] for key, (candidate, _) in recorded.items()}
            selected_id = _choose(scores, incumbent_id)
            method = "task_score"
        if not candidates and incumbent_id is not None:
            method = "incumbent"
            feedback = "All new candidates failed; retain this previously selected reward."
    predictions = {
        key: float(np.mean([bt.score(model, r["features"]) for r in records]))
        for key, (_, records) in recorded.items()
    } if model else {}
    winner = recorded[selected_id][0]
    result = {
        "bt_scores": predictions, "human_scores": human_scores,
        "task_scores": {key: entry["score"] for key, (entry, _) in recorded.items()},
        "round": round_id, "method": method, "model_id": model_id,
        "incumbent_id": incumbent_id, "selected_candidate_id": selected_id,
        "selected_response_id": winner["response_id"],
        "selected_origin_iteration": winner["iteration"],
        "incumbent_retained": selected_id == incumbent_id,
        "recorded_candidates": list(recorded),
    }
    Path(f"preference_selection_iter{iteration}.json").write_text(json.dumps(result, indent=2))
    logging.info("Preference selection: %s", result)
    return winner, feedback
