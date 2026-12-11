"""Rescore selected historical policies using one frozen BT model per task.

Audit uses saved features only. --replay-missing runs checkpoint playback (not
training) in an isolated Isaac Gym package before writing plots and source data.
"""
import argparse
import csv
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys

import numpy as np

from preferences.bt import score
from preferences.tasks import profile


LABELS = {"base": "Base Eureka", "text": "Text-only", "pair": "Pairwise + text"}
COLORS = {"base": "#3478b8", "text": "#dd8a24", "pair": "#31947b"}


def read_db(folder, table):
    file = Path(folder) / "preferences.sqlite3"
    if not file.is_file():
        raise FileNotFoundError(f"Missing preference database: {file}")
    # Original datasets and BT models are strictly read-only.
    with sqlite3.connect(file.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        return [dict(row) for row in db.execute("SELECT * FROM " + table)]


def snapshot_model(root, output, task, spec):
    target = output / (task + "-model.json")
    if target.exists():
        frozen = json.loads(target.read_text())
        if frozen["id"] != spec["model_id"] or frozen["task"] != task:
            raise ValueError("Model manifest changed; choose a new output directory")
    else:
        models = read_db(root / spec["model_data"], "models")
        selected = [model for model in models if model["task"] == task and model["id"] == spec["model_id"]]
        if len(selected) != 1:
            raise ValueError(f"Cannot find model {spec['model_id']} for {task}")
        frozen = dict(selected[0], payload=json.loads(selected[0]["payload"]), database=spec["model_data"])
        target.write_text(json.dumps(frozen, indent=2))
    model = frozen["payload"]
    if model["schema"] != profile(task)["schema"]:
        raise ValueError(f"Model feature schema mismatch for {task}")
    width = 2 * len(profile(task)["features"]) + 2
    for key in ("mean", "scale", "weights"):
        array = np.asarray(model[key], dtype=float)
        if array.shape != (width,) or not np.isfinite(array).all():
            raise ValueError(f"Invalid model {key} for {task}")
    if np.any(np.asarray(model["scale"]) <= 0):
        raise ValueError("Model scales must be positive")
    return frozen


def resolve_saved_path(value, run_dirs):
    """Remap original absolute paths after folders were renamed or copied accounts."""
    path = Path(value)
    parts = path.parts
    for i, part in enumerate(parts):
        if re.match(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}", part):
            stamp = part[:19]
            matches = [run for run in run_dirs if run.name.startswith(stamp)]
            if len(matches) == 1:
                return matches[0].joinpath(*parts[i + 1:])
            if len(matches) > 1:
                raise ValueError(f"Ambiguous original run path: {value}")
    if path.exists():
        return path
    raise FileNotFoundError(f"Cannot resolve saved path: {value}")


def selected_iterations(run):
    if not run.is_dir():
        raise FileNotFoundError(run)
    log = (run / "eureka.log").read_text()
    entries = {}
    for i, response, origin in re.findall(
            r"Iteration (\d+): Selected generation (\d+) from iteration (\d+)", log):
        entries[int(i)] = dict(response_id=int(response), origin_iteration=int(origin), session=str(run))
    for file in run.glob("preference_selection_iter*.json"):
        iteration = int(re.search(r"iter(\d+)", file.name).group(1))
        selection = json.loads(file.read_text())
        entries[iteration] = dict(response_id=selection["selected_response_id"],
            origin_iteration=selection["selected_origin_iteration"], session=str(run), selection=selection)
    failed = {int(i) for i in re.findall(r"All candidates failed\. Inspect env_iter(\d+)_response", log)}
    return entries, failed


def stitch_sessions(sessions):
    merged, failures = {}, set()
    for run in sessions:
        entries, failed = selected_iterations(run)
        failures.update(failed)
        for iteration, entry in entries.items():
            if iteration in merged:
                previous = merged[iteration]
                old_id = previous.get("selection", {}).get("selected_candidate_id")
                new_id = entry.get("selection", {}).get("selected_candidate_id")
                if (old_id and new_id and old_id != new_id) or (
                        previous["response_id"], previous["origin_iteration"]) != (
                        entry["response_id"], entry["origin_iteration"]):
                    raise ValueError(f"Conflicting winners for iteration {iteration + 1}")
            # Later resume session supersedes the duplicate review boundary.
            merged[iteration] = entry
    return merged, failures - set(merged)


def records_for_winner(entry, rounds, trajectories, seeds, steps, task):
    selection = entry.get("selection")
    if not selection:
        return None
    identity = selection["selected_candidate_id"]
    ids = selection.get("trajectory_ids")
    if not ids:
        published = rounds.get(selection["round"], {})
        for participant in json.loads(published.get("participants") or "[]"):
            if participant["candidate_id"] == identity:
                ids = participant.get("trajectory_ids")
                break
    if ids:
        candidates = [trajectories[tid] for tid in ids]
    else:
        candidates = [row for row in trajectories.values() if row["candidate"] == identity]
    matched = []
    for seed in seeds:
        eligible = [row for row in candidates if row["task"] == task
                    and row["metadata"].get("schema") == profile(task)["schema"]
                    and row["metadata"].get("seed") == seed
                    and row["metadata"].get("max_steps") == steps
                    and row["metadata"].get("steps") == steps]
        if len(eligible) != 1:
            raise ValueError(f"Expected exactly one saved rollout for {identity}, seed {seed}; got {len(eligible)}")
        matched.append(dict(eligible[0], feature_source="saved_preference_rollout"))
    return matched


def checkpoint_for(entry, run_dirs, task):
    session = Path(entry["session"])
    code = session / f"env_iter{entry['origin_iteration'] - 1}_response{entry['response_id']}.py"
    log = code.with_suffix(".txt")
    if not code.is_file() or not log.is_file():
        raise FileNotFoundError(f"Missing selected reward or training log: {code}")
    paths = re.findall(r"^Network Directory:\s*(.+)$", log.read_text(), re.MULTILINE)
    if not paths:
        raise ValueError(f"Training log has no Network Directory: {log}")
    network = resolve_saved_path(paths[-1].strip(), run_dirs)
    best = network / f"{task}Qwen.pth"
    choices = list(network.glob("*.pth"))
    checkpoint = best if best.exists() else max(choices, key=lambda file: file.stat().st_mtime) if choices else None
    if checkpoint is None:
        raise FileNotFoundError(f"No selected-policy checkpoint in {network}")
    config = network.parent / "config.yaml"
    if not config.is_file():
        raise FileNotFoundError(f"Missing archived policy configuration: {config}")
    return code, checkpoint, config


def isolated_runtime(root, output):
    runtime = output / "runtime"
    package = runtime / "isaacgymenvs"
    if not package.exists():
        runtime.mkdir(exist_ok=True)
        shutil.copytree(root / "isaacgymenvs/isaacgymenvs", package,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        (runtime / "assets").symlink_to(root / "isaacgymenvs/assets", target_is_directory=True)
        # train.py locates the recorder relative to its own package path.
        (output / "eureka").symlink_to(root / "eureka", target_is_directory=True)
    return runtime


def replay(root, output, task, entry, run_dirs, seeds, steps, enabled):
    from preferences.artifacts import load_rollout
    code, checkpoint, config = checkpoint_for(entry, run_dirs, task)
    digest = hashlib.sha256(code.read_bytes() + config.read_bytes() + str(checkpoint).encode()
                            + str(checkpoint.stat().st_mtime_ns).encode()).hexdigest()[:16]
    records = []
    for seed in seeds:
        folder = output / "replays" / task / digest / f"seed-{seed}"
        try:
            metadata = load_rollout(folder, seed, steps, checkpoint, task)
        except (OSError, ValueError, KeyError, RuntimeError, EOFError):
            if not enabled:
                return None
            runtime = isolated_runtime(root, output)
            import yaml
            archived = yaml.safe_load(config.read_text())
            env_name = archived["task"]["env"]["env_name"].lower()
            if Path(env_name).name != env_name:
                raise ValueError("Invalid archived environment module name")
            shutil.copyfile(code, runtime / "isaacgymenvs/tasks" / (env_name + ".py"))
            folder.mkdir(parents=True, exist_ok=True)
            env = os.environ.copy()
            env["PYTHONPATH"] = str(runtime) + os.pathsep + str(root / "eureka") + os.pathsep + env.get("PYTHONPATH", "")
            command = [sys.executable, "-X", "faulthandler", "-u", str(runtime / "isaacgymenvs/train.py"),
                       "--config-path", str(config.parent), "--config-name", "config",
                       "test=True", "num_envs=1", "task.env.numEnvs=1", "train.params.config.num_actors=1",
                       "headless=True", "capture_video=False",
                       "++task.enableCameraSensors=True", "sim_device=cuda:0", "rl_device=cuda:0",
                       "graphics_device_id=0", f"checkpoint={json.dumps(str(checkpoint))}", f"seed={seed}",
                       "wandb_activate=False", f"+preference_task={task}",
                       f"+preference_record_dir={json.dumps(str(folder))}", f"+preference_steps={steps}",
                       f"hydra.run.dir={json.dumps(str(folder))}", "hydra.output_subdir=null", "hydra.job.chdir=False"]
            logging.info("Replaying %s candidate %s, seed %s", task, entry["response_id"], seed)
            with (folder / "playback.log").open("w") as log:
                result = subprocess.run(command, cwd=folder, env=env, stdout=log, stderr=log)
            try:
                metadata = load_rollout(folder, seed, steps, checkpoint, task)
            except Exception as error:
                raise RuntimeError(f"Playback failed (exit {result.returncode}). See {folder / 'playback.log'}: {error}") from error
        records.append(dict(id=f"replay-{digest}-{seed}", features=metadata["features"], metadata=metadata,
                            feature_source="checkpoint_replay", checkpoint=str(checkpoint)))
    return records


def write_csv(path, rows):
    if not rows:
        path.write_text("")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot_task(output, task, title, model, rows, seed_count):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.2, 5.1))
    fig.subplots_adjust(bottom=.23, left=.13, right=.97, top=.88)
    for method in LABELS:
        points = sorted([row for row in rows if row["task"] == task and row["method"] == method],
                        key=lambda row: row["iteration"])
        x = [row["iteration"] for row in points]
        y = [row.get("bt_mean", float("nan")) for row in points]
        ax.plot(x, y, marker="o", linewidth=2, markersize=5, label=LABELS[method], color=COLORS[method])
        ax.fill_between(x, [row.get("bt_min", float("nan")) for row in points],
                        [row.get("bt_max", float("nan")) for row in points], color=COLORS[method], alpha=.10)
    ax.set(title=title + " — final BT model", xlabel="Eureka iteration", ylabel="BT score (fixed model utility)")
    ax.set_xticks(sorted({row["iteration"] for row in rows if row["task"] == task}))
    ax.grid(axis="y", alpha=.2)
    for spine in ("right", "top"):
        ax.spines[spine].set_visible(False)
    ax.legend(frameon=False)
    missing = [str(row["iteration"]) for row in rows if row["task"] == task and row["method"] == "text" and row["status"] == "no_valid_policy"]
    note = f"Frozen model {model['id']} · {seed_count} rollout seeds · shading: seed range, not confidence interval"
    if missing:
        note += "\nText-only: no valid selected policy at iterations " + ", ".join(missing)
    fig.text(.5, .025, note, ha="center", fontsize=8)
    name = "humanoid" if task == "Humanoid" else "door_closing"
    fig.savefig(output / (name + "_bt_scores.png"), dpi=220)
    fig.savefig(output / (name + "_bt_scores.pdf"))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--audit", action="store_true", help="Report feature availability without GPU playback or plotting")
    parser.add_argument("--replay-missing", action="store_true", help="Requires an allocated GPU and Isaac Gym environment")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    root = args.root.resolve()
    config_file = args.manifest or root / "eureka/cfg/bt_comparison.json"
    config = json.loads(config_file.read_text())
    output = (args.output or root / "bt-comparison").resolve()
    output.mkdir(parents=True, exist_ok=True)
    config_snapshot = output / "comparison_manifest.json"
    if config_snapshot.exists() and json.loads(config_snapshot.read_text()) != config:
        raise ValueError("Comparison settings changed; use a new output directory")
    config_snapshot.write_text(json.dumps(config, indent=2))
    run_root = root / "eureka/outputs/eureka"
    run_dirs = [path for path in run_root.iterdir() if path.is_dir()]
    rows, seed_rows, frozen_models, missing = [], [], {}, []
    for task, spec in config["tasks"].items():
        frozen = snapshot_model(root, output, task, spec)
        frozen_models[task] = frozen
        trajectories, rounds = {}, {}
        for dataset in spec["feature_data"]:
            for record in read_db(root / dataset, "trajectories"):
                record["metadata"] = json.loads(record["metadata"])
                record["features"] = json.loads(record["features"])
                record["dataset"] = dataset
                trajectories[record["id"]] = record
            rounds.update({row["id"]: row for row in read_db(root / dataset, "rounds")})
        for method, sessions in spec["runs"].items():
            selected, failed = stitch_sessions([run_root / name for name in sessions])
            for iteration in range(config["iterations"]):
                row = dict(task=task, method=method, iteration=iteration + 1, model_id=frozen["id"])
                if iteration not in selected:
                    if iteration not in failed:
                        raise ValueError(f"Missing selection with no failure record: {task} {method} iteration {iteration+1}")
                    rows.append(dict(row, status="no_valid_policy"))
                    continue
                entry = selected[iteration]
                row.update(response_id=entry["response_id"], origin_iteration=entry["origin_iteration"],
                           session=entry["session"], candidate_id=entry.get("selection", {}).get("selected_candidate_id", ""))
                records = records_for_winner(entry, rounds, trajectories, config["seeds"], config["steps"], task)
                if records is None:
                    records = replay(root, output, task, entry, run_dirs, config["seeds"], config["steps"],
                                     args.replay_missing and not args.audit)
                if records is None:
                    row["status"] = "needs_checkpoint_replay"
                    missing.append(row)
                else:
                    values = []
                    model = frozen["payload"]
                    for record in records:
                        feature = np.asarray(record["features"], dtype=float)
                        if feature.shape != np.asarray(model["mean"]).shape or not np.isfinite(feature).all():
                            raise ValueError(f"Invalid features: {record['id']}")
                        if not np.isclose(float(record["metadata"]["dt"]), spec["dt"], atol=1e-6, rtol=0):
                            raise ValueError(f"Mismatched simulation timestep: {record['id']}")
                        value = score(model, feature)
                        values.append(value)
                        seed_rows.append(dict(row, seed=record["metadata"]["seed"], steps=config["steps"], bt_score=value,
                            trajectory_id=record["id"], feature_source=record["feature_source"],
                            max_abs_standardized_feature=float(np.max(np.abs((feature-model["mean"])/model["scale"])))))
                    row.update(status="scored", bt_mean=float(np.mean(values)), bt_min=float(np.min(values)), bt_max=float(np.max(values)))
                rows.append(row)
    write_csv(output / "iteration_scores.csv", rows)
    write_csv(output / "rollout_scores.csv", seed_rows)
    write_csv(output / "missing_features.csv", missing)
    logging.info("Scored %s selections; %s need checkpoint replay; %s have no valid policy",
                 sum(row["status"] == "scored" for row in rows), len(missing),
                 sum(row["status"] == "no_valid_policy" for row in rows))
    if args.audit:
        return
    if missing:
        raise RuntimeError("Baseline rollout features are missing. Run --replay-missing on an allocated GPU; no incomplete charts were produced.")
    for task, spec in config["tasks"].items():
        plot_task(output, task, spec["title"], frozen_models[task], rows, len(config["seeds"]))
    logging.info("Saved both PNG/PDF plots, per-iteration/per-seed CSVs, and frozen model parameters to %s", output)


if __name__ == "__main__":
    main()
