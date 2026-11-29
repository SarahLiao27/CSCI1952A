import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from preferences.store import FEATURE_SCHEMA, Store
from preferences.workflow import select


class IncumbentTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        previous = Path.cwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, previous)
        self.config = SimpleNamespace(
            mode="every_n", every_n=1, max_candidates=3, seeds=[123, 456],
            rollout_steps=300, graphics_device_id=0, include_previous_winner=True,
            use_bt=False, min_bt_labels=6, wait_timeout_seconds=0, data_dir=str(self.root / "data"),
        )
        self.store = Store(self.config.data_dir)
        self.recorded_ids = []
        self.wanted = None
        self.finish = True

    def candidates(self, count=3):
        return [{
            "response_id": i, "score": float(10-i), "correlation": 0,
            "code_path": str(self.root / f"reward{i}.py"), "log_path": "unused",
            "content": f"metrics {i}", "response_text": f"original response {i}",
        } for i in range(count)]

    def record(self, config, store, candidate, *args):
        candidate = dict(candidate)
        records = []
        self.recorded_ids.append(candidate["candidate_id"])
        for seed in config.seeds:
            tid = f"{candidate['candidate_id']}-seed-{seed}"
            record = store.trajectory(tid)
            if record is None:
                record = {
                    "id": tid, "candidate": candidate["candidate_id"], "task": "Humanoid",
                    "video": tid + ".mp4", "transitions": tid + ".npz",
                    "features": [float(candidate["response_id"])] * 18,
                    "metadata": {"schema": FEATURE_SCHEMA},
                }
                store.register_trajectory(record)
            records.append(record)
        candidate["checkpoint"] = "saved-checkpoint.pth"
        candidate["trajectory_ids"] = [r["id"] for r in records]
        return candidate, records

    def round(self, store, round_id):
        state = self.original_round(store, round_id)
        if state and state["status"] == "pending" and self.finish:
            with store.connect() as db:
                pairs = db.execute("SELECT * FROM pairs WHERE round_id=?", (round_id,)).fetchall()
            for pair in pairs:
                a = store.trajectory(pair["a"])["candidate"]
                b = store.trajectory(pair["b"])["candidate"]
                choice = "a" if a == self.wanted else "b" if b == self.wanted else "tie"
                store.vote(pair["id"], "reviewer", choice, "Comment on posture")
            store.finish_round(round_id)
            state = self.original_round(store, round_id)
        return state

    def choose(self, iteration, candidates, incumbent=None):
        return select(self.config, iteration, candidates, "task.py", "/isaac",
                      "Humanoid", "Qwen", "run", incumbent=incumbent)[0]

    def patches(self):
        self.original_round = Store.round
        return patch.object(Store, "round", lambda store, round_id: self.round(store, round_id)), patch(
            "preferences.workflow._record_candidate", side_effect=self.record)

    def test_six_then_twelve_pairs_and_incumbent_wins_tie(self):
        rounds, recording = self.patches()
        with rounds, recording:
            first = self.choose(0, self.candidates())
            with self.store.connect() as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM pairs").fetchone()[0], 6)
            second = self.choose(1, self.candidates(), first)
            self.assertEqual(second["candidate_id"], first["candidate_id"])
            self.assertEqual(second["response_text"], first["response_text"])
            with self.store.connect() as db:
                round_state = db.execute("SELECT * FROM rounds WHERE iteration=2").fetchone()
                self.assertEqual(db.execute("SELECT COUNT(*) FROM pairs WHERE round_id=?",
                                            (round_state["id"],)).fetchone()[0], 12)
            result = json.loads(Path("preference_selection_iter1.json").read_text())
            self.assertTrue(result["incumbent_retained"])
            self.assertEqual(result["selected_origin_iteration"], 1)
            self.assertEqual(len(result["human_scores"]), 4)

    def test_challenger_can_replace_incumbent_and_fewer_candidates_work(self):
        rounds, recording = self.patches()
        with rounds, recording:
            first = self.choose(0, self.candidates())
            self.wanted = "run-iteration-002-" + FEATURE_SCHEMA + "-candidate-001"
            winner = self.choose(1, self.candidates(2), first)
            self.assertEqual(winner["candidate_id"], self.wanted)
            self.assertEqual(winner["iteration"], 2)
            with self.store.connect() as db:
                pairs = db.execute(
                    "SELECT COUNT(*) FROM pairs p JOIN rounds r ON r.id=p.round_id WHERE iteration=2"
                ).fetchone()[0]
            self.assertEqual(pairs, 6)

    def test_pending_resume_keeps_original_participants(self):
        rounds, recording = self.patches()
        with rounds, recording:
            first = self.choose(0, self.candidates())
            self.finish = False
            self.config.wait_timeout_seconds = 0.000001
            with self.assertRaises(TimeoutError):
                self.choose(1, self.candidates(), first)
            with self.store.connect() as db:
                before = [tuple(r) for r in db.execute("SELECT * FROM pairs ORDER BY id")]
            self.finish = True
            self.config.wait_timeout_seconds = 0
            winner = self.choose(1, self.candidates(1), None)
            self.assertEqual(winner["candidate_id"], first["candidate_id"])
            with self.store.connect() as db:
                after = [tuple(r) for r in db.execute("SELECT * FROM pairs ORDER BY id")]
            self.assertEqual(before, after)

    def test_no_new_candidates_and_disabled_filter(self):
        rounds, recording = self.patches()
        with rounds, recording:
            first = self.choose(0, self.candidates())
            winner = self.choose(1, [], first)
            self.assertEqual(winner["candidate_id"], first["candidate_id"])
            result = json.loads(Path("preference_selection_iter1.json").read_text())
            self.assertEqual(result["method"], "incumbent")
            self.config.include_previous_winner = False
            winner = self.choose(2, self.candidates(1), first)
            self.assertEqual(winner["iteration"], 3)

    def test_task_and_bt_ties_keep_incumbent(self):
        rounds, recording = self.patches()
        with rounds, recording:
            first = self.choose(0, self.candidates())
            self.config.mode = "bt"
            self.config.use_bt = False
            winner = self.choose(1, self.candidates(), first)
            self.assertEqual(winner["candidate_id"], first["candidate_id"])
            self.config.use_bt = True
            # Initial tied labels fit a zero-weight BT model.
            winner = self.choose(2, self.candidates(), first)
            self.assertEqual(winner["candidate_id"], first["candidate_id"])
            self.assertEqual(json.loads(Path("preference_selection_iter2.json").read_text())["method"], "bt")
            models = set()
            def favor_feature(model, features):
                models.add(id(model))
                return features[0]
            with patch("preferences.workflow.bt.score", side_effect=favor_feature):
                winner = self.choose(3, self.candidates(), first)
            self.assertEqual(winner["response_id"], 2)
            self.assertEqual(winner["iteration"], 4)
            self.assertEqual(len(models), 1)

    def test_missing_incumbent_artifact_is_actionable(self):
        rounds, recording = self.patches()
        with rounds, recording:
            first = self.choose(0, self.candidates())
            def missing(config, store, candidate, *args):
                if candidate["candidate_id"] == first["candidate_id"]:
                    raise FileNotFoundError("missing policy.pth")
                return self.record(config, store, candidate, *args)
            with patch("preferences.workflow._record_candidate", side_effect=missing):
                with self.assertRaisesRegex(RuntimeError, "resume the saved preference boundary"):
                    self.choose(1, self.candidates(), first)

    def test_legacy_schema_migration_preserves_existing_rounds(self):
        root = self.root / "legacy"
        root.mkdir()
        with sqlite3.connect(root / "preferences.sqlite3") as db:
            db.execute("""CREATE TABLE rounds (
                id TEXT PRIMARY KEY,task TEXT NOT NULL,iteration INTEGER NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',winner TEXT,
                created TEXT DEFAULT CURRENT_TIMESTAMP)""")
            db.execute("INSERT INTO rounds(id,task,iteration,status,winner) VALUES ('old','Humanoid',1,'complete','winner')")
        store = Store(root)
        self.assertEqual(store.round("old")["winner"], "winner")
        self.assertIsNone(store.round("old")["participants"])
        self.assertEqual(store.finish_round("old"), "winner")


if __name__ == "__main__":
    unittest.main()
