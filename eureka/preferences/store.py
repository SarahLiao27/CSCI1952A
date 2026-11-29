"""Shared, transactional preference dataset. Videos and transitions live beside it."""
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path


FEATURE_SCHEMA = "humanoid-root-v2"


class Store:
    def __init__(self, root):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS rounds (
                    id TEXT PRIMARY KEY, task TEXT NOT NULL, iteration INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending', winner TEXT,
                    created TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS trajectories (
                    id TEXT PRIMARY KEY, candidate TEXT NOT NULL, task TEXT NOT NULL,
                    video TEXT NOT NULL, transitions TEXT NOT NULL, features TEXT NOT NULL,
                    metadata TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS pairs (
                    id INTEGER PRIMARY KEY, round_id TEXT NOT NULL,
                    a TEXT NOT NULL, b TEXT NOT NULL, UNIQUE(round_id, a, b)
                );
                CREATE TABLE IF NOT EXISTS votes (
                    id INTEGER PRIMARY KEY, pair_id INTEGER NOT NULL,
                    annotator TEXT NOT NULL, choice TEXT NOT NULL, comment TEXT NOT NULL,
                    created TEXT DEFAULT CURRENT_TIMESTAMP, UNIQUE(pair_id, annotator)
                );
                CREATE TABLE IF NOT EXISTS models (
                    id INTEGER PRIMARY KEY, task TEXT NOT NULL, payload TEXT NOT NULL,
                    created TEXT DEFAULT CURRENT_TIMESTAMP
                );
            """)

    @contextmanager
    def connect(self):
        # Rollback journal supports a shared Oscar filesystem. No WAL sidecar.
        db = sqlite3.connect(str(self.root / "preferences.sqlite3"), timeout=30)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def register_trajectory(self, record):
        with self.connect() as db:
            db.execute(
                "INSERT INTO trajectories VALUES (?,?,?,?,?,?,?)",
                (record["id"], record["candidate"], record["task"], record["video"],
                 record["transitions"], json.dumps(record["features"]),
                 json.dumps(record["metadata"])),
            )

    def create_round(self, round_id, task, iteration, pairs):
        if not pairs:
            raise ValueError("At least one trajectory pair is required")
        with self.connect() as db:
            db.execute("INSERT INTO rounds(id,task,iteration) VALUES (?,?,?)",
                       (round_id, task, iteration))
            db.executemany("INSERT INTO pairs(round_id,a,b) VALUES (?,?,?)",
                           [(round_id, a, b) for a, b in pairs])

    def vote(self, pair_id, annotator, choice, comment):
        if choice not in ("a", "b", "tie"):
            raise ValueError("Choose a, b, or tie")
        if not annotator.strip() or len(annotator) > 100 or len(comment) > 4000:
            raise ValueError("Supply a reviewer ID and a comment of at most 4,000 characters")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT r.status FROM pairs p JOIN rounds r ON r.id=p.round_id WHERE p.id=?",
                (pair_id,),
            ).fetchone()
            if row is None or row["status"] != "pending":
                raise ValueError("This comparison is closed or does not exist")
            db.execute(
                """INSERT INTO votes(pair_id,annotator,choice,comment) VALUES (?,?,?,?)
                   ON CONFLICT(pair_id,annotator) DO UPDATE SET
                   choice=excluded.choice,comment=excluded.comment,created=CURRENT_TIMESTAMP""",
                (pair_id, annotator.strip(), choice, comment.strip()),
            )

    def finish_round(self, round_id):
        with self.connect() as db:
            # Block votes while we check completeness and close the round.
            db.execute("UPDATE rounds SET status=status WHERE id=?", (round_id,))
            pairs = db.execute("SELECT * FROM pairs WHERE round_id=?", (round_id,)).fetchall()
            if not pairs:
                raise ValueError("Round not found")
            scores, counts = {}, {}
            for pair in pairs:
                votes = db.execute("SELECT choice FROM votes WHERE pair_id=?",
                                   (pair["id"],)).fetchall()
                if not votes:
                    raise ValueError("Label every comparison before finishing")
                for side in ("a", "b"):
                    candidate = db.execute("SELECT candidate FROM trajectories WHERE id=?",
                                           (pair[side],)).fetchone()["candidate"]
                    scores.setdefault(candidate, 0.0)
                    counts.setdefault(candidate, 0)
                    # Each pair receives equal weight, regardless of reviewer count.
                    scores[candidate] += sum(
                        0.5 if v["choice"] == "tie" else float(v["choice"] == side)
                        for v in votes
                    ) / len(votes)
                    counts[candidate] += 1
            winner = max(sorted(scores), key=lambda c: scores[c] / counts[c])
            db.execute("UPDATE rounds SET status='complete',winner=? WHERE id=?",
                       (winner, round_id))
            return winner

    def round(self, round_id):
        with self.connect() as db:
            row = db.execute("SELECT * FROM rounds WHERE id=?", (round_id,)).fetchone()
            return dict(row) if row else None

    def trajectory(self, trajectory_id):
        with self.connect() as db:
            row = db.execute("SELECT * FROM trajectories WHERE id=?", (trajectory_id,)).fetchone()
            if row is None:
                return None
            record = dict(row)
            record["features"] = json.loads(record["features"])
            record["metadata"] = json.loads(record["metadata"])
            return record

    def training_rows(self, task):
        with self.connect() as db:
            rows = db.execute(
                """SELECT a.features fa,b.features fb,v.choice,a.metadata ma,b.metadata mb
                   FROM votes v JOIN pairs p ON p.id=v.pair_id
                   JOIN rounds r ON r.id=p.round_id
                   JOIN trajectories a ON a.id=p.a JOIN trajectories b ON b.id=p.b
                   WHERE r.task=? AND r.status='complete' ORDER BY v.id""", (task,)
            ).fetchall()
            return [dict(row) for row in rows if
                    json.loads(row["ma"]).get("schema") == FEATURE_SCHEMA and
                    json.loads(row["mb"]).get("schema") == FEATURE_SCHEMA]

    def latest_model(self, task):
        with self.connect() as db:
            rows = db.execute("SELECT id,payload FROM models WHERE task=? ORDER BY id DESC",
                              (task,)).fetchall()
            for row in rows:
                payload = json.loads(row["payload"])
                if payload.get("schema") == FEATURE_SCHEMA:
                    return row["id"], payload
            return None, None
