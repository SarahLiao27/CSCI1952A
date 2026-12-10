"""Shared, transactional preference dataset. Videos and transitions live beside it."""
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from .tasks import schema_for_task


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
                CREATE TABLE IF NOT EXISTS text_comments (
                    round_id TEXT NOT NULL, annotator TEXT NOT NULL, comment TEXT NOT NULL,
                    created TEXT DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY(round_id, annotator)
                );
            """)

            # Existing shared datasets retain their rounds, votes, and models.
            db.execute("BEGIN IMMEDIATE")
            columns = {row["name"] for row in db.execute("PRAGMA table_info(rounds)")}
            for name in ("incumbent", "participants", "scores"):
                if name not in columns:
                    db.execute(f"ALTER TABLE rounds ADD COLUMN {name} TEXT")
            if "mode" not in columns:
                db.execute("ALTER TABLE rounds ADD COLUMN mode TEXT NOT NULL DEFAULT 'pairwise'")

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

    def create_round(self, round_id, task, iteration, pairs, incumbent=None, participants=None):
        if not pairs:
            raise ValueError("At least one trajectory pair is required")
        with self.connect() as db:
            db.execute(
                "INSERT INTO rounds(id,task,iteration,incumbent,participants) VALUES (?,?,?,?,?)",
                (round_id, task, iteration, incumbent,
                 json.dumps(participants) if participants is not None else None),
            )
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

    def create_text_round(self, round_id, task, iteration, participant):
        """Publish the task-selected policy before accepting any human feedback."""
        with self.connect() as db:
            db.execute(
                """INSERT INTO rounds(id,task,iteration,mode,winner,participants)
                   VALUES (?,?,?,'text',?,?)""",
                (round_id, task, iteration, participant["candidate_id"], json.dumps([participant])),
            )

    def save_text(self, round_id, annotator, comment):
        if (not isinstance(annotator, str) or not annotator.strip() or len(annotator) > 100
                or not isinstance(comment, str) or not comment.strip() or len(comment) > 4000):
            raise ValueError("Enter a reviewer ID and feedback of 1–4000 characters")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT mode,status FROM rounds WHERE id=?", (round_id,)).fetchone()
            if row is None or row["mode"] != "text" or row["status"] != "pending":
                raise ValueError("Text review is closed or does not exist")
            db.execute(
                """INSERT INTO text_comments(round_id,annotator,comment) VALUES (?,?,?)
                   ON CONFLICT(round_id,annotator) DO UPDATE SET
                   comment=excluded.comment,created=CURRENT_TIMESTAMP""",
                (round_id, annotator.strip(), comment.strip()),
            )

    def text_comments(self, round_id):
        with self.connect() as db:
            return [dict(row) for row in db.execute(
                "SELECT * FROM text_comments WHERE round_id=? ORDER BY annotator", (round_id,))]

    def finish_round(self, round_id):
        with self.connect() as db:
            # Block votes while we check completeness and close the round.
            db.execute("UPDATE rounds SET status=status WHERE id=?", (round_id,))
            round_state = db.execute("SELECT * FROM rounds WHERE id=?", (round_id,)).fetchone()
            if round_state is not None and round_state["status"] == "complete":
                return round_state["winner"]
            if round_state is not None and round_state["mode"] == "text":
                if not db.execute("SELECT 1 FROM text_comments WHERE round_id=?", (round_id,)).fetchone():
                    raise ValueError("Save textual feedback before finishing")
                db.execute("UPDATE rounds SET status='complete' WHERE id=?", (round_id,))
                return round_state["winner"]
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
            scores = {candidate: total / counts[candidate] for candidate, total in scores.items()}
            best = max(scores.values())
            tied = sorted(candidate for candidate, value in scores.items()
                          if abs(value - best) <= 1e-12)
            incumbent = round_state["incumbent"]
            winner = incumbent if incumbent in tied else tied[0]
            db.execute("UPDATE rounds SET status='complete',winner=?,scores=? WHERE id=?",
                       (winner, json.dumps(scores), round_id))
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
                    json.loads(row["ma"]).get("schema") == schema_for_task(task) and
                    json.loads(row["mb"]).get("schema") == schema_for_task(task)]

    def latest_model(self, task):
        with self.connect() as db:
            rows = db.execute("SELECT id,payload FROM models WHERE task=? ORDER BY id DESC",
                              (task,)).fetchall()
            for row in rows:
                payload = json.loads(row["payload"])
                if payload.get("schema") == schema_for_task(task):
                    return row["id"], payload
            return None, None

    def model(self, model_id):
        with self.connect() as db:
            row = db.execute("SELECT payload FROM models WHERE id=?", (model_id,)).fetchone()
            return json.loads(row["payload"]) if row else None
