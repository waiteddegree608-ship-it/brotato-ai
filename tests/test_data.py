import csv
import hashlib
import json
from pathlib import Path
import unittest
from research.report import report

ROOT = Path(__file__).resolve().parents[1]


class DataTests(unittest.TestCase):
    def test_sessions(self):
        with (ROOT/"data/sessions.csv").open(encoding="utf8") as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),203)
        self.assertEqual(sum(int(r["events"]) for r in rows),42008)
        for row in rows:
            lines=(ROOT/"data/events"/(row["session"]+".jsonl")).read_text("utf8").splitlines()
            self.assertEqual(len(lines),int(row["events"]))
            for line in lines:
                self.assertNotIn("text",json.loads(line))

    def test_snapshot_fingerprints(self):
        with (ROOT/"history/manifest.csv").open(encoding="utf8") as f:
            for row in csv.DictReader(f):
                path=ROOT/"history/snapshots"/row["snapshot"]/row["filename"]
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),row["sha256"])

    def test_tables(self):
        self.assertEqual(report(),(ROOT/"docs/RESULTS.md").read_text("utf8"))
