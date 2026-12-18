"""Bookkeeping tests. Synthetic metrics here do not substitute for historical checks."""
import csv
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run as replay
from builder import build

def fixture():
    return {"table_iii": dict(status="METRICS_RECOMPUTED", n_retained=24,
            accepted_count_agrees=True, disagree_at_printed_precision=[],
            recomputed_pct={k: float(v) for k, v in replay.III.items()}),
            "table_vii": {"rows": [
                dict(CFF=k[0], PDF=k[1], source="weights + geometry",
                     **dict(zip(("Hobs_pct", "A_pct", "B_pct", "Hgrid_pct"), map(float, values))))
                for k, values in replay.VII.items()]}}


class TestReplay(unittest.TestCase):
    def test_figure_order(self):
        self.assertEqual(set(range(1, 12)) - set(replay.V8_TO_V9.values()), {1, 6, 8})
        self.assertEqual([replay.FIGURES[i - 1] for i in replay.V8_TO_V9.values()],
                         ["FiLM_block", "GPD_extraction", "fig01_exact_closure",
                          "fig02_exact_surface", "fig03_exact_noisy", "spin_data",
                          "projection", "distributions"])

    def test_no_recovery_claim_with_summary_only(self):
        res = replay.tables(fixture(), False)
        self.assertIn("summary arithmetic", res["III"])
        self.assertIn("two from scores", res["VII"])

    def test_reject_wrong_count(self):
        data = fixture()
        data["table_iii"]["n_retained"] = 23
        with self.assertRaises(ValueError):
            replay.tables(data, True)

    def test_reject_score_only_joint_rows(self):
        data = fixture()
        data["table_vii"]["rows"][1]["source"] = "scores plus analytic truth"
        with self.assertRaises(ValueError):
            replay.tables(data, True)

    def test_preserve_rounding(self):
        data = fixture()
        val = data["table_vii"]["rows"][0]
        val["A_pct"] = 0.48476743394408883
        replay.tables(data, True)
        val["A_pct"] = 0.49
        with self.assertRaises(ValueError):
            replay.tables(data, True)

    def test_no_overwriting_prior_output(self):
        with tempfile.TemporaryDirectory() as d, patch.object(sys, "argv", ["run.py", "--out", d]):
            with patch.object(replay, "run") as launch, self.assertRaises(SystemExit):
                replay.main()
            launch.assert_not_called()

    def test_no_fit_options(self):
        with patch.object(sys, "argv", ["run.py", "production"]), patch.object(replay, "run") as launch:
            with self.assertRaises(SystemExit):
                replay.main()
            launch.assert_not_called()

    def test_fig8_from_benchmarks(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            source = replay.ROOT / "prc_v8/benchmark/results"
            build(source, out)
            with (out / "comparison_cffs.csv").open() as f:
                data = list(csv.DictReader(f))
            self.assertEqual(len(data), 160)
            self.assertTrue(all(float(r["ImH_v7"]) < 0 < float(r["ImH"]) for r in data))
            self.assertEqual(len(replay.rows(out / "comparison_lu.csv")), 24)
            with self.assertRaises(FileExistsError):
                build(source, out)

if __name__ == "__main__":
    unittest.main()
