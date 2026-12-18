"""Fast regression and guard tests. There is no optimizer call in this suite."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import run
from driver import refit, replica_worker
from prepare.run import build


class Workflow(TestCase):
    def setUp(self):
        space = TemporaryDirectory()
        self.addCleanup(space.cleanup)
        self.work = Path(space.name)
        self.spin = self.work / "spin"
        self.results = HERE / "benchmark/results"

    def test_historical_csv_rounding(self):
        # Run the actual two CSV reads and all original input digest checks.
        build(HERE.parent, self.work)
        nearby = pd.read_csv(self.work / "nearby.csv", dtype=str)
        row = nearby[(nearby.source_set == "60") & (nearby.phi_deg == "97.5")]
        self.assertEqual(row.xsec_diff_err.item(), "3.036445290137796e-05")
        terms = pd.read_csv(self.work / "local_terms.csv", dtype=str).set_index("Set #")
        self.assertEqual(terms.at["56", "Pred dvcs Std"], "2.1597340302282732e-05")
        self.assertEqual(terms.at["13", "Pred ReE"], "-1.9268862923383716")
        self.assertEqual(terms.at["8", "Pred ReHt"], "-2.5230773025751114")

    def test_replay_never_fits(self):
        (self.spin / "results").mkdir(parents=True)
        with mock.patch.object(run, "invoke") as cmd:
            run.replay(self.spin)
        self.assertEqual([c.args for c in cmd.call_args_list], [
            ("summarize.py",), ("ratios.py",), ("paired_table.py",),
            ("replicas.py", "report"), ("warm.py", "report"), ("audit.py",),
            ("verify.py",), ("figures.py",)])
        self.assertTrue(all(c.kwargs == dict(cwd=self.spin) for c in cmd.call_args_list))

    def test_report_is_read_only_for_optimization(self):
        with mock.patch.object(run, "invoke") as cmd:
            self.assertTrue(run.refit(self.work, SimpleNamespace(mode="report", jobs=1)))
        self.assertEqual([c.args[-1] for c in cmd.call_args_list], ["finish"])

    def test_production_needs_an_intact_pilot(self):
        p = self.work / "checkpoints"
        p.mkdir()
        args = SimpleNamespace(mode="production", jobs=1, approve="wrong")
        with mock.patch.object(run, "invoke") as cmd:
            with self.assertRaises(SystemExit):
                run.refit(self.work, args)
            (self.work / "central_checks").mkdir()
            (self.work / "central_checks/claims.csv").write_text("checked\n")
            (self.work / "run.json").write_text("{}")
            for name in ("central.json", "pilot.json", "pilot.csv", "sensitivity.csv"):
                (p / name).write_text("example\n")
            with self.assertRaises(SystemExit):
                run.refit(self.work, args)
            args.approve = run.approval(self.work)
            (p / "sensitivity.csv").write_text("changed\n")
            with self.assertRaises(SystemExit):
                run.refit(self.work, args)
            cmd.assert_not_called()
            args.approve = run.approval(self.work)
            self.assertTrue(run.refit(self.work, args))
            self.assertEqual([c.args[-1] for c in cmd.call_args_list],
                             ["conditional", "continued", "finish"])

    def test_run_directories_are_isolated(self):
        (self.work / "unrelated").write_text("existing")
        with self.assertRaises(SystemExit):
            run.prepare(self.work, "refit", "abc")
        self.assertEqual((self.work / "unrelated").read_text(), "existing")
        run.write_json(self.work / "run.json", dict(family="replay", source_sha256="abc"))
        for family, key in [("refit", "abc"), ("replay", "changed")]:
            with self.assertRaises(SystemExit):
                run.prepare(self.work, family, key)

    def test_saved_statistics(self):
        def norm2(h):
            return np.trapezoid(h**2, dx=1/300, axis=-1).sum()
        reference = pd.read_csv(self.results / "spin_both_curves.csv").Hplus.to_numpy().reshape(6, 301)
        for name, expected, start in [("conditional", 2.203052255, 0), ("continued", 3.281033967, -3)]:
            with np.load(self.results / (name + "_replicas.npz"), allow_pickle=False) as f:
                np.testing.assert_array_equal(f["index"], np.arange(start, 32))
                h = f["Hplus"][f["index"] >= 0]
                self.assertEqual(h.shape, (32, 6, 301))
                self.assertAlmostEqual(100*np.sqrt(norm2(h.std(0, ddof=1))/norm2(reference)), expected, 7)

    def test_resume_and_corruption(self):
        (self.spin / "inputs").mkdir(parents=True)
        runner = refit.Refit(self.work, jobs=1)
        runner.context = "mock"
        folder = runner.ck / "conditional"
        folder.mkdir()
        with np.load(self.results / "conditional_replicas.npz", allow_pickle=False) as z:
            def saved(i):
                return tuple(z[k][i] for k in replica_worker.CONDITIONAL)
            replica_worker.save(folder, "conditional", runner.context, saved(0))
            def fill(tag, todo):
                self.assertEqual(todo, [15])
                replica_worker.save(folder, tag, runner.context, saved(15))
            with mock.patch.object(runner, "group", side_effect=fill) as group:
                for _ in range(2):
                    self.assertEqual(set(runner.draws("conditional", [0, 15])), {0, 15})
                self.assertEqual(group.call_count, 1)
        state = folder / "0/state.npz"
        state.write_bytes(state.read_bytes() + b"damage")
        with self.assertRaises(ValueError):
            runner.draws("conditional", [0])

    def test_packed_ensembles_match_originals(self):
        (self.spin / "inputs").mkdir(parents=True)
        runner = refit.Refit(self.work, jobs=1)
        for tag in refit.ENSEMBLES:
            name = tag + "_replicas.npz"
            with np.load(self.results / name, allow_pickle=False) as z:
                expected = dict(z)
            def load(case, index):
                self.assertEqual(case, tag)
                pos, = np.flatnonzero(expected["index"] == index)
                return {k:a[pos] for k, a in expected.items()}
            with mock.patch.object(runner, "load", side_effect=load):
                runner.pack(tag)
            with np.load(runner.results / name, allow_pickle=False) as actual:
                for key, arr in expected.items():
                    np.testing.assert_array_equal(actual[key], arr)

    def test_bind_rejects_changed_input(self):
        (self.spin / "inputs").mkdir(parents=True)
        path = self.spin / "inputs/example"
        path.write_bytes(b"saved")
        runner = refit.Refit(self.work, jobs=1)
        runner.bind("central")
        runner.bind("central")
        path.write_bytes(b"new")
        with self.assertRaises(ValueError):
            runner.bind("pilot")
