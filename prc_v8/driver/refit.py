"""Staged, restartable v8 downstream optimization in a private local work tree.

Use central, then pilot. Review pilot.csv and sensitivity.csv before explicitly
requesting conditional and continued. Finish reads both ensembles without fitting.
"""
import argparse
import csv
import fcntl
import hashlib
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
for key in ("PYTHONHOME", "PYTHONPATH", "PYTHONOPTIMIZE"):
    os.environ.pop(key, None)
os.environ.update(MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")

import numpy as np
import pandas as pd
import scipy

ROOT = Path(__file__).resolve().parent
WORKER = ROOT / "replica_worker.py"
BRANCHES = ("both", "profile", "hold", "wide", "axial", "narrow", "short", "onlyH", "pauli")
PILOT = {"conditional": (0, 15, 31), "continued": (-3, -2, -1, 0, 15, 31),
         "extended": (-1, 0, 15, 31)}
ENSEMBLES = {"conditional": range(32), "continued": range(-3, 32)}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def publish(path, data):
    """Atomically replace a single file on the same filesystem."""
    with TemporaryDirectory(dir=path.parent) as tmp:
        pending = Path(tmp) / "new"
        pending.write_bytes(data)
        pending.replace(path)


def record(path, obj):
    publish(path, (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode())


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def norm(curves):
    return np.sqrt(np.trapezoid(curves**2, dx=1/300, axis=-1).sum())


class Refit:
    def __init__(self, work, jobs):
        self.work = work
        self.jobs = jobs
        self.spin = work / "spin"
        self.logs = work / "logs"
        self.ck = work / "checkpoints"
        self.results = self.spin / "results"
        self.note = self.spin / "note"
        for folder in (self.logs, self.ck, self.results, self.note):
            folder.mkdir(exist_ok=True)
        self.manifest = self.ck / "inputs.json"
        self.pilot = self.ck / "pilot.json"

    def inputs(self):
        paths = list(self.spin.glob("*.py")) + list((self.spin / "inputs").rglob("*"))
        return dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                    pandas=pd.__version__, driver=sha(Path(__file__)), worker=sha(WORKER),
                    files={str(f.relative_to(self.spin)):sha(f) for f in paths if f.is_file()})

    def bind(self, stage):
        if self.manifest.exists():
            if self.inputs() != json.loads(self.manifest.read_text()):
                raise ValueError("Code, inputs or environment changed. Use a new work directory.")
        else:
            if stage != "central" or any(self.results.iterdir()) or any(self.note.iterdir()):
                raise ValueError("Start at central with empty results and note directories.")
            if any((self.ck / t).exists() for t in (*PILOT, "central.json", "pilot.json")):
                raise ValueError("Existing checkpoints have no input manifest")
            record(self.manifest, self.inputs())

    def run(self, name, tree, commands):
        trace = self.logs / (name + ".log")
        print("Running", name, "log", trace, flush=True)
        with trace.open("a") as logfile:
            for args in commands:
                cmd = [sys.executable, "-B", *args]
                print(time.strftime("%FT%T%z"), cmd, file=logfile, flush=True)
                subprocess.run(cmd, cwd=tree, stdout=logfile, stderr=subprocess.STDOUT,
                               pass_fds=(self.lock.fileno(),), check=True)

    def stage_tree(self, tmp, *, central=False):
        tree = Path(tmp) / "spin"
        shutil.copytree(self.spin, tree, ignore=shutil.ignore_patterns(
            "results", "note", "__pycache__", "*.pyc"))
        (tree / "note").mkdir()
        if central:
            (tree / "results").mkdir()
        else:
            shutil.copytree(self.results, tree / "results")
        return tree

    def verified(self, receipt):
        info = json.loads(receipt.read_text())
        if info["inputs"] != sha(self.manifest):
            raise ValueError(f"Changed input manifest for {receipt}")
        for name, digest in info["outputs"].items():
            if sha(self.results / name) != digest:
                raise ValueError(f"Changed central output {name}")
        return info["outputs"]

    def branch(self, tag):
        receipt = self.ck / ("fit_" + tag + ".json")
        if receipt.exists():
            return self.verified(receipt)
        with TemporaryDirectory(dir=self.work) as tmp:
            tree = self.stage_tree(tmp, central=True)
            tags = [tag] if tag in ("onlyH", "pauli") else [tag, "spin_" + tag]
            commands = [["joint.py", tag], ["solve.py", tag]]
            if len(tags) == 2:
                commands.append(["combine.py", tag])
            commands.append(["polar.py", tag])
            self.run("fit_" + tag, tree, commands)
            output = tree / "results"
            needed = {k + tail for k in tags for tail in (
                "_model.npz", "_CFF.csv", "_metrics.csv", "_pair_metrics.csv",
                "_angular.csv", "_curves.csv", "_history.csv", "_target.csv")}
            needed.add(tag + "_wide.npz")
            outputs = {p.name:sha(p) for p in output.iterdir()}
            if set(outputs) != needed:
                raise RuntimeError(f"Unexpected files in {tag} branch: {needed ^ set(outputs)}")
            for name in outputs:
                (output / name).replace(self.results / name)
            record(receipt, dict(inputs=sha(self.manifest), outputs=outputs))
            return outputs

    def central(self):
        marker = self.ck / "central.json"
        if marker.exists():
            self.verified(marker)
            print("All central branches already complete")
            return
        if any((self.ck / t).exists() for t in PILOT):
            raise ValueError("Missing central receipt for existing draws")
        outputs = {}
        with ThreadPoolExecutor(max_workers=self.jobs) as pool:
            for result in pool.map(self.branch, BRANCHES):
                outputs.update(result)
        with TemporaryDirectory(dir=self.work) as tmp:
            tree = self.stage_tree(tmp)
            self.run("central", tree, [[n + ".py"] for n in ("summarize", "ratios", "paired_table")])
            for name in ("comparison.csv", "paired_ratios.csv", "paired_observables.csv"):
                src = tree / "results" / name
                outputs[name] = sha(src)
                src.replace(self.results / name)
        record(marker, dict(inputs=sha(self.manifest), outputs=outputs))

    def load(self, tag, index):
        leaf = self.ck / tag / str(index)
        meta = json.loads((leaf / "receipt.json").read_text())
        src = leaf / "state.npz"
        if meta != dict(context=self.context, stage=tag, index=index,
                        seed=92110+index if index >= 0 else None, sha256=sha(src)):
            raise ValueError(f"Invalid checkpoint {leaf}")
        with np.load(src, allow_pickle=False) as state:
            row = {k:state[k] for k in state.files}
        if row["index"].item() != index:
            raise ValueError(f"Draw index mismatch in {leaf}")
        return row

    def group(self, tag, ids):
        # A temporary spin tree also isolates warm.single's sample_*_wide.npz files.
        with TemporaryDirectory(dir=self.work) as tmp:
            tree = self.stage_tree(tmp)
            shutil.copy2(WORKER, tree)
            if tag == "extended":
                path = tree / "warm.py"
                source = path.read_text()
                if source.count("maxiter=48,") != 1:
                    raise ValueError("Unexpected 48-step continuation source")
                path.write_text(source.replace("maxiter=48,", "maxiter=96,"))
            self.run(f"{tag}_{ids[0]}", tree, [[WORKER.name, str(self.ck / tag), tag,
                                              self.context, *map(str, ids)]])

    def draws(self, tag, indices):
        dest = self.ck / tag
        dest.mkdir(exist_ok=True)
        todo = []
        for i in indices:
            if (dest / str(i)).exists():
                self.load(tag, i)
            else:
                todo.append(i)
        print(tag, "to run", todo, flush=True)
        if todo:
            n = min(self.jobs, len(todo))
            with ThreadPoolExecutor(max_workers=n) as pool:
                list(pool.map(lambda k:self.group(tag, todo[k::n]), range(n)))
        return {i:self.load(tag, i) for i in indices}

    def diagnostics(self):
        rows, changes = [], []
        for tag, ids in PILOT.items():
            draws = self.draws(tag, ids)
            for i, d in draws.items():
                rows.append(dict(stage=tag, draw=i, seed=92110+i if i >= 0 else "",
                                 network_iterations=int(d.get("iterations", 0)),
                                 readout_steps=int(d["steps"]),
                                 last_step=float(d.get("last_step", d.get("last_step_norm"))),
                                 positive_ImH=int((d["CFF"][:, 1] > 0).sum()),
                                 moment=d["moment"].item() if "moment" in d else ""))
                if tag == "extended":
                    base = self.load("continued", i)
                    data = io.BytesIO()
                    np.savez_compressed(data, H48=base["Hplus"], CFF48=base["CFF"],
                                        H96=d["Hplus"], CFF96=d["CFF"])
                    publish(self.ck / f"continuation_{i}.npz", data.getvalue())
                    changes.append(dict(draw=i, steps_original=int(base["iterations"]),
                        steps_long=int(d["iterations"]),
                        relative_to_48_pct=100*norm(d["Hplus"]-base["Hplus"])/norm(base["Hplus"]),
                        max_CFF_change=np.max(abs(d["CFF"]-base["CFF"])),
                        positive_ImH=rows[-1]["positive_ImH"], moment=rows[-1]["moment"],
                        last_step=rows[-1]["last_step"]))
        publish(self.ck / "pilot.csv", csv_bytes(rows))
        publish(self.ck / "sensitivity.csv", csv_bytes(changes))
        record(self.pilot, dict(context=self.context, draws=self.pilot_hashes()))
        print("Inspect checkpoints/pilot.csv and checkpoints/sensitivity.csv before production.")

    def pilot_hashes(self):
        return {f"{t}/{i}":sha(self.ck/t/str(i)/"state.npz") for t, ids in PILOT.items() for i in ids}

    def pack(self, tag, jobs=False):
        indices = ENSEMBLES[tag]
        batch = self.draws(tag, indices) if jobs else {i:self.load(tag, i) for i in indices}
        stacked = {k:np.stack([batch[i][k] for i in indices]) for k in batch[0]}
        data = io.BytesIO()
        np.savez_compressed(data, **stacked)
        publish(self.results / (tag + "_replicas.npz"), data.getvalue())

    def finish(self):
        for tag in ENSEMBLES:
            self.pack(tag)
        with TemporaryDirectory(dir=self.work) as tmp:
            tree = self.stage_tree(tmp)
            commands = [["replicas.py", "report"], ["warm.py", "report"]]
            commands.extend([[name + ".py"] for name in ("figures", "audit", "verify")])
            self.run("finish", tree, commands)
            for name in ("GPD_spin_CFFs.csv", "GPD_spin_curves.csv", "conditional_curves.csv", "DVCS_check.csv"):
                (tree / "results" / name).replace(self.results / name)
            for name in ("spin_data.pdf", "projection.pdf", "distributions.pdf"):
                (tree / "note" / name).replace(self.note / name)

    def execute(self, stage):
        with (self.ck / "refit.lock").open("a") as self.lock:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.bind(stage)
            if stage == "central":
                return self.central()
            marker = self.ck / "central.json"
            self.verified(marker)
            self.context = sha(marker)
            if stage == "pilot":
                return self.diagnostics()
            if not self.pilot.is_file() or json.loads(self.pilot.read_text()) != dict(
                    context=self.context, draws=self.pilot_hashes()):
                raise ValueError("Run or inspect pilot first. Its saved states must match.")
            if stage in ENSEMBLES:
                return self.pack(stage, jobs=True)
            return self.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--stage", required=True, choices=["central", "pilot", *ENSEMBLES, "finish"])
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1 or sys.flags.optimize:
        parser.error("Positive --jobs and enabled assertions are required")
    work = args.work.resolve()
    if not (work / "spin" / "inputs").is_dir():
        parser.error("Expected a private spin/inputs tree in --work")
    Refit(work, args.jobs).execute(args.stage)


if __name__ == "__main__":
    main()
