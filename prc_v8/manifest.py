"""Lock the checked-in scientific inputs and executables. Requires only the standard library."""
import hashlib
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LOCK = HERE / "SHA256SUMS"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory():
    inputs = [ROOT / d for d in ("analysis/data", "analysis/config", "analysis/checkpoints",
                                  "data/experimental", "prc_v8")]
    paths = {ROOT / "research/GPD_three_stage_closure/closure/truths.py"}
    for folder in inputs:
        for path in folder.rglob("*"):
            rel = path.relative_to(ROOT)
            if not path.is_file() or path == LOCK or path.suffix in {".md", ".pyc"}:
                continue
            if any(k.startswith(".") or k == "__pycache__" for k in rel.parts):
                continue
            if rel.parts[:2] != ("prc_v8", "tests"):
                paths.add(path)
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}


def verify():
    recorded = {}
    for line in LOCK.read_text().splitlines():
        digest, name = line.split("  ", 1)
        recorded[name] = digest
    current = inventory()
    diff = sorted(name for name in recorded.keys() | current.keys()
                  if recorded.get(name) != current.get(name))
    if diff:
        raise SystemExit("Source or input changed. Inspect before running:\n" + "\n".join(diff))
    print(f"Verified {len(recorded)} files against {LOCK.name}.", flush=True)
    return sha(LOCK)


if __name__ == "__main__":
    if sys.argv[1:] == ["--write"]:
        LOCK.write_bytes("".join(f"{d}  {n}\n" for n, d in inventory().items()).encode())
    elif sys.argv[1:]:
        raise SystemExit("Run with no argument to check or --write to rebuild the lock.")
    verify()
