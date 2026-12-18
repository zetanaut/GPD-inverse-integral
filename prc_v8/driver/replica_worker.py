"""Private worker copied beside the unmodified spin-fit scripts by refit.py."""
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

CONDITIONAL = ("index", "parameters", "CFF", "Hplus", "steps", "last_step_norm")
CONTINUED = ("index", "network", "coefficients", "CFF", "Hplus",
             "relative_change", "iterations", "steps", "moment", "last_step")


def fixed_draws(indices):
    """Equivalent to replicas.piece, yielding a checkpoint before the next draw."""
    import replicas as r
    m, x = r.central("both")
    reference = r.pd.read_csv(r.out / "spin_both_CFF.csv")[["ReH", "ImH", "ImE", "ImHt"]]
    np.testing.assert_allclose(r.detail(m, x), reference.to_numpy(), atol=1.e-8, rtol=0.)
    for i in indices:
        m.resample(92110 + i)
        z, log = m.refine(x, maxstep=35)
        yield (i, z, r.detail(m, z), r.curve(m, z), len(log), log[-1, 3])


def save(folder, tag, context, row):
    """Commit arrays and the digest together via an atomic directory rename."""
    keys = CONDITIONAL if tag == "conditional" else CONTINUED
    i = int(row[0])
    data = dict(zip(keys, row, strict=True))
    if not all(np.isfinite(value).all() for value in row):
        raise ValueError(f"Nonfinite {tag} result for index {i}")
    if data["CFF"].shape != (160, 4) or data["Hplus"].shape != (6, 301):
        raise ValueError(f"Wrong {tag} output dimensions for index {i}")
    leaf = folder / str(i)
    if leaf.exists():
        raise FileExistsError(leaf)
    with TemporaryDirectory(dir=folder) as scratch:
        tmp = Path(scratch) / "payload"
        tmp.mkdir()
        path = tmp / "state.npz"
        np.savez_compressed(path, **data)
        meta = dict(context=context, stage=tag, index=i, seed=92110+i if i >= 0 else None,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        (tmp / "receipt.json").write_text(json.dumps(meta, indent=2) + "\n")
        tmp.rename(leaf)
    print("Saved", tag, i, flush=True)


def main():
    target, tag, context, *ids = sys.argv[1:]
    indices = list(map(int, ids))
    if tag == "conditional":
        values = fixed_draws(indices)
    elif tag in ("continued", "extended"):
        import warm
        values = (warm.single(i) for i in indices)
    else:
        raise ValueError(tag)
    for expected, row in zip(indices, values, strict=True):
        if row[0] != expected:
            raise ValueError("Unexpected draw index")
        save(Path(target), tag, context, row)


if __name__ == "__main__":
    main()
