"""Make an ordered figure book. Compare and compile only on request with a trusted ZIP."""
from contextlib import ExitStack
from pathlib import Path
import hashlib
import re
import sys
import zipfile

import numpy as np
from PIL import Image
import pymupdf as pdf


def check_tables(archive, folder):
    import pandas as pd
    for name in ("lo_example", "matched_160", "matched_6", "matched_slices",
                 "matched_summary", "comparison_cffs", "comparison_lu"):
        with archive.open(f"figure_sources/{name}.csv") as stream:
            expected = pd.read_csv(stream, float_precision="round_trip")
        actual = pd.read_csv(folder / (name + ".csv"), float_precision="round_trip")
        # The native 1e-8 and 1e-9 CFF checks also run in matched_nlo and builder.
        pd.testing.assert_frame_equal(actual, expected, check_exact=False, rtol=0, atol=1e-10)


def render(page):
    p = page.get_pixmap(dpi=144, alpha=False, colorspace=pdf.csRGB)
    image = Image.frombytes("RGB", (p.width, p.height), p.samples)
    if np.asarray(image).min() >= 155:
        raise ValueError("Unexpected blank page")
    return image


def collect(out, names, source):
    results = {}
    with ExitStack() as stack:
        book = stack.enter_context(pdf.open())
        if source:
            archive = stack.enter_context(zipfile.ZipFile(source))
            text = archive.read("main.tex").decode()
            included = re.findall(r"\\includegraphics(?:\[[^\]]+\])?\{figs/([^}]+)\.pdf\}", text)
            if list(names) != included:
                raise ValueError("Check the v9 figure order against main.tex")
            if not re.search(r"Exact\s*&\s*No\s*&\s*0\.92\s*&\s*0\.48\s*&", text):
                raise ValueError("Check Table VII in the supplied manuscript")
            check_tables(archive, out / "data")
            review = stack.enter_context(pdf.open())
        for n, stem in enumerate(names, 1):
            item = out / "figures" / (stem + ".pdf")
            record = dict(number=n, sha256=hashlib.sha256(item.read_bytes()).hexdigest())
            with pdf.open(item) as current:
                if len(current) != 1:
                    raise ValueError(item)
                y = render(current[0])
                book.insert_pdf(current)
                if source:
                    raw = archive.read("figs/" + item.name)
                    with pdf.open(stream=raw, filetype="pdf") as ref:
                        if len(ref) != 1:
                            raise ValueError(f"Check reference {item.name}")
                        x = render(ref[0])
                        error = np.abs(np.asarray(x, float) - np.asarray(y.resize(x.size), float)).mean() / 255
                        record["rgb_mae"] = float(error)
                        record["reference_sha256"] = hashlib.sha256(raw).hexdigest()
                        page = review.new_page(width=1190, height=510)
                        for i, (doc, label) in enumerate(((ref, "v9 manuscript"), (current, "Rebuilt"))):
                            left = 590*i + 16
                            page.insert_text((left, 26), f"Figure {n}    /    {label}", fontname="hebo", fontsize=13)
                            page.show_pdf_page(pdf.Rect(left, 44, left + 565, 481), doc, 0)
                        page.insert_text((16, 500), f"Mean absolute RGB difference (0 to 1)    {error:.6g}", fontsize=10)
            results[item.name] = record
        book.set_toc([[1, f"Figure {n}  /  {name}", n] for n, name in enumerate(names, 1)])
        book.save(out / "PRC-v9-figures.pdf", garbage=4, deflate=True)
        if source:
            review.save(out / "comparison.pdf", garbage=4, deflate=True)
    if source:
        # This helper copies only main.tex and references.bib, then uses out/figures.
        # Call it directly. The v8 panel comparison and v8-only driver stay separate.
        root = Path(__file__).resolve().parent.parent
        sys.path[:0] = [str(root), str(root / "prc_v8")]
        from prc_v8.run import paper
        paper(out, source)
        log = (out / "paper/main.log").read_text(errors="replace")
        if any(key in log for key in ("multiply defined", "There were undefined", "is stuck")):
            raise ValueError("Review manuscript cross-references or float placement")
    return results
