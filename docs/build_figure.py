"""Build docs/pipeline.svg and docs/pipeline.png from docs/pipeline.tex.

Needs xelatex and PyMuPDF. The page is cropped to the drawing, so the .tex can use a
plain article class (no standalone/preview packages needed).
usage: python docs/build_figure.py
"""
import subprocess
from pathlib import Path

import fitz  # PyMuPDF

HERE = Path(__file__).parent
STEM = "pipeline"

subprocess.run(["xelatex","-interaction=nonstopmode", "-halt-on-error", f"{STEM}.tex"],
               cwd=HERE, check=True, stdout=subprocess.DEVNULL)
doc = fitz.open(HERE / f"{STEM}.pdf")
page = doc[0]
box = fitz.Rect()
for kind, rect in page.get_bboxlog():
    box |= fitz.Rect(rect)
page.set_cropbox(box + (-1, -1, 1, 1))
(HERE / f"{STEM}.svg").write_text(page.get_svg_image(text_as_path=True), encoding="utf-8")
page.get_pixmap(dpi=250).save(HERE / f"{STEM}.png")
doc.close()
for ext in ("aux", "log", "pdf"):
    (HERE / f"{STEM}.{ext}").unlink(missing_ok=True)
print(f"wrote {STEM}.svg and {STEM}.png ({box.width / 72:.2f} x {box.height / 72:.2f} in)")
