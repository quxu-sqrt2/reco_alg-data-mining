"""Compile the poster equation cards with a real LaTeX engine."""
from pathlib import Path
import subprocess
import fitz

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/pdf/poster_assets"
subprocess.run(["tectonic", "--outdir", str(OUT), str(ROOT / "scripts/poster_equations.tex")], check=True)
with fitz.open(OUT / "poster_equations.pdf") as doc:
    assert len(doc) == 2
    for page, name in zip(doc, ["latex_graph_objective", "latex_frozen_fusion"]):
        original_rect = fitz.Rect(page.rect)
        blocks = page.get_text("blocks")
        for suffix, selected in [
            ("formula", [b for b in blocks if b[1] < 82]),
            ("parameters", [b for b in blocks if b[1] >= 82]),
        ]:
            part = fitz.Rect()
            for block in selected:
                part |= fitz.Rect(block[:4])
            page.set_cropbox(fitz.Rect(part.x0 - 3, part.y0 - 3, part.x1 + 3, part.y1 + 3) & original_rect)
            (OUT / f"{name}_{suffix}.svg").write_text(page.get_svg_image(text_as_path=True), encoding="utf-8")
            page.set_cropbox(original_rect)
        bounds = fitz.Rect()
        for block in page.get_text("blocks"):
            bounds |= fitz.Rect(block[:4])
        bounds = fitz.Rect(bounds.x0 - 4, bounds.y0 - 4, bounds.x1 + 4, bounds.y1 + 4)
        page.set_cropbox(bounds & page.rect)
        (OUT / f"{name}.svg").write_text(page.get_svg_image(text_as_path=True), encoding="utf-8")
        page.get_pixmap(matrix=fitz.Matrix(3, 3), alpha=True).save(str(OUT / f"{name}.png"))
