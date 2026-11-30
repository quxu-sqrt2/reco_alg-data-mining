# Final A1 poster assets

This branch contains the final English A1 landscape poster and the source assets needed to reproduce it.

## Ready-to-use deliverables

- `output/pdf/ai3602_goodreads_poster_en_a1_team_layout_architecture.pdf` — final print-ready A1 PDF (841 × 594 mm).
- `output/pdf/ai3602_goodreads_poster_en_a1_team_layout.svg` — editable poster SVG. Images and charts are embedded, so this file is self-contained.
- `docs/figures/goodreads_architecture_js.svg` — editable architecture diagram SVG used in the poster.

## Reproduction files

- `scripts/build_a1_team_layout_poster.py` — builds the poster SVG and print HTML.
- `scripts/render_poster_pdf.cjs` — renders the print HTML to PDF with Playwright and Microsoft Edge.
- `output/pdf/poster_assets/sjtu_logo_white.png` — source SJTU web logo.
- `output/pdf/poster_assets/sjtu_logo_red.png` — print-header logo generated from the source logo.
- `output/pdf/poster_assets/l2_rounds_en.svg` — round-by-round evaluation chart.
- `output/pdf/poster_assets/l2_metrics_en.svg` — metric comparison chart.
- `output/pdf/poster_assets/l2_effects_en.svg` — effect-size and confidence-interval chart.

From the repository root, rebuild with:

```powershell
python scripts/build_a1_team_layout_poster.py
$env:POSTER_LAYOUT = "team"
$env:POSTER_OUTPUT_TAG = "architecture"
node scripts/render_poster_pdf.cjs
```

Python requires Pillow. PDF rendering requires Node.js, Playwright, and Microsoft Edge at the path configured in `scripts/render_poster_pdf.cjs`.
