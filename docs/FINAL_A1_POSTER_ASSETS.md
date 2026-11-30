# Final A1 poster assets

This branch contains the final English A1 landscape poster and the source assets needed to reproduce it.

## Ready-to-use deliverables

- `output/pdf/ai3602_goodreads_poster_en_a1_chart_review.pdf` — latest final print-ready A1 PDF (841 × 594 mm).
- `output/pdf/ai3602_goodreads_poster_en_a1_chart_review.svg` — matching self-contained final SVG.
- `output/pdf/ai3602_goodreads_poster_en_a1_team_layout.svg` — editable poster SVG. Images and charts are embedded, so this file is self-contained.
- `docs/figures/goodreads_architecture_js.svg` — editable architecture diagram SVG used in the poster.
- `docs/poster_talk_zh.txt` — Chinese presentation script, chart explanations and Q&A.
- `docs/POSTER_DETAIL_REVISION.md` — revision and verification notes.

The earlier `team_layout_architecture.pdf` is retained as a historical version; use `chart_review.pdf` for the current final design.

## Reproduction files

- `scripts/build_a1_team_layout_poster.py` — builds the poster SVG and print HTML.
- `scripts/render_poster_pdf.cjs` — renders the print HTML to PDF with Playwright and Microsoft Edge.
- `output/pdf/poster_assets/sjtu_logo_white.png` — source SJTU web logo.
- `output/pdf/poster_assets/sjtu_logo_red.png` — print-header logo generated from the source logo.
- `scripts/build_poster_charts.py` — quantitative charts from the benchmark and frozen L2 results.
- `scripts/build_latex_equations.py` and `scripts/poster_equations.tex` — real LaTeX compilation and vector equation export.
- `output/pdf/poster_assets/poster_ablation.svg` — four-panel ablation/Batcher figure; independent fusion points, negative-hit and NDCG bars, and round trajectory.
- `output/pdf/poster_assets/latex_*_formula.svg` and `latex_*_parameters.svg` — cropped vector LaTeX equations and parameter definitions.
- `output/pdf/poster_assets/l2_metrics_en.svg` — metric comparison chart.
- `output/pdf/poster_assets/l2_effects_en.svg` — effect-size and confidence-interval chart.

From the repository root, rebuild with:

```powershell
python scripts/build_poster_charts.py
python scripts/build_latex_equations.py
python scripts/build_a1_team_layout_poster.py
$env:POSTER_LAYOUT = "team"
$env:POSTER_OUTPUT_TAG = "chart_review"
node scripts/render_poster_pdf.cjs
```

Python requires Pillow, Matplotlib, NumPy and PyMuPDF. Chart generation also requires the `nature-figure` skill's `audit_panel_alignment.py` at the location imported by the chart script. Equations require Tectonic (first use downloads standard TeX resources). PDF rendering requires Node.js, Playwright, and Microsoft Edge at the path configured in `scripts/render_poster_pdf.cjs`.

Frozen L2 inputs are bundled under `docs/results/`. Chart loading prefers these local snapshots, falling back to `origin/main` only if a file is absent. The L1 table uses `docs/benchmark_v2_results.json`; it is a separate run artifact from the paired L2 evaluations.
