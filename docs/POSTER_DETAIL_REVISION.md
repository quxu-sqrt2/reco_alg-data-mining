# Poster detail revision — 2026-11-30

## Chart-type review

- Fusion ablation now uses three independent points, without connecting lines. The labeled zoomed numeric axis is suitable for a position-based dot plot; no truncated bars are used.
- Main experiment remains a numeric table for exact cross-method comparisons. The highlighted proposed method is not claimed to win every metric.
- Without/with-L2 comparisons remain grouped zero-based bars. Expanded the legend to Without L2 / Hybrid + L2 / GraphEns + L2 to remove color ambiguity.
- Negative-loss comparisons remain zero-based bars with the sample SD across three seeds, not confidence intervals. Neg Hit percentage units and favorable direction are labeled separately from NDCG.
- Batcher performance retains a line chart because rounds are an ordered sequence, and now marks every observed round. No smoothing/interpolation or monotonicity claim is added.
- Final multi-panel alignment and PDF collision checks passed; enlarged results and ablation panels were visually inspected. Source values and overall layout are unchanged.
- Current deliverables: `output/pdf/ai3602_goodreads_poster_en_a1_chart_review.pdf` and matching SVG.

## Compact results follow-up

- Right panel now has four aligned subplots: component fusion, known negative hit, NDCG cost, and complete 15-round Batcher trajectory.
- Fusion uses a connected-dot plot with explicitly labeled nonzero zoomed axis and +4.9% total gain relative to the fixed graph. Negative-loss comparisons retain zero-based bars and unmodified means/SDs.
- Middle three panels explicitly compare without/with L2; the round plot independently shows intermediate behavior, including non-monotonic changes.
- Fresh alignment and collision checks passed for the four-panel figure and final poster (0 collision failures/warnings). Speech notes updated for the new subplot order and axis interpretation.
- Current deliverables: `output/pdf/ai3602_goodreads_poster_en_a1_compact_results.pdf` and matching SVG.

## Results and spacing revision

- Preserved the overall architecture-plus-three-column layout. Technical Strategy now uses the standard heading helper and green underline; moved the case card up by 10 units and reduced its height by 10 units. Strategy descriptions use two lines with 22-unit leading and consistent section spacing.
- Removed the two requested L2 low-hit/coverage panels. Retained all three accuracy/retrieval panels and their unchanged paired values.
- Replaced the upper middle trajectory with a six-method L1 main-experiment table (NDCG@10, Recall@10, Recall@20), sourced directly from `docs/benchmark_v2_results.json`. Frozen L2 values remain from the separate formal L2 result artifacts, with a visible run-artifact note.
- Replaced the right confidence-interval and guardrail cards with fusion-component and explicit-negative-loss ablations. Seed-aggregate negative-loss bars include one sample SD; component scores are fixed-run values. No sensitivity results were invented.
- Removed the bottom Metric Contract card, resolving its bottom-border clearance issue. The replacement interpretation card has explicit padding and 24-unit text leading.
- Fresh plot alignment reports passed. Both revised quantitative figures and the assembled final PDF passed collision checks with 0 failures/0 warnings. PDF glyph audit passed; enlarged strategy and overall-page visual checks completed.
- Current deliverables: `output/pdf/ai3602_goodreads_poster_en_a1_results_revision.pdf` and matching `.svg`.

## Follow-up: title and mathematical notation

- Moved the central title, subtitle and author block downward by 12 SVG units (about 4.2 mm).
- Replaced the two repeated equation cards with the pairwise graph objective and frozen fusion rule, rendered from LaTeX math syntax through Matplotlib mathtext. This does not require a local TeX installation.
- Embedded formula glyphs as vector paths for portable rendering; the editable mathematical source remains in `scripts/build_poster_formulas.py`.
- Kept concise symbol definitions and identified the 0.2 explicit-negative term as an ablation. The graph term in fusion is standardized, matching the benchmark implementation.
- Latest outputs: `output/pdf/ai3602_goodreads_poster_en_a1_formula_revision.pdf` and the matching `.svg`.
- Final assembled PDF collision check: PASS, 0 failures, 0 warnings. Visually inspected the title and both equation cards. The objective asset PDF auditor flags the bounding boxes of the norm's simultaneous superscript/subscript as overlapping; glyphs are visually separate and this is intentional mathematical notation, not overlapping prose. The delivered poster uses the inspected vector outlines.

- Removed the underline beneath Technical Strategy and the institution line beneath the authors.
- Used Arial/Helvetica in poster text and Arial first in chart typography; increased strategy body text from 15 to 17 SVG units and supporting-card text to 17–18 units.
- Replaced paired metric slopes with grouped bars: gray L1, method-colored L2, zero-based axes, and unchanged relative-change labels. All five metrics and both methods are retained, including unfavorable movements.
- Moved the architecture to the left and added layer averaging, per-user standardization, and frozen hybrid scoring on the right. Fusion follows the benchmark implementation: standardized graph plus 1.0 times standardized ItemCF plus 0.6 times the aspect score.
- Reused the formal hybrid and ensemble 15-round/178-comparison JSON artifacts. No benchmark values were changed.

## Outputs

- `output/pdf/ai3602_goodreads_poster_en_a1_detail_revision.pdf`
- `output/pdf/ai3602_goodreads_poster_en_a1_team_layout.svg`

## Verification

- A1 landscape, one page, visually reviewed overall and at enlarged detail scale.
- Three quantitative assets: fresh alignment reports and collision checks passed.
- Assembled PDF: collision audit 0 failures, 0 warnings; text audit passed.
- Source preflight: 0 failures. Journal-size, TIFF, and 600-dpi recommendations do not apply to this A1 vector poster; 300-dpi PNG files are review previews.
- Quantitative grids are descriptive full-cohort metrics; uncertainty is shown in the separate paired-bootstrap panel (2,000 resamples, 6,000 users).

Rebuild charts with the three `l2_*` functions in `scripts/build_poster_charts.py`, then run `scripts/build_a1_team_layout_poster.py`. Render with `POSTER_LAYOUT=team` and `POSTER_OUTPUT_TAG=detail_revision` using `scripts/render_poster_pdf.cjs`.
