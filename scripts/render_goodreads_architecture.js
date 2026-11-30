#!/usr/bin/env node
/**
 * Render the Goodreads Graph-hybrid + pairwise-L2 architecture.
 *
 * The drawing is authored as SVG in JavaScript. Every mathematical expression
 * is converted to vector geometry by MathJax before Sharp rasterizes the PNG.
 * No browser, remote font, or raw TeX text is needed in the final image.
 */
const fs = require('node:fs');
const path = require('node:path');

const ROOT = path.resolve(__dirname, '../..');
const DEPS = process.env.RENDER_DEPS || path.join(ROOT, '.render-deps/node_modules');
const sharp = require(path.join(DEPS, 'sharp'));
const { mathjax } = require(path.join(DEPS, 'mathjax-full/js/mathjax.js'));
const { TeX } = require(path.join(DEPS, 'mathjax-full/js/input/tex.js'));
const { SVG: MathJaxSVG } = require(path.join(DEPS, 'mathjax-full/js/output/svg.js'));
const { liteAdaptor } = require(path.join(DEPS, 'mathjax-full/js/adaptors/liteAdaptor.js'));
const { RegisterHTMLHandler } = require(path.join(DEPS, 'mathjax-full/js/handlers/html.js'));
const { AllPackages } = require(path.join(DEPS, 'mathjax-full/js/input/tex/AllPackages.js'));

const W = 3400;
const H = 1400;
const PRINT_SCALE = 2;
const FONT = 'Inter, Noto Sans, DejaVu Sans, sans-serif';
const TEXT_SCALE = 1.14;
const C = {
  bg: '#FCFDFC',
  white: '#FFFFFF',
  ink: '#11191D',
  muted: '#3E4B51',
  faint: '#E2E7E5',
  flow: '#4B8190',
  blue: '#9EBFDC',
  blueSoft: '#E1EEF6',
  blueDeep: '#4F7087',
  green: '#AACBA0',
  greenSoft: '#E7F1E0',
  greenDeep: '#58734F',
  ochre: '#EBCB7D',
  ochreSoft: '#FAEFD2',
  ochreDeep: '#82612D',
  clay: '#E3A18F',
  claySoft: '#F8E3DA',
  clayDeep: '#875147',
  periwinkle: '#ACBEDB',
  periwinkleSoft: '#E7EDF6',
  periwinkleDeep: '#536681',
};

const adaptor = liteAdaptor();
RegisterHTMLHandler(adaptor);
const tex = new TeX({ packages: AllPackages });
const mathOutput = new MathJaxSVG({ fontCache: 'none' });
const mathDocument = mathjax.document('', { InputJax: tex, OutputJax: mathOutput });

const out = [];
let formulaCount = 0;
const add = (value) => out.push(value);
const esc = (value) => String(value)
  .replaceAll('&', '&amp;')
  .replaceAll('<', '&lt;')
  .replaceAll('>', '&gt;')
  .replaceAll('"', '&quot;');

function text(x, y, value, options = {}) {
  const {
    size = 20, weight = 400, fill = C.ink, anchor = 'start',
    spacing = 0, opacity = 1, style = 'normal', family = FONT,
  } = options;
  add(`<text x="${x}" y="${y}" fill="${fill}" opacity="${opacity}" font-family="${family}" font-size="${size * TEXT_SCALE}" font-weight="${weight}" font-style="${style}" text-anchor="${anchor}" letter-spacing="${spacing}">${esc(value)}</text>`);
}

function rect(x, y, w, h, fill = C.white, options = {}) {
  const { r = 18, stroke = C.ink, sw = 1.8, opacity = 1, filter = '' } = options;
  add(`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${fill}" fill-opacity="${opacity}" stroke="${stroke}" stroke-width="${sw}"${filter ? ` filter="${filter}"` : ''}/>`);
}

function line(x1, y1, x2, y2, options = {}) {
  const { sw = 1.7, opacity = 1, dash = '', marker = '', color = C.ink } = options;
  add(`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${color}" stroke-width="${sw}" stroke-opacity="${opacity}" stroke-linecap="round"${dash ? ` stroke-dasharray="${dash}"` : ''}${marker ? ` marker-end="url(#${marker})"` : ''}/>`);
}

function circle(cx, cy, r, fill = C.white, options = {}) {
  const { stroke = C.ink, sw = 1.6 } = options;
  add(`<circle cx="${cx}" cy="${cy}" r="${r}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}"/>`);
}

function pill(x, y, w, label, fill = C.blueSoft, options = {}) {
  const { h = 38, size = 17, weight = 600, border = true, borderColor = C.ink } = options;
  rect(x, y, w, h, fill, { r: h / 2, sw: border ? 1.4 : 0, stroke: border ? borderColor : 'none' });
  text(x + w / 2, y + h * 0.68, label, { size, weight, anchor: 'middle' });
}

function arrow(x1, y1, x2, y2, options = {}) {
  line(x1, y1, x2, y2, {
    sw: options.sw || 3.2,
    marker: 'arrow',
    opacity: options.opacity || 1,
    color: options.color || C.flow,
  });
}

function formula(source, x, y, w, h, color = C.ink) {
  const container = adaptor.outerHTML(mathDocument.convert(source, { display: true }));
  const match = container.match(/<svg\b[\s\S]*<\/svg>/);
  if (!match) throw new Error(`MathJax did not produce SVG for: ${source}`);
  const svg = match[0];
  const viewBox = svg.match(/viewBox="([^"]+)"/)?.[1];
  if (!viewBox) throw new Error(`Missing MathJax viewBox for: ${source}`);
  const inner = svg.replace(/^<svg\b[^>]*>/, '').replace(/<\/svg>$/, '');
  add(`<svg x="${x}" y="${y}" width="${w}" height="${h}" viewBox="${viewBox}" preserveAspectRatio="xMidYMid meet" overflow="visible" color="${color}">${inner}</svg>`);
  formulaCount += 1;
}

const ICON_DIR = path.resolve(__dirname, '../docs/assets/iconfont-goodreads');
const iconCache = new Map();

function iconSource(name) {
  if (!iconCache.has(name)) {
    const source = fs.readFileSync(path.join(ICON_DIR, `${name}.svg`), 'utf8').trim();
    if (/<\/?(?:script|foreignObject|image|use)\b|\son[a-z]+\s*=|href\s*=/i.test(source)) {
      throw new Error(`Unsafe or unsupported icon asset: ${name}.svg`);
    }
    const viewBox = source.match(/viewBox="([^"]+)"/)?.[1];
    if (!viewBox) throw new Error(`Missing icon viewBox: ${name}.svg`);
    const inner = source
      .replace(/^<svg\b[^>]*>/, '')
      .replace(/<\/svg>$/, '')
      .replace(/fill="([^"]*)"/gi, (attribute, value) => value === 'none' ? attribute : `fill="${C.ink}"`)
      .replace(/stroke="([^"]*)"/gi, (attribute, value) => value === 'none' ? attribute : `stroke="${C.ink}"`);
    iconCache.set(name, { viewBox, inner });
  }
  return iconCache.get(name);
}

// Icons are downloaded from iconfont; only their color is normalized here.
function icon(name, x, y, size = 64) {
  const { viewBox, inner } = iconSource(name);
  add(`<svg x="${x}" y="${y}" width="${size}" height="${size}" viewBox="${viewBox}" preserveAspectRatio="xMidYMid meet">${inner}</svg>`);
}

function stageCard(x, y, w, h, _number, titleValue, _subtitle, _accent, deep, gradient) {
  const headerGradient = gradient.replace('Panel', 'Header');
  const titleSize = w < 400 ? 35 : w < 520 ? 37 : 39;
  rect(x, y, w, h, `url(#${gradient})`, { r: 34, stroke: deep, sw: 4.2, filter: 'url(#shadow)' });
  rect(x, y, w, 142, `url(#${headerGradient})`, { r: 32, stroke: 'none', sw: 0 });
  text(x + w / 2, y + 91, titleValue, { size: titleSize, weight: 800, anchor: 'middle' });
  rect(x, y, w, h, 'none', { r: 34, stroke: deep, sw: 4.2 });
}

add(`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">`);
add(`<defs>
  <linearGradient id="bluePanel" x1="0" y1="0" x2="0.9" y2="1"><stop offset="0" stop-color="#EFF7FA"/><stop offset="1" stop-color="#CBE0EB"/></linearGradient>
  <linearGradient id="greenPanel" x1="0" y1="0" x2="0.9" y2="1"><stop offset="0" stop-color="#F0F6E9"/><stop offset="1" stop-color="#D4E5C9"/></linearGradient>
  <linearGradient id="ochrePanel" x1="0" y1="0" x2="0.9" y2="1"><stop offset="0" stop-color="#FFF8E4"/><stop offset="1" stop-color="#F1DFAE"/></linearGradient>
  <linearGradient id="clayPanel" x1="0" y1="0" x2="0.9" y2="1"><stop offset="0" stop-color="#FDF0E8"/><stop offset="1" stop-color="#EFCBBB"/></linearGradient>
  <linearGradient id="periwinklePanel" x1="0" y1="0" x2="0.9" y2="1"><stop offset="0" stop-color="#F0F4F9"/><stop offset="1" stop-color="#D4DFEE"/></linearGradient>
  <linearGradient id="blueHeader" x1="0" y1="0" x2="1" y2="0.8"><stop offset="0" stop-color="#B4D5CF"/><stop offset="0.52" stop-color="#A9C9E1"/><stop offset="1" stop-color="#89ADD0"/></linearGradient>
  <linearGradient id="greenHeader" x1="0" y1="0" x2="1" y2="0.8"><stop offset="0" stop-color="#C4D8AB"/><stop offset="0.52" stop-color="#A8C69B"/><stop offset="1" stop-color="#89AE91"/></linearGradient>
  <linearGradient id="ochreHeader" x1="0" y1="0" x2="1" y2="0.8"><stop offset="0" stop-color="#F3E2A4"/><stop offset="0.52" stop-color="#EBCB82"/><stop offset="1" stop-color="#DDAE62"/></linearGradient>
  <linearGradient id="clayHeader" x1="0" y1="0" x2="1" y2="0.8"><stop offset="0" stop-color="#EDCB96"/><stop offset="0.5" stop-color="#E3A18D"/><stop offset="1" stop-color="#C97D78"/></linearGradient>
  <linearGradient id="periwinkleHeader" x1="0" y1="0" x2="1" y2="0.8"><stop offset="0" stop-color="#BCD4D1"/><stop offset="0.52" stop-color="#A9BFD9"/><stop offset="1" stop-color="#8CA4C4"/></linearGradient>
  <linearGradient id="blueWash" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#F2F8FC"/><stop offset="1" stop-color="${C.blue}"/></linearGradient>
  <linearGradient id="greenWash" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#F4F8F0"/><stop offset="1" stop-color="${C.green}"/></linearGradient>
  <linearGradient id="ochreWash" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#FFFAEC"/><stop offset="1" stop-color="${C.ochre}"/></linearGradient>
  <filter id="shadow" x="-18%" y="-18%" width="140%" height="155%"><feDropShadow dx="0" dy="13" stdDeviation="12" flood-color="#17242D" flood-opacity="0.22"/></filter>
  <filter id="moduleShadow" x="-12%" y="-12%" width="128%" height="135%"><feDropShadow dx="0" dy="5" stdDeviation="5" flood-color="#26383F" flood-opacity="0.14"/></filter>
  <marker id="arrow" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto" markerUnits="strokeWidth"><path d="M0 0 L6 3 L0 6 Z" fill="${C.flow}"/></marker>
</defs>`);
add(`<rect width="${W}" height="${H}" fill="${C.bg}"/>`);

// Main online flow: balanced gutters, with arrows touching both frames.
for (const [x1, x2] of [[580, 686], [1436, 1542], [2042, 2148], [2868, 2974]]) {
  arrow(x1, 700, x2, 700, { sw: 4.5 });
}

// 01 — Data: original reader, feedback, chronological split and mask.
stageCard(70, 70, 510, 1260, '01', 'Reader & Data Input', 'One chronological, leakage-aware source of truth', C.blue, C.blueDeep, 'bluePanel');
rect(98, 240, 454, 210, C.blueSoft, { stroke: C.blueDeep, sw: 2.4, filter: 'url(#moduleShadow)' });
icon('books', 120, 278, 68);
text(215, 292, 'Goodreads', { size: 27, weight: 740 });
text(215, 326, 'spoiler-research subset', { size: 17, fill: C.muted });
text(215, 386, '23,551', { size: 30, weight: 760 });
text(337, 385, 'books', { size: 18, fill: C.muted });
text(215, 425, '16,553', { size: 25, weight: 680 });
text(337, 424, 'active users', { size: 17, fill: C.muted });

rect(98, 474, 454, 240, C.greenSoft, { stroke: C.greenDeep, sw: 2.4, filter: 'url(#moduleShadow)' });
text(122, 516, 'Feedback Signals', { size: 23, weight: 730 });
icon('positive', 122, 540, 54);
text(194, 562, '4–5★  Positive feedback', { size: 21, weight: 680 });
text(194, 597, '702,387 train interactions', { size: 17.5, weight: 560 });
line(122, 614, 528, 614, { sw: 1.2, opacity: 0.35 });
icon('negative', 122, 628, 54);
text(194, 650, '1–2★  Explicit negatives', { size: 20, weight: 680 });
text(194, 685, '3★ neutral · masking / shared baseline', { size: 15.5, fill: C.muted });

rect(98, 738, 454, 360, C.white, { stroke: C.blueDeep, sw: 2.4, filter: 'url(#moduleShadow)' });
text(122, 782, 'Global Chronological Split', { size: 22, weight: 720 });
text(122, 815, 'Ordered by review update time', { size: 16.5, fill: C.muted });
const splitX = 122, splitY = 840;
rect(splitX, splitY, 182, 74, C.blue, { r: 9, sw: 1.4 });
rect(splitX + 182, splitY, 112, 74, C.green, { r: 0, sw: 1.4 });
rect(splitX + 294, splitY, 112, 74, C.ochre, { r: 9, sw: 1.4 });
text(splitX + 91, splitY + 27, 'TRAIN', { size: 13.5, weight: 780, anchor: 'middle', spacing: 1.1 });
text(splitX + 91, splitY + 56, '1,061,904', { size: 18, weight: 680, anchor: 'middle' });
text(splitX + 238, splitY + 27, 'VALID', { size: 13.5, weight: 780, anchor: 'middle', spacing: 1 });
text(splitX + 238, splitY + 56, '100,360', { size: 17, weight: 680, anchor: 'middle' });
text(splitX + 350, splitY + 27, 'TEST', { size: 13.5, weight: 780, anchor: 'middle', spacing: 1 });
text(splitX + 350, splitY + 56, '78,146', { size: 17, weight: 680, anchor: 'middle' });
for (const [yy, value] of [
  [972, '866,181 train reviews · 0 version mismatches'],
  [1013, '2,000 validation users · 6,000 test users'],
]) {
  circle(130, yy - 6, 3.5, C.flow, { stroke: 'none', sw: 0 });
  text(145, yy, value, { size: 16, fill: C.muted });
}
rect(118, 1040, 414, 40, C.blueSoft, { r: 10, sw: 1.2, stroke: C.blueDeep });
text(325, 1067, 'All high-rated positives per user', { size: 16.5, weight: 620, anchor: 'middle' });

rect(98, 1122, 454, 158, 'url(#blueWash)', { stroke: C.blueDeep, sw: 2.4, filter: 'url(#moduleShadow)' });
icon('shield', 122, 1158, 64);
text(208, 1172, 'Seen-Item Mask', { size: 22, weight: 720 });
text(208, 1208, 'Seen items removed before Top-K', { size: 16.5, fill: C.muted });
text(208, 1242, 'Unread candidates only', { size: 17, weight: 580 });

// 02 — L1 encoders: original graph, neighborhood and review-quality signals.
add('<g transform="translate(50 0)">');
stageCard(636, 70, 750, 1260, '02', 'L1 Multi-Signal Encoders', 'Complementary collaborative and review-quality signals', C.green, C.greenDeep, 'greenPanel');
rect(664, 240, 694, 300, C.blueSoft, { stroke: C.blueDeep, sw: 2.4, filter: 'url(#moduleShadow)' });
text(686, 282, '2A', { size: 17, weight: 780, fill: C.blueDeep });
text(734, 286, 'LightGCN Bipartite Encoder', { size: 24, weight: 720 });
pill(1252, 254, 82, '64-d', C.blue, { h: 34, size: 15, borderColor: C.blueDeep });
icon('graph', 694, 326, 108);
text(840, 344, 'Two symmetric propagation layers', { size: 20, weight: 620 });
formula(String.raw`\overline{E}=\frac{1}{3}\sum_{\ell=0}^{2}E^{(\ell)}`, 836, 354, 230, 68);
text(1084, 397, 'layer average', { size: 17, fill: C.muted });
text(840, 452, '2.84M parameters · dot-product score', { size: 18 });
line(686, 478, 1336, 478, { sw: 1.1, opacity: 0.32 });
text(686, 510, 'Explicit-negative ablation (0.2) · not selected final run', { size: 16.5, fill: C.muted });

rect(664, 564, 694, 250, C.greenSoft, { stroke: C.greenDeep, sw: 2.4, filter: 'url(#moduleShadow)' });
text(686, 606, '2B', { size: 17, weight: 780, fill: C.greenDeep });
text(734, 610, 'Neighborhood Co-occurrence', { size: 24, weight: 720 });
pill(1216, 578, 118, 'ItemCF+', C.green, { h: 34, size: 15, borderColor: C.greenDeep });
icon('similarity', 694, 642, 68);
text(792, 660, 'Positive-only cosine similarity', { size: 20, weight: 620 });
text(792, 696, 'Aggregated over high-rated user history', { size: 17, fill: C.muted });
rect(686, 742, 648, 44, C.white, { r: 10, sw: 1.3, stroke: C.greenDeep });
text(1010, 771, 'Long-tail catalog anchor  ·  Coverage@10  26.61%', { size: 17.5, weight: 650, anchor: 'middle' });

rect(664, 838, 694, 442, C.ochreSoft, { stroke: C.ochreDeep, sw: 2.4, filter: 'url(#moduleShadow)' });
text(686, 880, '2C', { size: 17, weight: 780, fill: C.ochreDeep });
text(734, 884, 'Review-Aspect Quality', { size: 24, weight: 720 });
pill(1235, 852, 99, '7-D', C.ochre, { h: 34, size: 15, borderColor: C.ochreDeep });
text(686, 928, 'User concerns × book reputation', { size: 20, weight: 620 });
const aspects = [
  ['Plot', 110], ['Characters', 142], ['Pacing', 112], ['Writing', 112],
  ['World', 110], ['Ending', 112], ['Emotion', 122],
];
let ax = 686, ay = 950;
for (const [label, width] of aspects) {
  if (ax + width > 1336) { ax = 686; ay += 46; }
  pill(ax, ay, width, label, C.white, { h: 36, size: 16, weight: 580, borderColor: C.ochreDeep });
  ax += width + 10;
}
text(686, 1084, 'Bayesian-smoothed book quality', { size: 18 });
text(686, 1122, 'Normalized log-mention user weights', { size: 18 });
formula(String.raw`\tau=3`, 1200, 1052, 110, 58);
rect(686, 1196, 648, 50, C.white, { r: 10, sw: 1.3, stroke: C.ochreDeep });
text(1010, 1228, 'Train reviews only  ·  exact timestamp + rating audit', { size: 17, weight: 600, anchor: 'middle' });

// 03 — Fusion: original standardization, validation freeze, mask and hand-off.
add('</g>');
add('<g transform="translate(100 0)">');
stageCard(1442, 70, 500, 1260, '03', 'Frozen L1 Fusion', 'Standardize, select on validation, then freeze', C.ochre, C.ochreDeep, 'ochrePanel');
rect(1470, 240, 444, 250, C.blueSoft, { stroke: C.blueDeep, sw: 2.4, filter: 'url(#moduleShadow)' });
text(1492, 286, 'Per-User Standardization', { size: 22, weight: 720 });
formula(String.raw`Z_u(s)=\frac{s-\mu_u}{\sigma_u+\varepsilon}`, 1510, 310, 364, 78);
text(1692, 428, 'Eligible unseen full catalog', { size: 17, fill: C.muted, anchor: 'middle' });
text(1692, 460, 'Graph · ItemCF+ · review aspects', { size: 16.5, fill: C.muted, anchor: 'middle' });
arrow(1692, 490, 1692, 520, { sw: 2.8 });

rect(1470, 520, 444, 260, 'url(#ochreWash)', { stroke: C.ochreDeep, sw: 2.4, filter: 'url(#moduleShadow)' });
text(1494, 560, 'VALIDATION-SELECTED', { size: 15, weight: 780, spacing: 1.4, fill: C.ochreDeep });
text(1494, 606, 'Freeze Before Test', { size: 25, weight: 740 });
formula(String.raw`\lambda=1.0,\qquad \beta=0.6`, 1510, 622, 364, 68);
text(1692, 730, '2,000 users · lightgcn-s2028', { size: 18, weight: 620, anchor: 'middle' });
text(1692, 760, 'Checkpoint + factors + SHA-256', { size: 16, fill: C.muted, anchor: 'middle' });
arrow(1692, 780, 1692, 810, { sw: 2.8 });

rect(1470, 810, 444, 190, C.greenSoft, { stroke: C.greenDeep, sw: 2.4, filter: 'url(#moduleShadow)' });
icon('shield', 1492, 858, 64);
text(1580, 872, 'Seen-Item Mask', { size: 22, weight: 720 });
text(1580, 910, 'Train + valid, before Top-K', { size: 16.5, fill: C.muted });
text(1580, 948, 'Unread candidates only', { size: 17, weight: 580 });
arrow(1692, 1000, 1692, 1030, { sw: 2.8 });

rect(1470, 1030, 444, 250, 'url(#blueWash)', { stroke: C.blueDeep, sw: 2.4, filter: 'url(#moduleShadow)' });
text(1492, 1074, 'L1 CANDIDATE HAND-OFF', { size: 16, weight: 780, spacing: 1.1, fill: C.blueDeep });
text(1492, 1140, 'Top-30', { size: 40, weight: 780 });
text(1492, 1178, 'to pairwise reranking', { size: 18, fill: C.muted });
text(1492, 1230, 'Top-200 retained for final splice', { size: 17.5, fill: C.muted });

// 04 — L2: original profiles, two-step LoRA and odd–even tournament.
add('</g>');
add('<g transform="translate(150 0)">');
stageCard(1998, 70, 720, 1260, '04', 'L2 Pairwise Reranking', 'Semantic comparison inside the L1 candidate set only', C.clay, C.clayDeep, 'clayPanel');
rect(2026, 240, 664, 250, C.blueSoft, { stroke: C.blueDeep, sw: 2.4, filter: 'url(#moduleShadow)' });
text(2048, 282, '4A', { size: 17, weight: 780, fill: C.blueDeep });
text(2096, 286, 'LLM Textual Profiles', { size: 24, weight: 720 });
pill(2522, 254, 142, 'TRAIN TEXT', C.blue, { h: 34, size: 14, borderColor: C.blueDeep });
icon('profile', 2054, 320, 70);
text(2150, 346, 'Book', { size: 19, weight: 720 });
text(2212, 346, 'genre · plot · themes · tone', { size: 18 });
text(2150, 390, 'User', { size: 19, weight: 720 });
text(2212, 390, 'loves · dislikes · patterns', { size: 18 });
text(2150, 432, 'Two books + one user per comparison', { size: 17, fill: C.muted });
text(2048, 468, 'Distilled from train reviews, ratings & book blurbs', { size: 16, fill: C.muted });

rect(2026, 514, 664, 270, C.greenSoft, { stroke: C.greenDeep, sw: 2.4, filter: 'url(#moduleShadow)' });
text(2048, 556, '4B', { size: 17, weight: 780, fill: C.greenDeep });
text(2096, 560, 'Two-Step LoRA Fine-Tuning', { size: 24, weight: 720 });
pill(2582, 528, 82, '0.8B', C.green, { h: 34, size: 15, borderColor: C.greenDeep });
text(2048, 596, 'StartLux-Decision pairwise-choice adapter', { size: 17.5, fill: C.muted });
rect(2048, 622, 286, 108, C.blueSoft, { r: 14, sw: 1.4, stroke: C.blueDeep });
text(2191, 655, 'Step 1 · Random negatives', { size: 17, weight: 680, anchor: 'middle' });
text(2191, 690, 'Coarse semantic filter', { size: 17, anchor: 'middle' });
text(2191, 716, 'Target vs unrelated book', { size: 14.5, fill: C.muted, anchor: 'middle' });
arrow(2334, 676, 2368, 676, { sw: 2.4 });
rect(2368, 622, 300, 108, C.green, { r: 14, sw: 1.4, stroke: C.greenDeep });
text(2518, 654, 'Step 2 · Cleaned hard negatives', { size: 16.2, weight: 680, anchor: 'middle' });
text(2518, 688, 'Final stage-3 adapter', { size: 16.5, weight: 650, anchor: 'middle' });
text(2518, 715, 'Eval-mimicking L1 pairs', { size: 14.5, fill: C.muted, anchor: 'middle' });
text(2048, 762, 'Future positives excluded · 8% label pollution removed', { size: 16, fill: C.muted });

rect(2026, 808, 664, 472, C.ochreSoft, { stroke: C.ochreDeep, sw: 2.4, filter: 'url(#moduleShadow)' });
text(2048, 850, '4C', { size: 17, weight: 780, fill: C.ochreDeep });
text(2096, 854, 'Batcher Odd–Even Mergesort', { size: 23, weight: 720 });
pill(2584, 822, 80, 'FULL', C.ochre, { h: 34, size: 14, borderColor: C.ochreDeep });
text(2048, 894, 'Deterministic A/B placement · batched across users', { size: 16.5, fill: C.muted });
const netX = 2070, netY = 950, netW = 394;
for (let row = 0; row < 4; row += 1) {
  line(netX, netY + row * 42, netX + netW, netY + row * 42, { sw: 1.8, opacity: 0.75 });
}
const comparators = [[50, 0, 1], [125, 1, 3], [205, 0, 2], [285, 2, 3], [352, 1, 2]];
for (const [dx, a, b] of comparators) {
  line(netX + dx, netY + a * 42, netX + dx, netY + b * 42, { sw: 2.2 });
  circle(netX + dx, netY + a * 42, 6.5, C.blue, { sw: 1.6 });
  circle(netX + dx, netY + b * 42, 6.5, C.green, { sw: 1.6 });
}
rect(2500, 930, 164, 170, C.white, { r: 15, sw: 1.4, stroke: C.ochreDeep });
text(2530, 974, '15', { size: 35, weight: 760 });
text(2583, 973, 'rounds', { size: 16, fill: C.muted });
line(2524, 994, 2640, 994, { sw: 1.1, opacity: 0.35 });
text(2530, 1042, '178', { size: 35, weight: 760 });
text(2600, 1041, 'pairs', { size: 16, fill: C.muted });
text(2582, 1076, 'per user', { size: 15, fill: C.muted, anchor: 'middle' });
rect(2048, 1200, 616, 52, C.white, { r: 10, sw: 1.3, stroke: C.ochreDeep });
text(2356, 1234, 'Only L1 Top-30 is reranked  ·  no new recall', { size: 17.5, weight: 650, anchor: 'middle' });

// 05 — Output: original ranking, full evaluation, evidence and audited demo.
add('</g>');
add('<g transform="translate(200 0)">');
stageCard(2774, 70, 356, 1260, '05', 'Output & Audit', 'Top-10 with review evidence', C.periwinkle, C.periwinkleDeep, 'periwinklePanel');
rect(2802, 240, 300, 340, C.white, { stroke: C.periwinkleDeep, sw: 2.4, filter: 'url(#moduleShadow)' });
text(2822, 282, 'RANKED RECOMMENDATIONS', { size: 15, weight: 780, spacing: 0.35, fill: C.periwinkleDeep });
rect(2822, 310, 260, 72, C.ochre, { r: 13, sw: 1.4, stroke: C.ochreDeep });
circle(2854, 346, 19, C.white, { sw: 1.3, stroke: C.ochreDeep });
text(2854, 353, '1', { size: 18, weight: 780, anchor: 'middle' });
text(2886, 354, 'Top pick', { size: 21, weight: 720 });
icon('award', 3034, 327, 34);
rect(2822, 398, 260, 62, C.blueSoft, { r: 13, sw: 1.4, stroke: C.blueDeep });
text(2842, 438, '#2', { size: 19, weight: 720 });
text(2900, 438, 'Ranked', { size: 19 });
rect(2822, 474, 260, 62, C.greenSoft, { r: 13, sw: 1.4, stroke: C.greenDeep });
text(2842, 514, '#3 … #10', { size: 19, weight: 680 });

rect(2802, 604, 300, 292, 'url(#greenWash)', { stroke: C.greenDeep, sw: 2.4, filter: 'url(#moduleShadow)' });
text(2822, 646, 'FULL 6,000-USER EVALUATION', { size: 14.5, weight: 780, spacing: 0.2, fill: C.greenDeep });
text(2952, 700, 'NDCG@10', { size: 19, weight: 680, anchor: 'middle' });
text(2952, 744, '0.032937 → 0.036546', { size: 20.5, weight: 650, anchor: 'middle' });
text(2952, 806, '+0.003609', { size: 29, weight: 760, anchor: 'middle', fill: C.greenDeep });
text(2952, 854, '95% CI excludes zero', { size: 16, fill: C.muted, anchor: 'middle' });

rect(2802, 920, 300, 180, C.blueSoft, { stroke: C.blueDeep, sw: 2.4, filter: 'url(#moduleShadow)' });
text(2822, 964, '+ Review Evidence', { size: 21, weight: 720 });
text(2822, 1006, 'Profile-grounded comparisons', { size: 16, fill: C.muted });
text(2822, 1042, 'Top-30 spliced into Top-200', { size: 16, fill: C.muted });

rect(2802, 1124, 300, 156, C.ochreSoft, { stroke: C.ochreDeep, sw: 2.4, filter: 'url(#moduleShadow)' });
icon('demo', 2820, 1142, 40);
text(2874, 1170, 'OFFLINE DEMO', { size: 16, weight: 780, spacing: 0.7 });
text(2822, 1212, 'index.html · catalog.html', { size: 15.5 });
text(2822, 1242, 'weights.html', { size: 15.5 });
text(3080, 1264, 'SHA-256 audited', { size: 14.5, fill: C.muted, anchor: 'end' });
add('</g>');

add('</svg>');

async function main() {
  const args = process.argv.slice(2);
  const outputFlag = args.indexOf('--output');
  const output = outputFlag >= 0
    ? path.resolve(args[outputFlag + 1])
    : path.resolve(__dirname, '../docs/figures/goodreads_architecture_js.png');
  if (!output.toLowerCase().endsWith('.png')) throw new Error('--output must name a .png file');
  fs.mkdirSync(path.dirname(output), { recursive: true });
  const svg = out.join('\n');
  const rasterSvg = svg.replace(
    `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}"`,
    `<svg xmlns="http://www.w3.org/2000/svg" width="${W * PRINT_SCALE}" height="${H * PRINT_SCALE}"`,
  );
  const svgPath = output.replace(/\.png$/i, '.svg');
  fs.writeFileSync(svgPath, svg);
  await sharp(Buffer.from(rasterSvg), { limitInputPixels: false })
    .png({ compressionLevel: 9, adaptiveFiltering: true })
    .withMetadata({ density: 300 })
    .toFile(output);
  const metadata = await sharp(output).metadata();
  console.log(`PNG: ${output}`);
  console.log(`SVG: ${svgPath}`);
  console.log(`Dimensions: ${metadata.width} × ${metadata.height}`);
  console.log(`Rendered formulas: ${formulaCount}`);
  console.log(`Embedded iconfont icons: ${iconCache.size}`);
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
