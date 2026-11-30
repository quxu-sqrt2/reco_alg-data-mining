"""Render the revised poster and detail crops for layout review."""
from pathlib import Path
import sys
import fitz

ROOT = Path(__file__).resolve().parents[1]
pdf = ROOT / (sys.argv[1] if len(sys.argv) > 1 else 'output/pdf/ai3602_goodreads_poster_en_a1_detail_revision.pdf')
out = ROOT / 'tmp/pdfs'
out.mkdir(parents=True, exist_ok=True)
with fitz.open(pdf) as doc:
    assert len(doc) == 1
    page = doc[0]
    page.get_pixmap(matrix=fitz.Matrix(.8, .8)).save(str(out / 'poster_revised.png'))
    for name, box in {
        'equations': (1900, 180, 2340, 975),
        'strategy': (35, 1330, 560, 1648),
        'results': (575, 1000, 1475, 1645),
        'evidence': (1495, 1000, 2350, 1645),
    }.items():
        scale = page.rect.width / 2385
        clip = fitz.Rect(*(v * scale for v in box))
        page.get_pixmap(matrix=fitz.Matrix(1.4, 1.4), clip=clip).save(str(out / f'revised_{name}.png'))
    print('Page:', page.rect, 'pages:', len(doc))
