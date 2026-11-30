import hashlib
import json
import re
from pathlib import Path


def test_fast_demo_source_is_preserved():
    root = Path(__file__).resolve().parents[1]
    contract = json.loads((root / 'docs/fast_demo_contract.json').read_text(encoding='utf-8'))
    for name, expected in contract['sha256'].items():
        text = (root / name).read_text(encoding='utf-8')
        assert hashlib.sha256(text.encode()).hexdigest() == expected, name
    html = (root / 'demo_goodreads/home.html').read_text(encoding='utf-8')
    scripts = '\n'.join(re.findall(r'<script(?:\s[^>]*)?>(.*?)</script>', html, re.S))
    assert hashlib.sha256(scripts.encode()).hexdigest() == contract['home_inline_sha256']
