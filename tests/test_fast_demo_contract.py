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


def test_graph_is_default_and_l2_runs_only_on_demand():
    root = Path(__file__).resolve().parents[1]
    html = (root / 'demo_goodreads/home.html').read_text(encoding='utf-8')
    assert "document.getElementById('reco').addEventListener('click', function(){ showResult('graph'); });" in html
    assert 'schedulePrefetch' not in html
    # Only the function definition and the explicit L2-mode call may remain.
    assert html.count('prefetchL2(') == 2
    assert "btn.addEventListener('click', function(){ showResult(btn.dataset.mode); });" in html
    assert "CFG_KEY = 'demo_cfg_v2_deepseek', LEGACY_CFG_KEY = 'demo_cfg_v1'" in html
    assert "saved = {l2_base:old.l2_base, l2_key:old.l2_key};" in html
    assert html.count("|| 'deepseek-v4-flash'") >= 2
    assert "PROFILE_CACHE_KEY = 'demo_profile_cache_v6_deepseek'" in html
    assert 'thinking:{type:\'disabled\'}' in html
