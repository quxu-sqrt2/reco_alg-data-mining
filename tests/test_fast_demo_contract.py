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
    assert "if(!cfg.llm_base || !cfg.llm_key || !cfg.llm_model) return fallback;" in html
    assert 'model: cfg.llm_model,' in html
    assert "cfg.llm_model = el.querySelector('#cfg-llm-model').value.trim();" in html
    assert 'thinking:{type:\'disabled\'}' in html
    assert "el.querySelector(id).addEventListener('input', function(){" in html
    assert html.count('collect(); saveCfg();') >= 4
    assert 'id="cfg-llm-model" placeholder="模型名称（必填）" required' in html
