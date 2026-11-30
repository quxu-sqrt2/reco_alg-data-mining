"""Check the shipped results and assets without running paid APIs or model inference."""
import hashlib
import json
import re
from html.parser import HTMLParser
from pathlib import Path

import numpy as np

from replay_profile_l2_demo import metrics
from l2_evaluation_results import load_full_test_table_rows


def audit(root=Path('.')):
    demo = root / 'demo_goodreads'
    report = json.loads((root / 'docs/profile_l2_demo_results.json').read_text(encoding='utf-8'))
    data = {}
    for name in ('catalog', 'catalog_profile', 'weights'):
        value = json.loads((demo / (name + '.json')).read_text(encoding='utf-8'))
        html = (demo / (name + '.html')).read_text(encoding='utf-8')
        embedded = re.search(r'const DATA\s*=\s*(.*?);\s*const \$', html, re.S)
        assert embedded and json.loads(embedded[1]) == value, f'{name}: HTML/JSON disagree'
        assert len(value['models']) == len(set(value['models'])), f'{name}: duplicate model options'
        data[name] = value
    profile = data['catalog_profile']
    assert '178' in profile['replay_provenance']['schedule']
    for depth in (0, 3, 4, 10):
        rows = []
        for case in profile['cases']:
            candidates = case['l2']['candidates']
            assert len(candidates) == len({b['id'] for b in candidates}) == 30
            perm = list(range(30)) if not depth else case['l2']['replay'][str(depth)]
            assert sorted(perm) == list(range(30)), f'round {depth}: not a permutation'
            rows.append(metrics(case, perm))
        for key in rows[0]:
            np.testing.assert_allclose(np.mean([r[key] for r in rows]), report['summary'][str(depth)][key])
    expected_rows = load_full_test_table_rows(root)
    assert data['catalog']['l2']['table_rows'] == expected_rows, 'catalog differs from authoritative 15/178 full-test results'

    class References(HTMLParser):
        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            target = attrs.get('src') if tag in ('script', 'img') else attrs.get('href') if tag == 'a' else None
            if not target or target.startswith(('http:', 'https:', '#', 'data:', 'javascript:')):
                return
            path = target.split('?', 1)[0].split('#', 1)[0]
            if path == 'local_config.js':  # Optional, deliberately ignored local credentials.
                return
            assert (demo / path).is_file(), f'missing local asset: {path}'

    for path in demo.glob('*.html'):
        References().feed(path.read_text(encoding='utf-8'))
    result = {'source_commit': '15r178-sharded-full-test', 'inference': '7 user shards × 2 L1 modes on A100; complete 15/178 rerun', 'cases': len(profile['cases']), 'verified_tiers': [0, 3, 4, 10],
              'scope': '12 fixed cases plus 6000-user repaired-network full-test results',
              'full_test_results': 'docs/results/benchmark_v2_l2_15r178_ensemble.json',
              'summary': report['summary'],
              'files': {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in (demo / 'home.html', demo / 'l2engine.js', root / 'docs/profile_l2_demo_results.json')}}
    return result


if __name__ == '__main__':
    result = audit()
    Path('docs/demo_release_audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Verified HTML/JSON pairs, unique models, 12 cases × 4 tiers, metrics and local page assets')
