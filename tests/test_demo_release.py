from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from audit_demo_release import audit


def test_shipped_pages_and_report_agree():
    root = Path(__file__).resolve().parents[1]
    result = audit(root)
    assert result['cases'] == 12
    assert result['full_test_results'] == 'docs/results/benchmark_v2_l2_15r178_ensemble.json'
    html = (root / 'demo_goodreads/catalog.html').read_text(encoding='utf-8')
    assert "if(name.startsWith('__l2_'))return null" not in html
    assert "DATA.l2.table_rows.find" in html
