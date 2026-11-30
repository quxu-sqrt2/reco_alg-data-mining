from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from audit_demo_release import audit


def test_shipped_pages_and_report_agree():
    result = audit(Path(__file__).resolve().parents[1])
    assert result['cases'] == 12
