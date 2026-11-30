import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_final_results_manifest import ARTIFACTS, build_manifest
from l2_evaluation_results import full_test_table_rows, validate_full_test

ROOT = Path(__file__).resolve().parents[1]


def test_manifest_is_current_and_all_artifact_hashes_match():
    actual = json.loads((ROOT / "docs/results/manifest.json").read_text(encoding="utf-8"))
    assert actual == build_manifest(ROOT)
    assert {entry["role"] for entry in actual["files"]} == set(ARTIFACTS)
    for entry in actual["files"]:
        data = (ROOT / entry["path"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == entry["sha256"], entry["path"]


def test_final_results_are_complete_and_catalog_matches():
    for mode in ("hybrid", "ensemble"):
        result = json.loads((ROOT / ARTIFACTS[f"l2_{mode}"]).read_text(encoding="utf-8"))
        validate_full_test(result, mode)
        assert len(result["round_metrics"]) == 15
        assert sum(shard["users"] for shard in result["shards"]) == 6000
    ensemble = json.loads((ROOT / ARTIFACTS["l2_ensemble"]).read_text(encoding="utf-8"))
    catalog = json.loads((ROOT / "demo_goodreads/catalog.json").read_text(encoding="utf-8"))
    assert catalog["l2"]["table_rows"] == full_test_table_rows(ensemble)


def test_formal_report_contains_final_l2_analysis():
    report = (ROOT / ARTIFACTS["formal_report"]).read_text(encoding="utf-8")
    for heading in ("文本画像 L2 精排", "全量最终指标", "配对显著性与结论边界",
                    "全部 15 轮 NDCG@10", "并行复现、时延与最终文件"):
        assert heading in report
    for mode in ("hybrid", "ensemble"):
        result = json.loads((ROOT / ARTIFACTS[f"l2_{mode}"]).read_text(encoding="utf-8"))
        assert f"{result['l1']['ndcg@10']:.6f}" in report
        assert f"{result['l2']['ndcg@10']:.6f}" in report
        for depth in (3, 5, 15):
            value = result["round_metrics"][depth - 1]["ndcg@10"]
            assert f"{value:.6f}" in report
    assert "区间不含零，提升显著" in report
    assert "点估计提升，但证据不足" in report
    assert "正式结果（统一重跑口径）" in report
    assert "历史 L1 结果（非本次统一口径）" in report
    assert report.index("正式结果（统一重跑口径）") < report.index("历史 L1 结果（非本次统一口径）")
    assert "513.9ms" in report
