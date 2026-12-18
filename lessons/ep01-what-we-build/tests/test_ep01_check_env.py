"""Tests for Ep 1: check_env.py. Run with:  pytest"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_env  # noqa: E402


def test_python_version_rule():
    assert check_env.check_python((3, 12, 0))["ok"] is True
    assert check_env.check_python((3, 13, 5))["ok"] is True
    assert check_env.check_python((3, 11, 9))["ok"] is False


def test_parse_requirements_reads_pins_and_skips_comments(tmp_path):
    req = tmp_path / "requirements.txt"
    req.write_text("# comment\ntorch==2.16.0\n\nNumPy==2.5.5  # maths\n", encoding="utf-8")
    assert check_env.parse_requirements(req) == {"torch": "2.16.0", "numpy": "2.5.5"}


def test_build_label_after_plus_is_ignored():
    assert check_env.same_version("2.16.0+cu132", "2.16.0")
    assert check_env.same_version("2.16.0", "2.16.0")
    assert not check_env.same_version("2.15.1", "2.16.0")


def test_missing_package_is_reported():
    result = check_env.check_packages({"a-package-that-does-not-exist": "1.0.0"})
    assert result[0]["status"] == "MISSING"


def test_hardware_tags():
    assert check_env.hardware_tags("cpu", None)["Colab"].startswith("use free Google Colab")
    assert check_env.hardware_tags("cuda", 14.6)["GPU16"] == "ready on this machine"
    assert check_env.hardware_tags("cuda", 8.0)["GPU16"].startswith("needs")


def test_smoke_test_on_cpu():
    result = check_env.smoke_test("cpu", size=32)
    assert result["ok"] and result["gradient_ok"] and result["matches_cpu"]


def test_main_writes_both_output_files(tmp_path, capsys):
    exit_code = check_env.main(["--out-dir", str(tmp_path)])
    text = (tmp_path / "env_report.txt").read_text(encoding="utf-8")
    data = json.loads((tmp_path / "env_report.json").read_text(encoding="utf-8"))
    assert "RESULT:" in text and "RESULT:" in capsys.readouterr().out
    assert data["result"] in {"READY", "READY WITH WARNINGS"}
    assert exit_code == 0
