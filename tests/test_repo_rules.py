"""Repository-wide checks that protect the course rules."""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
MAX_FILE_MB = 50


def test_required_files_exist():
    for name in ["README.md", "LICENSE", "THIRD_PARTY_LICENSES.md", "TRAINING_DATA_POLICY.md",
                 "COURSE_CURRICULUM.md", "HARDWARE_REQUIREMENTS.md", "requirements.txt"]:
        assert (ROOT / name).is_file(), f"missing {name}"


def test_every_requirement_is_pinned():
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            assert re.fullmatch(r"[A-Za-z0-9_.\-]+==[0-9][A-Za-z0-9_.]*", line), f"not pinned: {line}"


def test_no_large_or_weight_files_committed():
    banned = {".pt", ".pth", ".ckpt", ".safetensors", ".gguf", ".bin", ".onnx"}
    for path in ROOT.rglob("*"):
        # outputs/, data/raw/ and data/processed/ are git-ignored: scripts write results, downloads,
        # token files and saved models there when you run them; checkpoints/ holds models from train.py
        ignored = {".git", ".venv", "outputs", "raw", "processed", "checkpoints"}
        if ignored & set(path.parts) or not path.is_file():
            continue
        assert path.suffix not in banned, f"weights file in repo: {path}"
        assert path.stat().st_size < MAX_FILE_MB * 1024 * 1024, f"file over {MAX_FILE_MB} MB: {path}"
