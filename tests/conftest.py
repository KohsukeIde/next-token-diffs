from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pytest
from helpers import cpu_runtime

@pytest.fixture
def runtime(monkeypatch, tmp_path):
    return cpu_runtime(monkeypatch, tmp_path)
