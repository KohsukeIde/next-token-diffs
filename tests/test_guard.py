"""The trainers' file-access guard (ntdiff.train.consume.guard_decision): a path under NTDIFF_ROOT must be one of the
declared inputs, wherever the root lives (also under /home/), while runtime caches outside the root are only logged."""
from ntdiff.train.consume import guard_decision


def test_root_under_home_is_guarded():
    root = "/home/u/work"
    allowed = ["/home/u/work/models/base2b", "/home/u/work/files/loop_random_text"]
    assert guard_decision("/home/u/work/datasets/MATH-500/test.jsonl", root, allowed) == "deny"
    assert guard_decision("/home/u/work/models/base2b/model.safetensors", root, allowed) == "log"
    assert guard_decision("/home/u/work/files/loop_random_text/labels.npz", root, allowed) == "log"
    assert guard_decision("/home/u/.cache/triton/kernel.json", root, allowed) == "log"


def test_root_elsewhere():
    root = "/data/run"
    allowed = ["/data/run/models/base2b"]
    assert guard_decision("/data/run/data/chat_held.jsonl", root, allowed) == "deny"
    assert guard_decision("/data/run/models/base2b/config.json", root, allowed) == "log"
    assert guard_decision("/home/u/.cache/torch/kernels/x", root, allowed) == "log"
    assert guard_decision("/usr/lib/python3/site-packages/x.py", root, allowed) == "pass"


def test_prefixes_are_path_components():
    assert guard_decision("/data/run2/x", "/data/run", []) == "pass"
    assert guard_decision("/data/run/models/base2b_old/x", "/data/run", ["/data/run/models/base2b"]) == "deny"
    assert guard_decision("/data/run/models/base2b", "/data/run/", ["/data/run/models/base2b"]) == "log"
