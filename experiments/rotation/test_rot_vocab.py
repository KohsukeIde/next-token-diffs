# Local synthetic test of code/rot_vocab.py: a planted rotation between two embedding tables is recovered and the
# outputs have rot_fit.py's format. /usr/bin/python3 test_rot_vocab.py <code dir> <tmp dir>
def main(argv=None):
    import sys
    if argv is None:
        argv = sys.argv[1:]
    import hashlib, json, os, subprocess, sys
    import numpy as np, torch
    from safetensors.torch import save_file
    code, tmp = argv[0], argv[1]
    rng = np.random.default_rng(0)
    V, ds, dt, L = 4000, 16, 24, 6
    X = rng.standard_normal((V, ds))
    Q, _ = np.linalg.qr(rng.standard_normal((dt, dt)))
    Rtrue = Q[:, :ds]                                   # [dt, ds], orthonormal columns
    Y = 2.5 * X @ Rtrue.T + 0.01 * rng.standard_normal((V, dt)) + 0.3
    for name, E in (("src", X), ("rec", Y)):
        d = os.path.join(tmp, name); os.makedirs(d, exist_ok=True)
        save_file({"model.language_model.embed_tokens.weight": torch.tensor(E, dtype=torch.float32)}, os.path.join(d, "model.safetensors"))
        open(os.path.join(d, "tokenizer.json"), "w").write("{}")
    u = {s: rng.standard_normal(ds) for s in (15, 19)}
    u = {s: v / np.linalg.norm(v) for s, v in u.items()}
    np.savez(os.path.join(tmp, "source.npz"), layers=np.array([15, 19]), u_15=u[15], u_19=u[19])
    ref = {}
    for s in (15, 19):
        r = rng.standard_normal((4, ds)); r /= np.linalg.norm(r, axis=1, keepdims=True)
        ref["r_src_%d" % s] = r
        ref["u_map_%d" % s] = np.repeat((Rtrue @ u[s])[None], L, 0).astype(np.float32)
        ref["r_map_%d" % s] = np.zeros((4, L, dt), np.float32)
    np.savez(os.path.join(tmp, "ref.npz"), **ref)
    sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    fd = os.path.join(tmp, "file"); os.makedirs(fd, exist_ok=True)
    open(os.path.join(fd, "seqs.jsonl"), "w").write("\n".join(json.dumps({"ids": [int(i) for i in rng.integers(0, V, 600)], "start": 1, "id": k}) for k in range(8)) + "\n")
    json.dump({"sha256": {"rec": sha(os.path.join(tmp, "rec", "model.safetensors")), "source": sha(os.path.join(tmp, "source.npz")), "rot": "x", "seqs": "s", "labels": "l"},
               "partition": {"fit": [0], "diagnostic": [1], "loop": [2], "random": [3]}}, open(os.path.join(tmp, "ref.json"), "w"))
    out = os.path.join(tmp, "out")
    test_paths = [os.path.abspath(os.path.join(code, "..", "_shared")), os.environ.get("PYTHONPATH", "")]
    r = subprocess.run([sys.executable, os.path.join(code, "rot_vocab.py"), "--src", os.path.join(tmp, "src"), "--rec", os.path.join(tmp, "rec"), "--source", os.path.join(tmp, "source.npz"),
                        "--ref-rot", os.path.join(tmp, "ref.npz"), "--ref-json", os.path.join(tmp, "ref.json"), "--file", fd, "--out", out], cwd=code, capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in test_paths if p)))
    print(r.stdout[-600:], r.stderr[-1500:]); assert r.returncode == 0
    rep = json.load(open(os.path.join(out, "vocab.json")))
    for name in ("all", "seen"):
        z = np.load(os.path.join(out, name, "rot.npz")); m = json.load(open(os.path.join(out, name, "rot.json")))
        assert set(z.files) == {"u_map_15", "u_map_19", "r_src_15", "r_src_19", "r_map_15", "r_map_19"}
        assert z["u_map_15"].shape == (L, dt) and z["r_map_19"].shape == (4, L, dt)
        for s in (15, 19):
            assert abs(float(z["u_map_%d" % s][0] @ (Rtrue @ u[s])) - 1) < 1e-3, name
            assert min(rep["variants"][name]["cos_to_activation_fit"][str(s)]) > 0.999
        assert m["sha256"]["rot"] == sha(os.path.join(out, name, "rot.npz")) and m["partition"]["loop"] == [2]
        assert rep["variants"][name]["r2"] > 0.99 and abs(rep["variants"][name]["scale"] - 2.5) < 0.05
    print("TEST PASSED")


if __name__ == "__main__":
    main()
