"""Give a diff file (dump_labels.py dir) its identity: content hashes of seqs.jsonl and labels.npz, the tokenizer digest
of the source original (the vocabulary the stored token ids refer to), the source models' weight hashes, a schema tag,
and the edit's strength in the source's own coordinates: per-position KL(q || p_orig) with q = p_orig * exp(lp_e - lp_b)
on the stored tokens U, plus tail-aware KL using lp_e - lp_b - ctail when available.
Both use full-vocabulary normalisation and the stored original probabilities. Array payload bytes are counted
for every NPZ member. Written into meta.json
"artifact"; consume.py refuses a file whose bytes or tokenizer do not match it. CPU only.
    python -m ntdiff.file.stamp --dirs D1+D2 [--tok-of models/base2b+models/base4b]  (also prints those tokenizers' digests)
"""
from __future__ import annotations
from typing import Any
import argparse, hashlib, json, os

import numpy as np

R = os.environ.get("NTDIFF_ROOT", ".")


def sha256(path: str, buf: int=1 << 24) -> Any:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(buf)
            if not b:
                return h.hexdigest()
            h.update(b)


def tokenizer_digest(path: str) -> Any:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    return hashlib.sha256(json.dumps(sorted(tok.get_vocab().items())).encode()).hexdigest()


def kl_to_orig(ids: np.ndarray, le: np.ndarray, lb: np.ndarray, alpha: float=1.0, chunk: int=1 << 18, ctail: np.ndarray | None=None, tail_b: np.ndarray | None=None) -> np.ndarray:
    """Full-vocabulary KL with delta alpha * (le - lb - ctail) on U, zero elsewhere.

    ctail=None retains the historical no-tail calculation exactly. The stored
    log-probabilities determine original mass on U; its complement supplies
    the outside-U contribution without requiring individual tail probabilities.
    """
    # Outside U the logit delta is zero; its original mass participates in Z.
    out = np.empty(ids.shape[0], np.float64)
    for a in range(0, ids.shape[0], chunk):
        v = ids[a:a + chunk] >= 0
        lbb = np.where(v, lb[a:a + chunk].astype(np.float64), -np.inf)
        d = np.where(v, alpha * (le[a:a + chunk].astype(np.float64) - lb[a:a + chunk].astype(np.float64)), 0.0)
        if ctail is not None:
            d = np.where(v, d - alpha * ctail[a:a + chunk].astype(np.float64)[:, None], 0.0)
        p = np.exp(lbb)
        if tail_b is not None:   # 1 - sum(p_U) loses mass to rounding on near-deterministic rows; use the stored tail
            rest = np.exp(tail_b[a:a + chunk].astype(np.float64))
            z0 = p.sum(1) + rest
            p, rest = p / z0[:, None], rest / z0
        else:
            rest = np.clip(1.0 - p.sum(1), 0.0, None)
        pe = p * np.exp(d)
        Z = pe.sum(1) + rest
        out[a:a + chunk] = (pe * d).sum(1) / Z - np.log(Z)
    return out


def stamp(d: Any, force: bool=False, hash_weights: bool=True) -> Any:
    mp = os.path.join(d, "meta.json")
    meta = json.load(open(mp))
    if "artifact" in meta and not force:
        return meta["artifact"]
    z = np.load(os.path.join(d, "labels.npz"))
    kl = kl_to_orig(z["ids"], z["lp_e"], z["lp_b"])
    src = {}
    inherited = (meta.get("source_artifact") or {}).get("source") or {}
    for role in ("edit", "orig"):
        name = meta.get(role)
        if name:
            f = f"{R}/models/{name}/model.safetensors"
            if hash_weights:
                src[role] = {"name": name, "model_sha256": sha256(f) if os.path.exists(f) else None}
            else:   # 2026-11-07: no weight file is opened; the hash is the one the source file recorded
                src[role] = {"name": name, "model_sha256": (inherited.get(role) or {}).get("model_sha256"),
                             "inherited": True}
    art = {"schema": "wspc-diff-v1",
           "seqs_sha256": sha256(os.path.join(d, "seqs.jsonl")),
           "labels_sha256": sha256(os.path.join(d, "labels.npz")),
           "tokenizer_sha256": tokenizer_digest(f"{R}/models/{meta.get('coordinate_tokenizer') or meta.get('orig', 'base')}"),
           "source": src,
           "positions": int(z["ids"].shape[0]), "width": int(z["ids"].shape[1]),
           "kl_q_orig_mean": float(kl.mean()), "kl_q_orig_q50": float(np.quantile(kl, .5)),
           "kl_q_orig_q99": float(np.quantile(kl, .99)), "kl_q_orig_max": float(kl.max())}
    kt = kl_to_orig(z["ids"], z["lp_e"], z["lp_b"], ctail=z["ctail"] if "ctail" in z.files else None,
                    tail_b=z["tail_b"] if "tail_b" in z.files else None)
    art.update({"kl_q_orig_tail_mean": float(kt.mean()), "kl_q_orig_tail_q50": float(np.quantile(kt, .5)),
                "kl_q_orig_tail_q99": float(np.quantile(kt, .99)), "kl_q_orig_tail_max": float(kt.max()),
                "kl_tail_codec": "ctail" if "ctail" in z.files else "no_tail",
                "array_bytes": {k: int(z[k].nbytes) for k in z.files},
                "arrays_total_bytes": sum(int(z[k].nbytes) for k in z.files)})
    meta["artifact"] = art
    json.dump(meta, open(mp, "w"), indent=1)
    return art


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dirs", required=True)
    p.add_argument("--tok-of", default="")
    p.add_argument("--force", type=int, default=0)
    a = p.parse_args()
    for d in a.dirs.split("+"):
        d = d if d.startswith("/") else f"{R}/{d}"
        print(d, json.dumps(stamp(d, bool(a.force))), flush=True)
    for m in [x for x in a.tok_of.split("+") if x]:
        print("tokenizer", m, tokenizer_digest(m if m.startswith("/") else f"{R}/{m}"), flush=True)


if __name__ == "__main__":
    main()
