"""A scrambled copy of a checkpoint's update (2026-11-10, wave C34): for every tensor, delta = b - a (float32), its
entries permuted at random within the tensor (seeded), and a + permuted delta written in the base's dtype. Keeps each
tensor's update size and value distribution, scrambles where it lands. Writes one model.safetensors (+ index) and copies
every non-weight file of the base. One GPU (permutation on the device), or CPU.
--mode ulp (2026-11-10, wave C35): the update is taken in units of the stored format's last place (the difference of the
raw 16-bit codes, for bf16 / fp16 tensors) and those integer steps are permuted, so the scrambled copy changes exactly
as many elements by exactly the same numbers of steps (a float delta re-rounded at other positions mostly vanishes:
C34 kept 13% of the changed elements). fp32 tensors (Qwen3.5's A_log and norms; C44) are permuted as float deltas.
    python perturb_ckpt.py --a models/r1llama8b --b runs/consume/xf_r1l_loop_sgd1e3/ckpt --seed 0 --out models/perm_sgd1e3_r1l
"""
import argparse, glob, json, os, shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file

# public: resolve research paths through NTDIFF_ROOT or experiments/_shared.
R = __import__("os").environ.get("NTDIFF_ROOT", ".")
p = argparse.ArgumentParser()
p.add_argument("--a", required=True)
p.add_argument("--b", required=True)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--mode", default="float", choices=["float", "ulp"])
p.add_argument("--cap", type=int, default=16, help="ulp mode: steps above this many places stay in place")
p.add_argument("--out", required=True)
a = p.parse_args()
ab = lambda d: d if d.startswith("/") else f"{R}/{d}"
A, B = ab(a.a), ab(a.b)
dev = "cuda" if torch.cuda.is_available() else "cpu"


def tensors(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        h = safe_open(f, "pt")
        for k in h.keys():
            out[k] = h
    return out


TA, TB = tensors(A), tensors(B)
assert set(TA) == set(TB), "tensor names differ"
g = torch.Generator(device=dev).manual_seed(a.seed)
out, stats = {}, {"tensors": 0, "changed_before": 0, "changed_after": 0, "numel": 0}
for k in sorted(TA):
    x = TA[k].get_tensor(k).to(dev)
    y = TB[k].get_tensor(k).to(dev)
    assert x.dtype == y.dtype and x.shape == y.shape, k
    perm = torch.randperm(x.numel(), generator=g, device=dev)
    if a.mode == "ulp" and x.dtype == torch.float32:
        # 2026-11-10 (C44): Qwen3.5 stores a few small tensors in fp32 (linear-attention A_log and norms; R1-Llama had
        # none). fp32 keeps a permuted float delta without rounding it away, so these are scrambled as in --mode float.
        d = (y - x).flatten()
        z = x + d[perm].view(x.shape)
        stats["fp32_float_permuted"] = stats.get("fp32_float_permuted", 0) + x.numel()
    elif a.mode == "ulp":
        assert x.dtype in (torch.bfloat16, torch.float16), (k, x.dtype)
        # sign-magnitude codes -> a monotone integer key (negative floats: key = -(magnitude bits)), so a step across
        # zero counts as the few places it is, not as a sign-bit jump
        key = lambda t: torch.where(t >= 0, t, -(t + 32768))
        unkey = lambda q: torch.where(q >= 0, q, -q - 32768)
        kx, ky = key(x.view(torch.int16).int()), key(y.view(torch.int16).int())
        u0 = (ky - kx).flatten()
        stats["max_steps"] = max(stats.get("max_steps", 0), int(u0.abs().max()))
        # steps larger than --cap places are changes through the zero region, where a place is tiny: moved onto an
        # ordinary weight they would blow it up (C35's first run). They stay where they were; the rest are permuted
        # among the remaining positions.
        big = u0.abs() > a.cap
        stats["kept_in_place"] = stats.get("kept_in_place", 0) + int(big.sum())
        reg = (~big).nonzero().squeeze(1)
        u = u0.clone()
        u[reg] = u0[reg][torch.randperm(reg.numel(), generator=g, device=dev)]
        z = unkey((kx + u.view(x.shape)).clamp(-32767, 32767)).to(torch.int16).view(x.dtype)
    else:
        d = (y.float() - x.float()).flatten()
        d = d[perm].view(x.shape)
        z = (x.float() + d).to(x.dtype)
    stats["tensors"] += 1
    stats["numel"] += x.numel()
    stats["changed_before"] += int((y != x).sum())
    stats["changed_after"] += int((z != x).sum())
    out[k] = z.cpu()
O = ab(a.out)
os.makedirs(O, exist_ok=True)
save_file(out, os.path.join(O, "model.safetensors"), metadata={"format": "pt"})
json.dump({"metadata": {"total_size": sum(v.numel() * v.element_size() for v in out.values())},
           "weight_map": {k: "model.safetensors" for k in out}}, open(os.path.join(O, "model.safetensors.index.json"), "w"))
for f in os.listdir(A):
    if not f.endswith(".safetensors") and f != "model.safetensors.index.json" and os.path.isfile(os.path.join(A, f)):
        shutil.copyfile(os.path.join(A, f), os.path.join(O, f))
stats.update({"a": a.a, "b": a.b, "seed": a.seed, "mode": a.mode, "cap": a.cap})
json.dump(stats, open(os.path.join(O, "perturb.json"), "w"), indent=1)
print(json.dumps(stats))
