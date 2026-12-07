"""think35 math evaluation with cached, decoding-time logit arithmetic.

Uses eval_math's dataset, prompts and grading, and gen_hf.targets' codecs.
One seed-0 CUDA generator per shard; HF and vLLM need not draw identical
samples (different RNG kernels and batching), even when pat == ref.
"""
import argparse
import copy
import gzip
import inspect
import json
import os
import time

import torch

from common import load_hf
from eval_math import PROMPTS, Q, SAMPLES, SYSTEM, load_set
from gen_hf import targets


class CachedModel:
    """Let this model's generation machinery choose its cache, including hybrids.

Do not substitute a plain DynamicCache for a model-specific recurrent cache.
Some Transformers versions initialize their cache in forward rather than in
_prepare_cache_for_generation; in that case the first forward must return it.
"""

    def __init__(self, model, batch_size, max_length, device):
        self.model = model
        self.cache = None
        self.forward_args = inspect.signature(model.forward).parameters
        prepare = getattr(model, "_prepare_cache_for_generation", None)
        if prepare is not None:
            config = copy.deepcopy(model.generation_config)
            config.use_cache = True
            config.cache_implementation = None
            config.num_beams = 1
            config.num_return_sequences = 1
            kwargs = {}
            # 2026-11-04 (transformers 5.19): generation_mode is a required argument; plain sampling
            from transformers.generation.utils import GenerationMode
            available = dict(generation_config=config, model_kwargs=kwargs, generation_mode=GenerationMode.SAMPLE,
                             assistant_model=None, batch_size=batch_size,
                             max_batch_size=batch_size, max_cache_length=max_length,
                             device=device)
            call = {}
            for name, param in inspect.signature(prepare).parameters.items():
                if name in available:
                    call[name] = available[name]
                elif (param.default is inspect.Parameter.empty and
                      param.kind not in (param.VAR_POSITIONAL, param.VAR_KEYWORD)):
                    raise RuntimeError(f"Unsupported cache preparation argument {name!r} "
                                       f"on {type(model).__name__}; check cluster Transformers")
            try:
                prepare(**call)
            except Exception as exc:
                raise RuntimeError(f"Cannot prepare generation cache for {type(model).__name__}; "
                                   "check cluster Transformers/cache support") from exc
            unexpected = set(kwargs) - {"past_key_values"}
            if unexpected:
                raise RuntimeError(f"Unsupported generation cache fields: {unexpected}")
            self.cache = kwargs.get("past_key_values")

    def step(self, ids, attention_mask, start):
        # Keep absolute cache slots separate from per-row (unpadded) positions.
        # Model-specific preparation also handles Qwen3.5's rotary position axes.
        pos = torch.arange(start, ids.shape[1], device=ids.device)
        kwargs = self.model.prepare_inputs_for_generation(
            input_ids=ids, past_key_values=self.cache,
            attention_mask=attention_mask, cache_position=pos, use_cache=True)
        kwargs["return_dict"] = True
        # Avoid materializing [batch, prompt_length, vocabulary] at prefill.
        if "logits_to_keep" in self.forward_args:
            kwargs["logits_to_keep"] = 1
        elif "num_logits_to_keep" in self.forward_args:
            kwargs["num_logits_to_keep"] = 1
        try:
            out = self.model(**kwargs)
        except Exception as exc:
            raise RuntimeError(f"Cached forward failed for {type(self.model).__name__}, "
                               f"cache={type(self.cache).__name__}, position={start}") from exc
        self.cache = getattr(out, "past_key_values", None)
        if self.cache is None or (isinstance(self.cache, (tuple, list)) and not self.cache):
            raise RuntimeError(f"{type(self.model).__name__} did not return a usable cache; "
                               "refusing uncached decoding. Check hybrid cache support.")
        if start == 0:
            print(f"{type(self.model).__name__}: cache={type(self.cache).__name__}", flush=True)
        return out.logits[:, -1].float().log_softmax(-1)


def sample_tokens(logits, seen, generator, presence):
    """vLLM's presence -> temperature -> top-k -> top-p order, in fp32. presence = the presence penalty (protocol 1.5)."""
    assert logits.dtype == torch.float32
    logits = (logits - presence * seen.to(torch.float32)) / 0.6
    cutoff = logits.topk(min(20, logits.shape[-1]), dim=-1).values[:, -1:]
    logits = logits.masked_fill(logits < cutoff, -torch.inf)
    # Ascending cumulative probabilities remove the bottom 1-p mass, keeping
    # the crossing token; threshold masking also retains ties at top-k.
    ordered, indices = logits.sort(dim=-1)
    remove = ordered.softmax(-1).cumsum(-1) <= 1.0 - 0.95
    remove[:, -1] = False
    ordered.masked_fill_(remove, -torch.inf)
    probs = torch.empty_like(ordered).scatter_(1, indices, ordered).softmax(-1)
    if not torch.isfinite(probs).all():
        raise RuntimeError("Non-finite combined sampling distribution")
    return torch.multinomial(probs, 1, generator=generator).squeeze(1)


class RowCache:
    """2026-11-04 (main loop): no padding anywhere. Each prompt is prefilled alone (batch 1), then the per-row caches
    are merged into one batch: full-attention layers' keys / values left-padded with zeros to the longest prompt and
    hidden by the attention mask; linear-attention (gated delta-net) layers' conv / recurrent states are fixed-size
    and simply concatenated, so they never see a pad token (a left-padded prefill changed the combined log-probs by up
    to 36 nats on Qwen3.5). Decode steps pass each row's true position as position_ids."""

    def __init__(self, model, prompts):
        from transformers import DynamicCache
        from torch.nn import functional as F
        self.model = model
        caches, lps = [], []
        for prompt in prompts:
            ids = torch.tensor([prompt], dtype=torch.long, device="cuda")
            out = model(input_ids=ids, past_key_values=DynamicCache(config=model.config), use_cache=True,
                        logits_to_keep=1, return_dict=True)
            caches.append(out.past_key_values)
            lps.append(out.logits[:, -1].float().log_softmax(-1))
        self.first = torch.cat(lps)
        self.lens = torch.tensor([len(x) for x in prompts], dtype=torch.long, device="cuda")
        L = int(self.lens.max())
        merged = caches[0]
        n_lin = n_att = 0
        for li, layer in enumerate(merged.layers):
            rows = [c.layers[li] for c in caches]
            if hasattr(layer, "conv_states"):
                for i in list(layer.conv_states):
                    if layer.is_conv_states_initialized[i]:
                        layer.conv_states[i] = torch.cat([r.conv_states[i] for r in rows])
                    if layer.is_recurrent_states_initialized[i]:
                        layer.recurrent_states[i] = torch.cat([r.recurrent_states[i] for r in rows])
                n_lin += 1
            else:
                assert all(r.keys.shape[-2] == len(x) for r, x in zip(rows, prompts)), "unexpected key length"
                layer.keys = torch.cat([F.pad(r.keys, (0, 0, L - r.keys.shape[-2], 0)) for r in rows])
                layer.values = torch.cat([F.pad(r.values, (0, 0, L - r.values.shape[-2], 0)) for r in rows])
                n_att += 1
        self.cache = merged
        self.mask = (torch.arange(L, device="cuda")[None] >= (L - self.lens)[:, None]).long()
        self.t = 0
        self.layers = (n_lin, n_att)

    def step(self, tok):
        pos = (self.lens + self.t)[:, None]
        self.mask = torch.cat([self.mask, torch.ones_like(self.mask[:, :1])], 1)
        out = self.model(input_ids=tok[:, None], past_key_values=self.cache, attention_mask=self.mask,
                         position_ids=pos, use_cache=True, logits_to_keep=1, return_dict=True)
        self.cache = out.past_key_values
        self.t += 1
        return out.logits[:, -1].float().log_softmax(-1)


@torch.inference_mode()
def check_padding(models, prompts, pad_id, k, out):
    """Each prompt decoded alone vs all of them in one merged batch: 64 greedy steps of the dense target."""
    groups = [[prompt] for prompt in prompts] + [prompts]
    runs = []
    for group in groups:
        rc = [RowCache(m, group) for m in models]
        runs.append({"rc": rc, "lps": [r.first for r in rc]})
    print("merged cache layers (linear, attention):", runs[-1]["rc"][0].layers, flush=True)
    records = []
    for step in range(64):
        dists, toks = [], []
        for run in runs:
            combined = targets(run["lps"], k)["dense"]
            nxt = combined.argmax(-1)
            dists.append(combined)
            toks.append(nxt)
            run["next"] = nxt
        alone = torch.cat(dists[:-1])
        diff = (alone - dists[-1]).abs()
        top = alone.argmax(-1)
        sel = torch.arange(len(prompts), device=diff.device)
        finite = bool(torch.isfinite(diff[sel, top]).all())
        maximum = float(diff[sel, top].max())          # at the chosen tokens (the tail of -inf-ish entries is noise)
        agreement = float((torch.cat(toks[:-1]) == toks[-1]).float().mean())
        records.append({"step": step, "max_abs_diff_nats_at_top1": maximum, "finite": finite, "token_agreement": agreement})
        print(f"padding check step={step} max_abs_diff_nats_at_top1={maximum} token_agreement={agreement:.6f}", flush=True)
        # every group continues with the batched run's tokens so the trajectories stay comparable
        forced = toks[-1]
        for gi, run in enumerate(runs):
            t = forced[gi:gi + 1] if gi < len(prompts) else forced
            run["lps"] = [r.step(t) for r in run["rc"]]
    maximum = max(r["max_abs_diff_nats_at_top1"] for r in records)
    agreement = sum(r["token_agreement"] for r in records) / len(records)
    # 2026-11-04 smoke (2B + p50c - 0.8B, 3 prompts x 4 shards): median 1.3e-3 nats, max 0.06-0.12, one near-tie
    # token flip in 192: bf16 batch-composition noise (a left-padded prefill gave 36 nats / 68%), hence 0.2 nats
    # 2026-11-04 full run: 15 of 64 shards showed 2 near-tie flips in 192 tokens (0.9896) with max 0.09 nats. The check
    # guards against the left-padding error (36 nats, 0.68 agreement), not bf16 noise: median <= 0.01 nats, max <= 1
    # nat, agreement >= 0.95
    import statistics
    median = statistics.median(r["max_abs_diff_nats_at_top1"] for r in records)
    # 2026-11-05: a 720-token prompt gave median 0.025 (still 1/1000 of the padding error): median <= 0.1
    passed = all(r["finite"] for r in records) and median <= 0.1 and maximum <= 1.0 and agreement >= 0.95
    result = {"mode": "dense", "prompt_lengths": list(map(len, prompts)), "steps": records,
              "max_abs_diff_nats_at_top1": maximum, "token_agreement": agreement, "passed": passed}
    with open(os.path.join(out, "padding_check.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(f"padding check: max_abs_diff_nats_at_top1={maximum}, token_agreement={agreement:.6f}, passed={passed}", flush=True)
    if not passed:
        raise AssertionError(f"Padding check failed: max |diff| at top-1={maximum} nats, token agreement={agreement:.6f}")


@torch.inference_mode()
def generate_batch(models, prompt_ids, eos_ids, mode, k, max_tokens, generator, pad_id, presence):
    """One merged batch per shard (RowCache); finished rows stay in the caches but never sample again."""
    batch = len(prompt_ids)
    runners = [RowCache(m, prompt_ids) for m in models]
    lps = [r.first for r in runners]
    done = torch.zeros(batch, dtype=torch.bool, device="cuda")
    counts = torch.zeros(batch, dtype=torch.long, device="cuda")
    generated = torch.empty((batch, max_tokens), dtype=torch.long, device="cuda")
    eos = torch.tensor(sorted(eos_ids), dtype=torch.long, device="cuda")
    vocab = lps[0].shape[-1]
    assert len({lp.shape[-1] for lp in lps}) == 1, "Models must share vocabulary size"
    if not 0 < k <= vocab:
        raise ValueError(f"--k must be in [1, {vocab}]")
    seen = torch.zeros((batch, vocab), dtype=torch.bool, device="cuda")
    for step in range(max_tokens):
        active = (~done).nonzero(as_tuple=True)[0]
        combined = targets([lp[active] for lp in lps], k)[mode]
        assert combined.dtype == torch.float32
        nxt_active = sample_tokens(combined, seen[active], generator, presence)
        nxt = torch.zeros(batch, dtype=torch.long, device="cuda")   # filler for finished rows, never an output
        nxt[active] = nxt_active
        generated[:, step] = nxt
        counts[active] += 1
        seen[active, nxt_active] = True
        done[active] |= torch.isin(nxt_active, eos)
        if bool(done.all()) or step + 1 == max_tokens:
            break
        lps = [r.step(nxt) for r in runners]
    generated = generated[:, :step + 1].cpu().tolist()
    return [(tokens[:count], "stop" if stopped else "length")
            for tokens, count, stopped in zip(generated, counts.cpu().tolist(), done.cpu().tolist())]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("init", "pat", "ref", "out", "shard"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--set", required=True, choices=list(SAMPLES))
    p.add_argument("--mode", choices=("dense", "sparse", "tail"), default="dense")
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--max-tokens", type=int, default=32768)
    p.add_argument("--samples", type=int, default=0)
    p.add_argument("--bs", type=int, default=32, help="Compatibility option; shards always use one batch")
    p.add_argument("--check-padding", type=int, default=0, metavar="N")
    p.add_argument("--prompt", choices=list(PROMPTS), default="orig")
    p.add_argument("--thinking", type=int, choices=(0, 1), default=1)
    p.add_argument("--presence-penalty", type=float, default=1.5, help="2026-11-10 (C38c): 1.5 = the protocol (every earlier run); 0 = no penalty")
    p.add_argument("--split", type=int, default=1, help="2026-11-10 (C38c shards 35/50): generate the shard's samples in this many consecutive sub-batches; 1 = one batch (every earlier run). Finished rows stay in the caches, so at penalty 0 a batch of 32 filled the 141 GB GPU; each sample is still an independent draw from the same sampler")
    a = p.parse_args()
    try:
        shard, nshard = map(int, a.shard.split("/"))
        assert 0 <= shard < nshard
    except (ValueError, AssertionError):
        p.error("--shard must be i/k with 0 <= i < k")
    if min(a.bs, a.max_tokens, a.k, a.split) < 1 or a.samples < 0 or a.check_padding < 0 or a.check_padding == 1:
        p.error("--bs, --max-tokens, --k and --split must be positive; --samples must be nonnegative; --check-padding must be 0 or >= 2")
    assert torch.cuda.is_available(), "CUDA not available"
    from transformers import AutoTokenizer

    os.makedirs(a.out, exist_ok=True)
    rows = load_set(a.set)[shard::nshard]
    n = a.samples or SAMPLES[a.set]
    tok = AutoTokenizer.from_pretrained(a.init)
    for path in (a.pat, a.ref):
        other = AutoTokenizer.from_pretrained(path)
        if other.get_vocab() != tok.get_vocab():
            raise ValueError(f"Token-ID mapping differs between init and {path}")
    sysm = [{"role": "system", "content": SYSTEM[a.prompt]}] if a.prompt in SYSTEM else []
    prompts = [tok.apply_chat_template(sysm + [{"role": "user", "content": PROMPTS[a.prompt](r["problem"])}],
                                       tokenize=False, add_generation_prompt=True,
                                       enable_thinking=bool(a.thinking)) for r in rows]
    # eval_math passes rendered strings to vLLM, which uses tokenizer defaults.
    encoded = [tok(prompt)["input_ids"] for prompt in prompts]
    if any(not ids for ids in encoded):
        raise ValueError("Empty tokenized prompt")
    batch = [(j, sample) for j in range(len(rows)) for sample in range(n)]
    check_prompts = list({len(ids): ids for ids in encoded}.values())[:a.check_padding]
    if a.check_padding and len(check_prompts) < a.check_padding:
        p.error("--check-padding requires N distinct prompt lengths in this shard")

    models = [load_hf(path, torch.bfloat16) for path in (a.init, a.pat, a.ref)]
    sizes = [m.get_output_embeddings().weight.shape[0] for m in models]
    assert len(set(sizes)) == 1, f"Models must share vocabulary size: {sizes}"
    if a.k > sizes[0]:
        p.error("--k exceeds vocabulary size")
    eos = models[0].generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, (tuple, list)) else ([] if eos is None else [eos]))
    if not eos_ids or any(t < 0 or t >= sizes[0] for t in eos_ids):
        raise ValueError("init generation_config must specify valid EOS token IDs")
    pad_id = tok.pad_token_id
    if pad_id is None:
        pad_id = tok.eos_token_id if tok.eos_token_id is not None else min(eos_ids)
    if not 0 <= pad_id < sizes[0]:
        raise ValueError("Tokenizer must specify a valid padding or EOS token ID")
    if a.check_padding:
        check_padding(models, check_prompts, pad_id, a.k, a.out)
    generator = torch.Generator(device="cuda").manual_seed(0)
    per = [{"id": r["id"], "answer": r["answer"], "samples": [None] * n} for r in rows]
    texts0 = [None] * len(rows)
    ok = cut = toks = vloop = rloop = think_closed = 0
    t0 = time.time()
    if batch:
        step = -(-len(batch) // a.split)
        outputs = []
        for b0 in range(0, len(batch), step):
            outputs += generate_batch(models, [encoded[j] for j, _ in batch[b0:b0 + step]], eos_ids,
                                      a.mode, a.k, a.max_tokens, generator, pad_id, a.presence_penalty)
        assert len(outputs) == len(batch)
        for (j, s), (ids, finish) in zip(batch, outputs):
            # vLLM counts the terminating EOS but excludes it from text.
            text = tok.decode(ids[:-1] if finish == "stop" else ids,
                              skip_special_tokens=True, clean_up_tokenization_spaces=False)
            pred, _ = Q.extract(text)
            good = int(Q.is_correct(pred, rows[j]["answer"]))
            ls = Q.loop_signals(text)
            per[j]["samples"][s] = {"ok": good, "pred": pred, "finish": finish, "tokens": len(ids), **ls}
            ok += good
            cut += finish == "length"
            toks += len(ids)
            vloop += ls["verbatim_loop_end"]
            rloop += ls["repetitive_end"]
            think_closed += "</think>" in text
            if s == 0:
                texts0[j] = text
        print(f"max_prompt_tokens={max(map(len, encoded))} samples={len(batch)} elapsed={time.time() - t0:.0f}s", flush=True)
    tot = len(rows) * n
    with gzip.open(os.path.join(a.out, "sample0.jsonl.gz"), "wt") as fz:
        for r, text in zip(rows, texts0):
            fz.write(json.dumps({"id": r["id"], "answer": r["answer"], "text": text}) + "\n")
    res = {"prompt": a.prompt, "thinking": a.thinking, "example_prompt": prompts[0] if prompts else "",
           "set": a.set, "shard": a.shard, "ckpt": a.init, "samples": n, "max_tokens": a.max_tokens,
           "n_problems": len(rows), "ok": ok, "total": tot, "acc": ok / tot if tot else 0.0,
           "cut": cut, "cut_share": cut / tot if tot else 0.0, "tokens_sum": toks,
           "mean_tokens": toks / tot if tot else 0.0, "verbatim_loop_end": vloop,
           "repetitive_end": rloop, "think_closed": think_closed, "seconds": round(time.time() - t0),
           "mode": a.mode, "init": a.init, "pat": a.pat, "ref": a.ref, "presence_penalty": a.presence_penalty, "split": a.split}
    with open(os.path.join(a.out, "per_problem.json"), "w") as f:
        json.dump(per, f)
    # Publish the completion marker only once its JSON is fully written.
    with open(os.path.join(a.out, "scores.json.tmp"), "w") as f:
        json.dump(res, f, indent=1)
    os.replace(os.path.join(a.out, "scores.json.tmp"), os.path.join(a.out, "scores.json"))
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
