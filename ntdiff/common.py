"""Read model checkpoints and token sequences; batch inputs and write trained checkpoints."""
from __future__ import annotations
from typing import Any, TYPE_CHECKING, Sequence
if TYPE_CHECKING:
    import torch
import json, os, random, shutil
import torch
R = os.environ.get("NTDIFF_ROOT", ".")

def register_sdpa32() -> None:
    """2026-11-11 (C59e): an attention implementation "sdpa32" = transformers' SDPA with query, key, value and a float
    mask upcast to fp32 and autocast off inside, the output cast back; every other op keeps its dtype. Qwen2.5-7B's bf16
    SDPA backward is non-finite on 3 carrier batches at init (C59c), and bf16 eager attention moves its predictions
    (held KL to the target at init 0.0195 vs SDPA's 0.0153) and its training away from the target (0.058 at step 300,
    C59d). The mask function is SDPA's: an unregistered name gets no mask at all in transformers 5.x."""
    from transformers import AttentionInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

    def sdpa32(module: Any, query: Any, key: Any, value: Any, attention_mask: Any, **kw) -> Any:
        dt = query.dtype
        m = attention_mask
        if m is not None and m.dtype.is_floating_point:
            m = m.float()
        with torch.autocast("cuda", enabled=False):
            out, w = sdpa_attention_forward(module, query.float(), key.float(), value.float(), m, **kw)
        return out.to(dt), w

    AttentionInterface.register("sdpa32", sdpa32)
    AttentionMaskInterface.register("sdpa32", sdpa_mask)


def load_hf(path: str, dtype: torch.dtype, train: bool=False) -> torch.nn.Module:
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(path, **hf_dtype_kwargs(dtype)).cuda()
    m.train(train)
    if not train:
        for p in m.parameters():
            p.requires_grad_(False)
    return m


def held_ids(carrier: str) -> set[Any]:
    return {json.loads(l)["id"] for l in open(f"{R}/data/{carrier}_held.jsonl")}


def load_seqs(path: str, keep: Any=None, drop: Any=None, max_len: int=8192, limit: Any=None, seed: int=0) -> list[tuple[list[int], int, Any]]:
    """[(ids, start, id)] from a gen.jsonl (prompt_ids + completion_ids) or a wiki jsonl (ids)."""
    out = []
    for l in open(path):
        r = json.loads(l)
        if keep is not None and r["id"] not in keep:
            continue
        if drop is not None and r["id"] in drop:
            continue
        if "ids" in r:
            ids, start = r["ids"], 1
        else:
            ids, start = r["prompt_ids"] + r["completion_ids"], len(r["prompt_ids"])
        ids = ids[:max_len]
        if len(ids) - start < 1:
            continue
        out.append((ids, start, r["id"]))
    if limit is not None and len(out) > limit:
        out = random.Random(seed).sample(out, limit)
    return out


def batches(seqs: Sequence[Sequence[Any]], max_tok: int, seed: int, shuffle: bool=True) -> list[list[int]]:
    """Right-padded micro-batches of similar length, at most max_tok padded tokens each (one sequence if longer)."""
    rng = random.Random(seed)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]))
    groups, cur, cur_len = [], [], 0
    for i in order:
        L = len(seqs[i][0])
        if cur and max(cur_len, L) * (len(cur) + 1) > max_tok:
            groups.append(cur)
            cur, cur_len = [], 0
        cur.append(i)
        cur_len = max(cur_len, L)
    if cur:
        groups.append(cur)
    if shuffle:
        rng.shuffle(groups)
    return groups


def collate(seqs: Sequence[Sequence[Any]], idx: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    L = max(len(seqs[i][0]) for i in idx)
    ids = torch.zeros(len(idx), L, dtype=torch.long)
    att = torch.zeros(len(idx), L, dtype=torch.long)
    tgt = torch.zeros(len(idx), L, dtype=torch.bool)      # position p predicts ids[p + 1]
    lab = torch.full((len(idx), L), -100, dtype=torch.long)
    for b, i in enumerate(idx):
        s, st = seqs[i][0], seqs[i][1]
        n = len(s)
        ids[b, :n] = torch.tensor(s)
        att[b, :n] = 1
        tgt[b, st - 1:n - 1] = True
        if len(seqs[i]) > 3:                                # optional position mask (posmask.make_masks)
            tgt[b, :n] &= torch.tensor(seqs[i][3][:n])
        lab[b, st - 1:n - 1] = torch.tensor(s[st:n])
    return ids.cuda(), att.cuda(), tgt.cuda(), lab.cuda()


def hidden(model: torch.nn.Module, ids: torch.Tensor, att: torch.Tensor) -> torch.Tensor:
    return model.model(input_ids=ids, attention_mask=att).last_hidden_state


def refuse_export_alias(init_dir: str, out: str, *, writes_index: bool = False, extra_writes=()) -> None:
    """Reject writes that would modify the checkpoint being used as input."""
    if os.path.realpath(init_dir) == os.path.realpath(out):
        raise ValueError("export output must not alias the input checkpoint")
    # The tensor file is written under a temporary name that then replaces the
    # destination, so a link there is replaced, but metadata uses
    # ordinary copy/open calls. A cross-name link (e.g. out/config.json pointing
    # to an input weight file) can otherwise truncate an input silently.
    extra_writes = tuple(extra_writes)
    # Extra members are plain file names directly under `out` (the entry check below compares single path
    # components, and the metadata check joins them to `out`).
    for name in extra_writes:
        if name in ("", ".", "..") or os.path.basename(name) != name or (os.altsep and os.altsep in name):
            raise ValueError("extra_writes must name files directly under the output directory: %r" % (name,))
    inputs, metadata, sources = set(), set(), []
    for name in os.listdir(init_dir):
        source = os.path.join(init_dir, name)
        if os.path.isfile(source):
            stat = os.stat(source)
            inputs.add((stat.st_dev, stat.st_ino))
            sources.append(source)
            if not name.endswith(".safetensors"):
                metadata.add(name)
    index = os.path.join(init_dir, "model.safetensors.index.json")
    if not os.path.exists(os.path.join(init_dir, "model.safetensors")) and os.path.isfile(index):
        # An index can name shards in child directories, outside the flat
        # metadata-copy listing. Those tensors are input members too.
        with open(index) as handle:
            shards = set(json.load(handle)["weight_map"].values())
        for name in shards:
            source = os.path.join(init_dir, name)
            stat = os.stat(source)
            inputs.add((stat.st_dev, stat.st_ino))
            sources.append(source)
    # Replacing a separate output link is safe, but replacing an entry used
    # to resolve an input file changes (or breaks) that input. Trace each path,
    # including intermediate file/directory symlinks, before unlink or replace.
    # Caller extras (e.g. adapters) can also be replaced by their tensor writer.
    # stat above has already established that these source paths resolve.
    if os.path.isdir(out):
        from pathlib import Path
        output_stat = os.stat(out)
        output_dir = (output_stat.st_dev, output_stat.st_ino)
        entry_names = {"model.safetensors", "model.safetensors.tmp", *extra_writes}
        for source in sources:
            path = Path(source)
            if not path.is_absolute():
                path = Path.cwd() / path
            parent, *pending = path.parts
            while pending:
                name = pending.pop(0)
                if name == "..":
                    parent = os.path.dirname(parent)
                    continue
                entry = os.path.join(parent, name)
                if name in entry_names:
                    stat = os.stat(parent)
                    if (stat.st_dev, stat.st_ino) == output_dir:
                        raise ValueError("export tensor destination aliases an input checkpoint path: " + entry)
                if os.path.islink(entry):
                    target = Path(os.readlink(entry))
                    if target.is_absolute():
                        parent, *target_parts = target.parts
                    else:
                        target_parts = target.parts
                    pending = list(target_parts) + pending
                else:
                    parent = entry
    # Callers may write extra members before/after the model exporter.
    metadata.update(extra_writes)
    if writes_index:
        metadata.add("model.safetensors.index.json")
    for name in metadata:
        target = os.path.join(out, name)
        if os.path.isfile(target):
            stat = os.stat(target)
            if (stat.st_dev, stat.st_ino) in inputs:
                raise ValueError("export metadata aliases an input checkpoint file: " + target)


def save_student(model: torch.nn.Module, init_dir: str, out: str) -> None:
    """Save under the input's key convention; retain FP32 exceptions and omit a tied head."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    refuse_export_alias(init_dir, out)
    os.makedirs(out, exist_ok=True)
    # Follow the input checkpoint's names and stored precision for single-file
    # and sharded inputs alike, as the distributed exporter does.
    keep32, init_keys = set(), set()
    src = os.path.join(init_dir, "model.safetensors")
    if os.path.exists(src):
        sources = [src]
    else:
        with open(os.path.join(init_dir, "model.safetensors.index.json")) as f:
            sources = [os.path.join(init_dir, name) for name in sorted(set(json.load(f)["weight_map"].values()))]
    for src in sources:
        with safe_open(src, "pt") as f:
            init_keys.update(f.keys())
            keep32.update(k for k in f.keys() if f.get_slice(k).get_dtype() in ("F32", "float32"))
    qwen_names = any(k.startswith("model.language_model.") for k in init_keys)
    sd = {}
    tied = bool(getattr(model.config, "tie_word_embeddings", True))
    for k, v in model.state_dict().items():
        if k == "lm_head.weight":
            if not tied:                   # 2026-11-04: untied heads (9B / 27B) are written under their own name
                sd[k] = v.detach().to(torch.float32 if k in keep32 else torch.bfloat16).contiguous().cpu()
            continue
        assert k.startswith("model."), k
        name = "model.language_model." + k[len("model."):] if qwen_names else k
        if name not in init_keys:
            raise ValueError(f"exported name {name} is not in the init checkpoint")
        sd[name] = v.detach().to(torch.float32 if name in keep32 else torch.bfloat16).contiguous().cpu()
    # write beside the destination and replace it: a link at the destination is then replaced, never written through
    # (safetensors before 0.8 writes through a symlink or hard link, which would change the input checkpoint)
    dst = os.path.join(out, "model.safetensors")
    if os.path.lexists(dst + ".tmp"):
        os.unlink(dst + ".tmp")  # a link at the temporary name would be written through as well
    save_file(sd, dst + ".tmp", metadata={"format": "pt"})
    os.replace(dst + ".tmp", dst)
    for f in os.listdir(init_dir):
        if not f.endswith(".safetensors") and os.path.isfile(os.path.join(init_dir, f)):
            shutil.copyfile(os.path.join(init_dir, f), os.path.join(out, f))
    # An input shard index must not keep pointing to shards we did not copy.
    if os.path.exists(os.path.join(init_dir, "model.safetensors.index.json")):
        with open(os.path.join(out, "model.safetensors.index.json"), "w") as f:
            json.dump({"metadata": {"total_size": sum(v.numel() * v.element_size() for v in sd.values())},
                       "weight_map": {k: "model.safetensors" for k in sd}}, f)




def main() -> None:
    import argparse
    argparse.ArgumentParser(description=__doc__).parse_args()




def hf_dtype_kwargs(dtype: torch.dtype) -> dict[str, Any]:
    """Spell the same load dtype for transformers 4.x and 5.x."""
    import transformers
    key = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
    return {key: dtype}


if __name__ == "__main__":
    main()
