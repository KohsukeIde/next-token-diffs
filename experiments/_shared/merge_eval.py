"""Merge shard scores of one evaluation: python merge_eval.py <eval dir with s<i>of<k>/scores.json> -> merged.json"""
import glob, json, os, sys


def merge(d):
    parts = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "s*of*/scores.json")))]
    assert parts, d
    try:
        k = int(parts[0]["shard"].split("/")[1])
    except (KeyError, ValueError, IndexError) as exc:
        raise AssertionError("shard differs: invalid shard string") from exc
    assert k > 0 and len(parts) == k and {p.get("shard") for p in parts} == {f"{i}/{k}" for i in range(k)}, "shard differs: " + str([p.get("shard") for p in parts])
    for key in ("set", "ckpt", "max_tokens", "samples"):
        assert all(key in p and p[key] == parts[0].get(key) for p in parts), key + " differs"
    protocol = {}
    for key in ("prompt", "thinking", "bos_stripped", "seed", "presence_penalty",
                "temperature", "budget", "logit_bias_sha256", "logit_bias_n"):
        # Older records can omit a field in every shard; mixing old and new
        # metadata, or different protocols, must not produce one accuracy.
        if any(key in p for p in parts):
            assert all(key in p and p[key] == parts[0].get(key) for p in parts), key + " differs"
            protocol[key] = parts[0][key]
    S = lambda key: sum(p[key] for p in parts)  # noqa: E731
    tot = S("total")
    m = {"set": parts[0]["set"], "ckpt": parts[0]["ckpt"], "max_tokens": parts[0]["max_tokens"], "samples": parts[0]["samples"],
         "n_problems": S("n_problems"), "acc": S("ok") / tot, "cut_share": S("cut") / tot, "mean_tokens": S("tokens_sum") / tot,
         "verbatim_loop_share": S("verbatim_loop_end") / tot, "repetitive_end_share": S("repetitive_end") / tot,
         "think_closed_share": S("think_closed") / tot, "total": tot, "ok": S("ok"), "shards": k}
    m.update(protocol)
    json.dump(m, open(os.path.join(d, "merged.json"), "w"), indent=1)
    print(json.dumps(m))
    return m


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    merge(argv[0])


if __name__ == "__main__":
    main()
