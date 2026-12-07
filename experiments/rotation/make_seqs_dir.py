"""A text-only 'file' folder (seqs.jsonl) from a tokenised text file (2026-12-03, line S2-rotation-diff).
Usage: python make_seqs_dir.py --jsonl FILE --out DIR [--max-len 512] [--limit N]

rdiff_write.py / rdiff2_write.py read their text from a diff-file folder's seqs.jsonl (rows: ids, start, id). To record a
rotation diff on ordinary text that has no next-token diff, this writes such a folder from a jsonl of {id, ids} rows
(e.g. data/wiki_train.jsonl, Qwen3.5 token ids): start = 1, sequences cut to max-len tokens, rows shorter than 8 tokens
dropped. No labels are written: the folder serves as --file / --src-file only, never as --proxy-file.
"""
import argparse
import json
import os


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--jsonl', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--max-len', type=int, default=512)
    p.add_argument('--limit', type=int, default=0)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dst = os.path.join(a.out, 'seqs.jsonl')
    assert not os.path.exists(dst), 'seqs.jsonl already written'
    n = tokens = 0
    seen = set()
    with open(a.jsonl) as f, open(dst, 'w') as g:
        for line in f:
            r = json.loads(line)
            ids = r['ids'][:a.max_len]
            assert all(type(i) is int and i >= 0 for i in ids) and r['id'] not in seen
            if len(ids) < 8:
                continue
            seen.add(r['id'])
            g.write(json.dumps(dict(ids=ids, start=1, id=r['id'])) + '\n')
            n += 1
            tokens += len(ids)
            if a.limit and n >= a.limit:
                break
    assert n > 0
    with open(os.path.join(a.out, 'seqs_meta.json'), 'w') as g:
        json.dump(dict(source=a.jsonl, sequences=n, tokens=tokens, max_len=a.max_len), g, indent=1)
    print('wrote', dst, n, 'sequences', tokens, 'tokens', flush=True)


if __name__ == '__main__':
    main()
