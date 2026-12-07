"""Position masks for the fact carrier (which positions carry the fact?): for a subject-carrier sequence (id
"subj_<case_id>_<j>"), mark the target positions p (p predicts token p + 1) that lie within `window` tokens after the end
of a mention of the sequence's subject in the completion (mode "post"), or all other completion positions (mode
"other"). Mentions = occurrences of the exact subject string in the decoded completion; token offsets from decoding each
token on its own (byte-level pieces of a multi-byte character may shift an offset by a token, which does not matter at
this window).
"""
import json

from common import R


def make_masks(seqs, tok, mode, window=32, facts_file="facts.json"):
    subj = {f["case_id"]: f["subject"] for f in json.load(open(f"{R}/data/{facts_file}"))}
    out, kept, total = [], 0, 0
    for ids, st, sid in seqs:
        s = subj[int(sid.split("_")[1])]
        comp = ids[st:]
        ends, pos = [], 0
        for t in comp:
            pos += len(tok.decode([t]))
            ends.append(pos)
        text = tok.decode(comp)
        near = [False] * len(comp)          # near[q]: completion token q is within `window` after a mention's end
        i = text.find(s)
        while i >= 0:
            e = i + len(s)
            q = next((k for k, x in enumerate(ends) if x >= e), None)
            if q is not None:
                for k in range(q, min(len(comp), q + window + 1)):
                    near[k] = True
            i = text.find(s, i + 1)
        # target position p = st - 1 + q predicts completion token q; "post" keeps the predictions of tokens after a
        # mention's last token (q - 1 >= mention end), i.e. near[q - 1] for q >= 1
        m = [False] * len(ids)
        for q in range(len(comp)):
            flag = q >= 1 and near[q - 1]
            m[st - 1 + q] = flag if mode == "post" else not flag
        kept += sum(m)
        total += len(comp)
        out.append((ids, st, sid, m))
    return out, kept / max(total, 1)
