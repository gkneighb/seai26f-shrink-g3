import sys
import json
import math

from ask1 import load, to_num
from ask2 import prep


def scale_cols(rows, feats):
    cols = []
    for i in feats:
        raw = [to_num(r[i]) if i < len(r) else None for r in rows]
        vals = [v for v in raw if v is not None]
        if len(vals) < 2:
            cols.append(None)
            continue
        if min(vals) >= 0:
            raw = [None if v is None else math.log1p(v) for v in raw]
            vals = [v for v in raw if v is not None]
        sv = sorted(vals)
        med = sv[len(sv) // 2]
        mad = sorted(abs(v - med) for v in vals)[len(vals) // 2] * 1.4826
        if mad == 0:
            m = sum(vals) / len(vals)
            mad = sum(abs(v - m) for v in vals) / len(vals)
        if mad == 0:
            m = sum(vals) / len(vals)
            mad = (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5
        if mad == 0:
            cols.append(None)
            continue
        cols.append([0.0 if v is None else min(10.0, abs(v - med) / mad) for v in raw])
    return cols


def strangeness(header, rows):
    goals, feats = prep(header, rows)
    cols = scale_cols(rows, feats)
    used = [(j, c) for j, c in enumerate(cols) if c is not None]
    scores = []
    why = []
    for k in range(len(rows)):
        contrib = [(c[k] ** 2, header[feats[j]]) for j, c in used]
        tot = sum(x for x, _ in contrib)
        scores.append(math.sqrt(tot / len(contrib)) if contrib else 0.0)
        contrib.sort(reverse=True)
        why.append([n for _, n in contrib[:3]])
    return scores, why


def main():
    if len(sys.argv) < 2:
        print("usage: script <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    scores, why = strangeness(header, rows)
    order = sorted(range(len(rows)), key=lambda k: -scores[k])
    top = order[:5]
    print("Methods least like the rest of the codebase (unusual metric profile; goals not used):")
    for k in top:
        print("row %d: strangeness=%.2f, most unusual metrics: %s"
              % (k, scores[k], ", ".join(why[k])))
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
