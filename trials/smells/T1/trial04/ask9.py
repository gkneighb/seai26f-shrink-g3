import csv
import json
import math
import sys


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [row for row in r if row]
    return header, rows


def roles(header):
    feats = []
    for i, h in enumerate(header):
        if h.endswith("X") or h.endswith("+") or h.endswith("-"):
            continue
        feats.append((i, h, "num" if h[:1].isupper() else "sym"))
    return feats


def median(v):
    s = sorted(v)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def num_scores(vals):
    # vals: list of float or None; returns list of per-row score
    present = [v for v in vals if v is not None]
    if not present:
        return [0.0] * len(vals)
    if min(present) >= 0:
        tr = [None if v is None else math.log1p(v) for v in vals]
    else:
        tr = vals
    p = [v for v in tr if v is not None]
    med = median(p)
    mad = median([abs(v - med) for v in p])
    if mad > 0:
        scale = 1.4826 * mad
    else:
        md = sum(abs(v - med) for v in p) / len(p)
        if md > 0:
            scale = 1.2533 * md
        else:
            return [0.0] * len(vals)
    out = []
    for v in tr:
        out.append(0.0 if v is None else min(abs(v - med) / scale, 20.0))
    return out


def sym_scores(vals):
    cnt = {}
    for v in vals:
        if v is not None:
            cnt[v] = cnt.get(v, 0) + 1
    n = sum(cnt.values())
    if n == 0:
        return [0.0] * len(vals)
    return [0.0 if v is None else min(-math.log(cnt[v] / n), 10.0) / 2 for v in vals]


def score(header, rows):
    feats = roles(header)
    n = len(rows)
    total = [0.0] * n
    contrib = [dict() for _ in range(n)]
    for i, h, kind in feats:
        raw = [(r[i].strip() if i < len(r) else "?") for r in rows]
        if kind == "num":
            vals = []
            for s in raw:
                try:
                    vals.append(None if s == "?" or s == "" else float(s))
                except ValueError:
                    vals.append(None)
            sc = num_scores(vals)
        else:
            sc = sym_scores([None if s == "?" or s == "" else s for s in raw])
        for k in range(n):
            total[k] += sc[k]
            if sc[k] > 0:
                contrib[k][h] = sc[k]
    nf = max(len(feats), 1)
    return [t / nf for t in total], contrib


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    scores, contrib = score(header, rows)
    order = sorted(range(len(rows)), key=lambda k: -scores[k])
    top = order[:5]
    print("Strangest methods (rows numbered from 0), by average robust deviation across "
          "code metrics (goal columns excluded):")
    for k in top:
        why = sorted(contrib[k].items(), key=lambda x: -x[1])[:4]
        print("row %d  score %.3f  main drivers: %s" % (
            k, scores[k], ", ".join("%s (%.1f)" % w for w in why)))
    extra = []
    for a in sys.argv[2:]:
        try:
            extra.append(int(a))
        except ValueError:
            pass
    for k in extra:
        if 0 <= k < len(rows):
            print("requested row %d: score %.3f, rank %d of %d" % (
                k, scores[k], order.index(k) + 1, len(rows)))
    print("Extreme size/complexity profiles with unusual structure may suggest generated "
          "code; inspect these rows manually.")
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
