import sys
import json
import heapq

from ask1 import load, num
from ask2 import fnum, setup


def fmt(x):
    return int(x) if float(x).is_integer() else round(x, 4)


def prepare(path, row):
    header, rows = load(path)
    goals, feats = setup(header)
    train = [n for n, r in enumerate(rows)
             if all(g < len(r) and num(r[g]) is not None for g in goals)]
    lo, hi, mean = {}, {}, {}
    for i in feats:
        vals = [fnum(rows[n][i]) for n in train if i < len(rows[n])]
        vals = [v for v in vals if v is not None]
        if vals:
            lo[i], hi[i], mean[i] = min(vals), max(vals), sum(vals) / len(vals)
        else:
            lo[i], hi[i], mean[i] = 0.0, 1.0, 0.0
    return header, rows, goals, feats, train, lo, hi, mean


def main():
    if len(sys.argv) < 3:
        print("usage: script.py <csv> <row>")
        return
    path, row = sys.argv[1], int(sys.argv[2])
    header, rows, goals, feats, train, lo, hi, mean = prepare(path, row)
    r = rows[row]

    def raw(rr, i):
        v = fnum(rr[i]) if i < len(rr) else None
        return mean[i] if v is None else v

    def nrm(i, v):
        span = hi[i] - lo[i]
        return (v - lo[i]) / span if span > 0 else 0.0

    pos = {i: j for j, i in enumerate(feats)}
    W = [[nrm(i, raw(rows[n], i)) for i in feats] for n in train]
    labels = [[num(rows[n][g]) or 0.0 for g in goals] for n in train]
    cur = {i: raw(r, i) for i in feats}
    q = [nrm(i, cur[i]) for i in feats]

    def base_d(q):
        return [sum((a - b) ** 2 for a, b in zip(q, w)) for w in W]

    def score(d):
        top = heapq.nsmallest(7, zip(d, range(len(d))))
        tot = 0.0
        ws = [0.0] * len(goals)
        for dd, n in top:
            wt = 1.0 / (1e-6 + dd ** 0.5)
            tot += wt
            for k in range(len(goals)):
                ws[k] += wt * labels[n][k]
        return max(ws) / tot if tot else 0.0

    # candidate values per column
    cands = {}
    for i in feats:
        vals = sorted(set(round(W_i, 12) for W_i in []))
        raws = sorted(set(raw(rows[n], i) for n in train))
        if len(raws) > 30:
            raws = sorted(set(raws[int(t * (len(raws) - 1) / 30)] for t in range(31)))
        cands[i] = raws

    d = base_d(q)
    start = score(d)
    changes = {}
    s = start
    for step in range(6):
        if s < 0.5:
            break
        best = None
        for i in feats:
            j = pos[i]
            for v in cands[i]:
                if v == cur[i]:
                    continue
                nq = nrm(i, v)
                nd = [dd - (q[j] - w[j]) ** 2 + (nq - w[j]) ** 2
                      for dd, w in zip(d, W)]
                ns = score(nd)
                cost = abs(nq - q[j])
                key = (0 if ns < 0.5 else 1, cost if ns < 0.5 else ns, cost)
                if best is None or key < best[0]:
                    best = (key, i, v, nd, ns)
        if best is None:
            break
        _, i, v, nd, ns = best
        j = pos[i]
        cur[i] = v
        q[j] = nrm(i, v)
        d, s = nd, ns
        changes[header[i]] = fmt(v)

    print(f"Row {row}: model flag strength {start:.2f} (>=0.5 means flagged).")
    if changes:
        print("Smallest change found that un-flags it (Is_LM+ and Is_FE+ both predicted 0, "
              f"strength {s:.2f}):")
        for k, v in changes.items():
            old = r[header.index(k)] if header.index(k) < len(r) else "?"
            print(f"  {k}: {old} -> {v}")
    else:
        print("No change needed or none found.")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
