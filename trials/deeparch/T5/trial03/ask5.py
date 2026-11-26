import sys
import json
from ezr import Tbl, csv


def load(path):
    t = Tbl(csv(path))
    return t


def pick_targets(rows, gi, argv):
    if argv:
        idx = set(int(a) for a in argv)
        return [i in idx for i in range(len(rows))], "selected rows"
    ys = sorted(r[gi] for r in rows if r[gi] != "?")
    cut = ys[int(len(ys) * 0.75)]
    return [r[gi] != "?" and r[gi] >= cut for r in rows], "top-quartile bills (>= %.4g)" % cut


def numeric(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def best_for_column(rows, flags, c, base):
    vals = [(r[c], f) for r, f in zip(rows, flags) if r[c] != "?"]
    if not vals:
        return None
    n_all = len(vals)
    minn = max(3, int(0.05 * n_all))
    best = None
    if all(numeric(v) for v, _ in vals):
        ds = sorted(set(v for v, _ in vals))
        if len(ds) > 12:
            ds = [ds[int(i * (len(ds) - 1) / 11)] for i in range(12)]
            ds = sorted(set(ds))
        for i in range(len(ds)):
            for j in range(i, len(ds)):
                lo, hi = ds[i], ds[j]
                if i == 0 and j == len(ds) - 1:
                    continue
                ins = [f for v, f in vals if lo <= v <= hi]
                if len(ins) < minn:
                    continue
                p = sum(ins) / len(ins)
                s = (p - base) * len(ins) ** 0.5
                if best is None or s > best[0]:
                    best = (s, lo, hi, p, len(ins))
    else:
        for k in set(v for v, _ in vals):
            ins = [f for v, f in vals if v == k]
            if len(ins) < minn:
                continue
            p = sum(ins) / len(ins)
            s = (p - base) * len(ins) ** 0.5
            if best is None or s > best[0]:
                best = (s, k, k, p, len(ins))
    return best


def main(path, argv):
    t = load(path)
    rows = t.rows
    names = t.cols.names
    gi = t.cols.y[0].at
    flags, desc = pick_targets(rows, gi, argv)
    base = sum(flags) / len(flags)
    print("Rows: %d; target group: %s; %d rows (%.0f%%)" %
          (len(rows), desc, sum(flags), 100 * base))
    res = []
    for c in t.cols.x:
        b = best_for_column(rows, flags, c.at, base)
        if b and b[0] > 0 and b[3] > base:
            res.append((b, c))
    res.sort(key=lambda z: -z[0][0])
    factors = []
    for (s, lo, hi, p, n), c in res[:6]:
        ys_in = [r[gi] for r in rows if r[c.at] != "?" and
                 (lo <= r[c.at] <= hi if numeric(lo) else r[c.at] == lo)]
        mean_in = sum(ys_in) / len(ys_in)
        print("%-22s %s..%s : %d rows, %.0f%% expensive (base %.0f%%), mean bill %.4g"
              % (c.name, lo, hi, n, 100 * p, 100 * base, mean_in))
        if lo == hi:
            factors.append({"column": c.name, "value": lo})
        else:
            factors.append({"column": c.name, "lo": lo, "hi": hi})
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2:])
