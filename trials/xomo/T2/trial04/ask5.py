import json
import math
import sys

from ask1 import load, goal_indices, to_float, rank
from ask2 import feature_indices, is_num


def best_for_column(header, rows, i, bad, ok):
    allr = bad | ok
    base = len(bad) / len(allr)
    n_all = len(allr)
    best = None

    def score(sel):
        n = len(sel)
        if n < max(3, 0.08 * n_all):
            return None
        p = len(sel & bad) / n
        return (p - base) * math.sqrt(n / n_all)

    if is_num(header[i]):
        vals = {}
        for r in allr:
            v = to_float(rows[r][i]) if i < len(rows[r]) else None
            if v is not None:
                vals.setdefault(v, set()).add(r)
        keys = sorted(vals)
        if not keys:
            return None
        if len(keys) > 10:
            per = len(allr) / 8.0
            bins, cur, cnt = [], [], 0
            for k in keys:
                cur.append(k)
                cnt += len(vals[k])
                if cnt >= per:
                    bins.append(cur)
                    cur, cnt = [], 0
            if cur:
                bins.append(cur)
        else:
            bins = [[k] for k in keys]
        for a in range(len(bins)):
            sel = set()
            for b in range(a, len(bins)):
                for k in bins[b]:
                    sel |= vals[k]
                s = score(sel)
                if s is not None and (best is None or s > best[0]):
                    lo, hi = bins[a][0], bins[b][-1]
                    if lo == hi:
                        f = {"column": header[i], "value": lo}
                    else:
                        f = {"column": header[i], "lo": lo, "hi": hi}
                    best = (s, f, len(sel), len(sel & bad) / len(sel))
    else:
        vals = {}
        for r in allr:
            v = rows[r][i].strip() if i < len(rows[r]) else "?"
            if v not in ("?", ""):
                vals.setdefault(v, set()).add(r)
        for v, sel in vals.items():
            s = score(sel)
            if s is not None and (best is None or s > best[0]):
                best = (s, {"column": header[i], "value": v}, len(sel),
                        len(sel & bad) / len(sel))
    if best and best[0] > 0:
        return best
    return None


def analyse(header, rows):
    gi, scored = rank(header, rows, list(range(len(rows))))
    if len(scored) < 8:
        return [], 0, 0.0, []
    nbad = max(1, len(scored) // 4)
    bad = set(r for _, r in scored[-nbad:])
    ok = set(r for _, r in scored[:-nbad])
    feats = feature_indices(header, gi)
    res = []
    for i in feats:
        b = best_for_column(header, rows, i, bad, ok)
        if b:
            res.append(b)
    res.sort(key=lambda x: -x[0])
    return res[:6], len(bad), len(bad) / len(scored), scored


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        print('RESULT {"factors": []}')
        return
    header, rows = load(sys.argv[1])
    top, nbad, base, scored = analyse(header, rows)
    print(f"Bad plans = worst quarter overall on effort, months, defects and risk "
          f"({nbad} plans). Factors they share most (most important first):")
    for s, f, n, p in top:
        if "lo" in f:
            d = f"{f['column']} in {f['lo']}..{f['hi']}"
        else:
            d = f"{f['column']} = {f['value']}"
        print(f"{d}: {n} plans, {p:.0%} of them are bad (vs {base:.0%} overall)")
    print("RESULT " + json.dumps({"factors": [f for _, f, _, _ in top]}))


if __name__ == "__main__":
    main()
