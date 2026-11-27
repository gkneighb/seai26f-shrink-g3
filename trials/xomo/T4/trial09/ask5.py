import sys
import json
import numpy as np
from ask1 import load
from ask2 import to_float, is_missing
from ask4 import goal_matrix, scores_for


def candidates_numeric(vals):
    u = sorted(set(vals))
    if len(u) > 12:
        u = sorted(set(float(np.quantile(vals, q)) for q in np.linspace(0, 1, 13)))
    return u


def analyze(path):
    header, rows = load(path)
    goals = []
    for i, h in enumerate(header):
        if h.endswith("-") or h.endswith("+"):
            goals.append((i, -1 if h.endswith("-") else 1))
    gset = {i for i, _ in goals}
    vals = goal_matrix(header, rows, goals)
    idx = [k for k, v in enumerate(vals) if all(x is not None for x in v)]
    if len(idx) < 8:
        print("Not enough scored plans to analyse.")
        print("RESULT " + json.dumps({"factors": []}))
        return
    sc = scores_for(vals, goals, idx)
    cut = float(np.quantile(sc, 0.75))
    bad = np.array([s >= cut for s in sc])
    base = bad.mean()
    N = len(idx)
    minsup = max(5, int(0.05 * N))
    print(f"{N} scored plans; 'bad' = worst quarter on combined effort, months, "
          f"defects, risks ({int(bad.sum())} plans, base rate {base:.2f}).")

    found = []
    for i, h in enumerate(header):
        if i in gset or h.endswith("X"):
            continue
        raw = [rows[k][i] if i < len(rows[k]) else "?" for k in idx]
        if h[0].isupper():
            pairs = [(to_float(v), b) for v, b in zip(raw, bad) if not is_missing(v)]
            pairs = [(v, b) for v, b in pairs if v is not None]
            if len(pairs) < minsup:
                continue
            x = np.array([p[0] for p in pairs])
            b = np.array([p[1] for p in pairs])
            cs = candidates_numeric(list(x))
            best = None
            for a in range(len(cs)):
                for z in range(a, len(cs)):
                    m = (x >= cs[a]) & (x <= cs[z])
                    n = int(m.sum())
                    if n < minsup or n == len(x):
                        continue
                    p = b[m].mean()
                    s = (p - base) * np.sqrt(n)
                    if best is None or s > best[0]:
                        best = (s, cs[a], cs[z], p, n)
            if best and best[0] > 0:
                s, lo, hi, p, n = best
                found.append((s, {"column": h, "lo": lo, "hi": hi}, p, n))
        else:
            pairs = [(v, b) for v, b in zip(raw, bad) if not is_missing(v)]
            for c in sorted({v for v, _ in pairs}):
                m = np.array([v == c for v, _ in pairs])
                bb = np.array([b for _, b in pairs])
                n = int(m.sum())
                if n < minsup:
                    continue
                p = bb[m].mean()
                s = (p - base) * np.sqrt(n)
                if s > 0:
                    found.append((s, {"column": h, "value": c}, p, n))
    found.sort(key=lambda t: -t[0])
    out = []
    used = set()
    print("Things the bad plans have in common (share of plans in that group that are bad):")
    for s, f, p, n in found:
        if f["column"] in used:
            continue
        used.add(f["column"])
        out.append(f)
        if "value" in f:
            d = f"{f['column']} = {f['value']}"
        else:
            d = f"{f['column']} in [{f['lo']:g}, {f['hi']:g}]"
        print(f"  {d}: {p:.0%} bad among {n} plans (base {base:.0%})")
        if len(out) >= 6:
            break
    print("RESULT " + json.dumps({"factors": out}))


if __name__ == "__main__":
    analyze(sys.argv[1])
