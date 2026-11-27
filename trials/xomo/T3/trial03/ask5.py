import sys, csv, json
import numpy as np


def load(path, only=None):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if r]
    if only:
        rows = [rows[i] for i in only if 0 <= i < len(rows)]
    return header, rows


def parse(header, rows):
    cols = {}
    goals = []
    for j, name in enumerate(header):
        if name.endswith("X"):
            continue
        vals = [r[j].strip() if j < len(r) else "?" for r in rows]
        numeric = name[0].isupper()
        if numeric:
            conv = []
            for v in vals:
                try:
                    conv.append(float(v))
                except ValueError:
                    conv.append(None)
            vals = conv
        else:
            vals = [None if v == "?" else v for v in vals]
        if name.endswith("-") or name.endswith("+"):
            goals.append((name, vals))
        else:
            cols[name] = (numeric, vals)
    return cols, goals


def badness(goals, n):
    score = np.zeros(n)
    used = 0
    for name, vals in goals:
        a = np.array([np.nan if v is None else v for v in vals], float)
        if np.all(np.isnan(a)):
            continue
        a = np.where(np.isnan(a), np.nanmedian(a), a)
        if name.endswith("+"):
            a = -a
        ranks = a.argsort().argsort() / max(n - 1, 1)
        score += ranks
        used += 1
    return score / max(used, 1)


def candidates(numeric, vals):
    present = [v for v in vals if v is not None]
    uniq = sorted(set(present))
    if not numeric:
        for u in uniq:
            yield ("value", u, u), (lambda v, u=u: v == u)
        return
    if len(uniq) > 12:
        qs = sorted(set(np.quantile(present, np.linspace(0, 1, 11))))
        pts = [float(q) for q in qs]
    else:
        pts = uniq
    for i in range(len(pts)):
        for k in range(i, len(pts)):
            lo, hi = pts[i], pts[k]
            if lo == hi:
                yield ("value", lo, lo), (lambda v, lo=lo: v == lo)
            else:
                yield ("range", lo, hi), (lambda v, lo=lo, hi=hi: lo <= v <= hi)


def analyse(path, only=None):
    header, rows = load(path, only)
    n = len(rows)
    if n == 0:
        print("no data")
        print("RESULT " + json.dumps({"factors": []}))
        return
    cols, goals = parse(header, rows)
    sc = badness(goals, n)
    thr = np.quantile(sc, 0.75)
    bad = sc >= thr
    nb = int(bad.sum())
    base = nb / n
    found = []
    for name, (numeric, vals) in cols.items():
        best = None
        for desc, fn in candidates(numeric, vals):
            m = np.array([v is not None and fn(v) for v in vals])
            c = int(m.sum())
            if c < max(5, 0.05 * n):
                continue
            tp = int((m & bad).sum())
            prec = tp / c
            rec = tp / max(nb, 1)
            if prec <= base:
                continue
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
            if best is None or f1 > best[0]:
                best = (f1, desc, prec, rec)
        if best:
            found.append((best[0], name, best[1], best[2], best[3]))
    found.sort(key=lambda x: -x[0])
    found = found[:6]
    print(f"{n} plans; 'bad' = worst 25% on combined rank over goals "
          f"({nb} plans, baseline {base:.0%}).")
    print("Conditions most associated with bad plans:")
    factors = []
    for f1, name, (kind, lo, hi), prec, rec in found:
        if kind == "value":
            factors.append({"column": name, "value": lo})
            d = f"{name} = {lo}"
        else:
            factors.append({"column": name, "lo": lo, "hi": hi})
            d = f"{name} in [{lo}, {hi}]"
        print(f"  {d}: {prec:.0%} of such plans are bad, covers {rec:.0%} of bad plans")
    print("RESULT " + json.dumps({"factors": factors}))


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    only = [int(x) for x in sys.argv[2:]] or None
    analyse(sys.argv[1], only)


if __name__ == "__main__":
    main()
