import sys, csv, json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def num(v):
    try:
        return float(v)
    except Exception:
        return None


def analyse(path):
    header, rows = load(path)
    goals, inputs = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("+") or h.endswith("-"):
            goals.append(i)
        else:
            inputs.append(i)
    n = len(rows)
    # badness: mean of normalised goals (all oriented so lower/higher worse)
    bad_score = np.zeros(n)
    for g in goals:
        col = np.array([num(r[g]) if g < len(r) and num(r[g]) is not None else np.nan
                        for r in rows])
        med = np.nanmedian(col)
        col = np.where(np.isnan(col), med, col)
        lo, hi = col.min(), col.max()
        z = (col - lo) / (hi - lo) if hi > lo else np.zeros(n)
        if header[g].endswith("+"):
            z = 1 - z
        bad_score += z
    bad_score /= max(len(goals), 1)
    cut = np.quantile(bad_score, 0.75)
    bad = bad_score >= cut
    nb = bad.sum()
    base = nb / n
    print(f"{n} plans; the worst {nb} (top quartile on mean of normalised "
          f"{', '.join(header[g] for g in goals)}) are called bad.")

    cands = []
    for c in inputs:
        name = header[c]
        raw = [r[c] if c < len(r) else "?" for r in rows]
        vals = [num(v) if name[0].isupper() else None for v in raw]
        if name[0].isupper():
            ok = np.array([v is not None for v in vals])
            x = np.array([v if v is not None else np.nan for v in vals])
            u = np.unique(x[ok])
            if len(u) == 0:
                continue
            if len(u) > 12:
                u = np.unique(np.quantile(x[ok], np.linspace(0, 1, 13)))
            best = None
            for a in range(len(u)):
                for b in range(a, len(u)):
                    m = ok & (x >= u[a]) & (x <= u[b])
                    k = m.sum()
                    if k == 0 or k > 0.7 * n:
                        continue
                    tp = (m & bad).sum()
                    prec = tp / k
                    if prec <= base:
                        continue
                    s = prec * tp / nb
                    if best is None or s > best[0]:
                        best = (s, prec, k, {"column": name, "lo": float(u[a]), "hi": float(u[b])})
            if best:
                cands.append(best)
        else:
            best = None
            for v in set(raw):
                if v == "?":
                    continue
                m = np.array([r == v for r in raw])
                k = m.sum()
                tp = (m & bad).sum()
                if k == 0:
                    continue
                prec = tp / k
                if prec <= base:
                    continue
                s = prec * tp / nb
                if best is None or s > best[0]:
                    best = (s, prec, k, {"column": name, "value": v})
            if best:
                cands.append(best)
    cands.sort(key=lambda t: -t[0])
    top = cands[:6]
    print("Bad plans have in common (baseline bad rate %.0f%%):" % (100 * base))
    factors = []
    for s, prec, k, f in top:
        if "lo" in f:
            d = f"{f['column']} in [{f['lo']:g}, {f['hi']:g}]"
        else:
            d = f"{f['column']} = {f['value']}"
        print(f"  {d}: {prec*100:.0f}% of the {k} matching plans are bad")
        factors.append(f)
    return factors


def main():
    factors = analyse(sys.argv[1])
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
