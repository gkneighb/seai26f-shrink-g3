import sys, csv, json
import numpy as np


def load(path, subset=None):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    if subset:
        rows = [rows[i] for i in subset if 0 <= i < len(rows)]
    return header, rows


def conv(v):
    v = v.strip()
    if v == "?" or v == "":
        return None
    try:
        return float(v)
    except ValueError:
        return v


def candidates(vals):
    """vals: list of non-None values for numeric column; yield (lo,hi)."""
    u = sorted(set(vals))
    if len(u) > 12:
        qs = np.unique(np.quantile(vals, np.linspace(0, 1, 11)))
        u = list(qs)
    for i in range(len(u)):
        for j in range(i, len(u)):
            yield u[i], u[j]


def analyse(header, rows):
    n = len(rows)
    data = [[conv(c) for c in r] + [None] * (len(header) - len(r)) for r in rows]
    goals = [i for i, h in enumerate(header) if h.endswith("-") or h.endswith("+")]
    feats = [i for i, h in enumerate(header)
             if i not in goals and not h.endswith("X") and h != "DATA"]
    # badness: normalised goals, sum (maximise goals flipped)
    bad_score = np.zeros(n)
    for g in goals:
        col = np.array([d[g] if isinstance(d[g], float) else np.nan for d in data])
        lo, hi = np.nanmin(col), np.nanmax(col)
        z = (col - lo) / (hi - lo) if hi > lo else np.zeros(n)
        z = np.nan_to_num(z, nan=0.5)
        if header[g].endswith("+"):
            z = 1 - z
        bad_score += z
    k = max(1, n // 4)
    order = np.argsort(-bad_score)
    bad = np.zeros(n, bool)
    bad[order[:k]] = True
    base = bad.mean()
    nb = bad.sum()

    results = []
    for c in feats:
        h = header[c]
        col = [d[c] for d in data]
        known = [v for v in col if v is not None]
        if not known:
            continue
        numeric = all(isinstance(v, float) for v in known)
        best = None
        if numeric:
            arr = np.array([v if v is not None else np.nan for v in col])
            for lo, hi in candidates(known):
                m = (arr >= lo) & (arr <= hi)
                s = m.sum()
                if s < max(3, 0.05 * n) or s > 0.8 * n:
                    continue
                prec = bad[m].mean()
                rec = bad[m].sum() / nb
                sc = (prec / base) * np.sqrt(rec) if prec > base else 0
                if best is None or sc > best[0]:
                    best = (sc, prec, rec, {"column": h, "lo": float(lo), "hi": float(hi)})
        else:
            for v in set(known):
                m = np.array([x == v for x in col])
                s = m.sum()
                if s < max(3, 0.05 * n):
                    continue
                prec = bad[m].mean()
                rec = bad[m].sum() / nb
                sc = (prec / base) * np.sqrt(rec) if prec > base else 0
                if best is None or sc > best[0]:
                    best = (sc, prec, rec, {"column": h, "value": v})
        if best and best[0] > 0:
            results.append(best)
    results.sort(key=lambda x: -x[0])
    return base, results[:6], n, k


def main():
    path = sys.argv[1]
    subset = [int(x) for x in sys.argv[2:]] or None
    header, rows = load(path, subset)
    base, res, n, k = analyse(header, rows)
    print(f"{n} plans; 'bad' = worst {k} by combined normalised effort, months, defects, risks "
          f"(base rate {base:.2f}).")
    print("Conditions most common among the bad plans:")
    factors = []
    for sc, prec, rec, f in res:
        if prec / base < 1.15:
            continue
        if "value" in f:
            d = f"{f['column']} = {f['value']}"
        else:
            d = f"{f['column']} in [{f['lo']}, {f['hi']}]"
        print(f"  {d}: {prec:.0%} of matching plans are bad (vs {base:.0%}), covers {rec:.0%} of bad plans")
        factors.append(f)
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
