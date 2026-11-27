import sys, csv, json, math
import numpy as np


def load(path, rows_sel=None):
    with open(path, newline="") as f:
        r = list(csv.reader(f))
    header = [h.strip() for h in r[0]]
    data = [x for x in r[1:] if x]
    if rows_sel:
        data = [data[i] for i in rows_sel if 0 <= i < len(data)]
    return header, data


def num(s):
    try:
        return float(s)
    except Exception:
        return None


def main():
    path = sys.argv[1]
    sel = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()] or None
    header, data = load(path, sel)
    n = len(data)
    goals = [i for i, h in enumerate(header) if h.endswith("-")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feats = [i for i, h in enumerate(header) if i not in ignore and i not in goals]
    if n == 0 or not goals:
        print("No data")
        print("RESULT " + json.dumps({"factors": []}))
        return
    # badness: mean of normalized ranks over goals (all minimised)
    score = np.zeros(n)
    used = 0
    for g in goals:
        v = np.array([num(x[g]) if g < len(x) and num(x[g]) is not None else np.nan for x in data])
        if np.all(np.isnan(v)):
            continue
        v = np.where(np.isnan(v), np.nanmedian(v), v)
        rk = v.argsort().argsort() / max(n - 1, 1)
        score += rk
        used += 1
    score /= max(used, 1)
    k = max(1, int(round(n * 0.25)))
    bad = np.zeros(n, bool)
    bad[np.argsort(-score, kind="stable")[:k]] = True
    base = bad.mean()
    print(f"{n} plans; 'bad' = worst quarter ({int(bad.sum())}) by average rank over {[header[g] for g in goals]}")

    cands = []
    for c in feats:
        h = header[c]
        col = [x[c].strip() if c < len(x) else "?" for x in data]
        best = None
        isnum = h[0].isupper()
        vals = [num(s) if s != "?" else None for s in col]
        if isnum and sum(v is not None for v in vals) > 0:
            arr = np.array([np.nan if v is None else v for v in vals])
            u = np.unique(arr[~np.isnan(arr)])
            if len(u) <= 12:
                pts = list(u)
            else:
                pts = list(np.unique(np.quantile(arr[~np.isnan(arr)], np.linspace(0, 1, 11))))
            for i in range(len(pts)):
                for j in range(i, len(pts)):
                    lo, hi = pts[i], pts[j]
                    if i == 0 and j == len(pts) - 1:
                        continue
                    m = (arr >= lo) & (arr <= hi)
                    cnt = int(m.sum())
                    if cnt < max(3, 0.03 * n):
                        continue
                    p = bad[m].mean()
                    s = (p - base) * math.sqrt(cnt)
                    if best is None or s > best[0]:
                        best = (s, {"column": h, "lo": float(lo), "hi": float(hi)}, p, cnt)
        else:
            for v in set(col):
                if v == "?":
                    continue
                m = np.array([s == v for s in col])
                cnt = int(m.sum())
                if cnt < max(3, 0.03 * n):
                    continue
                p = bad[m].mean()
                s = (p - base) * math.sqrt(cnt)
                if best is None or s > best[0]:
                    best = (s, {"column": h, "value": v}, p, cnt)
        if best and best[0] > 0:
            cands.append(best)
    cands.sort(key=lambda t: -t[0])
    top = cands[:6]
    print("Bad plans are over-represented when:")
    for s, f, p, cnt in top:
        if "value" in f:
            d = f"{f['column']} = {f['value']}"
        else:
            d = f"{f['column']} in [{f['lo']:g}, {f['hi']:g}]"
        print(f"  {d}: {p:.0%} bad among {cnt} plans (baseline {base:.0%})")
    print("RESULT " + json.dumps({"factors": [t[1] for t in top]}))


if __name__ == "__main__":
    main()
