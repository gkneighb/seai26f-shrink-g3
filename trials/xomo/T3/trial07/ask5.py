import sys, csv, json
import numpy as np


def load(path, only_rows=None):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    if only_rows:
        rows = [rows[i] for i in only_rows if 0 <= i < len(rows)]
    return header, rows


def num(s):
    try:
        return float(s)
    except Exception:
        return None


def analyse(header, rows):
    goals = [i for i, h in enumerate(header) if h[-1] in "+-"]
    feats = [i for i, h in enumerate(header)
             if h[-1] not in "+-" and h[-1] != "X"]
    n = len(rows)
    score = np.zeros(n)
    for g in goals:
        v = np.array([num(r[g]) if num(r[g]) is not None else np.nan for r in rows])
        lo, hi = np.nanmin(v), np.nanmax(v)
        z = (v - lo) / (hi - lo) if hi > lo else np.zeros(n)
        z = np.nan_to_num(z, nan=0.5)
        if header[g].endswith("+"):
            z = 1 - z
        score += z
    score /= max(len(goals), 1)
    thr = np.quantile(score, 0.75)
    bad = score >= thr
    nb, ng = bad.sum(), (~bad).sum()
    results = []
    for c in feats:
        name = header[c]
        isnum = name[0].isupper()
        vals = [r[c] if c < len(r) else "?" for r in rows]
        idx = [k for k, v in enumerate(vals) if v != "?" and v != ""]
        if not idx:
            continue
        if isnum:
            x = np.array([num(vals[k]) for k in idx])
            ok = ~np.isnan(x)
            idx = [k for k, o in zip(idx, ok) if o]
            x = x[ok]
            u = np.unique(x)
            if len(u) > 12:
                edges = np.unique(np.quantile(x, np.linspace(0, 1, 11)[1:-1]))
                b = np.searchsorted(edges, x, side="right")
            else:
                b = np.searchsorted(u, x)
            groups = sorted(set(b))
            info = []
            for gi in groups:
                m = b == gi
                bb = bad[idx][m].sum()
                info.append((x[m].min(), x[m].max(), bb, m.sum() - bb))
            best = None
            for i in range(len(info)):
                cb = cg = 0
                for j in range(i, len(info)):
                    cb += info[j][2]
                    cg += info[j][3]
                    s = cb / nb - cg / ng
                    if best is None or s > best[0]:
                        best = (s, info[i][0], info[j][1], cb, cg)
            if best and best[0] > 0:
                results.append((best[0], name, best[1], best[2], best[3], best[4]))
        else:
            for v in set(vals[k] for k in idx):
                m = np.array([vals[k] == v for k in idx])
                bb = bad[idx][m].sum()
                s = bb / nb - (m.sum() - bb) / ng
                if s > 0:
                    results.append((s, name, v, v, bb, m.sum() - bb))
    results.sort(key=lambda t: -t[0])
    return results, thr, nb, n


def main():
    path = sys.argv[1]
    only = [int(a) for a in sys.argv[2:]] if len(sys.argv) > 2 else None
    header, rows = load(path, only)
    results, thr, nb, n = analyse(header, rows)
    print(f"{n} plans; 'bad' = worst quarter ({nb} plans) by mean normalised "
          f"effort/months/defects/risk (score >= {thr:.3f}).")
    print("Ranges most over-represented among bad plans:")
    factors = []
    for s, name, lo, hi, cb, cg in results[:6]:
        tot = cb + cg
        print(f"  {name} in [{lo}, {hi}]: {cb}/{nb} bad plans vs {cg} good; "
              f"{100*cb/tot:.0f}% of plans in range are bad (separation {s:.2f})")
        if lo == hi:
            factors.append({"column": name, "value": lo})
        else:
            factors.append({"column": name, "lo": lo, "hi": hi})
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
