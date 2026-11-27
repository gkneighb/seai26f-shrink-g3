import sys, csv, json
import numpy as np


def load(path, rows=None):
    with open(path, newline="") as f:
        r = list(csv.reader(f))
    header = [h.strip() for h in r[0]]
    data = [x for x in r[1:] if x]
    if rows:
        data = [data[i] for i in rows if 0 <= i < len(data)]
    return header, data


def convert(vals, numeric):
    out = []
    for v in vals:
        v = v.strip()
        if v == "?" or v == "":
            out.append(None)
        elif numeric:
            try:
                out.append(float(v))
            except ValueError:
                out.append(None)
        else:
            out.append(v)
    return out


def analyse(header, data):
    cols = {}
    goals = []
    for j, h in enumerate(header):
        if h.endswith("X"):
            continue
        numeric = h[0].isupper()
        cols[h] = (j, numeric, convert([r[j] if j < len(r) else "?" for r in data], numeric))
        if h.endswith("-") or h.endswith("+"):
            goals.append(h)
    n = len(data)
    score = np.zeros(n)
    for g in goals:
        v = np.array([x if x is not None else np.nan for x in cols[g][2]], float)
        if g.endswith("+"):
            v = -v
        lo, hi = np.nanmin(v), np.nanmax(v)
        z = (v - lo) / (hi - lo) if hi > lo else np.zeros(n)
        score += np.nan_to_num(z, nan=0.5)
    score /= max(len(goals), 1)
    thr = np.quantile(score, 0.75)
    bad = score >= thr
    if bad.all() or not bad.any():
        bad = score > np.median(score)
    nb, ng = bad.sum(), (~bad).sum()
    res = []
    for h, (j, numeric, vals) in cols.items():
        if h in goals:
            continue
        ok = np.array([v is not None for v in vals])
        if ok.sum() == 0:
            continue
        if numeric:
            arr = np.array([v if v is not None else np.nan for v in vals])
            u = np.unique(arr[ok])
            if len(u) < 2:
                continue
            if len(u) > 25:
                u = np.unique(np.quantile(arr[ok], np.linspace(0, 1, 26)))
            best = (0, None)
            for a in range(len(u)):
                for b in range(a, len(u)):
                    m = ok & (arr >= u[a]) & (arr <= u[b])
                    s = (m & bad).sum() / nb - (m & ~bad).sum() / ng
                    if s > best[0]:
                        best = (s, (float(u[a]), float(u[b])))
            if best[1] and not (best[1][0] <= u[0] and best[1][1] >= u[-1]):
                res.append((best[0], {"column": h, "lo": best[1][0], "hi": best[1][1]}))
        else:
            arr = np.array([v if v is not None else "" for v in vals])
            best = (0, None)
            for v in set(arr[ok]):
                m = ok & (arr == v)
                s = (m & bad).sum() / nb - (m & ~bad).sum() / ng
                if s > best[0]:
                    best = (s, v)
            if best[1] is not None:
                res.append((best[0], {"column": h, "value": best[1]}))
    res.sort(key=lambda t: -t[0])
    return res, int(nb), n, goals


def main():
    if len(sys.argv) < 2:
        print("usage: script csv [rows]")
        return
    rows = [int(x) for x in sys.argv[2:]] or None
    header, data = load(sys.argv[1], rows)
    res, nb, n, goals = analyse(header, data)
    print(f"Bad plans = worst quarter ({nb} of {n}) by average normalised {', '.join(goals)}.")
    print("Factors that most separate bad plans from the rest (score = share of bad covered minus share of good covered):")
    top = [r for r in res if r[0] > 0.05][:6]
    for s, f in top:
        if "value" in f:
            print(f"  {f['column']} = {f['value']}  (score {s:.2f})")
        else:
            print(f"  {f['column']} in [{f['lo']}, {f['hi']}]  (score {s:.2f})")
    print("RESULT " + json.dumps({"factors": [f for _, f in top]}))


if __name__ == "__main__":
    main()
