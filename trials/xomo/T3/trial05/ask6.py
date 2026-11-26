import csv
import sys
import json

import numpy as np


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r and any(c.strip() for c in r)]
    return header, rows


def num(s):
    try:
        return float(s)
    except Exception:
        return None


def analyse(path, ia, ib):
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h[-1] in "+-"]
    ignore = {i for i, h in enumerate(header) if h[-1] == "X"}
    inputs = [i for i, h in enumerate(header)
              if i not in goals and i not in ignore and h[0].isupper() and h != "DATA"]

    def col(i):
        return np.array([num(r[i]) if i < len(r) and r[i].strip() != "?" and num(r[i]) is not None
                         else np.nan for r in rows])

    cols = {i: col(i) for i in goals + inputs}
    # normalised goal score, lower is better
    score = np.zeros(len(rows))
    cnt = np.zeros(len(rows))
    norm = {}
    for g in goals:
        c = cols[g]
        lo, hi = np.nanmin(c), np.nanmax(c)
        rng = (hi - lo) or 1.0
        n = (c - lo) / rng
        if header[g][-1] == "+":
            n = 1 - n
        norm[g] = n
        ok = ~np.isnan(n)
        score[ok] += n[ok]
        cnt[ok] += 1
    score = score / np.maximum(cnt, 1)

    sa, sb = score[ia], score[ib]
    better = "a" if sa <= sb else "b"
    w, l = (ia, ib) if better == "a" else (ib, ia)

    reasons = []
    gl = []
    for g in goals:
        nw, nl = norm[g][w], norm[g][l]
        if not np.isnan(nw) and not np.isnan(nl) and nw < nl:
            gl.append((nl - nw, g))
    gl.sort(reverse=True)
    for d, g in gl:
        reasons.append(g)

    fav = []
    for i in inputs:
        c = cols[i]
        ok = ~np.isnan(c)
        if ok.sum() < 3 or np.nanstd(c) == 0:
            continue
        if np.isnan(c[w]) or np.isnan(c[l]):
            continue
        corr = np.corrcoef(c[ok], score[ok])[0, 1]
        if np.isnan(corr):
            continue
        rng = np.nanmax(c) - np.nanmin(c)
        f = -(c[w] - c[l]) / rng * corr
        if f > 0:
            fav.append((f, i, corr))
    fav.sort(reverse=True)
    top = fav[:3]

    out = []
    for g in reasons:
        out.append(g)
    for f, i, corr in top:
        out.append(i)

    print(f"Plan {better.upper()} is recommended (mean normalised goal score "
          f"a={sa:.3f}, b={sb:.3f}; lower is better).")
    for g in reasons:
        print(f"- {header[g]}: plan a = {rows[ia][g]}, plan b = {rows[ib][g]}; "
              f"plan {better} is better on this goal.")
    for f, i, corr in top:
        direction = "raises" if corr > 0 else "lowers"
        print(f"- {header[i]}: plan a = {rows[ia][i]}, plan b = {rows[ib][i]}; "
              f"across the data, higher {header[i]} {direction} the overall cost/risk score, "
              f"which favours plan {better}.")

    res = {"better": better,
           "reasons": [{"column": header[i], "a": rows[ia][i], "b": rows[ib][i]} for i in out]}
    print("RESULT " + json.dumps(res))


def main():
    path = sys.argv[1]
    ia = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    ib = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    analyse(path, ia, ib)


if __name__ == "__main__":
    main()
