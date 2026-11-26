import csv
import sys
import json

import numpy as np


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def analyse(path, ia, ib):
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("-") or h.endswith("+")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    inputs = [i for i, h in enumerate(header)
              if i not in goals and i not in ignore and h[:1].isupper()]

    def col(i):
        return [num(r[i]) if i < len(r) else None for r in rows]

    # normalised goal scores, lower is better (flip for '+')
    n = len(rows)
    score = np.zeros(n)
    gnorm = {}
    for g in goals:
        v = col(g)
        arr = np.array([x if x is not None else np.nan for x in v], dtype=float)
        lo, hi = np.nanmin(arr), np.nanmax(arr)
        rng = (hi - lo) or 1.0
        z = (arr - lo) / rng
        if header[g].endswith("+"):
            z = 1 - z
        z = np.nan_to_num(z, nan=0.5)
        gnorm[g] = z
        score += z
    score /= max(len(goals), 1)

    a, b = score[ia], score[ib]
    better = "a" if a <= b else "b"
    ib_better = ia if better == "a" else ib
    iw = ib if better == "a" else ia

    reasons = []
    lines = []
    for g in goals:
        h = header[g]
        za, zb = gnorm[g][ia], gnorm[g][ib]
        win_a = za < zb
        win_b = zb < za
        if (better == "a" and win_a) or (better == "b" and win_b):
            reasons.append({"column": h, "a": rows[ia][g], "b": rows[ib][g]})
            lines.append(f"- {h}: plan {better.upper()} is better "
                         f"({rows[ia][g]} for A vs {rows[ib][g]} for B)")

    # input drivers
    cands = []
    for i in inputs:
        v = np.array([x if x is not None else np.nan for x in col(i)], dtype=float)
        if np.isnan(v[ia]) or np.isnan(v[ib]) or v[ia] == v[ib]:
            continue
        ok = ~np.isnan(v)
        if ok.sum() < 3 or np.nanstd(v) == 0:
            continue
        c = np.corrcoef(v[ok], score[ok])[0, 1]
        if np.isnan(c):
            continue
        rng = np.nanmax(v) - np.nanmin(v) or 1.0
        contrib = c * (v[iw] - v[ib_better]) / rng
        if contrib > 0:
            cands.append((contrib, i))
    cands.sort(reverse=True)
    drivers = []
    for contrib, i in cands[:3]:
        reasons.append({"column": header[i], "a": rows[ia][i], "b": rows[ib][i]})
        drivers.append(f"- {header[i]}: A has {rows[ia][i]}, B has {rows[ib][i]}; "
                       f"across the data this setting is associated with better overall outcomes "
                       f"for the plan that chose it")

    print(f"Plan {better.upper()} is recommended over plan "
          f"{'B' if better == 'a' else 'A'}.")
    print(f"Overall normalised goal score (0 best, 1 worst): A={a:.3f}, B={b:.3f}")
    print("Outcome reasons (effort, months, defects, risks; lower is better):")
    print("\n".join(lines) if lines else "- no single goal is clearly better")
    if drivers:
        print("Plan settings that help explain the difference:")
        print("\n".join(drivers))

    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


def main():
    if len(sys.argv) < 4:
        print("usage: script.py <csv> <row a> <row b>")
        return
    analyse(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))


if __name__ == "__main__":
    main()
