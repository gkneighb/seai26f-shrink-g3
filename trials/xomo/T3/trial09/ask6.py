import sys, csv, json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def analyse(path, ia, ib):
    header, rows = load(path)
    n = len(header)
    goals = [i for i, h in enumerate(header) if h.endswith("-")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    inputs = [i for i, h in enumerate(header)
              if i not in goals and i not in ignore and h != "DATA"
              and h[:1].isupper()]

    def col(i):
        return np.array([num(r[i]) if i < len(r) and num(r[i]) is not None else np.nan
                         for r in rows])

    gcols = {i: col(i) for i in goals}
    norm = []
    for i in goals:
        c = gcols[i]
        lo, hi = np.nanmin(c), np.nanmax(c)
        norm.append((c - lo) / (hi - lo) if hi > lo else np.zeros_like(c))
    score = np.nanmean(np.vstack(norm), axis=0)

    sa, sb = score[ia], score[ib]
    better = "a" if sa <= sb else "b"
    win, lose = (ia, ib) if better == "a" else (ib, ia)

    reasons = []
    lines = []
    for i in goals:
        va, vb = num(rows[ia][i]), num(rows[ib][i])
        if va is None or vb is None:
            continue
        w, l = (va, vb) if better == "a" else (vb, va)
        if w < l:
            reasons.append({"column": header[i], "a": rows[ia][i], "b": rows[ib][i]})
            lines.append(f"{header[i]}: plan {better.upper()} is lower ({w:g} vs {l:g}).")

    cands = []
    for i in inputs:
        c = col(i)
        ok = ~np.isnan(c) & ~np.isnan(score)
        if ok.sum() < 3 or np.nanstd(c[ok]) == 0:
            continue
        r = np.corrcoef(c[ok], score[ok])[0, 1]
        va, vb = num(rows[ia][i]), num(rows[ib][i])
        if va is None or vb is None or va == vb or np.isnan(r):
            continue
        d = (vb - va) if better == "a" else (va - vb)  # winner minus loser flipped
        d = -d  # winner - loser
        rng = np.nanmax(c) - np.nanmin(c)
        if d * r < 0:  # winner's value moves score the right way
            cands.append((abs(r) * abs(d) / rng, i, r, d))
    cands.sort(reverse=True)
    for _, i, r, d in cands[:3]:
        reasons.append({"column": header[i], "a": rows[ia][i], "b": rows[ib][i]})
        direction = "higher" if d > 0 else "lower"
        lines.append(f"{header[i]}: plan {better.upper()} has the {direction} setting, "
                     f"which across the data goes with better (lower) outcomes.")

    print(f"Plan {better.upper()} is recommended over plan {'B' if better == 'a' else 'A'}.")
    print(f"Overall normalised cost (effort, months, defects, risks; lower is better): "
          f"A={sa:.3f}, B={sb:.3f}.")
    for l in lines:
        print("- " + l)
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


def main():
    path = sys.argv[1]
    ia, ib = int(sys.argv[2]), int(sys.argv[3])
    analyse(path, ia, ib)


if __name__ == "__main__":
    main()
