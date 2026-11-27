import sys
import json

from ask1 import load, goal_indexes, score_rows
from ask2 import num, feature_indexes


def candidates(header, rows, fi, bad, rest):
    out = []
    for i in fi:
        name = header[i]
        col = {n: rows[n][i].strip() for n in bad + rest if i < len(rows[n])}
        col = {n: v for n, v in col.items() if v not in ("?", "")}
        if not col:
            continue
        nb = sum(1 for n in bad if n in col) or 1
        nr = sum(1 for n in rest if n in col) or 1
        best = None
        if name[:1].isupper():
            vals = {n: num(v) for n, v in col.items() if num(v) is not None}
            ds = sorted(set(vals.values()))
            if not ds:
                continue
            if len(ds) > 12:
                cuts = [ds[int(k * (len(ds) - 1) / 11)] for k in range(12)]
                cuts = sorted(set(cuts))
            else:
                cuts = ds
            for a in range(len(cuts)):
                for b in range(a, len(cuts)):
                    lo, hi = cuts[a], cuts[b]
                    if a == 0 and b == len(cuts) - 1:
                        continue
                    pb = sum(1 for n in bad if n in vals and lo <= vals[n] <= hi) / nb
                    pr = sum(1 for n in rest if n in vals and lo <= vals[n] <= hi) / nr
                    s = pb - pr
                    if pb < 0.15:
                        continue
                    if best is None or s > best[0]:
                        best = (s, pb, pr, {"column": name, "lo": lo, "hi": hi} if lo < hi
                                else {"column": name, "value": lo})
        else:
            for v in set(col.values()):
                pb = sum(1 for n in bad if col.get(n) == v) / nb
                pr = sum(1 for n in rest if col.get(n) == v) / nr
                s = pb - pr
                if pb < 0.15:
                    continue
                if best is None or s > best[0]:
                    best = (s, pb, pr, {"column": name, "value": v})
        if best and best[0] > 0:
            out.append(best)
    out.sort(key=lambda t: -t[0])
    return out


def main():
    header, rows = load(sys.argv[1])
    allowed = None
    if len(sys.argv) > 2:
        try:
            allowed = set(int(a) for a in sys.argv[2:])
        except ValueError:
            allowed = None
    scored, gi, data = score_rows(header, rows, allowed)
    fi = feature_indexes(header, gi)
    if len(scored) < 4:
        print("Not enough scored plans.")
        print("RESULT " + json.dumps({"factors": []}))
        return
    cut = max(1, len(scored) // 4)
    bad = [n for _, n in scored[-cut:]]
    rest = [n for _, n in scored[:-cut]]
    print("Bad plans = worst quarter (%d of %d) by distance to ideal on %s."
          % (len(bad), len(scored), ", ".join(header[i] for i in gi)))
    cands = candidates(header, rows, fi, bad, rest)[:6]
    print("Settings most over-represented among bad plans:")
    factors = []
    for s, pb, pr, f in cands:
        if "lo" in f:
            d = "%s in %g..%g" % (f["column"], f["lo"], f["hi"])
        else:
            d = "%s = %s" % (f["column"], f["value"])
        print("  %s: %.0f%% of bad plans vs %.0f%% of others" % (d, pb * 100, pr * 100))
        factors.append(f)
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
