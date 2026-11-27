import sys
import json
from ask1 import load, score_rows
from ask2 import feature_indices, is_num_col, tofloat


def find_factors(header, rows, frac=0.25, top=6):
    gi, vals, scores = score_rows(header, rows)
    ranked = sorted(scores, key=lambda n: (-scores[n], n))
    nb = max(1, int(len(ranked) * frac))
    bad = set(ranked[:nb])
    rest = set(ranked[nb:])
    cands = []
    for i in feature_indices(header):
        name = header[i]

        def val(n):
            if i >= len(rows[n]):
                return None
            s = rows[n][i]
            if s == "?" or s == "":
                return None
            return tofloat(s) if is_num_col(name) else s

        col = {n: val(n) for n in scores}
        col = {n: v for n, v in col.items() if v is not None}
        if not col:
            continue
        best = None

        def consider(test, desc):
            nonlocal best
            b = sum(1 for n in bad if n in col and test(col[n]))
            r = sum(1 for n in rest if n in col and test(col[n]))
            pb = b / len(bad)
            pr = r / max(1, len(rest))
            d = pb - pr
            if d > 0 and (best is None or d > best[0]):
                best = (d, pb, pr, desc)

        if is_num_col(name):
            ds = sorted(set(col.values()))
            if len(ds) > 12:
                cuts = sorted(set(ds[int(k * (len(ds) - 1) / 10)] for k in range(11)))
            else:
                cuts = ds
            for a in range(len(cuts)):
                for b in range(a, len(cuts)):
                    lo, hi = cuts[a], cuts[b]
                    if lo == cuts[0] and hi == cuts[-1]:
                        continue
                    consider(lambda v, lo=lo, hi=hi: lo <= v <= hi,
                             {"column": name, "lo": lo, "hi": hi})
        else:
            for v0 in set(col.values()):
                consider(lambda v, v0=v0: v == v0, {"column": name, "value": v0})
        if best:
            cands.append(best)
    cands.sort(key=lambda c: -c[0])
    return cands[:top], len(bad), len(scores)


def main():
    header, rows = load(sys.argv[1])
    res, nb, n = find_factors(header, rows)
    print("Bad plans = worst quarter (%d of %d) by distance from ideal on effort, months, defects, risk." % (nb, n))
    print("Features most over-represented among bad plans vs the rest:")
    for d, pb, pr, desc in res:
        if "value" in desc:
            w = "%s = %s" % (desc["column"], desc["value"])
        else:
            w = "%s in %s..%s" % (desc["column"], desc["lo"], desc["hi"])
        print("  %s: in %.0f%% of bad plans vs %.0f%% of others" % (w, pb * 100, pr * 100))
    print("RESULT " + json.dumps({"factors": [c[3] for c in res]}))


if __name__ == "__main__":
    main()
