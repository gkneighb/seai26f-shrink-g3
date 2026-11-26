import json
import sys

from ask1 import load, score_rows, to_float
from ask2 import feature_cols


def atoms_for(vals):
    d = sorted(set(vals))
    if len(d) <= 8:
        return [(v, v) for v in d]
    g = 8
    out = []
    for i in range(g):
        part = d[i * len(d) // g:(i + 1) * len(d) // g]
        if part:
            out.append((part[0], part[-1]))
    return out


def best_for_column(header, data, c, bad, good):
    numeric = header[c][0].isupper()

    def val(i):
        r = data[i]
        if c >= len(r) or r[c] == "?":
            return None
        return to_float(r[c]) if numeric else r[c]

    bv = [v for v in (val(i) for i in bad) if v is not None]
    gv = [v for v in (val(i) for i in good) if v is not None]
    if not bv or not gv:
        return None
    if numeric:
        at = atoms_for(bv + gv)
        conds = []
        for i in range(len(at)):
            for j in range(i, len(at)):
                if j - i + 1 > max(1, len(at) // 2):
                    break
                conds.append((at[i][0], at[j][1]))
        test = lambda cd, v: cd[0] <= v <= cd[1]
    else:
        conds = sorted(set(bv + gv))
        test = lambda cd, v: v == cd
    best = None
    for cd in conds:
        fb = sum(1 for v in bv if test(cd, v)) / len(bv)
        fg = sum(1 for v in gv if test(cd, v)) / len(gv)
        s = fb - fg
        if best is None or s > best[0]:
            best = (s, cd, fb, fg)
    return best


def analyse(path):
    header, data = load(path)
    scored, _ = score_rows(header, data, list(range(len(data))))
    n = len(scored)
    if n < 4:
        print("Not enough fully costed plans.")
        print("RESULT " + json.dumps({"factors": []}))
        return
    nbad = max(1, n // 4)
    bad = [i for _, i in scored[-nbad:]]
    good = [i for _, i in scored[:-nbad]]
    res = []
    for c in feature_cols(header):
        b = best_for_column(header, data, c, bad, good)
        if b and b[0] > 0:
            res.append((b[0], c, b))
    res.sort(key=lambda x: -x[0])
    res = res[:6]
    print(f"Worst quarter of plans ({len(bad)} of {n}) compared with the rest.")
    print("Most distinguishing conditions (share of bad plans vs share of others):")
    factors = []
    for s, c, (_, cd, fb, fg) in res:
        name = header[c]
        if header[c][0].isupper():
            lo, hi = cd
            factors.append({"column": name, "lo": lo, "hi": hi})
            desc = f"{lo} to {hi}"
        else:
            factors.append({"column": name, "value": cd})
            desc = str(cd)
        print(f"{name} = {desc}: {fb:.0%} of bad plans vs {fg:.0%} of others")
    print("RESULT " + json.dumps({"factors": factors}))


def main():
    analyse(sys.argv[1])


if __name__ == "__main__":
    main()
