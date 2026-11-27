import sys
import json
import numpy as np

from ask1 import load, goal_indices, to_num, rank


def candidates(header, data, rows):
    gi = set(goal_indices(header))
    out = []
    for i, h in enumerate(header):
        if i in gi or h.endswith("X") or h.endswith("-") or h.endswith("+"):
            continue
        vals = [data[n][i].strip() if i < len(data[n]) else "?" for n in rows]
        nums = [to_num(v) for v in vals]
        known = [x for x in nums if x is not None]
        if h[:1].isupper() and len(known) >= 0.5 * len(rows):
            out.append((i, "num", nums))
        elif not h[:1].isupper():
            out.append((i, "sym", vals))
    return out


def analyse(header, data, subset=None, frac=0.25):
    gi, scored = rank(header, data, subset)
    if len(scored) < 8:
        return [], []
    ids = [s[1] for s in scored]
    k = max(1, int(round(len(ids) * frac)))
    bad = set(ids[-k:])
    base = k / len(ids)
    isbad = np.array([n in bad for n in ids])
    found = []
    for i, kind, vals in candidates(header, data, ids):
        name = header[i]
        best = None
        if kind == "sym":
            for v in set(vals):
                if v == "?":
                    continue
                m = np.array([x == v for x in vals])
                best = _upd(best, m, isbad, base, {"column": name, "value": v})
        else:
            arr = np.array([np.nan if x is None else x for x in vals], float)
            u = np.unique(arr[~np.isnan(arr)])
            if len(u) > 10:
                lv = np.unique(np.quantile(arr[~np.isnan(arr)], np.linspace(0, 1, 9)))
            else:
                lv = u
            lv = [float(x) for x in lv]
            for a in range(len(lv)):
                for b in range(a, len(lv)):
                    if a == 0 and b == len(lv) - 1:
                        continue
                    m = (arr >= lv[a]) & (arr <= lv[b])
                    if lv[a] == lv[b]:
                        d = {"column": name, "value": lv[a]}
                    else:
                        d = {"column": name, "lo": lv[a], "hi": lv[b]}
                    best = _upd(best, m, isbad, base, d)
        if best and best[0] > 0:
            found.append(best)
    found.sort(key=lambda t: -t[0])
    return found[:6], (base, len(ids), k)


def _upd(best, m, isbad, base, d):
    sup = m.sum()
    if sup < max(5, 0.08 * len(m)):
        return best
    prec = isbad[m].sum() / sup
    rec = isbad[m].sum() / max(1, isbad.sum())
    score = (prec - base) * np.sqrt(rec)
    if best is None or score > best[0]:
        return (float(score), d, float(prec), int(sup))
    return best


def main():
    header, data = load(sys.argv[1])
    subset = None
    if len(sys.argv) > 2:
        subset = set()
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    subset.add(int(p))
                except ValueError:
                    pass
    top, info = analyse(header, data, subset)
    factors = []
    if top:
        base, n, k = info
        print("Worst %d of %d plans (farthest from ideal on effort, months, defects, risk)." % (k, n))
        print("Base rate of bad plans: %.0f%%. Settings most shared by bad plans:" % (100 * base))
        for sc, d, prec, sup in top:
            desc = ("= %s" % d["value"]) if "value" in d else ("in %s..%s" % (d["lo"], d["hi"]))
            print("  %s %s: %.0f%% of the %d plans with it are bad" % (d["column"], desc, 100 * prec, sup))
            factors.append(d)
    else:
        print("Not enough complete plans to tell.")
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
