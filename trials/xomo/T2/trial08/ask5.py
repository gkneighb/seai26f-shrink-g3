import sys
import json

from ask1 import load, score_rows, to_num
from ask2 import feature_indices


def candidates(vals):
    u = sorted(set(vals))
    if len(u) > 12:
        s = sorted(vals)
        u = sorted(set(s[int(q * (len(s) - 1) / 12)] for q in range(13)))
    return u


def analyse(path):
    header, data = load(path)
    scored, gi = score_rows(header, data, list(range(len(data))))
    if not scored:
        print("No usable rows.")
        print("RESULT " + json.dumps({"factors": []}))
        return
    nbad = max(1, len(scored) // 4)
    bad = set(r for _, r in scored[-nbad:])
    good = set(r for _, r in scored[:-nbad])
    allr = bad | good
    base = len(bad) / len(allr)
    print(f"Bad plans = worst quarter ({len(bad)} of {len(allr)}) by combined distance on effort, months, defects, risk.")
    found = []
    for i in feature_indices(header):
        name = header[i]
        rows = [r for r in allr if i < len(data[r]) and data[r][i] != "?"]
        if len(rows) < 4:
            continue
        opts = []
        if name[0].isupper():
            vals = {r: to_num(data[r][i]) for r in rows}
            vals = {r: v for r, v in vals.items() if v is not None}
            if not vals:
                continue
            u = candidates(list(vals.values()))
            for a in range(len(u)):
                for b in range(a, len(u)):
                    sel = [r for r, v in vals.items() if u[a] <= v <= u[b]]
                    if len(sel) == len(vals):
                        continue
                    opts.append((sel, {"column": name, "lo": u[a], "hi": u[b]}))
        else:
            for v in set(data[r][i] for r in rows):
                sel = [r for r in rows if data[r][i] == v]
                opts.append((sel, {"column": name, "value": v}))
        best = None
        for sel, desc in opts:
            if len(sel) < 3:
                continue
            nb = sum(1 for r in sel if r in bad)
            prec = nb / len(sel)
            rec = nb / len(bad)
            if prec < base * 1.15:
                continue
            sc = prec * rec * prec
            if best is None or sc > best[0]:
                best = (sc, desc, prec, rec, len(sel))
        if best:
            found.append(best)
    found.sort(key=lambda x: -x[0])
    found = found[:6]
    print("Traits most common among bad plans (base bad rate %.2f):" % base)
    out = []
    for sc, d, p, r, n in found:
        if "value" in d:
            t = f"{d['column']} = {d['value']}"
        else:
            t = f"{d['column']} in {d['lo']}..{d['hi']}"
        print(f"  {t}: {n} plans, {p:.0%} of them bad, covers {r:.0%} of bad plans")
        out.append(d)
    print("RESULT " + json.dumps({"factors": out}))


def main():
    analyse(sys.argv[1])


if __name__ == "__main__":
    main()
