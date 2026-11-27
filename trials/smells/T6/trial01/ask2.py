import sys, json
from ezr import csv, Tbl, some


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def guess(tbl, k=15, cap=1000):
    goals = tbl.cols.y
    unl, lab = [], []
    for i, r in enumerate(tbl.rows):
        cells = [r[g.at] for g in goals]
        if all(c == "?" for c in cells):
            unl.append(i)
        elif all(c != "?" for c in cells):
            lab.append(r)
    pool = some(lab, cap) if len(lab) > cap else lab
    out = {}
    for i in unl:
        row = tbl.rows[i]
        if not pool:
            out[i] = {g.name: 0.0 for g in goals}
            continue
        near = sorted(pool, key=lambda r: tbl.distx(row, r))[:k]
        out[i] = {g.name: sum(fnum(r[g.at]) for r in near) / len(near)
                  for g in goals}
    return out


def main():
    tbl = Tbl(csv(sys.argv[1]))
    out = guess(tbl)
    print("Guessed chance (0..1) that each new method has each smell:")
    for i, d in out.items():
        print("row %d: " % i + ", ".join("%s=%.2f" % (k, v) for k, v in d.items()))
        lm = [v for k, v in d.items() if k.startswith("Is_LM")]
        fe = [v for k, v in d.items() if k.startswith("Is_FE")]
        a = bool(lm) and lm[0] >= 0.5
        b = bool(fe) and fe[0] >= 0.5
        print("  verdict: " + ("both" if a and b else "long method" if a
                               else "feature envy" if b else "neither"))
    print("RESULT " + json.dumps({"guesses": {str(i): d for i, d in out.items()}}))


if __name__ == "__main__":
    main()
