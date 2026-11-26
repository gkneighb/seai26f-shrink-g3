import sys
import json

from ask1 import load, rank, to_num
from ask2 import input_columns, cell


def analyse(path, frac=0.25):
    header, rows = load(path)
    goals, scored = rank(header, rows)
    n = len(scored)
    nbad = max(1, int(round(n * frac)))
    bad = {idx for _, idx, _ in scored[-nbad:]}
    valid = [idx for _, idx, _ in scored]
    ins = input_columns(header, goals)
    base = len(bad) / float(len(valid))
    minsup = max(3, int(0.05 * len(valid)))
    found = []

    def evaluate(members):
        inn = [i for i in valid if i in members]
        if len(inn) < minsup or len(inn) == len(valid):
            return None
        out_n = len(valid) - len(inn)
        b_in = sum(1 for i in inn if i in bad)
        b_out = len(bad) - b_in
        return b_in / float(len(inn)) - b_out / float(out_n), len(inn), b_in

    for i, isnum in ins:
        name = header[i].strip()
        best = None
        if isnum:
            vals = {}
            for idx in valid:
                v = to_num(cell(rows[idx], i))
                if v is not None:
                    vals[idx] = v
            ds = sorted(set(vals.values()))
            if len(ds) > 10:
                s = sorted(vals.values())
                edges = sorted({s[int((len(s) - 1) * q / 10.0)] for q in range(11)})
            else:
                edges = ds
            for a in range(len(edges)):
                for b in range(a, len(edges)):
                    lo, hi = edges[a], edges[b]
                    mem = {k for k, v in vals.items() if lo <= v <= hi}
                    e = evaluate(mem)
                    if e and (best is None or e[0] > best[0][0]):
                        best = (e, lo, hi)
            if best and best[0][0] > 0:
                e, lo, hi = best
                if lo == hi:
                    f = {"column": name, "value": lo}
                else:
                    f = {"column": name, "lo": lo, "hi": hi}
                found.append((e[0], f, e))
        else:
            cats = {}
            for idx in valid:
                c = cell(rows[idx], i)
                if c not in ("?", ""):
                    cats.setdefault(c, set()).add(idx)
            for c, mem in cats.items():
                e = evaluate(mem)
                if e and (best is None or e[0] > best[0][0]):
                    best = (e, c)
            if best and best[0][0] > 0:
                found.append((best[0][0], {"column": name, "value": best[1]}, best[0]))
    found.sort(key=lambda t: -t[0])
    return base, nbad, n, found[:6]


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    base, nbad, n, top = analyse(sys.argv[1])
    print("Bad plans = worst quarter (%d of %d) by combined distance from the ideal of" % (nbad, n))
    print("effort, months, defects and risk. Overall, %.0f%% of plans are bad." % (base * 100))
    print("Conditions most over-represented among bad plans:")
    for s, f, e in top:
        if "value" in f:
            d = "%s = %s" % (f["column"], f["value"])
        else:
            d = "%s in %g..%g" % (f["column"], f["lo"], f["hi"])
        print("  %s: %d plans, %.0f%% bad (rate gap %.2f)" % (d, e[1], 100.0 * e[2] / e[1], s))
    print("RESULT " + json.dumps({"factors": [f for _, f, _ in top]}))


if __name__ == "__main__":
    main()
