import sys
import json

from ask1 import load, num, score_rows

SMELL = ["LOC_method", "CYCLO_method", "ATFD_method", "FDP_method",
         "MAXNESTING_method", "CC_method", "CM_method", "NOLV_method",
         "FANOUT_method", "CINT_method", "CDISP_method", "NOP_method",
         "CFNAMM_method", "CLNAMM_method"]


def cell(row, i):
    return row[i] if i < len(row) else "?"


def explain(header, rows, a, b):
    scores, goals = score_rows(header, rows)
    sc = {n: s for s, n in scores}
    sa, sb = sc[a], sc[b]
    better = "a" if sa >= sb else "b"
    bi, wi = (a, b) if better == "a" else (b, a)

    cands = []
    for g in goals:
        va, vb = cell(rows[a], g), cell(rows[b], g)
        if va != vb:
            na, nb = num(va) or 0.0, num(vb) or 0.0
            cands.append((100.0 + abs(na - nb), g))
    for i, h in enumerate(header):
        if h not in SMELL:
            continue
        vals = [num(cell(r, i)) for r in rows]
        vals = [v for v in vals if v is not None]
        if not vals or max(vals) <= min(vals):
            continue
        xa, xb = num(cell(rows[bi], i)), num(cell(rows[wi], i))
        if xa is None or xb is None or xa <= xb:
            continue
        cands.append(((xa - xb) / (max(vals) - min(vals)), i))
    cands.sort(key=lambda t: -t[0])
    chosen = [i for _, i in cands[:5]]

    print(f"Row {a} score {sa:.2f}; row {b} score {sb:.2f}.")
    print(f"Row {bi if better == 'a' else bi} is the smellier method "
          f"(row {a if better == 'a' else b}); the other is less likely to be flagged.")
    print("What to act on (metrics where the flagged method is higher):")
    reasons = []
    for i in chosen:
        va, vb = cell(rows[a], i), cell(rows[b], i)
        print(f"  {header[i]}: row {a} = {va}, row {b} = {vb}")
        reasons.append({"column": header[i], "a": va, "b": vb})
    if not chosen:
        print("  no meaningful differences found")
    print("Reduce size, complexity, nesting and access to foreign data in the "
          "flagged method (split it, move logic to the class whose data it uses).")
    return better, reasons


def main():
    header, rows = load(sys.argv[1])
    a, b = int(sys.argv[2]), int(sys.argv[3])
    better, reasons = explain(header, rows, a, b)
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
