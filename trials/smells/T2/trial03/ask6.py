import sys
import json

from ask1 import load, num, percentile_ranks, rank_rows

METRICS = ["LOC_method", "CYCLO_method", "ATFD_method", "MAXNESTING_method",
           "FANOUT_method", "CINT_method", "FDP_method", "NOLV_method"]
GOALS = ["Is_LM+", "Is_FE+"]


def explain(header, rows, a, b):
    col = {h: i for i, h in enumerate(header)}

    def raw(r, name):
        i = col[name]
        return rows[r][i] if i < len(rows[r]) else "?"

    scored = rank_rows(header, rows, [a, b])
    better = "a" if scored[0][2] == a else "b"
    diffs = []
    for name in METRICS:
        if name not in col:
            continue
        vals = [num(raw(r, name)) for r in range(len(rows))]
        pr = percentile_ranks(vals)
        if vals[a] is None or vals[b] is None or vals[a] == vals[b]:
            continue
        diffs.append((abs(pr[a] - pr[b]), name))
    diffs.sort(key=lambda t: -t[0])
    reasons = [{"column": n, "a": raw(a, n), "b": raw(b, n)} for _, n in diffs[:4]]
    smell = {}
    for g in GOALS:
        if g in col:
            smell[g] = (raw(a, g), raw(b, g))
    return better, reasons, smell


def main():
    if len(sys.argv) < 4:
        print("usage: script.py <csv> <row a> <row b>")
        return
    header, rows = load(sys.argv[1])
    a, b = int(sys.argv[2]), int(sys.argv[3])
    better, reasons, smell = explain(header, rows, a, b)
    win = a if better == "a" else b
    lose = b if better == "a" else a
    print(f"Row {win} is the stronger smell candidate compared with row {lose}.")
    for g, (va, vb) in smell.items():
        print(f"  {g}: row {a}={va}, row {b}={vb}")
    print("What the author can act on (metrics where the two methods differ most):")
    for r in reasons:
        print(f"  {r['column']}: row {a}={r['a']}, row {b}={r['b']}")
    print("Reduce size, branching/nesting and coupling to other classes' data "
          "(ATFD, FANOUT, FDP): split long methods and move envious logic "
          "to the class whose data it uses.")
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
