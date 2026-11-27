import sys
import json

from ask1 import load, num, ranks


LM_COLS = [("LOC_method", 1), ("CYCLO_method", 1), ("MAXNESTING_method", 1),
           ("NOLV_method", 1), ("CC_method", 1)]
FE_COLS = [("ATFD_method", 1), ("CFNAMM_method", 1), ("CINT_method", 1),
           ("LAA_method", -1), ("FDP_method", -1)]


def sub_score(rows, spec):
    tot = [0.0] * len(rows)
    used = 0
    for c, sign in spec:
        if c not in rows[0]:
            continue
        rk = ranks([num(r.get(c)) for r in rows])
        used += 1
        for i, x in enumerate(rk):
            tot[i] += x if sign > 0 else 1 - x
    return [t / max(used, 1) for t in tot]


def heuristic(rows):
    # Uses only metric columns, never the goal columns.
    lm = sub_score(rows, LM_COLS)
    fe = sub_score(rows, FE_COLS)
    return [0.5 * (a + b) / 2 + 0.5 * max(a, b) for a, b in zip(lm, fe)]


def pick(rows, cand, k=12):
    s = heuristic(rows)
    return sorted(cand, key=lambda i: -s[i])[:k], s


def main():
    rows = load(sys.argv[1])
    cand = list(range(len(rows)))
    if len(sys.argv) > 2:
        sel = []
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                if p.isdigit() and int(p) < len(rows):
                    sel.append(int(p))
        if sel:
            cand = sel
    if not rows:
        print("No data.")
        print("RESULT " + json.dumps({"labelled": [], "picks": []}))
        return
    picks, s = pick(rows, cand)
    print("Twelve methods to deep-review (ranked from size/complexity/nesting and "
          "foreign-data-access metrics; no goal labels were looked at):")
    for i in picks:
        r = rows[i]
        print(f"row {i}: LOC={r.get('LOC_method')} CYCLO={r.get('CYCLO_method')} "
              f"ATFD={r.get('ATFD_method')} score={s[i]:.3f}")
    print("RESULT " + json.dumps({"labelled": [], "picks": picks}))


if __name__ == "__main__":
    main()
