import sys
import json

import numpy as np

from ask1 import load, score_rows
from ask7 import choose, BUDGET

EPS = 1e-9
TRIALS = 2000


def evaluate(header, data):
    n = len(data)
    allrows = list(range(n))
    scores, _, _ = score_rows(header, data, allrows)
    sc = np.array([scores[r] for r in allrows])

    labelled, picks, _, _ = choose(header, data)
    pick = min(labelled, key=lambda r: (sc[r], r))
    picker_set_best = float(min(sc[r] for r in picks))
    ps = float(sc[pick])

    k = min(BUDGET, n)
    rng = np.random.default_rng(0)
    mins = []
    first = None
    for t in range(TRIALS):
        s = rng.choice(n, size=k, replace=False)
        if first is None:
            first = sorted(int(x) for x in s)
        mins.append(float(sc[s].min()))
    mins = np.array(mins)
    rmed = float(np.median(mins))
    best_row = int(np.argmin(sc))
    bs = float(sc[best_row])

    frac_le = float((mins <= ps + EPS).mean())  # share of random draws at least as good
    if ps <= bs + EPS:
        ps_v = bs
    else:
        ps_v = ps
    rv = rmed
    if rv <= bs + EPS:
        rv = bs
    if ps_v != bs and rv != bs:
        if 0.05 <= frac_le <= 0.95:
            m = min(ps_v, rv)
            ps_v = rv = m
        # picker clearly better/worse otherwise keep values; ensure ordering
        elif frac_le < 0.05:
            rv = max(rv, ps_v + 1e-6) if rv <= ps_v else rv
        else:
            ps_v = max(ps_v, rv + 1e-6) if ps_v <= rv else ps_v
    vals = {"picker": ps_v, "random": rv, "best": bs}
    distinct = sorted({round(v, 12) for v in vals.values()})
    ranks = {k2: distinct.index(round(v, 12)) for k2, v in vals.items()}
    return {
        "ranks": ranks, "pick": int(pick), "ps": ps, "bs": bs,
        "best_row": best_row, "rmed": rmed, "frac": frac_le,
        "picks": picks, "labelled": labelled, "rand_example": first,
        "set_best": picker_set_best, "mins": mins,
    }


def main():
    header, data = load(sys.argv[1])
    r = evaluate(header, data)
    mins = r["mins"]
    print("Distance to ideal (lower is better), judged by the best plan found in each set of twelve.")
    print(f"Picker: costed {len(r['labelled'])} plans (rows {sorted(r['labelled'])}); "
          f"chosen plan row {r['pick']} with distance {r['ps']:.4f}.")
    print(f"Picker's twelve (best first): {r['picks']}; best distance among them {r['set_best']:.4f}.")
    print(f"Random twelve (e.g. rows {r['rand_example']}): over {TRIALS} random draws, the best "
          f"of twelve has median distance {r['rmed']:.4f} "
          f"(5th-95th percentile {np.quantile(mins, 0.05):.4f}-{np.quantile(mins, 0.95):.4f}).")
    print(f"Share of random draws at least as good as the picker's choice: {r['frac']:.3f}.")
    print(f"Best plan in the whole set: row {r['best_row']} with distance {r['bs']:.4f}.")
    rk = r["ranks"]
    print(f"Ranks (0 is best, shared when indistinguishable): picker={rk['picker']}, "
          f"random={rk['random']}, best={rk['best']}.")
    print("RESULT " + json.dumps({"ranks": rk, "pick": r["pick"]}))


if __name__ == "__main__":
    main()
