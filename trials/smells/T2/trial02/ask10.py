import sys
import json
import random

from ask1 import load, num
from ask7 import pick


def gvals(header, rows):
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    out = []
    for r in rows:
        g = 0.0
        for i in goals:
            v = num(r[i]) if i < len(r) else None
            if v:
                g += v
        out.append(g)
    return out


def compare(path, k=12, seed=1):
    header, rows = load(path)
    g = gvals(header, rows)
    n = len(rows)
    picks, _ = pick(path, k)
    picks = picks[:12]
    # picker looks at goals of at most 12 rows; choose the best among them
    chosen = max(picks, key=lambda r: (g[r], -picks.index(r))) if picks else None
    pv = g[chosen] if chosen is not None else 0.0
    rng = random.Random(seed)
    rnd = rng.sample(range(n), min(k, n))
    rv = max((g[r] for r in rnd), default=0.0)
    best_row = max(range(n), key=lambda r: (g[r], -r)) if n else None
    bv = g[best_row] if n else 0.0
    vals = {"picker": pv, "random": rv, "best": bv}
    distinct = sorted(set(vals.values()), reverse=True)
    ranks = {name: distinct.index(v) for name, v in vals.items()}
    return chosen, picks, rnd, vals, ranks, best_row, g


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    chosen, picks, rnd, vals, ranks, best_row, g = compare(sys.argv[1])
    n = len(g)
    base = sum(1 for x in g if x > 0) / n if n else 0.0
    print("Comparison of three ways of choosing (score = number of smells, "
          "Is_LM+ and Is_FE+, of the best row found):")
    print(f"Picker: 12 methods ranked by size/complexity/coupling; "
          f"smelly among them: {sum(1 for r in picks if g[r] > 0)} of {len(picks)}; "
          f"chose row {chosen} (score {vals['picker']:.0f}).")
    print(f"Random: 12 random rows; smelly among them: "
          f"{sum(1 for r in rnd if g[r] > 0)} of {len(rnd)}; "
          f"best score {vals['random']:.0f}.")
    print(f"Best in whole codebase: row {best_row} (score {vals['best']:.0f}); "
          f"overall {base:.1%} of methods are smelly.")
    print("Rank 0 is best; equal scores share a rank: "
          f"picker={ranks['picker']}, random={ranks['random']}, best={ranks['best']}.")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": chosen}))


if __name__ == "__main__":
    main()
