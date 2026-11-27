import sys
import io
import json
import random
import contextlib

from ask1 import load, to_num
import ask7

GOAL = "Aws-theano-"


def get_picks(path, subset):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ask7.run(path, subset)
    picks, labelled = [], []
    for line in buf.getvalue().splitlines():
        if line.startswith("RESULT "):
            d = json.loads(line[7:])
            picks, labelled = d.get("picks", []), d.get("labelled", [])
    return picks, labelled


def compare(path, subset=None, trials=2000, seed=2024):
    header, rows = load(path)
    gi = header.index(GOAL) if GOAL in header else len(header) - 1
    goals = {}
    for n, r in enumerate(rows):
        if subset is not None and n not in subset:
            continue
        g = to_num(r[gi]) if gi < len(r) else None
        if g is not None:
            goals[n] = g
    if not goals:
        print("No usable rows.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": -1}))
        return
    picks, labelled = get_picks(path, subset)
    pick = None
    for n in picks:
        if n in goals:
            pick = n
            break
    if pick is None:
        pick = min(goals, key=lambda n: (goals[n], n))
    vp = goals[pick]
    best_row = min(goals, key=lambda n: (goals[n], n))
    vb = goals[best_row]

    rng = random.Random(seed)
    ids = list(goals)
    k = min(12, len(ids))
    mins = sorted(min(goals[n] for n in rng.sample(ids, k)) for _ in range(trials))
    vr = mins[len(mins) // 2]
    lo = mins[int(0.05 * len(mins))]
    hi = mins[int(0.95 * len(mins)) - 1]
    p_hit_best = sum(1 for m in mins if m <= vb) / len(mins)

    # ties
    tie_pr = lo <= vp <= hi
    tie_pb = vp <= vb
    tie_rb = p_hit_best >= 0.05

    items = {"picker": vp, "random": vr, "best": vb}
    ties = {frozenset(("picker", "random")): tie_pr,
            frozenset(("picker", "best")): tie_pb,
            frozenset(("random", "best")): tie_rb}
    order = sorted(items, key=lambda x: (items[x], x != "best"))
    ranks = {}
    rank = 0
    group = []
    for name in order:
        if group and all(ties[frozenset((name, g))] for g in group):
            ranks[name] = rank
            group.append(name)
        else:
            if group:
                rank += 1
            ranks[name] = rank
            group = [name]

    print(f"Picker looked at {len(labelled)} bills and chose row {pick} (bill {vp:.4g}).")
    print(f"Random 12 configs: typical best-of-12 bill {vr:.4g} "
          f"(5th-95th percentile {lo:.4g} to {hi:.4g}).")
    print(f"Cheapest config ever seen: row {best_row}, bill {vb:.4g}.")
    print(f"Picker vs random: {'indistinguishable' if tie_pr else ('picker cheaper' if vp < lo else 'random cheaper')}.")
    print(f"Picker vs best: {'same' if tie_pb else 'best is cheaper'}.")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    subset = None
    if len(sys.argv) > 2:
        subset = set()
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    subset.add(int(p))
                except ValueError:
                    pass
    compare(sys.argv[1], subset)


if __name__ == "__main__":
    main()
