import csv
import json
import random
import sys


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def parse_roles(header):
    goals, feats = [], []
    for i, name in enumerate(header):
        if name.endswith("X"):
            continue
        if name.endswith("-") or name.endswith("+"):
            goals.append((i, name, name.endswith("+")))
        else:
            feats.append(i)
    return goals, feats


def to_float(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def pick_rows(pool, feats, rows, goal_idx, budget=12, seed=1):
    """Look at goals of at most `budget` rows; return (chosen row, looked-at list)."""
    rng = random.Random(seed)
    first = min(6, budget)
    looked = rng.sample(pool, min(first, len(pool)))
    seen = set(looked)
    best = min(looked, key=lambda r: to_float(rows[r][goal_idx]))

    def dist(a, b):
        return sum(1 for j in feats if rows[a][j] != rows[b][j])

    rest = [r for r in pool if r not in seen]
    rest.sort(key=lambda r: (dist(r, best), r))
    for r in rest[: budget - len(looked)]:
        looked.append(r)
    chosen = min(looked, key=lambda r: to_float(rows[r][goal_idx]))
    return chosen, looked


def dense_ranks(values):
    uniq = sorted(set(values.values()))
    return {k: uniq.index(v) for k, v in values.items()}


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goals, feats = parse_roles(header)
    gi, gname, maximise = goals[0]
    sign = -1.0 if maximise else 1.0

    # internal: make goal "lower is better"
    valid = [i for i, r in enumerate(rows) if len(r) > gi and to_float(r[gi]) is not None]
    if len(sys.argv) > 2:
        wanted = set()
        for a in sys.argv[2:]:
            try:
                wanted.add(int(a))
            except ValueError:
                pass
        valid = [i for i in valid if i in wanted]
    if not valid:
        print("No usable rows.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": None}))
        return

    # use sign-adjusted copies
    adj = [list(r) for r in rows]
    for i in valid:
        adj[i][gi] = str(sign * to_float(rows[i][gi]))

    chosen, looked = pick_rows(valid, feats, adj, gi)
    rng = random.Random(987654)
    rand = rng.sample(valid, min(12, len(valid)))
    rand_best = min(rand, key=lambda r: sign * to_float(rows[r][gi]) if False else to_float(adj[r][gi]))
    true_best = min(valid, key=lambda r: to_float(adj[r][gi]))

    val = {
        "picker": to_float(adj[chosen][gi]),
        "random": to_float(adj[rand_best][gi]),
        "best": to_float(adj[true_best][gi]),
    }
    ranks = dense_ranks(val)

    def raw(r):
        return to_float(rows[r][gi])

    print("Goal: %s (%s)" % (gname, "higher is better" if maximise else "lower is better"))
    print("Rows considered: %d" % len(valid))
    print("My picker looked at %d rows and chose row %d: %s = %g"
          % (len(looked), chosen, gname, raw(chosen)))
    print("Best of 12 random configs: row %d: %s = %g" % (rand_best, gname, raw(rand_best)))
    print("Cheapest config ever seen: row %d: %s = %g" % (true_best, gname, raw(true_best)))
    gap = abs(raw(chosen) - raw(true_best))
    print("My pick is %g away from the best known." % gap)
    if ranks["picker"] < ranks["random"]:
        print("My pick beat the random dozen.")
    elif ranks["picker"] == ranks["random"]:
        print("My pick is no different from the random dozen.")
    else:
        print("The random dozen did better than my pick.")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": chosen}))


if __name__ == "__main__":
    main()
