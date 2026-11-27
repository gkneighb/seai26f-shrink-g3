import sys
import csv
import json
import random


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def to_float(x):
    try:
        return float(x)
    except Exception:
        return None


def build(header, rows):
    ignore = [h.endswith("X") for h in header]
    goal_idx = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    feat_idx = [i for i, h in enumerate(header)
                if i not in goal_idx and not ignore[i] and h[:1].isupper()]
    data = [[to_float(r[i]) if i < len(r) else None for i in range(len(header))] for r in rows]
    goals = []
    for d in data:
        s = 0.0
        for i in goal_idx:
            v = d[i] if d[i] is not None else 0.0
            s += v if header[i].endswith("+") else -v
        goals.append(s)
    return data, feat_idx, goals


def heuristic(header, data, feat_idx):
    names = ["LOC_method", "CYCLO_method", "CC_method", "MAXNESTING_method",
             "NOLV_method", "ATFD_method", "FDP_method", "CFNAMM_method",
             "CINT_method", "FANOUT_method"]
    cols = [header.index(n) for n in names if n in header]
    if not cols:
        cols = feat_idx
    score = [0.0] * len(data)
    for c in cols:
        vals = [d[c] for d in data if d[c] is not None]
        if not vals:
            continue
        m = sorted(vals)[len(vals) // 2]
        mean = sum(vals) / len(vals)
        sd = (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5 or 1.0
        for k, d in enumerate(data):
            v = d[c] if d[c] is not None else m
            score[k] += (v - mean) / sd
    return score


def rank_of(value, allvals):
    return len({v for v in allvals if v > value})


def main():
    path = sys.argv[1]
    header, rows = load(path)
    data, feat_idx, goals = build(header, rows)
    cand = list(range(len(rows)))
    if len(sys.argv) > 2:
        sel = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
        sel = [s for s in sel if 0 <= s < len(rows)]
        if sel:
            cand = sel
    h = heuristic(header, data, feat_idx)
    order = sorted(cand, key=lambda k: -h[k])
    looked = order[:12]
    pick = max(looked, key=lambda k: (goals[k], h[k]))
    rng = random.Random(1)
    rnd = rng.sample(cand, min(12, len(cand)))
    rnd_best = max(rnd, key=lambda k: goals[k])
    allvals = [goals[k] for k in cand]
    best_val = max(allvals)
    r_pick = rank_of(goals[pick], allvals)
    r_rand = rank_of(goals[rnd_best], allvals)
    r_best = rank_of(best_val, allvals)
    print(f"Rows considered: {len(cand)}; goal score = sum of Is_LM+ and Is_FE+ (max 2).")
    print(f"My picker inspected 12 rows ranked by a smell heuristic and chose row {pick} "
          f"(score {goals[pick]}, rank {r_pick}).")
    print(f"Best of 12 random rows: row {rnd_best} (score {goals[rnd_best]}, rank {r_rand}).")
    print(f"Best row in the codebase has score {best_val} (rank {r_best}).")
    print("RESULT " + json.dumps({"ranks": {"picker": r_pick, "random": r_rand, "best": r_best},
                                  "pick": pick}))


if __name__ == "__main__":
    main()
