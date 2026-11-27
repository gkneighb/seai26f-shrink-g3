import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def parse_goal(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def run(path, extra=None):
    header, rows = load(path)
    goal_idx = [i for i, h in enumerate(header) if h.endswith("-") or h.endswith("+")]
    gi = goal_idx[-1] if goal_idx else len(header) - 1
    feats = [i for i, h in enumerate(header)
             if i not in goal_idx and not h.endswith("X")]

    seen_goals = []
    # stats[f][value] = [count, sum of goals]
    stats = {f: {} for f in feats}
    flagged = []
    warmup = 10
    k = 2.0  # shrinkage

    for n, row in enumerate(rows):
        # decide before looking at goal
        if len(seen_goals) >= warmup:
            g_mean = sum(seen_goals) / len(seen_goals)
            sg = sorted(seen_goals)
            thr = sg[max(0, int(len(sg) * 0.25) - 1)]
            pred = 0.0
            for f in feats:
                v = row[f] if f < len(row) else "?"
                if v == "?":
                    continue
                s = stats[f].get(v)
                if s:
                    pred += (s[1] / s[0] - g_mean) * s[0] / (s[0] + k)
            if g_mean + pred <= thr:
                flagged.append(n)
        # then learn
        g = parse_goal(row[gi]) if gi < len(row) else None
        if g is not None:
            seen_goals.append(g)
            for f in feats:
                v = row[f] if f < len(row) else "?"
                if v == "?":
                    continue
                s = stats[f].setdefault(v, [0, 0.0])
                s[0] += 1
                s[1] += g

    print("Rows seen: %d, flagged as likely cheap: %d" % (len(rows), len(flagged)))
    print("Flagged rows: %s" % flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2:])
