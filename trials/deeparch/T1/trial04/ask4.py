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


def run(path, show=None):
    header, rows = load(path)
    goal_idx = header.index("Aws-theano-")
    feat = [i for i, h in enumerate(header)
            if i != goal_idx and not h.endswith("X")]
    stats = {i: {} for i in feat}
    gsum, gcnt = 0.0, 0
    goals = []
    preds = []
    flagged = []
    k = 2.0
    warm = 20

    for n, row in enumerate(rows):
        # predict before seeing goal
        pred = None
        if gcnt >= 5:
            gm = gsum / gcnt
            vals = []
            for i in feat:
                v = row[i].strip() if i < len(row) else "?"
                if v == "?":
                    continue
                s, c = stats[i].get(v, (0.0, 0))
                vals.append((s + k * gm) / (c + k))
            if vals:
                pred = sum(vals) / len(vals)
        if pred is not None and len(preds) >= warm and goals:
            ps = sorted(preds)
            thr = ps[max(0, int(0.25 * len(ps)) - 1)]
            if pred <= thr:
                flagged.append(n)
        if pred is not None:
            preds.append(pred)
        # learn
        g = parse_goal(row[goal_idx]) if goal_idx < len(row) else None
        if g is not None:
            goals.append(g)
            gsum += g
            gcnt += 1
            for i in feat:
                v = row[i].strip() if i < len(row) else "?"
                if v == "?":
                    continue
                s, c = stats[i].get(v, (0.0, 0))
                stats[i][v] = (s + g, c + 1)

    print("Rows seen: %d; flagged as likely cheap: %d" % (len(rows), len(flagged)))
    print("Flagged rows: %s" % flagged)
    return flagged


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        sys.exit(1)
    fl = run(sys.argv[1], sys.argv[2:])
    print("RESULT " + json.dumps({"flagged": fl}))
