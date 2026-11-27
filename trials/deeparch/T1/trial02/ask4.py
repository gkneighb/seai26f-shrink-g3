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


def run(path):
    header, rows = load(path)
    gi = len(header) - 1
    feats = [i for i, h in enumerate(header[:-1]) if not h.endswith("X")]
    hist_goals = []
    stats = {i: {} for i in feats}  # col -> value -> [sum, n]
    flagged = []
    warmup = 10
    k = 3.0
    for idx, row in enumerate(rows):
        if len(row) < len(header):
            row = row + ["?"] * (len(header) - len(row))
        if len(hist_goals) >= warmup:
            mu = sum(hist_goals) / len(hist_goals)
            s = sorted(hist_goals)
            thr = s[max(0, int(0.25 * len(s)) - 1)]
            dev = 0.0
            cnt = 0
            for i in feats:
                v = row[i]
                if v == "?":
                    continue
                st = stats[i].get(v)
                if st and st[1] > 0:
                    m = (st[0] + k * mu) / (st[1] + k)
                    dev += m - mu
                    cnt += 1
            pred = mu + (dev / cnt if cnt else 0.0) * 1.5
            if pred <= thr:
                flagged.append(idx)
        g = parse_goal(row[gi])
        if g is not None:
            hist_goals.append(g)
            for i in feats:
                v = row[i]
                if v == "?":
                    continue
                st = stats[i].setdefault(v, [0.0, 0])
                st[0] += g
                st[1] += 1
    print("Rows seen: %d; flagged as likely cheap: %d" % (len(rows), len(flagged)))
    print("Flagged rows: %s" % flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    run(sys.argv[1])
