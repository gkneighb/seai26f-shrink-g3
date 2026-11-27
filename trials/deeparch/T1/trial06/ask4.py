import csv
import json
import sys


def to_float(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def run(path):
    header, rows = load(path)
    goal_idx = header.index("Aws-theano-")
    feat_idx = [i for i, h in enumerate(header)
                if i != goal_idx and not h.endswith("X")]
    seen = []  # (features, goal)
    lo = {}
    hi = {}
    flagged = []
    K = 5
    WARM = 8

    def dist(a, b):
        d = 0.0
        n = 0
        for i in feat_idx:
            x, y = a[i], b[i]
            if x == "?" or y == "?":
                d += 0.5
                n += 1
                continue
            fx, fy = to_float(x), to_float(y)
            if fx is not None and fy is not None:
                rng = hi.get(i, 0) - lo.get(i, 0)
                d += abs(fx - fy) / rng if rng > 0 else 0.0
            else:
                d += 0.0 if x == y else 1.0
            n += 1
        return d / max(n, 1)

    for n, row in enumerate(rows):
        if len(row) < len(header):
            row = row + ["?"] * (len(header) - len(row))
        if len(seen) >= WARM:
            goals = sorted(g for _, g in seen)
            thr = goals[max(0, int(0.25 * len(goals)) - 1)]
            ds = sorted(((dist(row, f), g) for f, g in seen), key=lambda t: t[0])[:K]
            wsum = 0.0
            psum = 0.0
            for d, g in ds:
                w = 1.0 / (d + 1e-3)
                wsum += w
                psum += w * g
            pred = psum / wsum
            if pred <= thr:
                flagged.append(n)
        # now reveal goal
        g = to_float(row[goal_idx])
        if g is not None:
            seen.append((row, g))
        for i in feat_idx:
            v = to_float(row[i])
            if v is not None:
                lo[i] = v if i not in lo else min(lo[i], v)
                hi[i] = v if i not in hi else max(hi[i], v)

    print("Rows processed: %d" % len(rows))
    print("Flagged %d rows as likely cheap (predicted in best quarter of bills)."
          % len(flagged))
    print("Flagged rows: %s" % flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    run(sys.argv[1])
