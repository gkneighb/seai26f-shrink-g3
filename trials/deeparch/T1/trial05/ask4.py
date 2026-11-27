import csv
import json
import sys


def parse(v):
    v = v.strip()
    if v == "?" or v == "":
        return None
    try:
        return float(v)
    except ValueError:
        return v


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [row for row in r if row]
    return header, rows


def run(path):
    header, rows = load(path)
    ncol = len(header)
    goal_idx = ncol - 1
    feat_idx = [i for i in range(ncol - 1) if not header[i].endswith("X")]
    lo = {i: None for i in feat_idx}
    hi = {i: None for i in feat_idx}
    hist = []  # (features, goal)
    goals = []
    flagged = []
    k = 5
    warm = 8

    for n, raw in enumerate(rows):
        vals = [parse(c) for c in raw] + [None] * (ncol - len(raw))
        feats = {i: vals[i] for i in feat_idx}
        for i, v in feats.items():
            if isinstance(v, float):
                lo[i] = v if lo[i] is None else min(lo[i], v)
                hi[i] = v if hi[i] is None else max(hi[i], v)

        if len(goals) >= warm:
            sg = sorted(goals)
            thr = sg[int(0.25 * (len(sg) - 1))]
            dists = []
            for hf, g in hist:
                d = 0.0
                for i in feat_idx:
                    a, b = feats[i], hf[i]
                    if a is None or b is None:
                        d += 0.5
                    elif isinstance(a, float) and isinstance(b, float):
                        rng = (hi[i] - lo[i]) if hi[i] is not None else 0
                        d += abs(a - b) / rng if rng > 0 else 0.0
                    else:
                        d += 0.0 if a == b else 1.0
                dists.append((d, g))
            dists.sort(key=lambda x: x[0])
            near = dists[:k]
            wsum = 0.0
            psum = 0.0
            for d, g in near:
                w = 1.0 / (d + 0.05)
                wsum += w
                psum += w * g
            pred = psum / wsum
            if pred <= thr:
                flagged.append(n)

        g = vals[goal_idx]
        if isinstance(g, float):
            goals.append(g)
            hist.append((feats, g))

    print(f"Rows processed: {len(rows)}")
    print(f"Flagged {len(flagged)} configs as likely cheap (best quarter by predicted bill).")
    print("Flagged rows:", flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    run(sys.argv[1])
