import csv
import json
import sys


def parse_header(header):
    cols = []
    for i, name in enumerate(header):
        name = name.strip()
        if name.endswith("X"):
            role = "ignore"
        elif name.endswith("+"):
            role = "goal+"
        elif name.endswith("-"):
            role = "goal-"
        else:
            role = "input"
        numeric = name[:1].isupper()
        cols.append((i, name, role, numeric))
    return cols


def to_num(v):
    v = v.strip()
    if v == "?" or v == "":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def goal_scores(goal_vals, signs):
    """goal_vals: list of lists (may contain None). Return score per row, lower is better."""
    ng = len(signs)
    lo = [None] * ng
    hi = [None] * ng
    for g in goal_vals:
        for j, v in enumerate(g):
            if v is None:
                continue
            lo[j] = v if lo[j] is None else min(lo[j], v)
            hi[j] = v if hi[j] is None else max(hi[j], v)
    out = []
    for g in goal_vals:
        s = 0.0
        c = 0
        for j, v in enumerate(g):
            if v is None:
                continue
            rng = hi[j] - lo[j]
            n = (v - lo[j]) / rng if rng > 0 else 0.0
            if signs[j] > 0:
                n = 1 - n
            s += n
            c += 1
        out.append(s / c if c else 0.5)
    return out


def run(path):
    header, rows = load(path)
    cols = parse_header(header)
    inputs = [c for c in cols if c[2] == "input"]
    goals = [c for c in cols if c[2].startswith("goal")]
    signs = [1 if c[2] == "goal+" else -1 for c in goals]

    feats = []
    gvals = []
    flagged = []
    lo = {}
    hi = {}
    WARM = 20
    K = 7

    for idx, r in enumerate(rows):
        x = []
        for (i, name, role, numeric) in inputs:
            v = r[i].strip() if i < len(r) else "?"
            if numeric:
                x.append(to_num(v))
            else:
                x.append(None if v in ("?", "") else v)

        if len(feats) >= WARM:
            scores = goal_scores(gvals, signs)
            ss = sorted(scores)
            thr = ss[max(0, int(0.25 * len(ss)) - 1)]
            dists = []
            for h, sc in zip(feats, scores):
                d = 0.0
                n = 0
                for j, (a, b) in enumerate(zip(x, h)):
                    if a is None or b is None:
                        continue
                    if inputs[j][3]:
                        rng = hi[j] - lo[j]
                        dd = abs(a - b) / rng if rng > 0 else 0.0
                    else:
                        dd = 0.0 if a == b else 1.0
                    d += dd * dd
                    n += 1
                d = (d / n) ** 0.5 if n else 1.0
                dists.append((d, sc))
            dists.sort(key=lambda t: t[0])
            nb = dists[:K]
            wsum = sum(1.0 / (d + 0.05) for d, _ in nb)
            pred = sum(sc / (d + 0.05) for d, sc in nb) / wsum
            top_frac = sum(1 for _, sc in nb if sc <= thr) / len(nb)
            ss_mid = ss[min(len(ss) - 1, int(0.3 * len(ss)))]
            if pred <= ss_mid or top_frac >= 0.5:
                flagged.append(idx)

        # reveal row
        feats.append(x)
        gvals.append([to_num(r[c[0]]) if c[0] < len(r) else None for c in goals])
        for j, v in enumerate(x):
            if v is not None and inputs[j][3]:
                lo[j] = v if j not in lo else min(lo[j], v)
                hi[j] = v if j not in hi else max(hi[j], v)

    print("Rows processed: %d" % len(rows))
    print("Rows flagged as likely top-quarter plans: %d" % len(flagged))
    print("Flagged rows: %s" % flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    run(sys.argv[1])


if __name__ == "__main__":
    main()
