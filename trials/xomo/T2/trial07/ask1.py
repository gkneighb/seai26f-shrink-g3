import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [[c.strip() for c in r] for r in rd if r]
    return header, rows


def goal_indices(header):
    return [i for i, h in enumerate(header) if h.endswith("-") or h.endswith("+")]


def score_rows(header, rows):
    gi = goal_indices(header)
    vals = {}
    for n, r in enumerate(rows):
        v = []
        ok = True
        for i in gi:
            try:
                x = float(r[i])
            except (ValueError, IndexError):
                ok = False
                break
            v.append(x)
        if ok:
            vals[n] = v
    lo = [min(v[k] for v in vals.values()) for k in range(len(gi))]
    hi = [max(v[k] for v in vals.values()) for k in range(len(gi))]
    scores = {}
    for n, v in vals.items():
        tot = 0.0
        for k, i in enumerate(gi):
            span = (hi[k] - lo[k]) or 1.0
            d = (v[k] - lo[k]) / span
            if header[i].endswith("+"):
                d = 1 - d
            tot += d * d
        scores[n] = (tot / len(gi)) ** 0.5
    return gi, vals, scores


def main():
    path = sys.argv[1]
    header, rows = load(path)
    gi, vals, scores = score_rows(header, rows)
    cand = list(scores)
    if len(sys.argv) > 2:
        want = set()
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    want.add(int(p))
                except ValueError:
                    pass
        sub = [n for n in cand if n in want]
        if sub:
            cand = sub
    ranked = sorted(cand, key=lambda n: (scores[n], n))
    top = ranked[:5]
    print("Plans closest to the ideal on effort, months, defects and risk together")
    print("(each goal scaled 0..1 across all rows; score = distance from the ideal, lower is better)")
    for n in top:
        g = ", ".join("%s=%s" % (header[i], rows[n][i]) for i in gi)
        print("row %d: score %.4f; %s" % (n, scores[n], g))
    print("RESULT " + json.dumps({"best": top}))


if __name__ == "__main__":
    main()
