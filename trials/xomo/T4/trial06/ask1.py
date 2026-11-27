import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if r]
    return header, rows


def to_num(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def analyse(path, subset=None):
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("-") or h.endswith("+")]
    data = {}
    for n, r in enumerate(rows):
        if subset is not None and n not in subset:
            continue
        vals = []
        ok = True
        for i in goals:
            v = to_num(r[i]) if i < len(r) else None
            if v is None:
                ok = False
                break
            vals.append(v)
        if ok:
            data[n] = vals
    if not data:
        return header, goals, [], {}
    lo = [min(v[k] for v in data.values()) for k in range(len(goals))]
    hi = [max(v[k] for v in data.values()) for k in range(len(goals))]
    scores = {}
    for n, v in data.items():
        tot = 0.0
        for k, i in enumerate(goals):
            rng = hi[k] - lo[k]
            x = (v[k] - lo[k]) / rng if rng > 0 else 0.0
            if header[i].endswith("+"):
                x = 1 - x
            tot += x * x
        scores[n] = (tot / len(goals)) ** 0.5
    order = sorted(scores, key=lambda n: scores[n])
    return header, goals, order, {n: data[n] for n in data}, scores


def main():
    path = sys.argv[1]
    subset = None
    if len(sys.argv) > 2:
        subset = set()
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    subset.add(int(p))
                except ValueError:
                    pass
    res = analyse(path, subset)
    header, goals, order = res[0], res[1], res[2]
    best = order[:5]
    if order:
        data, scores = res[3], res[4]
        print("Plans closest to the ideal on effort, months, defects and risk together")
        print("(score 0 = best on all four, 1 = worst on all):")
        print("row\tscore\t" + "\t".join(header[i] for i in goals))
        for n in best:
            print(f"{n}\t{scores[n]:.3f}\t" + "\t".join(f"{v:g}" for v in data[n]))
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main()
