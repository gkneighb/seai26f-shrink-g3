import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [r for r in rows[1:] if any(c.strip() for c in r)]
    return header, data


def to_num(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def analyse(path, subset=None):
    header, data = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("-") or h.endswith("+")]
    goals = [i for i in goals if not header[i].endswith("X")]
    cand = []
    for n, r in enumerate(data):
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
            cand.append((n, vals))
    if not cand:
        return header, goals, []
    lo = [min(c[1][k] for c in cand) for k in range(len(goals))]
    hi = [max(c[1][k] for c in cand) for k in range(len(goals))]
    scored = []
    for n, vals in cand:
        s = 0.0
        for k, i in enumerate(goals):
            rng = hi[k] - lo[k]
            x = (vals[k] - lo[k]) / rng if rng else 0.0
            if header[i].endswith("+"):
                x = 1 - x
            s += x * x
        scored.append((s / len(goals), n, vals))
    scored.sort()
    return header, goals, scored


def main():
    path = sys.argv[1]
    subset = None
    if len(sys.argv) > 2:
        try:
            subset = set(int(a.strip(",[]")) for a in sys.argv[2:] if a.strip(",[]"))
        except ValueError:
            subset = None
    header, goals, scored = analyse(path, subset)
    top = scored[:5]
    print("Best plans (lowest normalised distance to ideal across effort, months, defects, risk):")
    print("row\tscore\t" + "\t".join(header[i] for i in goals))
    for s, n, vals in top:
        print(f"{n}\t{s:.4f}\t" + "\t".join(f"{v:g}" for v in vals))
    print("RESULT " + json.dumps({"best": [n for _, n, _ in top]}))


if __name__ == "__main__":
    main()
