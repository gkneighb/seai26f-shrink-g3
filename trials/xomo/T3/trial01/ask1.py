import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [r for r in rows[1:] if any(c.strip() for c in r)]
    return header, data


def score_rows(header, data, allowed=None):
    goals = [i for i, h in enumerate(header) if h.endswith("-") or h.endswith("+")]
    goals = [i for i in goals if not header[i].endswith("X")]
    vals = {}
    for n, r in enumerate(data):
        if allowed is not None and n not in allowed:
            continue
        try:
            v = []
            for i in goals:
                s = r[i].strip()
                if s == "?" or s == "":
                    raise ValueError
                v.append(float(s))
            vals[n] = v
        except (ValueError, IndexError):
            continue
    if not vals:
        return [], goals, vals
    lo = [min(v[k] for v in vals.values()) for k in range(len(goals))]
    hi = [max(v[k] for v in vals.values()) for k in range(len(goals))]
    scored = []
    for n, v in vals.items():
        d = 0.0
        for k, i in enumerate(goals):
            rng = hi[k] - lo[k] or 1.0
            x = (v[k] - lo[k]) / rng
            if header[i].endswith("+"):
                x = 1 - x
            d += x * x
        scored.append((d ** 0.5 / len(goals) ** 0.5, n))
    scored.sort()
    return scored, goals, vals


def main():
    path = sys.argv[1]
    allowed = None
    if len(sys.argv) > 2:
        try:
            allowed = set(int(a) for a in sys.argv[2:])
        except ValueError:
            allowed = None
    header, data = load(path)
    scored, goals, vals = score_rows(header, data, allowed)
    top = scored[:5]
    print("Best plans (closest to ideal on effort, months, defects, risk together; 0 = ideal):")
    for d, n in top:
        g = ", ".join(f"{header[i]}={vals[n][k]:g}" for k, i in enumerate(goals))
        print(f"row {n}: distance={d:.3f}  {g}")
    print("RESULT " + json.dumps({"best": [n for _, n in top]}))


if __name__ == "__main__":
    main()
