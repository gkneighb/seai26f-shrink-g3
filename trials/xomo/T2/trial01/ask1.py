import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [r for r in rows[1:] if any(c.strip() for c in r)]
    return header, data


def goal_indexes(header):
    return [i for i, h in enumerate(header) if h.endswith("-") or h.endswith("+")]


def to_num(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def score_rows(header, data, candidates):
    goals = goal_indexes(header)
    vals = {}
    for n in candidates:
        r = data[n]
        v = []
        ok = True
        for g in goals:
            x = to_num(r[g]) if g < len(r) else None
            if x is None:
                ok = False
                break
            v.append(x)
        if ok:
            vals[n] = v
    if not vals:
        return []
    lo = [min(v[k] for v in vals.values()) for k in range(len(goals))]
    hi = [max(v[k] for v in vals.values()) for k in range(len(goals))]
    scored = []
    for n, v in vals.items():
        tot = 0.0
        for k, g in enumerate(goals):
            span = hi[k] - lo[k]
            z = (v[k] - lo[k]) / span if span > 0 else 0.0
            if header[g].endswith("+"):
                z = 1 - z
            tot += z * z
        d = (tot / len(goals)) ** 0.5
        scored.append((d, n))
    scored.sort()
    return scored


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, data = load(sys.argv[1])
    if len(sys.argv) > 2:
        cands = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
        cands = [c for c in cands if 0 <= c < len(data)]
    else:
        cands = list(range(len(data)))
    scored = score_rows(header, data, cands)
    top = scored[:5]
    goals = goal_indexes(header)
    print("Best plans: closest to the ideal (minimum effort, months, defects, risk) "
          "after normalising each goal to 0..1 (lower distance is better).")
    for d, n in top:
        gs = ", ".join(f"{header[g]}={data[n][g]}" for g in goals)
        print(f"row {n}: distance={d:.4f}  {gs}")
    print("RESULT " + json.dumps({"best": [n for _, n in top]}))


if __name__ == "__main__":
    main()
