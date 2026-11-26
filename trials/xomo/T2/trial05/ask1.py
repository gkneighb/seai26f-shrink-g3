import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [[c.strip() for c in r] for r in rows[1:] if r]
    return header, data


def goal_cols(header):
    return [i for i, h in enumerate(header) if h and h[0].isupper() and h[-1] in "+-"]


def to_float(s):
    try:
        return float(s)
    except ValueError:
        return None


def score_rows(header, data, candidates):
    gcols = goal_cols(header)
    vals = {}
    for idx in candidates:
        r = data[idx]
        v = []
        for c in gcols:
            x = to_float(r[c]) if c < len(r) and r[c] != "?" else None
            if x is None:
                v = None
                break
            v.append(x)
        if v is not None:
            vals[idx] = v
    if not vals:
        return [], gcols
    lo = [min(v[k] for v in vals.values()) for k in range(len(gcols))]
    hi = [max(v[k] for v in vals.values()) for k in range(len(gcols))]
    scored = []
    for idx, v in vals.items():
        tot = 0.0
        for k, c in enumerate(gcols):
            span = hi[k] - lo[k]
            n = (v[k] - lo[k]) / span if span else 0.0
            if header[c].endswith("+"):
                n = 1 - n
            tot += n * n
        scored.append((tot / len(gcols)) ** 0.5 if False else (tot / len(gcols)) ** 0.5)
        scored[-1] = (scored[-1], idx)
    scored.sort()
    return scored, gcols


def main():
    path = sys.argv[1]
    header, data = load(path)
    candidates = list(range(len(data)))
    if len(sys.argv) > 2:
        sel = []
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                if p.isdigit() and int(p) < len(data):
                    sel.append(int(p))
        if sel:
            candidates = sel
    scored, gcols = score_rows(header, data, candidates)
    top = scored[:5]
    print("Best plans (lowest normalized distance to ideal across all goals):")
    for s, idx in top:
        goals = ", ".join(f"{header[c]}={data[idx][c]}" for c in gcols)
        print(f"row {idx}: score={s:.4f}  {goals}")
    print("RESULT " + json.dumps({"best": [idx for _, idx in top]}))


if __name__ == "__main__":
    main()
