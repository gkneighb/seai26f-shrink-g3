import sys
import json
import math
from ask1 import load, goal_indices, to_num
from ask2 import input_columns, column_kinds, distance

MIN_HISTORY = 8
K = 5
QUANTILE = 0.25


def goal_values(header, data, gi, r):
    row = data[r]
    v = [to_num(row[i]) if i < len(row) else None for i in gi]
    return v if all(x is not None for x in v) else None


def history_scores(header, gi, hist):
    """hist: {row: goal vector}. Normalise using only these rows."""
    lo = [min(v[k] for v in hist.values()) for k in range(len(gi))]
    hi = [max(v[k] for v in hist.values()) for k in range(len(gi))]
    out = {}
    for r, v in hist.items():
        d = 0.0
        for k, g in enumerate(gi):
            span = hi[k] - lo[k]
            n = (v[k] - lo[k]) / span if span else 0.0
            if header[g].endswith("+"):
                n = 1 - n
            d += n * n
        out[r] = math.sqrt(d / len(gi))
    return out


def run(header, data):
    gi = goal_indices(header)
    cols = input_columns(header)
    hist = {}
    flagged = []
    for t in range(len(data)):
        if len(hist) >= MIN_HISTORY:
            scores = history_scores(header, gi, hist)
            kinds = column_kinds(header, data[:t + 1], cols)
            ranked = sorted((distance(data[t], data[r], kinds), r) for r in hist)
            near = ranked[:K]
            ws = [1.0 / (d + 1e-6) for d, _ in near]
            pred = sum(w * scores[r] for w, (_, r) in zip(ws, near)) / sum(ws)
            ss = sorted(scores.values())
            idx = max(0, int(math.ceil(QUANTILE * len(ss))) - 1)
            if pred <= ss[idx]:
                flagged.append(t)
        v = goal_values(header, data, gi, t)
        if v is not None:
            hist[t] = v
    return flagged


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, data = load(sys.argv[1])
    flagged = run(header, data)
    print("Rows flagged on arrival as likely top-quarter plans "
          "(predicted from similar earlier plans only):")
    print(" ".join(str(r) for r in flagged) if flagged else "none")
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
