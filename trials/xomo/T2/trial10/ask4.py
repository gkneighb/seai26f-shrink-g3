import sys
import json

from ask1 import load, score_rows, goal_columns, to_num
from ask2 import feature_columns, build_ranges, distance, cell


def run(path, k=5, warmup=10):
    header, data = load(path)
    gcols = goal_columns(header)
    feats = feature_columns(header)
    flagged = []
    seen = []
    for r in range(len(data)):
        if len(seen) >= warmup:
            _, scores = score_rows(header, data, seen)
            vals = sorted(scores.values())
            thr = vals[max(0, int(len(vals) * 0.25) - 1)]
            ranges = build_ranges(header, data, feats, seen)
            dists = sorted(
                (distance(header, data[r], data[t], feats, ranges), t) for t in seen
            )[:k]
            w = [1.0 / (d + 1e-6) for d, _ in dists]
            pred = sum(wi * scores[t] for wi, (_, t) in zip(w, dists)) / sum(w)
            if pred <= thr:
                flagged.append(r)
        row = data[r]
        if any(to_num(cell(row, i)) is not None for i in gcols):
            seen.append(r)
    return flagged, len(data)


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    flagged, n = run(sys.argv[1])
    print(f"Processed {n} arriving plans in file order; flagged {len(flagged)} as likely top-quarter.")
    print("Each flag was decided before seeing the plan's goals, using nearest neighbours")
    print("among earlier plans (scored by closeness to the ideal on all four goals).")
    print("Flagged rows: " + ", ".join(map(str, flagged)))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
