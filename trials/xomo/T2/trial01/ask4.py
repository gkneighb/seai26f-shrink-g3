import sys
import json

from ask1 import load, goal_indexes, to_num, score_rows
from ask2 import feature_indexes, build_features, row_vec, dist


def run(header, data, k=5, warmup=8, frac=0.25):
    goals = goal_indexes(header)
    feats = feature_indexes(header, set(goals))
    flagged = []
    hist = []  # row numbers with complete goals
    for n in range(len(data)):
        if len(hist) >= warmup:
            scored = score_rows(header, data, hist)
            ds = sorted(d for d, _ in scored)
            thr = ds[max(0, int(len(ds) * frac) - 1)]
            cols = build_features(header, data[:n], feats)
            v = row_vec(data[n], cols)
            sc = {m: d for d, m in scored}
            near = sorted((dist(v, row_vec(data[m], cols)), m) for m in sc)[:k]
            ws = [1.0 / (d + 1e-6) for d, _ in near]
            pred = sum(w * sc[m] for w, (_, m) in zip(ws, near)) / sum(ws)
            if pred <= thr:
                flagged.append(n)
        r = data[n]
        if all(g < len(r) and to_num(r[g]) is not None for g in goals):
            hist.append(n)
    return flagged


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, data = load(sys.argv[1])
    flagged = run(header, data)
    print("Rows flagged on arrival as likely top-quarter plans (predicted from the "
          "most similar earlier plans' normalised goal distance):")
    print(", ".join(map(str, flagged)) if flagged else "none")
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
