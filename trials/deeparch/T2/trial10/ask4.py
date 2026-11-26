import sys
import json

from ask1 import load, parse_goal
from ask2 import feature_matrix, build_model, normalize, predict

MIN_PRIOR = 8
K = 5
QUARTER = 0.25


def flag_rows(header, rows):
    goals = dict(parse_goal(header, rows))
    _, raw = feature_matrix(header, rows)
    flagged = []
    seen = []  # indices of earlier rows with known goals
    for t in range(len(rows)):
        if len(seen) >= MIN_PRIOR:
            means, stds = build_model(raw, seen)
            train = [(normalize(raw[i], means, stds), goals[i]) for i in seen]
            x = normalize(raw[t], means, stds)
            g = predict(x, train, k=min(K, len(train)))
            ys = sorted(goals[i] for i in seen)
            thr = ys[int(QUARTER * (len(ys) - 1))]
            if g <= thr:
                flagged.append(t)
        if t in goals:
            seen.append(t)
    return flagged


def main():
    path = sys.argv[1]
    header, rows = load(path)
    flagged = flag_rows(header, rows) if rows else []
    print("Rows flagged as likely cheap (best quarter of bills) as they arrived:")
    for t in flagged:
        print("  row %d" % t)
    print("Total flagged: %d of %d" % (len(flagged), len(rows)))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
