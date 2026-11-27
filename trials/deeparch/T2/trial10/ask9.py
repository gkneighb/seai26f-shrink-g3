import sys
import json

from ask1 import load, parse_goal
from ask2 import feature_matrix, build_model, normalize, predict


def strange_rows(header, rows, k=5, top=5):
    goals = dict(parse_goal(header, rows))
    idx = list(goals.keys())
    if len(idx) < 2:
        return [], {}
    _, raw = feature_matrix(header, rows)
    means, stds = build_model(raw, idx)
    X = {i: normalize(raw[i], means, stds) for i in idx}
    train_all = [(X[i], goals[i], i) for i in idx]
    resid = {}
    for t in idx:
        tr = [(z, y) for z, y, i in train_all if i != t]
        p = predict(X[t], tr, k=min(k, len(tr)))
        resid[t] = (goals[t] - p, p)
    order = sorted(idx, key=lambda i: (-abs(resid[i][0]), i))
    return order[:top], resid


def main():
    path = sys.argv[1]
    header, rows = load(path)
    strange, resid = strange_rows(header, rows) if rows else ([], {})
    print("Runs whose bill least fits their settings (actual vs. expected from similar runs):")
    goals = dict(parse_goal(header, rows))
    for i in strange:
        r, p = resid[i]
        print("  row %d: actual %.4f, expected %.4f, off by %+.4f" % (i, goals[i], p, r))
    print("RESULT " + json.dumps({"strange": strange}))


if __name__ == "__main__":
    main()
