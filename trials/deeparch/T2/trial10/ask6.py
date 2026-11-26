import sys
import json

from ask1 import load, parse_goal
from ask2 import feature_matrix, build_model, normalize, predict, to_float, GOAL
from ask5 import analyze, fmt


def estimate(header, rows, t, goals, raw):
    """Return (bill, is_actual). Uses the real bill if known, else a kNN prediction."""
    if t in goals:
        return goals[t], True
    idx = list(goals.keys())
    if not idx:
        return 0.0, False
    means, stds = build_model(raw, idx)
    train = [(normalize(raw[i], means, stds), goals[i]) for i in idx]
    x = normalize(raw[t], means, stds)
    return predict(x, train, k=min(5, len(train))), False


def inside(f, v):
    if v is None:
        return False
    if "value" in f:
        return v == f["value"]
    return f["lo"] <= v <= f["hi"]


def main():
    path = sys.argv[1]
    a, b = int(sys.argv[2]), int(sys.argv[3])
    header, rows = load(path)
    goals = dict(parse_goal(header, rows))
    cols, raw = feature_matrix(header, rows)
    ea, aa = estimate(header, rows, a, goals, raw)
    eb, ab = estimate(header, rows, b, goals, raw)
    better = "a" if ea <= eb else "b"
    worse = "b" if better == "a" else "a"

    print("Row a (%d): %s bill %.4f" % (a, "actual" if aa else "predicted", ea))
    print("Row b (%d): %s bill %.4f" % (b, "actual" if ab else "predicted", eb))
    print("Launch row %s: it has the lower %s bill (difference %.4f)."
          % (better, "actual/expected" if (aa and ab) else "expected", abs(ea - eb)))

    results, _ = analyze(header, rows)
    reasons = []
    used = set()
    for t, f, m1, m2 in results:
        j = header.index(f["column"])
        va = to_float(rows[a][j]) if j < len(rows[a]) else None
        vb = to_float(rows[b][j]) if j < len(rows[b]) else None
        ia, ib = inside(f, va), inside(f, vb)
        if ia != ib:
            hi_row = "a" if ia else "b"
            print("  %s: a=%s, b=%s; the setting %s is tied to higher bills (mean %.4f vs %.4f), present in row %s"
                  % (f["column"], rows[a][j], rows[b][j], fmt(f), m1, m2, hi_row))
            if f["column"] not in used:
                used.add(f["column"])
                reasons.append({"column": f["column"], "a": rows[a][j], "b": rows[b][j]})

    if not reasons:
        # fallback: largest standardized differences
        idx = list(goals.keys()) or list(range(len(rows)))
        means, stds = build_model(raw, idx)
        na = normalize(raw[a], means, stds)
        nb = normalize(raw[b], means, stds)
        diffs = sorted(((abs(x - y), k) for k, (x, y) in enumerate(zip(na, nb))), reverse=True)
        for d, k in diffs[:3]:
            if d == 0:
                continue
            j = cols[k]
            print("  %s: a=%s, b=%s (differs by %.2f std)" % (header[j], rows[a][j], rows[b][j], d))
            reasons.append({"column": header[j], "a": rows[a][j], "b": rows[b][j]})

    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
