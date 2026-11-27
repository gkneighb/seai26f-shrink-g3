import sys
import json

from ask1 import load, goal_columns, score_rows
from ask2 import feature_columns, parse_features, distance

BUDGET = 12
INIT = 5


def bounds(parsed, feats):
    lo, hi = [], []
    for j, (_, numeric) in enumerate(feats):
        if numeric:
            v = [p[j] for p in parsed if p[j] is not None]
            lo.append(min(v) if v else 0.0)
            hi.append(max(v) if v else 0.0)
        else:
            lo.append(0.0)
            hi.append(0.0)
    return lo, hi


def labelled_scores(header, rows, labelled):
    sub = [rows[n] for n in labelled]
    return {labelled[i]: s for s, i in score_rows(header, sub)}


def predict(n, scores, D, k=3):
    nb = sorted((D(n, m), s) for m, s in scores.items())[:k]
    ws = [1.0 / (d + 0.01) for d, _ in nb]
    return sum(w * s for w, (_, s) in zip(ws, nb)) / sum(ws)


def select(header, rows):
    goals = goal_columns(header)
    feats = feature_columns(header, goals)
    parsed = parse_features(rows, feats)
    lo, hi = bounds(parsed, feats)
    N = len(rows)
    cache = {}

    def D(a, b):
        key = (a, b) if a < b else (b, a)
        if key not in cache:
            cache[key] = distance(parsed[a], parsed[b], feats, lo, hi)
        return cache[key]

    labelled = []
    # diverse start: farthest-point sampling
    if N == 0:
        return [], [], {}
    labelled.append(0)
    while len(labelled) < min(INIT, N):
        best = max((n for n in range(N) if n not in labelled),
                   key=lambda n: min(D(n, m) for m in labelled))
        labelled.append(best)
    # exploit: label rows predicted best
    while len(labelled) < min(BUDGET, N):
        scores = labelled_scores(header, rows, labelled)
        if not scores:
            break
        cand = [n for n in range(N) if n not in labelled]
        nxt = min(cand, key=lambda n: predict(n, scores, D))
        labelled.append(nxt)
    scores = labelled_scores(header, rows, labelled)
    combined = dict(scores)
    if scores:
        for n in range(N):
            if n not in combined:
                combined[n] = predict(n, scores, D)
    order = sorted(combined, key=lambda n: (combined[n], n))
    picks = order[:BUDGET]
    return labelled, picks, combined, scores


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    labelled, picks, combined, scores = select(header, rows)
    print(f"Looked at the goals of {len(labelled)} plans (rows "
          + ", ".join(map(str, labelled)) + "): a spread of dissimilar plans "
          "first, then plans most similar to the best ones found so far.")
    print("Remaining plans were ranked by predicted closeness to the ideal "
          "(distance-weighted average of the 3 most similar looked-at plans).")
    print("Recommended twelve for full review, best first:")
    for n in picks:
        tag = "known" if n in scores else "predicted"
        print(f"row {n}: distance {combined[n]:.4f} ({tag})")
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
