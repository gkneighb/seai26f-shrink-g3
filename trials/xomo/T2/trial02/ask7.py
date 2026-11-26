import sys
import json
from ask1 import load, goal_indices
from ask2 import input_columns, column_kinds, distance
from ask4 import goal_values, history_scores

BUDGET = 12
INIT = 5
K = 3


def choose(header, data):
    n = len(data)
    gi = goal_indices(header)
    kinds = column_kinds(header, data, input_columns(header))
    labelled = []
    hist = {}
    mind = [float("inf")] * n

    def label(r):
        labelled.append(r)
        v = goal_values(header, data, gi, r)
        if v is not None:
            hist[r] = v
        for q in range(n):
            d = distance(data[q], data[r], kinds)
            if d < mind[q]:
                mind[q] = d

    def scores():
        return history_scores(header, gi, hist) if hist else {}

    def predict_all(sc):
        pred = {}
        for q in range(n):
            if q in sc:
                pred[q] = sc[q]
                continue
            near = sorted((distance(data[q], data[r], kinds), r) for r in sc)[:K]
            ws = [1.0 / (d + 1e-6) for d, _ in near]
            pred[q] = sum(w * sc[r] for w, (_, r) in zip(ws, near)) / sum(ws)
        return pred

    if n == 0:
        return [], [], {}
    label(0)
    while len(labelled) < min(BUDGET, n):
        un = [q for q in range(n) if q not in labelled]
        if len(labelled) < INIT or len(hist) < 2:
            nxt = max(un, key=lambda q: (mind[q], -q))
        else:
            sc = scores()
            pred = predict_all(sc)
            nxt = min(un, key=lambda q: (pred[q], q))
        label(nxt)
    sc = scores()
    pred = predict_all(sc) if sc else {q: 0.0 for q in range(n)}
    return labelled, sorted(range(n), key=lambda q: (pred[q], q))[:BUDGET], pred


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, data = load(sys.argv[1])
    labelled, picks, pred = choose(header, data)
    print("Send these %d plans for full cost review (best first):" % len(picks))
    print(" ".join(str(p) for p in picks))
    print("Goals were looked at for %d rows: %s" % (len(labelled), " ".join(map(str, labelled))))
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
