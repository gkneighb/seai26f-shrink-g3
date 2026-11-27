import sys
import json

from ask1 import load, to_num
from ask2 import prep, build_matrix, train_logreg, predict


def goal_sum(r, goals):
    s = 0.0
    for g in goals:
        v = to_num(r[g]) if g < len(r) else None
        if v is not None:
            s += v
    return s


def run(header, rows):
    goals, feats = prep(header, rows)
    n = len(rows)
    sums = [goal_sum(r, goals) for r in rows]
    flagged = []
    model = None
    stats = None
    hist_scores = []
    last_train = 0
    min_hist = 12
    for k in range(n):
        if k >= min_hist and (model is None or k - last_train >= max(25, k // 5)):
            hs = sorted(sums[:k])
            q = hs[int(0.75 * (k - 1))]
            thr = max(q, 1.0)
            y = [1 if s >= thr else 0 for s in sums[:k]]
            if 0 < sum(y) < k:
                X, stats = build_matrix(rows[:k], feats)
                w, b = train_logreg(X, y, epochs=100)
                model = (w, b)
                hist_scores = [predict(w, b, x) for x in X]
                last_train = k
        if model is not None:
            Xk, _ = build_matrix([rows[k]], feats, stats)
            sc = predict(model[0], model[1], Xk[0])
            srt = sorted(hist_scores)
            cut = srt[int(0.75 * (len(srt) - 1))]
            if sc >= cut and sc > 0.5:
                flagged.append(k)
            hist_scores.append(sc)
    return flagged


def main():
    if len(sys.argv) < 2:
        print("usage: script <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    flagged = run(header, rows)
    print("Flagged %d of %d arriving methods as likely worst offenders:"
          % (len(flagged), len(rows)))
    for k in flagged:
        print("row %d" % k)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
