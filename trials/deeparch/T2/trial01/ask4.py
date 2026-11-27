import sys
import json

from ask1 import load
from ask2 import num, build, vec, predict, GOAL


def run(header, rows, warm=10, refresh=20, k=5):
    gi = header.index(GOAL)
    flagged = []
    train_raw = []  # (row, y) of previous rows with a valid goal
    feats = cols = None
    train = []
    last_refresh = -10 ** 9
    for i, r in enumerate(rows):
        if len(train_raw) >= warm:
            if feats is None or len(train_raw) - last_refresh >= refresh:
                _, feats, cols = build(header, [t for t, _ in train_raw])
                train = [(vec(t, feats, cols), y) for t, y in train_raw]
                last_refresh = len(train_raw)
            elif len(train) < len(train_raw):
                for t, y in train_raw[len(train):]:
                    train.append((vec(t, feats, cols), y))
            ys = sorted(y for _, y in train)
            thr = ys[max(0, int(0.25 * len(ys)) - 1)]
            x = vec(r, feats, cols)
            g = predict(x, train, k=k)
            if g <= thr:
                flagged.append(i)
        # now the row's goal is revealed
        y = num(r[gi]) if len(r) > gi else None
        if y is not None:
            train_raw.append((r, y))
    return flagged


def main():
    path = sys.argv[1]
    header, rows = load(path)
    flagged = run(header, rows)
    print("Flagged %d of %d arriving configs as likely cheap (best quarter of training bill)."
          % (len(flagged), len(rows)))
    print("Flagged rows: %s" % flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
