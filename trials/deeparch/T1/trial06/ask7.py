import csv
import sys
import json


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [row for row in r if row]
    return header, rows


def roles(header):
    goal = None
    feats = []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("-") or h.endswith("+"):
            if goal is None and h.endswith("-"):
                goal = i
            continue
        feats.append(i)
    return goal, feats


def fnum(s):
    try:
        return float(s)
    except Exception:
        return None


def predict(rows, feats, labelled, y, cand):
    n = len(labelled)
    gm = sum(y[i] for i in labelled) / n
    stats = {}
    for i in labelled:
        for c in feats:
            v = rows[i][c]
            s = stats.setdefault((c, v), [0.0, 0])
            s[0] += y[i] - gm
            s[1] += 1
    k = 1.0
    out = {}
    sd = (sum((y[i] - gm) ** 2 for i in labelled) / n) ** 0.5 or 1.0
    for j in cand:
        p = gm
        unseen = 0
        for c in feats:
            s = stats.get((c, rows[j][c]))
            if s:
                p += s[0] / (s[1] + k)
            else:
                unseen += 1
        out[j] = (p, unseen)
    return out, sd


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goal, feats = roles(header)
    n = len(rows)
    allowed = list(range(n))
    if len(sys.argv) > 2:
        try:
            sel = [int(a.strip("[],")) for a in sys.argv[2:] if a.strip("[],")]
            sel = [i for i in sel if 0 <= i < n]
            if sel:
                allowed = sel
        except ValueError:
            pass

    y = {}
    labelled = []

    def label(i):
        v = fnum(rows[i][goal])
        labelled.append(i)
        if v is not None:
            y[i] = v

    def dist(a, b):
        return sum(rows[a][c] != rows[b][c] for c in feats)

    # initial diverse set via farthest-point
    init = min(6, len(allowed))
    if init:
        first = allowed[0]
        chosen = [first]
        while len(chosen) < init:
            best, bd = None, -1
            for j in allowed:
                if j in chosen:
                    continue
                d = min(dist(j, c) for c in chosen)
                if d > bd:
                    best, bd = j, d
            chosen.append(best)
        for i in chosen:
            label(i)

    while len(labelled) < min(12, len(allowed)):
        if not y:
            for j in allowed:
                if j not in labelled:
                    label(j)
                    break
            continue
        cand = [j for j in allowed if j not in labelled]
        if not cand:
            break
        pr, sd = predict(rows, feats, labelled, y, cand)
        best = min(cand, key=lambda j: pr[j][0] - 0.1 * sd * pr[j][1])
        label(best)

    cand = [j for j in allowed if j not in labelled]
    scores = {}
    for i in labelled:
        if i in y:
            scores[i] = y[i]
    if y and cand:
        pr, sd = predict(rows, feats, labelled, y, cand)
        for j in cand:
            scores[j] = pr[j][0]
    ranked = sorted(scores, key=lambda i: scores[i])
    picks = ranked[:12]

    print("Labelled (looked at) rows and their bills:")
    for i in labelled:
        print("  row", i, y.get(i))
    print("Recommended twelve runs (best first):")
    for i in picks:
        tag = "measured" if i in y else "predicted"
        print("  row %d  %s bill %.4f" % (i, tag, scores[i]))
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
