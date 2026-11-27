import sys
import json
from ask1 import load
from ask2 import to_float, GOAL


def features(header, rows):
    goal = header.index(GOAL)
    feats = [i for i, h in enumerate(header) if i != goal and not h.endswith("X")]
    table = [[to_float(r[i]) if i < len(r) else None for i in feats] for r in rows]
    nf = len(feats)
    norm = [[0.0] * nf for _ in rows]
    for j in range(nf):
        col = [t[j] for t in table if t[j] is not None]
        m = sum(col) / len(col) if col else 0.0
        sd = (sum((x - m) ** 2 for x in col) / len(col)) ** 0.5 if col else 1.0
        sd = sd if sd > 0 else 1.0
        for n, t in enumerate(table):
            norm[n][j] = ((t[j] if t[j] is not None else m) - m) / sd
    return norm


def dist(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5


def predict(x, known, norm, k=3):
    ds = sorted((dist(x, norm[n]), v) for n, v in known.items())[:k]
    w = [1.0 / (d + 1e-6) ** 2 for d, _ in ds]
    return sum(wi * v for wi, (_, v) in zip(w, ds)) / sum(w)


def read_goal(header, rows, n):
    goal = header.index(GOAL)
    if len(rows[n]) > goal:
        return to_float(rows[n][goal])
    return None


def select(header, rows, budget=12, explore=6):
    norm = features(header, rows)
    N = len(rows)
    looked = []
    known = {}

    def look(n):
        looked.append(n)
        v = read_goal(header, rows, n)
        if v is not None:
            known[n] = v

    if N == 0:
        return looked, [], known
    # exploration: farthest-point sampling starting nearest the centre
    first = min(range(N), key=lambda n: sum(x * x for x in norm[n]))
    look(first)
    while len(looked) < min(explore, N):
        best, bd = None, -1
        for n in range(N):
            if n in looked:
                continue
            d = min(dist(norm[n], norm[m]) for m in looked)
            if d > bd:
                best, bd = n, d
        look(best)
    # exploitation: label the most promising predicted row
    while len(looked) < min(budget, N):
        if not known:
            cand = [n for n in range(N) if n not in looked]
            look(cand[0])
            continue
        best, bv = None, None
        for n in range(N):
            if n in looked:
                continue
            p = predict(norm[n], known, norm)
            if bv is None or p < bv:
                best, bv = n, p
        look(best)
    scores = {}
    for n in range(N):
        if n in known:
            scores[n] = known[n]
        elif known:
            scores[n] = predict(norm[n], known, norm)
        else:
            scores[n] = 0.0
    picks = sorted(range(N), key=lambda n: scores[n])[:12]
    return looked, picks, scores


def main():
    header, rows = load(sys.argv[1])
    looked, picks, scores = select(header, rows)
    print("Rows whose bill I looked at (12 max): " + ", ".join(map(str, looked)))
    print("Recommended twelve runs (best first):")
    for n in picks:
        tag = "observed" if n in looked else "predicted"
        print(f"row {n}: {tag} bill ~ {scores[n]:.4f}")
    print("RESULT " + json.dumps({"labelled": looked, "picks": picks}))


if __name__ == "__main__":
    main()
