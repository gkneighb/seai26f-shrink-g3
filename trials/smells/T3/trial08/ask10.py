import sys, csv, json, random
import numpy as np


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def build(header, rows):
    goals, feats = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("+") or h.endswith("-"):
            goals.append((i, 1 if h.endswith("+") else -1))
        else:
            feats.append(i)
    n = len(rows)
    score = np.zeros(n)
    for i, s in goals:
        for r in range(n):
            try:
                v = float(rows[r][i])
            except (ValueError, IndexError):
                v = 0.0
            score[r] += s * v
    cols = []
    for i in feats:
        raw = [rows[r][i] if i < len(rows[r]) else "?" for r in range(n)]
        if header[i][:1].isupper():
            col = []
            for v in raw:
                try:
                    col.append(float(v))
                except ValueError:
                    col.append(np.nan)
            col = np.array(col)
            med = np.nanmedian(col) if not np.all(np.isnan(col)) else 0.0
            col = np.where(np.isnan(col), med, col)
        else:
            cats = {}
            col = np.array([cats.setdefault(v, len(cats)) for v in raw], float)
        cols.append(col)
    X = np.column_stack(cols) if cols else np.zeros((n, 1))
    return X, score


def pick(X, score, cand, rng, budget=12):
    from sklearn.ensemble import RandomForestRegressor
    cand = list(cand)
    labeled = rng.sample(cand, min(4, len(cand)))
    while len(labeled) < min(budget, len(cand)):
        y = score[labeled]
        rest = [c for c in cand if c not in set(labeled)]
        if np.ptp(y) == 0:
            nxt = rng.choice(rest)
        else:
            m = RandomForestRegressor(n_estimators=100, random_state=0)
            m.fit(X[labeled], y)
            p = m.predict(X[rest]) + np.array([rng.random() * 1e-6 for _ in rest])
            nxt = rest[int(np.argmax(p))]
        labeled.append(nxt)
    best = max(labeled, key=lambda r: score[r])
    return best, labeled


def main():
    path = sys.argv[1]
    header, rows = load(path)
    X, score = build(header, rows)
    n = len(rows)
    cand = [int(a) for a in sys.argv[2:] if a.isdigit() and int(a) < n] or list(range(n))
    rng = random.Random(1)
    p, labeled = pick(X, score, cand, rng)
    rnd = rng.sample(cand, min(12, len(cand)))
    rbest = max(rnd, key=lambda r: score[r])
    best = max(cand, key=lambda r: score[r])
    vals = {"picker": score[p], "random": score[rbest], "best": score[best]}
    distinct = sorted(set(vals.values()), reverse=True)
    ranks = {k: distinct.index(v) for k, v in vals.items()}
    print(f"Rows: {len(cand)}; goal score = sum of goals (max over all rows: {score[best]:g})")
    print(f"Picker chose row {p} after inspecting {len(labeled)} rows: score {score[p]:g}")
    print(f"Best of 12 random rows (row {rbest}): score {score[rbest]:g}")
    print(f"Best row in codebase (row {best}): score {score[best]:g}")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": int(p)}))


if __name__ == "__main__":
    main()
