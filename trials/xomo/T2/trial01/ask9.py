import sys
import json

from ask1 import load, goal_indexes, to_num
from ask2 import feature_indexes, build_features, row_vec, dist


def strange(header, data, k=5):
    goals = goal_indexes(header)
    feats = feature_indexes(header, set(goals))
    cols = build_features(header, data, feats)
    rows = []
    for n, r in enumerate(data):
        gv = [to_num(r[g]) if g < len(r) else None for g in goals]
        if all(x is not None for x in gv):
            rows.append((n, gv))
    if len(rows) < k + 2:
        return []
    lo = [min(gv[j] for _, gv in rows) for j in range(len(goals))]
    hi = [max(gv[j] for _, gv in rows) for j in range(len(goals))]
    span = [(hi[j] - lo[j]) or 1.0 for j in range(len(goals))]
    norm = {n: [(gv[j] - lo[j]) / span[j] for j in range(len(goals))] for n, gv in rows}
    vecs = {n: row_vec(data[n], cols) for n, _ in rows}
    out = []
    for n, _ in rows:
        near = sorted((dist(vecs[n], vecs[m]), m) for m in vecs if m != n)[:k]
        ws = [1.0 / (d + 1e-6) for d, _ in near]
        sw = sum(ws)
        err = 0.0
        for j in range(len(goals)):
            p = sum(w * norm[m][j] for w, (_, m) in zip(ws, near)) / sw
            err += (norm[n][j] - p) ** 2
        out.append(((err / len(goals)) ** 0.5, n))
    out.sort(reverse=True)
    return out


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, data = load(sys.argv[1])
    res = strange(header, data)
    top = res[:5]
    print("Strangest plans: goals (effort, months, defects, risk) differ most from what the "
          "5 most similar plans (by inputs) would predict, after normalising each goal to 0..1.")
    for e, n in top:
        gs = ", ".join(f"{header[g]}={data[n][g]}" for g in goal_indexes(header))
        print(f"row {n}: misfit={e:.4f}  {gs}")
    print("RESULT " + json.dumps({"strange": [n for _, n in top]}))


if __name__ == "__main__":
    main()
