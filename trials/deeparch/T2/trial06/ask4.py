import sys
import json
from ask1 import load
from ask2 import to_float, GOAL

WARMUP = 10
K = 5
QUARTER = 0.25


def flag_rows(header, rows):
    goal = header.index(GOAL)
    feats = [i for i, h in enumerate(header)
             if i != goal and not h.endswith("X")]
    table = [[to_float(r[i]) if i < len(r) else None for i in feats]
             for r in rows]
    nf = len(feats)
    seen = []  # indices of prior rows (all, for feature stats)
    known = []  # (index, goal) prior rows with known goal
    flagged = []
    for n, row in enumerate(rows):
        if len(known) >= WARMUP:
            means, scales = [], []
            for j in range(nf):
                col = [table[m][j] for m in seen if table[m][j] is not None]
                if col:
                    mu = sum(col) / len(col)
                    sd = (sum((x - mu) ** 2 for x in col) / len(col)) ** 0.5
                else:
                    mu, sd = 0.0, 1.0
                means.append(mu)
                scales.append(sd if sd > 0 else 1.0)

            def nz(vec):
                return [((vec[j] if vec[j] is not None else means[j]) - means[j]) / scales[j]
                        for j in range(nf)]

            x = nz(table[n])
            dists = []
            for m, v in known:
                y = nz(table[m])
                d = sum((a - b) ** 2 for a, b in zip(x, y)) ** 0.5
                dists.append((d, v))
            dists.sort()
            near = dists[:K]
            w = [1.0 / (d + 1e-6) for d, _ in near]
            pred = sum(wi * v for wi, (_, v) in zip(w, near)) / sum(w)
            gs = sorted(v for _, v in known)
            thr = gs[max(0, int(len(gs) * QUARTER) - 1)]
            if pred <= thr:
                flagged.append(n)
        seen.append(n)
        if len(row) > goal:
            v = to_float(row[goal])
            if v is not None:
                known.append((n, v))
    return flagged


def main():
    header, rows = load(sys.argv[1])
    flagged = flag_rows(header, rows)
    print("Rows flagged as likely cheap (predicted best quarter by bill) "
          "when they arrived, using only earlier rows:")
    for n in flagged:
        print(f"row {n}")
    print(f"{len(flagged)} of {len(rows)} rows flagged")
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
