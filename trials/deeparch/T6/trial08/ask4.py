import sys, json
from ezr import Tbl, csv


def main(path, picks=None):
    tbl = Tbl(csv(path))
    goal = tbl.cols.y[0]
    xs = [c.at for c in tbl.cols.x]
    rows = tbl.rows
    n_x = len(xs)
    s1 = [0.0] * n_x
    s2 = [0.0] * n_x
    cnt = 0
    past = []  # (xvals, y)
    flagged = []
    k, warm = 5, 8

    def num(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool)

    for i, r in enumerate(rows):
        x = [r[a] for a in xs]
        if len(past) >= warm and cnt > 0:
            sd = []
            mu = []
            for j in range(n_x):
                m = s1[j] / cnt
                v = max(s2[j] / cnt - m * m, 0)
                mu.append(m)
                sd.append(v ** 0.5 or 1.0)
            ds = []
            for px, py in past:
                d = 0.0
                for j in range(n_x):
                    a, b = x[j], px[j]
                    if num(a) and num(b):
                        d += abs(a - b) / sd[j]
                    else:
                        d += 0 if a == b else 1
                ds.append((d, py))
            ds.sort(key=lambda t: t[0])
            near = ds[:k]
            ws = [1.0 / (d + 1e-3) for d, _ in near]
            pred = sum(w * y for w, (_, y) in zip(ws, near)) / sum(ws)
            ys = sorted(y for _, y in past)
            thr = ys[max(0, int(len(ys) * 0.25) - 1)]
            if pred <= thr:
                flagged.append(i)
        y = r[goal.at]
        if y != "?" and num(y):
            past.append((x, y))
            cnt += 1
            for j in range(n_x):
                v = x[j] if num(x[j]) else 0
                s1[j] += v
                s2[j] += v * v
    print("Flagged %d of %d arriving configs as likely cheap:" % (len(flagged), len(rows)))
    print(flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
