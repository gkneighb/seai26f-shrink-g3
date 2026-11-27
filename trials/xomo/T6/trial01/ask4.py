import sys
import json
from ezr import Col, Num, csv, minkowski


def main(path, picks=None):
    rows = list(csv(path))
    names = rows[0]
    data = rows[1:]
    xs = [Col(s, i) for i, s in enumerate(names)
          if not s.endswith(("+", "-", "!")) and s[-1:] != "X"]
    ys = [Col(s, i) for i, s in enumerate(names) if s.endswith(("+", "-"))]
    seen = []      # rows already arrived (with goals)
    flagged = []
    k = 5
    for idx, r in enumerate(data):
        if len(seen) >= 8:
            ds = [minkowski(ys, lambda y: abs(y.norm(q[y.at]) - y.heaven))
                  for q in seen]
            srt = sorted(ds)
            thr = srt[int(0.3 * (len(srt) - 1))]
            near = sorted(
                range(len(seen)),
                key=lambda j: sum(c.dist(r[c.at], seen[j][c.at]) ** 2
                                  for c in xs))[:k]
            ws, tot, acc = [], 0.0, 0.0
            for j in near:
                d = (sum(c.dist(r[c.at], seen[j][c.at]) ** 2
                         for c in xs) / (len(xs) or 1)) ** 0.5
                w = 1.0 / (d + 1e-3)
                tot += w
                acc += w * ds[j]
            if acc / tot <= thr:
                flagged.append(idx)
        # now the goals are revealed
        if all(r[y.at] != "?" for y in ys):
            for c in xs:
                c.add(r[c.at])
            for y in ys:
                y.add(r[y.at])
            seen.append(r)
    print("Flagged %d of %d arriving plans as likely top-quarter: %s"
          % (len(flagged), len(data), flagged))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
