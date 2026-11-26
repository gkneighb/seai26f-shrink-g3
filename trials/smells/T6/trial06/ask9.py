import sys
import json
import ezr


def load(path):
    return list(ezr.csv(path))


def encode(t, row):
    out = []
    for c in t.cols.x:
        v = row[c.at]
        if isinstance(c, ezr.Num):
            out.append(c.norm(float(v)) if v != "?" else None)
        else:
            out.append(v)
    return out


def dist(a, b, isnum):
    d = 0.0
    for x, y, n in zip(a, b, isnum):
        if n:
            if x is None and y is None:
                g = 1.0
            elif x is None:
                g = 0.0 if y > 0.5 else 1.0
                g = max(g, abs(y - g)) if False else (y if y > 0.5 else 1 - y)
            elif y is None:
                g = x if x > 0.5 else 1 - x
            else:
                g = abs(x - y)
        else:
            g = 0.0 if (x == y and x != "?") else 1.0
        d += g * g
    return d ** 0.5


def strangest(header, rows, k=5, ref=200, top=5):
    t = ezr.Tbl([header] + rows)
    isnum = [isinstance(c, ezr.Num) for c in t.cols.x]
    enc = [encode(t, r) for r in rows]
    n = len(rows)
    idx = list(range(n))
    refs = ezr.some(idx, ref) if n > ref else idx
    scores = []
    for i in range(n):
        ds = sorted(dist(enc[i], enc[j], isnum) for j in refs if j != i)
        kk = ds[:k]
        scores.append(sum(kk) / len(kk) if kk else 0.0)
    order = sorted(range(n), key=lambda i: (-scores[i], i))
    return order[:top], scores


def main(path, picks=None):
    data = load(path)
    header, rows = data[0], data[1:]
    best, scores = strangest(header, rows)
    print("Methods least like the rest of the codebase "
          "(mean distance to nearest neighbours, strangest first):")
    for i in best:
        print("row %d  oddness %.4f" % (i, scores[i]))
    print("These are outliers in the metric space; unusually large or "
          "oddly shaped methods are often generated code.")
    print("RESULT " + json.dumps({"strange": best}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
