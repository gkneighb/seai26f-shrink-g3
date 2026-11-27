import sys, json
from ask2 import roles, isnum, build, make_dist


def strange(path, k=5, top=5, pool_cap=1000):
    names, rows = build(path)
    xs, ys = roles(names)
    dist = make_dist(names, xs, rows)
    known = [i for i, r in enumerate(rows) if all(isnum(r[a]) for a in ys)]
    sd = {}
    for a in ys:
        v = [rows[i][a] for i in known]
        m = sum(v) / len(v) if v else 0
        sd[a] = (sum((x - m) ** 2 for x in v) / max(1, len(v))) ** 0.5 or 1.0
    step = max(1, len(known) // pool_cap)
    pool = known[::step]
    scores = []
    for i in known:
        r = rows[i]
        near = sorted((j for j in pool if j != i),
                      key=lambda j: dist(r, rows[j]))[:k]
        if not near:
            continue
        ws = [1.0 / (dist(r, rows[j]) + 1e-3) for j in near]
        tot = 0.0
        for a in ys:
            m = sum(w * rows[j][a] for w, j in zip(ws, near)) / sum(ws)
            tot += ((r[a] - m) / sd[a]) ** 2
        scores.append((-(tot / len(ys)) ** 0.5, i))
    scores.sort()
    return [(-s, i) for s, i in scores[:top]]


def main(path, picks=None):
    res = strange(path)
    print("Plans whose goal numbers fit their inputs worst "
          "(vs. nearest similar plans; higher = stranger):")
    for s, i in res:
        print("row %d  oddness=%.3f" % (i, s))
    print("RESULT " + json.dumps({"strange": [i for _, i in res]}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
