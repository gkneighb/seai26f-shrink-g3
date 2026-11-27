import sys, json
from math import sqrt
from ezr import Tbl, csv


def flag_rows(t, k=5, warm=8, q=0.30):
    xs = [c.at for c in t.cols.x]
    y = t.cols.y[0].at
    seen = []          # (row index, x values, bill)
    flagged = []
    for i, r in enumerate(t.rows):
        if len(seen) >= warm:
            # scale from prior rows only
            sc = {}
            for a in xs:
                v = [s[1][a] for s in seen if s[1][a] != "?"]
                if v:
                    mu = sum(v) / len(v)
                    sd = sqrt(sum((z - mu) ** 2 for z in v) / len(v)) or 1.0
                else:
                    mu, sd = 0, 1.0
                sc[a] = (mu, sd)
            ds = []
            for s in seen:
                d = 0.0
                for a in xs:
                    p, b = r[a], s[1][a]
                    if p == "?" or b == "?":
                        d += 1
                    else:
                        d += ((p - b) / sc[a][1]) ** 2
                ds.append((d, s[2]))
            ds.sort(key=lambda z: z[0])
            near = [b for _, b in ds[:k]]
            score = sum(near) / len(near)
            bills = sorted(s[2] for s in seen)
            thr = bills[min(len(bills) - 1, int(q * len(bills)))]
            if score <= thr:
                flagged.append(i)
        if r[y] != "?":
            seen.append((i, r, r[y]))
    return flagged


def main(path, picks=None):
    t = Tbl(csv(path))
    f = flag_rows(t)
    print("Flagged %d of %d configs as likely cheap (best quarter of bills):"
          % (len(f), len(t.rows)))
    print(f)
    print("RESULT " + json.dumps({"flagged": f}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
