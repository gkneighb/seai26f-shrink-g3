import sys, json
from ask1 import load
from ask2 import predict, labelled


def strangeness(tbl, only=None, k=5):
    y = tbl.cols.y[0]
    known = [(i, r) for i, r in enumerate(tbl.rows) if labelled(tbl, r)]
    cand = [i for i, _ in known] if only is None else \
        [i for i, _ in known if i in set(only)]
    out = []
    for i in cand:
        pool = [r for j, r in known if j != i]
        if not pool:
            continue
        p = predict(tbl, tbl.rows[i], pool, k)[y.name]
        a = tbl.rows[i][y.at]
        out.append((abs(a - p), i, a, p))
    out.sort(key=lambda t: (-t[0], t[1]))
    return y, out


def main(argv):
    tbl = load(argv[1])
    only = [int(a) for a in argv[2:]] if len(argv) > 2 else None
    y, out = strangeness(tbl, only)
    sd = y.div() + 1e-32
    top = out[:5]
    print("Runs whose bill fits their settings worst (actual vs k-nearest-neighbour "
          "expectation from similar configs, leave-one-out); bill sd %.4g" % sd)
    for r, i, a, p in top:
        print("row %d: bill=%.4g, expected~%.4g, off by %.4g (%.2f sd)"
              % (i, a, p, r, r / sd))
    print("RESULT " + json.dumps({"strange": [i for _, i, _, _ in top]}))


if __name__ == "__main__":
    main(sys.argv)
