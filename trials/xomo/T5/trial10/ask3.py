import sys, json
from ezr import csv, same


def load(path):
    rows = list(csv(path))
    return rows[0], rows[1:]


def split_vals(header, rows, mask_fn, col):
    at = header.index(col)
    a, b = [], []
    for i, r in enumerate(rows):
        v = r[at]
        if v == "?":
            continue
        (a if mask_fn(i, r) else b).append(v)
    return sorted(a), sorted(b)


def main(path):
    header, rows = load(path)
    sat = header.index("SCED")
    vals = sorted(r[sat] for r in rows if r[sat] != "?")
    med = vals[len(vals) // 2]
    ra, rb = split_vals(header, rows,
                        lambda i, r: r[sat] != "?" and r[sat] > med,
                        "RISKS-")
    named = "SAME" if (ra and rb and same(ra, rb)) else "DIFFERENT"
    if not ra or not rb:
        named = "SAME"
    coin = "SAME"
    if "coin" in header:
        cat = header.index("coin")
        ca, cb = split_vals(header, rows,
                            lambda i, r: r[cat] == "heads", "RISKS-")
        coin = "SAME" if (ca and cb and same(ca, cb)) else "DIFFERENT"
        if not ca or not cb:
            coin = "SAME"
    mid = lambda t: t[len(t) // 2] if t else None
    print("SCED median:", med)
    print("Relaxed (SCED > median): n=%d median risk=%s" % (len(ra), mid(ra)))
    print("Others: n=%d median risk=%s" % (len(rb), mid(rb)))
    if named == "SAME":
        print("Risk difference is within noise: the relaxed-schedule claim is folklore.")
    else:
        print("Risk differs between relaxed and other plans.")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main(sys.argv[1])
