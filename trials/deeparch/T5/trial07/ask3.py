import sys, csv as _csv
from ezr import same, cohen, cliffs, ks


def load(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        r = list(_csv.reader(f))
    hdr = [h.strip() for h in r[0]]
    rows = [[c.strip() for c in x] for x in r[1:] if x]
    return hdr, rows


def num(s):
    try:
        return float(s)
    except ValueError:
        return None


def compare(a, b):
    a, b = sorted(a), sorted(b)
    if len(a) < 2 or len(b) < 2:
        return "SAME", None
    d = not same(a, b)
    return ("DIFFERENT" if d else "SAME"), (cohen(a, b), cliffs(a, b), ks(a, b))


def main():
    hdr, rows = load(sys.argv[1])
    gi = hdr.index("Aws-theano-")
    bi = hdr.index("batch_size")
    out = {"named": "SAME", "coin": "SAME"}

    a, b = [], []
    for r in rows:
        y = num(r[gi]); x = num(r[bi])
        if y is None or x is None:
            continue
        (a if x == 1 else b).append(y)
    out["named"], st = compare(a, b)
    print("batch_size==1: n=%d median=%s" % (len(a), sorted(a)[len(a)//2] if a else None))
    print("batch_size!=1: n=%d median=%s" % (len(b), sorted(b)[len(b)//2] if b else None))
    print("tests (cohen, cliffs, ks):", st)
    print("batch_size effect on bill:", out["named"])

    if "coin" in hdr:
        ci = hdr.index("coin")
        h, t = [], []
        for r in rows:
            y = num(r[gi])
            if y is None:
                continue
            if r[ci] == "heads":
                h.append(y)
            elif r[ci] == "tails":
                t.append(y)
        out["coin"], st = compare(h, t)
        print("coin heads n=%d, tails n=%d, tests:" % (len(h), len(t)), st)
        print("coin effect:", out["coin"])

    import json
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
