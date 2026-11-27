import sys
sys.dont_write_bytecode = True
import json
from ezr import csv, same, adds, rounded


def load(path, picks=None):
    rows = list(csv(path))
    head, body = rows[0], rows[1:]
    if picks:
        body = [body[i] for i in picks if 0 <= i < len(body)]
    return head, body


def compare(groupA, groupB, head, goals):
    out = {}
    diff = False
    for g in goals:
        if g not in head:
            continue
        at = head.index(g)
        xs = sorted(r[at] for r in groupA if r[at] != "?")
        ys = sorted(r[at] for r in groupB if r[at] != "?")
        if len(xs) < 2 or len(ys) < 2:
            out[g] = (None, None, True)
            continue
        s = same(xs, ys)
        out[g] = (adds(xs).mu, adds(ys).mu, s)
        if not s:
            diff = True
    return out, diff


def report(title, nameA, nameB, a, b, res):
    print(title)
    print("  %s n=%d, %s n=%d" % (nameA, len(a), nameB, len(b)))
    for g, (ma, mb, s) in res.items():
        if ma is None:
            print("  %s: too few rows" % g)
        else:
            print("  %s: rate %s=%s %s=%s -> %s" % (
                g, nameA, rounded(ma, 3), nameB, rounded(mb, 3),
                "same" if s else "different"))


def main(path, picks):
    head, body = load(path, picks)
    goals = ["Is_LM+", "Is_FE+"]
    li = head.index("LOC_method")
    rows = [r for r in body if r[li] != "?"]
    big = [r for r in rows if r[li] > 50]
    small = [r for r in rows if r[li] <= 50]
    res, d1 = compare(big, small, head, goals)
    report("LOC_method > 50 vs <= 50", ">50", "<=50", big, small, res)
    print("Data supports senior dev" if d1 else
          "No real difference: data does not support him")
    coin = "SAME"
    if "coin" in head:
        ci = head.index("coin")
        h = [r for r in body if r[ci] == "heads"]
        t = [r for r in body if r[ci] == "tails"]
        res2, d2 = compare(h, t, head, goals)
        report("coin check", "heads", "tails", h, t, res2)
        coin = "DIFFERENT" if d2 else "SAME"
    print("RESULT " + json.dumps({"named": "DIFFERENT" if d1 else "SAME",
                                  "coin": coin}))


if __name__ == "__main__":
    picks = [int(x) for x in sys.argv[2:]] or None
    main(sys.argv[1], picks)
