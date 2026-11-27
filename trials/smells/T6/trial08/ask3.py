import sys, json
from ezr import Tbl, csv, same, cohen, cliffs, ks


def d2h_values(t, rows):
    ys = t.cols.y
    out = []
    for r in rows:
        if any(r[y.at] == "?" for y in ys):
            continue
        out.append(t.disty(r))
    return sorted(out)


def compare(t, a, b, label):
    xs, ys = d2h_values(t, a), d2h_values(t, b)
    if len(xs) < 2 or len(ys) < 2:
        print("%s: too few rows (%d vs %d); treated as SAME" % (label, len(xs), len(ys)))
        return "SAME"
    verdict = "SAME" if same(xs, ys) else "DIFFERENT"
    print("%s: n=%d vs %d, mean d2h %.3f vs %.3f, cohen=%.3f cliffs=%.3f ks=%.3f -> %s" % (
        label, len(xs), len(ys), sum(xs) / len(xs), sum(ys) / len(ys),
        cohen(xs, ys), cliffs(xs, ys), ks(xs, ys), verdict))
    return verdict


def rate(t, rows, name):
    at = t.cols.names.index(name)
    v = [r[at] for r in rows if r[at] != "?"]
    return sum(v) / len(v) if v else float("nan")


def main(path, picks=None):
    t = Tbl(csv(path))
    names = t.cols.names
    loc = names.index("LOC_method")
    big = [r for r in t.rows if r[loc] != "?" and r[loc] > 50]
    small = [r for r in t.rows if r[loc] != "?" and r[loc] <= 50]
    print("LOC>50: %d methods, LOC<=50: %d methods" % (len(big), len(small)))
    for g in ("Is_LM+", "Is_FE+"):
        print("  %s smell rate: LOC>50 %.3f vs LOC<=50 %.3f" % (
            g, rate(t, big, g), rate(t, small, g)))
    named = compare(t, big, small, "LOC>50 vs rest")

    coin = "SAME"
    if "coin" in names:
        c = names.index("coin")
        heads = [r for r in t.rows if r[c] == "heads"]
        tails = [r for r in t.rows if r[c] == "tails"]
        coin = compare(t, heads, tails, "coin heads vs tails")
    print("Answer: the data %s the senior dev's 50-line rule." % (
        "supports" if named == "DIFFERENT" else "does not support"))
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
