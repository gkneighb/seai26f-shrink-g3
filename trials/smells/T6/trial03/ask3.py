import sys, json
from ezr import Tbl, csv, same, cohen, cliffs, ks


def load(path):
    return Tbl(csv(path))


def scores(tbl, rows):
    ys = tbl.cols.y
    return sorted(tbl.disty(r) for r in rows
                  if all(isinstance(r[y.at], (int, float)) for y in ys))


def compare(tbl, a, b):
    xs, ys = scores(tbl, a), scores(tbl, b)
    if len(xs) < 2 or len(ys) < 2:
        return "SAME", xs, ys
    return ("SAME" if same(xs, ys) else "DIFFERENT"), xs, ys


def mean(t):
    return sum(t) / len(t) if t else float("nan")


def report(label, verdict, xs, ys):
    print("%s: n=%d vs n=%d, mean distance-to-smelly %.3f vs %.3f (lower = smellier) -> %s"
          % (label, len(xs), len(ys), mean(xs), mean(ys), verdict))
    if len(xs) >= 2 and len(ys) >= 2:
        print("  cohen=%.3f cliffs=%.3f ks=%.3f"
              % (cohen(xs, ys), cliffs(xs, ys), ks(xs, ys)))


def main(argv):
    tbl = load(argv[1])
    names = tbl.cols.names
    out = {"named": "SAME", "coin": "SAME"}
    if "LOC_method" in names:
        k = names.index("LOC_method")
        hi = [r for r in tbl.rows if isinstance(r[k], (int, float)) and r[k] > 50]
        lo = [r for r in tbl.rows if isinstance(r[k], (int, float)) and r[k] <= 50]
        v, xs, ys = compare(tbl, hi, lo)
        out["named"] = v
        report("LOC_method > 50 vs <= 50", v, xs, ys)
    if "coin" in names:
        k = names.index("coin")
        h = [r for r in tbl.rows if r[k] == "heads"]
        t = [r for r in tbl.rows if r[k] == "tails"]
        v, xs, ys = compare(tbl, h, t)
        out["coin"] = v
        report("coin heads vs tails", v, xs, ys)
    if out["named"] == "DIFFERENT":
        print("The data supports the senior dev: methods over 50 lines differ in smelliness.")
    else:
        print("The data does not support the 50-line rule: any gap looks like noise.")
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main(sys.argv)
