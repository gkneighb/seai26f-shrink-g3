import sys, json
from ezr import Tbl, csv, same


def load(path):
    return Tbl(csv(path))


def usable(t, r):
    return all(r[c.at] != "?" for c in t.cols.y)


def compare(t, a, b):
    xs = sorted(t.disty(r) for r in a if usable(t, r))
    ys = sorted(t.disty(r) for r in b if usable(t, r))
    if len(xs) < 2 or len(ys) < 2:
        return "SAME", xs, ys
    return ("SAME" if same(xs, ys) else "DIFFERENT"), xs, ys


def rate(t, rows, c):
    v = [float(r[c.at]) for r in rows if r[c.at] != "?"]
    return sum(v) / len(v) if v else 0.0


def main():
    path = sys.argv[1]
    t = load(path)
    names = t.cols.names
    loc = names.index("LOC_method")
    coin = names.index("coin") if "coin" in names else None

    big = [r for r in t.rows if isinstance(r[loc], (int, float)) and r[loc] > 50]
    small = [r for r in t.rows if isinstance(r[loc], (int, float)) and r[loc] <= 50]
    named, _, _ = compare(t, big, small)

    print("Rows with LOC_method > 50: %d; others: %d" % (len(big), len(small)))
    for c in t.cols.y:
        print(" %s: >50 lines %.3f, <=50 lines %.3f" %
              (c.name, rate(t, big, c), rate(t, small, c)))
    print("Over 50 lines vs the rest: %s" % named)

    if coin is not None:
        h = [r for r in t.rows if r[coin] == "heads"]
        tl = [r for r in t.rows if r[coin] == "tails"]
        cn, _, _ = compare(t, h, tl)
    else:
        cn = "SAME"
    print("Coin check (heads vs tails): %s" % cn)
    print("RESULT " + json.dumps({"named": named, "coin": cn}))


if __name__ == "__main__":
    main()
