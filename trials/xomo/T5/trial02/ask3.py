import sys, json, statistics
from ezr import csv, same


def load(path, picks=None):
    rows = list(csv(path))
    head, body = rows[0], rows[1:]
    if picks:
        body = [body[i] for i in picks if 0 <= i < len(body)]
    return head, body


def split(body, test):
    a = [y for t, y in body if t is True]
    b = [y for t, y in body if t is False]
    return sorted(a), sorted(b)


def verdict(a, b):
    if len(a) < 2 or len(b) < 2:
        return "SAME"
    return "SAME" if same(a, b) else "DIFFERENT"


def med(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2] if xs else None


def main(argv):
    picks = [int(x) for x in argv[2:]] if len(argv) > 2 else None
    head, body = load(argv[1], picks)
    ix = {h: i for i, h in enumerate(head)}
    s, r = ix["SCED"], ix["RISKS-"]
    ok = [row for row in body
          if row[s] != "?" and row[r] != "?"]
    m = statistics.median([row[s] for row in ok]) if ok else 0
    pairs = [(row[s] > m, row[r]) for row in ok]
    hi, lo = split(pairs, None)
    named = verdict(hi, lo)

    coin = "SAME"
    if "coin" in ix:
        c = ix["coin"]
        cp = [(str(row[c]).strip().lower() == "heads", row[r])
              for row in body
              if row[r] != "?" and row[c] != "?"]
        h, t = split(cp, None)
        coin = verdict(h, t)

    print("SCED median: %s" % m)
    print("Relaxed schedule (SCED > median): n=%d, median RISKS-=%s"
          % (len(hi), med(hi)))
    print("Other plans: n=%d, median RISKS-=%s" % (len(lo), med(lo)))
    if named == "DIFFERENT":
        print("Risk differs between relaxed and other plans: not folklore "
              "(check the medians for the direction).")
    else:
        print("No real difference in risk between the groups: "
              "any gap is noise.")
    print("Coin check (heads vs tails): %s" % coin)
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main(sys.argv)
