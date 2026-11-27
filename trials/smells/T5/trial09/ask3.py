import sys, json
from ezr import csv, same, adds


def load(path, keep=None):
    rows = list(csv(path))
    head, body = rows[0], rows[1:]
    if keep is not None:
        body = [body[i] for i in keep if 0 <= i < len(body)]
    return head, body


def differ(a, b):
    """True if the two lists of numbers really differ."""
    if len(a) < 2 or len(b) < 2:
        return False
    return not same(sorted(a), sorted(b))


def compare(body, idx, pick, goals):
    g1 = [r for r in body if pick(r) is True]
    g2 = [r for r in body if pick(r) is False]
    out, diff = {}, False
    for name, j in goals.items():
        a = [r[j] for r in g1 if r[j] != "?" and not isinstance(r[j], str)]
        b = [r[j] for r in g2 if r[j] != "?" and not isinstance(r[j], str)]
        d = differ(a, b)
        diff = diff or d
        out[name] = (len(a), adds(a).mu if a else None,
                     len(b), adds(b).mu if b else None, d)
    return diff, out


def fmt(x):
    return "n/a" if x is None else "%.3f" % x


def report(title, out):
    print(title)
    for k, (na, ma, nb, mb, d) in out.items():
        print("  %-8s group1 n=%d mean=%s | group2 n=%d mean=%s | %s" %
              (k, na, fmt(ma), nb, fmt(mb), "DIFFERENT" if d else "SAME"))


def main():
    path = sys.argv[1]
    keep = [int(x) for x in sys.argv[2:]] or None
    head, body = load(path, keep)
    goals = {n: head.index(n) for n in ("Is_LM+", "Is_FE+") if n in head}
    loc = head.index("LOC_method")

    def big(r):
        v = r[loc]
        if v == "?" or isinstance(v, str):
            return None
        return v > 50

    d1, o1 = compare(body, loc, big, goals)
    report("LOC_method > 50 (group1) vs rest (group2):", o1)
    named = "DIFFERENT" if d1 else "SAME"
    print("Smell rates in long vs short methods:", named)

    coin = "SAME"
    if "coin" in head:
        ci = head.index("coin")

        def heads(r):
            v = r[ci]
            return True if v == "heads" else (False if v == "tails" else None)
        d2, o2 = compare(body, ci, heads, goals)
        report("coin heads (group1) vs tails (group2):", o2)
        coin = "DIFFERENT" if d2 else "SAME"
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
