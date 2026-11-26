import sys, json
from ezr import csv, same


def load(path, only=None):
    rows = list(csv(path))
    head, body = rows[0], rows[1:]
    if only:
        body = [body[i] for i in only if 0 <= i < len(body)]
    return head, body


def compare(xs, ys):
    xs = sorted(v for v in xs if isinstance(v, (int, float)) and not isinstance(v, bool))
    ys = sorted(v for v in ys if isinstance(v, (int, float)) and not isinstance(v, bool))
    if len(xs) < 2 or len(ys) < 2:
        return "SAME"
    return "SAME" if same(xs, ys) else "DIFFERENT"


def mean(t):
    t = [v for v in t if isinstance(v, (int, float))]
    return sum(t) / len(t) if t else float("nan")


def judge(label, body, goals, ga, gb, na, nb):
    verdict = "SAME"
    print("%s: %s n=%d vs %s n=%d" % (label, na, len(ga), nb, len(gb)))
    for name, at in goals:
        xs = [r[at] for r in ga]
        ys = [r[at] for r in gb]
        v = compare(xs, ys)
        print("  %-8s mean %.3f vs %.3f -> %s" % (name, mean(xs), mean(ys), v))
        if v == "DIFFERENT":
            verdict = "DIFFERENT"
    return verdict


def main(path, only=None):
    head, body = load(path, only)
    ix = {n: i for i, n in enumerate(head)}
    goals = [(n, ix[n]) for n in ("Is_LM+", "Is_FE+") if n in ix]
    loc = ix["LOC_method"]
    big = [r for r in body
           if isinstance(r[loc], (int, float)) and r[loc] > 50]
    small = [r for r in body
             if isinstance(r[loc], (int, float)) and r[loc] <= 50]
    named = judge("LOC_method > 50 vs <= 50", body, goals, big, small,
                  ">50", "<=50")
    coin = "SAME"
    if "coin" in ix:
        c = ix["coin"]
        h = [r for r in body if r[c] == "heads"]
        t = [r for r in body if r[c] == "tails"]
        coin = judge("coin heads vs tails", body, goals, h, t,
                     "heads", "tails")
    if named == "DIFFERENT":
        print("The data says methods over 50 lines differ in smelliness "
              "from shorter ones.")
    else:
        print("The data does not show methods over 50 lines differ from "
              "the rest; any gap looks like noise.")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    only = [int(a) for a in sys.argv[2:]] or None
    main(sys.argv[1], only)
