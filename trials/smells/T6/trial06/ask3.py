import sys
import json
import ezr


def load(path):
    return list(ezr.csv(path))


def compare(a, b):
    """Return 'SAME' or 'DIFFERENT' for two lists of numbers."""
    if len(a) < 2 or len(b) < 2:
        return "SAME"
    return "SAME" if ezr.same(sorted(a), sorted(b)) else "DIFFERENT"


def goal_values(rows, idx, goals):
    """For each goal, the values of the rows in idx (skipping '?')."""
    out = {}
    for name, at in goals.items():
        out[name] = [float(rows[i][at]) for i in idx
                     if rows[i][at] != "?"]
    return out


def judge(rows, ga, gb, goals, label):
    verdict = "SAME"
    for name in goals:
        a = goal_values(rows, ga, {name: goals[name]})[name]
        b = goal_values(rows, gb, {name: goals[name]})[name]
        v = compare(a, b)
        ma = sum(a) / len(a) if a else float("nan")
        mb = sum(b) / len(b) if b else float("nan")
        print("%s | %s: group A n=%d rate=%.3f, group B n=%d rate=%.3f -> %s"
              % (label, name, len(a), ma, len(b), mb, v))
        if v == "DIFFERENT":
            verdict = "DIFFERENT"
    return verdict


def analyse(header, rows):
    goals = {n: i for i, n in enumerate(header) if n in ("Is_LM+", "Is_FE+")}
    loc = header.index("LOC_method")
    big, small = [], []
    for i, r in enumerate(rows):
        v = r[loc]
        if v == "?":
            continue
        (big if v > 50 else small).append(i)
    named = judge(rows, big, small, goals, "LOC>50 vs rest")

    coin = "SAME"
    if "coin" in header:
        c = header.index("coin")
        heads = [i for i, r in enumerate(rows) if r[c] == "heads"]
        tails = [i for i, r in enumerate(rows) if r[c] == "tails"]
        coin = judge(rows, heads, tails, goals, "coin heads vs tails")
    return named, coin


def main(path, picks=None):
    data = load(path)
    header, rows = data[0], data[1:]
    named, coin = analyse(header, rows)
    if named == "DIFFERENT":
        print("Methods over 50 LOC differ from the rest in smell rates: "
              "the data supports the senior dev.")
    else:
        print("Methods over 50 LOC do not really differ from the rest: "
              "the data does not support the 50-line rule.")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
