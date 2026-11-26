import sys, json
from ezr import csv, same


def fnum(v):
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)):
        return float(v)
    return None


def score(row, gi):
    vals = [fnum(row[i]) for i in gi]
    if any(v is None for v in vals):
        return None
    return sum(vals)


def compare(a, b):
    a, b = sorted(a), sorted(b)
    if len(a) < 2 or len(b) < 2:
        return "SAME"
    return "SAME" if same(a, b) else "DIFFERENT"


def mean(t):
    return sum(t) / len(t) if t else float("nan")


def main():
    rows = list(csv(sys.argv[1]))
    names, data = rows[0], rows[1:]
    gi = [i for i, n in enumerate(names) if n.endswith("+")]
    loc = names.index("LOC_method")
    coin = names.index("coin") if "coin" in names else None

    big, small, heads, tails = [], [], [], []
    for r in data:
        if len(r) < len(names):
            continue
        s = score(r, gi)
        if s is None:
            continue
        l = fnum(r[loc])
        if l is not None:
            (big if l > 50 else small).append(s)
        if coin is not None:
            c = str(r[coin]).strip().lower()
            if c == "heads":
                heads.append(s)
            elif c == "tails":
                tails.append(s)

    named = compare(big, small)
    cn = compare(heads, tails)
    print("Smell score = Is_LM+ + Is_FE+ per method (0..2).")
    print("LOC > 50: n=%d mean smell=%.3f; LOC <= 50: n=%d mean smell=%.3f -> %s"
          % (len(big), mean(big), len(small), mean(small), named))
    print("coin heads: n=%d mean=%.3f; tails: n=%d mean=%.3f -> %s"
          % (len(heads), mean(heads), len(tails), mean(tails), cn))
    if named == "DIFFERENT":
        print("The data backs the senior dev: methods over 50 lines differ in smelliness.")
    else:
        print("The data does not show a real difference at the 50-line mark.")
    print("RESULT " + json.dumps({"named": named, "coin": cn}))


if __name__ == "__main__":
    main()
