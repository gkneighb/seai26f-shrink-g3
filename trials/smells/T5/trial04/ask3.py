import sys, json
from ezr import csv, same, adds


def load(path, pick=None):
    it = csv(path)
    head = next(it)
    rows = list(it)
    if pick:
        rows = [rows[i] for i in pick if 0 <= i < len(rows)]
    return head, rows


def compare(a, b):
    """Return (verdict, details) comparing two groups over each goal."""
    verdict = "SAME"
    info = []
    for name in a:
        xs, ys = sorted(a[name]), sorted(b[name])
        if len(xs) < 2 or len(ys) < 2:
            info.append((name, len(xs), len(ys), None, None, "too few"))
            continue
        mx, my = adds(xs).mu, adds(ys).mu
        s = same(xs, ys)
        if not s:
            verdict = "DIFFERENT"
        info.append((name, len(xs), len(ys), mx, my, "same" if s else "different"))
    return verdict, info


def split(head, rows, test, goals):
    a = {g: [] for g in goals}
    b = {g: [] for g in goals}
    for r in rows:
        side = test(r)
        if side is None:
            continue
        for g in goals:
            v = r[head.index(g)]
            if v == "?" or isinstance(v, str):
                continue
            (a if side else b)[g].append(v)
    return a, b


def report(title, verdict, info):
    print(title)
    for name, n1, n2, m1, m2, s in info:
        if m1 is None:
            print("  %s: n=%d vs %d, %s" % (name, n1, n2, s))
        else:
            print("  %s: n=%d vs %d, mean %.3f vs %.3f -> %s"
                  % (name, n1, n2, m1, m2, s))
    print("  verdict:", verdict)


def main(path, pick=None):
    head, rows = load(path, pick)
    goals = [g for g in ("Is_LM+", "Is_FE+") if g in head]
    out = {"named": "SAME", "coin": "SAME"}

    if "LOC_method" in head:
        k = head.index("LOC_method")

        def t(r):
            v = r[k]
            if v == "?" or isinstance(v, str):
                return None
            return v > 50
        a, b = split(head, rows, t, goals)
        out["named"], info = compare(a, b)
        report("LOC_method > 50 (first) vs <= 50 (second)", out["named"], info)

    if "coin" in head:
        k = head.index("coin")

        def t(r):
            return True if r[k] == "heads" else (False if r[k] == "tails" else None)
        a, b = split(head, rows, t, goals)
        out["coin"], info = compare(a, b)
        report("coin heads (first) vs tails (second)", out["coin"], info)

    if out["named"] == "DIFFERENT":
        print("The data shows methods over 50 lines differ in smell rates from the rest.")
    else:
        print("The data does not show a real difference for the 50-line rule.")
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: script.py <csv> [row numbers]")
    pick = [int(x) for x in sys.argv[2:]] or None
    main(sys.argv[1], pick)
