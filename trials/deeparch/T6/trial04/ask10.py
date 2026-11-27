import sys, json
from ezr import csv, srand, shuffle, ranks
from ask7 import run


def main(argv):
    data = list(csv(argv[1]))
    header, raw = data[0], data[1:]
    ycol = [i for i, n in enumerate(header) if n.endswith(("+", "-"))][0]
    n = len(raw)
    given = [int(a) for a in argv[2:]] if len(argv) > 2 else None
    base = range(n) if given is None else [i for i in given if 0 <= i < n]
    pool = [i for i in base if raw[i][ycol] != "?"]
    name, labelled, picks, vals = run(argv[1], pool)
    truth = {i: raw[i][ycol] for i in pool}

    picker_vals = [vals[i] for i in labelled]
    srand(7)
    rnd = shuffle(pool)[:12]
    random_vals = [truth[i] for i in rnd]
    bi = min(pool, key=lambda i: (truth[i], i))
    best_vals = [truth[bi]] * 12

    res = ranks({"picker": picker_vals, "random": random_vals,
                 "best": best_vals})
    rk = res["ranks"]
    pick = picks[0]
    print("Metric: %s (lower is better)" % name)
    print("Picker (12 labelled): best %s, median %s; chose row %d"
          % (min(picker_vals), sorted(picker_vals)[len(picker_vals) // 2], pick))
    print("Random 12: best %s, median %s"
          % (min(random_vals), sorted(random_vals)[len(random_vals) // 2]))
    print("Cheapest ever: row %d, %s" % (bi, truth[bi]))
    print("Ranks (0 best, ties share): %s" % rk)
    print("RESULT " + json.dumps({"ranks": {"picker": rk["picker"],
                                            "random": rk["random"],
                                            "best": rk["best"]},
                                  "pick": pick}))


if __name__ == "__main__":
    main(sys.argv)
