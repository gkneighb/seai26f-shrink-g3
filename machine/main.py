import json
import random
import sys
import lib


def result(**fields):
    """Print the RESULT line the harness reads. It must be the last line."""
    print("RESULT", json.dumps(fields))


def remember(file, *_):
    """
    Print the five rows closest to the best possible row, then a RESULT
    line with their row numbers. Ties go to the lower row number.
    """
    table = lib.Table(lib.ingest_csv_data(file))
    distances = [table.ideal_distance(row) for row in table.rows]
    ranked = sorted(range(len(distances)), key=lambda i: distances[i])
    five = ranked[:5]

    for number in five:
        row = table.rows[number]
        values = {column.name: row[column.position] for column in table.columns.goals}
        print(f"row {number}: distance={distances[number]:.6g}, goals={values}")
    result(best=five)


def guess(file, *_):
    """Print the guesses for every row whose goals are ?, then a RESULT line with the guesses."""
    table = lib.Table(lib.ingest_csv_data(file))
    known = [row for row in table.rows if table.has_goals(row)]
    ranker = lib.Table([table.columns.names] + known)
    ys = [ranker.ideal_distance(row) for row in ranker.rows]
    top = {column.position for column in ranker.relevant_inputs(ys)[:5]}
    columns = [column for column in table.columns.inputs if column.position in top] or None
    guesses = {number: table.guess_goals(row, known, columns=columns)
               for number, row in enumerate(table.rows)
               if not table.has_goals(row)}
    for number, goals in guesses.items():
        print(f"row {number}: {goals}")
    result(guesses=guesses)


# What each client claims, keyed by a goal column that identifies its file.
CLIENTS = {
    "Is_LM+": {"name": "smells",
    "says": "LOC_method is above 50",
    "claim": lambda table, row: table.cell(row, "LOC_method") > 50,
    "blame": "best",
    "fix": lambda table: [all(row[g.position] == 0 for g in table.columns.goals)
                     for row in table.rows]},
    "Aws-theano-": {"name": "deeparch",
    "says": "batch size drives the bill",
    "claim": lambda table, row: table.cell(row, "batch_size") == 1,
    "blame": "worst",
    "fix": lambda table: table.quarter_marks(share=0.5),
    "spot": "outcome"},
    "RISKS-": {"name": "xomo",
    "says": "a relaxed schedule (SCED above its median) carries less risk",
    "claim": lambda table, row: table.cell(row, "SCED") > table.middle("SCED"),
    "goals": ["RISKS-"],
    "blame": "worst",
    "fix": lambda table: [not mark for mark in table.quarter_marks(
        worst=True, goals=[g for g in table.columns.goals if g.name == "RISKS-"])],
    "spot": "outcome"},
}


def client_of(table):
    """The CLIENTS entry for this file, found by its goal names; None if there is none."""
    for goal in table.columns.goals:
        if goal.name in CLIENTS:
            return CLIENTS[goal.name]
    return None


def verdict(table, test, goals=None):
    """Same or Different: do the rows that pass test differ in distance to best from the rest?"""
    yes = [table.ideal_distance(row, goals) for row in table.rows if test(row)]
    no = [table.ideal_distance(row, goals) for row in table.rows if not test(row)]
    return "SAME" if lib.statistically_same(yes, no) else "DIFFERENT"


def certify(file, *_):
    """Is the client's claim a real difference in the goals?
    Also checks a coin split; prints both verdicts."""
    table = lib.Table(lib.ingest_csv_data(file))
    client = client_of(table)
    if client is None:
        print("No claim is recorded for this data.")
        return
    goals = (None if client.get("goals") is None
             else [g for g in table.columns.goals if g.name in client["goals"]])
    named = verdict(table, lambda row: client["claim"](table, row), goals)
    coin = verdict(table, lambda row: table.cell(row, "coin") == "heads", goals)
    print(f"{client['name']}: {client['says']}: {named}; the coin check: {coin}.")
    result(named=named, coin=coin)


def flow(file, *_):
    """Rows arrive in order; flag the ones expected in the best quarter."""
    data = lib.ingest_csv_data(file)
    seen = lib.Table([data[0]])
    flagged = []
    for number, row in enumerate(data[1:]):
        if len(seen.rows) >= 10 and seen.estimate_distance(row) <= seen.quarter_edge():
            flagged.append(number)
        seen.add(row)
    print(f"Flagged {len(flagged)} of {len(data) - 1} rows as likely in the best quarter.")
    result(flagged=flagged)


def blame(file, *_):
    """Which inputs set the client's quarter apart? Ranks each input by its best cut;
    prints up to six ranges, the clearest first."""
    table = lib.Table(lib.ingest_csv_data(file))
    client = client_of(table)
    if client is None:
        print("No client is recorded for this data.")
        return
    marks = table.quarter_marks(worst=client["blame"] == "worst")
    cuts = []
    for column in table.columns.inputs:
        cut = table.best_cut(column, marks)
        if cut is not None:
            cuts.append((cut[0], column, cut[1]))
    best_six = sorted(cuts, key=lambda c: c[0])[:6]
    factors = []
    for score, column, value in best_six:
        pairs = [(row[column.position], mark) for row, mark in zip(table.rows, marks)
             if row[column.position] != "?"]
        under = [p for p in pairs if p[0] <= value]
        over = [p for p in pairs if p[0] > value]
        side = max(under, over, key=lambda s: sum(m for _, m in s) / len(s))
        xs = [x for x, _ in side]
        factors.append({"column": column.name, "lo": min(xs), "hi": max(xs)})
    for factor in factors:
        print(f"{factor['column']}: {factor['lo']} to {factor['hi']}")
    result(factors=factors)


def justify(file, a, b):
    """Which of rows a and b is nearer the ideal? Gives the goals,
    then the inputs where the two rows are farthest apart, ranked by how far apart."""
    table = lib.Table(lib.ingest_csv_data(file))
    row_a = table.rows[a]
    row_b = table.rows[b]
    columns = table.columns.goals + table.widest_gaps(row_a, row_b)[:4]
    better = "a" if table.ideal_distance(row_a) <= table.ideal_distance(row_b) else "b"
    reasons = [{"column": column.name, "a": row_a[column.position], "b": row_b[column.position]}
        for column in columns]
    nearer, farther = (a, b) if better == 'a' else (b, a)
    print(f"Row {nearer} is nearer the ideal than row {farther}.")
    for reason in reasons:
        print(f"{reason['column']}: a={reason['a']}, b={reason['b']}")
    result(better=better, reasons=reasons)


def choose(file, *_):
    """Look at only 12 rows' goals, chosen by the picker; print them best first."""
    pool = lib.Pool(lib.ingest_csv_data(file))
    picks = pool.pick(12, random.Random(1))
    print(f"Review these {len(picks)} rows, best first:")
    for number in picks:
        row = pool.table.rows[number]
        goals = {goal.name: row[goal.position] for goal in pool.table.columns.goals}
        print(f"row {number}: {goals}")
    result(labelled=pool.bought, picks=picks)


def spot(file, *_):
    """Print the five strangest rows: odd settings, or (when the client asks) an odd outcome."""
    table = lib.Table(lib.ingest_csv_data(file))
    client = client_of(table)
    if client and client.get("spot") == "outcome":
        ys = [table.ideal_distance(row) for row in table.rows]
        columns = table.relevant_inputs(ys)[:5] or table.columns.inputs
        distances = [
            abs(table.ideal_distance(row)
                - table.estimate_distance(row, columns=columns))
            for row in table.rows]
    else:
        distances = [table.distance_to_nearest_other(row) for row in table.rows]
    ranked = sorted(range(len(distances)),
                    key=lambda number: (-distances[number], number))
    strange = ranked[:5]
    for number in strange:
        print(f"row {number}: distance={distances[number]:.6g}")
    result(strange=strange)


def race(file, *_):
    """Compare repeated picker and random choices with the true best row."""
    data = lib.ingest_csv_data(file)
    table = lib.Table(data)
    picker = []
    random_twelve = []
    for seed in range(1, 21):
        picks = lib.Pool(data).pick(12, random.Random(seed))
        picker.append(table.ideal_distance(table.rows[picks[0]]))

        rng = random.Random(1000 + seed)
        sample = rng.sample(range(len(table.rows)), 12)
        random_twelve.append(min(table.ideal_distance(table.rows[number])
                                 for number in sample))

    best = min(table.ideal_distance(row) for row in table.rows)
    lists = {"best": [best] * 20,
            "picker": picker,
            "random": random_twelve}
    ranks = lib.rank_lists(lists)
    chosen = lib.Pool(data).pick(12, random.Random(1))[0]

    for name in ("picker", "random", "best"):
        values = sorted(lists[name])
        median = values[len(values) // 2]
        print(f"{name}: rank={ranks[name]}, median_distance={median:.6g}")
    result(ranks=ranks, pick=chosen)


def fix(file, number, size=1):
    """The smallest change to one input that gets the row to the client's target."""
    table = lib.Table(lib.ingest_csv_data(file))
    client = client_of(table)
    if client is None:
        print("No target is recorded for this data.")
        return
    row = table.rows[number]
    marks = client["fix"](table)
    good = [r for r, mark in zip(table.rows, marks) if mark]
    if not good:
        print("No row meets the target.")
        result(changes={})
        return
    nears = table.nearest_rows(row, good)[:5]
    changes = {}
    for c in table.relevant_inputs([int(mark) for mark in marks]):
        values = sorted(n[c.position] for n in nears)
        middle = values[len(values) // 2]
        if c.distance(row[c.position], middle) > 0:
            changes[c.name] = middle
        if len(changes) == size:
            break
    if not changes:
        near = nears[0]
        changes = {c.name: near[c.position] for c in table.widest_gaps(row, near)[:size]}
    for name, value in changes.items():
        print(f"Change {name} from {table.cell(row, name)} to {value}.")
    result(changes=changes)


SKILLS = {"remember": remember, "guess": guess, "certify": certify,
    "flow": flow, "blame": blame, "justify": justify, "choose": choose,
    "spot": spot, "race": race, "fix": fix}


if __name__ == "__main__":
    SKILLS[sys.argv[1]](sys.argv[2], *map(int, sys.argv[3:]))
