import json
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
    guesses = {number: table.guess_goals(row, known)
               for number, row in enumerate(table.rows)
               if not table.has_goals(row)}
    for number, goals in guesses.items():
        print(f"row {number}: {goals}")
    result(guesses=guesses)


# What each client claims, keyed by a goal column that identifies its file.
CLIENTS = {
    "Is_LM+": {"name": "smells",
    "says": "LOC_method is above 50",
    "claim": lambda table, row: table.cell(row, "LOC_method") > 50},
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


SKILLS = {"remember": remember, "guess": guess, "certify": certify, "flow": flow}


if __name__ == "__main__":
    SKILLS[sys.argv[1]](sys.argv[2], *map(int, sys.argv[3:]))
