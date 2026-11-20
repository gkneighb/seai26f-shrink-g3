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

SKILLS = {"remember": remember, "guess": guess}


if __name__ == "__main__":
    SKILLS[sys.argv[1]](sys.argv[2], *map(int, sys.argv[3:]))
