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
    data = lib.ingest_csv_data(file)
    if len(data) < 2:
        result(best=[])
        return

    distances = lib.distance2best(data)
    ranked = sorted(range(len(distances)), key=lambda i: (distances[i], i))
    five = ranked[:5]

    _, maximise, minimise, _ = lib.sort_data(data)
    goal_positions = maximise + minimise
    for number in five:
        row = data[number + 1]
        values = {data[0][i]: row[i] for i in goal_positions}
        print(f"row {number}: distance={distances[number]:.6g}, goals={values}")
    result(best=five)


SKILLS = {"remember": remember}


if __name__ == "__main__":
    SKILLS[sys.argv[1]](sys.argv[2], *map(int, sys.argv[3:]))