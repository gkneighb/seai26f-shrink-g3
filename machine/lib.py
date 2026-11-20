from csv import reader


def ingest_csv_data(path):
    """
    Read a CSV file into a list of rows. The first row is the header.
    Blank lines are skipped. Each data cell becomes an int, a float, a
    word, or "?" for a missing value. Row n of the data is data[n + 1].
    """
    data = []
    with open(path, "r", newline="") as f:
        for row in reader(f):
            if not row or all(not cell.strip() for cell in row):
                continue
            if not data:
                data.append(row)
            else:
                data.append([coerce(cell) for cell in row])
    return data


def coerce(cell):
    """Turn one cell into an int or a float if it can be; otherwise keep the text."""
    cell = cell.strip()
    if cell == "?":
        return "?"
    for kind in (int, float):
        try:
            return kind(cell)
        except ValueError:
            pass
    return cell


def sort_data(data):
    """
    Group the column positions by what the header name ends in:
      +  a goal to maximise
      -  a goal to minimise
      X  skipped
      anything else is an input
    Returns (inputs, maximise, minimise, skip), each a list of positions,
    so no column name is ever written in the code.
    """
    inputs, maximise, minimise, skip = [], [], [], []
    for i, name in enumerate(data[0]):
        if name.endswith("+"):
            maximise.append(i)
        elif name.endswith("-"):
            minimise.append(i)
        elif name.endswith("X"):
            skip.append(i)
        else:
            inputs.append(i)
    return inputs, maximise, minimise, skip


def is_number(value):
    return isinstance(value, (int, float))


def summarize_columns(data):
    """
    Find lo, hi and mean for each numeric column that is not skipped.
    Missing values ("?") are left out. Columns holding words are not
    summarised. The result is keyed by column name.
    """
    _, _, _, skip = sort_data(data)
    summary = {}
    for i, name in enumerate(data[0]):
        if i in skip:
            continue
        values = [row[i] for row in data[1:] if row[i] != "?"]
        if not values or not all(is_number(v) for v in values):
            continue
        summary[name] = {
            "lo": min(values),
            "hi": max(values),
            "mean": sum(values) / len(values),
        }
    return summary


def norm(summary, value):
    """
    Scale a value to 0..1 with (v - lo) / (hi - lo). The tiny number
    stops a divide by zero when a column never changes.
    """
    return (value - summary["lo"]) / (summary["hi"] - summary["lo"] + 1e-32)


def distance2best(data):
    """
    Return one distance per row: how far the row is from the best
    possible row. For each goal, take (1 - norm(v))^2 for a + goal or
    norm(v)^2 for a - goal. Average over the goals the row has (a "?"
    goal is skipped) and take the square root. This matches the
    scorer's d2h formula. A row with no known goals gets 1.0, the worst.
    """
    _, maximise, minimise, _ = sort_data(data)
    if not maximise and not minimise:
        return [0.0] * len(data[1:])
    summary = summarize_columns(data)
    header = data[0]
    distances = []
    for row in data[1:]:
        d2, used = 0, 0
        for i in maximise:
            if row[i] == "?":
                continue
            d2 += (1 - norm(summary[header[i]], row[i])) ** 2
            used += 1
        for i in minimise:
            if row[i] == "?":
                continue
            d2 += norm(summary[header[i]], row[i]) ** 2
            used += 1
        distances.append((d2 / used) ** 0.5 if used else 1.0)
    return distances