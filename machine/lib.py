from csv import reader
from math import sqrt


class NumColumn:
    """A numeric column: count, mean and sum_sq_dev, kept by Welford's method."""

    def __init__(self, name="", position=0):
        self.position = position
        self.name = name
        self.lo = 1e32
        self.hi = -1e32
        self.count = 0
        self.mean = 0
        self.sum_sq_dev = 0
        self.ideal = 0 if name.endswith("-") else 1

    def add(self, value):
        """Add a number, skips ? and words."""
        if value == "?": return value
        if not is_number(value): return value
        self.lo = min(self.lo, value)
        self.hi = max(self.hi, value)
        self.count += 1
        delta = value - self.mean
        self.mean +=  delta / self.count
        self.sum_sq_dev +=  delta * (value - self.mean)
        return value

    def spread(self):
        """Diversity: the standard deviation."""
        if self.count < 2:
            return 0
        return sqrt(max(self.sum_sq_dev, 0) / (self.count - 1))

    def normalize(self, value):
        """Scale a value to 0..1 with min-to-max. "?" comes back as "?"."""
        if value == "?":
            return value
        return (value - self.lo) / (self.hi - self.lo + 1e-32)

    def distance(self, a, b):
        """Gap between two cells; 0..1. Words: 0 if equal, else 1.
        A missing number is as far as possible from the other one."""
        if (a != "?" and not is_number(a)) or (b != "?" and not is_number(b)):
            return 1 if a != b else 0

        if a == "?" and b == "?":
            return 1
        a, b = self.normalize(a), self.normalize(b)
        if a == "?":
            a = 0 if b > 0.5 else 1
        if b == "?":
            b = 0 if a > 0.5 else 1
        return abs(a - b)


class Columns:
    """Header names sorted into roles. Suffixes decide the role: `+`/`-` are goals,
     `X` is ignored, and everything else is an input."""

    def __init__(self, names):
        self.names = names
        self.all = []
        self.inputs = []
        self.goals = []
        for position, name in enumerate(names):
            self.all.append(NumColumn(name, position))
            if name[-1] in "+-":
                self.goals.append(self.all[-1])
            elif name[-1] != "X":
                self.inputs.append(self.all[-1])

    def add(self, row):
        """Fold a row into every column"""
        for column in self.all:
            column.add(row[column.position])
        return row


class Table:
    """Rows, plus the column summaries those rows built."""

    def __init__(self, rows):
        """The first row is the header; the rest are data."""
        rows = iter(rows)
        self.rows = []
        self.columns = Columns(next(rows))
        for row in rows:
            self.add(row)

    def add(self, row):
        """Keep the row and update the column summaries."""
        self.rows.append(self.columns.add(row))
        return row

    def has_goals(self, row):
        """True if the row has any goals."""
        return any(row[column.position] != "?" for column in self.columns.goals)

    def ideal_distance(self, row):
        """Gap between a row's goals and the ideal. 0 is best. """
        return minkowski(self.columns.goals,
                         lambda goal: "?" if row[goal.position] == "?"
                         else abs(goal.normalize(row[goal.position]) - goal.ideal))

    def input_distance(self, row1, row2):
        """Gap between two rows over the input columns; 0..1."""
        return minkowski(self.columns.inputs,
        lambda column: column.distance(row1[column.position],row2[column.position]))

    def nearest_rows(self, row, rows=None):
        """The rows (default: all of them), nearest to `row` first."""
        return sorted(self.rows if rows is None else rows,
                    key=lambda other: self.input_distance(row, other))

    def guess_goals(self, row, known, k=5):
        """Guess the goals of a row, using mean of each goal over the k nearest rows."""
        neighbors = self.nearest_rows(row, known)[:k]
        return {goal.name: sum(n[goal.position] for n in neighbors) / len(neighbors) 
          for goal in self.columns.goals}
    

def minkowski(columns, column_gap):
    """Root mean square of column_gap over the columns.
    A "?" gap is skipped; 1.0 if none are left."""
    total, count = 0, 0
    for column in columns:
        gap = column_gap(column)
        if gap == "?":
            continue
        count += 1
        total += gap ** 2
    if count == 0:
        return 1.0
    return (total / count) ** 0.5


def ingest_csv_data(path):
    """
    Read a CSV file into a list of rows. The first row is the header.
    Blank lines are skipped. Each data cell becomes an int, a float, a
    word, or "?" for a missing value.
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


def is_number(value):
    """True for an int or a float."""
    return isinstance(value, (int, float))
