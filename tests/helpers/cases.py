# a test with a table of cases: {"what the case is": (input, expected)}
import pytest


# the test runs once for each row of the table, and the name of the row is shown when it fails
def cases(names, table):
    return pytest.mark.parametrize(names, table.values(), ids=table.keys())
