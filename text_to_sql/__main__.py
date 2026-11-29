"""Run a supplied SQL query on the synthetic student records."""

import argparse
import sys
from contextlib import closing

from .database import POPULATIONS, create_student_database
from .executor import execute_query


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sql", help="A read-only SQLite query")
    parser.add_argument("--population", choices=POPULATIONS, default="primary")
    args = parser.parse_args()

    with closing(create_student_database(args.population)) as connection:
        result = execute_query(connection, args.sql)
    if result.status != "ok":
        print(f"{result.status}: {result.error}", file=sys.stderr)
        return 1

    print(result.columns)
    for row in result.rows:
        print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
