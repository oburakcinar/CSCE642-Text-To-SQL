"""Run a single read-only SQLite query and return its rows or a failure status."""

import math
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from time import monotonic
from typing import Literal


SQLValue = int | float | str | bytes | None
QueryStatus = Literal["ok", "invalid", "prohibited", "timeout", "row_limit"]

_READ_ACTIONS = {
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
}


@dataclass(frozen=True)
class QueryResult:
    status: QueryStatus
    columns: tuple[str, ...] = ()
    rows: tuple[tuple[SQLValue, ...], ...] = ()
    error: str | None = None


def execute_query(
    connection: sqlite3.Connection,
    sql: str,
    *,
    timeout_seconds: float = 1.0,
    max_rows: int = 1_000,
) -> QueryResult:
    """Execute SQL using a dedicated connection with no preinstalled callbacks."""
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be finite and positive")
    if max_rows < 1:
        raise ValueError("max_rows must be positive")

    denied = False

    def authorize(action, _first_arg, second_arg, _database, _source):
        nonlocal denied
        if action in _READ_ACTIONS and not (
            action == sqlite3.SQLITE_FUNCTION and second_arg == "load_extension"
        ):
            return sqlite3.SQLITE_OK
        denied = True
        return sqlite3.SQLITE_DENY

    deadline = monotonic() + timeout_seconds

    def deadline_reached():
        return monotonic() >= deadline

    length_limit = sqlite3.SQLITE_LIMIT_LENGTH
    previous_length_limit = connection.getlimit(length_limit)
    connection.setlimit(length_limit, min(previous_length_limit, 65_536))
    connection.set_authorizer(authorize)
    connection.set_progress_handler(deadline_reached, 1_000)
    try:
        with closing(connection.cursor()) as cursor:
            cursor.row_factory = None
            cursor.execute(sql)
            if cursor.description is None:
                return QueryResult("invalid", error="Expected a query that returns rows")
            columns = tuple(column[0] for column in cursor.description)
            rows = cursor.fetchmany(max_rows + 1)

        if deadline_reached():
            return QueryResult("timeout", error="Query exceeded the time limit")
        if len(rows) > max_rows:
            return QueryResult("row_limit", error=f"Query returned more than {max_rows} rows")
        return QueryResult("ok", columns, tuple(rows))
    except sqlite3.Error as error:
        if denied:
            return QueryResult("prohibited", error=str(error))
        if (
            getattr(error, "sqlite_errorcode", None) == sqlite3.SQLITE_INTERRUPT
            and deadline_reached()
        ):
            return QueryResult("timeout", error="Query exceeded the time limit")
        return QueryResult("invalid", error=str(error))
    finally:
        connection.set_progress_handler(None, 0)
        connection.set_authorizer(None)
        connection.setlimit(length_limit, previous_length_limit)
