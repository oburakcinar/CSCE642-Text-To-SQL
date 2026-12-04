"""Compare candidate and reference SQL by their results."""

from collections import Counter
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass

from .database import LARGE_STUDENT_COUNT, POPULATIONS, create_student_database
from .executor import QueryResult, QueryStatus, SQLValue, execute_query


@dataclass(frozen=True)
class ExecutionComparison:
    matches: bool
    statuses: dict[str, QueryStatus]

    @property
    def executed(self) -> bool:
        return all(status == "ok" for status in self.statuses.values())


def _execute_result_pairs(
    candidate_sql: str, reference_sql: str, *, large_table: bool
) -> Iterator[tuple[str, QueryResult, QueryResult]]:
    # The four courses can produce multiple enrollment rows per student.
    query_options = {"max_rows": 4 * LARGE_STUDENT_COUNT} if large_table else {}
    for population in POPULATIONS:
        with closing(create_student_database(population, large_table=large_table)) as connection:
            reference = execute_query(connection, reference_sql, **query_options)
            if reference.status != "ok":
                raise ValueError(f"Reference query failed on {population}: {reference.error}")
            candidate = execute_query(connection, candidate_sql, **query_options)
        yield population, candidate, reference


def compare_queries(
    candidate_sql: str, reference_sql: str, *, ordered: bool = False, large_table: bool = False
) -> ExecutionComparison:
    """Score a query and report its execution status for each population."""
    matches_all = True
    statuses = {}
    for population, candidate, reference in _execute_result_pairs(
        candidate_sql, reference_sql, large_table=large_table
    ):
        statuses[population] = candidate.status
        if candidate.status != "ok" or len(candidate.columns) != len(reference.columns):
            matches_all = False
            continue

        if ordered:
            matches = candidate.rows == reference.rows
        else:
            matches = Counter(candidate.rows) == Counter(reference.rows)
        if not matches:
            matches_all = False
    return ExecutionComparison(matches_all, statuses)


def execution_reward(
    candidate_sql: str, reference_sql: str, *, ordered: bool = False, large_table: bool = False
) -> int:
    """Return 1 when the candidate matches the reference on every population."""
    result = compare_queries(candidate_sql, reference_sql, ordered=ordered, large_table=large_table)
    return int(result.matches)


def _ordered_shared_rows(
    candidate_rows: tuple[tuple[SQLValue, ...], ...],
    reference_rows: tuple[tuple[SQLValue, ...], ...],
) -> int:
    """Count the longest shared subsequence so omitted rows can still earn credit."""
    if candidate_rows == reference_rows:
        return len(reference_rows)
    previous = [0] * (len(reference_rows) + 1)
    for candidate_row in candidate_rows:
        current = [0]
        for index, reference_row in enumerate(reference_rows, start=1):
            if candidate_row == reference_row:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[-1]))
        previous = current
    return previous[-1]


def execution_overlap_reward(
    candidate_sql: str, reference_sql: str, *, ordered: bool = False, large_table: bool = False
) -> float:
    """Average row intersection over union across the database populations."""
    scores = []
    for _, candidate, reference in _execute_result_pairs(
        candidate_sql, reference_sql, large_table=large_table
    ):
        if candidate.status != "ok" or len(candidate.columns) != len(reference.columns):
            continue
        if ordered:
            shared = _ordered_shared_rows(candidate.rows, reference.rows)
        else:
            shared = sum((Counter(candidate.rows) & Counter(reference.rows)).values())
        total = len(candidate.rows) + len(reference.rows) - shared
        scores.append(shared / total if total else 1.0)

    if len(scores) != len(POPULATIONS):
        return 0.0
    return sum(scores) / len(scores)
