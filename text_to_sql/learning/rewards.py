"""Score generated SQL completions with binary and row-overlap rewards."""

import re
from collections.abc import Callable

from ..evaluator import execution_overlap_reward, execution_reward


_SQL_FENCE = re.compile(r"```(?:sql|sqlite)?[ \t]*\r?\n(.*?)```", re.IGNORECASE | re.DOTALL)


def extract_sql(text: str) -> str:
    text = text.strip()
    fenced = _SQL_FENCE.fullmatch(text)
    return fenced[1].strip() if fenced else text


def _score_completions(
    score: Callable[..., float],
    completions: list[list[dict[str, str]]],
    reference_sql: list[str],
    ordered: list[bool],
    *,
    large_table: bool,
) -> list[float]:
    return [
        float(score(
            extract_sql(completion[0]["content"]), reference,
            ordered=is_ordered, large_table=large_table,
        ))
        for completion, reference, is_ordered in zip(completions, reference_sql, ordered, strict=True)
    ]


def sql_reward(
    completions: list[list[dict[str, str]]],
    reference_sql: list[str],
    ordered: list[bool],
    *,
    large_table: bool = False,
    **_kwargs,
) -> list[float]:
    """Return one binary SQLite reward per TRL conversational completion."""
    return _score_completions(execution_reward, completions, reference_sql, ordered, large_table=large_table)


def sql_overlap_reward(
    completions: list[list[dict[str, str]]],
    reference_sql: list[str],
    ordered: list[bool],
    *,
    large_table: bool = False,
    **_kwargs,
) -> list[float]:
    """Return one fractional row-overlap reward per TRL conversational completion."""
    return _score_completions(execution_overlap_reward, completions, reference_sql, ordered, large_table=large_table)


GRPO_REWARDS = {"binary": sql_reward, "overlap": sql_overlap_reward}
