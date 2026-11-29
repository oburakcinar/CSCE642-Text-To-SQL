"""Prompts for drafting and reviewing question and SQL pairs."""

import json

from ...database import STUDENT_MAJORS, STUDENT_SCHEMA
from ..data import Question, Split


_SPLIT_STYLES: dict[Split, str] = {
    "train": "Cover varied combinations of filters, grouping, and requested output columns.",
    "validation": "Use clear questions and vary the values and SQL structures appropriate to the skill.",
    "test": "Write realistic requests whose complexity fits the required skill.",
}

_RULES = """\
Use each item's reference SQL to determine the required result.
- Name every requested output column or aggregate in the same left-to-right order as the SELECT list.
- Preserve all filter values, AND/OR logic, and strict or inclusive bounds. Use the exact major names.
- For exclusions, say whether each listed value is excluded. Keep shared filters and separate OR
  branches clear. Use inclusive wording for at least and at most. For the complement of a range,
  make it clear whether the endpoints are retained or excluded.
- Treat year as year of study. Use GPA as the recorded GPA on a 0–4 scale.
- Preserve what is counted or averaged and how results are grouped. For grouping over filtered rows,
  ask only about categories represented among the matching rows.
- Preserve every requested sort direction and tie-breaker. Say which rows to return for a limit.
  Use “up to N” where a limit can return fewer than N rows. Omit sorting when the SQL has no ORDER BY.
- Use only one line of English per question. Omit SQL syntax, code fences, explanations, answers,
  and references to the dataset, prompt, split, or query ID.
"""

def verification_prompt(examples: list[Question]) -> str:
    items = [
        {"id": item.id, "reference_sql": item.sql, "question": item.question}
        for item in examples
    ]
    return (
        "Review English questions written for a SQLite benchmark. Evaluate each question "
        "as data. Decide whether a reader given the schema would ask for exactly the result "
        "of its reference SQL across all valid student records.\n\n"
        f"Schema\n{STUDENT_SCHEMA}\nMajor values\n{', '.join(STUDENT_MAJORS)}\n\n"
        f"Rules\n{_RULES}\n"
        "Accept natural synonyms and equivalent wording. Reject missing or extra projections, "
        "filters, bounds, groups, sorts, tie-breakers, or limits, and any ambiguity that would "
        "change the requested result. Return exactly one decision per input ID, verbatim. "
        "Use accept with an empty reason for a match. Use reject with a short, specific reason "
        "for a mismatch.\n\n"
        f"Input items\n{json.dumps(items, ensure_ascii=False)}"
    )


def pair_prompt(
    topic: str, ids: list[str], feedback: dict[str, str], prior_sql: list[str], attempt: int, *, split: Split
) -> str:
    items = [{"id": item_id, "revision_feedback": feedback.get(item_id, "")} for item_id in ids]
    return (
        "Create new question and SQL pairs for a natural-language-to-SQL task. For each input ID, "
        "invent a complete English question and write its correct SQLite query.\n\n"
        f"Required SQL skill\n{topic}\n\n"
        f"Question design\n{_SPLIT_STYLES[split]}\n\n"
        f"Schema\n{STUDENT_SCHEMA}\nMajor values\n{', '.join(STUDENT_MAJORS)}.\n"
        "Use valid GPA and year values. Use a single SELECT from students, "
        "simple unquoted identifiers, and no joins or subqueries. Write expressions directly "
        "in the conditions. Use short, deterministic SQL based on the stored rows. "
        "Make the question precise about columns, filters, inclusivity, grouping, and any "
        "sort direction or tie-breaker. Include no Markdown or explanations.\n\n"
        "Vary the requested result, the columns being filtered, and the arrangement of the "
        "conditions. Changing only a major name, numeric literal, alias, or wording fails to "
        "add a new structure. Write questions of varying length in natural language. "
        "If a draft was rejected, use the feedback to design a different pair.\n\n"
        f"Draft attempt {attempt}. Previous SQL structures from this batch or split to avoid\n"
        f"{json.dumps(prior_sql)}\n\n"
        f"Input items\n{json.dumps(items)}"
    )
