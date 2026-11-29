"""Topic definitions and SQL checks for GPT-generated question and SQL pairs."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Topic:
    category: str
    instructions: str


TOPICS = {
    "api_filtering": Topic(
        "filtering", "Return individual students matching a WHERE comparison or range. "
        "Vary the requested columns and the filter columns. Avoid aggregation, sorting, and limits.",
    ),
    "api_counting": Topic(
        "counting", "Ask how many students match a specific condition. Return a single count using COUNT.",
    ),
    "api_averages": Topic(
        "averages", "Ask for the average GPA of a specified group of students using AVG(gpa) without GROUP BY.",
    ),
    "api_grouping": Topic(
        "grouping", "Ask for a count or average per major or year using GROUP BY. "
        "Ask for groups represented by the qualifying rows.",
    ),
    "api_sorting": Topic(
        "sorting", "Ask for student rows in an explicit ORDER BY order. Vary columns and directions, "
        "state any tie-breaker, and return all qualifying rows.",
    ),
    "api_limits": Topic(
        "limits", "Ask for up to a stated number of students using ORDER BY and LIMIT. "
        "Vary the ranking, selected columns, and tie-breaker.",
    ),
    "api_exclusions": Topic(
        "exclusions", "Exclude one value, several values, or a closed GPA range using <> or !=, "
        "NOT IN, or NOT BETWEEN. Make the excluded values and endpoints explicit.",
    ),
    "api_disjunctive_filters": Topic(
        "compound_filters",
        "Combine AND and OR in row filters, with parentheses making each branch or shared filter clear.",
    ),
    "api_group_filters": Topic(
        "compound_filters",
        "Filter rows with WHERE, then filter groups with HAVING on a count or average. "
        "Vary the grouping columns and inclusive bounds.",
    ),
    "api_excluded_ranges": Topic(
        "compound_filters",
        "Use NOT BETWEEN to exclude a closed GPA range and AND to apply another filter. "
        "Make the excluded endpoints explicit in the question.",
    ),
}

_SQL_TOKEN = re.compile(r"'(?:''|[^'])*'|\d+(?:\.\d+)?|[a-z_][a-z_0-9]*|<>|!=|>=|<=|==|\S", re.I)


def sql_shape(sql: str) -> str:
    """Mask values and optional output aliases to spot reused query structures."""
    tokens = _SQL_TOKEN.findall(sql.lower())
    shape = []
    for index, token in enumerate(tokens):
        if token in ("as", ";") or (index and tokens[index - 1] == "as"):
            continue
        if token[0].isdigit() or token.startswith("'"):
            shape.append("?")
        else:
            shape.append({"!=": "<>", "==": "="}.get(token, token))
    return " ".join(shape)


def validate_generated_sql(topic: str, sql: str) -> None:
    shape = sql_shape(sql)
    tokens = shape.split()
    if (
        not shape.startswith("select ")
        or tokens.count("select") != 1
        or not re.search(r" from students(?: (?:where|group by|order by|limit)\b|$)", shape)
        or "join" in tokens
    ):
        raise ValueError("Use one SELECT from students")

    projection = shape.partition(" from ")[0]
    grouped = " group by " in shape
    ordered = " order by " in shape
    limited = " limit " in shape
    aggregate = re.search(r"\b(?:count|avg|sum|min|max|total|group_concat) \(", projection)
    where = shape.partition(" where ")[2]
    filters = re.split(r" group by | having | order by | limit ", where, maxsplit=1)[0].split()
    excluded_range = " not between " in f" {' '.join(filters)} "
    having = shape.partition(" having ")[2]

    match topic:
        case "api_filtering" if not filters or aggregate or grouped or ordered or limited:
            raise ValueError("Use WHERE to return individual matching rows")
        case "api_counting" if grouped or not re.fullmatch(r"select count \( [^()]+ \)", projection):
            raise ValueError("Return a single COUNT without GROUP BY")
        case "api_averages" if grouped or "avg ( gpa )" not in projection:
            raise ValueError("Use AVG(gpa) without GROUP BY")
        case "api_grouping" if not grouped or not aggregate or having:
            raise ValueError("Use an aggregate with GROUP BY and leave group restrictions to the HAVING topic")
        case "api_sorting" if not ordered or limited:
            raise ValueError("Use ORDER BY to sort all qualifying rows")
        case "api_limits" if not ordered or not limited:
            raise ValueError("Use ORDER BY together with LIMIT")
        case "api_exclusions" if not (
            "<>" in filters or " not in " in f" {' '.join(filters)} " or excluded_range
        ):
            raise ValueError("Use a negated row filter with <>, NOT IN, or NOT BETWEEN")
        case "api_disjunctive_filters" if not {"and", "or", "("} <= set(filters):
            raise ValueError("Use AND and OR with parentheses in the row filters")
        case "api_group_filters" if (
            not filters or not grouped or not re.search(r"\b(?:count|avg) \(", having)
        ):
            raise ValueError("Use WHERE, GROUP BY, and a COUNT or AVG expression in HAVING")
        case "api_excluded_ranges" if not excluded_range or filters.count("and") < 2:
            raise ValueError("Use NOT BETWEEN with a separate AND filter")
