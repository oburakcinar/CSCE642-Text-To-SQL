"""Load question splits, check their labels, and build trainer records."""

import json
import re
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ..database import POPULATIONS, STUDENT_SCHEMA, create_student_database
from ..executor import execute_query
from .generation import TOPICS, sql_shape, validate_generated_sql


DEFAULT_DATA_DIR = Path("data")
Split = Literal["train", "validation", "test"]
SPLITS: tuple[Split, ...] = ("train", "validation", "test")


@dataclass(frozen=True)
class Question:
    id: str
    template: str
    category: str
    question: str
    sql: str
    ordered: bool


def question_key(text: str) -> str:
    return " ".join(re.findall(r"\w+(?:\.\d+)?", text.casefold()))


def load_questions(split: Split, *, data_dir: Path = DEFAULT_DATA_DIR) -> list[Question]:
    path = data_dir / f"{split}.jsonl"
    if not path.is_file():
        raise ValueError(f"Missing dataset file {path}")
    questions = []
    ids = set()
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            try:
                item = Question(**json.loads(line))
            except (ValueError, TypeError) as error:
                raise ValueError(f"Invalid dataset record at {path} line {line_number}") from error
            fields = (item.id, item.template, item.category, item.question, item.sql)
            if not all(isinstance(value, str) and value.strip() for value in fields):
                raise ValueError(f"Expected nonempty text fields at {path} line {line_number}")
            if item.id in ids or not item.question.isprintable() or not question_key(item.question):
                raise ValueError(f"Invalid question or repeated ID at {path} line {line_number}")
            if type(item.ordered) is not bool:
                raise ValueError(f"Expected an ordering flag at {path} line {line_number}")
            if item.template.startswith("api_"):
                topic = item.template.removesuffix(f"_{split}")
                if (
                    topic not in TOPICS
                    or (topic == item.template and split != "train")
                    or item.category != TOPICS[topic].category
                    or not re.fullmatch(rf"{item.template}-\d{{3,}}", item.id)
                ):
                    raise ValueError(f"Invalid generated question label at {path} line {line_number}")
                validate_generated_sql(topic, item.sql)
                if item.ordered != (" order by " in sql_shape(item.sql)):
                    raise ValueError(f"Incorrect ordering label at {path} line {line_number}")
            ids.add(item.id)
            questions.append(item)
    if not questions:
        raise ValueError(f"Empty dataset split at {path}")
    return questions


def sql_prompt(question: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": "Write one read-only SQLite query to answer the question. Return SQL only.",
        },
        {"role": "user", "content": f"Schema:\n{STUDENT_SCHEMA}\nQuestion: {question}"},
    ]


def training_records(
    split: Split, *, supervised: bool, data_dir: Path = DEFAULT_DATA_DIR
) -> list[dict]:
    records = []
    for example in load_questions(split, data_dir=data_dir):
        record = {"prompt": sql_prompt(example.question)}
        if supervised:
            record["completion"] = [{"role": "assistant", "content": example.sql}]
        else:
            record.update(reference_sql=example.sql, ordered=example.ordered)
        records.append(record)
    return records


def validate_data(data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, int]:
    """Check split isolation, question uniqueness, and reference execution."""
    splits = {split: load_questions(split, data_dir=data_dir) for split in SPLITS}
    seen_ids = set()
    seen_templates = set()
    seen_questions = set()
    seen_shapes = {
        sql_shape(item.sql)
        for examples in splits.values()
        for item in examples
        if not item.template.startswith("api_")
    }
    for split, examples in splits.items():
        templates = {example.template for example in examples}
        if seen_templates & templates:
            raise ValueError(f"Expected disjoint question templates for {split}")
        seen_templates.update(templates)
        for example in examples:
            key = question_key(example.question)
            if key in seen_questions or example.id in seen_ids:
                raise ValueError(f"Duplicate question or ID for {example.id}")
            seen_ids.add(example.id)
            seen_questions.add(key)
            if example.template.startswith("api_"):
                shape = sql_shape(example.sql)
                if shape in seen_shapes:
                    raise ValueError(f"Repeated SQL structure for {example.id}")
                seen_shapes.add(shape)

    for population in POPULATIONS:
        with closing(create_student_database(population)) as connection:
            for examples in splits.values():
                for example in examples:
                    result = execute_query(connection, example.sql)
                    if result.status != "ok":
                        raise ValueError(f"Reference {example.id} failed on {population}: {result.error}")
    return {split: len(examples) for split, examples in splits.items()}
