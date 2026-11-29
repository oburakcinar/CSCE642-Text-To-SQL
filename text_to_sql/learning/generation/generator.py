"""Generate all dataset splits from scratch with GPT."""

import json
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from ...database import POPULATIONS, create_student_database
from ...executor import execute_query
from ..data import SPLITS, Question, Split, question_key, validate_data
from . import TOPICS, sql_shape, validate_generated_sql
from .client import DEFAULT_MODEL, STRING, TamuClient, items_schema, request_items
from .prompts import pair_prompt, verification_prompt


_BATCH_SIZE = 4
_ATTEMPTS = 4
_PAIR_SCHEMA = items_schema(id=STRING, question=STRING, sql=STRING)
_REVIEW_SCHEMA = items_schema(
    id=STRING, decision={"type": "string", "enum": ["accept", "reject"]}, reason=STRING,
)


def _check_query(topic: str, sql: str) -> None:
    validate_generated_sql(topic, sql)
    has_rows = False
    for population in POPULATIONS:
        with closing(create_student_database(population)) as connection:
            result = execute_query(connection, sql)
        if result.status != "ok":
            raise ValueError(f"SQL failed on {population}: {result.error}")
        has_rows |= bool(result.rows)
    if not has_rows:
        raise ValueError("Choose conditions that return rows on at least one population")


def _generate_pairs(
    client: TamuClient,
    model: str,
    topic: str,
    ids: list[str],
    rows: list[Question],
    used_questions: set[str],
    used_sql: set[str],
    *,
    split: Split,
) -> list[Question]:
    skill = TOPICS[topic]
    template = f"{topic}_{split}"
    pending = ids
    feedback: dict[str, str] = {}
    accepted: list[Question] = []
    for attempt in range(1, _ATTEMPTS + 1):
        prior_sql = [item.sql for item in rows + accepted if item.template == template][-16:]
        prompt = pair_prompt(skill.instructions, pending, feedback, prior_sql, attempt, split=split)
        try:
            drafts = request_items(client, model, prompt, pending, _PAIR_SCHEMA)
        except ValueError:
            feedback = {item_id: "Return a complete JSON item for each requested ID." for item_id in pending}
            continue

        candidates = []
        batch_questions = set()
        batch_sql = set()
        feedback = {}
        for item_id in pending:
            question = drafts[item_id]["question"].strip()
            sql = drafts[item_id]["sql"].strip()
            key, shape = question_key(question), sql_shape(sql)
            if not key or not question.isprintable() or "```" in question:
                feedback[item_id] = "Write one line of plain English."
                continue
            if key in used_questions or key in batch_questions or shape in used_sql or shape in batch_sql:
                feedback[item_id] = "Design a different question and SQL structure, beyond changing literal values."
                continue
            try:
                _check_query(topic, sql)
            except ValueError as error:
                feedback[item_id] = str(error)
                continue

            candidates.append(Question(item_id, template, skill.category, question, sql, " order by " in shape))
            batch_questions.add(key)
            batch_sql.add(shape)

        if candidates:
            try:
                reviews = request_items(
                    client, model, verification_prompt(candidates),
                    [item.id for item in candidates], _REVIEW_SCHEMA,
                )
            except ValueError:
                feedback.update({item.id: "The review response was incomplete. Draft this item again." for item in candidates})
                continue
            for item in candidates:
                review = reviews[item.id]
                if review["decision"] == "accept":
                    accepted.append(item)
                    used_questions.add(question_key(item.question))
                    used_sql.add(sql_shape(item.sql))
                else:
                    feedback[item.id] = review["reason"] or "Match the English question and the SQL exactly."

        pending = [item_id for item_id in pending if item_id in feedback]
        if not pending:
            break
    return accepted


def _add_split_pairs(
    client: TamuClient,
    model: str,
    split: Split,
    targets: dict[str, int],
    rows: list[Question],
    used_questions: set[str],
    used_sql: set[str],
) -> dict[str, int]:
    added = dict.fromkeys(TOPICS, 0)
    for topic, count in targets.items():
        template = f"{topic}_{split}"
        ids = [f"{template}-{index:03d}" for index in range(1, count + 1)]
        for start in range(0, len(ids), _BATCH_SIZE):
            new = _generate_pairs(
                client, model, topic, ids[start:start + _BATCH_SIZE], rows,
                used_questions, used_sql, split=split,
            )
            rows.extend(new)
            added[topic] += len(new)
    return added


def _publish_dataset(
    output_dir: Path,
    splits: dict[Split, list[Question]],
    metadata: dict,
) -> dict[str, int]:
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as temporary:
        staged = Path(temporary) / "dataset"
        staged.mkdir()
        for split, rows in splits.items():
            path = staged / f"{split}.jsonl"
            with path.open("w", encoding="utf-8") as file:
                for item in rows:
                    file.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")
        counts = validate_data(staged)
        (staged / "metadata.json").write_text(
            json.dumps({"splits": counts, **metadata}, indent=2) + "\n", encoding="utf-8"
        )
        staged.rename(output_dir)
    return counts


def generate_dataset(
    client: TamuClient,
    output_dir: Path,
    *,
    counts: dict[Split, int],
    model: str = DEFAULT_MODEL,
) -> dict[str, int]:
    """Generate all splits from scratch using only the schema and SQL skill prompts."""
    if output_dir.exists() or output_dir.is_symlink():
        raise ValueError(f"Dataset directory already exists at {output_dir}. Choose a new output directory.")
    if counts.keys() != set(SPLITS) or any(count < 1 for count in counts.values()):
        raise ValueError("Provide a positive requested count for each dataset split")

    splits: dict[Split, list[Question]] = {split: [] for split in SPLITS}
    used_questions: set[str] = set()
    used_sql: set[str] = set()
    accepted_by_topic = {}
    for split in SPLITS:
        per_topic, remainder = divmod(counts[split], len(TOPICS))
        targets = {topic: per_topic + (index < remainder) for index, topic in enumerate(TOPICS)}
        accepted_by_topic[split] = _add_split_pairs(
            client, model, split, targets, splits[split], used_questions, used_sql,
        )
        missing = [topic for topic, count in targets.items() if count and not accepted_by_topic[split][topic]]
        if missing:
            skills = ", ".join(topic.removeprefix("api_") for topic in missing)
            raise ValueError(f"GPT returned no accepted {split} pairs for these skills: {skills}")

    return _publish_dataset(output_dir, splits, {"generation": {
        "provider": "tamu",
        "model": model,
        "requested_splits": counts,
        "accepted_by_topic": accepted_by_topic,
        "accepted_by_category": {
            split: dict(Counter(item.category for item in rows)) for split, rows in splits.items()
        },
    }})
