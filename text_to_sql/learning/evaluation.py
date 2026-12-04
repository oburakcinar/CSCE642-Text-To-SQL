"""Evaluate the pretrained model and any supplied checkpoints on the same questions."""

from collections import defaultdict
from pathlib import Path
from typing import Literal

import torch
from transformers import GenerationConfig

from ..evaluator import compare_queries
from .data import DEFAULT_DATA_DIR, Question, Split, load_questions, sql_prompt
from .models import evaluation_device, load_model
from .rewards import extract_sql


def _summarize(predictions: list[dict]) -> dict:
    count = len(predictions)
    return {
        "questions": count,
        "execution_accuracy": sum(item["correct"] for item in predictions) / count,
        "execution_success_rate": sum(item["executed"] for item in predictions) / count,
    }


@torch.inference_mode()
def _evaluate_model(
    source: str | Path,
    questions: list[Question],
    device: torch.device,
    max_completion_length: int,
    *,
    large_table: bool,
) -> dict:
    model, tokenizer = load_model(source)
    model.to(device).eval()
    generation = GenerationConfig(
        do_sample=False,
        max_new_tokens=max_completion_length,
        eos_token_id=model.generation_config.eos_token_id or tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    predictions = []
    by_category = defaultdict(list)
    for example in questions:
        inputs = tokenizer.apply_chat_template(
            sql_prompt(example.question),
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(device)
        generated = model.generate(**inputs, generation_config=generation)
        completion = tokenizer.decode(generated[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        sql = extract_sql(completion)
        result = compare_queries(sql, example.sql, ordered=example.ordered, large_table=large_table)
        prediction = {
            "id": example.id,
            "question": example.question,
            "category": example.category,
            "reference_sql": example.sql,
            "generated_sql": sql,
            "correct": result.matches,
            "executed": result.executed,
            "execution_status": result.statuses,
        }
        predictions.append(prediction)
        by_category[example.category].append(prediction)

    return {
        "source": str(source),
        **_summarize(predictions),
        "by_category": {category: _summarize(items) for category, items in sorted(by_category.items())},
        "predictions": predictions,
    }


def evaluate_models(
    base_model: str,
    sft_checkpoint: Path | None = None,
    grpo_checkpoint: Path | None = None,
    *,
    split: Split,
    max_completion_length: int,
    cpu: bool,
    data_dir: Path = DEFAULT_DATA_DIR,
    only: Literal["pretrained", "sft", "grpo"] | None = None,
    large_table: bool = False,
) -> dict:
    available = {"pretrained": base_model, "sft": sft_checkpoint, "grpo": grpo_checkpoint}
    sources = {
        name: source for name, source in available.items()
        if source is not None and (only is None or name == only)
    }
    if not sources:
        raise ValueError(f"Provide --{only}-checkpoint to evaluate {only}")
    for source in sources.values():
        if isinstance(source, Path) and not source.is_dir():
            raise ValueError(f"Checkpoint directory does not exist at {source}")
    questions = load_questions(split, data_dir=data_dir)
    device = evaluation_device(cpu=cpu)
    return {
        "split": split,
        "data_dir": str(data_dir),
        "large_table": large_table,
        "device": str(device),
        "max_completion_length": max_completion_length,
        "models": {
            name: _evaluate_model(source, questions, device, max_completion_length, large_table=large_table)
            for name, source in sources.items()
        },
    }
