"""Run the student-records fine-tuning and evaluation pipeline."""

import argparse
import json
import math
import os
from importlib.util import find_spec
from pathlib import Path

from ..database import LARGE_STUDENT_COUNT
from .data import DEFAULT_DATA_DIR, validate_data
from .generation.client import API_KEY_ENV, DEFAULT_MODEL
from .rewards import GRPO_REWARDS
from .settings import BASE_MODEL, DEFAULT_COMPLETION_LENGTH, TrainingOptions


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return value


def _positive_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("Expected a finite positive number")
    return value


def _dataset_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Dataset directory (default: data)")


def _generation_output_dir() -> Path:
    base = Path("runs/generated-data")
    output = base
    suffix = 2
    while output.exists() or output.is_symlink():
        output = base.with_name(f"{base.name}-{suffix}")
        suffix += 1
    return output


def _training_parser(subcommands, stage: str, help_text: str, *, learning_rate: float):
    parser = subcommands.add_parser(stage, help=help_text)
    parser.add_argument("--output-dir", type=Path, default=Path("runs") / stage)
    parser.add_argument("--epochs", type=_positive_float, default=2 if stage == "sft" else 1)
    parser.add_argument("--learning-rate", type=_positive_float, default=learning_rate)
    parser.add_argument("--batch-size", type=_positive_int, default=2, help="Batch size per device")
    parser.add_argument("--gradient-accumulation-steps", type=_positive_int, default=2)
    parser.add_argument("--max-steps", type=_positive_int, default=-1, help="Override the epoch count")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true", help="Run on CPU")
    _dataset_args(parser)
    return parser


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    validate = subcommands.add_parser("validate-data", help="Validate the dataset against SQLite")
    _dataset_args(validate)

    generate = subcommands.add_parser("generate-data", help="Generate all three splits from scratch with GPT")
    generate.add_argument("--output-dir", type=Path, help="Dataset directory (default: next unused runs/generated-data path)")
    generate.add_argument("--train-count", type=_positive_int, default=165)
    generate.add_argument("--validation-count", type=_positive_int, default=51)
    generate.add_argument("--test-count", type=_positive_int, default=69)

    generate.add_argument("--model", default=DEFAULT_MODEL, help=f"TAMU model ID (default: {DEFAULT_MODEL})")

    sft = _training_parser(subcommands, "sft", "Train the supervised baseline", learning_rate=2e-4)
    sft.add_argument("--base-model", default=BASE_MODEL)

    grpo = _training_parser(subcommands, "grpo", "Fine-tune with GRPO", learning_rate=5e-6)
    grpo_source = grpo.add_mutually_exclusive_group(required=True)
    grpo_source.add_argument("--base-model", dest="source", metavar="MODEL", help="Pretrained model ID or directory")
    grpo_source.add_argument("--sft-checkpoint", dest="source", type=Path, metavar="DIR", help="Saved SFT checkpoint")
    grpo.add_argument("--num-generations", type=_positive_int, default=4, help="Completions per prompt")
    grpo.add_argument("--max-completion-length", type=_positive_int, default=DEFAULT_COMPLETION_LENGTH)
    grpo.add_argument("--temperature", type=_positive_float, default=0.8)
    grpo.add_argument("--reward", choices=GRPO_REWARDS, default="binary", help="Reward function (default: binary)")

    evaluate = subcommands.add_parser("evaluate", help="Evaluate the base model and any supplied checkpoints")
    evaluate.add_argument("--base-model", default=BASE_MODEL)
    evaluate.add_argument("--sft-checkpoint", type=Path)
    evaluate.add_argument("--grpo-checkpoint", type=Path)
    evaluate.add_argument("--only", choices=("pretrained", "sft", "grpo"), help="Evaluate a single model")
    evaluate.add_argument("--split", choices=("validation", "test"), default="test")
    evaluate.add_argument("--max-completion-length", type=_positive_int, default=DEFAULT_COMPLETION_LENGTH)
    evaluate.add_argument("--output", type=Path, help="Override the default report path")
    evaluate.add_argument("--cpu", action="store_true", help="Run on CPU")
    _dataset_args(evaluate)

    for command in (grpo, evaluate):
        command.add_argument(
            "--large-table", action="store_true",
            help=f"Use {LARGE_STUDENT_COUNT:,} students per SQLite population",
        )

    args = parser.parse_args()
    if args.command == "generate-data":
        from .generation.client import APIError, TamuClient
        from .generation.generator import generate_dataset

        key = os.environ.get(API_KEY_ENV, "").strip()
        if not key:
            parser.exit(1, f"Set {API_KEY_ENV} in the environment to use TAMU AI Chat.\n")
        output_dir = args.output_dir if args.output_dir is not None else _generation_output_dir()
        print(f"Generating datasets in {output_dir}", flush=True)
        try:
            counts = generate_dataset(
                TamuClient(key), output_dir, model=args.model,
                counts={
                    "train": args.train_count,
                    "validation": args.validation_count,
                    "test": args.test_count,
                },
            )
        except (APIError, OSError, ValueError) as error:
            parser.exit(1, f"Dataset generation failed. {error}\n")
        print(json.dumps(counts, indent=2))
        print(f"Saved datasets to {output_dir}")
        return

    if not args.data_dir.is_dir():
        parser.exit(1, f"Dataset directory {args.data_dir} is missing.\n")
    if args.command == "validate-data":
        try:
            counts = validate_data(args.data_dir)
        except (OSError, ValueError) as error:
            parser.exit(1, f"Dataset validation failed. {error}\n")
        print(json.dumps(counts, indent=2))
        return

    if find_spec("trl") is None:
        parser.exit(1, "Install the training dependencies with pip install -r requirements-training.txt\n")

    if args.command == "evaluate":
        from .evaluation import evaluate_models

        report = evaluate_models(
            args.base_model,
            args.sft_checkpoint,
            args.grpo_checkpoint,
            split=args.split,
            max_completion_length=args.max_completion_length,
            cpu=args.cpu,
            data_dir=args.data_dir,
            only=args.only,
            large_table=args.large_table,
        )
        output = args.output
        if output is None:
            stem = "evaluation"
            if len(report["models"]) == 1:
                model = next(iter(report["models"]))
                name = "base" if model == "pretrained" else model
                stem = f"{name}-evaluation"
            suffix = "-large-table" if args.large_table else ""
            output = Path("runs") / f"{stem}{suffix}.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        for name, metrics in report["models"].items():
            accuracy = metrics["execution_accuracy"]
            success = metrics["execution_success_rate"]
            print(f"{name} — execution accuracy {accuracy:.1%}, execution success {success:.1%}")
        print(f"Saved evaluation to {output}")
        return

    options = TrainingOptions(
        output_dir=args.output_dir,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_steps=args.max_steps,
        seed=args.seed,
        cpu=args.cpu,
        data_dir=args.data_dir,
    )
    if args.command == "sft":
        from .sft import train_sft

        train_sft(args.base_model, options)
    else:
        from .grpo import train_grpo

        train_grpo(
            args.source,
            options,
            num_generations=args.num_generations,
            max_completion_length=args.max_completion_length,
            temperature=args.temperature,
            reward=args.reward,
            large_table=args.large_table,
        )


if __name__ == "__main__":
    main()
