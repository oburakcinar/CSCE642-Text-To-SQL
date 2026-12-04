"""Fine-tune a model with execution-based GRPO."""

from functools import partial, update_wrapper
from pathlib import Path

from datasets import Dataset
from transformers import set_seed
from trl import GRPOConfig, GRPOTrainer

from .data import training_records
from .models import load_model
from .rewards import GRPO_REWARDS
from .settings import TrainingOptions, train_and_save


def train_grpo(
    source: str | Path,
    options: TrainingOptions,
    *,
    num_generations: int,
    max_completion_length: int,
    temperature: float,
    reward: str = "binary",
    large_table: bool = False,
) -> None:
    if reward not in GRPO_REWARDS:
        raise ValueError(f"Unknown GRPO reward {reward!r}")
    source_dir = Path(source)
    if isinstance(source, Path) and not source_dir.is_dir():
        raise ValueError(f"SFT checkpoint directory does not exist at {source}")
    if source_dir.is_dir() and options.output_dir.resolve() == source_dir.resolve():
        raise ValueError("Use a different output directory to preserve the starting model")

    train_dataset = Dataset.from_list(
        training_records("train", supervised=False, data_dir=options.data_dir)
    )
    config = GRPOConfig(
        **options.trainer_kwargs(),
        num_generations=num_generations,
        max_prompt_length=256,
        max_completion_length=max_completion_length,
        temperature=temperature,
        loss_type="grpo",
        scale_rewards="group",
        beta=0.0,
        remove_unused_columns=False,
        eval_strategy="no",
        # TRL 0.23.1 drops non-reentrant checkpointing settings after sampling.
        gradient_checkpointing=False,
    )
    set_seed(options.seed)
    model, tokenizer = load_model(source, trainable=True)
    score = GRPO_REWARDS[reward]
    reward_func = update_wrapper(partial(score, large_table=large_table), score)
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=reward_func,
        train_dataset=train_dataset,
        args=config,
    )
    train_and_save(
        trainer, source=source, data_dir=options.data_dir, reward=reward, large_table=large_table
    )
