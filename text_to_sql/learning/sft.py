"""Train the supervised baseline on verified question–SQL pairs."""

from datasets import Dataset
from transformers import set_seed
from trl import SFTConfig, SFTTrainer

from .data import training_records
from .models import load_model
from .settings import TrainingOptions, train_and_save


def train_sft(base_model: str, options: TrainingOptions) -> None:
    train_dataset = Dataset.from_list(
        training_records("train", supervised=True, data_dir=options.data_dir)
    )
    eval_dataset = Dataset.from_list(
        training_records("validation", supervised=True, data_dir=options.data_dir)
    )
    set_seed(options.seed)
    model, tokenizer = load_model(base_model, trainable=True)
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=SFTConfig(
            **options.trainer_kwargs(),
            max_length=512,
            completion_only_loss=True,
            eos_token=tokenizer.eos_token,
            eval_strategy="epoch",
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        ),
    )
    train_and_save(trainer, source=base_model, data_dir=options.data_dir)
