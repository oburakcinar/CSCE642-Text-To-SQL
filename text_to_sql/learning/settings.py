"""Common training options and artifact handling for the two trainers."""

import json
import platform
from dataclasses import dataclass
from pathlib import Path

from .data import DEFAULT_DATA_DIR


BASE_MODEL = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
DEFAULT_COMPLETION_LENGTH = 128


@dataclass(frozen=True)
class TrainingOptions:
    output_dir: Path
    epochs: float
    learning_rate: float
    batch_size: int
    gradient_accumulation_steps: int
    max_steps: int
    seed: int
    cpu: bool
    data_dir: Path = DEFAULT_DATA_DIR

    def trainer_kwargs(self) -> dict:
        import torch

        cuda = not self.cpu and torch.cuda.is_available()
        return {
            "output_dir": str(self.output_dir),
            "num_train_epochs": self.epochs,
            "learning_rate": self.learning_rate,
            "per_device_train_batch_size": self.batch_size,
            "per_device_eval_batch_size": self.batch_size,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "max_steps": self.max_steps,
            "seed": self.seed,
            "data_seed": self.seed,
            "use_cpu": self.cpu,
            "bf16": cuda and torch.cuda.is_bf16_supported(),
            "dataloader_pin_memory": cuda,
            "optim": "adamw_torch",
            "logging_steps": 1,
            "save_strategy": "epoch",
            "save_total_limit": 2,
            "report_to": "none",
        }


def train_and_save(
    trainer,
    *,
    source: str | Path,
    data_dir: Path,
    reward: str | None = None,
    large_table: bool = False,
) -> None:
    import torch

    result = trainer.train()
    trainer.save_model()
    trainer.save_metrics("train", result.metrics)
    if trainer.is_world_process_zero():
        device = trainer.args.device
        run = {
            "source": str(source),
            "data_dir": str(data_dir),
            "platform": platform.platform(),
            "device": str(device),
            "cuda_device": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "world_size": trainer.args.world_size,
            "training_arguments": trainer.args.to_dict(),
            "log_history": trainer.state.log_history,
        }
        if reward is not None:
            run["reward"] = reward
            run["large_table"] = large_table
        path = Path(trainer.args.output_dir) / "run.json"
        path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
