"""Load a causal language model or a saved LoRA checkpoint."""

from pathlib import Path

import torch
from peft import LoraConfig, PeftConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model(source: str | Path, *, trainable: bool = False):
    """Load the source and attach or restore LoRA weights for training."""
    adapter_path = Path(source) / "adapter_config.json"
    adapter = PeftConfig.from_pretrained(source) if adapter_path.is_file() else None
    model_source = adapter.base_model_name_or_path if adapter else source
    revision = adapter.revision if adapter else None
    tokenizer_source = source if (Path(source) / "tokenizer_config.json").is_file() else model_source
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_source, revision=revision if tokenizer_source == model_source else None
    )
    if tokenizer.eos_token is None or tokenizer.chat_template is None:
        raise ValueError(f"Expected a chat tokenizer with an EOS token for {source}")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_source, revision=revision, use_safetensors=True
    )
    if adapter:
        model = PeftModel.from_pretrained(model, source, is_trainable=trainable)
    elif trainable:
        model = get_peft_model(
            model,
            LoraConfig(
                task_type="CAUSAL_LM",
                r=16,
                lora_alpha=32,
                lora_dropout=0.0,
                target_modules=["q_proj", "v_proj"],
            ),
        )
    return model, tokenizer


def evaluation_device(*, cpu: bool) -> torch.device:
    if not cpu:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
    return torch.device("cpu")
