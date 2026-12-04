# Text-to-SQL with GRPO

This project fine-tunes `Qwen/Qwen2.5-Coder-0.5B-Instruct` to translate English questions into read-only SQLite queries. It compares the pretrained model, a supervised fine-tuning (SFT) baseline, and the SFT model continued with Group Relative Policy Optimization (GRPO).

The synthetic database has `students(id, name, major, year, gpa)` and `enrollments(student_id, course_code)` tables, each with two data populations. GRPO samples several SQL responses to each question. The default binary reward is `1` when results match the reference on both populations and `0` otherwise.

## Setup

Run the commands from the repository root with Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-training.txt
python -m text_to_sql.learning validate-data
```

The first model run downloads the Qwen weights and tokenizer. Dataset validation and direct SQLite queries use the Python standard library. The TAMU API key is needed to generate questions.

## Dataset

The checked-in compound-condition dataset is the default for training and evaluation.

| File | Questions | Use |
| --- | ---: | --- |
| `data/train.jsonl` | 165 | SFT and GRPO training |
| `data/validation.jsonl` | 51 | SFT validation loss and optional evaluation |
| `data/test.jsonl` | 69 | Held-out model comparison |

Each record contains an ID, template, category, English question, reference SQL, and an ordering flag. The training split includes 35 new question–SQL pairs drafted and reviewed with `protected.gpt-5.4-mini` through TAMU AI Chat. They cover grouped `AND`/`OR` conditions, `HAVING`, and excluded GPA ranges. [Dataset provenance](data/metadata.json)

## Run GRPO

### Start from the pretrained Qwen model

Run GRPO directly from the pretrained weights, then compare the saved adapter against the base model on the test split.

```bash
python -m text_to_sql.learning grpo \
  --base-model Qwen/Qwen2.5-Coder-0.5B-Instruct \
  --output-dir runs/grpo-base

python -m text_to_sql.learning evaluate \
  --grpo-checkpoint runs/grpo-base \
  --output runs/grpo-base-evaluation.json
```

### Start from an SFT checkpoint

For the project comparison, train the supervised baseline and continue from its LoRA adapter with GRPO. Then evaluate all three model versions on the same test questions.

```bash
python -m text_to_sql.learning sft --output-dir runs/sft

python -m text_to_sql.learning grpo \
  --sft-checkpoint runs/sft \
  --output-dir runs/grpo

python -m text_to_sql.learning evaluate \
  --sft-checkpoint runs/sft \
  --grpo-checkpoint runs/grpo \
  --output runs/evaluation.json
```

GRPO defaults to one epoch, four completions per question, a learning rate of `5e-6`, a sampling temperature of `0.8`, and up to 128 tokens per completion. Add `--max-steps 1` to a training command for a one-step check, or `--cpu` to force CPU execution. The training output directory contains the adapter, metrics, and `run.json` with the training configuration and dataset path.

### Use row overlap for partial credit

Pass `--reward overlap` with either GRPO starting point. This example continues from `runs/sft` and saves a separate adapter.

```bash
python -m text_to_sql.learning grpo \
  --sft-checkpoint runs/sft \
  --reward overlap \
  --output-dir runs/grpo-overlap
```

The reward uses row intersection over union. Returning seven of ten correct rows with no extras earns `0.70`. Duplicate rows count by occurrence, and extra rows lower the score. For ordered results, shared rows must occur in the same relative order. The reward averages the two population scores. Two empty results with the same column count score `1`, and a failed query or column-count mismatch scores `0`. Use `--reward binary` for the exact-match training reward.

### Train and evaluate with 1,000 students

Add `--large-table` to GRPO to execute the candidate and reference SQL on two populations of 1,000 students each. The mode keeps the original rows and adds reproducible students and enrollments. It works with either reward and uses the same question files. The standard mode uses the original 16- and 14-student populations.

```bash
python -m text_to_sql.learning grpo \
  --sft-checkpoint runs/sft-joins \
  --data-dir data-joins \
  --reward overlap \
  --large-table \
  --output-dir runs/grpo-overlap-joins-large-table

python -m text_to_sql.learning evaluate \
  --sft-checkpoint runs/sft-joins \
  --grpo-checkpoint runs/grpo-overlap-joins-large-table \
  --data-dir data-joins \
  --large-table \
  --output runs/joins-large-table-evaluation.json
```

Use the same table mode when comparing checkpoints. The training and evaluation reports record the mode in `large_table`.

## Evaluate one model or use the validation split

Evaluate the pretrained model or just the SFT adapter on the test split, or use validation while tuning.

```bash
python -m text_to_sql.learning evaluate

python -m text_to_sql.learning evaluate --only sft --sft-checkpoint runs/sft

python -m text_to_sql.learning evaluate \
  --grpo-checkpoint runs/grpo \
  --split validation \
  --output runs/validation-evaluation.json
```

The standalone pretrained and SFT evaluations write `runs/base-evaluation.json` and `runs/sft-evaluation.json` respectively. Each report includes overall and per-category metrics, generated SQL, and per-population execution status. **Execution accuracy** is the fraction of questions with matching query results on both populations. **Execution success rate** is the fraction whose SQL runs successfully on both populations.

## Generate datasets with GPT

Set `TAMU_CHAT_API_KEY` in your environment and make sure `curl` is available. The generator uses `protected.gpt-5.4-mini` to write every question and reference SQL query from scratch. Each accepted pair runs on both SQLite populations and passes a separate GPT review.

### Generate all three splits from scratch

```bash
python -m text_to_sql.learning generate-data
```

The default run requests filtering, counting, averages, grouping, sorting, limits, exclusions, and compound filters in each split. Compound filters include combined `AND` and `OR` branches, `HAVING`, and excluded GPA ranges with another condition. The generator rejects duplicate questions and reused SQL structures across splits. The default targets are 165 training, 51 validation, and 69 test questions. Each run records accepted counts by category in `metadata.json`.

The command prints the destination. It uses `runs/generated-data` on the first run and a numbered directory on later runs. Pass `--output-dir` to choose a specific new directory. For example, generate and validate a new dataset at `runs/all-types`.

```bash
python -m text_to_sql.learning generate-data --output-dir runs/all-types
python -m text_to_sql.learning validate-data --data-dir runs/all-types
```

Use `--data-dir runs/all-types` for training and evaluation on that dataset. For submission, place the chosen run’s three JSONL files and `metadata.json` together in `data/`.

## Project layout

```text
data/                          # Training, validation, test, and provenance
text_to_sql/
  database.py                  # SQLite schema and synthetic populations
  executor.py                  # Read-only execution with time and row limits
  evaluator.py                 # Result comparison and execution rewards
  learning/
    __main__.py                # Dataset, training, and evaluation commands
    data.py                    # JSONL loading, validation, and trainer inputs
    models.py                  # Qwen and LoRA checkpoint loading
    sft.py, grpo.py             # Training stages
    settings.py, rewards.py    # Training settings and GRPO reward adapter
    evaluation.py              # Metrics and prediction records
    generation/                # TAMU client, prompts, SQL checks, and dataset generation
```

Run a read-only query directly with `python -m text_to_sql "SELECT COUNT(*) FROM students"`.
