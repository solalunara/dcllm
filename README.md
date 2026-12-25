# DCLLM

DCLLM is a local pipeline for cleaning Discord message exports and fine-tuning a causal language model with QLoRA.

The pipeline:

1. Merges channel exports into a single chronological JSON file.
2. Groups nearby messages from the same channel into conversation records.
3. Adds word counts and applies configurable filtering.
4. Produces word-count analysis plots.
5. Fine-tunes Gemma 3 1B with 4-bit QLoRA and runs interactive or one-shot inference.

> The repository scripts are designed for personal data. Review the message exports and filtering rules before publishing, sharing, or training on them.

## Requirements

- Linux with a CUDA-capable NVIDIA GPU
- Python 3.11
- CUDA-compatible PyTorch/bitandbytes environment

The training dependencies are pinned in `requirements-training.txt` for a CUDA 12.6 PyTorch build.

## Setup

Create a virtual environment and install the training dependencies:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-training.txt
```

Training and inference require access to the base Hugging Face model:

```text
google/gemma-3-1b-it
```

Configure Hugging Face authentication if required by your environment or model access settings.

## Message Export Format

Place Discord exports under `messages/`, with one JSON array per channel:

```text
messages/
  c<channel-id>/
    messages.json
```

Each message object should contain at least:

```json
{
  "ID": 618946899554205705,
  "Timestamp": "2019-09-04 23:14:00",
  "Contents": "Example message",
  "Attachments": ""
}
```

The channel directory name becomes the `Channel ID` field during merging.

The Make pipeline creates these derived files:

| File | Purpose |
| --- | --- |
| `messages/messages.json` | All source messages, chronologically sorted |
| `messages/messages_grouped.json` | Messages from the same channel grouped within one minute |
| `messages/messages_incl_wordcount.json` | Grouped messages with `Word Count` |
| `messages/messages_filtered.json` | Retained messages used for training |
| `messages/messages_removed.json` | Messages matched by remove rules |

The `messages/` directory and training outputs are gitignored.

## Prepare and Analyze the Data

Build the complete preprocessing and analysis pipeline:

```bash
make all
```

This runs:

- `merge_messages.py`
- `group_messages.py`
- `add_word_count.py`
- `filter_messages.py`
- `word_counts.py`

The analysis creates:

- `data_analysis/word_counts.png`
- `data_analysis/cumulative_word_counts.png`

Run individual preprocessing targets as needed:

```bash
make messages/messages.json
make messages/messages_grouped.json
make messages/messages_incl_wordcount.json
make messages/messages_filtered.json
make data_analysis/word_counts.png
```

## Filtering

Edit the constants in `data_analysis/filter_messages.py` before preprocessing:

- `REMOVE_PHRASES`: removes matching messages.
- `CENSOR_PHRASES`: replaces matching text with `[CENSORED]`.
- `REPLACE_PHRASES`: replaces exact phrases with other text.

The default replacement maps `Jack`/`jack`/`JACK` to `Luna`/`luna`/`LUNA`.

## Train

After creating `messages/messages_filtered.json`, run:

```bash
make train
```

This invokes the fine-tuning script with the default model, data file, and output directory.

To configure training directly:

```bash
.venv/bin/python training/finetune_from_messages.py \
  --model-id google/gemma-3-1b-it \
  --data-file messages/messages_filtered.json \
  --output-dir training/output/gemma-3-1b-it-qlora \
  --epochs 1 \
  --batch-size 1 \
  --gradient-accumulation-steps 16 \
  --learning-rate 2e-4 \
  --eval-fraction 0.05
```

Useful arguments:

| Argument | Default | Purpose |
| --- | --- | --- |
| `--max-length` | `512` | Maximum tokenized sequence length |
| `--epochs` | `1.0` | Number of training epochs |
| `--batch-size` | `1` | Per-device training batch size |
| `--gradient-accumulation-steps` | `16` | Gradient accumulation steps |
| `--learning-rate` | `2e-4` | AdamW learning rate |
| `--warmup-steps` | `50` | Learning-rate warmup steps |
| `--eval-fraction` | `0.05` | Fraction reserved for evaluation |
| `--max-samples` | no limit | Limits the number of input records |
| `--seed` | `42` | Seed for splitting and training |
| `--resume-from-checkpoint` | unset | Resume from a Trainer checkpoint |

The script requires CUDA, uses 4-bit NF4 loading, and saves LoRA adapter artifacts plus the tokenizer to `training/output/gemma-3-1b-it-qlora/`.

## Inference

Start an interactive session:

```bash
.venv/bin/python training/infer.py
```

Generate one response:

```bash
.venv/bin/python training/infer.py \
  --prompt "Hello!" \
  --max-new-tokens 128
```

Inference uses the same CUDA and 4-bit requirements as training.

## Project Layout

```text
data_analysis/   Merge, grouping, filtering, and plotting scripts
messages/        Source and generated message datasets
training/        QLoRA fine-tuning and inference scripts
Makefile         Preprocessing and training targets
requirements-training.txt
```

## AI Disclosure

The code in this repository was written using **GPT-6-Luna** and **MAI-Code-2-Flash**.
