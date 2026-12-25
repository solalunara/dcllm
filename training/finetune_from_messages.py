import argparse
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    set_seed,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_ID = "google/gemma-3-1b-it"
DEFAULT_DATA_FILE = PROJECT_ROOT / "messages" / "messages_incl_wordcount.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "training" / "output" / "gemma-3-1b-it-qlora"


def parse_args():
    parser = argparse.ArgumentParser(
        description="QLoRA fine-tune a Hugging Face causal LM on message contents."
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--data-file", type=Path, default=DEFAULT_DATA_FILE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--eval-fraction", type=float, default=0.05)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-from-checkpoint")
    return parser.parse_args()


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError(
            "QLoRA training requires a CUDA GPU; no CUDA device is available"
        )
    if not args.data_file.is_file():
        raise FileNotFoundError(f"Message JSON not found: {args.data_file}")
    if args.max_length < 2:
        raise ValueError("--max-length must be at least 2")
    if args.epochs <= 0 or args.batch_size < 1:
        raise ValueError("--epochs and --batch-size must be positive")
    if args.gradient_accumulation_steps < 1:
        raise ValueError("--gradient-accumulation-steps must be positive")
    if args.learning_rate <= 0 or args.warmup_steps < 0:
        raise ValueError(
            "--learning-rate must be positive and --warmup-steps non-negative"
        )
    if not 0 < args.eval_fraction < 1:
        raise ValueError("--eval-fraction must be between 0 and 1")
    if args.max_samples is not None and args.max_samples < 2:
        raise ValueError("--max-samples must be at least 2")

    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.eos_token is None:
        raise ValueError("The base tokenizer must define an EOS token")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=quantization_config,
        torch_dtype=torch.float16,
        device_map={"": torch.cuda.current_device()},
        use_kernels=False,
    )
    max_positions = getattr(model.config, "max_position_embeddings", None)
    if max_positions is not None and args.max_length > max_positions:
        raise ValueError(
            f"--max-length cannot exceed the model context ({max_positions} tokens)"
        )

    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules="all-linear",
        ),
    )

    dataset = load_dataset(
        "json",
        data_files=str(args.data_file.resolve()),
        split="train",
    )
    if "Contents" not in dataset.column_names:
        raise ValueError(
            f"Message JSON must have a 'Contents' field; found {dataset.column_names}"
        )
    if args.max_samples is not None:
        dataset = dataset.select(range(min(args.max_samples, len(dataset))))

    def keep_nonempty_contents(batch):
        contents = batch["Contents"]
        if not all(isinstance(text, str) for text in contents):
            raise ValueError("Every message 'Contents' value must be a string")
        return [bool(text.strip()) for text in contents]

    dataset = dataset.filter(keep_nonempty_contents, batched=True)
    if len(dataset) < 2:
        raise ValueError("Need at least two nonempty messages for train/eval splits")

    split_data = dataset.train_test_split(
        test_size=args.eval_fraction,
        seed=args.seed,
    )

    def tokenize_batch(batch):
        text = [f"{contents}{tokenizer.eos_token}" for contents in batch["Contents"]]
        return tokenizer(
            text,
            truncation=True,
            max_length=args.max_length,
            padding=False,
            add_special_tokens=False,
        )

    tokenized_data = {
        split: data.map(
            tokenize_batch,
            batched=True,
            remove_columns=data.column_names,
            desc=f"Tokenizing {split} messages",
        )
        for split, data in split_data.items()
    }

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        optim="adamw_torch",
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        logging_steps=25,
        logging_first_step=True,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        dataloader_num_workers=0,
        fp16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_data["train"],
        eval_dataset=tokenized_data["test"],
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
        processing_class=tokenizer,
    )

    trainable_parameters = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    print(
        f"QLoRA fine-tuning {args.model_id}: {trainable_parameters:,} trainable "
        f"parameters, {len(tokenized_data['train'])} train rows, "
        f"{len(tokenized_data['test'])} eval rows."
    )
    train_result = trainer.train(
        resume_from_checkpoint=args.resume_from_checkpoint
    )
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    trainer.save_metrics("train", train_result.metrics)
    trainer.save_state()


if __name__ == "__main__":
    main()
