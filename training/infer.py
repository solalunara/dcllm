import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_ID = "google/gemma-3-1b-it"
DEFAULT_ADAPTER_DIR = (
    PROJECT_ROOT / "training" / "output" / "gemma-3-1b-it-qlora"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the message-fine-tuned Gemma model."
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--adapter-dir", type=Path, default=DEFAULT_ADAPTER_DIR)
    parser.add_argument("--prompt")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--device", choices=("auto", "cuda"), default="auto")
    return parser.parse_args()


def load_model(model_id, adapter_dir):
    if not torch.cuda.is_available():
        raise RuntimeError("4-bit inference requires a CUDA GPU")
    if not adapter_dir.is_dir() or not (adapter_dir / "adapter_config.json").is_file():
        raise FileNotFoundError(
            f"LoRA adapter not found in {adapter_dir}; run finetune_from_messages.py first"
        )

    tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=quantization_config,
        torch_dtype=torch.float16,
        device_map={"": torch.cuda.current_device()},
        use_kernels=False,
    )
    model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()
    return model, tokenizer


def generate_response(model, tokenizer, prompt, args):
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    ).to("cuda")

    max_positions = getattr(model.config, "max_position_embeddings", None)
    if (
        max_positions is not None
        and inputs["input_ids"].shape[1] + args.max_new_tokens > max_positions
    ):
        raise ValueError(
            f"Prompt plus generation length exceeds the model context "
            f"({max_positions} tokens); shorten the prompt or reduce "
            "--max-new-tokens"
        )

    eos_token_id = [tokenizer.eos_token_id]
    end_of_turn_id = tokenizer.convert_tokens_to_ids("<end_of_turn>")
    if (
        end_of_turn_id is not None
        and end_of_turn_id != tokenizer.unk_token_id
        and end_of_turn_id not in eos_token_id
    ):
        eos_token_id.append(end_of_turn_id)
    generation_options = {
        "max_new_tokens": args.max_new_tokens,
        "eos_token_id": eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
    }
    if args.temperature > 0:
        generation_options.update(
            do_sample=True,
            temperature=args.temperature,
            top_p=args.top_p,
        )
    else:
        generation_options["do_sample"] = False

    with torch.inference_mode():
        output = model.generate(**inputs, **generation_options)
    generated_tokens = output[0, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()


def main():
    args = parse_args()
    if args.max_new_tokens < 1:
        raise ValueError("--max-new-tokens must be positive")
    if args.temperature < 0:
        raise ValueError("--temperature must not be negative")
    if not 0 < args.top_p <= 1:
        raise ValueError("--top-p must be greater than 0 and at most 1")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    model, tokenizer = load_model(args.model_id, args.adapter_dir.resolve())
    if args.prompt is not None:
        print(generate_response(model, tokenizer, args.prompt, args))
        return

    while True:
        try:
            prompt = input("user> ").strip()
        except EOFError:
            break
        if prompt.lower() in {"exit", "quit"}:
            break
        if prompt:
            print(f"assistant> {generate_response(model, tokenizer, prompt, args)}")


if __name__ == "__main__":
    main()
