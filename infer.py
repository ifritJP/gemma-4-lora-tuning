"""Inference script to test the fine-tuned Gemma-4 LoRA adapter.

Usage:
    uv run infer.py [--model-path PATH] [--prompt PROMPT]
"""

import argparse
import torch
from unsloth import FastModel

DEFAULT_MODEL_PATH = "outputs/lora_adapter"
DEFAULT_PROMPT = "AIアシスタントの利点について簡潔に答えてください。"

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        default=DEFAULT_MODEL_PATH,
        help="Path to the saved LoRA adapter directory (default: %(default)s)",
    )
    parser.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT,
        help="Prompt text to generate a response for",
    )
    return parser.parse_args()

def main():
    args = parse_args()

    print(f"Loading LoRA model directly from: {args.model_path}...")
    model, tokenizer = FastModel.from_pretrained(
        model_name=args.model_path,
        max_seq_length=2048,
        dtype=None,  # auto-detect
        load_in_4bit=True,
        full_finetuning=False,
    )
    
    # Enable faster inference
    FastModel.for_inference(model)

    print("Formatting prompt using chat template...")
    messages = [
        {"role": "user", "content": args.prompt},
    ]
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to("cuda")

    print(f"Generating response for prompt: '{args.prompt}'")
    with torch.no_grad():
        outputs = model.generate(
            input_ids=inputs,
            max_new_tokens=256,
            use_cache=True,
            temperature=0.7,
            top_p=0.9,
        )

    # Decode and print only the generated response (excluding the prompt)
    generated_ids = outputs[0][inputs.shape[1]:]
    response = tokenizer.decode(generated_ids, skip_special_tokens=True)
    print("\n--- Response ---")
    print(response)
    print("----------------\n")

if __name__ == "__main__":
    main()
