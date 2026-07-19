"""GGUF export script for fine-tuned LoRA models using Unsloth.

Usage:
    uv run convert_gguf.py [--model-path PATH] [--output-path PATH] [--quantization METHOD]
"""

import argparse
from unsloth import FastModel

DEFAULT_MODEL_PATH = "outputs/lora_adapter"
DEFAULT_OUTPUT_PATH = "outputs/gguf_model"
DEFAULT_QUANTIZATION = "q4_k_m"

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        default=DEFAULT_MODEL_PATH,
        help="Path to the saved LoRA adapter directory (default: %(default)s)",
    )
    parser.add_argument(
        "--output-path",
        default=DEFAULT_OUTPUT_PATH,
        help="Output directory path for GGUF files (default: %(default)s)",
    )
    parser.add_argument(
        "--quantization",
        default=DEFAULT_QUANTIZATION,
        choices=["f16", "q8_0", "q4_k_m", "q5_k_m", "q3_k_m"],
        help="Quantization method for GGUF (default: %(default)s)",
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

    print(f"Exporting model to GGUF format (method: {args.quantization}) to: {args.output_path}...")
    model.save_pretrained_gguf(
        args.output_path,
        tokenizer,
        quantization_method=args.quantization,
    )
    print("GGUF export completed successfully.")

if __name__ == "__main__":
    main()
