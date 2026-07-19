"""LoRA fine-tuning script for roleplay chat, using unsloth.

Usage:
    uv run train.py [--model-name NAME] [--dataset-path PATH]

Dataset: expects a JSONL file in ShareGPT format at DATASET_PATH (see
data/roleplay_sample.jsonl for the schema). Each line is one conversation:

    {
      "system": "<character / scenario description>",
      "conversations": [
        {"from": "human", "value": "..."},
        {"from": "gpt", "value": "..."},
        ...
      ]
    }

Programmatic use: call run(dataset_text=...) or run(dataset_data=...) to pass
the dataset in-memory (a JSONL string or a list of conversation dicts)
instead of via a file.

GPG: the dataset (file, or in-memory dataset_text given as bytes) may be
GPG-encrypted. It is decrypted (via the pgpy library, no external `gpg`
binary required) whenever a passphrase is given (--dataset-passphrase, or
--dataset-passphrase-file to read it from a file); with no passphrase the
data is treated as plain JSONL. --remove-dataset-passphrase-file deletes
the passphrase file after it's been read.
"""

import argparse
import io
import json
import os

import pgpy
from datasets import Dataset
from unsloth import FastModel, is_bfloat16_supported

from unsloth.chat_templates import get_chat_template, standardize_sharegpt
from trl import SFTTrainer, SFTConfig

# --- Model ---------------------------------------------------------------
# Gemma 4 support landed in unsloth only on the unreleased git main branch
# (not yet in a PyPI release); pyproject.toml installs unsloth/unsloth_zoo
# from git for this reason. Loading also requires unsloth.FastModel (not
# FastLanguageModel, which predates Gemma 4's multimodal architecture).
DEFAULT_MODEL_NAME = "unsloth/gemma-4-12B-it-qat-q4_0-unquantized"


MAX_SEQ_LENGTH = 2048
#LOAD_IN_4BIT = True  # model is already QAT'd for 4bit inference
LOAD_IN_4BIT = False  # model is already QAT'd for 4bit inference

# --- Data ------------------------------------------------------------------
DATASET_PATH = "data/roleplay_sample.jsonl"

# --- LoRA --------------------------------------------------------------
LORA_R = 16
LORA_ALPHA = 16
LORA_DROPOUT = 0.0
TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]

# --- Training ------------------------------------------------------------
OUTPUT_DIR = "outputs"
NUM_TRAIN_EPOCHS = 3
PER_DEVICE_TRAIN_BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 8
LEARNING_RATE = 2e-4


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-name",
        default=DEFAULT_MODEL_NAME,
        help="HuggingFace model name/path to fine-tune (default: %(default)s)",
    )
    parser.add_argument(
        "--dataset-path",
        default=DATASET_PATH,
        help="Path to the JSONL dataset in ShareGPT format (default: %(default)s). "
             "May be plain or GPG-encrypted (auto-detected).",
    )
    parser.add_argument(
        "--dataset-passphrase",
        default=None,
        help="Passphrase to GPG-decrypt the dataset with. If not given, the "
             "dataset is treated as plain JSONL.",
    )
    parser.add_argument(
        "--dataset-passphrase-file",
        default=None,
        help="Path to a file containing the passphrase (its content is stripped "
             "of surrounding whitespace). Overrides --dataset-passphrase.",
    )
    parser.add_argument(
        "--remove-dataset-passphrase-file",
        action="store_true",
        help="Delete --dataset-passphrase-file after reading it.",
    )
    return parser.parse_args()


def resolve_passphrase(passphrase=None, passphrase_file=None, remove_passphrase_file=False):
    """Resolve the passphrase to use, optionally reading it from a file.

    passphrase_file takes priority over passphrase. If remove_passphrase_file
    is set, the file is deleted right after being read.
    """
    if passphrase_file is None:
        return passphrase
    with open(passphrase_file, "r") as f:
        file_passphrase = f.read().strip()
    if remove_passphrase_file:
        os.remove(passphrase_file)
    return file_passphrase


def gpg_decrypt(data: bytes, passphrase: str) -> bytes:
    message = pgpy.PGPMessage.from_blob(data)
    decrypted = message.decrypt(passphrase)
    return bytes(decrypted.message)


def load_jsonl_bytes(data: bytes, passphrase=None) -> str:
    """Return plain-text JSONL from raw bytes, GPG-decrypting first if a
    passphrase is given; otherwise the data is assumed to already be plain
    JSONL."""
    if passphrase is not None:
        data = gpg_decrypt(data, passphrase)
    return data.decode("utf-8")


def load_jsonl_dataset(dataset_path=None, dataset_text=None, dataset_data=None, dataset_passphrase=None):
    """Build a ShareGPT-format Dataset from a file, an in-memory JSONL
    string/bytes, or an in-memory list of conversation dicts.

    Exactly one of dataset_data, dataset_text, or dataset_path should be given.
    dataset_path and a bytes dataset_text are GPG-decrypted with
    dataset_passphrase if given, otherwise treated as plain JSONL.
    """
    if dataset_data is not None:
        return Dataset.from_list(dataset_data)
    if dataset_text is not None:
        if isinstance(dataset_text, bytes):
            dataset_text = load_jsonl_bytes(dataset_text, passphrase=dataset_passphrase)
        records = [json.loads(line) for line in io.StringIO(dataset_text) if line.strip()]
        return Dataset.from_list(records)
    with open(dataset_path, "rb") as f:
        raw = f.read()
    text = load_jsonl_bytes(raw, passphrase=dataset_passphrase)
    print( "text=", text[:20], len(text) )
    records = [json.loads(line) for line in io.StringIO(text) if line.strip()]
    return Dataset.from_list(records)


def run(model_name=DEFAULT_MODEL_NAME, dataset_path=DATASET_PATH, dataset_text=None,
        dataset_data=None, dataset_passphrase=None):
    """Run LoRA fine-tuning.

    Dataset can be given as a file path (dataset_path), an in-memory JSONL
    string/bytes (dataset_text), or an in-memory list of conversation dicts
    (dataset_data). dataset_data takes priority over dataset_text, which
    takes priority over dataset_path. dataset_path and a bytes dataset_text
    may be plain JSONL or GPG-encrypted; dataset_passphrase is only needed
    for symmetric encryption.
    """
    model, tokenizer = FastModel.from_pretrained(
        model_name=model_name,
        dtype = None, # None for auto detection
        max_seq_length = MAX_SEQ_LENGTH,
        load_in_4bit = True,  # 4 bit quantization to reduce memory
        full_finetuning = False, # [NEW!] We have full finetuning now!
        # token = "YOUR_HF_TOKEN", # HF Token for gated models
    )


    model = FastModel.get_peft_model(
        model,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=TARGET_MODULES,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )

    dataset = load_jsonl_dataset(
        dataset_path=dataset_path,
        dataset_text=dataset_text,
        dataset_data=dataset_data,
        dataset_passphrase=dataset_passphrase,
    )

    def inject_system_turn(example):
        convo = example["conversations"]
        if example.get("system"):
            convo = [{"from": "system", "value": example["system"]}] + convo
        return {"conversations": convo}

    dataset = dataset.map(inject_system_turn)
    dataset = standardize_sharegpt(dataset)

    def formatting_func(examples):
        texts = [
            tokenizer.apply_chat_template(
                convo, tokenize=False, add_generation_prompt=False
            )
            for convo in examples["conversations"]
        ]
        return {"text": texts}

    dataset = dataset.map(formatting_func, batched=True)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LENGTH,
        dataset_num_proc=2,
        packing=False,
        args=SFTConfig(
            per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
            gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
            warmup_steps=5,
            num_train_epochs=NUM_TRAIN_EPOCHS,
            learning_rate=LEARNING_RATE,
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            logging_steps=1,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=3407,
            output_dir=OUTPUT_DIR,
            report_to="none",
        ),
    )

    trainer.train()

    model.save_pretrained(f"{OUTPUT_DIR}/lora_adapter")
    tokenizer.save_pretrained(f"{OUTPUT_DIR}/lora_adapter")


def main():
    args = parse_args()
    passphrase = resolve_passphrase(
        passphrase=args.dataset_passphrase,
        passphrase_file=args.dataset_passphrase_file,
        remove_passphrase_file=args.remove_dataset_passphrase_file,
    )
    run(
        model_name=args.model_name,
        dataset_path=args.dataset_path,
        dataset_passphrase=passphrase,
    )


if __name__ == "__main__":
    main()
