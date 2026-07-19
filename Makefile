DATASET_PATH=../analyzer/dataset/out.jsonl
MODEL_NAME=unsloth/gemma-4-12B-it-qat-q4_0-unquantized
PASSPHRASE_OP=

ifneq "$(wildcard .local/local.mk)" ""
include .local/local.mk
endif


help:
	@echo "make train - Run training"
	@echo "make infer - Run inference test"
	@echo "make gguf  - Convert model to GGUF format"

train:
	uv run train.py --dataset-path $(DATASET_PATH)		\
		--model-name $(MODEL_NAME)  $(PASSPHRASE_OP)

infer:
	uv run infer.py

gguf:
	uv run convert_gguf.py
