# llm-tune

unsloth を使った Gemma のロールプレイ用 LoRA チューニング。

## セットアップ

```bash
uv sync
```

`unsloth` は torch / bitsandbytes などを含むため、初回はダウンロードに時間がかかります。
GPU 環境 (CUDA) が前提です。

## モデルについて

デフォルトは `unsloth/gemma-4-12B-it-qat-q4_0-unquantized` ですが、
`train.py --model-name` で他のモデルに切り替えられます。
他の gemma-4 系もチューニングできるハズですが、確認していません。

## データセット形式

ロールプレイ用のデータセットを想定していますが、
それに限定している訳ではありません。


`data/roleplay_sample.jsonl` を参照（ShareGPT 形式、1行1会話の JSONL）。

```json
{
  "system": "キャラクター設定・口調・一人称などの説明",
  "conversations": [
    {"from": "human", "value": "ユーザーの発言"},
    {"from": "gpt", "value": "キャラクターの返答"},
    {"from": "human", "value": "..."},
    {"from": "gpt", "value": "..."}
  ]
}
```

- `system`: キャラクターのペルソナ・口調・一人称などをまとめた設定文。
学習時に会話の先頭へシステムターンとして挿入されます。
- `conversations`: `human` / `gpt` が交互に並ぶ複数ターンの会話。1サンプルの中で何ターンでも可。

実データを追加する際は `data/roleplay_sample.jsonl` と同じスキーマで
行を追記するか、別ファイルを作って `train.py --dataset-path` で指定してください。

### 複数キャラクターを1つのLLMに演じさせる場合

`data/roleplay_multi_character_sample.jsonl` に、1体のモデルが複数の役を
演じ分ける形式のサンプルを用意しました。スキーマは通常のものと同じ
（`system` + `conversations`）ですが、以下の点が異なります。

- `system` にキャラクターを複数列挙し、「名前: セリフ」の形式で発言する
  ことをフォーマットとして明示する。
- `human` はユーザー本人のセリフではなく、場面・状況を指示する
  「ディレクター/進行役」としての発言になる。
- 1つの `gpt` ターンの中に、複数キャラクターの発言（と地の文）が
  改行区切りで複数行含まれる。

学習後は、モデルに場面を1文投げるだけで、登場人物全員のセリフを
一括生成させるような使い方を想定しています。`train.py` はこの形式でも
そのまま動作するので、`--dataset-path` をこのファイルに切り替えるか、
既存のデータセットと結合して使ってください。

### 1ターンにつき1キャラクターだけ発言させる場合

複数キャラクターを扱いつつも、1回の応答では必ず1人だけが話す形式にしたい
場合は `data/roleplay_turnwise_sample.jsonl` を参照してください。

チャットテンプレートは `human → gpt → human → gpt …` の厳密な交互ターンを
前提にしているため、`"from"` に個別キャラクター名を持たせることはできません
（[Q&A参照](#)）。代わりに、`human` ターンを「次に話すキャラクターを指示する
進行役の一言」として使い、`gpt` ターンにはそのキャラクター1人分のセリフだけを
書かせる、という human/gpt ペアをキャラクターの人数分繰り返す構造にします。

推論時も同様に、「次は◯◯に話させて」という指示を `human` 側に渡しながら
1キャラクターずつ生成させる使い方になります。

## 学習の実行

```bash
uv run train.py
```

学習済み LoRA アダプタは `outputs/lora_adapter` に保存されます。

### コマンドラインオプション

| オプション | デフォルト | 説明 |
| --- | --- | --- |
| `--model-name` | `unsloth/gemma-4-12B-it-qat-q4_0-unquantized` | チューニング対象のモデル（HuggingFace 名 or パス） |
| `--dataset-path` | `data/roleplay_sample.jsonl` | JSONL データセットのパス。プレーンでも GPG 暗号化済みでも可 |
| `--dataset-passphrase` | なし | データセット復号用のパスフレーズ。未指定の場合はプレーン JSONL として扱う |
| `--dataset-passphrase-file` | なし | パスフレーズを記載したファイルのパス（内容は前後の空白を `strip()` して使用）。`--dataset-passphrase` より優先 |
| `--remove-dataset-passphrase-file` | `false` | 指定すると `--dataset-passphrase-file` を読み込んだ後にそのファイルを削除する |

```bash
# 別モデル・別データセットを指定する例
uv run train.py --model-name unsloth/gemma-4-E2B-it --dataset-path data/roleplay_multi_character_sample.jsonl

# GPG 暗号化済みデータセットを復号して学習する例
uv run train.py --dataset-path secret.jsonl.gpg --dataset-passphrase-file ./pass.txt --remove-dataset-passphrase-file
```

GPG 復号は外部の `gpg` コマンドではなく `pgpy` ライブラリで行うため、
`gpg` バイナリが無い環境でも動作します（対称鍵暗号のみ対応）。

`train.py` を Python から直接呼び出す場合は、`run()` に
`dataset_text`（JSONL 文字列 or bytes）や `dataset_data`（会話オブジェクトのリスト）
を渡すことで、ファイルを介さずデータセットを渡すこともできます。

## 推論の実行（動作確認）

```bash
uv run infer.py
```

| オプション | デフォルト | 説明 |
| --- | --- | --- |
| `--model-path` | `outputs/lora_adapter` | 読み込む LoRA アダプタのディレクトリ |
| `--prompt` | （サンプルの日本語プロンプト） | 生成させるプロンプト文 |

```bash
uv run infer.py --prompt "自己紹介をしてください。"
```

## GGUF への変換

```bash
uv run convert_gguf.py
```

| オプション | デフォルト | 説明 |
| --- | --- | --- |
| `--model-path` | `outputs/lora_adapter` | 変換元の LoRA アダプタのディレクトリ |
| `--output-path` | `outputs/gguf_model` | GGUF の出力先ディレクトリ |
| `--quantization` | `q4_k_m` | 量子化方式。`f16` / `q8_0` / `q4_k_m` / `q5_k_m` / `q3_k_m` から選択 |

## Makefile

`train.py` / `infer.py` / `convert_gguf.py` を `make` からも実行できます。

```bash
make help   # 使えるターゲット一覧を表示
make train  # 学習を実行
make infer  # 推論の動作確認を実行
make gguf   # GGUF に変換
```

`make train` で使われる変数は Makefile 冒頭で定義されており、
コマンドラインやローカル設定ファイルから上書きできます。

| 変数 | 既定値 | 対応する `train.py` オプション |
| --- | --- | --- |
| `MODEL_NAME` | `unsloth/gemma-4-12B-it-qat-q4_0-unquantized` | `--model-name` |
| `DATASET_PATH` | `../analyzer/dataset/out.jsonl` | `--dataset-path` |
| `PASSPHRASE_OP` | 空 | `--dataset-passphrase-file` 等、GPG 関連オプションをまとめて渡す欄 |

```bash
# 変数を上書きする例
make train MODEL_NAME=unsloth/gemma-4-E2B-it DATASET_PATH=data/roleplay_sample.jsonl
make train PASSPHRASE_OP="--dataset-passphrase-file ./pass.txt --remove-dataset-passphrase-file"
```

`.local/local.mk` が存在する場合は自動的に読み込まれます（`.gitignore` 対象）。
個人環境固有の `DATASET_PATH` や `MODEL_NAME` の既定値を上書きしたい場合はここに書いてください。

## 主なハイパーパラメータ（`train.py` 内で調整可能）

- `MAX_SEQ_LENGTH`: 2048
- LoRA: `r=16`, `lora_alpha=16`, 対象モジュールは attention + MLP の主要 Linear 層
- `PER_DEVICE_TRAIN_BATCH_SIZE=1`, `GRADIENT_ACCUMULATION_STEPS=8`（16GB VRAM を想定した控えめな設定）
- `NUM_TRAIN_EPOCHS=3`, `LEARNING_RATE=2e-4`

VRAM に余裕がある場合はバッチサイズや `MAX_SEQ_LENGTH` を増やしてください。

