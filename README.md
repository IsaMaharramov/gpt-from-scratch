# GPT from scratch

A small GPT-style language model trained on Tiny Shakespeare, with every part written by hand in PyTorch: a byte-level BPE tokenizer, a decoder-only Transformer, a training pipeline with logging and checkpoints, and a generation loop with a KV cache and top-k / top-p sampling. Made as homework 1 of a machine learning course.

Only basic PyTorch building blocks are used (`nn.Linear`, `nn.Embedding`, `nn.LayerNorm`, `nn.Dropout`, `F.gelu`, `F.softmax`, `F.cross_entropy`, `torch.optim.AdamW`). Attention, the tokenizer, gradient clipping and the learning-rate schedule are implemented directly.

## Files

| File | Content |
|---|---|
| `tokenizer.py` | Byte-level BPE tokenizer: 256 byte tokens plus 768 merges (vocabulary 1024), no pre-splitting, ties broken by the smallest pair |
| `tokenizer.json` | The trained tokenizer, loadable with `BPETokenizer.load` |
| `model.py` | Pre-LN decoder-only Transformer with tied input and output embeddings |
| `train.py` | Training: cached token ids, AdamW, warm-up and cosine schedule, gradient clipping, evaluation and checkpoints |
| `bigram.py` | Count-based bigram baseline with add-one smoothing |
| `generate.py` | Sampling with temperature, top-k and top-p, KV cache, cache speed benchmark |
| `configs/` | One JSON config per run |
| `logs/` | One CSV per run: step, train_loss, val_loss, lr, tokens_seen |
| `runs.csv` | One summary row per run |
| `samples.txt` | Three 120-token samples from run L at temperature 0.8 |
| `report.pdf` | Report with results, figures and reflection |

## Setup

Python 3.10 or newer and PyTorch (the CPU build is enough).

```
pip install torch
```

Download the dataset to `data/input.txt`:

```
mkdir data
curl -o data/input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

The first 90% of the characters is the training text and the last 10% is the validation text. The tokenizer is trained on the training text only.

## Usage

Train the tokenizer (writes `tokenizer.json`; a trained copy is already included):

```
python tokenizer.py
```

Bigram baseline:

```
python bigram.py
```

Train a model (the first run caches the token ids in `data/`; checkpoints go to `checkpoints/`):

```
python train.py --config configs/M.json
```

Generate text from a trained run, or measure the KV-cache speed-up:

```
python generate.py --run L --samples 3 --temperature 0.8
python generate.py --run M --benchmark
```

## Results

Best validation loss in nats per token, 3000 steps, batch 32, context 128, on CPU:

| Run | Setting | Parameters | Best val loss |
|---|---|---|---|
| bigram | count-based baseline | 1,048,576 | 4.9261 |
| S | 2 layers, 2 heads, d = 64 | 172,672 | 4.2513 |
| M | 4 layers, 4 heads, d = 128 | 936,192 | 3.7411 |
| L | 6 layers, 6 heads, d = 192 | 2,880,384 | 3.6627 |
| A1 | M without position embedding | 919,808 | 3.9290 |
| A2 | M with Post-LN | 936,192 | 3.8024 |
| A3 | M with max learning rate 1e-2 | 936,192 | 3.7275 |
| A4 | M without dropout | 936,192 | 3.7658 |
| A5 | M with one attention head | 936,192 | 3.7543 |

The best model, L, is 25.6% below the bigram baseline. Removing the position embedding (A1) hurt the most. The full analysis is in `report.pdf`.
