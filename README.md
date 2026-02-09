# Kronos CSV Finetuning

> Finetune the Kronos financial time-series foundation model on your own CSV data using a two-stage sequential training pipeline.

## Overview

### What is this?

This repository provides a complete pipeline for adapting a pre-trained [Kronos](https://github.com/shiyu-coder/Kronos) model to your custom financial data. Kronos is a foundation model for candlestick (OHLCV) forecasting that uses Binary Spherical Quantization to tokenize continuous price data and a Transformer to predict future token sequences. This pipeline finetunes both the tokenizer and predictor on your data so the model learns the specific patterns of your target instrument and timeframe.

### Why use this?

Pre-trained Kronos models are trained on broad financial data. If you work with a specific instrument (a particular stock, crypto pair, commodity, etc.) or timeframe (1-min, 5-min, daily), finetuning substantially improves prediction quality by adapting the model's quantization codebook and prediction patterns to your data distribution. Without finetuning, you rely on the generic model which may not capture instrument-specific dynamics.

### When to use this?

Use this workflow when you have:
- Historical OHLCV candlestick data in CSV format for a financial instrument
- A need for specialized forecasting on that instrument or market
- Access to a GPU (recommended) or sufficient CPU compute for training

**Example use cases:**
- Finetune on 5-minute candles of a specific stock for intraday prediction
- Adapt the model to cryptocurrency data with different volatility patterns
- Specialize for a commodity market (gold, oil) at daily frequency
- Build a forecasting model for a portfolio of instruments

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (recommended; CPU training is supported but slow)
- ~4 GB GPU memory for batch size 32 with default architecture

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-shiyu-coder-kronos-csv-finetuning.git
cd workflow-shiyu-coder-kronos-csv-finetuning
pip install -r requirements.txt
```

### Basic Usage

1. **Prepare your data** as a CSV file with columns: `timestamps, open, high, low, close, volume, amount`

2. **Edit the config** to point to your data:
```bash
cp config/default.yaml config/my_experiment.yaml
# Edit config/my_experiment.yaml: set data.data_path and model_paths.exp_name
```

3. **Run training:**
```bash
python scripts/train.py --config config/my_experiment.yaml
```

4. **Validate results:**
```bash
python scripts/validate.py --config config/my_experiment.yaml --save-plot results.png
```

---

## Project Structure

```
workflow-shiyu-coder-kronos-csv-finetuning/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml              # Template YAML configuration
├── src/
│   ├── model/
│   │   ├── kronos.py             # KronosTokenizer, Kronos, KronosPredictor
│   │   └── module.py             # Transformer blocks, BSQ, embeddings
│   ├── data/
│   │   └── dataset.py            # CustomKlineDataset (CSV loading + preprocessing)
│   ├── training/
│   │   ├── trainer.py            # SequentialTrainer (orchestrates both stages)
│   │   ├── train_tokenizer.py    # Stage 1: tokenizer finetuning loop
│   │   └── train_predictor.py    # Stage 2: predictor finetuning loop
│   └── utils/
│       ├── config.py             # YAML config loading and validation
│       └── helpers.py            # Seeding, logging, model sizing
├── scripts/
│   ├── train.py                  # Main training entry point
│   └── validate.py               # Post-training prediction + evaluation
└── .gitignore
```

**Why this structure?** This is a standard ML training project layout. The `src/` directory separates model definitions, data handling, and training logic so each concern can be developed and tested independently. The `config/` directory keeps experiment configurations outside of code, and `scripts/` provides clear entry points.

---

## Configuration

All training parameters are controlled through a YAML config file. Copy `config/default.yaml` and customize it for your experiment.

### Key Parameters

| Parameter | Section | Description | Default |
|-----------|---------|-------------|---------|
| `data_path` | `data` | Path to your CSV file | (required) |
| `lookback_window` | `data` | Historical candlesticks per window | `512` |
| `predict_window` | `data` | Future candlesticks to predict | `48` |
| `train_ratio` | `data` | Training data fraction | `0.9` |
| `tokenizer_epochs` | `training` | Stage 1 training epochs | `30` |
| `basemodel_epochs` | `training` | Stage 2 training epochs | `20` |
| `batch_size` | `training` | Samples per batch per GPU | `32` |
| `tokenizer_learning_rate` | `training` | Stage 1 AdamW learning rate | `2e-4` |
| `predictor_learning_rate` | `training` | Stage 2 AdamW learning rate | `1e-6` |
| `accumulation_steps` | `training` | Gradient accumulation steps | `1` |
| `pretrained_tokenizer` | `model_paths` | HuggingFace ID or local path | `NeoQuasar/Kronos-Tokenizer-base` |
| `pretrained_predictor` | `model_paths` | HuggingFace ID or local path | `NeoQuasar/Kronos-base` |
| `exp_name` | `model_paths` | Experiment name (used in save paths) | `my_experiment` |
| `train_tokenizer` | `experiment` | Whether to run Stage 1 | `true` |
| `train_basemodel` | `experiment` | Whether to run Stage 2 | `true` |

### CSV Data Format

Your CSV must include these columns (column order does not matter):

| Column | Description | Required |
|--------|-------------|----------|
| `timestamps` | Datetime-parseable timestamp | Yes |
| `open` | Opening price | Yes |
| `high` | Highest price | Yes |
| `low` | Lowest price | Yes |
| `close` | Closing price | Yes |
| `volume` | Trading volume | Yes (can be 0) |
| `amount` | Trading amount | Yes (can be 0) |

Example:
```csv
timestamps,open,high,low,close,volume,amount
2024-01-02 09:30,182.45,184.95,182.45,184.45,15136000,0
2024-01-02 09:35,184.35,184.55,183.45,183.85,4433300,0
```

---

## Detailed Usage

### Step-by-Step Guide

#### Step 1: Prepare CSV Data

Ensure your data is in the correct format and covers enough history. The pipeline auto-splits data chronologically by ratio, so more data is better.

#### Step 2: Configure YAML

```bash
cp config/default.yaml config/my_experiment.yaml
```

Edit these fields at minimum:
- `data.data_path`: Full path to your CSV file
- `model_paths.exp_name`: A descriptive name for this experiment
- `model_paths.base_path`: Where to save finetuned models

#### Step 3: Run Training

```bash
# Full two-stage training
python scripts/train.py --config config/my_experiment.yaml

# Resume / skip already-completed stages
python scripts/train.py --config config/my_experiment.yaml --skip-existing
```

#### Step 4: Validate

```bash
python scripts/validate.py --config config/my_experiment.yaml --save-plot prediction.png
```

### Advanced Options

**Skip individual stages:**
```bash
# Only finetune tokenizer (Stage 1)
python scripts/train.py --config config/my_experiment.yaml --skip-basemodel

# Only finetune predictor (Stage 2, requires existing finetuned tokenizer)
python scripts/train.py --config config/my_experiment.yaml --skip-tokenizer
```

**Multi-GPU DDP training:**
```bash
DIST_BACKEND=nccl torchrun --standalone --nproc_per_node=4 scripts/train.py --config config/my_experiment.yaml
```

**Validation options:**
```bash
python scripts/validate.py --config config/my_experiment.yaml \
    --pred-len 96 \
    --temperature 0.8 \
    --top-p 0.95 \
    --sample-count 10 \
    --save-plot results.png
```

---

## How It Works

The pipeline implements a two-stage finetuning approach:

**Stage 1 — Tokenizer Finetuning:** The KronosTokenizer uses Binary Spherical Quantization (BSQ) to convert continuous OHLCV data into discrete token pairs (s1, s2). Finetuning adapts the quantization codebook to your data's distribution by minimizing MSE reconstruction loss + BSQ quantization loss.

**Stage 2 — Predictor Finetuning:** The Kronos Transformer predictor is finetuned on token sequences produced by the frozen Stage 1 tokenizer. It learns next-token prediction via cross-entropy loss on both s1 (coarse) and s2 (fine) token heads using a dependency-aware architecture.

---

## References

- [Kronos Repository](https://github.com/shiyu-coder/Kronos) — Original implementation
- [Kronos Paper](https://arxiv.org/abs/2508.02739) — Model architecture and training methodology
- [HuggingFace Models](https://huggingface.co/NeoQuasar) — Pre-trained Kronos weights
- [BSQ Paper](https://arxiv.org/pdf/2406.07548.pdf) — Binary Spherical Quantization

---

## License

This project follows the licensing terms of the [Kronos repository](https://github.com/shiyu-coder/Kronos).
