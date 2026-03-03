# Biomedical NER with BiLSTM-CRF

BiLSTM-CRF + Viterbi decoding for biomedical named entity recognition (NER) in BioNLP/NLPBA 2004 format (PyTorch).

## Requirements

- Python 3
- Perl (for running the evaluation script `evalIOB2.pl`)

```bash
pip install -r requirements.txt
```

## Project structure

```
nlp202/
├── data/              # train.txt, dev.txt, test.txt, evalIOB2.pl
├── outputs/           # Prediction outputs (dev_*.output, test_*.output)
├── results/           # Evaluation summary CSVs
├── scripts/           # Entry-point scripts
│   ├── train.py
│   ├── evaluate.py
│   ├── preprocess.py
│   └── error_analysis.py
├── src/
│   ├── model.py       # BiLSTM-CRF, Char-CNN, cost-aware loss
│   └── dataset.py     # NERDataset, vocab
└── requirements.txt
```

## Usage

**Run all commands from the project root (`nlp202`).**

### 1. Data preparation (optional)

Download tner/bionlp2004 and write `data/train.txt`, `data/dev.txt`, `data/test.txt`:

```bash
python scripts/preprocess.py
```

If you already have IOB2-format data, place it under `data/`.

### 2. Training

```bash
python scripts/train.py [options]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--use_cnn` | False | Use character-level CNN (Char-CNN) |
| `--loss_type` | log | log / softmax / margin / ramp / soft_ramp |
| `--cost_scale` | 1.0 | Scale for Hamming cost (margin/ramp etc.) |
| `--batch_size` | 32 | Minibatch size |
| `--epochs` | 5 | Number of epochs |
| `--lr` | 0.01 | Learning rate |

Examples:

```bash
# Base: BiLSTM-CRF, log loss
python scripts/train.py

# Char-CNN + log loss
python scripts/train.py --use_cnn

# Char-CNN + softmax margin
python scripts/train.py --use_cnn --loss_type softmax
```

After training, `outputs/` will contain `dev_<suffix>.output` and `test_<suffix>.output`.

### 3. Evaluation (F1, etc.)

Run the Perl evaluation on dev/test predictions and save CSVs under `results/`:

```bash
python scripts/evaluate.py
```

Outputs: `results/dev_evaluation_summary.csv`, `results/test_evaluation_summary.csv`

### 4. Error analysis

Compare gold vs predictions and print per-error-type counts and example sentences:

```bash
python scripts/error_analysis.py
# Or specify a prediction file
python scripts/error_analysis.py outputs/dev_cnn_log.output
```

## Model overview

- **BiLSTM-CRF**: Bidirectional LSTM + CRF with Viterbi decoding (PAD tokens excluded from predictions).
- **Char-CNN**: Character embeddings → CNN + max pooling → concatenated to word representation.
- **Cost-aware loss**: `--loss_type` selects log likelihood, softmax margin, max margin, ramp, or soft ramp (with Hamming cost).

## License / data

BioNLP/NLPBA 2004 data and evaluation script in `data/` follow the respective task licenses.
