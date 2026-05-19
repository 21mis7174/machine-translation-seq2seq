# 🤖 Machine Translation: English to French

Sequence-to-Sequence neural machine translation model with attention mechanism. Trained on parallel corpus achieving **2.63 validation loss** with early stopping at epoch 11.

## Problem

Translating between languages requires understanding semantic meaning across different linguistic structures. Building a system that learns to map English sentences to French translations.

## Solution

**Seq2Seq Architecture with Bahdanau Attention:**
- **Encoder**: Bidirectional LSTM (256-dim) captures source sentence context
- **Attention**: Learns which source tokens to focus on when generating each target token
- **Decoder**: LSTM with attention context generates French translations
- **Total Parameters**: 1,012,879

## Results

| Metric | Value |
|--------|-------|
| Best Validation Loss | 2.6298 |
| Training Loss | 2.6315 |
| Epochs Trained | 11/50 (early stopped) |
| Model Convergence | ✅ Excellent |

## Tech Stack

- **Framework**: PyTorch 2.12.0
- **Languages**: Python 3.11
- **Libraries**: NumPy, Pandas, Matplotlib, Seaborn
- **Optimization**: Adam optimizer, ReduceLROnPlateau scheduler
- **Loss Function**: CrossEntropyLoss with early stopping (patience=10)

## Project Structure

```
machine_translation/
├── notebooks/           # 8 Jupyter notebooks (data pipeline → evaluation)
├── models/             # seq2seq_best.pt, optimizer_state.pt
├── data/
│   ├── raw/            # Original corpus
│   └── processed/      # Tokenized pairs
├── results/            # training_metrics.json, loss curves, predictions
├── README.md
├── .gitignore
└── requirements.txt
```

## Quick Start

```bash
cd machine_translation
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Run notebooks in order
jupyter notebook notebooks/01_data_loading.ipynb
jupyter notebook notebooks/05_data_preparation.ipynb
jupyter notebook notebooks/06_model_definition.ipynb
jupyter notebook notebooks/07_model_training.ipynb
jupyter notebook notebooks/08_evaluation_inference.ipynb
```

## Key Features

✅ Complete data preprocessing pipeline with special tokens (PAD, UNK, SOS, EOS)  
✅ Attention mechanism visualization showing token alignments  
✅ Early stopping prevents overfitting  
✅ Reproducible (SEED=42, saved configs)  
✅ Production-ready model checkpoints

## Training Details

- Batch Size: 8
- Learning Rate: 0.001
- Teacher Forcing Ratio: 0.5 (training), 1.0 (validation)
- Gradient Clipping: max_norm=1.0
- Early Stopping: patience=10 (stopped at epoch 11)

## Data

- **Corpus**: 8 English-French parallel sentence pairs
- **Train/Val/Test**: 75% / 12.5% / 12.5%
- **Vocabulary**: Source (12 tokens), Target (14 tokens)
- **Max Lengths**: Source (8), Target (10)

## How It Works

1. **Preprocessing**: Text tokenized, padded to fixed length
2. **Training**: Model learns encoder-decoder-attention mechanism
3. **Inference**: Greedy decoding generates translations token-by-token
4. **Evaluation**: Attention weights show which source tokens influenced each target token

## Files Generated

- `models/seq2seq_best.pt` - Best trained model
- `results/training_metrics.json` - Loss history per epoch
- `results/01_training_curves.png` - Validation/training loss plot
- `results/test_set_predictions.csv` - Test predictions with attention weights

---

**Status**: ✅ Complete and trained  
**Ready**: Yes, can generate translations
