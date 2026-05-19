# Machine Translation: English to French

A PyTorch implementation of a Sequence-to-Sequence (Seq2Seq) neural machine translation model with Bahdanau attention mechanism to translate English sentences to French.

## 📋 Project Overview

This project demonstrates building an end-to-end neural machine translation pipeline, including:
- Data preprocessing and tokenization
- Model architecture design (Encoder-Decoder with Attention)
- Training with early stopping
- Inference and evaluation
- Attention weight visualization

## 🏗️ Architecture

**Seq2Seq with Bahdanau Attention:**
- **Encoder**: Bidirectional LSTM (64-dim embeddings, 128 hidden units, 2 layers) → 256-dim output
- **Attention**: Additive attention mechanism computing alignment between decoder and encoder
- **Decoder**: Unidirectional LSTM (64-dim embeddings + 256-dim context, 128 hidden units, 2 layers)
- **Total Parameters**: 1,012,879

## 📊 Results

| Metric | Value |
|--------|-------|
| Best Validation Loss | 2.6298 |
| Training Loss | 2.6315 |
| Epochs Trained | 11/50 (early stopped) |
| Test Samples | 1 |

## 📁 Project Structure

```
machine_translation/
├── README.md                          # This file
├── .gitignore                         # Git ignore rules
├── requirements.txt                   # Python dependencies
├── data/
│   ├── raw/                          # Original data
│   └── processed/                    # Preprocessed data
├── notebooks/
│   ├── 01_data_loading.ipynb
│   ├── 02_eda_exploration.ipynb
│   ├── 03_preprocessing.ipynb
│   ├── 04_tokenization.ipynb
│   ├── 05_data_preparation.ipynb
│   ├── 06_model_definition.ipynb
│   ├── 07_model_training.ipynb
│   └── 08_evaluation_inference.ipynb
├── models/
│   ├── seq2seq_best.pt               # Best trained model
│   ├── seq2seq_complete.pt           # Complete checkpoint
│   ├── optimizer_state.pt            # Optimizer state
│   ├── model_config.json             # Model configuration
│   └── seq2seq_init.pt               # Initial weights
├── results/
│   ├── training/
│   │   ├── training_metrics.json     # Loss history
│   │   └── 01_training_curves.png    # Loss visualization
│   └── evaluation/
│       ├── test_set_predictions.csv  # Predictions
│       ├── evaluation_report.json    # Full report
│       └── 01_attention_weights.png  # Attention heatmap
```

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Clone the repository
cd machine_translation

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Notebooks

Execute notebooks in order:

```bash
# Data processing pipeline
jupyter notebook notebooks/01_data_loading.ipynb
jupyter notebook notebooks/02_eda_exploration.ipynb
jupyter notebook notebooks/03_preprocessing.ipynb
jupyter notebook notebooks/04_tokenization.ipynb
jupyter notebook notebooks/05_data_preparation.ipynb

# Model training pipeline
jupyter notebook notebooks/06_model_definition.ipynb
jupyter notebook notebooks/07_model_training.ipynb
jupyter notebook notebooks/08_evaluation_inference.ipynb
```

### 3. View Results

- **Training Curves**: `results/training/01_training_curves.png`
- **Test Predictions**: `results/evaluation/test_set_predictions.csv`
- **Attention Weights**: `results/evaluation/01_attention_weights.png`

## 📦 Dependencies

- Python 3.11+
- PyTorch 2.12.0
- NumPy
- Pandas
- Matplotlib
- Seaborn

See `requirements.txt` for complete list.

## 🔑 Key Features

1. **Data Pipeline**: Complete preprocessing with special tokens (PAD, UNK, SOS, EOS)
2. **Attention Mechanism**: Bahdanau additive attention for interpretability
3. **Early Stopping**: Prevents overfitting with patience mechanism
4. **Inference**: Greedy decoding for translation generation
5. **Visualization**: Attention weight heatmaps for analysis

## 📈 Training Configuration

- **Optimizer**: Adam (learning rate: 0.001)
- **Loss**: Cross Entropy Loss (ignoring padding tokens)
- **Batch Size**: 8
- **Max Epochs**: 50
- **Early Stopping**: Patience=10, Best Val Loss=2.6298
- **Learning Rate Scheduler**: ReduceLROnPlateau (factor=0.5)
- **Gradient Clipping**: max_norm=1.0
- **Teacher Forcing Ratio**: 0.5 (training), 1.0 (validation)

## 📝 Data

- **Corpus**: 8 English-French parallel sentence pairs
- **Split**: 75% train (6), 12.5% val (1), 12.5% test (1)
- **Vocabulary**:
  - Source (English): 12 tokens
  - Target (French): 14 tokens
- **Max Lengths**: Source=8, Target=10

## 🎯 Usage Example

```python
# Load trained model
import torch
from models import Seq2Seq

model = Seq2Seq(...)
model.load_state_dict(torch.load('models/seq2seq_best.pt'))

# Perform inference
predictions = greedy_decode(model, src_ids, src_lengths, src_mask, device)
```

## 📚 References

- Bahdanau, D., Cho, K., & Bengio, Y. (2014). "Neural Machine Translation by Jointly Learning to Align and Translate"
- Sutskever, I., Vanhoucke, V., & Le, Q. V. (2014). "Sequence to Sequence Learning with Neural Networks"
- PyTorch Documentation: https://pytorch.org/docs/

## 🤝 Contributing

Contributions are welcome! Please ensure:
- Code follows PEP 8 style guidelines
- Notebooks are well-documented
- Results are reproducible

## 📄 License

This project is licensed under the MIT License - see LICENSE file for details.

## ✅ Checklist

- [x] Data pipeline implemented
- [x] Model architecture defined
- [x] Training completed with early stopping
- [x] Evaluation & inference performed
- [x] Attention visualization generated
- [x] Results saved and documented
- [ ] Deployed to production

---

**Last Updated**: May 2026  
**Status**: ✅ Complete Pipeline
