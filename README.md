# Accent Conversion with AR Transformer

A PyTorch implementation of an **Autoregressive Transformer** model for accent conversion based on the paper *"Convert and Speak: A Framework for Spontaneous Speech Conversion with Minimum Supervision"*. This is a research project exploring casual, real-time accent conversion models without official implementation code available.

## ⚠️ Project Status

**Note**: This project is a research implementation and has **not been trained or fully tested**. It serves as an experimental framework for exploring accent conversion techniques using semantic tokens and autoregressive transformers.

## 📋 Overview

This project implements a semantic token-based accent conversion pipeline that:

1. **Extracts semantic tokens** from audio using HuBERT (a self-supervised speech model) with K-means clustering
2. **Applies masking strategies** to simulate accent variations
3. **Trains an autoregressive transformer decoder** to predict target accent tokens from corrupted (source accent) tokens
4. **Supports inference** for converting accents in speech

### Key Components

- **HuBERT Feature Extraction**: Uses Facebook's HuBERT model to extract speaker-independent representations
- **Semantic Tokenization**: Quantizes continuous features into discrete tokens using K-means clustering
- **AR Transformer**: A decoder-only transformer with causal masking for autoregressive token prediction
- **Masking Strategy**: Custom masking with Poisson-sampled spans for robustness

## 🏗️ Project Structure

```
AR_transformer/
├── AR_transformer.py           # Main transformer model architecture
├── SemanticTokenConversion.py   # Training and inference functions
├── data.py                      # Dataset preparation and utilities
├── train.py                     # Training script
├── inference.py                 # Inference script
├── activation.py                # Custom activation functions
├── optim.py                     # Optimization utilities (ScaledAdam)
├── speech_generation.py         # Speech generation utilities
├── test.ipynb                   # Jupyter notebook for testing
├── checkpoints/                 # Trained model checkpoints
├── dataset/                     # Training data and token pairs
├── HuBERT_models/              # Pre-trained HuBERT models
└── README.md                    # This file
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- PyTorch 1.13+
- CUDA-capable GPU (recommended)

### Installation

1. Clone the repository and navigate to the project directory:
```bash
cd AR_transformer
```

2. Install required dependencies:
```bash
pip install torch torchaudio transformers fairseq scipy joblib numpy
```

3. Download the HuBERT model and K-means checkpoint:
```bash
# Create directories
mkdir -p HuBERT_models

# Download HuBERT model (you'll need the pre-trained model)
# Place hubert_base_ls960_L9_km500.bin in HuBERT_models/
```

## 📚 Key Modules

### `AR_transformer.py`
Defines the core **ARTransformerModel** class:
- Token embedding with scaling
- Sine positional encoding
- Transformer decoder layers with causal masking
- Output projection to vocabulary

```python
model = ARTransformerModel(
    vocab_size=500,
    d_model=1024,
    nhead=16,
    num_layers=12,
    dim_feedforward=4096,
    dropout=0.1
)
```

### `data.py`
Handles data preparation:
- **ApplyKmeans**: Applies K-means clustering to HuBERT features
- **MaskTransformer**: Applies masking strategies with Poisson-sampled spans
- **TokenPairDataset**: Creates token pair datasets from audio files
- Utility functions for token pair creation and dataset loading

### `SemanticTokenConversion.py`
Training and inference pipeline:
- `train_one_epoch()`: Single epoch training loop
- `compute_loss()`: Cross-entropy loss computation
- `inference()`: Autoregressive token generation
- `main_train()`: Full training script with checkpointing
- `SinePositionalEmbedding`: Custom positional encoding

### `optim.py`
Advanced optimization:
- **ScaledAdam**: Adaptive learning rate optimizer with gradient clipping
- **Eden**: Learning rate scheduler with warmup and decay
- **BatchedOptimizer**: Base class for batched optimization

## 🎯 Model Architecture

### Autoregressive Transformer Decoder

The model uses a **decoder-only transformer** architecture:

```
Input Tokens (corrupted/source accent)
         ↓
Token Embedding + Positional Encoding
         ↓
Transformer Decoder (12 layers)
  - Multi-head Self-Attention (16 heads)
  - Causal Masking (prevents attending to future tokens)
  - Feed-forward Networks
  - Layer Normalization & Dropout
         ↓
Output Projection (→ vocab_size)
         ↓
Predicted Tokens (target accent)
```

### Causal Masking

The model uses triangular causal masks to ensure each token can only attend to previous tokens and itself:

```python
mask = torch.triu(torch.ones(seq_len, seq_len) * float('-inf'), diagonal=1)
```

## 🎓 Training

### Prepare Training Data

1. Place your audio files (`.wav`) in the `dataset/` directory
2. Create token pairs from audio:

```python
from data import create_token_pairs
from transformers import Wav2Vec2FeatureExtractor, HubertModel

processor = Wav2Vec2FeatureExtractor.from_pretrained("facebook/hubert-base-ls960")
hubert_model = HubertModel.from_pretrained("facebook/hubert-base-ls960")

create_token_pairs(
    data_dir='dataset',
    km_path='HuBERT_models/hubert_base_ls960_L9_km500.bin',
    processor=processor,
    model=hubert_model,
    device='cuda',
    output_file='token_pairs.npz'
)
```

### Run Training

```bash
python train.py
```

Training configuration (from `train.py`):
- **Batch Size**: 8 token pairs (4000 targeted tokens per GPU)
- **Epochs**: 10
- **Learning Rate**: 1e-4
- **Optimizer**: ScaledAdam
- **Device**: CUDA if available, otherwise CPU

Model statistics:
- **Total Parameters**: ~267M
- **Trainable Parameters**: ~267M

## 🔍 Inference

### Run Inference

```bash
python inference.py
```

The inference function performs autoregressive generation:
1. Starts with corrupted (source accent) tokens
2. Iteratively predicts the next token using the model
3. Appends predictions to the sequence
4. Continues until reaching maximum sequence length

```python
from SemanticTokenConversion import inference

generated_tokens = inference(
    model=model,
    input_tokens=corrupted_tokens,  # [batch_size, seq_len]
    device=device
)
```

## 📊 Dataset

### Token Pair Format

The project uses `.npz` files containing token pairs:
- **corrupted_tokens**: Source accent semantic tokens
- **target_tokens**: Target accent semantic tokens

```python
# Loading token pairs
data = np.load('token_pairs.npz', allow_pickle=True)
corrupted = data['corrupted_tokens']  # List of sequences
target = data['target_tokens']        # List of sequences
```

### Vocabulary

- **Vocabulary Size**: 500 clusters (from HuBERT K-means)
- **Special Tokens**: Mask token (ID: 500)
- **Max Sequence Length**: 1024 tokens

## 🛠️ Utilities

### Masking Strategy

The `MaskTransformer` class implements BERT-like masking with Poisson-sampled spans:

```python
mask_transformer = MaskTransformer()
corrupted_tokens, mask_indices = mask_transformer.mask_transform_v2(
    input_list=tokens,
    masking_ratio=0.3,        # 30% of tokens masked
    mask_token=500,
    random_token=500
)
```

**Masking Distribution**:
- 80%: Replace with mask token
- 10%: Keep original token
- 10%: Replace with random token

### Positional Encoding

Sine positional encoding with optional learnable scaling:

```python
class SinePositionalEmbedding(nn.Module):
    def __init__(self, dim_model, dropout=0.0, scale=False, alpha=False)
```

## 📖 Configuration

### Hyperparameters

```python
# Model Architecture
vocab_size = 500
d_model = 1024           # Embedding dimension
nhead = 16               # Attention heads
num_layers = 12          # Transformer layers
dim_feedforward = 4096   # FFN hidden dimension
dropout = 0.1

# Training
batch_size = 8
epochs = 10
learning_rate = 1e-4
log_interval = 100
```

### Device Configuration

```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```

## 🔗 Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| torch | 1.13+ | Deep learning framework |
| torchaudio | 0.13+ | Audio processing |
| transformers | 4.0+ | Pre-trained models (HuBERT) |
| fairseq | Latest | Speech processing utilities |
| scipy | 1.0+ | Statistical functions (Poisson) |
| joblib | 1.0+ | K-means model loading |
| numpy | 1.20+ | Numerical computing |

## 📝 Citation

This implementation is based on the paper:

```
@article{convert_speak,
  title={Convert and Speak: A Framework for Spontaneous Speech Conversion with Minimum Supervision},
  year={2023}
}
```

**Note**: This is an unofficial research implementation without access to the official paper's implementation.

## 🐛 Known Limitations

- ⚠️ **Not trained or tested**: This is a research framework, not a production-ready system
- No pretrained checkpoint available
- Limited documentation on dataset preparation
- Requires significant computational resources
- K-means quantization may lose acoustic information

## 📞 Contact & Support

This is a research implementation. For questions or improvements:
1. Review the code structure and comments
2. Refer to the original paper for theoretical background

## 📄 License

This project is provided as-is for research purposes.

---

**Disclaimer**: This is a research project exploring accent conversion techniques. It has not been trained on real data or validated against standard benchmarks. Use at your own discretion for research purposes only.
