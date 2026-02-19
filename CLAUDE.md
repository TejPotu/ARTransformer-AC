# CLAUDE.md — ARTransformer-AC

## Project Overview

Research implementation of an **Autoregressive Transformer for Accent Conversion**, based on the paper *"Convert and Speak: A Framework for Spontaneous Speech Conversion with Minimum Supervision"*. The pipeline extracts discrete semantic tokens from speech using HuBERT + K-means, then trains a decoder-only transformer to predict target-accent tokens from source-accent tokens.

**Status:** Research framework — not yet trained or validated on real data.

---

## Repository Structure

```
ARTransformer-AC/
├── AR_transformer.py           # Core transformer architecture (layers, positional encoding)
├── SemanticTokenConversion.py  # ARTransformerModel class + train/inference pipeline
├── data.py                     # Dataset, K-means tokenization, masking utilities
├── train.py                    # Training entry point
├── inference.py                # Inference entry point
├── activation.py               # Custom MultiheadAttention implementation
├── optim.py                    # ScaledAdam optimizer and Eden LR scheduler
├── speech_generation.py        # Post-processing utilities for predicted tokens
├── test.ipynb                  # Jupyter notebook for ad-hoc testing
├── american.wav                # Sample audio file
├── checkpoints/                # (created at runtime) model checkpoints
├── dataset/                    # (created at runtime) .wav files + token pair .npz files
└── HuBERT_models/              # (created at runtime) pre-trained HuBERT K-means bin
```

---

## Key Source Files

| File | Responsibility |
|------|---------------|
| `AR_transformer.py` | `SinePositionalEmbedding`, `LayerNorm`, `TransformerDecoderLayer`, `TransformerDecoder` |
| `SemanticTokenConversion.py` | `ARTransformerModel`, `train_one_epoch()`, `compute_loss()`, `inference()`, `main_train()` |
| `data.py` | `ApplyKmeans`, `MaskTransformer`, `TokenPairDataset`, `create_token_pairs()` |
| `activation.py` | Extended `MultiheadAttention` (based on PyTorch's implementation) |
| `optim.py` | `ScaledAdam`, `Eden` scheduler, `BatchedOptimizer` |

---

## Setup

**Python:** 3.8+
**Hardware:** CUDA GPU recommended for training (~267M parameters)

```bash
pip install torch torchaudio transformers fairseq scipy joblib numpy soundfile lhotse
```

Required external assets (not in repo):
- `HuBERT_models/hubert_base_ls960_L9_km500.bin` — K-means checkpoint for semantic tokenization
- `dataset/test_token_pairs.npz` — pre-computed token pair dataset

---

## Common Commands

### Training
```bash
python train.py
```
Trains the model for 10 epochs with the default config. Checkpoints are saved every 100 steps to `checkpoints/`.

### Inference
```bash
python inference.py
```
Requires a trained checkpoint path configured inside `inference.py`.

### Data Preparation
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

### Ad-hoc Testing
```bash
jupyter notebook test.ipynb
```

---

## Model Architecture

**Decoder-only transformer** with causal masking:

```
Input tokens (corrupted / source-accent)
  → Token Embedding (vocab_size=500, d_model=1024)
  → Sine Positional Encoding
  → 12× TransformerDecoderLayer
      - MultiheadAttention (16 heads, causal mask)
      - Feed-forward (d_ff=4096)
      - LayerNorm + Dropout (0.1)
  → Linear projection → vocab_size logits
```

**Default hyperparameters:**

```python
vocab_size      = 500    # K-means clusters (+ token 500 = MASK)
d_model         = 1024
nhead           = 16
num_layers      = 12
dim_feedforward = 4096
dropout         = 0.1
batch_size      = 8
epochs          = 10
learning_rate   = 1e-4
```

---

## Data Format

Token pairs are stored as `.npz` files:
- `corrupted_tokens` — source-accent semantic token sequences (masked/corrupted)
- `target_tokens` — target-accent semantic token sequences

Masking strategy in `MaskTransformer`:
- 80% replaced with mask token (ID 500)
- 10% kept as original
- 10% replaced with random token
- Span lengths sampled from a Poisson distribution

---

## Optimization

- **Optimizer:** `ScaledAdam` (from `optim.py`) — adaptive per-parameter learning rates with gradient clipping
- **Scheduler:** `Eden` — warmup then decay
- Device: `torch.device('cuda' if torch.cuda.is_available() else 'cpu')`

---

## Testing

No automated test suite (pytest/unittest). Use `test.ipynb` for validation and exploratory testing.

---

## Known Limitations

- No trained checkpoint included; the model must be trained from scratch
- Dataset preparation requires external HuBERT K-means binary
- No CI/CD pipeline configured
- K-means quantization may lose fine-grained acoustic information
- `inference.py` has hardcoded placeholder paths that must be updated before use
