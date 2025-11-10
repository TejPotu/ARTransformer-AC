from functools import partial
from typing import Any, Dict, List, Tuple, Union
import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import logging
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from typing import Tuple
from optim import ScaledAdam
import tqdm


def generate_causal_mask(sz):
    mask = torch.triu(torch.ones(sz, sz) * float('-inf'), diagonal=1)
    return mask

# Save checkpoint
def save_checkpoint(model, optimizer, epoch, scaler, checkpoint_dir="checkpoints"):
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_epoch_{epoch}.pt")
    
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scaler_state_dict': scaler.state_dict()
    }, checkpoint_path)
    
    logging.info(f"Checkpoint saved at {checkpoint_path}")

# Load checkpoint
def load_checkpoint(model, optimizer, scaler, checkpoint_path):
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scaler.load_state_dict(checkpoint['scaler_state_dict'])
    start_epoch = checkpoint['epoch'] + 1
    logging.info(f"Checkpoint loaded. Resuming from epoch {start_epoch}")
    return start_epoch

# Autoregressive Transformer Model
class ARTransformerModel(nn.Module):
    def __init__(
        self,
        vocab_size,
        d_model,
        nhead,
        num_layers,
        dim_feedforward,
        dropout=0.1,
    ):
        super(ARTransformerModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size + 1, d_model)  # +1 MASK tokens
        self.pos_encoder = SinePositionalEmbedding(d_model)
        self.decoder_layer = nn.TransformerDecoderLayer(d_model, nhead, dim_feedforward=2048, dropout=0.1, activation='gelu')
        self.decoder = nn.TransformerDecoder(self.decoder_layer, num_layers)
        self.output_layer = nn.Linear(d_model, vocab_size + 1) # change to vocab_size
        self.d_model = d_model

    def forward(self, input_tokens):
        embeddings = self.embedding(input_tokens) * math.sqrt(self.d_model)
        embeddings = self.pos_encoder(embeddings)  
            
        seq_len = input_tokens.size(1)
        tgt_mask = generate_causal_mask(seq_len).to(input_tokens.device)
    
        output = self.decoder(
            embeddings.transpose(0,1),  # Transformer expects seq_len, batch_size, d_model
            memory=None,
            tgt_mask=tgt_mask,
            # tgt_key_padding_mask=tgt_key_padding_mask,
        )
        logits = self.output_layer(output.transpose(0,1))
        return logits
    
    def generate(self, input_tokens, target_length):
        """
        Generates a sequence of tokens autoregressively until the target length is reached.
    
        Args:
            input_tokens (torch.Tensor): Initial input tokens, shape (batch_size, seq_len).
            target_length (int): Desired length of the output sequence.
    
        Returns:
            torch.Tensor: Generated sequence of tokens, shape (batch_size, target_length).
        """
        self.eval()
        generated_tokens = input_tokens
        for _ in range(target_length - input_tokens.size(1)):
            # Create autoregressive mask (triangular to prevent looking at future tokens)
            seq_len = generated_tokens.size(1)
            tgt_mask = torch.triu(torch.ones(seq_len, seq_len) * float('-inf'), diagonal=1).to(generated_tokens.device)
            
            # Get the logits for the current sequence
            with torch.no_grad():
                logits = self.forward(generated_tokens, tgt_mask=tgt_mask)
            
            # Take the last token prediction and add to generated sequence
            next_token_logits = logits[:, -1, :]
            next_token = next_token_logits.argmax(dim=-1, keepdim=True)  
            
            generated_tokens = torch.cat([generated_tokens, next_token], dim=1)
            
            # Stop if the required length is reached
            if generated_tokens.size(1) == target_length:
                break
            
        return generated_tokens


class SinePositionalEmbedding(nn.Module):
    def __init__(
        self,
        dim_model: int,
        dropout: float = 0.0,
        scale: bool = False,
        alpha: bool = False,
    ):
        super().__init__()
        self.dim_model = dim_model
        self.x_scale = math.sqrt(dim_model) if scale else 1.0
        self.alpha = nn.Parameter(torch.ones(1), requires_grad=alpha)
        self.dropout = torch.nn.Dropout(p=dropout)

        self.reverse = False
        self.pe = None
        self.extend_pe(torch.tensor(0.0).expand(1, 4000))

    def extend_pe(self, x):
        """Reset the positional encodings."""
        if self.pe is not None:
            if self.pe.size(1) >= x.size(1):
                if self.pe.dtype != x.dtype or self.pe.device != x.device:
                    self.pe = self.pe.to(dtype=x.dtype, device=x.device)
                return
        pe = torch.zeros(x.size(1), self.dim_model)
        if self.reverse:
            position = torch.arange(
                x.size(1) - 1, -1, -1.0, dtype=torch.float32
            ).unsqueeze(1)
        else:
            position = torch.arange(
                0, x.size(1), dtype=torch.float32
            ).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, self.dim_model, 2, dtype=torch.float32)
            * -(math.log(10000.0) / self.dim_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.pe = pe.to(device=x.device, dtype=x.dtype).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.extend_pe(x)
        output = x.unsqueeze(-1) if x.ndim == 2 else x
        output = output * self.x_scale + self.alpha * self.pe[:, : x.size(1)]
        return self.dropout(output)

