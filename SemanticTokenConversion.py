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


# tgt = 1 2 3 4
# inp = 1 6 3 4
# 1 - tgt

# 1 0 0 0 
# 1 6 0 0
# 1 6 3 0
# 1 6 3 4


# teacher forcing
# conc_inp = 1 6 3 4 1 2 3 4

# 1 0 0 0 0 0 0 0
# 1 6 0 0 1 0 0 0
# 1 6 3 0 1 2 0 0
# 1 6 3 4 1 2 3 0



# modify the positional encoding

# from AR_transformer import TransformerDecoderLayer, TransformerDecoder, SinePositionalEmbedding

# 8 - ?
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

    
#  CrossEntropy Loss Function for AR Transformer
def compute_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Compute the CrossEntropy loss between logits and target tokens.
    Args:
        logits: Output logits from the model [batch_size, seq_len, vocab_size]
        target: Ground truth tokens [batch_size, seq_len]
    Returns:
        Loss tensor
    """
    criterion = nn.CrossEntropyLoss()
    logits = logits.view(-1, logits.size(-1))  # Flatten logits for CrossEntropy
    target = target.view(-1)  # Flatten target tokens
    loss = criterion(logits, target)
    return loss

# Training Loop for AR Transformer
def train_one_epoch(
    model: nn.Module, 
    dataloader: DataLoader, 
    optimizer: optim.Optimizer, 
    device: torch.device, 
    scaler: GradScaler,
    epoch: int,
    log_interval: int = 100
) -> None:
    """
    Train the AR Transformer model for one epoch.
    Args:
        model: The AR Transformer model
        dataloader: DataLoader providing training data
        optimizer: Optimizer for model parameter updates
        device: The device to run the training on (e.g., 'cuda' or 'cpu')
        scaler: GradScaler for mixed precision training
        epoch: Current epoch number
        log_interval: Interval for logging progress
    """
    model.train()
    total_loss = 0.0

    for batch_idx, (corrupted_tokens, target_tokens) in enumerate(dataloader):
        corrupted_tokens, target_tokens = corrupted_tokens.to(device), target_tokens.to(device)
        if corrupted_tokens.max().item() >= model.embedding.num_embeddings or corrupted_tokens.min().item() < 0:
            raise ValueError("corrupted_tokens contain indices out of the embedding range.")
        optimizer.zero_grad()

        # Forward pass with mixed precision
        # with autocast():
        #     logits = model(corrupted_tokens)
        #     loss = compute_loss(logits, target_tokens)
        
        # # Backward pass with mixed precision
        # scaler.scale(loss).backward()
        # scaler.step(optimizer)
        # scaler.update()

        # total_loss += loss.item()
        
        logits = model(corrupted_tokens)
        loss = compute_loss(logits, target_tokens)

        # Backward pass
        loss.backward()
        optimizer.step()

        total_loss += loss.item()


        if batch_idx % log_interval == 0:
            logging.info(f"Epoch: {epoch} [{batch_idx}/{len(dataloader)}] Loss: {loss.item():.6f}")
    
    avg_loss = total_loss / len(dataloader)
    logging.info(f"Epoch {epoch} complete. Average Loss: {avg_loss:.6f}")

# Inference function for AR Transformer
def inference(
    model: nn.Module, 
    input_tokens: torch.Tensor, 
    device: torch.device,
) -> torch.Tensor:
    """
    Perform inference with the AR Transformer model.
    Args:
        model: The AR Transformer model
        input_tokens: Input tensor of corrupted tokens [batch_size, seq_len]
        device: Device to run inference on
    Returns:
        Generated token sequence of the same length as input
    """
    model.eval()
    input_tokens = input_tokens.to(device)
    generated_tokens = input_tokens.clone()
    
    with torch.no_grad():
        for i in range(input_tokens.size(1)):
            logits = model(generated_tokens)
            next_token = torch.argmax(logits[:, -1, :], dim=-1).unsqueeze(1)
            generated_tokens = torch.cat((generated_tokens, next_token), dim=1)
            
    return generated_tokens

# Main training script
def main_train(model, train_dataloader, epochs, learning_rate, device, log_interval, optim_name="AdamW", checkpoint_dir="checkpoints"):
    """
    Main function for training the AR Transformer model, with checkpointing.
    """
    # Optimizer and GradScaler for mixed precision
    if optim_name == "ScaledAdam":
        parameters_names = [
            [name for name, _ in model.named_parameters()]
        ]
        optimizer = ScaledAdam(
            model.parameters(),
            lr=learning_rate,
            betas=(0.9, 0.95),
            clipping_scale=2.0,
            parameters_names=parameters_names,
            show_dominant_parameters=False,
            clipping_update_period=1000,
        )
    elif optim_name == "AdamW":
        optimizer = optim.AdamW(model.parameters(), lr=learning_rate)
    scaler = GradScaler() if torch.cuda.is_available() else None
    
    # Check if a checkpoint exists
    latest_checkpoint = None
    if os.path.exists(checkpoint_dir):
        checkpoints = [os.path.join(checkpoint_dir, f) for f in os.listdir(checkpoint_dir) if f.endswith('.pt')]
        if checkpoints:
            latest_checkpoint = max(checkpoints, key=os.path.getmtime)
    
    # Load checkpoint if available
    start_epoch = 1
    if latest_checkpoint:
        start_epoch = load_checkpoint(model, optimizer, scaler, latest_checkpoint)

    # Training loop
    for epoch in range(start_epoch, epochs + 1):
        train_one_epoch(
            model=model, 
            dataloader=train_dataloader, 
            optimizer=optimizer, 
            device=device, 
            scaler=scaler,
            epoch=epoch,
            log_interval=log_interval
        )
        
        # Save checkpoint after every n epochs
        if epoch % 100 == 0:
            save_checkpoint(model, optimizer, epoch, scaler, checkpoint_dir)
    
    logging.info("Training Complete.")
    
    
# Inference script
def main_inference(model, test_input_tokens, device):
    """
    Perform inference with the trained AR Transformer model.
    Args:
        model: Trained AR Transformer model instance
        test_input_tokens: Input tensor for inference [batch_size, seq_len]
        device: Device for inference ('cuda' or 'cpu')
    Returns:
        Predicted tokens for the input
    """
    predicted_tokens = inference(model, test_input_tokens, device)
    logging.info(f"Inference complete. Predicted tokens: {predicted_tokens}")
    return predicted_tokens 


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


# class SinePositionalEmbedding(nn.Module):
#     def __init__(self, d_model, max_len=5000):
#         super(SinePositionalEmbedding, self).__init__()
#         self.dropout = nn.Dropout(p=0.1)

#         pe = torch.zeros(max_len, d_model)
#         position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
#         div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
#         pe[:, 0::2] = torch.sin(position * div_term)
#         pe[:, 1::2] = torch.cos(position * div_term)
#         pe = pe.unsqueeze(0).transpose(0, 1)
#         self.register_buffer('pe', pe)

#     def forward(self, x):
#         x = x + self.pe[:x.size(0), :]
#         return self.dropout(x)
