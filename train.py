#!/usr/bin/env python3

import logging
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from transformers import Wav2Vec2Processor, HubertModel, Wav2Vec2FeatureExtractor
from SemanticTokenConversion import ARTransformerModel, main_train 
from data import create_token_pairs, TokenPairDataset, collate_fn_token_pairs

# Main training function
def train():
    # Configuration and hyperparameters based on prompt
    vocab_size = 500  # Semantic tokenizer vocabulary size using HuBERT with 500 clusters
    d_model = 1024  # Embedding dimension in transformer
    nhead = 16  # Number of attention heads
    num_layers = 12  # Number of transformer layers
    dim_feedforward = 4096  # Dimension of the feed-forward layer
    dropout = 0.1  # Dropout rate
    batch_size = 4000  # Targeted 4k tokens per GPU, with batch size based on available tokens and GPU memory
    epochs = 10
    learning_rate = 1e-4
    log_interval = 100
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"Using device: {device}")
    # Initialize model
    model = ARTransformerModel(vocab_size, d_model, nhead, num_layers, dim_feedforward, dropout).to(device)

    # print(model)
    
    # print total parameters and trainable parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f'{total_params:,} total parameters.')
    total_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'{total_trainable_params:,} training parameters.')
    
    
    # Load training dataset
    data_dir = 'dataset'  # Replace with the path to your data
    km_path = 'HuBERT_models/hubert_base_ls960_L9_km500.bin'  # Path to k-means model for tokenization
    processor = Wav2Vec2FeatureExtractor.from_pretrained("facebook/hubert-base-ls960")
    hubert_model = HubertModel.from_pretrained("facebook/hubert-base-ls960")
    hubert_model.eval()

    # Prepare dataset and DataLoader
    
    # First, preprocess the data and save to a single .npz file
    # create_token_pairs(data_dir=data_dir, km_path=km_path, processor=processor, model=model, device='cuda', output_file='token_pairs.npz')

    # Then, initialize the dataset and dataloader
    train_dataset = TokenPairDataset(npz_file='dataset/test_token_pairs.npz')
    train_dataloader = DataLoader(train_dataset, batch_size=8, shuffle=True, collate_fn=collate_fn_token_pairs)

    # Begin training
    main_train(model, train_dataloader, epochs, learning_rate, device, log_interval, optim_name='ScaledAdam')

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    train()