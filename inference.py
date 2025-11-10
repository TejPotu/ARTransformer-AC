#!/usr/bin/env python3

import torch
from SemanticTokenConversion import ARTransformerModel, main_inference 
from data import PretrainDataset, collate_fn_pretrain  
from transformers import HubertModel, Wav2Vec2Processor, Wav2Vec2FeatureExtractor

# Main inference function
def inference():
    # Configuration and hyperparameters
    vocab_size = 500  # Semantic tokenizer vocabulary size using HuBERT with 500 clusters
    d_model = 1024  # Embedding dimension in transformer
    nhead = 16  # Number of attention heads
    num_layers = 12  # Number of transformer layers
    dim_feedforward = 4096  # Dimension of the feed-forward layer
    dropout = 0.1  # Dropout rate
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Initialize model (load a pre-trained model)
    model = ARTransformerModel(vocab_size, d_model, nhead, num_layers, dim_feedforward, dropout).to(device)
    model.load_state_dict(torch.load('path_to_model_checkpoint.pth'))  # Load your trained model

    # Load test dataset
    data_dir = 'path_to_data_dir'  # Replace with your path to data
    km_path = 'HuBERT_models/hubert_base_ls960_L9_km500.bin'  # Path to k-means model for tokenization
    processor = Wav2Vec2FeatureExtractor.from_pretrained("facebook/hubert-base-ls960").processor
    hubert_model = HubertModel.from_pretrained("facebook/hubert-base-ls960")
    test_dataset = PretrainDataset(data_dir, km_path, processor, hubert_model, device)

    # Use the first sample in the dataset for inference (replace as needed)
    test_input_tokens, _ = test_dataset[0]  # Assuming the first item is corrupted tokens
    test_input_tokens = torch.tensor(test_input_tokens).unsqueeze(0).to(device)  # Add batch dimension
    
    # Perform inference
    predicted_tokens = main_inference(model, test_input_tokens, device)
    
    # Output predicted tokens
    print(f"Predicted tokens: {predicted_tokens}")

if __name__ == "__main__":
    inference()