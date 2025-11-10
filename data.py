import os
import logging
import sys

import soundfile as sf
import math
import numpy as np
from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import Dataset, DataLoader
from typing import Any, Callable, List, Optional, Tuple, Union

# from feature_utils import get_path_iterator, dump_feature
# from fairseq.data.audio.audio_utils import get_features_or_waveform


import torchaudio
import random  
from scipy.stats import poisson  
import numpy as np 
import joblib

# Constants
VOCAB_SIZE = 500  # Adjusted according to HuBERT tokenizer vocab size
MAX_SEQ_LEN = 1024  # Maximum sequence length
BATCH_SIZE = 8
MASK_TOKEN_ID = VOCAB_SIZE
LAYER = 9


class ApplyKmeans:
    def __init__(self, km_path):
        self.km_model = joblib.load(km_path)
        self.cluster_centers = self.km_model.cluster_centers_
        self.C = torch.from_numpy(self.cluster_centers).float()
        if torch.cuda.is_available():
            self.C = self.C.cuda()

    def __call__(self, x):
        # x: torch.Tensor of shape (num_frames, feature_dim)
        if not isinstance(x, torch.Tensor):
            x = torch.from_numpy(x).float()
        if torch.cuda.is_available():
            x = x.cuda()
        # Compute distances to cluster centers
        dist = (
            x.pow(2).sum(1, keepdim=True)
            - 2 * torch.matmul(x, self.C.t())
            + self.C.pow(2).sum(1).unsqueeze(0)
        )
        # Get the cluster assignments
        cluster_ids = dist.argmin(dim=1).cpu().numpy()
        return cluster_ids

class MaskTransformer:  
    def apply_masking_strategy(self, item, mask_token=500, random_token=500, force_mask=False):      
        if force_mask:  
            return mask_token, True  
        else:  
            prob = random.random()      
            if prob < 0.8:      
                return mask_token, True    
            else:      
                prob2 = random.random()      
                if prob2 < 0.5:      
                    return item, False  
                else:      
                    return random.randint(0, random_token), True  
    def poisson_sampling(self, lam=3, size=1):  
        return np.random.poisson(lam, size)
    def mask_transform_v2(self, input_list, masking_ratio=0.3, mask_token=500, random_token=500):      
        num_masked = int(len(input_list) * masking_ratio)      
        masked_indices = sorted(random.sample(range(len(input_list)), num_masked))
        masked_list = []      
        masked_final_indices = []    
        i = 0  
        idx = 0  
        while i < len(input_list):  
            if i not in masked_indices or idx >= len(masked_indices):

                masked_final_indices.append(0)
                masked_list.append(input_list[i])  
                i += 1  
            else:    
                num_replacements = self.poisson_sampling(3,1)[0]
                force_mask = True if random.random() < 0.8 else False  
                  
                if force_mask:  
                    for _ in range(num_replacements):  
                        if i < len(input_list) and idx < len(masked_indices) :
                            if idx ==len(masked_indices)-1 or i< masked_indices[idx+1]:
                                masked_item, _ = self.apply_masking_strategy(input_list[i], mask_token, random_token=random_token, force_mask=force_mask) 
                                
                                masked_list.append(masked_item)  
                                masked_final_indices.append(1)  
                                i += 1  
                        else:  
                            break  
                else:  
                    masked_final_indices.append(0)  
                    masked_list.append(input_list[i])  
                    i += 1  
                  
                idx += 1  
          
        masked_final_indices = masked_final_indices[1:]+[0]  
        return masked_list, masked_final_indices  



def create_token_pairs(data_dir: str, km_path: str, processor, model, device, max_seq_len=1024, output_file='token_pairs.npz'):
    file_paths = [
        os.path.join(data_dir, fname) for fname in os.listdir(data_dir) if fname.endswith('.wav')
    ]
    km_model = ApplyKmeans(km_path).to(device)
    model = model.to(device)
    
    corrupted_tokens_list = []
    target_tokens_list = []
    
    for wav_path in file_paths:
        # Load audio file
        waveform, sample_rate = torchaudio.load(wav_path)
        waveform = waveform.squeeze(0).to(device)

        # Process waveform with processor
        inputs = processor(
            waveform.cpu().numpy(),  # Processor expects a numpy array
            sampling_rate=sample_rate,
            return_tensors="pt",
            padding=True
        ).to(device)

        # Extract hidden states and quantize
        with torch.no_grad():
            hidden_states = model(**inputs, output_hidden_states=True).hidden_states
            features = hidden_states[-1].squeeze(0).to(device)
            tokens = km_model(features)

        # Truncate sequence if it exceeds max_seq_len
        if len(tokens) > max_seq_len:
            tokens = tokens[:max_seq_len]

        # Apply masking
        mask_transformer = MaskTransformer()
        corrupted_tokens, _ = mask_transformer.mask_transform_v2(tokens)

        # Append to lists
        corrupted_tokens_list.append(corrupted_tokens)
        target_tokens_list.append(tokens)

    # Save all token pairs in a single .npz file
    np.savez(output_file, corrupted_tokens=corrupted_tokens_list, target_tokens=target_tokens_list)
    print(f"Saved token pairs to {output_file}")


def test_create_token_pairs():
    corrupted_tokens_list = []
    target_tokens_list = []
    # create dummy tokens ranging from 0 to 500
    tokens = np.random.randint(0, 500, 10240)
    # apply masking
    mask_transformer = MaskTransformer()
    corrupted_tokens, _ = mask_transformer.mask_transform_v2(tokens)
    
    # append to lists
    corrupted_tokens_list.append(corrupted_tokens)
    target_tokens_list.append(tokens)
    
    # Save all token pairs in a single .npz file
    np.savez('dataset/test_token_pairs.npz', corrupted_tokens=corrupted_tokens_list, target_tokens=target_tokens_list)
    print(f"Saved token pairs to {'dataset/test_token_pairs.npz'}")


# Pre-training Dataset
class TokenPairDataset(Dataset):
    def __init__(self, npz_file: str):
        # Load all token pairs from .npz file
        data = np.load(npz_file, allow_pickle=True)
        self.corrupted_tokens_list = data['corrupted_tokens']
        self.target_tokens_list = data['target_tokens']
        
        # Flatten token lists to create individual frame-level samples
        self.corrupted_tokens = [token for seq in self.corrupted_tokens_list for token in seq]
        self.target_tokens = [token for seq in self.target_tokens_list for token in seq]

    def __len__(self):
        return len(self.corrupted_tokens)

    def __getitem__(self, idx):
        corrupted_token = torch.tensor([self.corrupted_tokens[idx]], dtype=torch.long)  # Single token as a tensor
        target_token = torch.tensor([self.target_tokens[idx]], dtype=torch.long)
        return corrupted_token, target_token

# Collate function to handle frame-level (token-level) batches
def collate_fn_token_pairs(batch):
    corrupted_batch = torch.stack([item[0] for item in batch])
    target_batch = torch.stack([item[1] for item in batch])
    return corrupted_batch, target_batch


def test_collate_fn_token_pairs():
    # Create dummy dataset
    dataset = TokenPairDataset('dataset/test_token_pairs.npz')
    dataloader = DataLoader(dataset, batch_size=1024, shuffle=True, collate_fn=collate_fn_token_pairs)
    
    # for corrupted_batch, target_batch in dataloader:
    #     print(corrupted_batch.shape)
    #     print(target_batch.shape)
        
    for batch_idx, (corrupted_tokens, target_tokens) in enumerate(dataloader):
        print(corrupted_tokens.max().item())
        print(corrupted_tokens.min().item())
        print(corrupted_tokens)

    
    
    
def __main__():
    test_create_token_pairs()
    test_collate_fn_token_pairs()
    
if __name__ == '__main__':
    __main__()
    