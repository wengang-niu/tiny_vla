# causal_lm_loss.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def get_data():
    """准备共用的测试数据"""
    logits = torch.tensor([[
        [1.0, 2.0, 0.5, 0.5], 
        [0.2, 0.5, 3.0, 0.1], 
        [0.1, 0.2, 0.8, 4.0], 
        [1.0, 1.0, 1.0, 1.0]  
    ]])
    labels = torch.tensor([[0, 1, 2, 3]])
    return logits, labels

def calc_loss_by_api(logits, labels):
    """1. 调库版 (PyTorch CrossEntropyLoss)"""
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    
    loss_fct = nn.CrossEntropyLoss()
    loss = loss_fct(shift_logits.view(-1, 4), shift_labels.view(-1))
    return loss.item()

def calc_loss_manual(logits, labels):
    """2. 手搓版 (For循环 + Softmax + -log)"""
    total_loss = 0.0
    for i in range(labels.shape[1] - 1):
        current_logits = logits[0, i, :]
        target_idx = labels[0, i + 1].item()
        
        exp_logits = torch.exp(current_logits - torch.max(current_logits))
        probs = exp_logits / torch.sum(exp_logits)
        target_prob = probs[target_idx].item()
        
        total_loss += -math.log(target_prob)
    return total_loss / (labels.shape[1] - 1)

if __name__ == "__main__":
    logits, labels = get_data()
    print(f"API版 Loss: {calc_loss_by_api(logits, labels):.4f}")
    print(f"手搓版 Loss: {calc_loss_manual(logits, labels):.4f}")