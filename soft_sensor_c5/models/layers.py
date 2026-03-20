import torch
import torch.nn as nn
from transformers import AutoModel


class MLP(nn.Module):
    def __init__(self, f_in, f_out, hidden_dim=256, hidden_layers=2, dropout=0.1, activation='tanh'):
        super(MLP, self).__init__()
        if activation == 'relu':
            act = nn.ReLU()
        elif activation == 'tanh':
            act = nn.Tanh()
        else:
            act = nn.GELU()

        layers = [nn.Linear(f_in, hidden_dim), act, nn.Dropout(dropout)]
        for _ in range(hidden_layers - 2):
            layers += [nn.Linear(hidden_dim, hidden_dim), act, nn.Dropout(dropout)]
        layers += [nn.Linear(hidden_dim, f_out)]
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class TimeAdapter(nn.Module):
    """Time-aware adapter for LLM layers"""
    def __init__(self, original_layer, rank=16):
        super().__init__()
        self.original_layer = original_layer
        self.lora_A = nn.Linear(896, rank)
        self.lora_C = nn.LSTM(rank, 896, batch_first=True)
        self.lora_D = nn.LSTM(896, rank, batch_first=True)
        self.lora_B = nn.Linear(rank, 128)
        nn.init.normal_(self.lora_A.weight, std=0.02)
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        original_output = self.original_layer(x)
        x_f = x.float()
        A = self.lora_A(x_f)
        C, _ = self.lora_C(A)
        D, _ = self.lora_D(C)
        B = self.lora_B(D)
        return original_output + B.to(x.dtype)
