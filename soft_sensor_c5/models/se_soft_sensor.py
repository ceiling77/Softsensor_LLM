import os
import torch
import torch.nn as nn
from transformers import AutoModel
from .layers import MLP, TimeAdapter
from .fusion import AlignFusionModel


def add_time_adapter(model, rank=8):
    """Add time adapters to LLM attention layers"""
    for layer in model.layers:
        layer.self_attn.k_proj = TimeAdapter(layer.self_attn.k_proj, rank)
        layer.self_attn.v_proj = TimeAdapter(layer.self_attn.v_proj, rank)
    return model


class SE_SoftSensor(nn.Module):
    """SE-LLM based Soft Sensor for C5 quality prediction"""
    def __init__(self, configs):
        super().__init__()
        self.token_len = configs.token_len
        self.device = f"cuda:{configs.gpu}"

        # Load pretrained LLM
        _model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../pretrained_models/Qwen-0.5B-GRPO"))
        self.gpt2 = AutoModel.from_pretrained(_model_path).to(self.device)
        self.hidden_dim = 896

        # Freeze LLM parameters
        for param in self.gpt2.parameters():
            param.requires_grad = False

        # Encoder/Decoder for time series
        self.encoder = MLP(self.token_len, self.hidden_dim,
                          configs.mlp_hidden_dim, configs.mlp_hidden_layers,
                          configs.dropout, configs.mlp_activation)
        self.decoder = MLP(self.hidden_dim, self.token_len,
                          configs.mlp_hidden_dim, configs.mlp_hidden_layers,
                          configs.dropout, configs.mlp_activation)

        # Semantic alignment
        self.word_embeddings = self.gpt2.get_input_embeddings().weight
        self.vocab_size = self.word_embeddings.shape[0]
        self.text_prototype_linear = nn.Linear(self.vocab_size, 1500)
        self.fusion = AlignFusionModel()

        # Add time adapters
        self.gpt2 = add_time_adapter(self.gpt2)

        # Soft sensor head
        self.predictor = nn.Linear(self.hidden_dim, 1)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        # x_enc: (batch, seq_len, 43) - process parameters

        # Instance normalization per variable
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev

        bs, seq_len, n_vars = x_enc.shape

        # Channel-independent tokenization: (bs*n_vars, n_patches, token_len)
        x_enc = x_enc.permute(0, 2, 1).reshape(bs * n_vars, seq_len)
        fold_out = x_enc.unfold(dimension=-1, size=self.token_len, step=self.token_len)

        # Encode to LLM space: (bs*n_vars, n_patches, hidden_dim)
        times_embeds = self.encoder(fold_out)

        # Get text prototypes for semantic alignment
        prompt_key = self.text_prototype_linear(self.word_embeddings.float().transpose(0, 1)).transpose(0, 1)

        # Semantic fusion
        times_embeds = self.fusion(times_embeds, prompt_key)

        # Pass through LLM: (bs*n_vars, n_patches, hidden_dim)
        llm_out = self.gpt2(inputs_embeds=times_embeds.to(self.gpt2.dtype)).last_hidden_state.float()

        # Take last patch hidden state for each variable: (bs*n_vars, hidden_dim)
        feat = llm_out[:, -1, :]

        # Reshape and aggregate across all variables: (bs, hidden_dim)
        feat = feat.reshape(bs, n_vars, self.hidden_dim).mean(dim=1)

        # Predict C5 quality: (bs, 1)
        return self.predictor(feat)
