import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossModalAttention(nn.Module):
    """Cross-modal attention between time series and text embeddings"""
    def __init__(self, d_model=896):
        super().__init__()
        self.d_model = d_model
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)

    def forward(self, time_seq, word):
        text_emb = word.unsqueeze(0)
        Q = self.query(time_seq)
        K = self.key(text_emb)
        V = self.value(text_emb)
        attn_scores = torch.matmul(Q, K.transpose(1, 2)) / (self.d_model ** 0.5)
        attn_weights = F.softmax(attn_scores, dim=-1)
        return torch.matmul(attn_weights, V)


class GatedFusion(nn.Module):
    """Gated fusion of time and text features"""
    def __init__(self, d_model=896):
        super().__init__()
        self.gate_net = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, time_feat, text_feat, word):
        time_mean = time_feat.mean(dim=1)
        word_norm = F.normalize(word, dim=1)
        time_norm = F.normalize(time_mean, dim=1)
        sim_matrix = torch.matmul(time_norm, word_norm.T)
        _, topk_idx = torch.topk(sim_matrix, k=32, dim=1)
        selected_text = word[topk_idx].mean(dim=1).unsqueeze(1)
        enhanced_align = text_feat * torch.softmax(selected_text, dim=1)
        combined = torch.cat([time_feat, enhanced_align], dim=-1)
        gate = self.gate_net(combined)
        fused = gate * time_feat + (1 - gate) * text_feat
        return self.out_proj(fused)


class AlignFusionModel(nn.Module):
    """Semantic alignment and fusion module"""
    def __init__(self):
        super().__init__()
        self.attention = CrossModalAttention()
        self.fusion = GatedFusion()

    def forward(self, time_data, text_emb):
        aligned_text = self.attention(time_data, text_emb)
        return self.fusion(time_data, aligned_text, text_emb)
