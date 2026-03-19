import torch
import torch.nn as nn
import torch.nn.functional as F

class Attention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.w = nn.Linear(hidden_dim * 2, hidden_dim * 2)
        self.v = nn.Linear(hidden_dim * 2, 1)

    def forward(self, outputs):
        # outputs: (batch, seq_len, hidden*2)
        score = torch.tanh(self.w(outputs))   # (B, L, H)
        attn = self.v(score).squeeze(-1)      # (B, L)
        attn_weights = F.softmax(attn, dim=1) # (B, L)

        # 加权求和
        context = torch.bmm(attn_weights.unsqueeze(1), outputs)
        context = context.squeeze(1)  # (B, H)

        return context


class BiLSTM_Attention(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            batch_first=True,
            bidirectional=True
        )

        self.attention = Attention(hidden_dim)

        # 特征维度：h1 + h2 + |h1-h2| + h1*h2 = 4 * (2*hidden)
        self.fc = nn.Linear(hidden_dim * 8, 2)

    def encode(self, x):
        emb = self.embedding(x)
        outputs, _ = self.lstm(emb)
        context = self.attention(outputs)
        return context

    def forward(self, s1, s2):
        h1 = self.encode(s1)
        h2 = self.encode(s2)

        features = torch.cat(
            [h1, h2, torch.abs(h1 - h2), h1 * h2],
            dim=1
        )

        logits = self.fc(features)
        return logits, h1, h2