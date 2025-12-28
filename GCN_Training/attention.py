from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    """Dot-product attention over encoder outputs."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size

    def forward(self, decoder_outputs, encoder_outputs):  # noqa: ANN001
        # decoder_outputs: (B, T, H)
        # encoder_outputs: (B, S, H)
        attn_scores = torch.bmm(decoder_outputs, encoder_outputs.transpose(1, 2))  # (B, T, S)
        attn_weights = F.softmax(attn_scores, dim=-1)
        context = torch.bmm(attn_weights, encoder_outputs)  # (B, T, H)
        combined = context + decoder_outputs
        return combined, attn_weights
