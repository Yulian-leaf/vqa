from __future__ import annotations

import torch.nn as nn


class BaseRNN(nn.Module):
    """Minimal BaseRNN used by Encoder/Decoder.

    The original upstream implementation isn't included in this repo snapshot.
    This version supports the attributes accessed in Encoder_Decoder.py.
    """

    def __init__(
        self,
        vocab_size: int,
        max_len: int,
        hidden_size: int,
        input_dropout_p: float,
        dropout_p: float,
        n_layers: int,
        rnn_cell: str,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.hidden_size = hidden_size
        self.n_layers = n_layers
        self.input_dropout = nn.Dropout(p=input_dropout_p)
        self.dropout_p = dropout_p

        cell = (rnn_cell or "lstm").lower()
        if cell == "lstm":
            self.rnn_cell = nn.LSTM
        elif cell == "gru":
            self.rnn_cell = nn.GRU
        elif cell == "rnn":
            self.rnn_cell = nn.RNN
        else:
            raise ValueError(f"Unsupported rnn_cell: {rnn_cell}")
