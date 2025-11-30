import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    def __init__(self, num_freqs: int, include_input: bool = True):
        super().__init__()
        self.num_freqs = num_freqs
        self.include_input = include_input
        freqs = 2.0 ** torch.arange(num_freqs).float()
        self.register_buffer("freqs", freqs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., D)
        out = [x] if self.include_input else []
        for f in self.freqs:
            out.append(torch.sin(x * f))
            out.append(torch.cos(x * f))
        return torch.cat(out, dim=-1)


class NeuralCorrespondenceField(nn.Module):
    """
    Lightweight Neural Correspondence Field (NCF).
    Inputs: positions (N,3), times (N,1)
    Outputs: dict with keys 'motion_vector' (N,3) and 'confidence' (N,1 in (0,1))
    """

    def __init__(
        self,
        pos_freqs: int = 8,
        time_freqs: int = 6,
        hidden_dim: int = 256,
        num_layers: int = 6,
        use_attention: bool = True,
    ):
        super().__init__()
        self.pos_enc = PositionalEncoding(pos_freqs, include_input=True)
        self.time_enc = PositionalEncoding(time_freqs, include_input=True)
        in_dim = (3 + 2 * pos_freqs * 3) + (1 + 2 * time_freqs * 1)

        layers = []
        for i in range(num_layers):
            ind = in_dim if i == 0 else hidden_dim
            outd = hidden_dim
            layers.append(nn.Linear(ind, outd))
            layers.append(nn.ReLU())
            # optional skip can be implemented by user if desired
        self.net = nn.Sequential(*layers)

        # optional simple attention: a single self-attention block over features
        self.use_attention = use_attention
        if use_attention:
            self.attn = nn.MultiheadAttention(hidden_dim, num_heads=4, batch_first=True)

        # output heads
        self.motion_head = nn.Linear(hidden_dim, 3)
        self.conf_head = nn.Linear(hidden_dim, 1)

    def forward(self, positions: torch.Tensor, times: torch.Tensor):
        # positions: (N,3), times: (N,1) or (N,)
        if times.dim() == 1:
            times = times.unsqueeze(-1)
        # encode
        p_enc = self.pos_enc(positions)
        t_enc = self.time_enc(times)
        x = torch.cat([p_enc, t_enc], dim=-1)
        h = self.net(x)

        if self.use_attention:
            # small hack: run a single attention with sequence length N treated as sequence
            # to avoid huge memory, only use attention when N is small; otherwise skip
            N = h.shape[0]
            if N <= 4096:
                # (batch_first True): input (N, 1, hidden_dim) -> but attn expects (batch, seq, dim)
                # make a single-batch sequence
                seq = h.unsqueeze(0)  # (1, N, D)
                attended, _ = self.attn(seq, seq, seq)
                h = attended.squeeze(0)

        motion = self.motion_head(h)
        conf = torch.sigmoid(self.conf_head(h))
        return {"motion_vector": motion, "confidence": conf}
