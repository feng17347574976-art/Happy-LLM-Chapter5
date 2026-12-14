
import torch
import torch.nn as nn

from model_config import ModelConfig
from rmsnorm import RMSNorm
from attention import Attention
from mlp import MLP


class DecoderLayer(nn.Module):
    def __init__(self, layer_id: int, args: ModelConfig):
        super().__init__()

        self.n_heads = args.n_heads
        self.dim = args.dim
        self.head_dim = args.dim // args.n_heads

        self.attention = Attention(args)

        self.feed_forward = MLP(
            dim=args.dim,
            hidden_dim=args.hidden_dim,
            multiple_of=args.multiple_of,
            dropout=args.dropout,
        )

        self.layer_id = layer_id

        self.attention_norm = RMSNorm(
            args.dim, eps=args.norm_eps
        )
        self.ffn_norm = RMSNorm(
            args.dim, eps=args.norm_eps
        )

    def forward(self, x, freqs_cos, freqs_sin):
        h = x + self.attention.forward(
            self.attention_norm(x),
            freqs_cos,
            freqs_sin
        )

        out = h + self.feed_forward.forward(
            self.ffn_norm(h)
        )

        return out


if __name__ == "__main__":
    from rope import precompute_freqs_cis

    args = ModelConfig()

    decoderlayer = DecoderLayer(0, args)

    dim = args.dim
    seq_len = 50

    x = torch.randn(1, seq_len, dim)

    freqs_cos, freqs_sin = precompute_freqs_cis(
        dim // args.n_heads,
        seq_len
    )

    out = decoderlayer(x, freqs_cos, freqs_sin)

    print(out.shape)
