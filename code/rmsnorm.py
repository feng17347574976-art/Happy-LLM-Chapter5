import torch
import torch.nn as nn

from model_config import ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float()).type_as(x)
        return output * self.weight


if __name__ == "__main__":
    args = ModelConfig()

    norm = RMSNorm(args.dim, args.norm_eps)
    x = torch.randn(1, 50, args.dim)
    output = norm(x)

    print(output.shape)