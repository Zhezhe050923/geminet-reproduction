"""
Geminet decoder: lambda (edge dual variables) -> path split ratios.

把 edge-level 的 λ，变成 path-level 的 split ratio

输入：lambda，形状 [B,E]
输出：split，形状 [B,P]

把“边的拥塞/对偶信号”翻译成“路径分流比例”

Core paper mechanism:
  1. path_cost = path_to_edges @ lambda          (scalar per path)
    用 path_to_edges 把每条 path 上经过的边对应的 λ 加起来 ->得到 path_cost

  2. For each commodity group: softmin over its path costs -> split ratios
    对每个 commodity 自己的那几条 path 做 softmin / softmax ->得到 split ratio

  split_ratio[p] = exp(-cost[p] / T) / sum_{q in same_comm} exp(-cost[q] / T)
  where T is the softmax temperature.

  Constraints satisfied automatically:
    - split_ratio >= 0  (exp is always positive)
    - sum_{p in P_st} split_ratio = 1  (softmax normalization per commodity group)
"""

import torch
import numpy as np


class GeminetDecoder:
    """Decode edge-level dual variables (lambda) to per-path split ratios.

    Args:
        env: GeminetEnv with num_paths, num_edges, path_to_edges_t, comm_slices
        temperature: softmin temperature (default 1.0, as in paper)
    """

    def __init__(self, env, temperature=1.0):
        self.env = env
        self.temperature = temperature
        self.path_to_edges_t = env.path_to_edges_t          # [P, E]
        self.comm_slices = env.comm_slices                  # [(start, num_paths), ...]
        self.num_comm = env.num_commodities

    def forward(self, lam: torch.Tensor) -> torch.Tensor:
        """
        Decode edge dual variables to path split ratios.

        Args:
            lam: edge dual variables, shape [B, E] or [E]

        Returns:
            split: path split ratios, shape [B, P] or [P]
               Each commodity group sums to 1.
        """
        if lam.dim() == 1:
            lam = lam.unsqueeze(0)   # -> [1, E]
            squeeze_out = True
        else:
            squeeze_out = False

        B = lam.shape[0]
        # step 1: path_cost = path_to_edges @ lam^T
        # path_to_edges_t: [P, E], lam: [B, E]
        # result: [B, P]
        path_to_edges_t = self.path_to_edges_t.to(lam.device)
        path_cost = torch.matmul(lam, path_to_edges_t.t())  # [B, P]

        # step 2: grouped softmax per commodity
        slices = []
        for start, num_paths in self.comm_slices:
            end = start + num_paths
            if num_paths <= 0:
                continue
            costs = path_cost[:, start:end]
            if num_paths > 1:
                # normalize costs to zero-mean unit-std per commodity per batch
                # so temperature=1.0 always gives meaningful (non-one-hot) splits
                std = costs.std(dim=-1, keepdim=True).clamp(min=1e-6)
                costs = (costs - costs.mean(dim=-1, keepdim=True)) / std
            costs = costs / self.temperature
            slices.append(torch.softmax(-costs, dim=-1))
        split = torch.cat(slices, dim=-1)   # [B, P]

        if squeeze_out:
            split = split.squeeze(0)

        return split

    def forward_flat(self, lam_np: np.ndarray) -> np.ndarray:
        """Numpy version for non-autograd evaluation."""
        lam_t = torch.tensor(lam_np, dtype=torch.float64)
        split_t = self.forward(lam_t)
        return split_t.detach().cpu().numpy()
