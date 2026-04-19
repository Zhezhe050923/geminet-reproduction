"""
Geminet model: dual-variable learned TE.

Architecture (two MLPs, matching the paper):
  MLP1 — initial dual generator:
    Input:  demand scalar (D_st) per commodity, path bottleneck capacity
    Output: path-level "potential load" estimate
    Then:   aggregate potential load per edge -> initial lambda

  MLP2 — iterative dual adjuster (unrolled K times during training):
    Input:  [E_lambda, E_capacity, E_flow, mlu_repeat] per edge
    Output: delta_lambda per edge
    Update: lambda = lambda + delta_lambda

Both MLPs are 3-layer (configurable) MLPs with ReLU activation.
"""

import torch
import torch.nn as nn


class GeminetMLP(nn.Module):
    """Simple MLP used for both MLP1 and MLP2."""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=3):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for i in range(num_layers):
            linear = nn.Linear(prev_dim, hidden_dim)
            # Xavier-like init
            nn.init.xavier_uniform_(linear.weight)
            nn.init.zeros_(linear.bias)
            layers.append(linear)
            layers.append(nn.ReLU())
            prev_dim = hidden_dim
        # final layer: no activation (raw output for lambda delta or potential load)
        final = nn.Linear(prev_dim, output_dim)
        nn.init.xavier_uniform_(final.weight)
        nn.init.zeros_(final.bias)
        layers.append(final)
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class GeminetModel(nn.Module):
    """Full Geminet model.

    Forward (training): given demand tensor [B, K], returns final split ratios.
    Forward (inference): same.
    """

    def __init__(self, env, hidden_dim=128, num_layers=3, num_iter=5, temperature=1.0):
        """
        Args:
            env: GeminetEnv with all topology tensors
            hidden_dim: MLP hidden dimension
            num_layers: MLP depth
            num_iter: number of MLP2 unroll steps
            temperature: Softmin temperature
        """
        super().__init__()
        self.env = env
        self.num_iter = num_iter
        self.temperature = temperature
        self.num_comm = env.num_commodities
        self.num_nodes = env.num_nodes
        self.num_paths = env.num_paths
        self.num_edges = env.num_edges

        # MLP1: per-path features [demand_on_path, bottleneck_capacity] -> scalar path potential
        self.mlp1 = GeminetMLP(2, hidden_dim, 1, num_layers)

        # MLP2: per-edge features -> scalar delta lambda per edge
        # edge feature dim: flow + capacity + lambda + mlu = 4
        self.mlp2 = GeminetMLP(4, hidden_dim, 1, num_layers)

        # register buffers (non-learnable topology constants)
        self.register_buffer('capacity_t', env.capacity_t)
        self.register_buffer('path_to_edges_t', env.path_to_edges_t)
        self.register_buffer('commodity_to_paths_t', env.commodity_to_paths_t)
        self.register_buffer('path_bottleneck_cap_t', env.path_bottleneck_cap_t)

        self._decoder = None   # lazy init after building

    @property
    def decoder(self):
        if self._decoder is None:
            from .decoder import GeminetDecoder
            self._decoder = GeminetDecoder(self.env, temperature=self.temperature)
        return self._decoder

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _init_lambda(self, demand: torch.Tensor) -> torch.Tensor:
        """MLP1 + aggregation: demand -> path potential load -> edge lambda.

        Args:
            demand: commodity demand [B, K] or [K] (non-negative)

        Returns:
            lambda_: edge dual variables [B, E] or [E]
        """
        if demand.dim() == 1:
            demand = demand.unsqueeze(0)   # [1, K]
            squeeze = True
        else:
            squeeze = False

        B, K = demand.shape
        # repeat demand for each path of the commodity
        # commodity_to_paths_t: [K, P], boolean-like
        comm_to_path = self.commodity_to_paths_t   # [K, P]
        # demand[:, k] -> replicated per path k belongs to
        demand_expanded = torch.matmul(demand, comm_to_path)   # [B, P]
        # normalize by number of paths per commodity (avoid bias toward large-commodity paths)
        path_count_per_comm = comm_to_path.sum(dim=0, keepdim=True).clamp(min=1)   # [1, P]
        demand_per_path = demand_expanded / path_count_per_comm   # [B, P]

        # MLP1 input: [demand_per_path, bottleneck_cap] along feature dim
        # normalize so both features are roughly O(1)
        cap_p = self.path_bottleneck_cap_t.unsqueeze(0).expand(B, -1)
        cap_scale = cap_p.mean().clamp(min=1e-6)
        # per-sample normalization: each TM scaled by its own mean so MLP1
        # sees relative demand distribution across paths, not absolute magnitude
        demand_scale = demand_per_path.detach().abs().mean(dim=-1, keepdim=True).clamp(min=1e-6)
        mlp1_input = torch.stack([
            demand_per_path / demand_scale,
            cap_p / cap_scale
        ], dim=-1)   # [B, P, 2]

        B_, P_, F_ = mlp1_input.shape
        mlp1_out = self.mlp1(mlp1_input.reshape(B_ * P_, F_))   # [B*P, 1]
        path_potential = mlp1_out.reshape(B_, P_)               # [B, P]

        # aggregate path potential load to edges，输出是边级别！
        lambda_ = torch.matmul(path_potential, self.path_to_edges_t)  # [B,P]@[P,E]=[B, E]
        # no relu: lambda can be negative (negative = prefer this edge's paths)

        if squeeze:
            lambda_ = lambda_.squeeze(0)
        return lambda_ 

    def _mlp2_step(self, lambda_: torch.Tensor, demand: torch.Tensor) -> torch.Tensor:
        """One MLP2 dual-adjustment step.

        Args:
            lambda_: current edge dual vars [B, E]
            demand: commodity demand [B, K]

        Returns:
            delta_lambda: [B, E]
        """
        # aggregate demand × split -> edge flow estimate
        decoder = self.decoder
        split = decoder.forward(lambda_)               # [B, P]
        # demand [B, K] @ commodity_to_paths [K, P] -> [B, P] traffic per path
        path_traffic = torch.matmul(demand, self.commodity_to_paths_t)   # [B, P]
        # path traffic × split ratio -> effective flow per path
        effective_flow = path_traffic * split                                 # [B, P]
        # edge flow = path_to_edges.T @ effective_flow
        edge_flow = torch.matmul(effective_flow, self.path_to_edges_t)      # [B, E]

        # MLU
        mlu = (edge_flow / (self.capacity_t.unsqueeze(0) + 1e-12)).max(dim=-1)[0]   # [B]
        mlu = mlu.clamp(min=0.0)

        # MLP2 input per edge: [edge_flow, capacity, lambda, mlu]
        # normalize each feature by its own scale to keep inputs O(1)
        B, E = lambda_.shape
        cap = self.capacity_t.unsqueeze(0).expand(B, -1).clamp(min=1e-6)
        mlp2_input = torch.stack([
            edge_flow / cap,                   # utilization ~O(1)
            cap / cap.mean(),                  # relative capacity ~O(1)
            lambda_ / (lambda_.detach().abs().mean().clamp(min=1e-6) + 1e-6),  # normalized lambda
            mlu.unsqueeze(-1).expand(-1, E)    # MLU already O(1)..O(10)
        ], dim=-1)   # [B, E, 4]
        delta_lambda = self.mlp2(mlp2_input.reshape(B * E, 4)).reshape(B, E)
        # clamp delta to prevent lambda from exploding early in training
        delta_lambda = delta_lambda.clamp(-3.0, 3.0)
        return delta_lambda

    # ------------------------------------------------------------------
    # Public forward
    # ------------------------------------------------------------------

    def forward(self, demand: torch.Tensor, return_lambda=False):
        """
        End-to-end forward pass.

        Args:
            demand: traffic demand tensor, shape [B, K] or [K] or [N, N]
                   Will be flattened to [B, K] where K = N*(N-1).
            return_lambda: if True, also return final lambda for analysis

        Returns:
            split_ratios: [B, P]
            (optional) lambda_: [B, E]
        """
        # normalize demand to [B, K]
        demand = self._normalize_demand(demand)   # [B, K]

        # init dual variables
        lambda_ = self._init_lambda(demand)     # [B, E]

        # iterative adjustment (MLP2 unroll)
        for _ in range(self.num_iter):
            delta = self._mlp2_step(lambda_, demand)
            lambda_ = lambda_ + delta

        # decode to split ratios
        split = self.decoder.forward(lambda_)     # [B, P]

        if return_lambda:
            return split, lambda_
        return split

    def _normalize_demand(self, demand):
        """Convert various demand input shapes to [B, K] commodity-flat."""
        def _mask(dev):
            m = torch.ones(self.num_nodes, self.num_nodes, dtype=torch.bool, device=dev)
            m.fill_diagonal_(False)
            return m

        if demand.dim() == 3:
            # [B, N, N]
            m = _mask(demand.device)
            return demand.flatten(start_dim=1)[:, m.flatten()]   # [B, K]
        elif demand.dim() == 2:
            if demand.shape[1] == self.num_comm:
                return demand                                      # already [B, K]
            # [B, N*N] with diagonal
            m = _mask(demand.device)
            return demand[:, m.flatten()]                          # [B, K]
        elif demand.dim() == 1:
            if demand.numel() == self.num_comm:
                return demand.unsqueeze(0)
            m = _mask(demand.device)
            return demand.flatten()[m.flatten()].unsqueeze(0)     # [1, K]
        raise ValueError(
            f"demand shape {demand.shape} incompatible with "
            f"num_nodes={self.num_nodes}, num_comm={self.num_comm}")
