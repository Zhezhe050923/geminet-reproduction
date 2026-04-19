"""
MLU Evaluator for Geminet: computes Maximum Link Utilization from
predicted split ratios and commodity demands.

Can operate in two modes:
  1. Torch autograd mode: for training loss (requires differentiable input)
  2. NumPy/plain mode: for evaluation / comparison against LP oracle

Reuses the MLU aggregation formula from benchmarks/linear/linear_routing.py
but expressed with the same path-edge incidence tensors used in the model.
"""

import numpy as np
import torch


class GeminetEvaluator:
    """Evaluate MLU and other metrics given split ratios and demands.

    Args:
        env: GeminetEnv with topology tensors
    """

    def __init__(self, env):
        self.env = env
        self.path_to_edges = env.path_to_edges_d     # [P, E] numpy
        self.capacity = np.array(env.capacity)        # [E]
        self.num_nodes = env.num_nodes
        self.num_comm = env.num_commodities
        self.num_edges = env.num_edges

    def compute_mlu(self, split_ratios: np.ndarray, demand: np.ndarray) -> float:
        """
        Compute MLU given split ratios and demand.

        Args:
            split_ratios: shape [P] or [B, P]
            demand: shape [K] or [N, N] or [B, K]

        Returns:
            mlu: scalar float
        """
        split_ratios = np.asarray(split_ratios)
        demand = np.asarray(demand)

        # normalize shapes
        if split_ratios.ndim == 1:
            split_ratios = split_ratios[np.newaxis, :]
            single = True
        else:
            single = False

        if demand.ndim == 2 and demand.shape[0] == demand.shape[1] == self.num_nodes:
            # [N, N] -> flatten K
            demand = self._flatten_demand(demand)
            demand = demand[np.newaxis, :] if single else demand

        if demand.ndim == 1:
            demand = demand[np.newaxis, :]

        # flow on paths = demand @ commodity_to_paths (need that matrix)
        comm_to_path = self._get_commodity_to_paths()
        path_traffic = demand @ comm_to_path          # [B, P]
        effective_flow = path_traffic * split_ratios  # [B, P]
        edge_flow = effective_flow @ self.path_to_edges   # [B, E]
        congestion = edge_flow / (self.capacity[np.newaxis, :] + 1e-12)
        mlu = congestion.max(axis=-1)                  # [B]

        return float(mlu[0] if single else mlu.mean())

    def compute_mlu_torch(self, split_ratios: torch.Tensor,
                          demand: torch.Tensor) -> torch.Tensor:
        """Autograd-capable MLU for use in training loss."""
        comm_to_path = self.env.commodity_to_paths_t.to(demand.device)
        path_to_edges_t = self.env.path_to_edges_t.to(demand.device)
        capacity_t = self.env.capacity_t.to(demand.device)
        path_traffic = torch.matmul(demand, comm_to_path)
        effective_flow = path_traffic * split_ratios
        edge_flow = torch.matmul(effective_flow, path_to_edges_t)
        congestion = edge_flow / (capacity_t.unsqueeze(0) + 1e-12)
        mlu = congestion.max(dim=-1)[0]
        return mlu

    def _flatten_demand(self, demand_nn: np.ndarray) -> np.ndarray:
        """Flatten [N,N] demand to [K] commodity vector (removes diagonal)."""
        mask = np.ones((self.num_nodes, self.num_nodes), dtype=bool)
        np.fill_diagonal(mask, False)
        return demand_nn.flatten()[mask.flatten()]

    def _get_commodity_to_paths(self) -> np.ndarray:
        """Cached commodity-to-path matrix as numpy."""
        if not hasattr(self, '_comm_to_path'):
            self._comm_to_path = self.env.commodity_to_paths.toarray()
        return self._comm_to_path
