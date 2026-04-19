"""
Loss functions for Geminet training.

Supports two modes:
  1. Imitation (alpha=0): minimize KL divergence between predicted split
     ratios and oracle split ratios from the LP oracle.
  2. Congestion-aware (alpha>0): combine imitation with differentiable MLU
     (same flow-aggregation approach used in the evaluator).

The paper loss is:
  L = L_imitation + alpha * L_congestion

where L_congestion = max(congestion_on_edges) = max(edge_flow / capacity).
"""

import torch
import torch.nn.functional as F


class GeminetLoss:
    """Compute Geminet training loss.

    Args:
        env: GeminetEnv with path_to_edges_t, commodity_to_paths_t, capacity_t
        alpha: congestion penalty weight (0 = imitation only)
    """

    def __init__(self, env, alpha=0.0):
        self.env = env
        self.alpha = alpha
        self.path_to_edges_t = env.path_to_edges_t
        self.commodity_to_paths_t = env.commodity_to_paths_t
        self.capacity_t = env.capacity_t

    def __call__(self, pred_split, demand, oracle_split=None):
        """
        Args:
            pred_split: predicted path split ratios [B, P]
            demand: commodity demand [B, K]
            oracle_split: oracle split ratios from LP [B, P], optional

        Returns:
            total_loss (scalar), dict of components for logging
        """
        loss_val = torch.tensor(0.0, dtype=torch.float64, device=pred_split.device)
        components = {}

        # imitation loss
        if oracle_split is not None:
            # KL(pred || oracle) — mimic the oracle's routing decisions
            # avoid log(0) with small epsilon
            eps = 1e-12
            kl = oracle_split.clamp(min=eps) * (
                torch.log(oracle_split.clamp(min=eps)) -
                torch.log(pred_split.clamp(min=eps))
            )
            imitation_loss = kl.sum(dim=-1).mean()
            loss_val = loss_val + imitation_loss
            components['imitation'] = imitation_loss.item()
        else:
            components['imitation'] = 0.0

        # congestion-aware loss
        if self.alpha > 0:
            mlu = self._compute_mlu(pred_split, demand)
            # clamp MLU per sample before averaging: prevents extreme TMs
            # (e.g. mlu=1800) from dominating gradients and blocking convergence
            mlu_clamped = mlu.clamp(max=20.0)
            congestion_loss = mlu_clamped.mean()
            loss_val = loss_val + self.alpha * congestion_loss
            components['congestion'] = mlu.mean().item()   # log raw for visibility
        else:
            components['congestion'] = 0.0

        components['total'] = loss_val.item()
        return loss_val, components

    def _compute_mlu(self, split: torch.Tensor, demand: torch.Tensor) -> torch.Tensor:
        """Compute MLU from split ratios and demand. [B]"""
        # path traffic = demand @ commodity_to_paths

        commodity_to_paths_t = self.commodity_to_paths_t.to(demand.device)

        path_to_edges_t = self.path_to_edges_t.to(demand.device)

        capacity_t = self.capacity_t.to(demand.device)

        # 广播：把SD pair的总流量需求复制到其路径，得到路径总需求
        path_traffic = torch.matmul(demand, commodity_to_paths_t)  # [B,K]@[K,P]=[B, P]
        
        #截流：真实路径流量=路径总需求*分流比
        effective_flow = path_traffic * split                      # [B,P]*[B, P]=[B,P]
        
        #汇聚：把每条路径的真实流量，砸到其经过的真实网线即边上
        edge_flow = torch.matmul(effective_flow, path_to_edges_t) # [B,P]@[P,E]=[B, E]
        
        #算拥塞度
        congestion = edge_flow / (capacity_t.unsqueeze(0) + 1e-12)  # [B, E]/[B,E]=[B,E]
        
        # soft max via log-sum-exp: all near-congested edges get gradient
        # beta=10 closely approximates hard max while staying differentiable
        beta = 10.0
        mlu = (1.0 / beta) * torch.logsumexp(beta * congestion, dim=-1)  # [B]
        return mlu
