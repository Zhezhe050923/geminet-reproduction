"""Quick baseline: what is the raw MLU on GEANT train data (before any model)?"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geminet_helper import parse_args
from src.geminet_env import GeminetEnv
from src.data_loader import GeminetDataLoader
import numpy as np

props = parse_args(['--topo_name', 'GEANT', '--mode', 'train'])
env = GeminetEnv(props)
print(f"GEANT env: nodes={env.num_nodes}, edges={env.num_edges}, paths={env.num_paths}, comms={env.num_commodities}")
print(f"  sparsity = {env.num_edges}/{env.num_nodes*(env.num_nodes-1)} = {env.num_edges/(env.num_nodes*(env.num_nodes-1)):.3f}")

loader = GeminetDataLoader(props, env.num_nodes, mode='train')
print(f"Train TMs: {len(loader)}")

# compute raw MLU using equal split across all paths per commodity
import torch
from src.evaluator import GeminetEvaluator

evaluator = GeminetEvaluator(env)

# uniform split: 1/num_paths_per_comm for each path
comm_to_paths = env.commodity_to_paths_t   # [K, P]
path_counts = comm_to_paths.sum(dim=1, keepdim=True).clamp(min=1)   # [K, 1]
# uniform split for each commodity
# split[p] = 1/count[k] for all paths p of commodity k
uniform_split = (comm_to_paths / path_counts).T.sum(dim=1, keepdim=True)
# actually: split per path = 1/num_paths for that commodity
# easier: build uniform split vector [P]
uniform_split_p = torch.zeros(env.num_paths, dtype=torch.float64)
for k, (start, cnt) in enumerate(env.comm_slices):
    if cnt > 0:
        uniform_split_p[start:start+cnt] = 1.0 / cnt

mlus = []
for i in range(min(100, len(loader))):
    tm, opt_mlu = loader[i]
    demand = torch.tensor(tm, dtype=torch.float64).flatten()
    mask = torch.ones(env.num_nodes, env.num_nodes, dtype=torch.bool)
    mask.fill_diagonal_(False)
    demand_k = demand[mask.flatten()]   # [K]

    split_batch = uniform_split_p.unsqueeze(0)   # [1, P]
    demand_batch = demand_k.unsqueeze(0)          # [1, K]
    mlu = evaluator.compute_mlu_torch(split_batch, demand_batch)
    mlus.append(mlu.item())

    if opt_mlu > 0:
        pass

print(f"Uniform-split MLU on first 100 train TMs: mean={np.mean(mlus):.4f}, max={np.max(mlus):.4f}")

# also check opt MLU
opts = [loader[i][1] for i in range(min(100, len(loader))) if loader[i][1] > 0]
if opts:
    print(f"Optimal MLU (from .opt files): mean={np.mean(opts):.4f}, max={np.max(opts):.4f}")
    print(f"=> Improvement headroom: {(np.mean(mlus) - np.mean(opts))/np.mean(mlus)*100:.1f}%")
