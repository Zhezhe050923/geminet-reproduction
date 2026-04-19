"""Diagnose lambda magnitude at initialization."""
import sys, os, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geminet_helper import parse_args
from src.geminet_env import GeminetEnv
from src.model import GeminetModel
from src.data_loader import GeminetDataLoader

props = parse_args(['--topo_name', 'GEANT', '--mode', 'train'])
env = GeminetEnv(props)
model = GeminetModel(env, hidden_dim=128, num_layers=3, num_iter=5).double()

loader = GeminetDataLoader(props, env.num_nodes, mode='train')
tm, _ = loader[0]
tm_t = torch.as_tensor(tm, dtype=torch.float64).unsqueeze(0)
demand = model._normalize_demand(tm_t)  # [1, K]
print(f"demand: min={demand.min():.4f}, max={demand.max():.4f}, mean={demand.mean():.4f}")

# step 1: init lambda via MLP1
lam = model._init_lambda(demand)
print(f"lambda after MLP1: min={lam.min():.4f}, max={lam.max():.4f}, mean={lam.mean():.4f}")

# step 2: path_cost = lam @ path_to_edges.T
path_to_edges_t = env.path_to_edges_t
path_cost = torch.matmul(lam, path_to_edges_t.t())
print(f"path_cost: min={path_cost.min():.4f}, max={path_cost.max():.4f}, mean={path_cost.mean():.4f}")
print(f"  => softmax(-path_cost) will be one-hot if |path_cost| >> 0")

# step 3: after 5 MLP2 steps
for i in range(5):
    delta = model._mlp2_step(lam, demand)
    print(f"  delta[{i}]: min={delta.min():.4f}, max={delta.max():.4f}")
    lam = (lam + delta).relu()
    path_cost2 = torch.matmul(lam, path_to_edges_t.t())
    print(f"  lambda[{i}]: max={lam.max():.4f}, path_cost max={path_cost2.max():.4f}")
