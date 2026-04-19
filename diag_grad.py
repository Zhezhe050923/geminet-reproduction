import sys, os, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geminet_helper import parse_args
from src.geminet_env import GeminetEnv
from src.model import GeminetModel
from src.loss import GeminetLoss
from src.data_loader import GeminetDataLoader

props = parse_args(['--topo_name', 'asn', '--mode', 'train', '--alpha', '1.0'])
env = GeminetEnv(props)
model = GeminetModel(env, hidden_dim=128, num_layers=3, num_iter=5).double()
loss_fn = GeminetLoss(env, alpha=1.0)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

loader = GeminetDataLoader(props, env.num_nodes, mode='train')
tm, _ = loader[0]
tm_t = torch.as_tensor(tm, dtype=torch.float64).unsqueeze(0)  # [1, 19, 19]

optimizer.zero_grad()
split = model(tm_t)                          # model内部会normalize
demand_flat = model._normalize_demand(tm_t)  # [1, K] 用于loss
loss, components = loss_fn(split, demand_flat)
print(f"loss={loss.item():.4f}, split.requires_grad={split.requires_grad}")
print(f"loss.requires_grad={loss.requires_grad}")
loss.backward()

# check gradients
mlp1_grad = model.mlp1.net[0].weight.grad
mlp2_grad = model.mlp2.net[0].weight.grad
print(f"MLP1 grad norm: {mlp1_grad.norm().item() if mlp1_grad is not None else 'NONE'}")
print(f"MLP2 grad norm: {mlp2_grad.norm().item() if mlp2_grad is not None else 'NONE'}")

# check split distribution
print(f"split min={split.min().item():.4f}, max={split.max().item():.4f}, mean={split.mean().item():.4f}")
# check if split is uniform (all paths equal for each commodity)
from src.geminet_env import GeminetEnv
for i, (start, k) in enumerate(env.comm_slices[:3]):
    s = split[0, start:start+k]
    print(f"  comm {i}: paths={k}, split={s.detach().tolist()}")
