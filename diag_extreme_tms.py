"""Find which TMs produce extreme MLU — batched version for speed."""
import sys, os, torch, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geminet_helper import parse_args
from src.geminet_env import GeminetEnv
from src.model import GeminetModel
from src.data_loader import GeminetDataLoader
from src.evaluator import GeminetEvaluator

props = parse_args(['--topo_name', 'GEANT', '--mode', 'train'])
env = GeminetEnv(props)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = GeminetModel(env, hidden_dim=128, num_layers=3, num_iter=5).double().to(device)
model.eval()

loader = GeminetDataLoader(props, env.num_nodes, mode='train')
evaluator = GeminetEvaluator(env)

# build full demand tensor [N_total, K] and opt_mlu list up front
mask = torch.ones(env.num_nodes, env.num_nodes, dtype=torch.bool)
mask.fill_diagonal_(False)

print(f"Loading {len(loader)} TMs...")
all_demands = []
all_opts = []
for i in range(len(loader)):
    tm, opt_mlu = loader[i]
    tm_t = torch.tensor(tm, dtype=torch.float64)
    demand_k = tm_t.flatten()[mask.flatten()]
    all_demands.append(demand_k)
    all_opts.append(opt_mlu)

demands_t = torch.stack(all_demands).to(device)   # [N, K]
opts_arr = np.array(all_opts)

# batched forward
BATCH = 256
all_mlus = []
with torch.no_grad():
    for start in range(0, len(demands_t), BATCH):
        batch = demands_t[start:start+BATCH]
        split = model(batch)
        mlu = evaluator.compute_mlu_torch(split, batch).cpu().numpy()
        all_mlus.append(mlu)
        print(f"  {start+len(batch)}/{len(demands_t)} done, batch mlu max={mlu.max():.1f}")

mlus_arr = np.concatenate(all_mlus)
demand_maxes = demands_t.cpu().numpy().max(axis=1)

order = np.argsort(-mlus_arr)
print(f"\nTotal TMs: {len(loader)}")
print(f"MLU > 100: {(mlus_arr>100).sum()} ({(mlus_arr>100).mean()*100:.1f}%)")
print(f"MLU > 50:  {(mlus_arr>50).sum()}")
print(f"MLU > 10:  {(mlus_arr>10).sum()}")
print(f"\nTop 20 worst TMs:")
print(f"{'idx':>6}  {'mlu':>10}  {'opt_mlu':>8}  {'demand_max':>12}")
for idx in order[:20]:
    print(f"{idx:>6}  {mlus_arr[idx]:>10.2f}  {opts_arr[idx]:>8.3f}  {demand_maxes[idx]:>12.4f}")

print(f"\nMLU distribution: p50={np.percentile(mlus_arr,50):.2f}, "
      f"p90={np.percentile(mlus_arr,90):.2f}, "
      f"p99={np.percentile(mlus_arr,99):.2f}, "
      f"max={mlus_arr.max():.2f}")

extreme_mask = mlus_arr > 100
normal_mask = ~extreme_mask
if extreme_mask.any():
    print(f"\nExtreme TMs (mlu>100): demand_max [{demand_maxes[extreme_mask].min():.4f}, {demand_maxes[extreme_mask].max():.4f}], mean={demand_maxes[extreme_mask].mean():.4f}")
print(f"Normal  TMs (mlu<=100): demand_max [{demand_maxes[normal_mask].min():.4f}, {demand_maxes[normal_mask].max():.4f}], mean={demand_maxes[normal_mask].mean():.4f}")
