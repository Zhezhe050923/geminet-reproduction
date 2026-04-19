"""Compare Geminet vs uniform split vs optimal MLU."""
import sys, os, torch, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geminet_helper import parse_args
from src.geminet_env import GeminetEnv
from src.model import GeminetModel
from src.data_loader import GeminetDataLoader
from src.evaluator import GeminetEvaluator

# Parse command line args (or use defaults)
props = parse_args()
env = GeminetEnv(props)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load trained model
model = GeminetModel(env, hidden_dim=128, num_layers=3, num_iter=10).double().to(device)
ckpt = torch.load('Model/geminet_scale02_long_latest.pt', map_location=device)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()

loader = GeminetDataLoader(props, env.num_nodes, mode='train')
evaluator = GeminetEvaluator(env)

geminet_mlus, uniform_mlus, opt_mlus = [], [], []
mask = torch.ones(env.num_nodes, env.num_nodes, dtype=torch.bool)
mask.fill_diagonal_(False)

max_eval = min(1000, len(loader))
print(f"\n{'='*60}")
print(f"Topology: {props.topo_name}, demand_scale: {props.demand_scale}")
print(f"Evaluating {max_eval} TMs (sampled from {len(loader)})...")
print(f"{'='*60}\n")
with torch.no_grad():
    for i in range(max_eval):
        tm, opt_mlu = loader[i]
        tm_t = torch.tensor(tm, dtype=torch.float64, device=device)
        demand = tm_t.flatten()[mask.flatten()].unsqueeze(0)

        # Geminet
        split = model(demand)
        mlu_g = evaluator.compute_mlu_torch(split, demand).item()
        geminet_mlus.append(mlu_g)

        # Uniform split: equal weight per commodity's paths
        uniform_split = torch.zeros_like(split)
        for start, num_paths in env.comm_slices:
            if num_paths > 0:
                uniform_split[:, start:start+num_paths] = 1.0 / num_paths
        mlu_u = evaluator.compute_mlu_torch(uniform_split, demand).item()
        uniform_mlus.append(mlu_u)

        opt_mlus.append(opt_mlu * props.demand_scale)  # scale opt_mlu to match demand_scale

        if (i+1) % 100 == 0:
            print(f"  {i+1}/{len(loader)} done")

print(f"\n{'='*60}")
print(f"Results on {props.topo_name} with demand_scale={props.demand_scale} ({len(loader)} TMs):")
print(f"{'='*60}")
print(f"Uniform:  avg={np.mean(uniform_mlus):.3f}, p50={np.percentile(uniform_mlus,50):.3f}, p90={np.percentile(uniform_mlus,90):.3f}, max={np.max(uniform_mlus):.3f}")
print(f"Geminet:  avg={np.mean(geminet_mlus):.3f}, p50={np.percentile(geminet_mlus,50):.3f}, p90={np.percentile(geminet_mlus,90):.3f}, max={np.max(geminet_mlus):.3f}")
print(f"Optimal:  avg={np.mean(opt_mlus):.3f}, p50={np.percentile(opt_mlus,50):.3f}, p90={np.percentile(opt_mlus,90):.3f}, max={np.max(opt_mlus):.3f}")
print(f"\n{'='*60}")
print(f"Geminet improvement over uniform: {(1 - np.mean(geminet_mlus)/np.mean(uniform_mlus))*100:.1f}%")
print(f"Gap to optimal: {(np.mean(geminet_mlus)/np.mean(opt_mlus) - 1)*100:.1f}%")
print(f"{'='*60}")
