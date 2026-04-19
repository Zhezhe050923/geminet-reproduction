"""Zero-shot cross-topology transfer evaluation for Geminet.

Loads MLP weights trained on GEANT, injects them into a model
initialized with Facebook_pod_a topology, and evaluates performance.
"""
import sys, os, torch, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geminet_helper import parse_args
from src.geminet_env import GeminetEnv
from src.model import GeminetModel
from src.data_loader import GeminetDataLoader
from src.evaluator import GeminetEvaluator

CKPT = 'Model/geminet_scale02_long_latest.pt'
DEMAND_SCALE = 0.2

# ── Source topology (where the model was trained) ──────────────────────────
src_props = parse_args(['--topo_name', 'GEANT', '--demand_scale', str(DEMAND_SCALE)])

# ── Target topology (where we want to transfer) ────────────────────────────
tgt_props = parse_args(['--topo_name', 'Facebook_pod_a', '--demand_scale', str(DEMAND_SCALE)])
tgt_env   = GeminetEnv(tgt_props)
device    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ── Build target model (buffers are Facebook_pod_a's topology) ─────────────
model = GeminetModel(tgt_env, hidden_dim=128, num_layers=3, num_iter=10).double().to(device)

# ── Load checkpoint and filter: keep only MLP weights, drop topology buffers ─
ckpt = torch.load(CKPT, map_location=device)
pretrained = ckpt['model_state_dict']
model_dict = model.state_dict()

# Only transfer keys that exist in both dicts AND belong to mlp1/mlp2
transferred = {k: v for k, v in pretrained.items()
               if k in model_dict and ('mlp1' in k or 'mlp2' in k)}
skipped = [k for k in pretrained if k not in transferred]

model_dict.update(transferred)
model.load_state_dict(model_dict)
model.eval()

print(f"\n{'='*60}")
print(f"Transfer: GEANT -> Facebook_pod_a  (demand_scale={DEMAND_SCALE})")
print(f"Transferred {len(transferred)} param tensors (MLP weights)")
print(f"Skipped     {len(skipped)} tensors (topology buffers): {skipped}")
print(f"{'='*60}\n")

# ── Evaluate ───────────────────────────────────────────────────────────────
loader    = GeminetDataLoader(tgt_props, tgt_env.num_nodes, mode='train')
evaluator = GeminetEvaluator(tgt_env)

geminet_mlus, uniform_mlus, opt_mlus = [], [], []
mask = torch.ones(tgt_env.num_nodes, tgt_env.num_nodes, dtype=torch.bool)
mask.fill_diagonal_(False)

max_eval = min(1000, len(loader))
print(f"Evaluating {max_eval} TMs (sampled from {len(loader)})...")

with torch.no_grad():
    for i in range(max_eval):
        tm, opt_mlu = loader[i]
        tm_t   = torch.tensor(tm, dtype=torch.float64, device=device)
        demand = tm_t.flatten()[mask.flatten()].unsqueeze(0)

        split  = model(demand)
        geminet_mlus.append(evaluator.compute_mlu_torch(split, demand).item())

        uniform_split = torch.zeros_like(split)
        for start, num_paths in tgt_env.comm_slices:
            if num_paths > 0:
                uniform_split[:, start:start+num_paths] = 1.0 / num_paths
        uniform_mlus.append(evaluator.compute_mlu_torch(uniform_split, demand).item())

        opt_mlus.append(opt_mlu * DEMAND_SCALE)

        if (i+1) % 100 == 0:
            print(f"  {i+1}/{len(loader)} done")

print(f"\n{'='*60}")
print(f"Zero-shot Transfer Results: GEANT -> Facebook_pod_a")
print(f"{'='*60}")
print(f"Uniform:  avg={np.mean(uniform_mlus):.3f}, p50={np.percentile(uniform_mlus,50):.3f}, p90={np.percentile(uniform_mlus,90):.3f}, max={np.max(uniform_mlus):.3f}")
print(f"Geminet:  avg={np.mean(geminet_mlus):.3f}, p50={np.percentile(geminet_mlus,50):.3f}, p90={np.percentile(geminet_mlus,90):.3f}, max={np.max(geminet_mlus):.3f}")
print(f"Optimal:  avg={np.mean(opt_mlus):.3f}, p50={np.percentile(opt_mlus,50):.3f}, p90={np.percentile(opt_mlus,90):.3f}, max={np.max(opt_mlus):.3f}")
print(f"\n{'='*60}")
print(f"Geminet improvement over uniform: {(1 - np.mean(geminet_mlus)/np.mean(uniform_mlus))*100:.1f}%")
print(f"Gap to optimal: {(np.mean(geminet_mlus)/np.mean(opt_mlus) - 1)*100:.1f}%")
print(f"{'='*60}")
