"""
Script B: Generate ASN traffic matrices via Gravity Model.

Outputs:
  asn/train/1.hist, asn/train/1.opt
  asn/test/1.hist,  asn/test/1.opt

.hist format: one row per TM, N*(N-1) floats space-separated (no diagonal)
.opt format:  one float per row = placeholder 0.0 (no LP oracle needed)

Gravity model:
  D_st = w_s * w_t / sum(w)   (base)
  snapshot = base * scale_factor + gaussian_noise
  scale_factor drawn from LogNormal to mimic heavy-tail traffic bursts
"""

import os
import numpy as np

OUT_DIR = os.path.join(os.path.dirname(__file__), "asn")
N = 19                   # nodes
N_TRAIN = 1500           # training snapshots
N_TEST = 500             # test snapshots
SEED = 521000
TARGET_MLU_MEAN = 0.6    # normalize so average initial MLU ~ 0.6


def gravity_base(rng, N):
    """Sample node weights and compute base TM via gravity model."""
    w = rng.lognormal(mean=0.0, sigma=1.0, size=N)
    w = w / w.sum()
    base = np.outer(w, w)         # D_st = w_s * w_t
    np.fill_diagonal(base, 0.0)
    return base


def generate_snapshots(rng, base, n_snapshots):
    """Add log-normal scale + Gaussian noise per snapshot."""
    tms = []
    for _ in range(n_snapshots):
        scale = rng.lognormal(mean=0.0, sigma=0.3)
        noise = rng.normal(loc=0.0, scale=0.05 * base.mean(), size=base.shape)
        tm = base * scale + noise
        tm = np.clip(tm, 0.0, None)
        np.fill_diagonal(tm, 0.0)
        tms.append(tm)
    return tms


def normalize_tms(tms, N, target_load=0.6):
    """Scale TMs so mean max-node-utilization ~ target_load.

    Edge capacity in asn.json = 100000 * (deg_u + deg_v) / 2.
    Full mesh: deg = N-1 = 18, so cap = 100000 * 18 = 1_800_000 per edge.
    Each node has (N-1)=18 outgoing edges absorbing its total outflow.
    Proxy MLU = max_node( outflow / (cap * 18) ).
    """
    cap_per_node = 600000.0 * (N - 1)   # cap_per_edge * num_edges_per_node

    def proxy_mlu(tm):
        node_out = tm.sum(axis=1)
        return (node_out / cap_per_node).max()

    mlus = [proxy_mlu(tm) for tm in tms]
    mean_mlu = np.mean(mlus)
    scale = target_load / (mean_mlu + 1e-12)
    return [tm * scale for tm in tms]


def tm_to_flat(tm, N):
    """Flatten [N,N] TM to [N*(N-1)] by removing diagonal."""
    mask = np.ones((N, N), dtype=bool)
    np.fill_diagonal(mask, False)
    return tm.flatten()[mask.flatten()]


def save_split(tms, out_dir, filename_base="1"):
    os.makedirs(out_dir, exist_ok=True)
    hist_path = os.path.join(out_dir, f"{filename_base}.hist")
    opt_path = os.path.join(out_dir, f"{filename_base}.opt")

    with open(hist_path, "w") as fh, open(opt_path, "w") as fo:
        for tm in tms:
            flat = tm_to_flat(tm, N)
            fh.write(" ".join(f"{v:.4f}" for v in flat) + "\n")
            fo.write("0.0\n")   # placeholder, no LP oracle

    print(f"  Saved {hist_path}  ({len(tms)} rows)")
    print(f"  Saved {opt_path}")


def main():
    rng = np.random.default_rng(SEED)

    print("Generating base gravity TM...")
    base = gravity_base(rng, N)

    print(f"Generating {N_TRAIN} train + {N_TEST} test snapshots...")
    all_tms = generate_snapshots(rng, base, N_TRAIN + N_TEST)
    all_tms = normalize_tms(all_tms, N, target_load=TARGET_MLU_MEAN)

    train_tms = all_tms[:N_TRAIN]
    test_tms = all_tms[N_TRAIN:]

    print("Saving train split...")
    save_split(train_tms, os.path.join(OUT_DIR, "train"))

    print("Saving test split...")
    save_split(test_tms, os.path.join(OUT_DIR, "test"))

    print("Script B done.")
    print(f"  Train: {len(train_tms)} TMs, Test: {len(test_tms)} TMs")
    print(f"  Each TM: {N*(N-1)} values (no diagonal)")


if __name__ == "__main__":
    main()
