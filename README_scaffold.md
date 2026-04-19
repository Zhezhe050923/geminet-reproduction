# Geminet Scaffold

Modular reproduction of the Geminet paper (learned TE via dual-variable MLPs).

## Directory layout

```
Geminet/
  geminet.py              — main CLI entrypoint (train / test)
  geminet_helper.py       — argument definitions
  src/
    config.py              — DATA_DIR / MODEL_DIR / RESULT_DIR
    utils.py               — set_seed, get_device, normalize_size
    geminet_env.py         — topology loading, incidence matrices, path slices
    data_loader.py         — .hist / .opt traffic loading
    model.py               — GeminetModel: MLP1 (init lambda) + MLP2 (delta lambda)
    decoder.py             — grouped Softmin: lambda -> path split ratios
    loss.py                — imitation loss + optional congestion-aware loss
    evaluator.py           — MLU evaluation
    trainer.py             — training / evaluation loop
```

## Current scaffold status

- [x] CLI entry + env + data loader + model + decoder + loss + evaluator + trainer
- [ ] Oracle split ratio generation (for imitation loss) — needs Gurobi integration
- [ ] MLP1 bottleneck-capacity input — needs path bottleneck precomputation
- [ ] Optional: sub-traffic-matrix partitioning for memory reduction
- [ ] Optional: link-failure and changing-topology experiments

## Running

```bash
# train
python geminet.py --topo_name Facebook_tor_a --mode train --epochs 10

# test
python geminet.py --topo_name Facebook_tor_a --mode test
```

## Paper-aligned execution flow

1. **demand** [B, K] → **MLP1** → **path potential load** → aggregate to **lambda** [B, E]
2. For K iterations: **MLP2** over [edge_flow, capacity, lambda, mlu] → **delta_lambda**, update **lambda**
3. **decoder**: lambda → path_cost via `path_to_edges @ lambda` → grouped Softmin → **split ratios**
4. **MLU**: `demand @ commodity_to_paths * split @ path_to_edges / capacity`
