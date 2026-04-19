"""
Geminet: topology-agnostic learned traffic engineering via dual-variable MLPs.

Paper: Geminet — dual-variable (lambda) based learned TE that reconstructs
       path split ratios via grouped Softmin over edge-level dual variables.
       [link to paper once available]

Directory layout (mirrors FIGRET):
  Geminet/
    geminet.py              — main train/test entrypoint
    geminet_helper.py       — CLI argument definitions
    src/
      config.py             — DATA_DIR / MODEL_DIR / RESULT_DIR
      utils.py              — seed, device, normalization helpers
      geminet_env.py        — topology, candidate-path, incidence matrices
      data_loader.py        — .hist / .opt traffic loading
      model.py              — MLP1 (init lambda) + MLP2 (lambda update)
      decoder.py            — grouped Softmin: lambda -> path split ratios
      loss.py               — imitation + optional congestion-aware loss
      evaluator.py         — MLU evaluation via path-edge flow aggregation
      trainer.py            — training / evaluation loop
"""

import os

# Point to the same Data folder used by FIGRET (shared dataset).
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Data')
RESULT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Result')
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Model')

os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
