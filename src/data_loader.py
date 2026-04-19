"""
Data loader for Geminet: reads .hist traffic matrices and .opt optimal MLU.

Reuses the history-parsing logic from figret/src/figret_simulator.py,
with the following Geminet-specific conventions:
  - TM shape: [N, N], diagonal kept (will be masked at decode time)
  - Returns (tm_flat, opt_mlu) tuples
  - Optionally subsamples TMs for memory-efficient training
"""

import os
import numpy as np
from glob import glob
from .config import DATA_DIR
from .utils import normalize_size


def get_dir(topo_name, is_test):
    """Return train/ or test/ data directory for the given topology."""
    postfix = "test" if is_test else "train"
    return os.path.join(DATA_DIR, topo_name, postfix)


def get_hist_files(folder):
    """Return sorted list of .hist files in folder."""
    return sorted(glob(os.path.join(folder, "*.hist")))


class GeminetDataLoader:
    def __init__(self, props, num_nodes, mode='train', subsample_ratio=1.0):
        """
        Args:
            props: parsed CLI arguments
            num_nodes: number of topology nodes
            mode: 'train' or 'test'
            subsample_ratio: fraction of loaded TMs to keep (1.0 = keep all)
        """
        self.props = props
        self.mode = mode
        self.num_nodes = num_nodes
        self.subsample_ratio = subsample_ratio
        self.demand_scale = getattr(props, 'demand_scale', 1.0)

        folder = get_dir(props.topo_name, is_test=(mode == 'test'))
        hist_files = get_hist_files(folder)
        if not hist_files:
            raise FileNotFoundError(
                f"No .hist files found in {folder}; check --topo_name")

        self.tms = []
        self.opt_mlus = []

        for hf in hist_files:
            self._load_file(hf)

    def _load_file(self, hist_file):
        """Load TMs and opt MLU from one .hist file + corresponding .opt."""
        opt_file = hist_file.replace('.hist', '.opt')
        with open(hist_file, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                vals = [float(x) for x in line.split() if x]
                tm = np.array(vals, dtype=np.float64)
                # reshape to [N, N] if flat
                if tm.size == self.num_nodes * self.num_nodes:
                    tm = tm.reshape(self.num_nodes, self.num_nodes)
                elif tm.size == self.num_nodes * (self.num_nodes - 1):
                    # already flattened without diagonal (FIGRET convention)
                    mask = np.ones((self.num_nodes, self.num_nodes), dtype=bool)
                    np.fill_diagonal(mask, 0)
                    full_tm = np.zeros((self.num_nodes, self.num_nodes), dtype=np.float64)
                    full_tm.ravel()[mask.ravel()] = tm
                    tm = full_tm
                tm = normalize_size(tm)
                if tm.max() > 100.0:   # filter corrupt TMs (e.g. #2187, demand_max=58771 Gbps)
                    continue
                if self.demand_scale != 1.0:
                    tm = tm * self.demand_scale
                self.tms.append(tm)

        # Load opt MLU
        if os.path.exists(opt_file):
            with open(opt_file, 'r') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        self.opt_mlus.append(float(line))
                    except ValueError:
                        pass

        # Subsample
        if self.subsample_ratio < 1.0 and self.subsample_ratio > 0:
            n_keep = max(1, int(len(self.tms) * self.subsample_ratio))
            indices = np.random.choice(len(self.tms), n_keep, replace=False)
            self.tms = [self.tms[i] for i in sorted(indices)]
            if len(self.opt_mlus) == len(indices):
                self.opt_mlus = [self.opt_mlus[i] for i in sorted(indices)]

    def __len__(self):
        return len(self.tms)

    def __getitem__(self, idx):
        """Return (tm, opt_mlu) for the given index."""
        tm = self.tms[idx]
        opt_mlu = self.opt_mlus[idx] if idx < len(self.opt_mlus) else 0.0
        return tm, opt_mlu
