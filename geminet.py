"""
Geminet: topology-agnostic learned traffic engineering via dual variables.

Main entry point. Run:
  python geminet.py --topo_name Facebook_tor_a --mode train --epochs 10
  python geminet.py --topo_name Facebook_tor_a --mode test
"""

import sys
import os
import torch
import numpy as np
from datetime import datetime
from torch.utils.data import DataLoader

# add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from geminet_helper import parse_args
from src.config import MODEL_DIR
from src.geminet_env import GeminetEnv
from src.data_loader import GeminetDataLoader
from src.model import GeminetModel
from src.loss import GeminetLoss
from src.evaluator import GeminetEvaluator
from src.trainer import GeminetTrainer
from src.utils import set_seed, get_device


def build_dataset(props, num_nodes, mode='train'):
    """Build a DataLoader from GeminetDataLoader."""
    loader = GeminetDataLoader(
        props, num_nodes,
        mode=mode,
        subsample_ratio=props.sub_tm_ratio if mode == 'train' else 1.0
    )

    class SimpleDataset(torch.utils.data.Dataset):
        def __init__(self, inner):
            self.inner = inner

        def __len__(self):
            return len(self.inner)

        def __getitem__(self, idx):
            return self.inner[idx]

    return DataLoader(
        SimpleDataset(loader),
        batch_size=props.batch_size,
        shuffle=(mode == 'train'),
        num_workers=0,
        drop_last=(mode == 'train')
    )


def benchmark(props):
    set_seed(props.seed)
    device = get_device()
    print(f"[Geminet] device={device}, topo={props.topo_name}, mode={props.mode}")

    # 1. Environment (topology, paths, incidence matrices)
    env = GeminetEnv(props)
    print(f"[Env] nodes={env.num_nodes}, edges={env.num_edges}, "
          f"paths={env.num_paths}, commodities={env.num_commodities}")

    # 2. Data
    train_ds = build_dataset(props, env.num_nodes, 'train')
    test_ds = build_dataset(props, env.num_nodes, 'test') if props.mode == 'test' else None
    print(f"[Data] train_batches={len(train_ds)}, test_batches={len(test_ds) if test_ds else 0}")

    # 3. Model
    model = GeminetModel(
        env,
        hidden_dim=props.hidden_dim,
        num_layers=props.num_layer,
        num_iter=props.num_iter,
        temperature=props.temperature
    ).double()
    print(f"[Model] hidden={props.hidden_dim}, layers={props.num_layer}, iter={props.num_iter}")

    if props.mode == 'test':
        tag = props.opt_name or props.topo_name
        ckpt = os.path.join(MODEL_DIR, f"geminet_{tag}.pt")
        if not os.path.exists(ckpt):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt}  "
                                    "(run --mode train first)")
        ckpt_data = torch.load(ckpt, map_location=device)
        if isinstance(ckpt_data, dict) and 'model_state_dict' in ckpt_data:
            model.load_state_dict(ckpt_data['model_state_dict'])
        else:
            model.load_state_dict(ckpt_data)
        print(f"[Model] loaded checkpoint from {ckpt}")

    # 4. Loss & evaluator
    loss_fn = GeminetLoss(env, alpha=props.alpha)
    evaluator = GeminetEvaluator(env)

    # 5. Train or test
    optimizer = torch.optim.Adam(model.parameters(), lr=props.lr)

    trainer = GeminetTrainer(model, optimizer, loss_fn, env, evaluator, device, props)

    if props.mode == 'train':
        start_epoch = 1
        if props.resume:
            run_id = props.run_id
            if not run_id:
                raise ValueError("--resume requires --run_id to identify which checkpoint to load")
            ckpt = os.path.join(MODEL_DIR, f"geminet_{run_id}_latest.pt")
            if os.path.exists(ckpt):
                ckpt_data = torch.load(ckpt, map_location=device)
                model.load_state_dict(ckpt_data['model_state_dict'])
                optimizer.load_state_dict(ckpt_data['optimizer_state_dict'])
                start_epoch = ckpt_data['epoch'] + 1
                props.run_id = run_id
                print(f"[Resume] loaded {ckpt}, resuming from epoch {start_epoch}")
            else:
                raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
        else:
            if not props.run_id:
                props.run_id = f"{props.topo_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            print(f"[Train] run_id={props.run_id}")
        trainer.train(train_ds, test_ds, start_epoch=start_epoch)
    elif props.mode == 'test':
        trainer.evaluate(test_ds)

    print("[Geminet] done.")


if __name__ == '__main__':
    props = parse_args(sys.argv[1:])
    benchmark(props)
