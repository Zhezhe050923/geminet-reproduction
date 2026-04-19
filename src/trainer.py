"""
Training and evaluation loop for Geminet.
"""

import torch
import numpy as np
import os

try:
    from tqdm import tqdm
except ImportError:
    tqdm = lambda x, **_: x

from .config import MODEL_DIR


class GeminetTrainer:
    """Trainer for Geminet: handles epoch loops, logging, checkpointing."""

    def __init__(self, model, optimizer, loss_fn, env, evaluator, device, props):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.env = env
        self.evaluator = evaluator
        self.device = device
        self.props = props
        self.model.to(self.device)

    def train(self, train_loader, test_loader=None, start_epoch=1):
        """Run training for self.props.epochs."""
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=3, verbose=True)
        for epoch in range(start_epoch, self.props.epochs + 1):
            self.model.train()
            epoch_losses = []
            epoch_mlus = []
            pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{self.props.epochs} [train]")

            for tm, _ in pbar:
                tm_t = torch.as_tensor(tm.numpy(), dtype=torch.float64, device=self.device)
                demand_t = self._flatten_demand(tm_t)
                self.optimizer.zero_grad()
                split = self.model(demand_t)
                loss, components = self.loss_fn(split, demand_t)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

                with torch.no_grad():
                    mlu = self.evaluator.compute_mlu_torch(split, demand_t).mean()

                epoch_losses.append(components['total'])
                epoch_mlus.append(mlu.item())

                if hasattr(pbar, 'set_postfix'):
                    pbar.set_postfix({
                        'loss': f"{components['total']:.4f}",
                        'mlu': f"{mlu.item():.4f}"
                    })

            avg_loss = np.mean(epoch_losses)
            avg_mlu = np.mean(epoch_mlus)
            first10_mlu = np.mean(epoch_mlus[:10])
            last10_mlu = np.mean(epoch_mlus[-10:])
            print(f"[Train] Epoch {epoch} — loss: {avg_loss:.4f}, MLU: {avg_mlu:.4f} "
                  f"(first10={first10_mlu:.2f}, last10={last10_mlu:.2f}, "
                  f"min={min(epoch_mlus):.2f}, max={max(epoch_mlus):.2f})")

            if test_loader is not None:
                self.evaluate(test_loader)

            scheduler.step(avg_mlu)
            self.save_checkpoint(epoch)

    @torch.no_grad()
    def evaluate(self, data_loader):
        """Evaluate on test/validation data."""
        self.model.eval()
        mlus = []
        for tm, _ in data_loader:   # _ = opt_mlu (unused in current scaffold)
            demand_t = self._flatten_demand(tm)
            split = self.model(demand_t)
            mlu = self.evaluator.compute_mlu_torch(split, demand_t)
            mlus.append(mlu.mean().item())

        avg_mlu = np.mean(mlus)
        print(f"[Eval] MLU: {avg_mlu:.4f}")
        return avg_mlu

    def save_checkpoint(self, epoch):
        """Save model + optimizer + epoch to MODEL_DIR."""
        run_id = getattr(self.props, 'run_id', None) or self.props.opt_name or self.props.topo_name
        path = os.path.join(MODEL_DIR, f"geminet_{run_id}_latest.pt")
        torch.save({
            'epoch': epoch,
            'run_id': run_id,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, path)
        print(f"[Checkpoint] saved to {path} (epoch {epoch})")

    def _flatten_demand(self, tm: torch.Tensor) -> torch.Tensor:
        """Flatten [B, N, N] or [B, K] demand to [B, K]."""
        if tm.dim() == 3:
            mask = torch.ones(self.env.num_nodes, self.env.num_nodes,
                              dtype=torch.bool, device=tm.device)
            mask.fill_diagonal_(False)
            return tm.flatten(start_dim=1)[:, mask.flatten()]
        elif tm.dim() == 2 and tm.shape[1] == self.env.num_comm:
            return tm
        else:
            raise ValueError(f"Unexpected TM shape: {tm.shape}")
