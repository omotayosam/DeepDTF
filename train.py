"""
train.py  -  DeepDTF training & evaluation
===========================================
Implements:
  • Trainer class  (train / validate / test loops)
  • EarlyStopping  (patience-based)
  • Evaluator      (RMSE, PCC, AUROC, AUPRC, Accuracy)
  • train_deepdtf  (high-level entry-point)
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from model import DeepDTF, DeepDTFLoss


# -------------------------------
# CONFIGURATION
# -------------------------------

@dataclass
class TrainConfig:
    # Optimiser
    lr:             float = 1e-4
    weight_decay:   float = 1e-4      # λ in Eq. (13): L2 regularisation
    # Loss weights
    alpha:          float = 1.0       # weight for regression loss
    beta:           float = 1.0       # weight for focal loss
    gamma:          float = 2.0       # focal loss γ
    # Schedule
    epochs:         int   = 100
    warmup_epochs:  int   = 5
    # Early stopping
    patience:       int   = 15
    min_delta:      float = 1e-4
    # Misc
    device:         str   = "cuda" if torch.cuda.is_available() else "cpu"
    grad_clip:      float = 1.0
    log_every:      int   = 10        # batches
    checkpoint_path:str   = "best_model.pt"


# -------------------------------
# EARLY STOPPING
# -------------------------------

class EarlyStopping:
    def __init__(self, patience: int = 15, min_delta: float = 1e-4):
        self.patience  = patience
        self.min_delta = min_delta
        self.best      = float("inf")
        self.counter   = 0
        self.triggered = False

    def step(self, val_loss: float) -> bool:
        """Returns True if training should stop."""
        if val_loss < self.best - self.min_delta:
            self.best    = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.triggered = True
        return self.triggered


# -------------------------------
# EVALUATOR
# -------------------------------

class Evaluator:
    """
    Computes evaluation metrics on collected predictions.
    Mirrors typical drug response benchmarks.
    """

    @staticmethod
    def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

    @staticmethod
    def pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        if np.std(y_true) < 1e-9 or np.std(y_pred) < 1e-9:
            return 0.0
        return float(np.corrcoef(y_true, y_pred)[0, 1])

    @staticmethod
    def accuracy(t_true: np.ndarray, p_pred: np.ndarray,
                 threshold: float = 0.5) -> float:
        t_pred = (p_pred >= threshold).astype(int)
        return float(np.mean(t_true == t_pred))

    @staticmethod
    def auroc(t_true: np.ndarray, p_pred: np.ndarray) -> float:
        try:
            from sklearn.metrics import roc_auc_score
            return float(roc_auc_score(t_true, p_pred))
        except Exception:
            return float("nan")

    @staticmethod
    def auprc(t_true: np.ndarray, p_pred: np.ndarray) -> float:
        try:
            from sklearn.metrics import average_precision_score
            return float(average_precision_score(t_true, p_pred))
        except Exception:
            return float("nan")

    @classmethod
    def evaluate(
        cls,
        y_true:  np.ndarray,
        y_pred:  np.ndarray,
        t_true:  np.ndarray,
        p_pred:  np.ndarray,
    ) -> dict:
        return {
            "RMSE":     cls.rmse(y_true, y_pred),
            "PCC":      cls.pearson(y_true, y_pred),
            "Accuracy": cls.accuracy(t_true, p_pred),
            "AUROC":    cls.auroc(t_true, p_pred),
            "AUPRC":    cls.auprc(t_true, p_pred),
        }


# -------------------------------
# TRAINER
# -------------------------------

class Trainer:
    """
    Encapsulates the full training / validation / test workflow for DeepDTF.

    Example
    -------
    >>> model   = DeepDTF()
    >>> trainer = Trainer(model, cfg)
    >>> trainer.fit(train_loader, val_loader)
    >>> metrics = trainer.test(test_loader)
    """

    def __init__(
        self,
        model:  DeepDTF,
        cfg:    TrainConfig = TrainConfig(),
    ):
        self.model  = model.to(cfg.device)
        self.cfg    = cfg
        self.device = torch.device(cfg.device)

        self.criterion = DeepDTFLoss(
            alpha=cfg.alpha, beta=cfg.beta, gamma=cfg.gamma
        )

        self.optimizer = AdamW(
            model.parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )

        self.early_stopping = EarlyStopping(cfg.patience, cfg.min_delta)
        self._best_state: Optional[dict] = None
        self.history: dict[str, list] = {
            "train_loss": [], "val_loss": [],
            "train_rmse": [], "val_rmse": [],
        }

    # ----------------------------------------------------------
    def _to_device(self, omics, drug_batch, ic50, label):
        omics      = omics.to(self.device)
        drug_batch = drug_batch.to(self.device)
        ic50       = ic50.to(self.device)
        label      = label.to(self.device)
        return omics, drug_batch, ic50, label

    # ----------------------------------------------------------
    def _train_epoch(self, loader: DataLoader, scheduler) -> tuple[float, float]:
        self.model.train()
        total_loss, total_mse, n_batches = 0.0, 0.0, 0

        for batch_idx, (omics, drug_batch, ic50, label) in enumerate(loader):
            omics, drug_batch, ic50, label = self._to_device(
                omics, drug_batch, ic50, label
            )
            self.optimizer.zero_grad()
            y_hat, p_hat = self.model(omics, drug_batch)
            loss, l_reg, l_fl = self.criterion(y_hat, ic50, p_hat, label)
            loss.backward()

            if self.cfg.grad_clip > 0:
                nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.cfg.grad_clip
                )
            self.optimizer.step()

            total_loss += loss.item()
            total_mse  += l_reg.item()
            n_batches  += 1

            if batch_idx % self.cfg.log_every == 0:
                print(
                    f"  batch {batch_idx:4d}/{len(loader)}  "
                    f"loss={loss.item():.4f}  "
                    f"L_reg={l_reg.item():.4f}  "
                    f"L_FL={l_fl.item():.4f}"
                )

        scheduler.step()
        return total_loss / n_batches, math.sqrt(total_mse / n_batches)

    # ----------------------------------------------------------
    @torch.no_grad()
    def _eval_epoch(self, loader: DataLoader) -> tuple[float, float, dict]:
        self.model.eval()
        total_loss, n_batches = 0.0, 0

        all_y_true, all_y_pred = [], []
        all_t_true, all_p_pred = [], []

        for omics, drug_batch, ic50, label in loader:
            omics, drug_batch, ic50, label = self._to_device(
                omics, drug_batch, ic50, label
            )
            y_hat, p_hat = self.model(omics, drug_batch)
            loss, _, _   = self.criterion(y_hat, ic50, p_hat, label)

            total_loss   += loss.item()
            n_batches    += 1

            all_y_true.append(ic50.cpu().numpy())
            all_y_pred.append(y_hat.cpu().numpy())
            all_t_true.append(label.cpu().numpy())
            all_p_pred.append(p_hat.cpu().numpy())

        avg_loss = total_loss / n_batches
        metrics  = Evaluator.evaluate(
            np.concatenate(all_y_true),
            np.concatenate(all_y_pred),
            np.concatenate(all_t_true),
            np.concatenate(all_p_pred),
        )
        return avg_loss, metrics["RMSE"], metrics

    # ----------------------------------------------------------
    def fit(
        self,
        train_loader: DataLoader,
        val_loader:   DataLoader,
    ) -> dict:
        """
        Run the full training loop.  Returns history dict.
        """
        cfg = self.cfg
        scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=cfg.epochs - cfg.warmup_epochs,
            eta_min=cfg.lr * 1e-2,
        )

        print(
            f"\n{'='*60}\n"
            f"DeepDTF Training  |  {self.model.count_parameters():,} params\n"
            f"device={cfg.device}  epochs={cfg.epochs}  lr={cfg.lr}\n"
            f"{'='*60}"
        )

        for epoch in range(1, cfg.epochs + 1):
            t0 = time.time()

            # Linear warmup
            if epoch <= cfg.warmup_epochs:
                for g in self.optimizer.param_groups:
                    g["lr"] = cfg.lr * epoch / cfg.warmup_epochs

            train_loss, train_rmse = self._train_epoch(train_loader, scheduler)
            val_loss, val_rmse, val_metrics = self._eval_epoch(val_loader)

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["train_rmse"].append(train_rmse)
            self.history["val_rmse"].append(val_rmse)

            elapsed = time.time() - t0
            print(
                f"Epoch {epoch:3d}/{cfg.epochs}  "
                f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
                f"val_RMSE={val_rmse:.4f}  val_AUROC={val_metrics['AUROC']:.4f}  "
                f"({elapsed:.1f}s)"
            )

            # Checkpoint best model
            if val_loss <= min(self.history["val_loss"]):
                self._best_state = {k: v.cpu().clone()
                                    for k, v in self.model.state_dict().items()}
                torch.save(self._best_state, cfg.checkpoint_path)
                print(f"  ✓ Saved best model → {cfg.checkpoint_path}")

            if self.early_stopping.step(val_loss):
                print(f"\nEarly stopping at epoch {epoch}.")
                break

        # Restore best weights
        if self._best_state:
            self.model.load_state_dict(self._best_state)
            print("Restored best model weights.")

        return self.history

    # ----------------------------------------------------------
    def test(self, test_loader: DataLoader) -> dict:
        """Evaluate on held-out test set; returns metrics dict."""
        _, _, metrics = self._eval_epoch(test_loader)
        print("\nTest-set results:")
        for k, v in metrics.items():
            print(f"  {k:10s}: {v:.4f}")
        return metrics

    # ----------------------------------------------------------
    def load_checkpoint(self, path: str):
        """Load model weights from a checkpoint file."""
        state = torch.load(path, map_location=self.device)
        self.model.load_state_dict(state)
        print(f"Loaded checkpoint from {path}")


# -------------------------------
# HIGH-LEVEL ENTRY-POINT
# -------------------------------

def train_deepdtf(
    train_loader: DataLoader,
    val_loader:   DataLoader,
    test_loader:  Optional[DataLoader] = None,
    model_kwargs: dict = {},
    train_cfg:    TrainConfig = TrainConfig(),
) -> tuple[DeepDTF, dict, dict | None]:
    """
    Build, train and optionally test a DeepDTF model.

    Parameters
    ----------
    train_loader  : DataLoader from build_dataloader(train_records)
    val_loader    : DataLoader from build_dataloader(val_records, shuffle=False)
    test_loader   : optional held-out test DataLoader
    model_kwargs  : keyword args forwarded to DeepDTF.__init__
    train_cfg     : TrainConfig dataclass

    Returns
    -------
    model   : trained DeepDTF (weights restored to best val loss)
    history : loss / RMSE curves
    metrics : test-set metrics dict (None if test_loader is None)
    """
    model   = DeepDTF(**model_kwargs)
    trainer = Trainer(model, train_cfg)
    history = trainer.fit(train_loader, val_loader)
    test_metrics = trainer.test(test_loader) if test_loader else None
    return model, history, test_metrics