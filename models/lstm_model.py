"""
models/lstm_model.py
---------------------
Bi-directional LSTM classifier that predicts whether the next candle's
close will be higher (1) or lower (0) than the current close.

Architecture
------------
  Input → BiLSTM(128) → Dropout → BiLSTM(64) → Dropout
        → Attention → Linear(32) → ReLU → Linear(1) → Sigmoid

Training target : binary (up/down) per-candle label.
Output          : probability in [0, 1]; >0.5 → bullish, <0.5 → bearish.
"""

import logging
import os
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset

from config.settings import MODEL_SAVE_DIR

# LSTM hyperparams — hardcoded here since training is a separate offline step
LSTM_UNITS       = [128, 64]
DROPOUT_RATE     = 0.2
BATCH_SIZE       = 32
EPOCHS           = 100
LEARNING_RATE    = 0.001
VALIDATION_SPLIT = 0.15

logger = logging.getLogger(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else
                       "mps"  if torch.backends.mps.is_available() else "cpu")
logger.info("Using device: %s", DEVICE)


# ─── Attention module ─────────────────────────────────────────────────────────

class Attention(nn.Module):
    """Scaled dot-product self-attention over the time dimension."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.w = nn.Linear(hidden_size * 2, 1)   # ×2 for bidirectional

    def forward(self, lstm_out: torch.Tensor) -> torch.Tensor:
        # lstm_out: (batch, seq_len, hidden*2)
        scores  = self.w(lstm_out).squeeze(-1)    # (batch, seq_len)
        weights = torch.softmax(scores, dim=-1).unsqueeze(-1)  # (batch, seq_len, 1)
        context = (lstm_out * weights).sum(dim=1) # (batch, hidden*2)
        return context


# ─── Core network ─────────────────────────────────────────────────────────────

class _LSTMNet(nn.Module):

    def __init__(self, input_size: int, units: list, dropout: float):
        super().__init__()
        self.lstm1 = nn.LSTM(
            input_size, units[0],
            batch_first=True, bidirectional=True, dropout=0,
        )
        self.drop1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(
            units[0] * 2, units[1],
            batch_first=True, bidirectional=True, dropout=0,
        )
        self.drop2 = nn.Dropout(dropout)
        self.attention = Attention(units[1])
        self.fc1   = nn.Linear(units[1] * 2, 32)
        self.relu  = nn.ReLU()
        self.fc2   = nn.Linear(32, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm1(x)
        out    = self.drop1(out)
        out, _ = self.lstm2(out)
        out    = self.drop2(out)
        ctx    = self.attention(out)
        out    = self.relu(self.fc1(ctx))
        return self.sigmoid(self.fc2(out)).squeeze(-1)


# ─── Public wrapper ───────────────────────────────────────────────────────────

class LSTMModel:
    """
    High-level wrapper around _LSTMNet providing sklearn-like fit / predict API.
    """

    def __init__(self, input_size: int,
                 units: list = LSTM_UNITS,
                 dropout: float = DROPOUT_RATE,
                 lr: float = LEARNING_RATE):
        self.input_size = input_size
        self.net = _LSTMNet(input_size, units, dropout).to(DEVICE)
        self.optimizer = Adam(self.net.parameters(), lr=lr, weight_decay=1e-5)
        self.scheduler = ReduceLROnPlateau(self.optimizer, patience=5,
                                           factor=0.5)
        self.criterion = nn.BCELoss()
        self._train_losses: list = []
        self._val_losses:   list = []

    # ── Training ──────────────────────────────────────────────────────────────

    def fit(self, X: np.ndarray, y: np.ndarray,
            epochs: int = EPOCHS,
            batch_size: int = BATCH_SIZE,
            val_split: float = VALIDATION_SPLIT,
            early_stop_patience: int = 10) -> None:
        """
        Train the model.

        Parameters
        ----------
        X : (N, seq_len, features) float32
        y : (N,) binary float32
        """
        split = int(len(X) * (1 - val_split))
        X_tr, X_val = X[:split], X[split:]
        y_tr, y_val = y[:split], y[split:]

        train_loader = self._make_loader(X_tr, y_tr, batch_size, shuffle=True)
        val_loader   = self._make_loader(X_val, y_val, batch_size, shuffle=False)

        best_val_loss = float("inf")
        patience_cnt  = 0
        best_state    = None

        for epoch in range(1, epochs + 1):
            train_loss = self._train_epoch(train_loader)
            val_loss   = self._eval_epoch(val_loader)
            self.scheduler.step(val_loss)
            self._train_losses.append(train_loss)
            self._val_losses.append(val_loss)

            if epoch % 10 == 0 or epoch == 1:
                logger.info("Epoch %3d/%d  train_loss=%.4f  val_loss=%.4f",
                            epoch, epochs, train_loss, val_loss)

            # Early stopping
            if val_loss < best_val_loss - 1e-5:
                best_val_loss = val_loss
                patience_cnt  = 0
                best_state = {k: v.cpu().clone()
                              for k, v in self.net.state_dict().items()}
            else:
                patience_cnt += 1
                if patience_cnt >= early_stop_patience:
                    logger.info("Early stopping at epoch %d", epoch)
                    break

        if best_state:
            self.net.load_state_dict(best_state)
        logger.info("Training complete. Best val_loss=%.4f", best_val_loss)

    def _train_epoch(self, loader: DataLoader) -> float:
        self.net.train()
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            self.optimizer.zero_grad()
            pred = self.net(xb)
            loss = self.criterion(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=1.0)
            self.optimizer.step()
            total += loss.item() * len(xb)
        return total / len(loader.dataset)

    def _eval_epoch(self, loader: DataLoader) -> float:
        self.net.eval()
        total = 0.0
        with torch.no_grad():
            for xb, yb in loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                pred   = self.net(xb)
                total += self.criterion(pred, yb).item() * len(xb)
        return total / len(loader.dataset)

    @staticmethod
    def _make_loader(X: np.ndarray, y: np.ndarray,
                     batch_size: int, shuffle: bool) -> DataLoader:
        ds = TensorDataset(
            torch.from_numpy(X).float(),
            torch.from_numpy(y).float(),
        )
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                          pin_memory=(DEVICE.type == "cuda"))

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return probability of upward move for each sample in X."""
        self.net.eval()
        tensor = torch.from_numpy(X).float().to(DEVICE)
        with torch.no_grad():
            probs = self.net(tensor).cpu().numpy()
        return probs

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Return binary predictions (1=up, 0=down)."""
        return (self.predict_proba(X) >= threshold).astype(int)

    def predict_last(self, X: np.ndarray) -> Tuple[int, float]:
        """
        Convenience method: predict the last sample in *X*.

        Returns (direction, confidence) where
            direction  : 1 = bullish, -1 = bearish, 0 = uncertain
            confidence : model probability [0,1]
        """
        prob = float(self.predict_proba(X[-1:][None] if X.ndim == 2
                                        else X[-1:])[0])
        if prob >= 0.5:
            return 1, prob
        else:
            return -1, 1 - prob

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, symbol: str) -> str:
        path = os.path.join(MODEL_SAVE_DIR, f"lstm_{symbol}.pt")
        torch.save({
            "model_state":  self.net.state_dict(),
            "input_size":   self.input_size,
            "train_losses": self._train_losses,
            "val_losses":   self._val_losses,
        }, path)
        logger.info("Model saved → %s", path)
        return path

    @classmethod
    def load(cls, symbol: str, input_size: Optional[int] = None) -> "LSTMModel":
        path = os.path.join(MODEL_SAVE_DIR, f"lstm_{symbol}.pt")
        if not os.path.exists(path):
            raise FileNotFoundError(f"No saved model at {path}")
        ckpt = torch.load(path, map_location=DEVICE)
        size = input_size or ckpt["input_size"]
        obj  = cls(input_size=size)
        obj.net.load_state_dict(ckpt["model_state"])
        obj._train_losses = ckpt.get("train_losses", [])
        obj._val_losses   = ckpt.get("val_losses",   [])
        obj.net.to(DEVICE)
        logger.info("Model loaded ← %s", path)
        return obj

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        """Return accuracy, precision, recall, F1."""
        preds = self.predict(X)
        tp = int(((preds == 1) & (y == 1)).sum())
        tn = int(((preds == 0) & (y == 0)).sum())
        fp = int(((preds == 1) & (y == 0)).sum())
        fn = int(((preds == 0) & (y == 1)).sum())
        acc  = (tp + tn) / len(y)
        prec = tp / (tp + fp + 1e-9)
        rec  = tp / (tp + fn + 1e-9)
        f1   = 2 * prec * rec / (prec + rec + 1e-9)
        return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}
