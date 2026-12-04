"""Neural survival model: discrete-time hazards, trained with cross-entropy.

Time is split into yearly bins. For each person the network outputs, per bin k,
    h_k = P(die during year k | alive at start of year k)
Survival follows by chaining:  S(after year k) = (1 - h_0)(1 - h_1)...(1 - h_k).

Loss = cross-entropy of what actually happened, per person:
  - every full year they were observed alive:  -log(1 - h_k)   ("you said I'd survive: good")
  - the year they died (if they died):        -log(h_k)        ("you said I might die: good")
Censored people (still alive at last contact) only contribute the years they were seen alive.
"""

import numpy as np
import pandas as pd
import torch
from torch import nn

from vitacast import config

N_BINS = 21  # yearly bins: 0-1, 1-2, ..., 20-21 years after the exam
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def to_bins(months: pd.Series, died: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Per person: index of the bin where follow-up ended, and whether that bin counts.

    Deaths count in the bin they occurred. A censored person counts as surviving their
    last bin only if they were followed for at least half of it (actuarial convention).
    """
    idx = np.minimum(months.to_numpy() // 12, N_BINS - 1).astype(int)
    survived_last = (~died.to_numpy().astype(bool)) & ((months.to_numpy() % 12) >= 6)
    return idx, survived_last


def cross_entropy(hazard: torch.Tensor, idx: torch.Tensor, event: torch.Tensor,
                  survived_last: torch.Tensor) -> torch.Tensor:
    """Mean negative log-likelihood (= cross-entropy) of the observed outcomes."""
    eps = 1e-7
    k = torch.arange(hazard.shape[1], device=hazard.device)
    alive_years = (k[None, :] < idx[:, None]) | ((k[None, :] == idx[:, None]) & survived_last[:, None])
    died_year = (k[None, :] == idx[:, None]) & event[:, None]
    nll = -(alive_years * torch.log(1 - hazard + eps) + died_year * torch.log(hazard + eps)).sum(1)
    return nll.mean()


class HazardNet(nn.Module):
    def __init__(self, n_inputs: int, hidden: int = 32, n_bins: int = N_BINS):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_inputs, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_bins),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(x))  # hazards in (0, 1)


class NeuralSurvival:
    """Standardises inputs, trains a HazardNet with early stopping, predicts survival curves."""

    def __init__(self, features: list[str], hidden: int = 32, lr: float = 1e-2,
                 max_epochs: int = 3000, patience: int = 100):
        self.features, self.hidden, self.lr = features, hidden, lr
        self.max_epochs, self.patience = max_epochs, patience

    def _tensors(self, df: pd.DataFrame, duration: str, event: str):
        idx, surv_last = to_bins(df[duration], df[event])
        t = lambda a, dt: torch.as_tensor(a, dtype=dt, device=DEVICE)
        return (self._x(df), t(idx, torch.long), t(df[event].to_numpy().astype(bool), torch.bool),
                t(surv_last, torch.bool))

    def _x(self, df: pd.DataFrame) -> torch.Tensor:
        x = (df[self.features].to_numpy(dtype=np.float32) - self.mean) / self.std
        return torch.as_tensor(x, dtype=torch.float32, device=DEVICE)

    def fit(self, train: pd.DataFrame, duration: str, event: str, val_frac: float = 0.15):
        torch.manual_seed(config.RANDOM_SEED)
        rng = np.random.default_rng(config.RANDOM_SEED)
        is_val = rng.random(len(train)) < val_frac  # held out from training, used for early stopping
        tr, va = train[~is_val], train[is_val]
        self.mean = tr[self.features].to_numpy(dtype=np.float32).mean(0)
        self.std = tr[self.features].to_numpy(dtype=np.float32).std(0) + 1e-6

        Xtr, Xva = self._tensors(tr, duration, event), self._tensors(va, duration, event)
        self.net = HazardNet(len(self.features), self.hidden).to(DEVICE)
        # Start every yearly hazard at the overall yearly death rate instead of sigmoid(0) = 50%.
        rate = tr[event].sum() / (tr[duration].sum() / 12)
        with torch.no_grad():
            self.net.net[-1].bias.fill_(float(np.log(rate / (1 - rate))))
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)

        best, best_state, wait, self.history = float("inf"), None, 0, []
        for epoch in range(self.max_epochs):
            self.net.train()
            opt.zero_grad()
            loss = cross_entropy(self.net(Xtr[0]), *Xtr[1:])  # full batch: data is small
            loss.backward()
            opt.step()

            self.net.eval()
            with torch.no_grad():
                val = cross_entropy(self.net(Xva[0]), *Xva[1:]).item()
            self.history.append((loss.item(), val))
            if val < best - 1e-5:
                best, wait = val, 0
                best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        self.epochs_run, self.best_val = epoch + 1, best
        return self

    def hazards(self, df: pd.DataFrame) -> np.ndarray:
        self.net.eval()
        with torch.no_grad():
            return self.net(self._x(df)).cpu().numpy()

    def survival(self, df: pd.DataFrame) -> np.ndarray:
        """S at the end of each yearly bin, shape (n_people, N_BINS)."""
        return np.cumprod(1 - self.hazards(df), axis=1)

    def score(self, df: pd.DataFrame, duration: str, event: str) -> float:
        return score_hazards(self.hazards(df), df, duration, event)


def score_hazards(hazard: np.ndarray, df: pd.DataFrame, duration: str, event: str) -> float:
    """Cross-entropy of any model's yearly hazards on df: lets us compare models fairly."""
    idx, surv_last = to_bins(df[duration], df[event])
    t = lambda a, dt: torch.as_tensor(a, dtype=dt)
    return cross_entropy(t(hazard, torch.float32), t(idx, torch.long),
                         t(df[event].to_numpy().astype(bool), torch.bool), t(surv_last, torch.bool)).item()


def hazards_from_survival(surv: np.ndarray) -> np.ndarray:
    """Convert S at yearly bin ends (n, N_BINS) to yearly hazards: h_k = 1 - S_k / S_{k-1}."""
    prev = np.concatenate([np.ones((surv.shape[0], 1)), surv[:, :-1]], axis=1)
    return np.clip(1 - surv / np.maximum(prev, 1e-12), 0, 1)
