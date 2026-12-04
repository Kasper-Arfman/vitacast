"""Neural survival model on the age axis: one hazard per year of age, trained with cross-entropy.

For each person the network gives, for every age a in AGE_MIN ... AGE_MAX - 1,
    h[a] = P(die during age a | alive at the start of age a)
computed by one network from (features, a), see HazardNet.
Survival from any age follows by chaining (1 - h) over the following ages.

Loss = cross-entropy of what actually happened, per person, ONLY over the ages they were observed
(from their age at the exam until death or end of follow-up):
  - every year of age observed alive:  -log(1 - h[a])
  - the year of age they died in:      -log(h[a])
Ages before the exam say nothing (we only know they got there alive), so they are not counted.
"""

import numpy as np
import pandas as pd
import torch
from torch import nn

from vitacast import config
from vitacast.model import AGES, ENTRY, EXIT, N_BINS, gompertz_fit, to_bins

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _masks(entry_idx, exit_idx, died, survived_last, n_bins: int):
    k = torch.arange(n_bins, device=entry_idx.device)[None, :]
    e, x = entry_idx[:, None], exit_idx[:, None]
    observed = k >= e
    alive = observed & ((k < x) | ((k == x) & survived_last[:, None]))
    dead = observed & (k == x) & died[:, None]
    return alive, dead


def cross_entropy(hazard: torch.Tensor, entry_idx, exit_idx, died, survived_last) -> torch.Tensor:
    """Mean negative log-likelihood (= cross-entropy) of the observed outcomes, per person."""
    eps = 1e-7
    alive, dead = _masks(entry_idx, exit_idx, died, survived_last, hazard.shape[1])
    nll = -(alive * torch.log(1 - hazard + eps) + dead * torch.log(hazard + eps)).sum(1)
    return nll.mean()


def _bin_tensors(df: pd.DataFrame, device: str = DEVICE):
    e, x, d, s = to_bins(df)
    t = lambda a, dt: torch.as_tensor(a, dtype=dt, device=device)
    return t(e, torch.long), t(x, torch.long), t(d, torch.bool), t(s, torch.bool)


def score_hazards(H: np.ndarray, df: pd.DataFrame) -> float:
    """Cross-entropy of any model's hazard matrix on df: lets us compare models fairly."""
    return cross_entropy(torch.as_tensor(H, dtype=torch.float32), *_bin_tensors(df, "cpu")).item()


class HazardNet(nn.Module):
    """Hazard as a smooth function of (features, age).

    logit h(x, a) = gompertz_logit(a) + MLP(x, a)
    The MLP's last layer starts at zero, so training starts exactly at the Gompertz curve and
    learns deviations from it. Because age is an input, neighbouring ages share what they learn.
    """

    def __init__(self, n_inputs: int, base_logit: np.ndarray, hidden: int = 32):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(n_inputs + 1, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.register_buffer("base", torch.as_tensor(base_logit, dtype=torch.float32))
        ages = (AGES - 60.0) / 20.0  # scaled age input
        self.register_buffer("ages", torch.as_tensor(ages, dtype=torch.float32))

    def at_age(self, x: torch.Tensor, age_idx: torch.Tensor) -> torch.Tensor:
        """Hazard for each row at one age bin per row (cheap: for life-table cells)."""
        xa = torch.cat([x, self.ages[age_idx][:, None]], dim=1)
        return torch.sigmoid(self.base[age_idx] + self.mlp(xa).squeeze(-1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, k = x.shape[0], self.ages.shape[0]
        xa = torch.cat([x[:, None, :].expand(n, k, x.shape[1]),
                        self.ages[None, :, None].expand(n, k, 1)], dim=2)
        return torch.sigmoid(self.base[None, :] + self.mlp(xa).squeeze(-1))  # (n, N_BINS)


class NeuralSurvival:
    """Standardises inputs, trains a HazardNet with early stopping. .hazards(df) -> (n, N_BINS)."""

    def __init__(self, features: list[str], hidden: int = 32, lr: float = 3e-3,
                 max_epochs: int = 3000, patience: int = 100):
        self.features, self.hidden, self.lr = features, hidden, lr
        self.max_epochs, self.patience = max_epochs, patience

    def _x(self, df: pd.DataFrame) -> torch.Tensor:
        x = (df[self.features].to_numpy(dtype=np.float32) - self.mean) / self.std
        return torch.as_tensor(x, dtype=torch.float32, device=DEVICE)

    def fit(self, train: pd.DataFrame, cells: pd.DataFrame | None = None, cells_weight: float = 1.0,
            val_frac: float = 0.15):
        """Train on NHANES people (`train`) and optionally on life-table cells (see lifetables.py).

        All cells together weigh `cells_weight` x the NHANES training person-years.
        Early stopping watches the held-out part of both.
        """
        torch.manual_seed(config.RANDOM_SEED)
        rng = np.random.default_rng(config.RANDOM_SEED)
        is_val = rng.random(len(train)) < val_frac  # held out from training, used for early stopping
        tr, va = train[~is_val], train[is_val]
        both = tr[self.features] if cells is None else pd.concat([tr[self.features], cells[self.features]])
        self.mean = both.to_numpy(dtype=np.float32).mean(0)
        self.std = both.to_numpy(dtype=np.float32).std(0) + 1e-6

        Xtr, Btr = self._x(tr), _bin_tensors(tr)
        Xva, Bva = self._x(va), _bin_tensors(va)

        # Life-table cells: binary cross-entropy against qx, with one common weight per cell.
        self.n_cells = 0 if cells is None else len(cells)
        if cells is not None:
            c_val = rng.random(len(cells)) < val_frac
            t = lambda a, dt: torch.as_tensor(a, dtype=dt, device=DEVICE)
            C = {}
            for split, people, m in (("tr", tr, ~c_val), ("va", va, c_val)):
                # NHANES loss is a mean per person, so the cell sum is divided by the same number
                # of people. Per split, all cells together weigh cells_weight x its person-years.
                person_years = float((people[EXIT] - people[ENTRY]).sum())
                w = cells_weight * person_years / max(m.sum(), 1) / len(people)
                C[split] = (self._x(cells[m]), t(cells.loc[m, "age_idx"].to_numpy(), torch.long),
                            t(cells.loc[m, "qx"].to_numpy(), torch.float32), w)

            def cell_loss(split: str) -> torch.Tensor:
                x, idx, q, w = C[split]
                h = self.net.at_age(x, idx).clamp(1e-7, 1 - 1e-7)
                bce = -(q * torch.log(h) + (1 - q) * torch.log(1 - h))
                return w * bce.sum()
        else:
            cell_loss = lambda split: torch.zeros((), device=DEVICE)
        h0 = gompertz_fit(tr)  # start from a Gompertz curve, learn deviations
        self.net = HazardNet(len(self.features), np.log(h0 / (1 - h0)), self.hidden).to(DEVICE)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)

        best, best_state, wait, self.history = float("inf"), None, 0, []
        for epoch in range(self.max_epochs):
            self.net.train()
            opt.zero_grad()
            loss = cross_entropy(self.net(Xtr), *Btr) + cell_loss("tr")  # full batch: data is small
            loss.backward()
            opt.step()

            self.net.eval()
            with torch.no_grad():
                val = (cross_entropy(self.net(Xva), *Bva) + cell_loss("va")).item()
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
