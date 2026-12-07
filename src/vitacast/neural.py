"""Neural survival model on the age axis: one hazard per year of age, trained with cross-entropy.
No age curve is assumed: an age-only network is learned from scratch first (pre-training),
and the networks with inputs start from it with every input effect at 0.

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

import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from vitacast import config
from vitacast.model import AGES, ENTRY, EXIT, N_BINS, to_bins

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NHANES = "NHANES (people)"  # source name of the NHANES participants in the loss weights


def floored_shares(scores: dict[str, float], min_share: float) -> dict[str, float]:
    """Shares proportional to scores, but none below min_share. A raised source gets exactly
    min_share; the others give it up in proportion to their score (repeated until none is
    below the floor). E.g. scores 90/7/3, floor 0.05 -> 0.8763/0.0737/0.05. If the floor
    cannot be met (floor x sources > 1), all get an equal share."""
    if min_share * len(scores) >= 1:
        return {k: 1 / len(scores) for k in scores}
    raised: set[str] = set()
    while True:
        free = {k: v for k, v in scores.items() if k not in raised}
        rest, total = 1 - min_share * len(raised), sum(free.values())
        share = {k: min_share if k in raised else rest * v / total for k, v in scores.items()}
        under = {k for k in free if share[k] < min_share - 1e-12}
        if not under:
            return share
        raised |= under


def source_weights(person_years: dict[str, float], min_pull: float, equal: bool = False) -> dict[str, float]:
    """Weight multiplier per source, so that every source's pull is at least min_pull.

    Pull = how strongly a source steers the network. With N person-years and multiplier m, a
    source off by its own noise level (~1/sqrt(N)) drags the network with a force
    ~ m x N x 1/sqrt(N) = m x sqrt(N). With m = 1 the pull shares are sqrt(N) / sum sqrt(N);
    sources below min_pull are raised to it (floored_shares). The multipliers are scaled so
    the total weighted person-years stays the same (same loss scale).
    equal=True: every source gets the same pull (1 / number of sources), whatever its size."""
    root = {k: np.sqrt(v) for k, v in person_years.items() if v > 0}
    pull = {k: 1 / len(root) for k in root} if equal else floored_shares(root, min_pull)
    m = {k: pull[k] / root[k] for k in root}
    scale = sum(person_years.values()) / sum(m[k] * person_years[k] for k in m)
    return {k: float(scale * m[k]) if k in m else 0.0 for k in person_years}


def _masks(entry_idx, exit_idx, died, survived_last, n_bins: int):
    k = torch.arange(n_bins, device=entry_idx.device)[None, :]
    e, x = entry_idx[:, None], exit_idx[:, None]
    observed = k >= e
    alive = observed & ((k < x) | ((k == x) & survived_last[:, None]))
    dead = observed & (k == x) & died[:, None]
    return alive, dead


def cross_entropy(hazard: torch.Tensor, entry_idx, exit_idx, died, survived_last,
                  per_person: bool = False) -> torch.Tensor:
    """Mean negative log-likelihood (= cross-entropy) of the observed outcomes, per person
    (per_person=True: the value of every person)."""
    eps = 1e-7
    alive, dead = _masks(entry_idx, exit_idx, died, survived_last, hazard.shape[1])
    nll = -(alive * torch.log(1 - hazard + eps) + dead * torch.log(hazard + eps)).sum(1)
    return nll if per_person else nll.mean()


def least_squares(hazard: torch.Tensor, entry_idx, exit_idx, died, survived_last,
                  per_person: bool = False) -> torch.Tensor:
    """Alternative fidelity: squared error (outcome - h)^2 summed over the ages a person was
    observed (outcome 1 in the year of death, 0 in years survived); mean over people."""
    alive, dead = _masks(entry_idx, exit_idx, died, survived_last, hazard.shape[1])
    se = (alive * hazard ** 2 + dead * (1 - hazard) ** 2).sum(1)
    return se if per_person else se.mean()


FIDELITY = {"cross_entropy": cross_entropy, "least_squares": least_squares}


def _death_age_logp(hazard: torch.Tensor, entry_idx) -> torch.Tensor:
    """log P(die at age k | alive at the entry age), per person, for every age bin, plus a last
    column for still being alive at the last age (120+). Ages before entry: -inf."""
    eps = 1e-7
    n_bins = hazard.shape[1]
    k = torch.arange(n_bins, device=hazard.device)[None, :]
    observed = k >= entry_idx[:, None]
    log_surv_step = torch.where(observed, torch.log(1 - hazard + eps), torch.zeros_like(hazard))
    log_S_after = torch.cumsum(log_surv_step, 1)                        # log S(k+1)
    log_p = log_S_after - log_surv_step + torch.log(hazard + eps)       # log S(k) h(k)
    log_p = torch.where(observed, log_p, torch.full_like(log_p, -torch.inf))
    return torch.cat([log_p, log_S_after[:, -1:]], dim=1)


def death_age_entropy(hazard: torch.Tensor, entry_idx) -> torch.Tensor:
    """Mean entropy (nats) of each person's predicted age-at-death distribution, from their entry
    age on. High entropy = deaths spread over many ages (uncertain); low = confident."""
    log_p = _death_age_logp(hazard, entry_idx)
    p = torch.exp(log_p)
    return -(p * torch.where(p > 0, log_p, torch.zeros_like(log_p))).sum(1).mean()


def population_kl(hazard: torch.Tensor, entry_idx) -> torch.Tensor:
    """Diagnostic only (not in the loss): mean over people of KL(own age-at-death distribution || population's),
    both from the person's entry age. The population curve is the mean hazard per age over all
    people given. 0 if every input is ignored (everyone gets the same curve): every effect of
    an input on the predictions costs, in nats, and is only kept if the data pays for it."""
    log_p = _death_age_logp(hazard, entry_idx)
    log_ref = _death_age_logp(hazard.mean(0, keepdim=True).expand_as(hazard), entry_idx)
    p = torch.exp(log_p)
    return (p * torch.where(p > 0, log_p - log_ref, torch.zeros_like(log_p))).sum(1).mean()


class InputSpace:
    """Random points spread uniformly over the input space, for the maximum-entropy term.

    Every input is drawn uniformly over its range in the training data (a 0/1 input: 0 or 1
    with equal chance), independently of the others, so also combinations nobody in the data
    has. The starting age (the age the predicted distribution is conditioned on, alive) is
    drawn uniformly from 0 to the oldest age at the exam in the data. Points have no outcome:
    they only enter the entropy term."""

    def __init__(self, df: pd.DataFrame, features: list[str], mean: np.ndarray, std: np.ndarray,
                 max_age_idx: int, seed: int, min_age_idx: int = 0):
        raw = df[features].to_numpy(dtype=np.float32)
        t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32), device=DEVICE)
        self.lo, self.hi = t(raw.min(0) if len(df) else []), t(raw.max(0) if len(df) else [])
        self.binary = torch.as_tensor([set(np.unique(c)) <= {0.0, 1.0} for c in raw.T], device=DEVICE,
                                      dtype=torch.bool)
        self.mean, self.std, self.max_age_idx, self.min_age_idx = t(mean), t(std), max_age_idx, min_age_idx
        self.gen = torch.Generator(device=DEVICE).manual_seed(seed)

    def sample(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """n points: (standardised inputs (n, n_features), starting-age bin (n,))."""
        u = torch.rand(n, len(self.lo), generator=self.gen, device=DEVICE)
        raw = torch.where(self.binary, (u < 0.5).float(), self.lo + u * (self.hi - self.lo))
        age = torch.randint(self.min_age_idx, self.max_age_idx + 1, (n,), generator=self.gen, device=DEVICE)
        return (raw - self.mean) / self.std, age


def _bin_tensors(df: pd.DataFrame, device: str = DEVICE):
    e, x, d, s = to_bins(df)
    t = lambda a, dt: torch.as_tensor(a, dtype=dt, device=device)
    return t(e, torch.long), t(x, torch.long), t(d, torch.bool), t(s, torch.bool)


def score_hazards(H: np.ndarray, df: pd.DataFrame) -> float:
    """Cross-entropy of any model's hazard matrix on df: lets us compare models fairly."""
    return cross_entropy(torch.as_tensor(H, dtype=torch.float32), *_bin_tensors(df, "cpu")).item()


class HazardNet(nn.Module):
    """Hazard as a smooth function of (features, age): logit h(x, a) = MLP(x, a).

    No built-in age curve: the shape of mortality by age is learned from the data. Training
    starts either from scratch (random weights, output bias at the overall death rate) or from
    a pre-trained network (see NeuralSurvival.fit, init). Because age is an input, neighbouring
    ages share what they learn. `base` is a fixed per-age offset, kept at 0 (the website's
    predictor still reads it).
    """

    def __init__(self, n_inputs: int, hidden: int = 32, start_logit: float = 0.0):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(n_inputs + 1, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        nn.init.constant_(self.mlp[-1].bias, start_logit)
        self.register_buffer("base", torch.zeros(N_BINS))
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
                 max_epochs: int = 1_000_000, patience: int = 100, max_minutes: float = 30,
                 maxent_T: float = 0.0, maxent_points: int = 4096, fidelity: str = "cross_entropy",
                 maxent_min_age: int = 0):
        self.features, self.hidden, self.lr = features, hidden, lr
        self.max_epochs, self.patience, self.max_minutes = max_epochs, patience, max_minutes
        # Maximum entropy: loss = cross-entropy - T x mean entropy of the predicted age-at-death
        # distribution over `maxent_points` random points of the input space (see
        # InputSpace), drawn afresh every epoch. The points are spread uniformly over every
        # input and the starting age, so every region counts the same, including regions
        # without data. The prior is the uniform distribution: no reference curve of any
        # kind. Narrowing a prediction costs T per nat of entropy given up, so it only happens
        # where the data pays for it. T = 0: plain cross-entropy. Early stopping (the selected
        # model) uses the same loss on the held-out part.
        self.maxent_T, self.maxent_points = maxent_T, maxent_points
        # fidelity: training loss on the data (FIDELITY); early stopping uses cross-entropy
        # (minus T x entropy).
        # maxent_min_age: youngest starting age of the random maxent points.
        self.fidelity, self.maxent_min_age = fidelity, maxent_min_age
        self.init_from = None  # description of the starting point (set by fit)

    def _x(self, df: pd.DataFrame) -> torch.Tensor:
        x = (df[self.features].to_numpy(dtype=np.float32) - self.mean) / self.std  # (n, 0) if age only
        return torch.as_tensor(x, dtype=torch.float32, device=DEVICE)

    def _start_from(self, other: "NeuralSurvival") -> None:
        """Copy a trained network as the starting point. Inputs it also has keep their weights
        (converted to this model's standardisation); new inputs start at weight 0, so training
        starts exactly at `other`'s predictions and every new input effect must be learned."""
        assert other.hidden == self.hidden, "pre-trained network has another size"
        state = {k: v.clone().to(DEVICE) for k, v in other.net.state_dict().items()}
        W_old, b_old = state["mlp.0.weight"], state["mlp.0.bias"]
        W = torch.zeros(self.hidden, len(self.features) + 1, device=DEVICE)
        b = b_old.clone()
        W[:, -1] = W_old[:, -1]  # age column
        for j, f in enumerate(self.features):
            if f in other.features:
                i = other.features.index(f)
                # w_old x (x - m_old)/s_old  =  w_new x (x - m_new)/s_new  +  shift
                scale = float(self.std[j] / other.std[i])
                W[:, j] = W_old[:, i] * scale
                b += W_old[:, i] * float((self.mean[j] - other.mean[i]) / other.std[i])
        state["mlp.0.weight"], state["mlp.0.bias"] = W, b
        self.net.load_state_dict(state)

    def fit(self, train: pd.DataFrame, cells: pd.DataFrame | None = None, cells_weight: float = 1.0,
            val_frac: float = 0.15, min_pull: float = 0.0, init: "NeuralSurvival | None" = None,
            init_label: str | None = None, equal_pull: bool = False,
            person_weights: np.ndarray | None = None):
        """Train on people (`train`, optional column "source") and optionally on cells of counted
        deaths: columns features, age_idx, qx (deaths / exposure), exposure (person-years or
        births), source, and optionally cell_id. Rows with the same cell_id are one cell whose
        predicted risk is the MEAN of the rows' risks (e.g. one row per income decile when the
        counts have no income); without cell_id every row is its own cell.

        Each cell weighs `cells_weight` x its exposure (binomial cross-entropy of its death
        count). Every source (each value of train["source"], or NHANES, and each cell source)
        has its own weight multiplier: with equal_pull every source pulls equally, otherwise
        every source gets a pull of at least `min_pull` (source_weights). The loss is divided by
        the weighted person-years (a per-person-year average). Early stopping watches the
        held-out part of people and cells.
        init: a trained NeuralSurvival to start from (e.g. an age-only network, see _start_from);
        None = from scratch.
        person_weights: one weight per row of `train` (e.g. pooled.population_weights: every
        person stands for that many people of the population); replaces the source multipliers
        (equal_pull, min_pull): with it, people weigh their own weight and cells their exposure.
        """
        torch.manual_seed(config.RANDOM_SEED)
        rng = np.random.default_rng(config.RANDOM_SEED)
        is_val = rng.random(len(train)) < val_frac  # held out from training, used for early stopping
        tr, va = train[~is_val], train[is_val]
        pw = None if person_weights is None else {"tr": np.asarray(person_weights, float)[~is_val],
                                                  "va": np.asarray(person_weights, float)[is_val]}
        both = tr[self.features] if cells is None else pd.concat([tr[self.features], cells[self.features]])
        self.mean = both.to_numpy(dtype=np.float32).mean(0)
        self.std = both.to_numpy(dtype=np.float32).std(0) + 1e-6

        Xtr, Btr = self._x(tr), _bin_tensors(tr)
        Xva, Bva = self._x(va), _bin_tensors(va)

        # Cells: binomial cross-entropy of each cell's death count, against its predicted risk.
        self.cells = cells
        self.n_cells = 0 if cells is None else int(cells["cell_id"].nunique() if "cell_id" in cells else len(cells))
        if cells is not None:
            t = lambda a, dt: torch.as_tensor(np.asarray(a), dtype=dt, device=DEVICE)
            cells = cells.assign(cell_id=cells["cell_id"] if "cell_id" in cells else np.arange(len(cells)))
            if "source" not in cells:
                cells["source"] = "cells"
            per_cell = cells.groupby("cell_id", sort=False)[["qx", "exposure", "source"]].first()
            cell_val = pd.Series(rng.random(len(per_cell)) < val_frac, index=per_cell.index)
            row_val = cell_val.reindex(cells["cell_id"]).to_numpy()
            people_src = {s: (df["source"].to_numpy() if "source" in df else np.full(len(df), NHANES))
                          for s, df in (("tr", tr), ("va", va))}
            people_py = {s: (df[EXIT] - df[ENTRY]).to_numpy(dtype=float) for s, df in (("tr", tr), ("va", va))}
            # Weight multiplier per source, from the training split (source_weights)
            base = people_py["tr"] if pw is None else pw["tr"] * people_py["tr"]  # (weighted) person-years
            py = pd.Series(base).groupby(people_src["tr"], sort=False).sum().to_dict()
            for name, e in per_cell[~cell_val].groupby("source", sort=False)["exposure"]:
                py[name] = cells_weight * float(e.sum())
            self.source_multipliers = mult = (source_weights(py, min_pull, equal=equal_pull) if pw is None
                                              else {k: 1.0 for k in py})
            total = sum(mult[k] * py[k] for k in py)
            self.source_shares = {k: float(mult[k] * py[k] / total) for k in py}  # share of the loss weight
            C, self.sources = {}, {}
            for split, rows_m in (("tr", ~row_val), ("va", row_val)):
                rows = cells[rows_m]
                codes, ids = pd.factorize(rows["cell_id"])
                pc = per_cell.loc[ids]
                exposure = cells_weight * pc["exposure"].to_numpy(dtype=float) * pc["source"].map(mult).to_numpy()
                w = np.array([mult[s] for s in people_src[split]])  # weight of each person
                if pw is not None:
                    w = w * pw[split]
                C[split] = {"x": self._x(rows), "idx": t(rows["age_idx"], torch.long),
                            "cell": t(codes, torch.long), "n": len(ids),
                            "count": t(np.bincount(codes, minlength=len(ids)), torch.float32),
                            "q": t(pc["qx"], torch.float32), "e": t(exposure, torch.float32),
                            "w": t(w, torch.float32),
                            "total_py": float((w * people_py[split]).sum() + exposure.sum())}
                # For the training report: which source each cell comes from
                self.sources[split] = {name: t(pc["source"].to_numpy() == name, torch.bool)
                                       for name in pd.unique(per_cell["source"])}

            def cell_risk(split: str) -> torch.Tensor:
                """Predicted risk per cell: the mean over its rows."""
                c = C[split]
                h_rows = self.net.at_age(c["x"], c["idx"])
                h = torch.zeros(c["n"], device=DEVICE).index_add_(0, c["cell"], h_rows) / c["count"]
                return h.clamp(1e-7, 1 - 1e-7)

            def source_fit() -> dict[str, float]:
                """Per cell source and split: excess cross-entropy per person-year, BCE - entropy(qx).
                0 = the model reproduces every cell's death rate exactly. Keys "<source>|train"
                and "<source>|val"."""
                out = {}
                for split, label in (("tr", "train"), ("va", "val")):
                    q, e, h = C[split]["q"], C[split]["e"], cell_risk(split)
                    qc = q.clamp(1e-7, 1 - 1e-7)
                    excess = q * torch.log(qc / h) + (1 - q) * torch.log((1 - qc) / (1 - h))
                    for name, m in self.sources[split].items():
                        if m.any():
                            out[f"{name}|{label}"] = float((e[m] * excess[m]).sum() / e[m].sum())
                return out

            def total_loss(split: str, per_person: torch.Tensor) -> torch.Tensor:
                c = C[split]
                h = cell_risk(split)
                bce = -(c["q"] * torch.log(h) + (1 - c["q"]) * torch.log(1 - h))
                return ((c["w"] * per_person).sum() + (c["e"] * bce).sum()) / c["total_py"]
            nhanes_scale = float(C["tr"]["w"].sum()) / C["tr"]["total_py"]  # weight of one person-nat
        else:
            total_loss = lambda split, per_person: per_person.mean()
            source_fit = lambda: {}
            nhanes_scale = 1.0
            if "source" in train:  # people from several sources, one loss: every person weighs 1
                py = (tr[EXIT] - tr[ENTRY]).groupby(tr["source"], sort=False).sum()
                self.source_shares = {k: float(v / py.sum()) for k, v in py.items()}
                self.source_multipliers = {k: 1.0 for k in py.index}
            else:
                self.source_shares, self.source_multipliers = {NHANES: 1.0}, {NHANES: 1.0}
        self.source_units = {k: "cells" for k in self.source_shares}
        self.source_units.update({k: "people" for k in (pd.unique(train["source"]) if "source" in train else [NHANES])})
        # People from several sources: cross-entropy per person for each source, per split
        people_masks = {}
        if "source" in train:
            for split, df in (("tr", tr), ("va", va)):
                people_masks[split] = {s: torch.as_tensor((df["source"] == s).to_numpy(), device=DEVICE)
                                       for s in pd.unique(train["source"])}

        def people_fit(H: dict) -> dict[str, float]:
            out = {}
            for split, label in (("tr", "train"), ("va", "val")):
                B = Btr if split == "tr" else Bva
                for s, m in people_masks.get(split, {}).items():
                    if m.any():
                        out[f"{s}|{label}"] = cross_entropy(H[split][m], *(b[m] for b in B)).item()
            return out
        # From scratch: random weights, output at the overall NHANES death rate per year of age
        rate = float(tr["died"].sum() / (tr[EXIT] - tr[ENTRY]).sum())
        self.net = HazardNet(len(self.features), self.hidden, float(np.log(rate / (1 - rate)))).to(DEVICE)
        if init is not None:
            self._start_from(init)
        self.init_from = init_label or ("pre-trained network" if init is not None else "from scratch")
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        # Maximum entropy: fresh random points every epoch (training), and one fixed set for the
        # trace, recorded for every network (also T = 0) so they can be compared.
        trace_points = InputSpace(tr, self.features, self.mean, self.std, int(Btr[0].max()),
                                  config.RANDOM_SEED).sample(self.maxent_points)  # all ages, for comparison
        space = InputSpace(tr, self.features, self.mean, self.std, int(Btr[0].max()), config.RANDOM_SEED,
                           min_age_idx=self.maxent_min_age or 0)
        # Held-out loss = the training loss on the held-out part: cross-entropy - T x entropy, the
        # entropy at one fixed set of random points (the same every epoch, so it does not jitter)
        val_points = InputSpace(tr, self.features, self.mean, self.std, int(Btr[0].max()), config.RANDOM_SEED + 1,
                                min_age_idx=self.maxent_min_age or 0).sample(self.maxent_points)
        fit_loss = FIDELITY[self.fidelity or "cross_entropy"]

        best, best_state, wait, self.history = float("inf"), None, 0, []
        self.trace = []  # every few epochs: NHANES cross-entropy (train/val) and fit per cell source
        self.stop_reason, self.best_epoch = "maximum number of epochs", 0
        t_start = time.perf_counter()
        for epoch in range(self.max_epochs):
            if time.perf_counter() - t_start > 60 * self.max_minutes:  # time budget
                print(f"[neural] time limit of {self.max_minutes:g} min reached at epoch {epoch}")
                self.stop_reason = f"time limit ({self.max_minutes:g} min)"
                break
            if epoch % 2000 == 0 and self.history:
                print(f"[neural] epoch {epoch}: train {self.history[-1][0]:.6f}  val {self.history[-1][1]:.6f}"
                      f"  ({(time.perf_counter() - t_start) / 60:.1f} min)", flush=True)
            self.net.train()
            opt.zero_grad()
            H_tr = self.net(Xtr)
            nll_tr = cross_entropy(H_tr, *Btr, per_person=True)
            nhanes_tr = nll_tr.mean()
            fit_tr = nll_tr if fit_loss is cross_entropy else fit_loss(H_tr, *Btr, per_person=True)
            loss = total_loss("tr", fit_tr)  # full batch: data is small
            if self.maxent_T > 0:
                xp, ap = space.sample(self.maxent_points)
                loss = loss - self.maxent_T * nhanes_scale * death_age_entropy(self.net(xp), ap)
            loss.backward()
            opt.step()

            self.net.eval()
            with torch.no_grad():
                H_va = self.net(Xva)
                nll_va = cross_entropy(H_va, *Bva, per_person=True)
                nhanes_va = nll_va.mean()
                val = total_loss("va", nll_va)
                if self.maxent_T > 0:  # the same loss as in training: entropy counts as good
                    val = val - self.maxent_T * nhanes_scale * death_age_entropy(self.net(val_points[0]), val_points[1])
                val = val.item()
                if epoch % 10 == 0:
                    self.trace.append({"epoch": epoch, "nhanes_train": nhanes_tr.item(),
                                       "nhanes_val": nhanes_va.item(),
                                       "nhanes_entropy": death_age_entropy(H_tr.detach(), Btr[0]).item(),
                                       "nhanes_kl": population_kl(H_tr.detach(), Btr[0]).item(),
                                       "space_entropy": death_age_entropy(self.net(trace_points[0]),
                                                                          trace_points[1]).item(),
                                       **source_fit(), **people_fit({"tr": H_tr.detach(), "va": H_va})})
            self.history.append((loss.item(), val))
            if val < best * (1 - 1e-6):  # relative: loss scale depends on the data mix
                best, wait, self.best_epoch = val, 0, epoch
                best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
            else:
                wait += 1
                if wait >= self.patience:
                    self.stop_reason = f"no improvement for {self.patience} epochs (early stopping)"
                    break
        self.net.load_state_dict(best_state)
        self.epochs_run, self.best_val = epoch + 1, best
        self.seconds = time.perf_counter() - t_start
        self.n_params = sum(p.numel() for p in self.net.parameters())
        return self

    # Everything a fitted model needs besides the network weights (training cells are not
    # stored: the caller sets .cells again, see scripts/train_neural.py)
    _SAVED = ["features", "hidden", "lr", "max_epochs", "patience", "max_minutes", "maxent_T", "maxent_points", "fidelity", "maxent_min_age",
              "init_from", "mean", "std", "n_cells", "source_shares", "source_multipliers", "source_units", "history", "trace",
              "stop_reason", "best_epoch", "epochs_run", "best_val", "seconds", "n_params"]

    def save(self, path) -> None:
        state = {k: getattr(self, k) for k in self._SAVED}
        state["net"] = {k: v.cpu() for k, v in self.net.state_dict().items()}
        torch.save(state, path)

    @classmethod
    def load(cls, path) -> "NeuralSurvival":
        state = torch.load(path, map_location=DEVICE, weights_only=False)
        self = cls.__new__(cls)
        for k in cls._SAVED:
            setattr(self, k, state.get(k))
        self.net = HazardNet(len(self.features), self.hidden).to(DEVICE)
        self.net.load_state_dict(state["net"])
        self.net.eval()
        self.cells = None
        return self

    def hazards(self, df: pd.DataFrame) -> np.ndarray:
        self.net.eval()
        with torch.no_grad():
            return self.net(self._x(df)).cpu().numpy()
