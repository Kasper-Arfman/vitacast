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

import copy
import os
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


def _masks(entry_idx, exit_idx, died, first_w, last_w, n_bins: int):
    """Per person and age bin: `alive`, the share of the year survived under observation (1 for
    whole years, a fraction for the first year and for the last year of the living, see
    model.to_bins), and `dead`, the year of death."""
    k = torch.arange(n_bins, device=entry_idx.device)[None, :]
    e, x = entry_idx[:, None], exit_idx[:, None]
    observed = k >= e
    alive = (observed & (k < x)) * torch.where(k == e, first_w[:, None], torch.ones_like(first_w)[:, None]) \
        + (k == x) * last_w[:, None]
    dead = observed & (k == x) & died[:, None]
    return alive, dead


def cross_entropy(hazard: torch.Tensor, entry_idx, exit_idx, died, first_w, last_w,
                  per_person: bool = False) -> torch.Tensor:
    """Mean negative log-likelihood (= cross-entropy) of the observed outcomes, per person
    (per_person=True: the value of every person). A partly followed year survived counts by its
    share: (1 - h) ** share."""
    eps = 1e-7
    alive, dead = _masks(entry_idx, exit_idx, died, first_w, last_w, hazard.shape[1])
    nll = -(alive * torch.log(1 - hazard + eps) + dead * torch.log(hazard + eps)).sum(1)
    return nll if per_person else nll.mean()


def least_squares(hazard: torch.Tensor, entry_idx, exit_idx, died, first_w, last_w,
                  per_person: bool = False) -> torch.Tensor:
    """Alternative fidelity: squared error (outcome - h)^2 summed over the ages a person was
    observed (outcome 1 in the year of death, 0 in years survived); mean over people."""
    alive, dead = _masks(entry_idx, exit_idx, died, first_w, last_w, hazard.shape[1])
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


def held_out(n_people: int, n_cells: int, val_frac: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    """Which training people and which cells are held out (for early stopping), as booleans.
    Reproducible (config.RANDOM_SEED): NeuralSurvival.fit and the training report both use it."""
    rng = np.random.default_rng(config.RANDOM_SEED)
    people = rng.random(n_people) < val_frac
    cells = rng.random(n_cells) < val_frac
    return people, cells


def widened_range(raw: np.ndarray, features: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Per input: its (min, max) in the data, widened to config.RANDOM_POINT_RANGES."""
    if not len(raw):
        return np.zeros(0), np.zeros(0)
    lo, hi = raw.min(0).astype(float), raw.max(0).astype(float)
    for j, f in enumerate(features):
        if f in config.RANDOM_POINT_RANGES:
            a, b = config.RANDOM_POINT_RANGES[f]
            lo[j], hi[j] = min(lo[j], a), max(hi[j], b)
    return lo, hi


class InputSpace:
    """Random points spread uniformly over the input space, for the maximum-entropy term.

    Every input is drawn uniformly over its range in the training data, widened to
    config.RANDOM_POINT_RANGES (the forecast region) (a 0/1 input: 0 or 1
    with equal chance), independently of the others, so also combinations nobody in the data
    has. The starting age (the age the predicted distribution is conditioned on, alive) is
    drawn uniformly from 0 to the oldest age at the exam in the data. Points have no outcome:
    they only enter the entropy term."""

    def __init__(self, df: pd.DataFrame, features: list[str], mean: np.ndarray, std: np.ndarray,
                 max_age_idx: int, seed: int, min_age_idx: int = 0):
        raw = df[features].to_numpy(dtype=np.float32)
        t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32), device=DEVICE)
        lo, hi = widened_range(raw, features)
        self.lo, self.hi = t(lo), t(hi)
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
    e, x, d, fw, lw = to_bins(df)
    t = lambda a, dt: torch.as_tensor(a, dtype=dt, device=device)
    return t(e, torch.long), t(x, torch.long), t(d, torch.bool), t(fw, torch.float32), t(lw, torch.float32)


def score_hazards(H: np.ndarray, df: pd.DataFrame) -> float:
    """Cross-entropy of any model's hazard matrix on df: lets us compare models fairly."""
    return cross_entropy(torch.as_tensor(H, dtype=torch.float32), *_bin_tensors(df, "cpu")).item()


def input_influence(net: "HazardNet", x: torch.Tensor, binary: torch.Tensor, lo: torch.Tensor,
                    hi: torch.Tensor, delta: float = 0.1, age: bool = False,
                    curvature: bool = False) -> torch.Tensor:
    """How strongly the inputs move the risk: the mean over points, ages and inputs of the squared
    change of the log-odds of dying (logit h) per input. A continuous input: the slope per
    standard deviation (central difference, +-delta SD). A 0/1 input: the change from 0 to 1
    (lo, hi: its standardised values). age=False: the age curve is left free. age=True: age
    counts as one more input, its slope per unit of the network's age input (20 years, about
    one SD of age in the data), from neighbouring ages. x: standardised inputs (n, features)."""
    if curvature:
        return input_curvature(net, x, binary)
    logit = lambda z: torch.logit(net(z), eps=1e-7)
    parts = []
    if age:
        step = float(net.ages[1] - net.ages[0])  # one year on the age input
        parts.append(((torch.diff(logit(x), dim=1) / step) ** 2).mean())
    if x.shape[1] == 0 and not parts:  # no inputs (age only): nothing to pull
        return torch.zeros((), device=x.device)
    for j in range(x.shape[1]):
        a, b = x.clone(), x.clone()
        if binary[j]:
            a[:, j], b[:, j] = lo[j], hi[j]
            d = logit(b) - logit(a)
        else:
            a[:, j] -= delta
            b[:, j] += delta
            d = (logit(b) - logit(a)) / (2 * delta)
        parts.append((d ** 2).mean())
    return torch.stack(parts).mean()


def input_curvature(net: "HazardNet", x: torch.Tensor, binary: torch.Tensor, delta: float = 0.5,
                    age_step: int = 10) -> torch.Tensor:
    """How strongly the risk bends: the mean over points, ages and inputs (age included) of the
    squared second derivative of the log-odds of dying (logit h). A straight line in any input
    (e.g. a Gompertz line in age) costs nothing; only bends do. A continuous input: second central
    difference over +-delta SD, per SD^2. Age: over +-age_step years, per unit^2 of the network's
    age input (20 years, about one SD of age). A 0/1 input has no curvature (two values): it is
    left free. Wide steps, so the ReLU network's kinks are measured smoothed out."""
    logit = lambda z: torch.logit(net(z), eps=1e-7)
    L = logit(x)
    k = age_step
    step = float(net.ages[k] - net.ages[0])
    parts = [(((L[:, 2 * k:] - 2 * L[:, k:-k] + L[:, :-2 * k]) / step ** 2) ** 2).mean()]
    for j in range(x.shape[1]):
        if binary[j]:
            continue
        a, b = x.clone(), x.clone()
        a[:, j] -= delta
        b[:, j] += delta
        parts.append((((logit(b) - 2 * L + logit(a)) / delta ** 2) ** 2).mean())
    return torch.stack(parts).mean()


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


class ObservedLoss:
    """cross_entropy of a fixed group of people, with the same value but far less work. A person's
    loss only uses the ages they were observed at, so only those go through the network. People
    with the same inputs get the same prediction, so it is computed once for all of them: per
    combination of inputs and age, the years survived and the deaths are added up beforehand.
    What never changes during training (which ages, the network's input table) is kept."""

    def __init__(self, net: HazardNet, X: torch.Tensor, B: tuple):
        self.n, n_bins = len(X), len(net.ages)
        if X.shape[1]:
            people, which = torch.unique(X, dim=0, return_inverse=True)
        else:  # age only: everyone has the same (no) inputs
            people, which = X[:1], torch.zeros(len(X), dtype=torch.long, device=X.device)
        alive, dead = (torch.zeros(len(people), n_bins, device=X.device, dtype=torch.float64)
                       .index_add_(0, which, m.double()) for m in _masks(*B, n_bins))
        i, self.age = torch.nonzero(alive + dead, as_tuple=True)
        self.alive, self.dead = alive[i, self.age].float(), dead[i, self.age].float()
        self.inputs = torch.cat([people[i], net.ages[self.age][:, None]], dim=1)

    def __call__(self, net: HazardNet) -> torch.Tensor:
        eps = 1e-7
        h = torch.sigmoid(net.base[self.age] + net.mlp(self.inputs).squeeze(-1))
        return -(self.alive * torch.log(1 - h + eps) + self.dead * torch.log(h + eps)).sum() / self.n


def points_entropy(net: HazardNet, x: torch.Tensor, entry_idx: torch.Tensor) -> torch.Tensor:
    """death_age_entropy(net(x), entry_idx), computing only the ages from each point's starting age on
    (the ages before it do not count)."""
    i, k = torch.nonzero(torch.arange(len(net.ages), device=x.device)[None, :] >= entry_idx[:, None], as_tuple=True)
    h = torch.zeros(len(x), len(net.ages), device=x.device).index_put((i, k), net.at_age(x[i], k))
    return death_age_entropy(h, entry_idx)


class Paused(Exception):
    """Training was paused: its exact state is in the checkpoint file."""


class NeuralSurvival:
    """Standardises inputs, trains a HazardNet until its training loss stops improving.
    .hazards(df) -> (n, N_BINS)."""

    # Dynamic learning rate. Every rate is judged on its own epochs only: the first LR_SETTLE after a
    # change are skipped. Once there are LR_PATIENCE epochs after those, the latest LR_PATIENCE epochs
    # are looked at every LR_CHECK epochs (so never two halvings within LR_PATIENCE epochs).
    # Their signal-to-noise (_snr) tells whether the training loss is clearly falling:
    #   LR_SNR or more -> the same rate
    #   below it       -> rate x LR_FACTOR, at least LR_MIN_FACTOR x the starting rate: the loss is
    #                     mostly noise, and smaller steps give less of it
    # The rate is never raised: that made the loss jump, also in small steps.
    # Training stops when the last `patience` epochs, all at the lowest rate, are below LR_SNR too
    # (the held-out part decides nothing: it is only recorded, for the learning curves).
    LR_PATIENCE, LR_SETTLE, LR_CHECK, LR_FACTOR = 1000, 100, 100, 0.5
    LR_MIN_FACTOR = 1e-2
    LR_SNR = 3  # signal-to-noise from which the loss counts as clearly falling
    CHECKPOINT_SECONDS = 60
    PAUSE_SECONDS = 60  # a longer gap within one epoch = the computer slept or the run was paused

    def __init__(self, features: list[str], hidden: int = 32, lr: float = 3e-3,
                 max_epochs: int = 1_000_000, patience: int = 1000, max_minutes: float = 30,
                 maxent_T: float = 0.0, maxent_points: int = 4096, fidelity: str = "cross_entropy",
                 maxent_min_age: int = 0, batch_size: int | None = None, regu_lambda: float = 0.0,
                 regu_age: bool = False, regu_curvature: bool = False, min_lr: float | None = None):
        self.features, self.hidden, self.lr = features, hidden, lr
        # min_lr: the lowest rate, fixed (None: LR_MIN_FACTOR x the starting rate). For a network
        # that starts at a lower rate but should still go down only as far as the others
        self.min_lr = min_lr
        # batch_size: people per optimiser step (minibatches; an epoch is one pass over all
        # training people). None, or at least the number of people: full batch (one step per epoch).
        self.batch_size = batch_size
        self.max_epochs, self.patience, self.max_minutes = max_epochs, patience, max_minutes
        # Maximum entropy: loss = cross-entropy - T x mean entropy of the predicted age-at-death
        # distribution over `maxent_points` random points of the input space (see
        # InputSpace), drawn afresh every epoch. The points are spread uniformly over every
        # input and the starting age, so every region counts the same, including regions
        # without data. The prior is the uniform distribution: no reference curve of any
        # kind. Narrowing a prediction costs T per nat of entropy given up, so it only happens
        # where the data pays for it. T = 0: plain cross-entropy. Stopping and the selected
        # model use the same loss on the training people.
        self.maxent_T, self.maxent_points = maxent_T, maxent_points
        # Regularised fit (Regu): loss = cross-entropy + lambda x input influence (see
        # input_influence) at the same random points: every input is pulled towards "no
        # influence on the risk", the age curve is left to the data. lambda = 0: none.
        self.regu_lambda = regu_lambda
        # regu_age: age is pulled too (its slope), like the other inputs; False = age curve free
        self.regu_age = regu_age
        # regu_curvature: pull the bends instead of the slopes, of every input and age (input_curvature)
        self.regu_curvature = regu_curvature
        # fidelity: training loss on the data (FIDELITY); stopping uses cross-entropy
        # (minus T x entropy) on the training people.
        # maxent_min_age: youngest starting age of the random maxent points.
        self.fidelity, self.maxent_min_age = fidelity, maxent_min_age
        self.init_from = None  # description of the starting point (set by fit)
        self.opt_state = None  # the optimiser's state at the kept (best) epoch, to continue training

    EVAL_CHUNK = 16384  # people per forward pass when only evaluating (GPU memory)

    @staticmethod
    def _snr(losses: list[float]) -> float:
        """Signal-to-noise of the fall of the loss: how fast it falls (the slope of a straight line
        through the averages of 10 blocks of epochs) in standard errors of that slope. Around 0: flat;
        below 0: rising. It grows with the number of epochs, so compare it for the same number only."""
        y = np.array([b.mean() for b in np.array_split(np.asarray(losses, float), 10)])
        x = np.arange(10) - 4.5
        slope = (x * y).sum() / (x ** 2).sum()
        rest = y - y.mean() - slope * x
        error = np.sqrt((rest ** 2).sum() / 8 / (x ** 2).sum())
        return float(-slope / error) if error > 0 else 0.0

    def _eval(self, X: torch.Tensor) -> torch.Tensor:
        """Hazards (n, N_BINS) of many people, in chunks, without gradients."""
        with torch.no_grad():
            return torch.cat([self.net(X[i:i + self.EVAL_CHUNK]) for i in range(0, len(X), self.EVAL_CHUNK)]
                             or [self.net(X)])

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
            person_weights: np.ndarray | None = None, resume: "NeuralSurvival | None" = None,
            monitor: pd.DataFrame | None = None, monitor_weights: np.ndarray | None = None,
            on_epoch=None, checkpoint=None, pause=None):
        """Train on people (`train`, optional column "source") and optionally on cells of counted
        deaths: columns features, age_idx, qx (deaths / exposure), exposure (person-years or
        births), source, and optionally cell_id. Rows with the same cell_id are one cell whose
        predicted risk is the MEAN of the rows' risks (e.g. one row per income decile when the
        counts have no income); without cell_id every row is its own cell.

        on_epoch: called after every epoch with its progress (epochs, seconds, loss and test: at
        the best epoch, now: the loss of this epoch, lr, wait: epochs since the best), for the overview of a run (vitacast.progress).
        checkpoint: a file that gets the complete state of the training every CHECKPOINT_SECONDS;
        if it exists, training goes on from there exactly as if it had never stopped.
        pause: called after every epoch; True = save the checkpoint and stop (raises Paused).

        Each cell weighs `cells_weight` x its exposure (binomial cross-entropy of its death
        count). Every source (each value of train["source"], or NHANES, and each cell source)
        has its own weight multiplier: with equal_pull every source pulls equally, otherwise
        every source gets a pull of at least `min_pull` (source_weights). The loss is divided by
        the weighted person-years (a per-person-year average). Stopping and the kept epoch use the
        training loss. monitor: people only recorded every epoch for the learning curves (the test
        set, with monitor_weights); then every training person is learned from. Without monitor,
        a held-out part (val_frac) of the training people is recorded instead.
        init: a trained NeuralSurvival to start from (e.g. an age-only network, see _start_from);
        None = from scratch.
        person_weights: one weight per row of `train` (e.g. pooled.population_weights: every
        person stands for that many people of the population); replaces the source multipliers
        (equal_pull, min_pull): with it, people weigh their own weight and cells their exposure.
        """
        torch.manual_seed(config.RANDOM_SEED)
        n_cell_ids = 0 if cells is None else int(cells["cell_id"].nunique() if "cell_id" in cells else len(cells))
        # The "va" people: only recorded (learning curves), never used for a decision
        is_val, cell_is_val = held_out(len(train), n_cell_ids, 0.0 if monitor is not None else val_frac)
        tr, va = train[~is_val], (train[is_val] if monitor is None else monitor)
        pw = None if person_weights is None else {
            "tr": np.asarray(person_weights, float)[~is_val],
            "va": np.asarray(person_weights, float)[is_val] if monitor is None
                  else np.asarray(monitor_weights if monitor_weights is not None else np.ones(len(monitor)), float)}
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
            cell_val = pd.Series(cell_is_val, index=per_cell.index)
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

            def total_loss(split: str, per_person: torch.Tensor, idx: torch.Tensor | None = None) -> torch.Tensor:
                """idx: the people of a minibatch (their sum scaled up to all people)."""
                c = C[split]
                h = cell_risk(split)
                bce = -(c["q"] * torch.log(h) + (1 - c["q"]) * torch.log(1 - h))
                w = c["w"] if idx is None else c["w"][idx] * (len(c["w"]) / len(idx))
                return ((w * per_person).sum() + (c["e"] * bce).sum()) / c["total_py"]
            nhanes_scale = float(C["tr"]["w"].sum()) / C["tr"]["total_py"]  # weight of one person-nat
        else:
            total_loss = lambda split, per_person, idx=None: per_person.mean()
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

        def people_fit(H: dict, Bs: dict, masks: dict) -> dict[str, float]:
            out = {}
            for split, label in (("tr", "train"), ("va", "val")):
                B = Bs[split]
                for s, m in masks.get(split, {}).items():
                    if m.any():
                        out[f"{s}|{label}"] = cross_entropy(H[split][m], *(b[m] for b in B)).item()
            return out
        # From scratch: random weights, output at the overall NHANES death rate per year of age
        rate = float(tr["died"].sum() / (tr[EXIT] - tr[ENTRY]).sum())
        self.net = HazardNet(len(self.features), self.hidden, float(np.log(rate / (1 - rate)))).to(DEVICE)
        if resume is not None:  # continue training a stored network (same inputs and data)
            init = resume
        if init is not None:
            self._start_from(init)
        self.init_from = init_label or ("pre-trained network" if init is not None else "from scratch")
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        if resume is not None and getattr(resume, "opt_state", None):  # Adam's running averages too:
            opt.load_state_dict(resume.opt_state)                    # no jump when training goes on
        # (Adam's state carries the learning rate reached so far, so a continued run keeps it)
        lr_min = getattr(self, "min_lr", None) or self.lr * self.LR_MIN_FACTOR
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
        lam = self.regu_lambda or 0.0
        # Input influence: which inputs are 0/1, and their standardised 0 and 1
        binary = space.binary
        lo_std, hi_std = (0 - space.mean) / space.std, (1 - space.mean) / space.std
        influence = lambda xp: input_influence(self.net, xp, binary, lo_std, hi_std,
                                               age=bool(getattr(self, "regu_age", False)),
                                               curvature=bool(getattr(self, "regu_curvature", False)))

        # Minibatches: shuffled every epoch. The trace (diagnostics) then uses a fixed sample of
        # the training people instead of all of them.
        n_tr = len(Xtr)
        batch = self.batch_size if self.batch_size and self.batch_size < n_tr else None
        gen = torch.Generator(device=DEVICE).manual_seed(config.RANDOM_SEED)
        if batch:
            sub = torch.randperm(n_tr, generator=gen, device=DEVICE)[:50_000].sort().values
            Xs, Bs = Xtr[sub], tuple(b[sub] for b in Btr)
            masks_s = {"tr": {s: m[sub] for s, m in people_masks["tr"].items()}} if people_masks else {}
        else:
            Xs, Bs, masks_s = Xtr, Btr, {"tr": people_masks["tr"]} if people_masks else {}
        if people_masks:
            masks_s["va"] = people_masks["va"]

        # The usual case (people only, full batch, cross-entropy): the fast loss, same value
        fast = cells is None and batch is None and fit_loss is cross_entropy
        observed = {"tr": ObservedLoss(self.net, Xtr, Btr), "va": ObservedLoss(self.net, Xva, Bva)} if fast else {}

        def fast_step(data_loss: torch.Tensor | None) -> None:
            """One optimiser step on all training people. data_loss: their cross-entropy with the
            current weights, already computed at the end of the previous epoch (None: not yet)."""
            opt.zero_grad()
            loss = observed["tr"](self.net) if data_loss is None else data_loss
            if self.maxent_T > 0:
                loss = loss - self.maxent_T * points_entropy(self.net, *space.sample(self.maxent_points))
            if lam > 0:
                loss = loss + lam * influence(space.sample(self.maxent_points)[0])
            loss.backward()
            opt.step()

        def step(idx: torch.Tensor | None) -> tuple[float, torch.Tensor | None]:
            """One optimiser step on these training people (None: all). Returns the loss and,
            for a full batch, the hazards (reused by the trace)."""
            opt.zero_grad()
            H = self.net(Xtr if idx is None else Xtr[idx])
            B = Btr if idx is None else tuple(b[idx] for b in Btr)
            nll = cross_entropy(H, *B, per_person=True)
            fit = nll if fit_loss is cross_entropy else fit_loss(H, *B, per_person=True)
            loss = total_loss("tr", fit, idx)
            if self.maxent_T > 0:
                xp, ap = space.sample(self.maxent_points)
                loss = loss - self.maxent_T * nhanes_scale * death_age_entropy(self.net(xp), ap)
            if lam > 0:
                xp, _ = space.sample(self.maxent_points)
                loss = loss + lam * nhanes_scale * influence(xp)
            loss.backward()
            opt.step()
            return loss.item(), (H.detach() if idx is None else None)

        def epoch_loss(split: str, X: torch.Tensor, B: tuple, penalty: torch.Tensor | float) -> tuple[float, torch.Tensor]:
            """The training objective on all people of a split, with the current network (in
            chunks of people): cross-entropy (- T x entropy at the fixed random points). Returns
            it and the cross-entropy per person (fast: their mean; for the training people with its
            gradient, so that the next step does not compute it again)."""
            if fast:
                with torch.set_grad_enabled(split == "tr"):
                    nll = observed[split](self.net)
                out = nll.detach()
            else:
                c = self.EVAL_CHUNK
                nll = torch.cat([cross_entropy(self.net(X[i:i + c]), *(b[i:i + c] for b in B), per_person=True)
                                 for i in range(0, len(X), c)])
                out = total_loss(split, nll)
            return (out + penalty).item(), nll

        def fixed_penalty() -> torch.Tensor | float:
            """The part of the loss at the fixed random points: the same for both splits."""
            out = 0.0
            if self.maxent_T > 0:  # entropy counts as good, as in training
                out = out - self.maxent_T * nhanes_scale * points_entropy(self.net, *val_points)
            if lam > 0:  # influence counts as bad, as in training
                out = out + lam * nhanes_scale * influence(val_points[0])
            return out

        best, best_state, best_opt, wait, self.history = float("inf"), None, None, 0, []
        self.best_heldout = float("nan")
        self.trace = []  # every few epochs: NHANES cross-entropy (train/val) and fit per cell source
        self.stop_reason, self.best_epoch = "maximum number of epochs", 0
        first, seconds_before = 0, 0.0
        snr = None  # of the latest LR_PATIENCE epochs, for the overview
        at_rate = 0  # epochs at the current learning rate
        if resume is not None:  # go on where `resume` stopped: its curves, epochs and best so far
            first, seconds_before = resume.epochs_run, resume.seconds or 0.0
            self.history, self.trace = list(resume.history), list(resume.trace)
            # best training loss so far (older networks stopped on the held-out loss: start afresh)
            best, self.best_epoch = getattr(resume, "best_train", None) or float("inf"), resume.best_epoch
            self.best_heldout = resume.best_val
            best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
            best_opt = copy.deepcopy(opt.state_dict())
            self.init_from = resume.init_from
        # Training time: the epochs added up, without the gaps in which the computer slept or the
        # RAM guard paused the run (PAUSE_SECONDS, and far longer than the average epoch)
        active, begin = 0.0, first
        if checkpoint is not None and checkpoint.exists():
            c = torch.load(checkpoint, map_location=DEVICE, weights_only=False)
            self.net.load_state_dict(c["net"])
            opt.load_state_dict(c["opt"])
            best, best_state, best_opt = c["best"], c["best_state"], c["best_opt"]
            wait = c["next_epoch"] - 1 - c["best_epoch"]  # epochs since the best one
            self.best_epoch, self.best_heldout = c["best_epoch"], c["best_heldout"]
            self.history, self.trace = c["history"], c["trace"]
            at_rate = c.get("at_rate", 0)
            self.lr = c.get("start_lr", self.lr)  # the rate this network really started at
            first, begin, active, seconds_before = c["first"], c["next_epoch"], c["active"], c["seconds_before"]
            gen.set_state(c["gen"].cpu())
            space.gen.set_state(c["space_gen"].cpu())
            print(f"[neural] going on from the checkpoint at epoch {begin} ({active / 60:.1f} min)", flush=True)

        def save_checkpoint(next_epoch: int) -> None:
            tmp = checkpoint.with_suffix(".tmp")
            torch.save({"net": self.net.state_dict(), "opt": opt.state_dict(), "best": best,
                        "best_state": best_state, "best_opt": best_opt,
                        "best_epoch": self.best_epoch, "best_heldout": self.best_heldout,
                        "history": self.history, "trace": self.trace, "first": first,
                        "next_epoch": next_epoch, "at_rate": at_rate, "start_lr": self.lr, "active": active, "seconds_before": seconds_before,
                        "gen": gen.get_state(), "space_gen": space.gen.get_state()}, tmp)
            os.replace(tmp, checkpoint)
        data_loss = None  # fast: the training people's cross-entropy with the current weights
        t_last = t_saved = time.perf_counter()
        for epoch in range(begin, first + self.max_epochs):
            now = time.perf_counter()
            gap, t_last = now - t_last, now
            if gap > self.PAUSE_SECONDS and epoch - first > 1 and gap > 20 * active / (epoch - first - 1):
                print(f"[neural] paused for {gap / 60:.1f} min around epoch {epoch} (not counted)", flush=True)
            else:
                active += gap
            if active > 60 * self.max_minutes:  # time budget
                print(f"[neural] time limit of {self.max_minutes:g} min reached at epoch {epoch}")
                self.stop_reason = f"time limit ({self.max_minutes:g} min)"
                break
            if self.history and (epoch % 2000 == 0 or (self.batch_size and epoch % 10 == 0)):
                print(f"[neural] epoch {epoch}: train {self.history[-1][0]:.6f}  val {self.history[-1][1]:.6f}"
                      f"  ({active / 60:.1f} min)", flush=True)
            self.net.train()
            if batch:  # one pass over all training people, in shuffled minibatches
                order = torch.randperm(n_tr, generator=gen, device=DEVICE)
                for i in range(0, n_tr, batch):
                    step(order[i:i + batch])
                H_tr = None
            elif fast:
                H_tr = self._eval(Xtr) if epoch % 10 == 0 else None  # only the trace needs every age
                fast_step(data_loss)
            else:
                _, H_tr = step(None)

            self.net.eval()
            with torch.no_grad():
                # Both losses the same way, after the epoch, on ALL people of their split: training
                # (what it learns from) and held out (for early stopping). The losses of the steps
                # during the epoch are not used: they come from part of the people (a minibatch)
                # while the network is still changing, so they jump from epoch to epoch.
                penalty = fixed_penalty()
                loss, data_loss = epoch_loss("tr", Xtr, Btr, penalty)
                val, nll_va = epoch_loss("va", Xva, Bva, penalty)
                nhanes_va = nll_va.mean()
                if epoch % (1 if batch else 10) == 0:  # minibatch epochs are long: every epoch
                    H_s = H_tr if H_tr is not None else self._eval(Xs)
                    H_va = self._eval(Xva)
                    self.trace.append({"epoch": epoch,
                                       "nhanes_train": cross_entropy(H_s, *Bs).item(),
                                       "nhanes_val": nhanes_va.item(),
                                       "nhanes_entropy": death_age_entropy(H_s, Bs[0]).item(),
                                       "nhanes_kl": population_kl(H_s, Bs[0]).item(),
                                       "space_entropy": death_age_entropy(self.net(trace_points[0]),
                                                                          trace_points[1]).item(),
                                       "input_influence": influence(trace_points[0]).item(),
                                       **source_fit(), **people_fit({"tr": H_s, "va": H_va},
                                                                    {"tr": Bs, "va": Bva}, masks_s)})
            # (training loss, test loss, penalty): the penalty (- T x entropy + lambda x curvature at
            # the fixed points) is in both losses, so loss - penalty is the cross-entropy
            self.history.append((loss, val, float(penalty)))
            if self.trace and self.trace[-1]["epoch"] == epoch:
                self.trace[-1]["lr"] = opt.param_groups[0]["lr"]
            lr = opt.param_groups[0]["lr"]
            # Stopping and selection on the TRAINING loss. Every new lowest value counts, however
            # small: a slow descent is not a stall
            if loss < best:
                best, wait, self.best_epoch, self.best_heldout = loss, 0, epoch, val
                best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
                best_opt = copy.deepcopy(opt.state_dict())  # stays with the weights it belongs to
            else:
                wait += 1
            at_rate += 1
            own = at_rate - self.LR_SETTLE  # epochs at this rate that count
            judge = own >= self.LR_PATIENCE and own % self.LR_CHECK == 0
            if len(self.history) >= self.LR_PATIENCE and (judge or epoch % 10 == 0):
                snr = self._snr([h[0] for h in self.history[-self.LR_PATIENCE:]])
            if judge:
                new = lr if snr >= self.LR_SNR else max(lr * self.LR_FACTOR, lr_min)
                print(f"[neural] epoch {epoch}: SNR {snr:.1f}, learning rate {lr:.2e} -> {new:.2e}", flush=True)
                if new == lr == lr_min and own >= self.patience:  # as low as it goes: still falling?
                    last = self._snr([h[0] for h in self.history[-self.patience:]])
                    if last < self.LR_SNR:
                        self.stop_reason = (f"training loss no longer falling (signal-to-noise {last:.1f} over "
                                            f"{self.patience} epochs at the lowest learning rate, {lr:.2g})")
                        break
                if new != lr:
                    at_rate = 0
                    for g in opt.param_groups:
                        g["lr"] = new
            if on_epoch is not None:
                on_epoch(epochs=epoch + 1, seconds=seconds_before + active, loss=best, test=self.best_heldout, now=loss,
                         lr=opt.param_groups[0]["lr"], wait=epoch - self.best_epoch, snr=snr)
            if checkpoint is not None:
                stop = pause is not None and pause()
                if stop or time.perf_counter() - t_saved > self.CHECKPOINT_SECONDS:
                    save_checkpoint(epoch + 1)
                    t_saved = time.perf_counter()
                if stop:
                    raise Paused(f"paused after epoch {epoch}")
        self.net.load_state_dict(best_state)
        to_cpu = lambda o: ({k: to_cpu(v) for k, v in o.items()} if isinstance(o, dict)
                            else o.cpu() if torch.is_tensor(o) else o)
        self.opt_state = to_cpu(best_opt)
        # best_train: training loss of the kept network (what stopping uses); best_val: its held-out
        # loss, for the report
        self.epochs_run, self.best_train, self.best_val = epoch + 1, best, self.best_heldout
        self.seconds = seconds_before + active
        self.n_params = sum(p.numel() for p in self.net.parameters())
        return self

    # Everything a fitted model needs besides the network weights (training cells are not
    # stored: the caller sets .cells again, see scripts/train_neural.py)
    _SAVED = ["features", "hidden", "lr", "batch_size", "max_epochs", "patience", "max_minutes", "maxent_T", "maxent_points", "fidelity", "maxent_min_age", "regu_lambda", "regu_age", "regu_curvature", "min_lr",
              "init_from", "mean", "std", "n_cells", "source_shares", "source_multipliers", "source_units", "history", "trace",
              "stop_reason", "best_epoch", "epochs_run", "best_val", "best_train", "seconds", "n_params", "opt_state"]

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
        return self._eval(self._x(df)).cpu().numpy()
