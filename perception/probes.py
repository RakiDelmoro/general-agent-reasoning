"""Closed-form ridge and fixed random-ReLU-feature ridge probes (zero backpropagation).

All models are plain Python classes holding tensors inside torch.no_grad().
Input standardization is fitted strictly on training features before any
linear readout or fixed random-ReLU projection.
"""
from __future__ import annotations

import torch


class CosineKNNProbe:
    """Closed-form non-parametric cosine-distance k-NN regressor / classifier (no backprop).

    Queries and stored training vectors are L2-normalized; distance = 1 - dot(q, x).
    Uniform average of the k nearest stored training targets. k is selected on Validation.
    """

    def __init__(self, k: int = 50, device: str = "cuda"):
        if int(k) < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        self.k = int(k)
        self.device = torch.device(device)
        self.x_train_unit: torch.Tensor | None = None
        self.y_train: torch.Tensor | None = None

    @staticmethod
    def _normalize(x: torch.Tensor) -> torch.Tensor:
        return x / (torch.linalg.vector_norm(x, dim=-1, keepdim=True) + 1e-12)

    @torch.no_grad()
    def fit(self, x_train, y_train) -> "CosineKNNProbe":
        x = torch.as_tensor(x_train, dtype=torch.float32, device=self.device)
        y = torch.as_tensor(y_train, dtype=torch.float32, device=self.device)
        if x.ndim != 2 or y.ndim not in (1, 2):
            raise ValueError(f"Expected x 2D and y 1D/2D, got {tuple(x.shape)} {tuple(y.shape)}")
        if x.shape[0] != y.shape[0] or x.shape[0] == 0:
            raise ValueError("x_train and y_train must have equal non-zero sample count")
        if not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise ValueError("Non-finite values in training data")
        self.x_train_unit = self._normalize(x).clone()
        self.y_train = (y.reshape(-1, 1) if y.ndim == 1 else y).clone()
        return self

    @torch.no_grad()
    def predict(self, x, k: int | None = None, batch_size: int = 512) -> torch.Tensor:
        if self.x_train_unit is None or self.y_train is None:
            raise RuntimeError("CosineKNNProbe.predict called before fit/load_state_dict")
        k_eff = int(k if k is not None else self.k)
        if k_eff < 1 or k_eff > self.x_train_unit.shape[0]:
            raise ValueError(f"k={k_eff} out of range for {self.x_train_unit.shape[0]} stored vectors")
        q = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        outs = []
        for s in range(0, q.shape[0], batch_size):
            qb = self._normalize(q[s : s + batch_size])
            dist = 1.0 - (qb @ self.x_train_unit.T)  # [b, N_train]
            top_d, top_i = torch.topk(dist, k=k_eff, dim=1, largest=False)
            pred = self.y_train[top_i].mean(dim=1)  # [b, targets]
            outs.append(pred)
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def predict_multi_k(self, x, k_list: tuple[int, ...] = (10, 50, 200), batch_size: int = 512) -> dict[int, torch.Tensor]:
        """Single top-max(k) pass returning predictions for every k in k_list (exact prefix means)."""
        if self.x_train_unit is None or self.y_train is None:
            raise RuntimeError("CosineKNNProbe.predict_multi_k called before fit/load_state_dict")
        ks = sorted(set(int(k) for k in k_list))
        k_max = max(ks)
        if ks[0] < 1 or k_max > self.x_train_unit.shape[0]:
            raise ValueError(f"k_list {ks} out of range for {self.x_train_unit.shape[0]} stored vectors")
        q = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        acc: dict[int, list[torch.Tensor]] = {k: [] for k in ks}
        for s in range(0, q.shape[0], batch_size):
            qb = self._normalize(q[s : s + batch_size])
            dist = 1.0 - (qb @ self.x_train_unit.T)
            _, top_i = torch.topk(dist, k=k_max, dim=1, largest=False)
            gathered = self.y_train[top_i]  # [b, k_max, T]
            csum = torch.cumsum(gathered, dim=1)
            for k in ks:
                acc[k].append(csum[:, k - 1, :] / float(k))
        return {k: torch.cat(v, dim=0) for k, v in acc.items()}

    def state_dict(self) -> dict:
        if self.x_train_unit is None or self.y_train is None:
            raise RuntimeError("Cannot serialize unfitted CosineKNNProbe")
        return {
            "k": int(self.k),
            "x_train_unit": self.x_train_unit.detach().cpu(),
            "y_train": self.y_train.detach().cpu(),
        }

    def load_state_dict(self, sd: dict) -> None:
        self.k = int(sd["k"])
        self.x_train_unit = sd["x_train_unit"].to(device=self.device, dtype=torch.float32).clone()
        self.y_train = sd["y_train"].to(device=self.device, dtype=torch.float32).clone()


class FeatureStandardizer:
    """Train-fitted mean/std standardizer with variance floor for constant columns."""

    def __init__(self, std_floor: float = 1e-4):
        self.std_floor = float(std_floor)
        self.mean: torch.Tensor | None = None
        self.scale: torch.Tensor | None = None

    def fit(self, x_train: torch.Tensor) -> "FeatureStandardizer":
        self.mean = x_train.mean(dim=0).clone()
        std = x_train.std(dim=0, unbiased=False)
        self.scale = torch.clamp(std, min=self.std_floor).clone()
        return self

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        if self.mean is None or self.scale is None:
            raise RuntimeError("FeatureStandardizer must be fitted on training data before transform")
        return (x - self.mean) / self.scale


class ClosedFormRidgeProbe:
    """Closed-form ridge probe on train-standardized features (linear or frozen random-ReLU features).

    Input x is standardized on training data first (so RFF projection geometry is
    scale-matched across representations). A bias column is appended and left
    unpenalized by solving for centered targets and re-centering predictions.
    `alpha = lambda_rel * n_train` comes from the validation-selected lambda_rel.
    """

    def __init__(
        self,
        kind: str = "linear",
        hidden_units: int = 512,
        seed: int = 0,
        lambda_rel: float = 0.1,
        device: str = "cuda",
    ):
        if kind not in ("linear", "rff"):
            raise ValueError(f"kind must be 'linear' or 'rff', got {kind!r}")
        self.kind = kind
        self.hidden_units = int(hidden_units)
        self.seed = int(seed)
        self.lambda_rel = float(lambda_rel)
        self.device = torch.device(device)
        self.input_std: FeatureStandardizer | None = None
        self.W_r: torch.Tensor | None = None
        self.b_r: torch.Tensor | None = None
        self.W_out: torch.Tensor | None = None
        self.y_mean: torch.Tensor | None = None
        self.basis_mean: torch.Tensor | None = None
        self.n_features_in: int | None = None
        self.head_param_count: int | None = None

    def _basis(self, x_std: torch.Tensor) -> torch.Tensor:
        if self.kind == "rff":
            return torch.relu(x_std @ self.W_r + self.b_r)
        return x_std

    def _basis_matrix(self, x: torch.Tensor) -> torch.Tensor:
        assert self.input_std is not None
        return self._basis(self.input_std.transform(x))

    @torch.no_grad()
    def fit(self, x_train, y_train) -> "ClosedFormRidgeProbe":
        x = torch.as_tensor(x_train, dtype=torch.float32, device=self.device)
        y = torch.as_tensor(y_train, dtype=torch.float32, device=self.device)
        if y.dim() == 1:
            y = y.unsqueeze(1)
        n = x.shape[0]
        if n == 0:
            raise ValueError("Cannot fit probe on zero training samples")
        self.n_features_in = int(x.shape[1])
        self.input_std = FeatureStandardizer(std_floor=1e-4).fit(x)

        if self.kind == "rff":
            g = torch.Generator(device="cpu").manual_seed(self.seed)
            self.W_r = (torch.randn((self.n_features_in, self.hidden_units), generator=g) / (self.n_features_in ** 0.5)).to(self.device)
            self.b_r = torch.randn((self.hidden_units,), generator=g).to(self.device)

        phi = self._basis_matrix(x)
        # Exact unpenalized-intercept ridge: center BOTH basis and targets on train means.
        self.basis_mean = phi.mean(dim=0).clone()
        self.y_mean = y.mean(dim=0).clone()
        dmat = phi - self.basis_mean
        yc = y - self.y_mean
        d = dmat.shape[1]
        gram = dmat.T @ dmat
        reg = torch.eye(d, dtype=torch.float32, device=self.device) * (self.lambda_rel * float(n))
        self.W_out = torch.linalg.solve(gram + reg, dmat.T @ yc)
        self.head_param_count = int((d + 1) * y.shape[1])  # weights + explicit unpenalized intercept scalars
        return self

    @torch.no_grad()
    def predict(self, x, batch_size: int = 8192) -> torch.Tensor:
        if self.W_out is None or self.input_std is None or self.y_mean is None:
            raise RuntimeError("Probe must be fitted before predict")
        assert self.basis_mean is not None
        x = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        outs = []
        for s in range(0, x.shape[0], batch_size):
            chunk = x[s : s + batch_size]
            pred = (self._basis_matrix(chunk) - self.basis_mean) @ self.W_out + self.y_mean
            outs.append(pred)
        return torch.cat(outs, dim=0)

    def state_dict(self) -> dict:
        return {
            "kind": self.kind, "hidden_units": self.hidden_units, "seed": self.seed,
            "lambda_rel": self.lambda_rel, "n_features_in": self.n_features_in,
            "input_mean": self.input_std.mean, "input_scale": self.input_std.scale,
            "W_r": self.W_r, "b_r": self.b_r, "W_out": self.W_out, "y_mean": self.y_mean,
            "basis_mean": self.basis_mean, "head_param_count": self.head_param_count,
        }

    def load_state_dict(self, sd: dict) -> None:
        self.kind = sd["kind"]
        self.hidden_units = int(sd["hidden_units"])
        self.seed = int(sd["seed"])
        self.lambda_rel = float(sd["lambda_rel"])
        self.n_features_in = int(sd["n_features_in"])
        self.input_std = FeatureStandardizer()
        self.input_std.mean = sd["input_mean"].to(self.device)
        self.input_std.scale = sd["input_scale"].to(self.device)
        self.W_r = None if sd["W_r"] is None else sd["W_r"].to(self.device)
        self.b_r = None if sd["b_r"] is None else sd["b_r"].to(self.device)
        self.W_out = sd["W_out"].to(self.device)
        self.y_mean = sd["y_mean"].to(self.device)
        self.basis_mean = sd["basis_mean"].to(self.device)
        self.head_param_count = int(sd["head_param_count"])
