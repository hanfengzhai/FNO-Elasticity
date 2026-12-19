from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, TensorDataset

from fno_elasticity.config import FnoElasticityConfig
from fno_elasticity.data import FieldNormalizer
from fno_elasticity.losses import RelativeLpLoss
from fno_elasticity.models import FNO2d


@dataclass
class EpochMetrics:
    epoch: int
    train_rel_l2: float
    eval_rel_l2: float


class CompositeTrainer:
    """Train and evaluate 2D FNO elasticity models with standard PyTorch Adam."""

    def __init__(self, config: FnoElasticityConfig) -> None:
        config.validate()
        self.config = config
        self.device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if config.device == "auto"
            else torch.device(config.device)
        )
        torch.manual_seed(config.seed)
        self.model = FNO2d(config.modes1, config.modes2, config.width, padding=config.padding).to(self.device)
        self.loss_fn = RelativeLpLoss(p=2, size_average=False)
        self.x_norm: FieldNormalizer | None = None
        self.y_norm: FieldNormalizer | None = None

    def fit(
        self,
        x_train: torch.Tensor,
        y_train: torch.Tensor,
        x_eval: torch.Tensor,
        y_eval: torch.Tensor,
    ) -> list[EpochMetrics]:
        self.x_norm = FieldNormalizer(x_train, enabled=self.config.normalize).to(self.device)
        self.y_norm = FieldNormalizer(y_train, enabled=self.config.normalize).to(self.device)

        x_tr = self.x_norm.encode(x_train.to(self.device))
        y_tr = self.y_norm.encode(y_train.to(self.device))
        x_ev = self.x_norm.encode(x_eval.to(self.device))
        y_ev = y_eval.to(self.device)

        train_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=self.config.batch_size, shuffle=True)
        eval_loader = DataLoader(TensorDataset(x_ev, y_ev), batch_size=self.config.batch_size, shuffle=False)

        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=self.config.step_size, gamma=self.config.gamma
        )

        history: list[EpochMetrics] = []
        n_train = max(len(x_tr), 1)
        n_eval = max(len(x_ev), 1)

        for ep in range(self.config.epochs):
            self.model.train()
            train_err = 0.0
            for xb, yb in train_loader:
                optimizer.zero_grad()
                pred = self.model(xb).squeeze(-1)
                pred_phys = self.y_norm.decode(pred)
                target_phys = self.y_norm.decode(yb)
                loss = self.loss_fn(pred_phys, target_phys)
                loss.backward()
                optimizer.step()
                train_err += float(loss.detach().cpu().item())
            scheduler.step()

            self.model.eval()
            eval_err = 0.0
            with torch.no_grad():
                for xb, yb in eval_loader:
                    pred = self.y_norm.decode(self.model(xb).squeeze(-1))
                    eval_err += float(self.loss_fn(pred, yb).cpu().item())

            history.append(EpochMetrics(ep, train_err / n_train, eval_err / n_eval))
        return history

    def predict(self, x_input: torch.Tensor) -> torch.Tensor:
        if self.x_norm is None or self.y_norm is None:
            raise ValueError("Model must be fitted before predict")
        self.model.eval()
        with torch.no_grad():
            x_enc = self.x_norm.encode(x_input.to(self.device))
            out = self.model(x_enc).squeeze(-1)
            return self.y_norm.decode(out).cpu()
