from __future__ import annotations

import argparse
import json
from pathlib import Path

from fno_elasticity.config import FnoElasticityConfig
from fno_elasticity.data import MatFieldReader
from fno_elasticity.trainer import CompositeTrainer


class FnoElasticityRunner:
    """Unified CLI replacing the legacy resolution-specific composite scripts."""

    @staticmethod
    def build_parser() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(description="Train 2D FNO for composite elasticity.")
        parser.add_argument("--data", type=Path, required=True, help="Path to MAT dataset containing xdata and sdata")
        parser.add_argument("--x-field", default="xdata")
        parser.add_argument("--y-field", default="sdata")
        parser.add_argument("--ntrain", type=int, default=75)
        parser.add_argument("--neval", type=int, default=25)
        parser.add_argument("--modes", type=int, default=16)
        parser.add_argument("--width", type=int, default=32)
        parser.add_argument("--epochs", type=int, default=10)
        parser.add_argument("--batch-size", type=int, default=5)
        parser.add_argument("--normalize", action="store_true")
        parser.add_argument("--device", default="auto")
        return parser

    def execute(self, args: argparse.Namespace) -> dict[str, float]:
        reader = MatFieldReader(args.data)
        x_all = reader.read_field(args.x_field, to_torch=True)
        y_all = reader.read_field(args.y_field, to_torch=True)
        x_train, y_train = x_all[: args.ntrain], y_all[: args.ntrain]
        x_eval = x_all[args.ntrain : args.ntrain + args.neval]
        y_eval = y_all[args.ntrain : args.ntrain + args.neval]

        cfg = FnoElasticityConfig(
            modes1=args.modes,
            modes2=args.modes,
            width=args.width,
            batch_size=args.batch_size,
            epochs=args.epochs,
            normalize=args.normalize,
            device=args.device,
        )
        trainer = CompositeTrainer(cfg)
        hist = trainer.fit(x_train, y_train, x_eval, y_eval)
        return {
            "params": float(trainer.model.count_parameters()),
            "initial_train_rel_l2": hist[0].train_rel_l2 if hist else 0.0,
            "final_train_rel_l2": hist[-1].train_rel_l2 if hist else 0.0,
            "final_eval_rel_l2": hist[-1].eval_rel_l2 if hist else 0.0,
        }


if __name__ == "__main__":
    runner = FnoElasticityRunner()
    parsed = runner.build_parser().parse_args()
    summary = runner.execute(parsed)
    print(json.dumps(summary, indent=2))
