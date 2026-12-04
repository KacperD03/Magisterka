"""Skrypt CLI do uruchamiania eksperymentów Deep RL (DQN i A2C) z plików YAML."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml

from stoch_opt.tasks.rl.a2c import A2CConfig, A2CTrainer
from stoch_opt.tasks.rl.dqn import DQNConfig, DQNTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Uruchamianie eksperymentów Deep RL (DQN / A2C).")
    parser.add_argument("--config", type=str, required=True, help="Ścieżka do pliku YAML.")
    parser.add_argument("--env-id", type=str, default=None, help="Nadpisz identyfikator środowiska Gymnasium.")
    parser.add_argument("--optimizer", type=str, default=None, help="Nadpisz nazwę optymalizatora.")
    parser.add_argument("--seed", type=int, default=None, help="Nadpisz losowe ziarno.")
    parser.add_argument("--total-steps", type=int, default=None, help="Nadpisz liczbę kroków środowiska.")
    parser.add_argument("--device", type=str, default=None, help="Urządzenie (cpu / cuda).")
    parser.add_argument("--out", type=str, default="results/rl", help="Katalog wyjściowy.")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.env_id is not None:
        cfg["env_id"] = args.env_id
    if args.optimizer is not None:
        if args.optimizer.lower().strip() != str(cfg.get("optimizer_name", "")).lower().strip():
            cfg["optimizer_cfg"] = {}
        cfg["optimizer_name"] = args.optimizer
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.total_steps is not None:
        cfg["total_steps"] = args.total_steps
    if args.device is not None:
        cfg["device"] = args.device
    cfg.setdefault("device", "cuda" if torch.cuda.is_available() else "cpu")

    algo = cfg.pop("algo", "dqn").lower()
    if "hidden_dims" in cfg:
        cfg["hidden_dims"] = tuple(cfg["hidden_dims"])

    if algo == "dqn":
        trainer = DQNTrainer(DQNConfig(**cfg))
    elif algo == "a2c":
        trainer = A2CTrainer(A2CConfig(**cfg))
    else:
        raise ValueError(f"Nieznany algorytm RL: {algo}. Obsługiwane: dqn, a2c.")

    records = trainer.train()
    env_clean = cfg["env_id"].replace("/", "_")
    stem = f"{algo}_{env_clean}_{cfg['optimizer_name']}_seed{cfg['seed']}"
    json_path, csv_path = trainer.logger.save(args.out, stem=stem)

    if records:
        tail = records[-min(10, len(records)) :]
        avg_ret = sum(r["episode_return"] for r in tail) / len(tail)
        print(
            f"[{stem}] episodes={len(records)} avg_last10_return={avg_ret:.2f} "
            f"IFO={records[-1]['ifo_samples']} time={records[-1]['wall_time_s']:.2f}s -> {csv_path} ({json_path})"
        )
    else:
        print(f"[{stem}] Zakończono przed końcem pierwszego epizodu -> {json_path}")


if __name__ == "__main__":
    main()
