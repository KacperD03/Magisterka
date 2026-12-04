"""Generator wykresów w jakości akademickiej (300 DPI PNG + PDF) na 3 osiach: epoki/kroki, IFO, czas.

Użycie:
    python scripts/plot_results.py --results-dir results --out-dir docs/results/figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PALETTE = {
    "sgd": "#7f7f7f",
    "adam": "#1f77b4",
    "adamw": "#17becf",
    "rmsprop": "#8c564b",
    "prox_dlmlbfgs": "#d62728",
    "dlmlbfgs": "#ff7f0e",
    "ponos": "#2ca02c",
    "sls": "#bcbd22",
    "mbcg_dp": "#9467bd",
    "ml_bfgs": "#e377c2",
    "scg_adam": "#000080",
    "multibatch_lbfgs": "#a0522d",
}

LABELS = {
    "sgd": "SGD+Mom",
    "adam": "Adam",
    "adamw": "AdamW",
    "rmsprop": "RMSProp",
    "prox_dlmlbfgs": "Prox-DLmLBFGS",
    "dlmlbfgs": "DLmLBFGS",
    "ponos": "PoNoS",
    "sls": "Armijo SLS",
    "mbcg_dp": "MBCG-DP (FR)",
    "ml_bfgs": "mL-BFGS",
    "scg_adam": "SCG-Adam",
    "multibatch_lbfgs": "MultiBatch L-BFGS",
}


def _style_ax(ax: plt.Axes, title: str, xlabel: str, ylabel: str, log_y: bool = False) -> None:
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    if log_y:
        ax.set_yscale("log")
    ax.grid(True, linestyle="--", alpha=0.35)


def _save_fig(fig: plt.Figure, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}.png", dpi=220, bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_sanity(sanity_dir: Path, out_dir: Path) -> None:
    if not sanity_dir.exists():
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, (prob, title) in zip(
        axes,
        [("quadratic_cond50", "Funkcja kwadratowa (cond=50, d=20)"), ("rosenbrock_2d", "Funkcja Rosenbrocka (2D, niewypukła)")],
        strict=True,
    ):
        for csv_path in sorted(sanity_dir.glob(f"{prob}_*.csv")):
            opt = csv_path.stem.removeprefix(f"{prob}_")
            df = pd.read_csv(csv_path)
            y = df["loss"].clip(lower=1e-12)
            ax.plot(
                df["iter"],
                y,
                label=LABELS.get(opt, opt),
                color=PALETTE.get(opt),
                linewidth=1.8,
            )
        _style_ax(ax, title, "Iteracja", "Wartość funkcji celu f(x) [skala log]", log_y=True)
        ax.legend(fontsize=8, ncol=2)
    _save_fig(fig, out_dir, "ch4_sanity_checks")


def _load_grouped_supervised(task_dir: Path, prefix: str) -> dict[str, list[pd.DataFrame]]:
    groups: dict[str, list[pd.DataFrame]] = {}
    for csv_path in sorted(task_dir.glob(f"{prefix}_*_seed*.csv")):
        stem = csv_path.stem.removeprefix(f"{prefix}_")
        opt = stem.rsplit("_seed", 1)[0]
        groups.setdefault(opt, []).append(pd.read_csv(csv_path))
    return groups


def plot_supervised_3axes(
    task_dir: Path,
    prefix: str,
    title_prefix: str,
    metric_label: str,
    out_dir: Path,
    out_name: str,
    log_loss: bool = True,
) -> None:
    groups = _load_grouped_supervised(task_dir, prefix)
    if not groups:
        return

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2))
    x_specs = [
        ("epoch", "Epoka", "Epoki"),
        ("ifo_samples", "Koszt obliczeniowy (IFO — wywołania gradientu)", "IFO"),
        ("wall_time_s", "Czas zegarowy [s]", "Czas [s]"),
    ]
    y_specs = [
        ("train_loss", "Strata treningowa", log_loss),
        ("test_metric", metric_label, False),
    ]

    for r_idx, (y_col, y_lbl, is_log) in enumerate(y_specs):
        for c_idx, (x_col, x_lbl, x_short) in enumerate(x_specs):
            ax = axes[r_idx, c_idx]
            for opt, dfs in groups.items():
                color = PALETTE.get(opt)
                label = LABELS.get(opt, opt)
                if x_col == "epoch":
                    mat = np.stack([df[y_col].to_numpy(dtype=float) for df in dfs], axis=0)
                    xs = dfs[0]["epoch"].to_numpy(dtype=float)
                    mean_y = np.nanmean(mat, axis=0)
                    std_y = np.nanstd(mat, axis=0)
                    if is_log:
                        mean_y = np.clip(mean_y, 1e-12, None)
                    ax.plot(xs, mean_y, label=label, color=color, linewidth=1.8)
                    if len(dfs) > 1:
                        lo = np.maximum(mean_y - std_y, mean_y * 0.5) if is_log else mean_y - std_y
                        hi = mean_y + std_y
                        ax.fill_between(xs, lo, hi, color=color, alpha=0.14)
                else:
                    x_mat = np.stack([df[x_col].to_numpy(dtype=float) for df in dfs], axis=0)
                    y_mat = np.stack([df[y_col].to_numpy(dtype=float) for df in dfs], axis=0)
                    mean_y = np.nanmean(y_mat, axis=0)
                    if is_log:
                        mean_y = np.clip(mean_y, 1e-12, None)
                    ax.plot(
                        np.nanmean(x_mat, axis=0),
                        mean_y,
                        label=label,
                        color=color,
                        linewidth=1.8,
                    )
            _style_ax(ax, f"{y_lbl} vs {x_short}", x_lbl, y_lbl, log_y=is_log)
            if x_col == "ifo_samples":
                ax.xaxis.set_major_locator(plt.MaxNLocator(5))
            if r_idx == 0 and c_idx == 0:
                ax.legend(fontsize=7.8, ncol=2)

    fig.suptitle(title_prefix, fontsize=13, fontweight="bold", y=1.01)
    _save_fig(fig, out_dir, out_name)


def plot_lr_sensitivity(abl_dir: Path, out_dir: Path) -> None:
    raw_path = abl_dir / "runs_raw.csv"
    if not raw_path.exists():
        return
    df = pd.read_csv(raw_path)
    sub = df[df["ablation"] == "lr_sensitivity"]
    if sub.empty:
        return

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for opt, grp in sub.groupby("optimizer"):
        grp = grp.copy()
        grp["lr_num"] = grp["param_val"].astype(float)
        grp = grp.sort_values("lr_num")
        acc = grp["final_test_metric"].fillna(0.0).to_numpy()
        ax.plot(
            grp["lr_num"],
            acc,
            marker="o",
            linewidth=2.0,
            label=LABELS.get(opt, opt),
            color=PALETTE.get(opt),
        )
    ax.set_xscale("log")
    _style_ax(
        ax,
        "Ablacja MNIST MLP: wrażliwość dokładności testowej na początkowy krok (lr / alpha_init)",
        "Początkowa wartość lr / alpha_init [skala log]",
        "Dokładność testowa (Accuracy)",
    )
    ax.set_ylim(-0.02, 1.02)
    ax.legend(fontsize=9)
    _save_fig(fig, out_dir, "ch5_ablation_lr_sensitivity")


def plot_extra_ablations(abl_dir: Path, out_dir: Path) -> None:
    raw_path = abl_dir / "runs_raw.csv"
    if not raw_path.exists():
        return
    df = pd.read_csv(raw_path)

    sub_act = df[df["ablation"] == "swish_vs_relu"]
    if not sub_act.empty:
        opts = list(dict.fromkeys(sub_act["optimizer"].tolist()))
        x = np.arange(len(opts))
        width = 0.36
        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        for idx, (act, col) in enumerate([("swish", "#1f77b4"), ("relu", "#ff7f0e")]):
            means, stds = [], []
            for opt in opts:
                vals = sub_act[(sub_act["optimizer"] == opt) & (sub_act["param_val"] == act)]["final_test_metric"]
                means.append(float(vals.mean()) if len(vals) else 0.0)
                stds.append(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0)
            ax.bar(x + (idx - 0.5) * width, means, width, yerr=stds, capsize=3, label=act.upper(), color=col, alpha=0.88)
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS.get(o, o) for o in opts], fontsize=9)
        _style_ax(
            ax,
            "Ablacja MNIST MLP: wpływ gładkości aktywacji (Swish vs ReLU)",
            "Optymalizator",
            "Dokładność testowa (Accuracy)",
        )
        ax.set_ylim(max(0.0, float(sub_act["final_test_metric"].min()) - 0.05), 1.0)
        ax.legend(fontsize=9)
        _save_fig(fig, out_dir, "ch5_ablation_swish_vs_relu")

    sub_l1 = df[df["ablation"] == "l1_prox"]
    if not sub_l1.empty:
        grp = (
            sub_l1.groupby("param_val", sort=False)
            .agg(
                acc_mean=("final_test_metric", "mean"),
                acc_std=("final_test_metric", "std"),
                sp_mean=("sparsity", "mean"),
                sp_std=("sparsity", "std"),
                t_mean=("wall_time_s", "mean"),
            )
            .reset_index()
        )
        grp["lam_num"] = grp["param_val"].astype(float)
        grp = grp.sort_values("lam_num")
        labels = [f"λ={v}" for v in grp["param_val"]]
        x = np.arange(len(labels))
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
        ax1.bar(x, grp["acc_mean"], yerr=grp["acc_std"].fillna(0.0), capsize=4, color="#2ca02c", alpha=0.85)
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels)
        _style_ax(ax1, "Dokładność testowa vs regularyzacja L1 (FISTA)", "Współczynnik L1 (λ)", "Dokładność testowa")
        ax1.set_ylim(max(0.0, float(grp["acc_mean"].min()) - 0.05), 1.0)

        ax2.bar(x, grp["sp_mean"] * 100.0, yerr=grp["sp_std"].fillna(0.0) * 100.0, capsize=4, color="#d62728", alpha=0.85)
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels)
        _style_ax(ax2, "Rzadkość wag (|w| < 1e-4) vs L1 (FISTA)", "Współczynnik L1 (λ)", "Rzadkość wag [%]")
        _save_fig(fig, out_dir, "ch5_ablation_l1_prox")


def plot_rl_curves(rl_dir: Path, algo: str, env_clean: str, title: str, out_dir: Path, out_name: str) -> None:
    if not rl_dir.exists():
        return
    groups: dict[str, list[pd.DataFrame]] = {}
    prefix = f"{algo}_{env_clean}_"
    for csv_path in sorted(rl_dir.glob(f"{prefix}*_seed*.csv")):
        stem = csv_path.stem.removeprefix(prefix)
        opt = stem.rsplit("_seed", 1)[0]
        df = pd.read_csv(csv_path)
        if not df.empty:
            groups.setdefault(opt, []).append(df)
    if not groups:
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    x_specs = [
        ("env_steps", "Kroki środowiska", "Kroki"),
        ("ifo_samples", "Koszt obliczeniowy (IFO)", "IFO"),
        ("wall_time_s", "Czas zegarowy [s]", "Czas [s]"),
    ]

    for idx, (ax, (x_col, x_lbl, x_short)) in enumerate(zip(axes, x_specs, strict=True)):
        for opt, dfs in groups.items():
            max_x = min(df[x_col].max() for df in dfs)
            if max_x <= 0:
                continue
            grid = np.linspace(0, max_x, 80)
            interp_curves = []
            for df in dfs:
                smooth = df["episode_return"].rolling(10, min_periods=1).mean().to_numpy(dtype=float)
                interp_curves.append(np.interp(grid, df[x_col].to_numpy(dtype=float), smooth))
            mat = np.stack(interp_curves, axis=0)
            mean_r = np.mean(mat, axis=0)
            std_r = np.std(mat, axis=0)
            color = PALETTE.get(opt)
            ax.plot(grid, mean_r, label=LABELS.get(opt, opt), color=color, linewidth=1.8)
            if len(dfs) > 1:
                ax.fill_between(grid, mean_r - std_r, mean_r + std_r, color=color, alpha=0.14)
        _style_ax(ax, f"Zwrot epizodu vs {x_short}", x_lbl, "Zwrot epizodu (MA-10)")
        if x_col == "ifo_samples":
            ax.xaxis.set_major_locator(plt.MaxNLocator(5))
        if idx == 0:
            ax.legend(fontsize=7.8, ncol=2)

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    _save_fig(fig, out_dir, out_name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generuje wykresy do pracy magisterskiej z katalogu results/.")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--out-dir", type=str, default="docs/results/figures")
    args = parser.parse_args()

    res = Path(args.results_dir)
    out = Path(args.out_dir)

    plot_sanity(res / "sanity", out)
    for ds_name in ["ijcnn1", "w8a"]:
        for loss_name, lbl in [("sigmoid_pm1", "niewypukła sigmoid"), ("logistic_pm1", "wypukła logistic")]:
            plot_supervised_3axes(
                res / "libsvm",
                f"{ds_name}_{loss_name}",
                f"LIBSVM {ds_name} ({lbl})",
                "Dokładność testowa",
                out,
                f"ch5_libsvm_{ds_name}_{loss_name}",
            )
    plot_supervised_3axes(
        res / "regression",
        "california_housing",
        "California Housing (MLP)",
        "Test MSE (niżej = lepiej)",
        out,
        "ch5_regression_housing",
        log_loss=True,
    )
    plot_supervised_3axes(
        res / "mnist",
        "mnist_mlp_swish",
        "MNIST MLP (Swish)",
        "Dokładność testowa",
        out,
        "ch5_mnist_mlp",
    )
    plot_lr_sensitivity(res / "mnist_ablations", out)
    plot_extra_ablations(res / "mnist_ablations", out)
    plot_supervised_3axes(
        res / "fashion_cnn",
        "fashion_mnist_cnn",
        "Fashion-MNIST (SmallCNN)",
        "Dokładność testowa",
        out,
        "ch5_fashion_mnist_cnn",
    )
    plot_supervised_3axes(
        res / "cifar10_cnn",
        "cifar10_cnn",
        "CIFAR-10 (SmallCNN)",
        "Dokładność testowa",
        out,
        "ch5_cifar10_cnn",
    )
    plot_rl_curves(res / "rl_cartpole" / "dqn", "dqn", "CartPole-v1", "DQN CartPole-v1", out, "ch5_rl_cartpole_dqn")
    plot_rl_curves(res / "rl_cartpole" / "a2c", "a2c", "CartPole-v1", "A2C CartPole-v1", out, "ch5_rl_cartpole_a2c")
    plot_rl_curves(res / "rl_mountaincar", "dqn", "MountainCar-v0", "DQN MountainCar-v0", out, "ch5_rl_mountaincar_dqn")
    plot_rl_curves(res / "rl_lunarlander", "dqn", "LunarLander-v3", "DQN LunarLander-v3", out, "ch5_rl_lunarlander_dqn")
    plot_rl_curves(res / "rl_atari", "dqn", "ALE_Pong-v5", "DQN Atari Pong", out, "ch5_rl_atari_pong_dqn")
    plot_rl_curves(
        res / "rl_atari_breakout", "dqn", "ALE_Breakout-v5", "DQN Atari Breakout", out, "ch5_rl_atari_breakout_dqn"
    )
    print(f"Wykresy zapisane w: {out}")


if __name__ == "__main__":
    main()
