"""
Experiment Loss & Perplexity Visualizer for SQL SLM.
Parses history.json logs from checkpoints/ and renders publication-ready comparative curves.
"""

import sys
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional
import matplotlib.pyplot as plt

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def smooth_curve(points: List[float], factor: float = 0.6) -> List[float]:
    """Applies Exponential Moving Average (EMA) smoothing to a series."""
    smoothed: List[float] = []
    for point in points:
        if smoothed:
            previous = smoothed[-1]
            smoothed.append(previous * factor + point * (1 - factor))
        else:
            smoothed.append(point)
    return smoothed


def load_experiment_histories(checkpoints_dir: Path, filter_names: Optional[List[str]] = None) -> Dict[str, Dict[str, Any]]:
    """Recursively scans checkpoints/ for history.json files."""
    experiments: Dict[str, Dict[str, Any]] = {}
    if not checkpoints_dir.exists():
        return experiments

    for exp_dir in sorted(checkpoints_dir.iterdir()):
        if not exp_dir.is_dir():
            continue

        hist_file = exp_dir / "history.json"
        if not hist_file.exists():
            continue

        if filter_names and exp_dir.name not in filter_names:
            continue

        try:
            with open(hist_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            epochs_data = data.get("epochs", []) if isinstance(data, dict) else data
            if not epochs_data:
                continue

            # Support both list of dicts format and legacy parallel arrays format
            if isinstance(epochs_data, list) and len(epochs_data) > 0 and isinstance(epochs_data[0], dict):
                experiments[exp_dir.name] = {
                    "version": data.get("version", "?") if isinstance(data, dict) else "?",
                    "epochs": [e.get("epoch", idx + 1) for idx, e in enumerate(epochs_data)],
                    "train_loss": [e.get("train_loss", 0.0) for e in epochs_data],
                    "val_loss": [e.get("val_loss", 0.0) for e in epochs_data],
                    "train_ppl": [e.get("train_ppl", 0.0) for e in epochs_data],
                    "val_ppl": [e.get("val_ppl", 0.0) for e in epochs_data],
                }
            elif isinstance(data, dict) and "val_loss" in data:
                eps = data.get("epochs", list(range(1, len(data["val_loss"]) + 1)))
                experiments[exp_dir.name] = {
                    "version": data.get("version", "?"),
                    "epochs": eps,
                    "train_loss": data.get("train_loss", data["val_loss"]),
                    "val_loss": data["val_loss"],
                    "train_ppl": data.get("train_ppl", data.get("val_ppl", [1.0] * len(eps))),
                    "val_ppl": data.get("val_ppl", [1.0] * len(eps)),
                }
        except Exception as e:
            print(f"[!] Warning: Error reading {hist_file}: {e}")

    return experiments


def plot_comparisons(
    experiments: Dict[str, Dict[str, Any]],
    output_path: Path,
    smooth: bool = False,
    smooth_factor: float = 0.6,
):
    """Renders a 2x2 comparison grid for Loss and Perplexity."""
    if not experiments:
        print("[!] No experiment history data found to plot.")
        return

    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), dpi=150)
    fig.suptitle("SQL SLM Multi-Generation Architecture Training Curves", fontsize=16, fontweight="bold")

    colors = plt.cm.tab10.colors

    for idx, (name, data) in enumerate(experiments.items()):
        color = colors[idx % len(colors)]
        epochs = data["epochs"]

        # Train Loss
        train_loss = smooth_curve(data["train_loss"], smooth_factor) if smooth else data["train_loss"]
        axes[0, 0].plot(epochs, train_loss, label=name, color=color, linewidth=2)

        # Val Loss
        val_loss = smooth_curve(data["val_loss"], smooth_factor) if smooth else data["val_loss"]
        axes[0, 1].plot(epochs, val_loss, label=name, color=color, linewidth=2)

        # Train Perplexity
        train_ppl = smooth_curve(data["train_ppl"], smooth_factor) if smooth else data["train_ppl"]
        axes[1, 0].plot(epochs, train_ppl, label=name, color=color, linewidth=2)

        # Val Perplexity
        val_ppl = smooth_curve(data["val_ppl"], smooth_factor) if smooth else data["val_ppl"]
        axes[1, 1].plot(epochs, val_ppl, label=name, color=color, linewidth=2)

    # Subplot titles and formatting
    axes[0, 0].set_title("Training Loss", fontweight="semibold")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Cross Entropy Loss")
    axes[0, 0].legend()

    axes[0, 1].set_title("Validation Loss", fontweight="semibold")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Cross Entropy Loss")
    axes[0, 1].legend()

    axes[1, 0].set_title("Training Perplexity", fontweight="semibold")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Perplexity (exp(Loss))")
    axes[1, 0].set_yscale("log")
    axes[1, 0].legend()

    axes[1, 1].set_title("Validation Perplexity", fontweight="semibold")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("Perplexity (exp(Loss))")
    axes[1, 1].set_yscale("log")
    axes[1, 1].legend()

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    print(f"[OK] Comparison graph successfully saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot SQL SLM Experiment Histories")
    parser.add_argument("--checkpoints_dir", type=str, default="checkpoints", help="Directory containing checkpoint runs")
    parser.add_argument("--output", type=str, default="data/experiment_loss_comparison.png", help="Output PNG path")
    parser.add_argument("--experiments", nargs="+", default=None, help="Optional specific experiment names to plot")
    parser.add_argument("--smooth", action="store_true", help="Apply EMA curve smoothing")
    parser.add_argument("--smooth_factor", type=float, default=0.6, help="Smoothing momentum (0.0 to 1.0)")
    args = parser.parse_args()

    checkpoints_path = Path(args.checkpoints_dir)
    experiments = load_experiment_histories(checkpoints_path, filter_names=args.experiments)

    if not experiments:
        print(f"[!] No experiment histories found under '{checkpoints_path}'.")
        return

    print(f"[+] Found {len(experiments)} experiment histories. Loading and plotting...")
    for name, data in experiments.items():
        min_loss = min(data["val_loss"]) if data["val_loss"] else 0.0
        print(f"  - Loaded '{name}': {len(data['epochs'])} epochs, final val loss: {min_loss:.4f}")

    plot_comparisons(
        experiments,
        output_path=Path(args.output),
        smooth=args.smooth,
        smooth_factor=args.smooth_factor,
    )


if __name__ == "__main__":
    main()
