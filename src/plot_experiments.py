import os
import json
import sys
from pathlib import Path
import matplotlib.pyplot as plt

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main():
    checkpoints_dir = Path("checkpoints")
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    output_path = data_dir / "experiment_loss_comparison.png"

    if not checkpoints_dir.exists() or not list(checkpoints_dir.iterdir()):
        print("[!] No checkpoints directory found.")
        return

    history_files = list(checkpoints_dir.glob("*/history.json"))
    if not history_files:
        print("[!] No history.json files found.")
        return

    print(f"[+] Found {len(history_files)} experiment histories. Plotting comparison...")

    plt.figure(figsize=(12, 5))
    ax1 = plt.subplot(1, 2, 1)
    ax2 = plt.subplot(1, 2, 2)

    valid_plots = 0
    for hist_path in sorted(history_files):
        try:
            with open(hist_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            exp_name = hist_path.parent.name
            epochs = data.get("epochs", [])
            val_loss = data.get("val_loss", [])
            val_ppl = data.get("val_ppl", [])

            if not epochs or not val_loss:
                continue

            ax1.plot(epochs, val_loss, marker="o", markersize=3, label=exp_name)
            ax2.plot(epochs, val_ppl, marker="s", markersize=3, label=exp_name)
            valid_plots += 1
        except Exception as e:
            print(f"[!] Could not plot {hist_path}: {e}")

    if valid_plots == 0:
        print("[!] No valid epoch data found to plot.")
        return

    ax1.set_title("Validation Loss Comparison")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend()

    ax2.set_title("Validation Perplexity Comparison")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Perplexity")
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"[OK] Comparison plot saved to: {output_path}")


if __name__ == "__main__":
    main()

