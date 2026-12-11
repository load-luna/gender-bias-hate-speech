"""Save and plot loss components recorded during a training run."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


LOSS_COLUMNS = (
    "ce_loss",
    "clp_loss",
    "weighted_clp_loss",
    "total_loss",
)


def save_training_loss_diagnostics(log_history, output_dir, *, clp_enabled=False):
    """Write training loss logs to CSV and a diagnostic PNG.

    For a standard Trainer run, its logged training loss is the CE loss. For
    CLP runs, the trainer adds the separated loss components to its log entries.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_logs = [
        entry for entry in log_history
        if "loss" in entry and "eval_loss" not in entry
    ]
    if not train_logs:
        return None

    rows = []
    for entry in train_logs:
        total_loss = entry.get("total_loss", entry.get("loss"))
        ce_loss = entry.get("ce_loss", entry.get("loss"))
        rows.append({
            "step": entry.get("step"),
            "epoch": entry.get("epoch"),
            "ce_loss": ce_loss,
            "clp_loss": entry.get("clp_loss"),
            "weighted_clp_loss": entry.get("weighted_clp_loss"),
            "total_loss": total_loss,
        })

    frame = pd.DataFrame(rows, columns=("step", "epoch", *LOSS_COLUMNS))
    csv_path = output_dir / "loss_components.csv"
    frame.to_csv(csv_path, index=False, encoding="utf-8")

    x_column = "epoch" if frame["epoch"].notna().all() else "step"
    x_label = "Epoch" if x_column == "epoch" else "Training step"
    x_values = pd.to_numeric(frame[x_column], errors="coerce").to_numpy(dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    contribution_columns = (
        ("ce_loss", "CE-Loss"),
        ("weighted_clp_loss", "Lambda x CLP-Loss"),
        ("total_loss", "Gesamt-Loss"),
    )
    for column, label in contribution_columns:
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        if pd.notna(values).any():
            axes[0].plot(x_values, values, marker="o", label=label)
    axes[0].set_title("Beitrag zur Gesamt-Loss")
    axes[0].set_xlabel(x_label)
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    raw_clp = pd.to_numeric(frame["clp_loss"], errors="coerce").to_numpy(dtype=float)
    if pd.notna(raw_clp).any():
        axes[1].plot(x_values, raw_clp, marker="o", color="tab:orange")
        axes[1].set_ylabel("CLP-Loss vor Gewichtung")
    else:
        axes[1].text(
            0.5, 0.5,
            "CLP-Loss wurde in diesem Lauf nicht separat berechnet",
            ha="center", va="center", wrap=True,
            transform=axes[1].transAxes,
        )
        axes[1].set_yticks([])
    axes[1].set_title("CLP-Loss")
    axes[1].set_xlabel(x_label)
    axes[1].grid(True, alpha=0.3)

    fig.suptitle("Trainings-Loss-Komponenten" + (" (CLP)" if clp_enabled else ""))
    fig.tight_layout()
    plot_path = output_dir / "loss_components.png"
    fig.savefig(plot_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return {"csv": str(csv_path), "plot": str(plot_path)}
