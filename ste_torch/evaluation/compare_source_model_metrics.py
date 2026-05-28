from __future__ import annotations

import argparse
import csv
from pathlib import Path


def parse_run(text: str) -> tuple[str, Path]:
    if "=" not in text:
        path = Path(text)
        return path.parent.name or path.stem, path
    label, path = text.split("=", 1)
    return label, Path(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot image-CNN vs set-transformer source-estimator metrics.")
    parser.add_argument(
        "--run",
        action="append",
        type=parse_run,
        required=True,
        help="Run as label=/path/to/metrics.csv. Can be repeated.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("runs/source_model_comparison"))
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open() as f:
        return list(csv.DictReader(f))


def latest_epoch(rows: list[dict[str, str]]) -> int:
    return max(int(row["epoch"]) for row in rows)


def plot(args: argparse.Namespace) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        raise RuntimeError(f"matplotlib is required for plotting: {exc}") from exc

    args.out_dir.mkdir(parents=True, exist_ok=True)
    runs = [(label, read_rows(path)) for label, path in args.run]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    for label, rows in runs:
        epoch = latest_epoch(rows)
        final = [row for row in rows if row["split"] == "val_count" and int(row["epoch"]) == epoch]
        final.sort(key=lambda row: int(row["obs_count"]))
        obs = [int(row["obs_count"]) for row in final]
        axes[0].plot(obs, [float(row["loc_rmse"]) for row in final], marker="o", label=label)
        axes[1].plot(obs, [float(row["q_rmse"]) for row in final], marker="o", label=label)
        axes[2].plot(obs, [float(row["norm_entropy"]) for row in final], marker="o", label=label)
    axes[0].set_title("Location by observation count")
    axes[0].set_ylabel("RMSE (m)")
    axes[1].set_title("Strength by observation count")
    axes[1].set_ylabel("q RMSE")
    axes[2].set_title("Location uncertainty")
    axes[2].set_ylabel("normalized entropy")
    for ax in axes:
        ax.set_xlabel("observations")
        ax.grid(True, alpha=0.25)
        ax.legend()
    fig.savefig(args.out_dir / "obs_count_comparison.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    for label, rows in runs:
        val = [row for row in rows if row["split"] == "val_mean"]
        val.sort(key=lambda row: int(row["epoch"]))
        epochs = [int(row["epoch"]) for row in val]
        axes[0].plot(epochs, [float(row["loss"]) for row in val], label=label)
        axes[1].plot(epochs, [float(row["loc_rmse"]) for row in val], label=label)
        axes[2].plot(epochs, [float(row["q_rmse"]) for row in val], label=label)
    axes[0].set_title("Validation loss")
    axes[1].set_title("Validation location")
    axes[1].set_ylabel("RMSE (m)")
    axes[2].set_title("Validation strength")
    axes[2].set_ylabel("q RMSE")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(True, alpha=0.25)
        ax.legend()
    fig.savefig(args.out_dir / "training_comparison.png", dpi=170)
    plt.close(fig)
    print(f"wrote {args.out_dir / 'obs_count_comparison.png'}")
    print(f"wrote {args.out_dir / 'training_comparison.png'}")


def main() -> None:
    plot(parse_args())


if __name__ == "__main__":
    main()
