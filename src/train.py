"""Tinh chỉnh Faster R-CNN trên Penn-Fudan và lưu trọng số sau epoch cuối."""

import argparse
from pathlib import Path

import matplotlib
import torch
from torch.utils.data import DataLoader

if __package__:
    from .dataset import DATA, PennFudanDataset, collate_fn, split_dataset
    from .model import ROOT, build_model, get_device
else:
    from dataset import DATA, PennFudanDataset, collate_fn, split_dataset
    from model import ROOT, build_model, get_device

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_loss(history, path):
    epochs = list(range(1, len(history) + 1))
    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    ax.plot(epochs, history, color="#00736d", marker="o", linewidth=2.2)
    ax.set(title="Faster R-CNN trên Penn-Fudan", xlabel="Epoch", ylabel="Loss trung bình")
    ax.set_ylim(0, max(history) * 1.22)
    ax.set_xticks(epochs[::max(1, len(epochs) // 15)])
    ax.grid(axis="y", alpha=0.25)
    for i in {0, len(history) - 1}:
        ax.annotate(f"{history[i]:.4f}", (epochs[i], history[i]),
                    xytext=(0, 10), textcoords="offset points", ha="center")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def train_epoch(model, loader, optimizer, device):
    model.train()
    total = 0.0
    for images, targets in loader:
        images = [image.to(device) for image in images]
        targets = [{key: t[key].to(device) for key in ("boxes", "labels")} for t in targets]
        loss = sum(model(images, targets).values())
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Loss không hợp lệ: {loss.item()}")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/train")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Số epoch phải dương.")
    train, _ = split_dataset(PennFudanDataset(args.data))
    loader = DataLoader(train, batch_size=2, shuffle=True, collate_fn=collate_fn)
    device = get_device()
    model = build_model().to(device)
    optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad],
        lr=0.005, momentum=0.9, weight_decay=0.0005,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, loader, optimizer, device)
        history.append(loss)
        print(f"Epoch {epoch}/{args.epochs} | Loss trung bình: {loss:.4f}", flush=True)
    torch.save(model.state_dict(), args.output_dir / "faster_rcnn_pennfudan.pth")
    plot_loss(history, args.output_dir / "loss.png")


if __name__ == "__main__":
    main()
