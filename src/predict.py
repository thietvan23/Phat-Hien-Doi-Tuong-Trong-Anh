"""Phát hiện người trên một ảnh, lưu khung và điểm tin cậy."""

import argparse
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageOps
from torchvision.transforms.functional import to_tensor

if __package__:
    from .model import ROOT, WEIGHTS, get_device, load_model
else:
    from model import ROOT, WEIGHTS, get_device, load_model


@torch.inference_mode()
def predict(model, image, device, threshold):
    result = model([to_tensor(image).to(device)])[0]
    keep = (result["labels"] == 1) & (result["scores"] >= threshold)
    return result["boxes"][keep].cpu(), result["scores"][keep].cpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=ROOT / "samples/test.jpg")
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/demo.jpg")
    args = parser.parse_args()
    if not 0.05 <= args.threshold <= 1:
        parser.error("Ngưỡng phải từ 0.05 đến 1 do bộ lọc mặc định của Faster R-CNN.")
    if args.output.resolve() == args.image.resolve():
        parser.error("Hãy chọn đường dẫn đầu ra khác ảnh gốc.")

    with Image.open(args.image) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    device = get_device()
    boxes, scores = predict(load_model(args.weights, device), image, device, args.threshold)
    print(f"Số người mô hình phát hiện: {len(boxes)}")
    draw = ImageDraw.Draw(image)
    for box, score in zip(boxes.tolist(), scores.tolist()):
        x, y, x2, y2 = box
        print(f"person {score:.3f}  {list(map(round, box))}")
        draw.rectangle((x, y, x2, y2), outline="#f53036", width=3)
        label = f"{score:.2f}"
        left = min(x, max(0, image.width - 34))
        top = max(0, y - 16)
        draw.rectangle((left, top, left + 31, top + 15), fill="#a70018")
        draw.text((left + 4, top + 1), label, fill="white", font_size=12)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output, quality=95)
    print(f"Đã lưu {args.output}")


if __name__ == "__main__":
    main()
