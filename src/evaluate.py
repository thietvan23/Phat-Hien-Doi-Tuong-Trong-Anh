"""Đánh giá khung người bằng ghép cặp IoU và chỉ số COCO trên tập kiểm tra."""

import argparse
import csv
from pathlib import Path

import matplotlib
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.ops import box_convert, box_iou

if __package__:
    from .dataset import DATA, PennFudanDataset, split_dataset
    from .model import ROOT, WEIGHTS, get_device, load_model
else:
    from dataset import DATA, PennFudanDataset, split_dataset
    from model import ROOT, WEIGHTS, get_device, load_model

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def match_boxes(pred, truth, score_threshold=0.5, iou_threshold=0.5):
    """Mỗi đáp án chỉ ghép với một dự đoán, ưu tiên điểm cao trước."""
    keep = (pred["scores"] >= score_threshold) & (pred["labels"] == 1)
    order = pred["scores"][keep].argsort(descending=True)
    boxes = pred["boxes"][keep][order]
    overlaps = box_iou(boxes, truth)
    matched = []
    if len(truth):
        for row in overlaps:
            value, index = row.max(dim=0)
            if value.item() >= iou_threshold:
                matched.append(value.item())
                overlaps[:, index] = -1
    return matched, len(boxes) - len(matched), len(truth) - len(matched)


def as_coco(image_id, boxes):
    xywh = box_convert(boxes, in_fmt="xyxy", out_fmt="xywh").tolist()
    return [{"image_id": image_id, "category_id": 1, "bbox": box} for box in xywh]


def coco_metrics(images, annotations, detections):
    gt = COCO()
    gt.dataset = {"images": images, "annotations": annotations,
                  "categories": [{"id": 1, "name": "person"}]}
    gt.createIndex()
    if detections:
        dt = gt.loadRes(detections)
    else:
        dt = COCO()
        dt.dataset = {**gt.dataset, "annotations": []}
        dt.createIndex()
    evaluator = COCOeval(gt, dt, "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    return evaluator


@torch.inference_mode()
def evaluate(model, dataset, device, score_threshold, iou_threshold):
    images, annotations, detections = [], [], []
    matched = []
    fp = fn = 0
    for i, (image, target) in enumerate(dataset, 1):
        image_id = target["image_id"]
        images.append({"id": image_id, "height": image.shape[1], "width": image.shape[2]})
        truth = target["boxes"]
        for item, area in zip(as_coco(image_id, truth), target["area"]):
            annotations.append(dict(item, id=len(annotations) + 1, area=area.item(), iscrowd=0))

        output = model([image.to(device)])[0]
        pred = {key: value.cpu() for key, value in output.items()}
        pairs, extra, missed = match_boxes(pred, truth, score_threshold, iou_threshold)
        matched.extend(pairs)
        fp += extra
        fn += missed

        # COCO xếp hạng toàn bộ dự đoán mô hình trả về, không lọc ở ngưỡng demo.
        person = pred["labels"] == 1
        boxes = as_coco(image_id, pred["boxes"][person])
        for item, score in zip(boxes, pred["scores"][person]):
            detections.append(dict(item, score=score.item()))
        if i % 10 == 0:
            print(f"Đã xử lý {i}/{len(dataset)} ảnh", flush=True)

    tp = len(matched)
    print(f"Điểm >= {score_threshold}, IoU >= {iou_threshold}: TP={tp}, FP={fp}, FN={fn}")
    print(f"Precision = {tp / max(1, tp + fp):.4f}, Recall = {tp / max(1, tp + fn):.4f}")
    if tp:
        print(f"IoU trung bình của các cặp đúng = {sum(matched) / tp:.4f}")
    else:
        print("Không có cặp đúng để tính IoU trung bình.")
    return coco_metrics(images, annotations, detections)


def save_results(evaluator, count, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    mean_ap, ap50, ap75 = evaluator.stats[:3]
    with (output_dir / f"ket_qua_{count}_anh.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["Mô hình", "Số ảnh kiểm tra", "AP50", "AP75", "mAP@0.50:0.95"])
        writer.writerow(["Faster R-CNN", count, ap50, ap75, mean_ap])

    precision = evaluator.eval["precision"][0, :, 0, 0, -1]
    recall = evaluator.params.recThrs
    valid = precision >= 0
    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    ax.plot(recall[valid], precision[valid], color="blue")
    ax.set(title=f"Faster R-CNN trên {count} ảnh Penn-Fudan – IoU = 0.50",
           xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02))
    ax.grid(alpha=0.3)
    fig.savefig(output_dir / "precision_recall.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--score", type=float, default=0.5)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/eval")
    args = parser.parse_args()
    if not 0.05 <= args.score <= 1 or not 0 < args.iou <= 1:
        parser.error("Cần 0.05 <= score <= 1 và 0 < iou <= 1.")
    _, test = split_dataset(PennFudanDataset(args.data))
    device = get_device()
    results = evaluate(load_model(args.weights, device), test, device, args.score, args.iou)
    save_results(results, len(test), args.output_dir)


if __name__ == "__main__":
    main()
