"""Đọc ảnh Penn-Fudan, chuyển mặt nạ từng người thành khung và chia tập."""

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Subset
from torchvision.ops import masks_to_boxes
from torchvision.transforms.functional import to_tensor

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/PennFudanPed"
URL = "https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip"
SHA256 = "9095a9613c95586f1c7f2a327d454833d16e0f5e17e5f83d35027ffd315b48e2"


def download():
    DATA.parent.mkdir(parents=True, exist_ok=True)
    archive = DATA.with_suffix(".zip")
    if not archive.exists():
        temp = archive.with_suffix(".part")
        urlretrieve(URL, temp)
        with temp.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != SHA256:
                raise ValueError("Tệp Penn-Fudan tải về không khớp bản gốc. Hãy kiểm tra lại nguồn tải.")
        temp.replace(archive)
    with ZipFile(archive) as z:
        for entry in z.namelist():
            if entry.startswith(("PennFudanPed/PNGImages/", "PennFudanPed/PedMasks/")):
                if entry.endswith(".png") and not (DATA.parent / entry).exists():
                    z.extract(entry, DATA.parent)


def mask_to_target(mask, index):
    # Giữ nguyên mã của ảnh bảng màu. Mã 0 là nền.
    mask = torch.as_tensor(mask, dtype=torch.int64)
    if mask.ndim != 2:
        raise ValueError(f"Mặt nạ ảnh {index} phải có hai chiều.")
    ids = torch.unique(mask)
    ids = ids[ids != 0]
    boxes = masks_to_boxes(mask == ids[:, None, None]) if len(ids) else torch.zeros((0, 4))
    sizes = boxes[:, 2:] - boxes[:, :2]
    if (sizes <= 0).any():
        raise ValueError(f"Khung không hợp lệ ở ảnh {index}.")
    return {
        "boxes": boxes,
        "labels": torch.ones(len(boxes), dtype=torch.int64),
        "image_id": index,
        "area": sizes.prod(dim=1),
        "iscrowd": torch.zeros(len(boxes), dtype=torch.int64),
    }


class PennFudanDataset(Dataset):
    def __init__(self, root=DATA):
        self.root = Path(root)
        self.images = sorted((self.root / "PNGImages").glob("*.png"))
        if not self.images:
            raise FileNotFoundError(f"Không có ảnh tại {root}. Chạy python src/dataset.py --download")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        path = self.images[index]
        with Image.open(path) as source:
            image = to_tensor(source.convert("RGB"))
        with Image.open(self.root / "PedMasks" / f"{path.stem}_mask.png") as source:
            mask = np.array(source)
        if mask.shape != tuple(image.shape[1:]):
            raise ValueError(f"Kích thước mặt nạ không khớp với {path.name}")
        return image, mask_to_target(mask, index)


def split_dataset(dataset, test_size=50, seed=42):
    if not 0 < test_size < len(dataset):
        raise ValueError("Cần ít nhất một ảnh trong mỗi tập.")
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator).tolist()
    return Subset(dataset, indices[:-test_size]), Subset(dataset, indices[-test_size:])


def collate_fn(batch):
    # Số người và kích thước của từng ảnh có thể khác nhau.
    images, targets = zip(*batch)
    return list(images), list(targets)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Tải dữ liệu vào data/PennFudanPed")
    args = parser.parse_args()
    if args.download:
        download()
    dataset = PennFudanDataset()
    train, test = split_dataset(dataset)
    count = sum(len(target["boxes"]) for _, target in dataset)
    print(f"{len(dataset)} ảnh, {count} người. Huấn luyện: {len(train)}, kiểm tra: {len(test)}.")
