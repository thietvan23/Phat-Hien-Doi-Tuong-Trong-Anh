# Phát hiện đối tượng trong ảnh

**Nhóm 10 · Trí tuệ nhân tạo · Đại học Công nghiệp Hà Nội**

Nhóm tinh chỉnh Faster R-CNN ResNet-50 FPN để tìm người trong ảnh. Mỗi dự đoán gồm một khung bao và điểm tin cậy. Với [ảnh mẫu](samples/test.jpg), mô hình giữ lại **9 khung** ở ngưỡng 0,5. Ảnh này nằm ngoài Penn-Fudan và chưa có nhãn đối chiếu.

![Chín khung dự đoán trên ảnh mẫu](results/demo.jpg)

[Báo cáo PDF](docs/10-Phat_hien_doi_tuong_trong_anh.pdf) · [Bản Word](docs/10-Phat_hien_doi_tuong_trong_anh.docx) · [Slide thuyết trình](docs/slides.pptx) · [Notebook có kết quả](notebooks/phat_hien_doi_tuong.ipynb) · [Mở trên Colab](https://colab.research.google.com/github/thietvan23/Phat-Hien-Doi-Tuong-Trong-Anh/blob/main/notebooks/phat_hien_doi_tuong.ipynb)

## Chạy thử với trọng số có sẵn

Cài Python 3.13, Git và [Git LFS](https://git-lfs.com/). Chạy các lệnh sau trong terminal. Tệp trọng số gốc có dung lượng 165.731.879 byte. Nếu tệp chỉ chứa vài dòng văn bản, hãy chạy lại `git lfs pull` trong thư mục dự án.

```bash
git lfs install
git clone https://github.com/thietvan23/Phat-Hien-Doi-Tuong-Trong-Anh.git
cd Phat-Hien-Doi-Tuong-Trong-Anh
git lfs pull
python -m venv .venv
```

Kích hoạt môi trường bằng `.\.venv\Scripts\Activate.ps1` trên PowerShell hoặc `source .venv/bin/activate` trên Linux và macOS. Sau đó chạy từ thư mục gốc của dự án.

```bash
python -m pip install -r requirements.txt
python src/predict.py
```

Mở `runs/demo.jpg` để xem khung dự đoán. Chương trình tự chọn CUDA khi có sẵn và dùng CPU trong các trường hợp còn lại. Chạy thử chỉ cần ảnh và trọng số, không cần tải bộ dữ liệu huấn luyện.

Để thử với ảnh khác, thay đường dẫn sau `--image` và chọn ngưỡng điểm từ 0,05 đến 1.

```bash
python src/predict.py --image "samples/test.jpg" --threshold 0.7 --output runs/thu_nghiem.jpg
```

## Kết quả trên 50 ảnh kiểm tra

[CSV gốc](results/ket_qua_50_anh.csv) ghi một dòng tổng hợp cho cả tập kiểm tra. Các số dưới đây làm tròn đến bốn chữ số thập phân.

| Mô hình | Số epoch | AP50 | AP75 | mAP@0.50:0.95 |
|---|---:|---:|---:|---:|
| Faster R-CNN ResNet-50 FPN | 10 | 0,9935 | 0,9115 | 0,8003 |

Khi chạy lại trên CPU với trọng số đã lưu, cả ba chỉ số COCO đều khớp với CSV gốc. Ở ngưỡng điểm 0,5 và IoU 0,5, mô hình phát hiện đúng **112 trong 113 người** và tạo thêm 17 khung thừa trên 50 ảnh.

| Precision | Recall | IoU trung bình của 112 cặp đúng |
|---:|---:|---:|
| 0,8682 | 0,9912 | 0,8942 |

| Loss trung bình theo epoch | Precision và Recall tại IoU = 0,50 |
|:---:|:---:|
| ![Loss theo epoch](results/loss.png) | ![Đường Precision–Recall](results/precision_recall.png) |

Loss giảm từ 0,2693 ở epoch đầu xuống 0,0478 ở epoch cuối. Biểu đồ bên trái dùng 10 giá trị trung bình đã in trong notebook. Biểu đồ bên phải lấy trực tiếp từ phần đánh giá COCO của notebook.

## Đánh giá lại

```bash
python src/dataset.py --download
python src/evaluate.py --score 0.5 --iou 0.5
```

Lệnh đầu tải [Penn-Fudan](https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip) vào `data/`. Nếu đã có dữ liệu, đặt hai thư mục `PNGImages/` và `PedMasks/` trong `data/PennFudanPed/` hoặc truyền `--data` cho lệnh đánh giá và huấn luyện.

Nhóm chuyển từng mã khác 0 trong mặt nạ thành một khung người, thu được 423 khung trên 170 ảnh. Mã nguồn sắp xếp ảnh theo tên, dùng `torch.randperm` với seed 42 rồi lấy 50 chỉ số cuối để kiểm tra và 120 chỉ số đầu để huấn luyện.

- **IoU** là diện tích phần giao chia cho diện tích phần hợp của hai khung. Chương trình ghép từng dự đoán với tối đa một đáp án chưa dùng, theo thứ tự điểm giảm dần.
- **Precision và Recall** tính trên tổng TP, FP và FN của tập kiểm tra. Terminal cũng hiển thị IoU trung bình của các cặp ghép đúng.
- **AP và mAP** do `pycocotools` tính trên các dự đoán mô hình trả về, độc lập với hai ngưỡng dòng lệnh. AP50 và AP75 dùng IoU 0,50 và 0,75. mAP lấy trung bình trên 10 ngưỡng từ 0,50 đến 0,95, bước 0,05.

Kết quả mới nằm trong `runs/eval/`, gồm CSV và biểu đồ Precision–Recall.

## Huấn luyện lại

Sau khi chuẩn bị dữ liệu, chạy hai lệnh sau để huấn luyện và đánh giá trọng số mới.

```bash
python src/train.py --epochs 10
python src/evaluate.py --weights runs/train/faster_rcnn_pennfudan.pth
```

Lần huấn luyện đầu cần kết nối mạng để tải trọng số COCO. Nhóm thay đầu dự đoán bằng hai lớp nền và người, dùng SGD với tốc độ học 0,005, momentum 0,9, hệ số suy giảm trọng số 0,0005 và 2 ảnh mỗi lô. Mỗi epoch có 60 lô. Nên dùng GPU khi huấn luyện.

`runs/train/` chứa trọng số cuối cùng và biểu đồ loss mới. Seed 42 cố định cách chia tập. Khởi tạo đầu dự đoán và thứ tự các lô có thể làm kết quả huấn luyện lại thay đổi.

## Mã nguồn

| Tệp | Chức năng |
|---|---|
| [dataset.py](src/dataset.py) | Đọc ảnh, chuyển mặt nạ thành khung và chia tập |
| [model.py](src/model.py) | Khởi tạo Faster R-CNN hoặc nạp [trọng số 10 epoch](weights/faster_rcnn_pennfudan.pth) |
| [train.py](src/train.py) | Huấn luyện, lưu trọng số và vẽ loss |
| [evaluate.py](src/evaluate.py) | Ghép khung, tính IoU, Precision, Recall và các chỉ số COCO |
| [predict.py](src/predict.py) | Phát hiện người trên ảnh mới và vẽ khung |
