# Face Anti-Spoofing: phát hiện khuôn mặt giả mạo

Phân biệt mặt thật với mặt giả từ ảnh, video hoặc camera RGB, tập trung vào **mặt nạ 2D/3D** (giấy, vải, latex, silicone, resin), đồng thời phát hiện ảnh in và video phát lại.

## Phương pháp
1. **YuNet** phát hiện mặt và 5 điểm mốc, sau đó căn chỉnh và cắt 4 vùng: toàn mặt, mắt, miệng, cằm/cổ.
2. **DINOv2 ViT-B/14 with registers** (dùng chung cho 4 vùng, fine-tune 4 block cuối) trích đặc trưng; một transformer nhỏ gộp lại thành xác suất giả mạo.
3. Kết luận dựa trên 8 khung hình, với ngưỡng chọn trên tập validation cho mục tiêu FAR 1%.

## Kết quả
Trung bình 3 cách chia dữ liệu theo người, tính theo video:

| Mô hình | ACER (AxonData) | Người thật bị từ chối (mục tiêu FAR 1%) |
|---|---|---|
| Baseline (chỉ toàn mặt) | 7,2 ± 3,5% | 26,7% |
| **Đa vùng, 4 block** | **4,0 ± 1,1%** | **13,5%** |

## Cài đặt
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
Repo không kèm trọng số. Đặt checkpoint đã huấn luyện vào `results/r3_multiroi_tb4_split42/best.pt`. Lần chạy đầu cần Internet để tải trọng số DINOv2 gốc (khoảng 350 MB).

## Huấn luyện (Kaggle)
| Notebook | Nội dung | Phần cứng |
|---|---|---|
| `01_prepare_data` | Tải và cắt vùng dữ liệu AxonData, CelebA-Spoof | CPU |
| `02_finetune` | So sánh baseline và đa vùng, thử với mặt nạ chưa từng thấy | GPU T4 |
| `03_prepare_zalo` | Chuẩn bị dữ liệu Zalo AI 2022 | CPU |
| `04_finetune_zalo` | Huấn luyện với dữ liệu Zalo, **tạo ra mô hình cuối** | GPU T4 |
| `05_finetune_run4` | Chạy nốt cấu hình 4 block, thử 6 block | GPU T4 |

Để có mô hình cuối, chạy 01, 03 rồi 04 (thêm output của 01 và 03 làm input), sau đó giải nén `results.zip` vào `results/`.

Sau khi sửa code trong `fas/`, chạy `python tools/build_notebooks.py` để cập nhật notebook.

## Sử dụng
```bash
python demo.py                    # ứng dụng: chọn camera, ảnh hoặc video
python demo.py --webcam           # mở thẳng camera
python infer.py --input video.mp4 --ckpt results/r3_multiroi_tb4_split42/best.pt
```
Ứng dụng trả về **Thật**, **Giả mạo** hoặc **Không chắc chắn**.

## Ứng dụng tablet Android
Chạy mô hình trên NPU Qualcomm, xem [android_tablet/README.md](android_tablet/README.md).

## Dữ liệu và tham khảo
- Dữ liệu: [AxonData](https://huggingface.co/AxonData), [UniqueData](https://huggingface.co/datasets/UniqueData/anti-spoofing_Real), [ud-biometrics](https://huggingface.co/datasets/ud-biometrics/Anti-Spoofing-Real-Videos), [CelebA-Spoof](https://huggingface.co/datasets/nguyenkhoa/celeba-spoof-for-face-antispoofing-test), [Zalo AI 2022](https://www.kaggle.com/datasets/hlly34/liveness-detection-zalo-2022). Phần lớn chỉ cho phép dùng trong nghiên cứu, phi thương mại.
- Bài báo gốc: Feng et al., *Optimizing DINOv2 with Registers for Face Anti-Spoofing*, ICCV Workshops 2025.
