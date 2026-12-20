# Ứng dụng tablet: kiểm tra khuôn mặt thật / giả

Ứng dụng Android (Kotlin, Jetpack Compose) kiểm tra khuôn mặt từ camera, ảnh hoặc video ngay trên máy, không cần mạng. Phần DINOv2 chạy trên **NPU Qualcomm** qua ONNX Runtime QNN; nếu máy không hỗ trợ, ứng dụng tự chuyển sang GPU hoặc CPU.

Đã chạy trên HSPTEK Tablet Meeting (Qualcomm QCS8550, Android 13): khoảng 0,13–0,18 giây mỗi lần chấm.

## Yêu cầu
- Android 9 trở lên, ARM 64-bit. NPU cần chip Snapdragon có HTP v69 trở lên.
- Android Studio, JDK 17.

## Build
1. Repo không kèm file mô hình. Từ thư mục gốc của repo, xuất mô hình từ checkpoint vào `app/src/main/assets`:
   ```bash
   python tools/export_tablet.py --ckpt results/r3_multiroi_tb4_split42/best.pt
   ```
2. Mở thư mục `android_tablet` bằng Android Studio, kết nối tablet rồi bấm **Run**.

Lần mở đầu tiên, ứng dụng biên dịch mô hình cho NPU (có thể mất đến vài phút) và lưu lại; các lần sau mở nhanh.
