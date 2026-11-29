# Chạy FatigueMonitor trên MacBook Air (macOS)

Bản 2026-10 không cần PyTorch hay GPU: chỉ có MediaPipe + numpy, chạy tốt trên MacBook Air
M1/M2/M3/M4 (cả máy Intel). Mô hình là các tệp `models/*.npz`, dùng chung với bản Windows.

## 0. Chuẩn bị trên máy Windows (một lần)

1. Chạy `VibedNet\ViBED-Net\research_v2\EXPORT_APP_MODELS.bat` cho đến khi thấy
   **"XONG — app sẵn sàng."** Script ghi vào `FatigueMonitor\models\`.
2. Kiểm tra: `python tools\check_models.py` → **SẴN SÀNG DEMO**.
3. Nén **cả thư mục `FatigueMonitor`** (chuột phải → Gửi tới → Thư mục nén) rồi chuyển sang
   Mac (AirDrop, USB, Google Drive…). Không cần copy `logs/`, `__pycache__/`.

## 1. Cài đặt trên Mac (một lần, ~5 phút, cần Internet)

1. Giải nén, ví dụ vào `~/Downloads/FatigueMonitor`.
2. Mở **Terminal** (Spotlight `⌘ Space` → gõ *Terminal*).
3. Gõ `bash ` (có dấu cách), **kéo tệp `setup_mac.command` vào cửa sổ Terminal**, nhấn Enter.

Script sẽ:

- gỡ cờ "tải từ Internet" của macOS và cấp quyền chạy cho các script;
- tìm **Python 3.10 / 3.11 / 3.12** (mediapipe 0.10.21 *không* có bản cho Python 3.13).
  Không có thì tự cài `python@3.11` bằng Homebrew, hoặc mở trang python.org — tải
  *"macOS 64-bit universal2 installer"* của Python 3.11, cài, rồi chạy lại bước 3;
- tạo môi trường ảo riêng `.venv-mac` và cài `requirements-mac.txt`;
- kiểm tra numpy, OpenCV, PySide6, MediaPipe (tạo thật một FaceMesh) và các mô hình;
- mở thử camera để macOS **hỏi quyền Camera cho Terminal → bấm "Cho phép" (OK)**.

## 2. Mỗi lần demo

```bash
bash ~/Downloads/FatigueMonitor/run_mac.command
```

(Sau lần cài đầu, nhấp đúp `run_mac.command` trong Finder cũng được. Nếu macOS chặn "không
xác định được nhà phát triển": chuột phải → **Mở** → **Mở**.)

**Đăng nhập (bản 2026-11):** nếu copy cả thư mục `data/` từ máy Windows thì dùng lại được
các tài khoản đã tạo; nếu không, lần đầu mở app sẽ hỏi tạo tài khoản quản trị (có tuỳ chọn
tạo dữ liệu mô phỏng). Muốn demo song song nhân viên + quản trị: chạy `run_mac.command` hai lần.

Trình tự demo gợi ý:

1. App mở → video camera FaceTime hiện ngay (xem trước).
2. Bấm **BẮT ĐẦU** → huy hiệu **MỨC NỀN: ĐANG ĐO** — ngồi tự nhiên, tỉnh táo, nhìn màn hình
   **2 phút**. Trong lúc đó PERCLOS, chớp mắt, Ngáp, Điểm tập trung vẫn chạy.
3. Xong mức nền → thẻ **Buồn ngủ** kết luận theo cửa sổ 1 phút (HGB) kèm dòng LSTM đối chiếu.
4. Trình diễn: nhắm mắt lâu / gục đầu / ngáp → điểm mệt mỏi tăng, cảnh báo + tiếng bíp.
5. Lần sau cùng người, cùng chỗ: tick **"Bắt đầu phiên bằng mức nền đã lưu"** để bỏ qua 2 phút.

Phím tắt trên Mac: `Space` bắt đầu/dừng · `⌘R` phiên mới · `⌘S` xuất nhật ký.

## 3. Sự cố thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| "Không tìm thấy camera nào" / "Không mở được camera #0" | **Cài đặt hệ thống → Quyền riêng tư & Bảo mật → Camera** → bật cho **Terminal** (hoặc iTerm). Thoát hẳn Terminal (`⌘Q`) rồi chạy lại `run_mac.command`. |
| Terminal in `can not spin main run loop from other thread` | Lần chạy đầu chưa có quyền camera — app đã tự xin ở luồng chính; bấm Cho phép rồi chạy lại. Nếu vẫn lỗi: xoá tệp `profiles/.mac_camera_ok` rồi chạy lại. |
| `permission denied` khi nhấp đúp `.command` | Chạy bằng `bash run_mac.command` trong Terminal (copy từ Windows làm mất quyền chạy; setup sẽ sửa). |
| Có iPhone gần máy, camera chọn nhầm iPhone | macOS *Continuity Camera* thêm iPhone làm camera 0/1. Chọn camera khác trong danh sách "NGUỒN VIDEO" hoặc tắt Continuity Camera trên iPhone. |
| `No matching distribution found for mediapipe==0.10.21` | Python đang dùng là 3.13 hoặc 3.9. Cài Python 3.11 từ python.org, xoá thư mục `.venv-mac`, chạy lại setup. |
| Lỗi `numpy` / `_ARRAY_API` khi import cv2 hoặc mediapipe | Có OpenCV bản đòi numpy 2. Chạy: `.venv-mac/bin/python -m pip install "opencv-contrib-python<4.12" "numpy<2"` |
| Không nghe tiếng bíp | Kiểm tra âm lượng / chế độ Tập trung (Focus). App dùng `afplay` có sẵn của macOS. |
| Cửa sổ quá to | App tự thu về 96 % màn hình; có thể kéo thanh chia giữa các cột. |
| Chậm / nóng máy | Chọn độ phân giải **640×480** hoặc **720p** trong NGUỒN VIDEO; tắt "Lưới 468 điểm". |

Kiểm tra nhanh không cần mở giao diện:

```bash
cd ~/Downloads/FatigueMonitor
.venv-mac/bin/python tools/check_models.py
```
