#!/bin/bash
# ==================================================================
#  ViBED-Net Fatigue Monitor — CÀI ĐẶT TRÊN macOS (chạy MỘT lần)
#  Cách chạy: mở Terminal, gõ  bash   (có dấu cách), kéo file này vào, Enter.
#  (Hoặc nhấp đúp nếu file đã có quyền chạy.)
# ==================================================================
set -u
cd "$(dirname "$0")" || exit 1
APP_DIR="$(pwd)"
VENV="$APP_DIR/.venv-mac"

echo "== ViBED-Net Fatigue Monitor · cài đặt macOS =="
echo "Thư mục: $APP_DIR"
echo "Máy    : $(sw_vers -productName) $(sw_vers -productVersion) · $(uname -m)"
echo

# 1) Gỡ cờ 'tải từ Internet' (Gatekeeper) + cấp quyền chạy cho các script
xattr -dr com.apple.quarantine "$APP_DIR" 2>/dev/null || true
chmod +x "$APP_DIR/run_mac.command" "$APP_DIR/setup_mac.command" 2>/dev/null || true

# 2) Tìm Python 3.10–3.12 (mediapipe 0.10.21 không có bản cho 3.13)
PY=""
for cand in python3.12 python3.11 python3.10 \
            /opt/homebrew/bin/python3.12 /opt/homebrew/bin/python3.11 /opt/homebrew/bin/python3.10 \
            /usr/local/bin/python3.12 /usr/local/bin/python3.11 /usr/local/bin/python3.10 \
            /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 \
            /Library/Frameworks/Python.framework/Versions/3.11/bin/python3 \
            /Library/Frameworks/Python.framework/Versions/3.10/bin/python3 \
            python3; do
  if command -v "$cand" >/dev/null 2>&1; then
    v=$("$cand" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null)
    case "$v" in
      3.10|3.11|3.12) PY="$(command -v "$cand")"; break ;;
    esac
  fi
done

if [ -z "$PY" ]; then
  echo "❌ Không tìm thấy Python 3.10 / 3.11 / 3.12."
  if command -v brew >/dev/null 2>&1; then
    echo "   Đang cài python@3.11 bằng Homebrew…"
    brew install python@3.11 && PY="$(brew --prefix)/bin/python3.11"
  fi
  if [ -z "$PY" ] || ! "$PY" -V >/dev/null 2>&1; then
    echo
    echo "   Cài Python 3.11 (bản 'macOS 64-bit universal2 installer') tại:"
    echo "       https://www.python.org/downloads/macos/"
    echo "   rồi chạy lại script này."
    open "https://www.python.org/downloads/macos/" 2>/dev/null || true
    read -r -p "Nhấn Enter để đóng…" _
    exit 1
  fi
fi
echo "✔ Python: $PY ($("$PY" -V 2>&1))"

# 3) Môi trường ảo riêng cho app
if [ ! -x "$VENV/bin/python" ]; then
  echo "… tạo môi trường ảo .venv-mac"
  "$PY" -m venv "$VENV" || { echo "❌ Không tạo được venv"; read -r -p "Enter…" _; exit 1; }
fi
VPY="$VENV/bin/python"
"$VPY" -m pip install --upgrade pip wheel >/dev/null

# 4) Thư viện (chỉ ~600 MB, KHÔNG có torch)
echo "… cài thư viện (lần đầu mất 2–5 phút)"
# Gỡ opencv-python nếu lỡ cài — chỉ giữ opencv-contrib-python mà mediapipe cần.
"$VPY" -m pip uninstall -y opencv-python opencv-python-headless >/dev/null 2>&1 || true
if ! "$VPY" -m pip install -r "$APP_DIR/requirements-mac.txt"; then
  echo "❌ Cài thư viện thất bại — xem lỗi phía trên (thường do mạng)."
  read -r -p "Nhấn Enter để đóng…" _
  exit 1
fi

# 5) Kiểm tra nhanh
echo
echo "… kiểm tra"
"$VPY" - <<'PYCHECK'
import sys
ok = True
def check(name, fn):
    global ok
    try:
        r = fn()
        print(f"  ✔ {name}: {r}")
    except Exception as e:
        ok = False
        print(f"  ❌ {name}: {type(e).__name__}: {e}")
import numpy, cv2
check("numpy", lambda: numpy.__version__)
check("opencv", lambda: cv2.__version__)
check("PySide6", lambda: __import__("PySide6").__version__)
check("pyqtgraph", lambda: __import__("pyqtgraph").__version__)
def mp():
    import mediapipe as m
    from mediapipe.python.solutions import face_mesh
    fm = face_mesh.FaceMesh(refine_landmarks=True, min_detection_confidence=0.5)
    fm.close()
    return m.__version__ + " (FaceMesh OK)"
check("mediapipe", mp)
def models():
    sys.path.insert(0, ".")
    from app.core.model_zoo import load_app_models
    from app.config import MODELS_DIR
    am = load_app_models(MODELS_DIR)
    have = [k for k in ("drowsy_hgb", "drowsy_lstm", "yawn") if getattr(am, k) is not None]
    if not have:
        raise RuntimeError("thư mục models/ chưa có mô hình — copy từ máy Windows sau khi "
                           "chạy EXPORT_APP_MODELS.bat " + str(am.errors))
    return ", ".join(have) + (f" · lỗi: {am.errors}" if am.errors else "")
check("mô hình", models)
sys.exit(0 if ok else 3)
PYCHECK
RC=$?

# 6) Xin quyền camera NGAY BÂY GIỜ (từ luồng chính) — macOS sẽ hỏi cho Terminal.
echo
echo "… mở thử camera — nếu macOS hỏi quyền Camera cho Terminal, hãy bấm CHO PHÉP"
"$VPY" -c "
import cv2
c = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
ok = c.isOpened() and c.read()[0]
c.release()
print('  ✔ camera mở được' if ok else '  ⚠ chưa mở được camera: Cài đặt hệ thống > Quyền riêng tư & Bảo mật > Camera > bật Terminal, rồi chạy run_mac.command')
"

echo
if [ $RC -eq 0 ]; then
  echo "XONG. Chạy app bằng:  bash run_mac.command   (hoặc nhấp đúp run_mac.command)"
else
  echo "Cài xong nhưng còn mục ❌ ở trên — đọc HUONG_DAN_MAC.md, mục Sự cố."
fi
read -r -p "Nhấn Enter để đóng…" _
