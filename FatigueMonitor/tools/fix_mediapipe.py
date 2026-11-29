# -*- coding: utf-8 -*-
"""
fix_mediapipe.py — Chẩn đoán (và sửa) cài đặt mediapipe hỏng.
==============================================================
VÌ SAO CẦN SCRIPT NÀY THAY VÌ ĐOÁN TIẾP
----------------------------------------
Triệu chứng đang gặp có HAI nguyên nhân hoàn toàn khác nhau, và chúng đòi hai cách sửa
trái ngược:

  (A) `import mediapipe` trả về một NAMESPACE PACKAGE — tức thư mục `mediapipe/` tồn tại
      trong site-packages nhưng KHÔNG có `__init__.py`. Python vẫn cho import thành công,
      trả về một module rỗng, nên `mp.solutions` không tồn tại và `mediapipe.python` cũng
      không. Nguyên nhân: các lần `--force-reinstall` liên tiếp gỡ dở dang — trên Windows,
      file đang bị tiến trình khác giữ (app đang chạy, hoặc phần mềm diệt virus quét) thì
      xoá không được, để lại thư mục què. Đúng loại cảnh báo
      "Failed to remove contents in a temporary directory" mà pip đã in ra.
      -> Sửa: XOÁ HẲN thư mục rồi cài lại.

  (B) Bản mediapipe đó thật sự không còn API Solutions.
      -> Sửa: hạ xuống bản có API đó.

Phân biệt bằng một dấu hiệu duy nhất: `mediapipe.__file__`.
Là `None` -> namespace package -> trường hợp (A). Có đường dẫn thật -> trường hợp (B).

CÁCH DÙNG
---------
    python tools\\fix_mediapipe.py              # chỉ CHẨN ĐOÁN, không đụng gì
    python tools\\fix_mediapipe.py --fix        # dọn thư mục hỏng rồi cài lại

⚠️ ĐÓNG ỨNG DỤNG TRƯỚC KHI CHẠY `--fix`. Nếu `python run.py` còn đang mở, Windows khoá
các file .pyd/.dll của mediapipe và việc xoá sẽ thất bại y như những lần trước.

Kết quả luôn được ghi ra `logs\\chan_doan_mediapipe.txt` để gửi lại cho người hỗ trợ.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import os
import shutil
import site
import subprocess
import sys
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
OUT_FILE = APP_ROOT / "logs" / "chan_doan_mediapipe.txt"

# ĐO ĐƯỢC, KHÔNG PHẢI PHỎNG ĐOÁN: mediapipe 0.10.32 đã KHÔNG còn API Solutions.
# Nội dung gói chỉ còn: __init__.py, modules/, tasks/ — không có python/, không có solutions.
# Nghĩa là Google xoá Solutions từ trong chính dòng 0.10.3x, chứ không đợi tới 1.0.
# Vì vậy ghim "<1.0" là CHƯA ĐỦ, phải ghim xuống một bản cụ thể còn Solutions.
#
# Không hard-code một con số rồi hy vọng: script sẽ CÀI THỬ lần lượt từ mới xuống cũ,
# mỗi lần kiểm chứng bằng một tiến trình Python MỚI, và dừng ở bản đầu tiên chạy được.
CANDIDATE_VERSIONS = [
    "0.10.21", "0.10.20", "0.10.18", "0.10.14",
    "0.10.13", "0.10.11", "0.10.10", "0.10.9",
]

VERIFY_CODE = (
    "import mediapipe as m;"
    "import mediapipe.python.solutions.face_mesh as fm;"
    "f=fm.FaceMesh(static_image_mode=False,max_num_faces=1,"
    "refine_landmarks=True,min_detection_confidence=0.5);"
    "f.close();"
    "print('VERIFY_OK', m.__version__)"
)


class Tee:
    """In ra màn hình VÀ ghi file cùng lúc — người dùng đọc ngay, vẫn có file để gửi."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "w", encoding="utf-8")

    def __call__(self, *args):
        line = " ".join(str(a) for a in args)
        print(line)
        self.f.write(line + "\n")
        self.f.flush()

    def close(self):
        self.f.close()


def section(p, title):
    p("")
    p("=" * 72)
    p(title)
    p("=" * 72)


def site_dirs() -> list:
    """Mọi thư mục site-packages mà interpreter này thực sự dùng."""
    dirs = []
    try:
        dirs.extend(site.getsitepackages())
    except Exception:
        pass
    try:
        u = site.getusersitepackages()
        if isinstance(u, str):
            dirs.append(u)
        else:
            dirs.extend(u)
    except Exception:
        pass
    out, seen = [], set()
    for d in dirs:
        rd = os.path.normcase(os.path.abspath(d))
        if rd not in seen and os.path.isdir(d):
            seen.add(rd)
            out.append(d)
    return out


def find_mediapipe_dirs(p) -> list:
    """
    Tìm MỌI thứ tên 'mediapipe' trên sys.path + site-packages.
    Nhiều bản cùng lúc là nguyên nhân kinh điển của kiểu lỗi này.
    """
    found = []
    roots = list(dict.fromkeys([d for d in sys.path if d and os.path.isdir(d)] + site_dirs()))
    for root in roots:
        try:
            for name in os.listdir(root):
                low = name.lower()
                if low == "mediapipe" or low.startswith("mediapipe-") or low.startswith("mediapipe."):
                    full = os.path.join(root, name)
                    found.append(full)
                # Thư mục rác do pip gỡ dở trên Windows: tên bắt đầu bằng '~'
                if low.startswith("~") and "ediapipe" in low:
                    found.append(os.path.join(root, name))
        except Exception:
            continue
    return found


def describe_package_dir(p, path: str) -> None:
    p(f"  {path}")
    if not os.path.isdir(path):
        p(f"      (là FILE, không phải thư mục)")
        return
    try:
        entries = sorted(os.listdir(path))
    except Exception as exc:
        p(f"      không đọc được: {exc}")
        return
    has_init = "__init__.py" in entries
    p(f"      __init__.py: {'CÓ' if has_init else '❌ KHÔNG CÓ  <-- đây là thư mục què'}")
    p(f"      python/    : {'CÓ' if 'python' in entries else '❌ KHÔNG CÓ'}")
    p(f"      số mục con : {len(entries)}")
    p(f"      vài mục    : {', '.join(entries[:10])}")


def diagnose(p) -> dict:
    facts = {}

    section(p, "1. INTERPRETER ĐANG DÙNG")
    p(f"sys.executable : {sys.executable}")
    p(f"phiên bản      : {sys.version.split()[0]}")
    p(f"thư mục hiện tại: {os.getcwd()}")
    facts["exe"] = sys.executable

    section(p, "2. site-packages")
    for d in site_dirs():
        p(f"  {d}")

    section(p, "3. sys.path (theo THỨ TỰ ưu tiên import)")
    for i, d in enumerate(sys.path):
        mark = ""
        try:
            if d and os.path.isdir(d) and "mediapipe" in [x.lower() for x in os.listdir(d)]:
                mark = "   <-- có thư mục 'mediapipe' ở đây"
        except Exception:
            pass
        p(f"  [{i}] {d or '(thư mục hiện tại)'}{mark}")

    section(p, "4. MỌI THƯ MỤC 'mediapipe' TÌM THẤY")
    dirs = find_mediapipe_dirs(p)
    if not dirs:
        p("  (không tìm thấy gì — mediapipe chưa được cài)")
    for d in dirs:
        describe_package_dir(p, d)
    facts["dirs"] = dirs

    section(p, "5. THỬ IMPORT")
    spec = importlib.util.find_spec("mediapipe")
    if spec is None:
        p("  find_spec('mediapipe') -> None  (Python không thấy gói này)")
        facts["kind"] = "missing"
    else:
        p(f"  origin      : {spec.origin}")
        p(f"  search paths: {list(spec.submodule_search_locations or [])}")
        if spec.origin is None:
            p("")
            p("  ❌ origin = None  ->  ĐÂY LÀ NAMESPACE PACKAGE.")
            p("     Thư mục 'mediapipe' tồn tại nhưng KHÔNG có __init__.py.")
            p("     Python vẫn cho `import mediapipe` chạy, trả về module RỖNG —")
            p("     nên `mp.solutions` và `mediapipe.python` đều không tồn tại.")
            p("     => Bản cài bị hỏng, phải XOÁ THƯ MỤC rồi cài lại.")
            facts["kind"] = "namespace"
        else:
            facts["kind"] = "real"

    try:
        import mediapipe as mp
        p(f"  mediapipe.__file__    : {getattr(mp, '__file__', None)}")
        p(f"  mediapipe.__version__ : {getattr(mp, '__version__', '(không có)')}")
        p(f"  có thuộc tính solutions: {hasattr(mp, 'solutions')}")
    except Exception as exc:
        p(f"  import mediapipe THẤT BẠI: {type(exc).__name__}: {exc}")

    for mod in ("mediapipe.python", "mediapipe.python.solutions",
                "mediapipe.python.solutions.face_mesh"):
        try:
            importlib.import_module(mod)
            p(f"  import {mod:<40} OK")
        except Exception as exc:
            p(f"  import {mod:<40} ❌ {type(exc).__name__}: {exc}")

    section(p, "6. PIP GHI NHẬN GÌ")
    for pkg in ("mediapipe", "protobuf", "numpy", "opencv-python", "opencv-contrib-python"):
        try:
            r = subprocess.run([sys.executable, "-m", "pip", "show", pkg],
                               capture_output=True, text=True, timeout=60)
            ver = loc = "?"
            for line in r.stdout.splitlines():
                if line.startswith("Version:"):
                    ver = line.split(":", 1)[1].strip()
                if line.startswith("Location:"):
                    loc = line.split(":", 1)[1].strip()
            p(f"  {pkg:<24} {ver:<14} {loc if ver != '?' else '(chưa cài)'}")
        except Exception as exc:
            p(f"  {pkg:<24} lỗi khi hỏi pip: {exc}")

    return facts


def do_fix(p, facts) -> int:
    section(p, "7. SỬA")

    # Chặn sớm: app đang chạy sẽ khoá file, xoá chắc chắn thất bại.
    p("⚠️ Hãy chắc chắn ỨNG DỤNG ĐÃ ĐÓNG (không còn cửa sổ `python run.py` nào).")
    p("   Nếu chưa, bấm Ctrl+C rồi đóng app, sau đó chạy lại script này.")
    p("")

    targets = [d for d in facts.get("dirs", [])
               if os.path.isdir(d) and os.path.basename(d).lower().startswith(("mediapipe", "~"))]
    if targets:
        p("Sẽ xoá các thư mục sau:")
        for d in targets:
            p(f"  - {d}")
        p("")
        for d in targets:
            try:
                shutil.rmtree(d)
                p(f"  đã xoá: {d}")
            except Exception as exc:
                p(f"  ❌ KHÔNG xoá được {d}")
                p(f"     {type(exc).__name__}: {exc}")
                p("     Gần như luôn do file đang bị khoá. Đóng hết cửa sổ Python/app")
                p("     (kể cả Jupyter), tắt tạm phần mềm diệt virus, rồi chạy lại.")
                return 2
    else:
        p("Không có thư mục nào cần xoá.")

    p("")
    p("Dò bản mediapipe còn API Solutions (thử từ mới xuống cũ).")
    p("Mỗi bản được kiểm chứng bằng một TIẾN TRÌNH PYTHON MỚI — tiến trình hiện tại đã")
    p("cache module cũ nên import lại ở đây sẽ cho kết quả sai lệch.")
    p("")

    for ver in CANDIDATE_VERSIONS:
        p("-" * 72)
        p(f"Thử mediapipe=={ver}")
        cmd = [sys.executable, "-m", "pip", "install", "--no-cache-dir",
               "--disable-pip-version-check", f"mediapipe=={ver}", "numpy<2"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            tail = (r.stderr or r.stdout).strip().splitlines()[-3:]
            p(f"  pip không cài được bản này:")
            for line in tail:
                p(f"    {line}")
            continue

        check = subprocess.run([sys.executable, "-c", VERIFY_CODE],
                               capture_output=True, text=True)
        if check.returncode == 0 and "VERIFY_OK" in check.stdout:
            p(f"  ✅ {check.stdout.strip()}")
            p("")
            p("=" * 72)
            p(f"THÀNH CÔNG — mediapipe {ver} còn đầy đủ API Solutions.")
            p("=" * 72)
            p("")
            p("Ghim lại để lần sau pip không tự nâng lên bản đã xoá Solutions:")
            p(f"    mediapipe=={ver}")
            p("")
            p("Chạy lại ứng dụng:  python run.py")
            return 0

        err = (check.stderr or check.stdout).strip().splitlines()
        p(f"  ❌ bản này cũng không có Solutions: {err[-1] if err else '(không rõ)'}")

    p("")
    p("=" * 72)
    p("❌ KHÔNG BẢN 0.10.x NÀO CÒN API SOLUTIONS CHẠY ĐƯỢC TRÊN MÁY NÀY.")
    p("=" * 72)
    p("Nghĩa là phải chuyển ứng dụng sang MediaPipe Tasks (FaceLandmarker).")
    p("Gửi file này cho người hỗ trợ — việc đó cần sửa feature_extractor.py,")
    p("không phải thứ script này làm thay được.")
    return 4


def main() -> int:
    ap = argparse.ArgumentParser(description="Chẩn đoán/sửa cài đặt mediapipe")
    ap.add_argument("--fix", action="store_true",
                    help="xoá thư mục mediapipe hỏng rồi cài lại (ĐÓNG APP TRƯỚC)")
    args = ap.parse_args()

    p = Tee(OUT_FILE)
    try:
        facts = diagnose(p)
        rc = 0
        if args.fix:
            rc = do_fix(p, facts)
        else:
            section(p, "BƯỚC TIẾP THEO")
            kind = facts.get("kind")
            if kind == "namespace":
                p("Chẩn đoán: BẢN CÀI HỎNG (namespace package) — thư mục không có __init__.py.")
                p("Chạy:  python tools\\fix_mediapipe.py --fix     (nhớ đóng app trước)")
            elif kind == "missing":
                p("mediapipe chưa được cài. Chạy:")
                p("  python tools\\fix_mediapipe.py --fix")
            else:
                p("mediapipe nạp được, nhưng nếu mục 5 báo thiếu `mediapipe.python.solutions`")
                p("thì bản đang cài đã XOÁ API Solutions (đo được: 0.10.32 trở lên là vậy).")
                p("Chạy:  python tools\\fix_mediapipe.py --fix     (nhớ đóng app trước)")
        p("")
        p(f"Đã ghi báo cáo ra: {OUT_FILE}")
        return rc
    finally:
        p.close()


if __name__ == "__main__":
    sys.exit(main())
