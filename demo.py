"""Desktop demo: checks whether a face from the camera, an image or a video is real or fake.

    python demo.py                 # choose the source in the app
    python demo.py --webcam        # open the camera (--camera 1 for another one)
    python demo.py --input x.mp4   # open an image or a video
"""
import argparse
import os
import queue
import threading
import time
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from tkinter import filedialog, messagebox, ttk

ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("HF_HOME", os.path.join(ROOT, ".hf_cache"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont, ImageTk  # noqa: E402

from fas.predict import (MAX_FACES, MIN_EYE_DIST_DECIDE, ROI_LABELS, SESSION_FARS, SESSION_FRAMES,  # noqa: E402
                         FaceTracker, SpoofDetector, VideoSource, eye_distance, imread)
from fas.sources import IMAGE_EXT  # noqa: E402

MODES = {
    "Chính xác": os.path.join(ROOT, "results", "r3_multiroi_tb4_split42", "best.pt"),
}
LOST_FACE_RESET = 1.0
LIVE, SPOOF, WAIT, IDLE, UNSURE = "#1f8f4e", "#c62828", "#b26a00", "#6b6b6b", "#e65100"
BG, VIEW_BG = "#f3f3f3", "#202020"
UI_FONT = "Segoe UI"


def pil_font(size, bold=False):
    for name in (("segoeuib.ttf", "arialbd.ttf") if bold else ("segoeui.ttf", "arial.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


class Bar(tk.Canvas):
    def __init__(self, parent, width=290, height=12, side=None):
        super().__init__(parent, width=width, height=height, bg="#e9e9e9", highlightthickness=0)
        self.w, self.h = width, height
        if side:
            self.pack(side=side, pady=2)
        else:
            self.pack(anchor="w", pady=2)

    def set(self, value, color, marker=None):
        self.delete("all")
        self.create_rectangle(0, 0, self.w * max(0.0, min(1.0, value)), self.h, fill=color, width=0)
        if marker is not None:
            mx = self.w * marker
            self.create_line(mx, 0, mx, self.h, fill="black", width=2)


class Session:
    def __init__(self, kind, name, src=None):
        self.kind, self.name, self.src = kind, name, src
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.frame = None
        self.faces = []
        self.tracker = FaceTracker(forget_s=LOST_FACE_RESET)
        self.infer_ms = None
        self.size = None
        self.pending = None
        self.ended = False


class App:
    def __init__(self, root, args):
        self.root, self.args = root, args
        self.pool = ThreadPoolExecutor(1)
        self.ui_calls = queue.Queue()  # worker threads never touch Tk; they queue calls here
        self.detectors, self.det, self.session, self._photo = {}, None, None, None
        self.mode = tk.StringVar(value="Chính xác")
        self.show_regions = tk.BooleanVar(value=True)
        self.details_open = tk.BooleanVar(value=False)
        self._build()
        self.root.after(30, self._tick)
        self._load_model(then=self._autostart)

    def _build(self):
        r = self.root
        r.title("Kiểm tra khuôn mặt thật / giả")
        r.configure(bg=BG)
        sw, sh = r.winfo_screenwidth(), r.winfo_screenheight()
        w, h = min(1100, int(sw * 0.8)), min(780, int(sh * 0.8))
        r.geometry(f"{w}x{h}+{(sw - w) // 2}+{max(0, (sh - h) // 3)}")
        r.minsize(640, 480)

        menubar = tk.Menu(r)
        m_file = tk.Menu(menubar, tearoff=0)
        m_file.add_command(label="Mở camera", accelerator="Ctrl+K", command=self.start_camera)
        m_file.add_command(label="Mở ảnh…", accelerator="Ctrl+O", command=lambda: self.open_file("image"))
        m_file.add_command(label="Mở video…", command=lambda: self.open_file("video"))
        m_file.add_separator()
        m_file.add_command(label="Lưu ảnh kết quả…", accelerator="Ctrl+S", command=self.save)
        m_file.add_separator()
        m_file.add_command(label="Thoát", command=self.close)
        menubar.add_cascade(label="Tệp", menu=m_file)
        m_view = tk.Menu(menubar, tearoff=0)
        m_view.add_checkbutton(label="Hiển thị điểm mắt, mũi, miệng (khi mở Chi tiết)",variable=self.show_regions)
        m_view.add_checkbutton(label="Bảng chi tiết", accelerator="Ctrl+D", variable=self.details_open,
                               command=self._apply_details)
        menubar.add_cascade(label="Xem", menu=m_view)
        m_help = tk.Menu(menubar, tearoff=0)
        m_help.add_command(label="Hướng dẫn", command=self._show_help)
        m_help.add_command(label="Thông tin mô hình", command=self._show_model_info)
        menubar.add_cascade(label="Trợ giúp", menu=m_help)
        r.config(menu=menubar)
        r.bind("<Control-k>", lambda e: self.start_camera())
        r.bind("<Control-o>", lambda e: self.open_file("image"))
        r.bind("<Control-s>", lambda e: self.save())
        r.bind("<Escape>", lambda e: self.stop())
        r.bind("<Control-d>", lambda e: self.toggle_details())
        r.bind("<KeyPress-r>", lambda e: self.retry())
        r.bind("<KeyPress-R>", lambda e: self.retry())

        style = ttk.Style(r)
        if "vista" in style.theme_names():
            style.theme_use("vista")
        style.configure("TButton", font=(UI_FONT, 10), padding=(10, 4))
        style.configure("Big.TButton", font=(UI_FONT, 12), padding=(22, 12))

        bar = tk.Frame(r, bg=BG)
        bar.pack(fill="x", padx=10, pady=(8, 6))
        self.buttons = [ttk.Button(bar, text="Camera", command=self.start_camera),
                        ttk.Button(bar, text="Mở ảnh", command=lambda: self.open_file("image")),
                        ttk.Button(bar, text="Mở video", command=lambda: self.open_file("video"))]
        for b in self.buttons:
            b.pack(side="left", padx=(0, 6))
        self.stop_btn = ttk.Button(bar, text="Dừng", command=self.stop)
        self.stop_btn.pack(side="left")
        self.retry_btn = ttk.Button(bar, text="Kiểm tra lại  (R)", command=self.retry)
        self.retry_btn.pack(side="left", padx=(6, 0))

        res = tk.Frame(r, bg="white", highlightthickness=1, highlightbackground="#dddddd")
        res.pack(side="bottom", fill="x", padx=10, pady=(6, 10))
        self.details_btn = ttk.Button(res, text="Chi tiết  ▸", command=self.toggle_details)
        self.details_btn.pack(side="right", padx=10)
        self.source_lbl = tk.Label(res, text="", font=(UI_FONT, 9), bg="white", fg=IDLE)
        self.source_lbl.pack(side="right", padx=6)
        self.badge = tk.Label(res, text="", font=(UI_FONT, 16, "bold"), fg="white", bg=IDLE, padx=18, pady=6)
        self.badge.pack(side="left", padx=10, pady=10)
        self.detail = tk.Label(res, text="", font=(UI_FONT, 11), bg="white", fg="#333333", justify="left")
        self.detail.pack(side="left", padx=4)

        mid = tk.Frame(r, bg=BG)
        mid.pack(fill="both", expand=True, padx=10)
        self.details = self._build_details(mid)
        self.area = tk.Frame(mid, bg=BG)
        self.area.pack(side="left", fill="both", expand=True)
        self.area.grid_rowconfigure(0, weight=1)
        self.area.grid_columnconfigure(0, weight=1)
        self.view = tk.Label(self.area, bg=VIEW_BG)
        self.view.grid(row=0, column=0, sticky="nsew")
        self.home = tk.Frame(self.area, bg="white", highlightthickness=1, highlightbackground="#dddddd")
        self.home.grid(row=0, column=0, sticky="nsew")
        box = tk.Frame(self.home, bg="white")
        box.place(relx=0.5, rely=0.45, anchor="center")
        tk.Label(box, text="Kiểm tra khuôn mặt thật hay giả", font=(UI_FONT, 18, "bold"),
                 bg="white", fg="#222222").pack()
        tk.Label(box, text="Phát hiện ảnh in, ảnh trên màn hình và mặt nạ 2D/3D.",
                 font=(UI_FONT, 11), bg="white", fg="#555555").pack(pady=(4, 22))
        row = tk.Frame(box, bg="white")
        row.pack()
        for text, cmd in (("Mở camera", self.start_camera), ("Chọn ảnh", lambda: self.open_file("image")),
                          ("Chọn video", lambda: self.open_file("video"))):
            b = ttk.Button(row, text=text, style="Big.TButton", command=cmd)
            b.pack(side="left", padx=8)
            self.buttons.append(b)
        self.loading = ttk.Progressbar(box, mode="indeterminate", length=260)
        self.loading.pack(pady=(24, 4))
        self.loading_lbl = tk.Label(box, text="", font=(UI_FONT, 9), bg="white", fg=IDLE)
        self.loading_lbl.pack()
        r.protocol("WM_DELETE_WINDOW", self.close)
        self._set_result(IDLE, "Chưa có kết quả", "")

    def _build_details(self, parent):
        pw = int(self.root.winfo_fpixels("3.7i"))
        d = tk.Frame(parent, bg="white", highlightthickness=1, highlightbackground="#dddddd", padx=14, pady=4,
                     width=pw)
        d.pack_propagate(False)
        wrap = pw - 40
        self.dv = {}

        def heading(text):
            tk.Label(d, text=text, font=(UI_FONT, 10, "bold"), bg="white", fg="#222222").pack(anchor="w", pady=(7, 1))

        def line(key):
            self.dv[key] = tk.Label(d, text="–", font=(UI_FONT, 9), bg="white", fg="#444444", justify="left",
                                    anchor="w", wraplength=wrap)
            self.dv[key].pack(anchor="w", fill="x")

        heading("Xác suất giả mạo (trung bình phiên)")
        self.dv["prob_bar"] = Bar(d, width=wrap)
        line("prob")
        line("certainty")
        heading("Mức nghi giả mạo theo từng vùng")
        for k, lab in ROI_LABELS.items():
            row = tk.Frame(d, bg="white")
            row.pack(fill="x", pady=1)
            tk.Label(row, text=lab, width=11, anchor="w", font=(UI_FONT, 9), bg="white").pack(side="left")
            bar = Bar(row, width=int(wrap * 0.5), side="left")
            txt = tk.Label(row, text="–", width=5, font=(UI_FONT, 9), bg="white")
            txt.pack(side="left")
            self.dv[f"roi_{k}"] = (bar, txt)
        heading("Phiên kiểm tra")
        line("stats")
        heading("Độ chính xác (người/mặt nạ chưa từng thấy)")
        line("acc")
        return d

    def toggle_details(self):
        self.details_open.set(not self.details_open.get())
        self._apply_details()

    def _apply_details(self):
        w, h = self.root.winfo_width(), self.root.winfo_height()
        pw = int(self.details.cget("width")) + 8
        if self.details_open.get():
            if self.details.winfo_ismapped():
                return
            self.details.pack(side="right", fill="y", padx=(8, 0), before=self.area)
            w += pw
            self.details_btn.config(text="Thu gọn  ◂")
        else:
            if not self.details.winfo_ismapped():
                return
            self.details.pack_forget()
            w -= pw
            self.details_btn.config(text="Chi tiết  ▸")
        sw = self.root.winfo_screenwidth()
        w = min(w, sw - 16)
        self.root.geometry(f"{w}x{h}")
        self.root.update_idletasks()
        if self.root.winfo_x() + w > sw:
            self.root.geometry(f"+{max(0, sw - w - 8)}+{self.root.winfo_y()}")

    def _set_result(self, color, title, detail):
        self.badge.config(text=title, bg=color)
        self.detail.config(text=detail)

    def _set_busy(self, busy, text=""):
        for b in self.buttons:
            b.state(["disabled"] if busy else ["!disabled"])
        if busy:
            self.loading.pack(pady=(24, 4), before=self.loading_lbl)
            self.loading.start(12)
        else:
            self.loading.stop()
            self.loading.pack_forget()
        self.loading_lbl.config(text=text)

    def _show_home(self):
        self.home.tkraise()
        self._set_result(IDLE, "Chưa có kết quả", "")
        self.source_lbl.config(text="")

    def _load_model(self, then=None):
        self.stop()
        self._show_home()
        mode = self.mode.get()
        self._set_busy(True, "Đang tải mô hình… (lần đầu có thể mất vài phút)")

        def work():
            try:
                if mode not in self.detectors:
                    self.detectors[mode] = SpoofDetector(MODES[mode], op=self.args.op, far=self.args.far)
                self.ui_calls.put(lambda: self._model_ready(mode, then))
            except Exception as e:
                msg = str(e)
                self.ui_calls.put(lambda: (self._set_busy(False, "Không tải được mô hình."),
                                           messagebox.showerror("Không tải được mô hình", msg)))

        threading.Thread(target=work, daemon=True).start()

    def _model_ready(self, mode, then):
        self.det = self.detectors[mode]
        self._set_busy(False)
        if then:
            then()

    def _autostart(self):
        if self.args.webcam:
            self.start_camera()
        elif self.args.input:
            self.open_file(path=self.args.input)

    def start_camera(self):
        if self.det is not None:
            self._start(Session("camera", "Camera", self.args.camera), self.args.camera)

    def open_file(self, kind=None, path=None):
        if self.det is None:
            return
        if path is None:
            types = [("Ảnh", "*.jpg *.jpeg *.png *.bmp *.webp")] if kind == "image" else \
                [("Video", "*.mp4 *.mov *.avi *.mkv *.webm")]
            path = filedialog.askopenfilename(title="Chọn ảnh" if kind == "image" else "Chọn video",
                                              filetypes=types + [("Tất cả tệp", "*.*")])
            if not path:
                return
        if path.lower().endswith(IMAGE_EXT):
            self._start_image(path)
        else:
            self._start(Session("video", os.path.basename(path), path), path)

    def _start(self, s, src):
        self.stop()
        self.session = s
        self.view.tkraise()
        self.source_lbl.config(text=s.name)
        threading.Thread(target=self._capture_loop, args=(s, src), daemon=True).start()

    def _start_image(self, path):
        img = imread(path)
        if img is None:
            messagebox.showerror("Không mở được ảnh", path)
            return
        self.stop()
        s = self.session = Session("image", os.path.basename(path), path)
        s.frame = img
        s.faces = s.tracker.update(self.det.find_faces(img, self.args.max_faces), time.time())
        s.pending = self.pool.submit(lambda: [self._score(s, img, f[1], tid) for tid, f in s.faces if f[2]])
        s.ended = True
        self.view.tkraise()
        self.source_lbl.config(text=s.name)

    def _capture_loop(self, s, src):
        cap = VideoSource(src)
        if not cap.cap.isOpened():
            s.ended = True
            msg = ("Không mở được camera. Hãy đóng các ứng dụng khác đang dùng camera (Zoom, Teams, Camera…)."
                   if s.kind == "camera" else f"Không mở được video:\n{src}")
            self.ui_calls.put(lambda: (messagebox.showerror("Lỗi", msg), self._show_home()))
            return
        period = 1.0 / min(max(cap.fps, 1), 60)
        s.size = cap.size
        try:
            while not s.stop.is_set():
                t0 = time.time()
                frame = cap.read()
                if frame is None:
                    break
                if s.kind == "camera":
                    frame = cv2.flip(frame, 1)
                faces = self.det.find_faces(frame, self.args.max_faces)
                now = time.time()
                with s.lock:
                    s.frame, s.faces = frame, s.tracker.update(faces, now)
                    busy = s.pending is not None and not s.pending.done()
                    ready = [(tid, f) for tid, f in s.faces if f[2]]
                    nxt = min(ready, key=lambda c: s.tracker.tracks[c[0]].last_scored) if ready and not busy else None
                    if nxt:
                        s.tracker.tracks[nxt[0]].last_scored = now
                if nxt:
                    s.pending = self.pool.submit(self._score, s, frame, nxt[1][1], nxt[0])
                if s.kind == "video":
                    time.sleep(max(0.0, period - (time.time() - t0)))
        finally:
            cap.release()
            if s.pending is not None:
                s.pending.result()
            s.ended = True

    def _score(self, s, frame, pts, tid):
        t = time.time()
        p, rois = self.det.score_faces([frame], [pts])
        with s.lock:
            tr = s.tracker.tracks.get(tid)
            if tr is not None:
                tr.scores.append(float(p[0]))
                tr.rois.append(rois[0])
            s.infer_ms = (time.time() - t) * 1000

    def stop(self):
        if self.session is not None:
            self.session.stop.set()

    def retry(self):
        s = self.session
        if s is None or self.det is None:
            return
        if s.kind == "camera" and not s.ended:
            with s.lock:
                for tr in s.tracker.tracks.values():
                    tr.scores, tr.rois, tr.last_scored = [], [], 0.0
        elif s.kind == "camera":
            self.start_camera()
        else:
            self.open_file(path=s.src)

    def _result(self, s, tid):
        with s.lock:
            tr = s.tracker.tracks.get(tid)
            if tr is None or not tr.scores:
                return None, None, {"n": 0}, {}
            scores = tr.scores[-SESSION_FRAMES:] if s.kind == "camera" else list(tr.scores)
            rois = tr.rois[-SESSION_FRAMES:] if s.kind == "camera" else list(tr.rois)
        state, info = self.det.decide_session(scores, rois, n_needed=1)
        p = float(np.mean(scores))
        roi = {k: float(np.mean([r[k] for r in rois])) for k in rois[0]} if rois and rois[0] else {}
        return state, p, info, roi

    @staticmethod
    def _label(state, info):
        if state == "unsure":
            return UNSURE, "Không chắc chắn"
        return (LIVE, "Thật") if state == "live" else (SPOOF, "Giả mạo")

    def _tick(self):
        while not self.ui_calls.empty():
            self.ui_calls.get_nowait()()
        s = self.session
        if s is not None and s.frame is not None and self.det is not None:
            with s.lock:
                frame, faces = s.frame, list(s.faces)
            results = [(tid, face, self._result(s, tid)) for tid, face in faces]
            self._draw(frame, results)
            self._update_result(s, results)
            if self.details.winfo_ismapped():
                self._update_details(s, results)
        self.root.after(30, self._tick)

    def _draw(self, frame, results):
        W, H = max(self.view.winfo_width(), 2), max(self.view.winfo_height(), 2)
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        scale = min(W / img.width, H / img.height)
        img = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))))
        d = ImageDraw.Draw(img)
        many = len(results) > 1
        for i, (_, face, (state, p, info, _)) in enumerate(results):
            (x, y, w, h) = face[0] * scale
            if not face[2]:
                color, text = WAIT, "Lại gần hơn"
            elif state is None:
                color, text = WAIT, "Đang kiểm tra…"
            else:
                color, text = self._label(state, info)
            if many:
                text = f"{i + 1} · {text}"
            if self.details_open.get() and self.show_regions.get():
                self._draw_points(d, face[1] * scale)
            d.rounded_rectangle([x, y, x + w, y + h], radius=8, outline=color, width=3)
            f = pil_font(max(14, min(26, int(w * 0.09))), bold=True)
            tw, th = d.textbbox((0, 0), text, font=f)[2:]
            ty = y - th - 14 if y - th - 14 > 0 else y + h + 6
            tx = max(0, min(x, img.width - tw - 16))
            d.rounded_rectangle([tx, ty, tx + tw + 16, ty + th + 10], radius=6, fill=color)
            d.text((tx + 8, ty + 3), text, font=f, fill="white")
        self._photo = ImageTk.PhotoImage(img)
        self.view.config(image=self._photo)

    @staticmethod
    def _draw_points(d, pts):
        for px, py in pts:
            d.ellipse([px - 4, py - 4, px + 4, py + 4], fill="#ffd54f", outline="black")

    @staticmethod
    def _why(state, info):
        n, live, need, nc = info["n"], info["live"], info["need"], info["conflicts"]
        if state == "live":
            return f"{live}/{n} khung giống người thật (cần ≥ {need})."
        if state == "unsure":
            return (f"Các vùng mặt mâu thuẫn nhau ở {nc}/{n} khung. "
                    "Đổi góc nhìn, ánh sáng hoặc tháo kính rồi bấm Kiểm tra lại (R).")
        return (f"Chỉ {live}/{n} khung giống người thật (cần ≥ {need}). "
                "Nếu là người thật, bấm Kiểm tra lại (R).")

    def _update_details(self, s, results):
        dv, det = self.dv, self.det
        t, q = det.session["t"], det.session["q"]
        state, p, info, roi = results[0][2] if results else (None, None, {"n": 0}, {})
        if p is None:
            dv["prob_bar"].set(0, IDLE)
            dv["prob"].config(text="Chưa có lần chấm nào.")
            dv["certainty"].config(text="")
        else:
            color = WAIT if state is None else self._label(state, info)[0]
            dv["prob_bar"].set(p, color, marker=t)
            dv["prob"].config(text=f"{p:.1%}  (một khung tính là thật khi < {t:.1%})"
                                   + ("  · khuôn mặt 1 (lớn nhất)" if len(results) > 1 else ""))
            dv["certainty"].config(text=(
                f"Khung giống thật: {info['live']}/{info['n']}, cần ≥ {q:.0%} số khung. "
                + ("" if state is None else self._why(state, info))
                + (f" Khung có vùng mặt mâu thuẫn: {info['conflicts']}." if info["conflicts"] and state != "unsure"
                   else "")))
        for k in ROI_LABELS:
            bar, txt = dv[f"roi_{k}"]
            v = roi.get(k)
            bar.set(0 if v is None else v, IDLE if v is None else (SPOOF if v >= 0.5 else LIVE))
            txt.config(text="–" if v is None else f"{v:.0%}")
        basis = {"camera": f"mỗi khuôn mặt: {SESSION_FRAMES} lần chấm gần nhất, cập nhật liên tục",
                 "video": "mỗi khuôn mặt: tất cả khung đã chấm" + (" (hết video)" if s.ended else ""),
                 "image": "1 ảnh"}[s.kind]
        ms = f"{s.infer_ms:.0f} ms/lần chấm" if s.infer_ms else "–"
        lines = [f"Kết luận: {basis}", f"Luật phiên: FAR mục tiêu {det.far:.0%} (t = {t:.3f}, q = {q:.0%})",
                 f"Thời gian chấm: {ms} · thiết bị: {det.device}"]
        if s.size:
            lines.append(f"Độ phân giải: {s.size[0]}×{s.size[1]}")
        if results:
            lines.append(f"Cỡ khuôn mặt 1: hai mắt cách {eye_distance(results[0][1][1]):.0f} px "
                         f"(cần ≥ {MIN_EYE_DIST_DECIDE} px để kết luận)")
        if len(results) > 1:
            for i, (_, face, (st, pi, inf, _)) in enumerate(results):
                what = ("quá nhỏ" if not face[2] else "đang kiểm tra" if st is None else
                        f"{self._label(st, inf)[1]}: {inf['live']}/{inf['n']} khung giống thật")
                lines.append(f"Khuôn mặt {i + 1}: {what}")
        dv["stats"].config(text="\n".join(lines))
        dv["acc"].config(text="\n".join(self._accuracy_lines()) or "–")

    def _accuracy_lines(self):
        det, out = self.det, []
        sr = det.session_report
        if sr:
            out.append(f"Theo phiên (luật đang dùng): tấn công lọt {sr['FAR']:.1%} "
                       f"({int(sr['attack_accepted'])}/{int(sr['n_attack'])}) · người thật bị từ chối "
                       f"{sr['FRR']:.1%} ({int(sr['live_rejected'])}/{int(sr['n_live'])})")
        rep = det.test_report or {}
        for lvl, name in (("video", "Theo video, ngưỡng EER"), ("frame", "Theo từng ảnh, ngưỡng EER")):
            if lvl in rep:
                x = rep[lvl]
                out.append(f"{name}: tấn công lọt {x['APCER']:.1%} · người thật bị từ chối {x['BPCER']:.1%}")
        return out

    def _update_result(self, s, results):
        if not results:
            hint = "Nhìn thẳng vào camera." if s.kind == "camera" else "Không tìm thấy khuôn mặt trong ảnh/video."
            self._set_result(IDLE, "Không thấy khuôn mặt", hint)
            return
        if len(results) == 1:
            _, face, (state, p, info, _) = results[0]
            if not face[2]:
                self._set_result(WAIT, "Khuôn mặt quá nhỏ",
                                 f"Hai mắt cách {eye_distance(face[1]):.0f} px, cần ≥ {MIN_EYE_DIST_DECIDE} px. "
                                 "Lại gần camera hơn.")
            elif state is None:
                self._set_result(WAIT, "Đang kiểm tra…", "Giữ yên khuôn mặt vài giây.")
            else:
                detail = self._why(state, info)
                if s.kind == "video" and state != "unsure":
                    detail += " Kết luận cho cả video." if s.ended else " Đang phát…"
                title = {"live": "MẶT THẬT", "spoof": "GIẢ MẠO", "unsure": "KHÔNG CHẮC CHẮN"}[state]
                self._set_result(self._label(state, info)[0], title, detail)
            return
        states = [r[0] if f[2] else "small" for _, f, r in results]
        n_live, n_spoof, n_unsure = states.count("live"), states.count("spoof"), states.count("unsure")
        n_wait, n_small = states.count(None), states.count("small")
        parts = [f"{len(results)} khuôn mặt: {n_live} thật, {n_spoof} giả mạo"]
        if n_unsure:
            parts.append(f"{n_unsure} không chắc chắn")
        if n_wait:
            parts.append(f"{n_wait} đang kiểm tra")
        if n_small:
            parts.append(f"{n_small} quá nhỏ")
        if n_spoof:
            self._set_result(SPOOF, "CÓ GIẢ MẠO", ", ".join(parts))
        elif n_unsure:
            self._set_result(UNSURE, "KHÔNG CHẮC CHẮN", ", ".join(parts))
        elif n_wait or not n_live:
            self._set_result(WAIT, "Đang kiểm tra…", ", ".join(parts))
        else:
            self._set_result(LIVE, "TẤT CẢ MẶT THẬT", ", ".join(parts))

    def save(self):
        if self._photo is None:
            return
        os.makedirs(os.path.join(ROOT, "demo_outputs"), exist_ok=True)
        path = filedialog.asksaveasfilename(
            title="Lưu ảnh kết quả", initialdir=os.path.join(ROOT, "demo_outputs"),
            initialfile=time.strftime("ket_qua_%Y%m%d_%H%M%S.png"), defaultextension=".png",
            filetypes=[("Ảnh PNG", "*.png")])
        if path:
            ImageTk.getimage(self._photo).save(path)

    def _show_help(self):
        messagebox.showinfo("Hướng dẫn", (
            "• Mở camera: ngồi đủ sáng, nhìn thẳng, cách camera khoảng 30–60 cm và giữ yên vài giây. "
            "Khuôn mặt cần đủ lớn (hai mắt cách nhau ≥ 80 px) mới được kết luận.\n"
            f"• Kết luận cập nhật liên tục theo {SESSION_FRAMES} lần chấm gần nhất của mỗi khuôn mặt. Chỉ kết luận "
            "MẶT THẬT khi đủ nhiều khung giống người thật; ưu tiên chặn giả mạo, nên người thật đôi khi bị từ chối. "
            "Khi đó bấm Kiểm tra lại (R) để xoá các lần chấm cũ và chấm lại từ đầu.\n"
            "• KHÔNG CHẮC CHẮN: vùng toàn mặt và các vùng mắt/miệng/cằm mâu thuẫn nhau (ví dụ ánh sáng lạ, "
            "kính phản chiếu). Đổi góc, ánh sáng rồi Kiểm tra lại.\n"
            "• Khuôn mặt rời khung hình hơn 1 giây thì được chấm lại từ đầu.\n"
            "• Để thử giả mạo: đưa ảnh in, ảnh trên điện thoại hoặc mặt nạ trước camera.\n"
            "• Chọn ảnh / Chọn video: kiểm tra tệp có sẵn.\n"
            "• Nhiều người trong khung hình: mỗi khuôn mặt (tối đa 3, lớn nhất trước) có kết luận riêng; "
            "các mặt được chấm lần lượt nên mỗi mặt cập nhật chậm hơn.\n"
            "• Nút Chi tiết (Ctrl+D): xác suất giả mạo, mức nghi giả mạo theo từng vùng (mắt, miệng, cằm; "
            "càng cao càng giống giả) và độ chính xác.\n"
            "• Bình thường chỉ hiện khung mặt và kết luận. Khi mở Chi tiết, khuôn mặt có thêm các điểm "
            "mắt, mũi, miệng (tắt được trong menu Xem).\n"
            "• R: kiểm tra lại · Esc: dừng · Ctrl+S: lưu ảnh kết quả."))

    def _show_model_info(self):
        if self.det is None:
            return
        d = self.det
        lines = ["Mô hình multi-ROI (khuôn mặt, mắt, miệng, cằm), train 4 block, dữ liệu AxonData + Zalo", "",
                 *self._accuracy_lines(), "",
                 "Đánh giá trên tập test: người và video không có trong dữ liệu huấn luyện.",
                 "Chưa kiểm chứng trên camera của máy này (dùng tools/calibrate_session.py).",
                 f"Luật phiên: FAR mục tiêu {d.far:.0%}, {SESSION_FRAMES} khung, khung thật khi xác suất "
                 f"< {d.session['t']:.3f}, cần ≥ {d.session['q']:.0%} khung thật."]
        messagebox.showinfo("Thông tin mô hình", "\n".join(lines))

    def close(self):
        self.stop()
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--webcam", action="store_true", help="open the camera right away")
    ap.add_argument("--camera", type=int, default=0, help="camera index (0 = built-in laptop camera)")
    ap.add_argument("--input", help="image or video to open right away")
    ap.add_argument("--max-faces", type=int, default=MAX_FACES,
                    help=f"faces checked per frame, largest first (default {MAX_FACES}; 1 = largest face only)")
    ap.add_argument("--op", choices=("eer", "apcer1", "apcer5"), default="eer",
                    help="frame operating point shown in the accuracy numbers (default eer)")
    ap.add_argument("--far", type=float, choices=SESSION_FARS, default=SESSION_FARS[0],
                    help="target share of attack sessions accepted; picks the session rule (default 0.01)")
    args = ap.parse_args()
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    root = tk.Tk()
    App(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()
