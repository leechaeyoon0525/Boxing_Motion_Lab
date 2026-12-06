import json
import math
import queue
import shutil
import tempfile
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
import torch
from PIL import Image, ImageTk

from p1_2_post_processing import load_motion, nominal_fps, resample_motion
from p3_train_mlp import ActionMLP
from p3_train_body_features import make_features, FEATURE_NAMES


ROOT = Path(__file__).resolve().parents[1]
NAMES = ["Attack", "Defense", "Footwork"]
FPS = 30.0
WINDOW = 30
STRIDE = 15
MAX_SECONDS = 60
BG = "#101923"
FG = "#E8EFF6"
GREEN = "#7EE0AD"
RED = "#FF9696"
MUTED = "#A8B8C9"
EDGES = [(11,12),(11,13),(13,15),(15,17),(15,19),(15,21),
         (12,14),(14,16),(16,18),(16,20),(16,22),
         (11,23),(12,24),(23,24),(23,25),(25,27),(27,29),
         (29,31),(27,31),(24,26),(26,28),(28,30),(30,32),
         (28,32),(0,7),(0,8)]


def predict(path, X, size):
    model = ActionMLP(input_size=size, num_classes=3)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    with torch.inference_mode():
        p = model(torch.from_numpy(X.astype(np.float32))).softmax(1).numpy()
    if p.shape != (len(X), 3) or not np.isfinite(p).all():
        raise ValueError("Invalid model output")
    return p


def infer_motion(raw, source_fps):
    used_fps = nominal_fps(source_fps)
    motion = resample_motion(raw, used_fps)
    starts = np.arange(0, len(motion) - WINDOW + 1, STRIDE, dtype=int)
    if not len(starts):
        raise ValueError("Video is too short: at least 30 normalized frames required.")
    X = np.stack([motion[s:s+WINDOW].reshape(WINDOW, 99) for s in starts])
    for folder in ("dataset", "dataset_extra_attack"):
        labels = json.loads((ROOT / "data" / folder / "labels.json").read_text(encoding="utf-8"))
        if labels != {"attack": 0, "defense": 1, "footwork": 2}:
            raise ValueError("Label mapping mismatch")
    final = ROOT / "checkpoints" / "extra_attack"
    with np.load(final / "feature_scaler.npz", allow_pickle=False) as scaler:
        mean, std = scaler["mean"], scaler["std"]
        names = scaler["feature_names"].tolist()
    expected = [f"{s}_{n}" for s in ("mean", "std", "p90") for n in FEATURE_NAMES]
    if (names != expected or mean.shape != (45,) or std.shape != (45,)
            or not np.isfinite(mean).all() or not np.isfinite(std).all()
            or np.any(std <= 0)):
        raise ValueError("Final model feature scaler mismatch")
    F = ((make_features(X) - mean) / std).astype(np.float32)
    if F.shape != (len(X), 45) or not np.isfinite(F).all():
        raise ValueError("Invalid body features")
    a = predict(ROOT / "checkpoints" / "best_mlp.pth", X, WINDOW * 99)
    f = predict(final / "best_mlp.pth", F, 45)
    return starts, a, f, used_fps


def read_previews(path):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    frames = []
    try:
        if not cap.isOpened():
            raise ValueError("Cannot open selected video")
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        if cap.get(cv2.CAP_PROP_ORIENTATION_AUTO) != 1:
            raise ValueError("Automatic video rotation is unavailable")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid video FPS")
        limit = min(int(MAX_SECONDS * fps), 3600)
        if cap.get(cv2.CAP_PROP_FRAME_COUNT) > limit:
            raise ValueError("Use a short video (up to 60 seconds / 3600 frames).")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if len(frames) >= limit:
                raise ValueError("Video exceeds demo length limit")
            h, w = frame.shape[:2]
            scale = min(480 / w, 640 / h, 1.0)
            frame = cv2.resize(frame, (max(1, int(w*scale)), max(1, int(h*scale))),
                               interpolation=cv2.INTER_AREA)
            ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                raise ValueError("Cannot prepare video preview")
            frames.append(jpg)
    finally:
        cap.release()
    if not frames:
        raise ValueError("No readable frames")
    return fps, frames


def analyze(path, events):
    # Always extract the selected video again. No prediction CSV is used.
    from p1_extract_local_videos import extract_3d_keypoints
    with tempfile.TemporaryDirectory(prefix="boxing_demo_") as folder:
        source = Path(folder) / "input.mp4"
        shutil.copyfile(path, source)
        events.put(("status", "1/3  Reading video..."))
        fps, frames = read_previews(source)
        events.put(("status", "2/3  Extracting MediaPipe 3D landmarks..."))
        npz = Path(folder) / "pose.npz"
        extract_3d_keypoints(source, npz)
        raw = load_motion(npz)
        if len(raw) != len(frames):
            raise ValueError("Missing pose frames. This clip cannot be evaluated with the current pipeline.")
        events.put(("status", "3/3  Running Baseline and Final MLP..."))
        starts, a, f, used_fps = infer_motion(raw, fps)
    return dict(frames=frames, raw=raw, fps=fps, used_fps=used_fps,
                starts=starts, a=a, f=f)


def label(p):
    return NAMES[int(p.argmax())].upper()


def score(p):
    return f"{label(p)}  {p.max():.1%}"


def project(points, yaw):
    # Orthographic projection of genuine 3D coordinates, Y-up.
    t = math.radians(yaw)
    x = points[...,0] * math.cos(t) + points[...,2] * math.sin(t)
    z = -points[...,0] * math.sin(t) + points[...,2] * math.cos(t)
    y = points[...,1] * math.cos(math.radians(12)) - z * math.sin(math.radians(12))
    return np.stack([x, -y], axis=-1)


class Demo:
    def __init__(self, root):
        self.root = root
        root.title("Boxing Action Recognition | Offline Demo")
        root.geometry("1220x790")
        root.minsize(1000, 670)
        self.path = None
        self.data = None
        self.events = queue.Queue()
        self.busy = False
        self.timer = None
        self.index = 0
        self.forced = None
        self.updating = False
        self.photo = None
        self.truth = tk.StringVar(value="Unknown")
        self.view = tk.StringVar(value="Oblique")
        self.rate = tk.StringVar(value="1x")
        self.status = tk.StringVar(value="Choose a video to begin.")
        self.file_text = tk.StringVar(value="No video selected")
        self.time_text = tk.StringVar(value="0.00s / 0.00s")

        style = ttk.Style(root)
        style.theme_use("clam")
        root.configure(bg="#F1F4F8")
        style.configure("TFrame", background="#F1F4F8")
        style.configure("TLabelframe", background="#F1F4F8", bordercolor="#C6D2DE")
        style.configure("TLabelframe.Label", background="#F1F4F8", foreground="#29465F", font=("Segoe UI",10,"bold"))
        style.configure("TLabel", background="#F1F4F8", foreground="#192D40")
        style.configure("Title.TLabel", font=("Segoe UI", 21, "bold"))
        style.configure("Score.TLabel", font=("Segoe UI", 15, "bold"))
        style.configure("TButton", padding=6, font=("Segoe UI",10))
        style.configure("Analyze.TButton", background="#285D94", foreground="white")
        style.map("Analyze.TButton", background=[("active", "#3978B4"), ("disabled", "#C9D4E1")], foreground=[("disabled", "#697A8B")])
        outer = ttk.Frame(root, padding=14)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text="BOXING ACTION RECOGNITION", style="Title.TLabel").pack(anchor="w")
        ttk.Label(outer, text="Offline inference  |  Baseline MLP vs. Body Features + Extra Attack").pack(anchor="w", pady=(0,10))
        bar = ttk.Frame(outer)
        bar.pack(fill="x", pady=(0,10))
        self.browse_btn = ttk.Button(bar, text="Choose MP4", command=self.browse)
        self.browse_btn.pack(side="left")
        self.run_btn = ttk.Button(bar, text="Analyze video", command=self.run, state="disabled", style="Analyze.TButton")
        self.run_btn.pack(side="left", padx=6)
        ttk.Label(bar, textvariable=self.file_text).pack(side="left", fill="x", expand=True, padx=8)
        ttk.Label(bar, text="Ground truth (optional):").pack(side="left")
        truth = ttk.Combobox(bar, textvariable=self.truth, values=["Unknown"]+NAMES,
                             state="readonly", width=11)
        truth.pack(side="left", padx=(5,0))
        truth.bind("<<ComboboxSelected>>", lambda e: self.refresh())

        body = ttk.Frame(outer)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=5, minsize=260)
        body.columnconfigure(1, weight=4, minsize=230)
        body.columnconfigure(2, weight=0, minsize=330)
        body.rowconfigure(0, weight=1)
        left = ttk.LabelFrame(body, text="Input video + actual predictions", padding=5)
        left.grid(row=0, column=0, sticky="nsew", padx=(0,5))
        self.video = tk.Canvas(left, background=BG, highlightthickness=0)
        self.video.pack(fill="both", expand=True)
        mid = ttk.LabelFrame(body, text="3D landmarks (projected view)", padding=5)
        mid.grid(row=0, column=1, sticky="nsew", padx=5)
        views = ttk.Combobox(mid, textvariable=self.view, values=["Front", "Oblique", "Side"],
                             state="readonly", width=12)
        views.pack(anchor="w", pady=(0,5))
        views.bind("<<ComboboxSelected>>", lambda e: self.render())
        self.pose = tk.Canvas(mid, background=BG, highlightthickness=0)
        self.pose.pack(fill="both", expand=True)
        side = ttk.LabelFrame(body, text="Prediction results", padding=10)
        side.grid(row=0, column=2, sticky="nsew", padx=(5,0))
        ttk.Label(side, text="VIDEO-LEVEL · mean probabilities").pack(anchor="w")
        self.clip_f = ttk.Label(side, text="Final: —", style="Score.TLabel")
        self.clip_f.pack(anchor="w", pady=(6,2))
        self.clip_a = ttk.Label(side, text="Baseline: —")
        self.clip_a.pack(anchor="w", pady=(0,8))
        ttk.Separator(side).pack(fill="x", pady=5)
        self.window_text = ttk.Label(side, text="Window: —")
        self.window_text.pack(anchor="w")
        self.window_f = ttk.Label(side, text="Final: —", style="Score.TLabel")
        self.window_f.pack(anchor="w", pady=3)
        self.window_a = ttk.Label(side, text="Baseline: —")
        self.window_a.pack(anchor="w", pady=(0,8))
        self.errors_text = ttk.Label(side, text="Choose ground truth to check errors.", wraplength=300)
        self.errors_text.pack(anchor="w", pady=4)
        ttk.Label(side, text="Evaluated 30-frame windows").pack(anchor="w", pady=(5,3))
        list_frame = ttk.Frame(side)
        list_frame.pack(fill="both", expand=True)
        self.windows = tk.Listbox(list_frame, font=("Consolas", 10), width=34,
                                  height=8, exportselection=False, background="#FFFFFF",
                                  foreground="#192D40", selectbackground="#D6E6F5", selectforeground="#192D40",
                                  relief="flat", highlightthickness=1, highlightbackground="#C6D2DE")
        scroll = ttk.Scrollbar(list_frame, command=self.windows.yview)
        self.windows.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.windows.pack(side="left", fill="both", expand=True)
        self.windows.bind("<<ListboxSelect>>", self.select)
        ttk.Button(side, text="Play selected window", command=self.play_selected).pack(fill="x", pady=(8,3))
        ttk.Button(side, text="Replay first F error", command=self.first_error).pack(fill="x")

        playback = ttk.Frame(outer)
        playback.pack(fill="x", pady=(10,3))
        ttk.Button(playback, text="Play / Pause", command=self.toggle).pack(side="left")
        ttk.Button(playback, text="Replay full clip", command=self.replay).pack(side="left", padx=5)
        self.slider = ttk.Scale(playback, from_=0, to=1, command=self.seek)
        self.slider.pack(side="left", fill="x", expand=True, padx=8)
        ttk.Label(playback, textvariable=self.time_text, width=19).pack(side="left")
        ttk.Combobox(playback, textvariable=self.rate, values=["1x", "0.5x", "0.25x"],
                     state="readonly", width=6).pack(side="left")
        ttk.Label(outer, textvariable=self.status, wraplength=1150).pack(anchor="w", pady=(4,0))
        self.video.bind("<Configure>", lambda e: self.render())
        self.pose.bind("<Configure>", lambda e: self.render())
        root.after(100, self.poll)
        root.protocol("WM_DELETE_WINDOW", self.close)

    def browse(self):
        path = filedialog.askopenfilename(filetypes=[("MP4 video", "*.mp4")])
        if not path:
            return
        self.pause()
        self.path = Path(path)
        self.data = None
        self.truth.set("Unknown")
        self.file_text.set(self.path.name if len(self.path.name) <= 42 else self.path.name[:39]+"...")
        self.clear()
        self.run_btn.configure(state="normal")
        self.status.set("Ready. Click Analyze video.")

    def clear(self):
        self.windows.delete(0, "end")
        self.clip_f.configure(text="Final: —")
        self.clip_a.configure(text="Baseline: —")
        self.window_f.configure(text="Final: —", foreground="")
        self.window_a.configure(text="Baseline: —")
        self.window_text.configure(text="Window: —")
        self.errors_text.configure(text="Choose ground truth to check errors.")
        self.time_text.set("0.00s / 0.00s")
        self.render()

    def run(self):
        if not self.path or self.busy:
            return
        self.pause()
        self.busy = True
        self.data = None
        self.clear()
        self.status.set("Preparing selected video...")
        self.browse_btn.configure(state="disabled")
        self.run_btn.configure(state="disabled")
        path = self.path

        def worker():
            try:
                self.events.put(("done", analyze(path, self.events)))
            except Exception as e:
                self.events.put(("error", str(e)))

        threading.Thread(target=worker, daemon=True).start()

    def poll(self):
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "status":
                    self.status.set(value)
                    continue
                self.busy = False
                self.browse_btn.configure(state="normal")
                self.run_btn.configure(state="normal")
                if kind == "error":
                    self.status.set("Analysis failed. See error details.")
                    messagebox.showerror("Analysis failed", value)
                    continue
                self.data = value
                self.index, self.forced = 0, None
                self.slider.configure(to=max(1, len(value["frames"])-1))
                self.refresh()
                self.status.set(f"Analysis complete | {len(value['frames'])} frames | "
                                f"{len(value['starts'])} windows | CPU | offline playback")
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    def correct(self, p):
        return self.truth.get() == NAMES[int(p.argmax())]

    def refresh(self):
        if self.data is None:
            return
        d = self.data
        known = self.truth.get() != "Unknown"
        self.clip_f.configure(text="Final: " + score(d["f"].mean(0)))
        self.clip_a.configure(text="Baseline: " + score(d["a"].mean(0)))
        self.windows.delete(0, "end")
        errors = 0
        for i, (s, p) in enumerate(zip(d["starts"], d["f"])):
            wrong = known and not self.correct(p)
            errors += int(wrong)
            mark = "WRONG" if wrong else "OK" if known else ""
            self.windows.insert("end", f"{s/30:5.2f}-{(s+30)/30:5.2f}s {label(p):8s} {mark}")
            if known:
                self.windows.itemconfig(i, fg="#B32626" if wrong else "#176B42")
        self.errors_text.configure(text=f"Final errors: {errors}/{len(d['starts'])} windows" if known
                                   else "Choose ground truth to check errors.")
        self.render()

    def bounds(self):
        d = self.data
        if self.forced is None:
            return 0, len(d["frames"])-1
        s = int(d["starts"][self.forced])
        k = d["used_fps"] / FPS
        return max(0, math.ceil(s*k-1e-8)), min(len(d["frames"])-1, math.ceil((s+30)*k-1e-8)-1)

    def active_window(self):
        if self.forced is not None:
            return self.forced
        t = self.index * FPS / self.data["used_fps"]
        starts = self.data["starts"]
        valid = np.flatnonzero((starts <= t) & (t < starts+30))
        return int(valid[np.argmin(abs(starts[valid]+14.5-t))]) if len(valid) else None

    def render(self):
        self.video.delete("all")
        self.pose.delete("all")
        if self.data is None:
            for c, msg in [(self.video, "Choose a video and analyze"), (self.pose, "3D pose preview")]:
                c.create_text(max(1,c.winfo_width())/2, max(1,c.winfo_height())/2, text=msg, fill=MUTED)
            return
        d = self.data
        i = self.index
        j = self.active_window()
        known = self.truth.get() != "Unknown"
        a, f = (d["a"][j], d["f"][j]) if j is not None else (None, None)
        if f is not None:
            s = int(d["starts"][j])
            self.window_text.configure(text=f"Window {j+1} · {s/30:.2f}–{(s+30)/30:.2f}s")
            color = "#B32626" if known and not self.correct(f) else "#176B42" if known else "#153E68"
            self.window_f.configure(text="Final: " + score(f), foreground=color)
            self.window_a.configure(text="Baseline: " + score(a))
        else:
            self.window_text.configure(text="No evaluated window at this frame")
            self.window_f.configure(text="Final: —", foreground="")
            self.window_a.configure(text="Baseline: —")
        frame = cv2.imdecode(d["frames"][i], cv2.IMREAD_COLOR)
        h, w = frame.shape[:2]
        cw, ch = max(1,self.video.winfo_width()), max(1,self.video.winfo_height())
        k = min(cw/w, ch/h)
        nw, nh = max(1,int(w*k)), max(1,int(h*k))
        img = Image.fromarray(cv2.cvtColor(cv2.resize(frame,(nw,nh)), cv2.COLOR_BGR2RGB))
        self.photo = ImageTk.PhotoImage(img)
        x, y = (cw-nw)/2, (ch-nh)/2
        self.video.create_image(x,y,anchor="nw",image=self.photo)
        self.video.create_rectangle(x,y,x+nw,y+min(78,nh),fill=BG,outline="")
        mark = " | WRONG" if known and f is not None and not self.correct(f) else " | OK" if known and f is not None else ""
        color = RED if mark == " | WRONG" else GREEN if mark == " | OK" else FG
        self.video.create_text(x+8,y+8,anchor="nw",text="F: "+(score(f)+mark if f is not None else "Not evaluated"),
                               fill=color,font=("Segoe UI",12,"bold"),width=max(1,nw-16))
        self.video.create_text(x+8,y+34,anchor="nw",text="A: "+(score(a) if a is not None else "—"),fill=FG,font=("Segoe UI",10),width=max(1,nw-16))
        self.video.create_text(x+8,y+54,anchor="nw",text="Truth: "+self.truth.get().upper()+"  |  OFFLINE",fill=MUTED,font=("Segoe UI",9),width=max(1,nw-16))
        self.draw_pose(d["raw"], i)
        self.updating = True
        self.slider.set(i)
        self.updating = False
        self.time_text.set(f"{i/d['fps']:.2f}s / {len(d['frames'])/d['fps']:.2f}s")

    def draw_pose(self, raw, i):
        # Floor alignment is for display only, never model input.
        p = raw.copy()
        p[:,:,1] -= np.minimum(p[:,31,1],p[:,32,1])[:,None]
        yaw = {"Front":0,"Oblique":35,"Side":90}[self.view.get()]
        xy = project(p, yaw)
        low, high = xy.min(axis=(0,1)), xy.max(axis=(0,1))
        cw, ch = max(1,self.pose.winfo_width()), max(1,self.pose.winfo_height())
        size = np.maximum(high-low, 0.1)
        k = max(1, min(max(1,cw-36)/size[0],max(1,ch-48)/size[1]))
        center = (low+high)/2
        q = (xy[i]-center)*k + [cw/2,ch/2]
        for a,b in EDGES:
            self.pose.create_line(*q[a],*q[b],fill="#D6C982",width=3)
        for x,y in q:
            self.pose.create_oval(x-3,y-3,x+3,y+3,fill="#63BBF2",outline="")
        self.pose.create_text(8,8,anchor="nw",text="Y-up · display only",fill=MUTED,font=("Segoe UI",9))

    def pause(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None

    def tick(self):
        self.timer = None
        if self.data is None:
            return
        _, end = self.bounds()
        if self.index >= end:
            return
        self.index += 1
        self.render()
        self.schedule()

    def schedule(self):
        rate = float(self.rate.get().rstrip("x"))
        self.timer = self.root.after(max(1,round(1000/self.data["fps"]/rate)), self.tick)

    def toggle(self):
        if self.data is None:
            return
        if self.timer is not None:
            self.pause()
            return
        lo, hi = self.bounds()
        if self.index >= hi:
            self.index = lo
            self.render()
        self.schedule()

    def replay(self):
        if self.data is None:
            return
        self.pause()
        self.forced, self.index = None, 0
        self.windows.selection_clear(0,"end")
        self.render()
        self.schedule()

    def seek(self, value):
        if self.updating or self.data is None:
            return
        self.pause()
        self.forced = None
        self.index = min(len(self.data["frames"])-1, max(0,int(float(value))))
        self.render()

    def show_window(self, j, play=False):
        self.pause()
        self.forced = int(j)
        self.index = self.bounds()[0]
        self.windows.selection_clear(0,"end")
        self.windows.selection_set(j)
        self.windows.see(j)
        self.render()
        if play:
            self.schedule()

    def select(self, event=None):
        choice = self.windows.curselection()
        if self.data is not None and choice:
            self.show_window(choice[0])

    def play_selected(self):
        choice = self.windows.curselection()
        if self.data is not None and choice:
            self.show_window(choice[0], True)

    def first_error(self):
        if self.data is None:
            return
        if self.truth.get() == "Unknown":
            messagebox.showinfo("Ground truth", "Select the actual action class first.")
            return
        for j,p in enumerate(self.data["f"]):
            if not self.correct(p):
                self.show_window(j, True)
                return
        messagebox.showinfo("Result", "No misclassified windows in this clip.")

    def close(self):
        if self.busy:
            messagebox.showinfo("Analyzing", "Close after the current analysis finishes.")
            return
        self.pause()
        self.root.destroy()


if __name__ == "__main__":
    torch.set_num_threads(1)
    root = tk.Tk()
    Demo(root)
    root.mainloop()
