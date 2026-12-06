import csv
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
RESULTS = ROOT / 'results' / 'match_analysis'
BG, PANEL, INSET = '#0C141E', '#172432', '#101C28'
FG, MUTED, LINE = '#F1F5F9', '#ACBED0', '#34495D'
ACCENT, GOOD, BAD = '#8DC8FF', '#7EE0AD', '#FF9696'
FIGHTERS = ('Fighter A', 'Fighter B')
FIGHTER_COLORS = ('#F07869', '#69B6EE')
CLASSES = ('Attack', 'Defense', 'Footwork', 'Unknown')
COLORS = ('#FA9049', '#469BEB', '#65C96E', '#92999F')
OUTPUT_FILES = ('match_prediction.mp4', 'action_timeline.png', 'action_summary.csv',
                'sequence_predictions.csv', 'frame_predictions.csv', 'prediction_summary.json')
FONT = 'Segoe UI' if os.name == 'nt' else 'DejaVu Sans'


def label(parent, text='', size=10, color=FG, bg=PANEL, bold=False, **kw):
    return tk.Label(parent, text=text, fg=color, bg=bg, font=(FONT, size, 'bold' if bold else 'normal'), **kw)


def button(parent, text, command, primary=False, **kw):
    return tk.Button(parent, text=text, command=command, bg='#315C85' if primary else '#26394C',
                     fg=FG, activebackground='#4A6985', activeforeground='white',
                     disabledforeground='#728397', relief='flat', bd=0, padx=12, pady=5,
                     font=(FONT, 9, 'bold' if primary else 'normal'), cursor='hand2',
                     highlightthickness=0, highlightbackground=PANEL, **kw)


def available_results(root=RESULTS):
    return sorted((p for p in root.glob('*/prediction_F_*')
                   if p.is_dir() and all((p / f).is_file() for f in OUTPUT_FILES)),
                  key=lambda p: p.name, reverse=True)


def session_type(source, folder=None):
    # These two source names refer to the project's documented demonstration clips.
    # Other files are not automatically assigned a video type.
    name = Path(source).stem.casefold()
    if name in ('match_01', 'match_01_roi_ready'):
        return 'Sparring (demo)'
    if name == 'match_02':
        return 'Mitt training (demo)'
    return 'Two-person video'


def result_title(folder):
    try:
        info = json.loads((folder / 'prediction_summary.json').read_text(encoding='utf-8-sig'))
        source = str(info['source'])
    except (OSError, ValueError, KeyError):
        source = folder.parent.name
    match = re.search(r'(\d{8})_(\d{6})', folder.name)
    date = ''
    if match:
        try:
            date = '  |  ' + datetime.strptime(''.join(match.groups()), '%Y%m%d%H%M%S').strftime('%m/%d %H:%M:%S')
        except ValueError:
            pass
    stem = Path(source).stem
    version = '  |  V2' if '_v2_' in folder.parent.name else ''
    return f'{stem[:36]}  |  {session_type(source)}{version}{date}'


def tracking_height(folder, cap):
    # P6 appends a 116px prediction strip. Hide only when the original
    # tracking geometry is verified against the saved keypoint metadata.
    try:
        with np.load(folder.parent / 'fighter_keypoints.npz', allow_pickle=False) as z:
            w, h = map(int, z['image_size'])
        if w > 0 and h > 0 and int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == w and int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == h+116:
            return h
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def load_result(folder):
    folder = Path(folder)
    missing = [f for f in OUTPUT_FILES if not (folder / f).is_file()]
    if missing:
        raise ValueError('Missing files: ' + ', '.join(missing))
    summary = json.loads((folder / 'prediction_summary.json').read_text(encoding='utf-8-sig'))
    n, fps = int(summary['frames']), float(summary['fps'])
    if n < 1 or not math.isfinite(fps) or fps <= 0:
        raise ValueError('Invalid frame count or FPS')
    actions = np.full((n, 2), -1, dtype=np.int8)
    scores = np.full((n, 2), np.nan)
    with (folder / 'frame_predictions.csv').open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            i, j = int(row['frame']), FIGHTERS.index(row['fighter'])
            k = CLASSES.index(row['prediction'])
            if not 0 <= i < n or actions[i, j] != -1:
                raise ValueError('Invalid or duplicated prediction frame')
            actions[i, j] = k
            if k != 3:
                v = float(row['confidence'])
                if not math.isfinite(v) or not 0 <= v <= 1:
                    raise ValueError('Invalid prediction confidence')
                scores[i, j] = v
    if (actions < 0).any():
        raise ValueError('Missing frame predictions')
    for j, name in enumerate(FIGHTERS):
        s = summary['fighters'][name]
        if s['classified_frames'] != int((actions[:, j] != 3).sum()):
            raise ValueError('Summary and frame predictions do not match')
        if any(s['actions'][c]['frames'] != int((actions[:, j] == k).sum())
               for k, c in enumerate(CLASSES)):
            raise ValueError('Action summary does not match frame predictions')
    return summary, actions, scores


def open_video(path):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap.release()
        raise ValueError('Cannot open video: ' + str(path))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not math.isfinite(fps) or fps <= 0 or count < 1:
        cap.release()
        raise ValueError('Invalid video FPS or frame count')
    return cap, fps, count


def open_folder(path):
    if os.name == 'nt':
        os.startfile(str(path))
    elif sys.platform == 'darwin':
        subprocess.Popen(['open', str(path)])
    else:
        subprocess.Popen(['xdg-open', str(path)])


class MatchWindow:
    def __init__(self, app):
        self.app = app
        self.win = tk.Toplevel(app.root)
        self.win.title('Boxing Motion Lab | Match Analysis')
        self.win.geometry(f'{min(1180, self.win.winfo_screenwidth()-60)}x{min(840, self.win.winfo_screenheight()-90)}')
        self.win.minsize(930, 650)
        self.win.configure(bg=BG)
        self.win.protocol('WM_DELETE_WINDOW', self.close)
        self.cap = None
        self.fps, self.n, self.index, self.next_index = 30., 0, 0, 0
        self.frame, self.photo = None, None
        self.crop_height = None
        self.show_footer = tk.BooleanVar(master=self.win, value=False)
        self.summary, self.actions, self.scores, self.folder = None, None, None, None
        self.source = None
        self.playing = self.busy = self.closing = self.syncing = False
        self.timer = self.poll_timer = None
        self.events = queue.Queue()
        self.stop = threading.Event()
        self.process_lock = threading.Lock()
        self.process = None
        self.reset_values = tk.StringVar()
        self.seconds = tk.StringVar(value='8')
        self.selection = tk.StringVar()
        self.status = tk.StringVar(value='Open a saved result or select a new MP4.')
        self.heading = tk.StringVar(value='No video selected')
        self.clock = tk.StringVar(value='0.00 / 0.00 s')
        self.build()
        self.scan()
        self.poll_timer = self.win.after(80, self.poll)
        self.win.bind('<space>', self.keyboard_play)

    def build(self):
        header = tk.Frame(self.win, bg=BG)
        header.pack(fill='x', padx=18, pady=(10, 7))
        button(header, 'Home', self.close).pack(side='left', padx=(0, 14))
        label(header, 'MATCH ANALYSIS', 20, bg=BG, bold=True).pack(side='left')
        label(header, '02  /  DUAL-PERSON ANALYSIS    ·    MODEL F', 9, color=ACCENT, bg=BG).pack(side='right')
        tools = tk.Frame(self.win, bg=PANEL, padx=12, pady=6)
        tools.pack(fill='x', padx=18)
        saved = tk.Frame(tools, bg=PANEL)
        saved.pack(fill='x')
        label(saved, 'Saved result', 10, bold=True).pack(side='left', padx=(0, 8))
        self.combo = ttk.Combobox(saved, textvariable=self.selection, state='readonly', width=35)
        self.combo.pack(side='left', fill='x', expand=True, padx=3)
        self.open_btn = button(saved, 'Open', self.open_selected)
        self.open_btn.pack(side='left', padx=3)
        self.browse_btn = button(saved, 'Browse result', self.browse_result)
        self.browse_btn.pack(side='left', padx=3)
        self.refresh_btn = button(saved, 'Refresh', self.scan)
        self.refresh_btn.pack(side='left', padx=3)
        new = tk.Frame(tools, bg=PANEL)
        new.pack(fill='x', pady=(5, 0))
        self.video_btn = button(new, 'Select MP4', self.browse_video)
        self.video_btn.pack(side='left', padx=(0, 8))
        label(new, 'Seconds', color=MUTED).pack(side='left')
        self.sec_entry = tk.Entry(new, textvariable=self.seconds, width=5, bg=INSET, fg=FG,
                                  insertbackground=FG, relief='flat')
        self.sec_entry.pack(side='left', padx=5, ipady=4)
        label(new, 'Reset frames', color=MUTED).pack(side='left', padx=(8, 0))
        self.reset_entry = tk.Entry(new, textvariable=self.reset_values, width=14, bg=INSET,
                                    fg=FG, insertbackground=FG, relief='flat')
        self.reset_entry.pack(side='left', padx=5, ipady=4)
        self.add_btn = button(new, '+ Current frame', self.add_reset)
        self.add_btn.pack(side='left', padx=3)
        self.run_btn = button(new, 'Analyze video', self.analyze, primary=True)
        self.run_btn.pack(side='right', padx=3)
        self.cancel_btn = button(new, 'Cancel', self.cancel, state='disabled')
        self.cancel_btn.pack(side='right', padx=3)
        self.controls = [self.open_btn, self.browse_btn, self.refresh_btn, self.video_btn,
                         self.sec_entry, self.reset_entry, self.add_btn, self.run_btn]
        label(tools, 'New analysis: 2–15 s  •  Reset frames are optional, zero-based and comma-separated.',
              9, MUTED, anchor='w').pack(fill='x', pady=(6, 0))

        body = tk.Frame(self.win, bg=BG)
        body.columnconfigure(0, weight=5, minsize=360)
        body.columnconfigure(1, weight=4, minsize=360)
        body.rowconfigure(0, weight=1)
        left = tk.Frame(body, bg=PANEL, padx=10, pady=10)
        left.grid(row=0, column=0, sticky='nsew', padx=(0, 10))
        view_head = tk.Frame(left, bg=PANEL)
        view_head.pack(fill='x', pady=(0, 6))
        label(view_head, textvariable=self.heading, bold=True, anchor='w', wraplength=430).pack(side='left', fill='x', expand=True)
        self.footer_btn = tk.Checkbutton(view_head, text='Video footer', variable=self.show_footer,
                                         command=self.draw_frame, bg=PANEL, fg=MUTED,
                                         selectcolor=INSET, activebackground=PANEL, activeforeground=FG,
                                         font=(FONT, 8), bd=0, highlightthickness=0, state='disabled')
        self.footer_btn.pack(side='right')
        self.canvas = tk.Canvas(left, bg=INSET, highlightthickness=0, width=440, height=300)
        self.canvas.bind('<Configure>', lambda e: self.draw_frame())
        player = tk.Frame(left, bg=PANEL)
        player.pack(side='bottom', fill='x', pady=(5, 0))
        button(player, '|<', lambda: self.seek(0)).pack(side='left', padx=2)
        button(player, '-1', lambda: self.seek(self.index-1)).pack(side='left', padx=2)
        self.play_btn = button(player, 'Play', self.toggle, primary=True)
        self.play_btn.pack(side='left', padx=2)
        button(player, '+1', lambda: self.seek(self.index+1)).pack(side='left', padx=2)
        self.rate = tk.StringVar(value='1x')
        ttk.Combobox(player, textvariable=self.rate, values=('0.5x', '1x', '2x'), state='readonly', width=5).pack(side='left', padx=5)
        scrub = tk.Frame(left, bg=PANEL)
        scrub.pack(side='bottom', fill='x', before=player)
        label(scrub, textvariable=self.clock, color=MUTED, size=9).pack(side='right', padx=(6,0))
        self.slider = tk.Scale(scrub, from_=0, to=1, orient='horizontal', showvalue=False, command=self.slider_changed,
                               bg=PANEL, fg=FG, troughcolor=LINE, highlightthickness=0, bd=0)
        self.slider.pack(side='left', fill='x', expand=True)
        self.canvas.pack(fill='both', expand=True)

        side = tk.Frame(body, bg=BG)
        side.grid(row=0, column=1, sticky='nsew')
        side.columnconfigure(0, weight=1)
        side.rowconfigure(0, weight=1)
        side_canvas = tk.Canvas(side, bg=BG, highlightthickness=0, bd=0)
        side_canvas.grid(row=0, column=0, sticky='nsew')
        scroll = ttk.Scrollbar(side, orient='vertical', command=side_canvas.yview)
        scroll.grid(row=0, column=1, sticky='ns')
        side_canvas.configure(yscrollcommand=scroll.set)
        right = tk.Frame(side_canvas, bg=BG)
        inner = side_canvas.create_window(0, 0, window=right, anchor='nw')
        def resize_sidebar(event=None):
            width = max(1,side_canvas.winfo_width())
            height = max(side_canvas.winfo_height(),right.winfo_reqheight())
            old_width = int(float(side_canvas.itemcget(inner,'width')))
            old_height = int(float(side_canvas.itemcget(inner,'height')))
            if (old_width,old_height) != (width,height):
                side_canvas.itemconfigure(inner,width=width,height=height)
            side_canvas.configure(scrollregion=(0,0,width,height))
            if height <= side_canvas.winfo_height():
                side_canvas.yview_moveto(0)
        side_canvas.bind('<Configure>',resize_sidebar)
        right.bind('<Configure>',resize_sidebar)
        self.cards = []
        for j, fighter in enumerate(FIGHTERS):
            card = tk.Frame(right, bg=PANEL, padx=12, pady=7)
            card.pack(fill='x', pady=(0, 5))
            top = tk.Frame(card, bg=PANEL); top.pack(fill='x')
            tk.Frame(top, bg=FIGHTER_COLORS[j], width=4, height=22).pack(side='left', padx=(0,8))
            label(top, fighter.upper(), 10, FIGHTER_COLORS[j], bold=True, anchor='w').pack(side='left')
            action = label(top, '—', 16, bold=True, anchor='e'); action.pack(side='right')
            conf = label(card, 'Current confidence —', 10, MUTED, anchor='w'); conf.pack(fill='x')
            coverage = label(card, 'Usable pose —  |  Classified —', 9, MUTED, anchor='w'); coverage.pack(fill='x', pady=(3, 4))
            bar = tk.Canvas(card, height=9, bg=INSET, highlightthickness=0); bar.pack(fill='x')
            stat = label(card, 'Action shares of full clip —', 9, MUTED, justify='left', anchor='w'); stat.pack(fill='x', pady=(3, 0))
            bar.bind('<Configure>', lambda e, j=j: self.draw_bar(j))
            self.cards.append((action, conf, coverage, bar, stat))
        bottom = tk.Frame(right, bg=PANEL, padx=10, pady=5)
        label(bottom, 'ACTION TIMELINE  /  click to seek', 10, bold=True, anchor='w').pack(fill='x')
        self.timeline = tk.Canvas(bottom, bg=PANEL, height=92, highlightthickness=0)
        self.timeline.pack(fill='x')
        self.timeline.bind('<Configure>', lambda e: self.draw_timeline())
        self.timeline.bind('<Button-1>', self.timeline_click)
        leg = tk.Frame(bottom, bg=PANEL); leg.pack(fill='x')
        for c, color in zip(CLASSES, COLORS):
            label(leg, '■ '+c, 8, color).pack(side='left', padx=(0, 8))
        self.status_label = label(self.win, textvariable=self.status, size=9, color=MUTED, bg=BG,
                                  justify='left', anchor='w', wraplength=1100)
        self.status_label.pack(side='bottom', fill='x', padx=18, pady=(2, 5))
        outrow = tk.Frame(bottom, bg=PANEL); outrow.pack(fill='x', pady=(5, 0))
        self.folder_btn = button(outrow, 'Open folder', self.show_folder); self.folder_btn.pack(side='left', padx=(0, 5))
        self.export_btn = button(outrow, 'Export copy', self.export); self.export_btn.pack(side='left')
        bottom.pack(fill='x', pady=(0,5))
        details = tk.Frame(right, bg=PANEL, padx=12, pady=8)
        details.pack(fill='both', expand=True)
        label(details, 'ANALYSIS NOTES', 9, ACCENT, bold=True, anchor='w').pack(fill='x')
        self.details_text = label(details, 'Select a saved result to inspect the session.', 9, MUTED,
                                  justify='left', anchor='nw', wraplength=340)
        self.details_text.pack(fill='both', expand=True, pady=(4,0))
        details.bind('<Configure>', lambda e: self.details_text.configure(wraplength=max(120,e.width-24)))
        self.details_text.bind('<Configure>', lambda e: resize_sidebar())
        label(details, 'Offline predictions · not punch counts or verified accuracy.', 8, MUTED,
              justify='left', anchor='w', wraplength=340).pack(fill='x', pady=(4,0))
        body.pack(fill='both', expand=True, padx=18, pady=7)
        self.update_controls()

    def scan(self):
        paths = available_results()
        previous = getattr(self, 'paths', {}).get(self.selection.get())
        self.paths = {}
        for p in paths:
            base = result_title(p)
            key, i = base, 2
            while key in self.paths:
                key = f'{base} ({i})'; i += 1
            self.paths[key] = p
        if previous is not None:
            self.select_path(previous)
        self.combo['values'] = list(self.paths)
        if self.selection.get() not in self.paths:
            self.selection.set(next(iter(self.paths), ''))

    def select_path(self, path):
        path = Path(path).resolve()
        for key, p in self.paths.items():
            if p.resolve() == path:
                self.selection.set(key)
                return

    def open_selected(self):
        p = self.paths.get(self.selection.get())
        if p:
            self.load(p)
        else:
            messagebox.showinfo('Saved results', 'No saved results found. Browse a prediction folder.', parent=self.win)

    def browse_result(self):
        p = filedialog.askdirectory(parent=self.win, initialdir=str(RESULTS if RESULTS.exists() else ROOT),
                                    title='Select prediction_F_... folder')
        if p:
            self.load(Path(p))

    def load(self, folder):
        if self.busy:
            return
        cap = None
        try:
            summary, actions, scores = load_result(folder)
            cap, fps, n = open_video(folder / 'match_prediction.mp4')
            if n != int(summary['frames']) or abs(fps - float(summary['fps'])) > .05:
                raise ValueError('Prediction video and summary do not match')
            self.set_video(cap, fps, n)
            self.crop_height = tracking_height(folder, cap)
            self.footer_btn.configure(state='normal' if self.crop_height is not None else 'disabled')
            cap = None
            self.summary, self.actions, self.scores, self.folder = summary, actions, scores, folder
            self.source = None
            self.select_path(folder)
            self.heading.set(f"{summary['source']}  |  {n} frames")
            self.status.set('Saved analysis loaded. Click Play or select a point on the timeline.')
            self.render_stats()
            self.show_index(0)
            self.update_controls()
        except Exception as e:
            if cap is not None:
                cap.release()
            messagebox.showerror('Cannot load result', str(e), parent=self.win)

    def browse_video(self):
        if self.busy:
            return
        p = filedialog.askopenfilename(parent=self.win, initialdir=str(ROOT/'data'/'match_videos'),
                                      filetypes=[('MP4 video', '*.mp4')])
        if not p:
            return
        cap = None
        try:
            path = Path(p)
            cap, fps, n = open_video(path)
            self.set_video(cap, fps, n)
            cap = None
            self.source = path
            self.crop_height = None
            self.footer_btn.configure(state='disabled')
            self.summary = self.actions = self.scores = self.folder = None
            self.reset_values.set('')
            self.heading.set(f'{path.name}  |  source preview  |  {n} frames')
            self.status.set('Preview the video. Select a clear first frame clip; add optional reset frames, then Analyze video.')
            self.render_stats()
            self.show_index(0)
            self.update_controls()
        except Exception as e:
            if cap is not None:
                cap.release()
            messagebox.showerror('Cannot preview video', str(e), parent=self.win)

    def set_video(self, cap, fps, n):
        self.pause()
        if self.cap is not None:
            self.cap.release()
        self.cap, self.fps, self.n = cap, fps, n
        self.index = self.next_index = 0
        self.frame = None
        self.slider.configure(to=max(0, n-1))

    def show_index(self, i):
        if self.cap is None or self.n < 1:
            return False
        i = max(0, min(self.n-1, int(i)))
        if i != self.next_index:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = self.cap.read()
        if not ok:
            self.pause()
            self.status.set(f'Could not decode frame {i}.')
            return False
        self.index, self.next_index, self.frame = i, i+1, frame
        self.syncing = True
        try:
            self.slider.set(i)
        finally:
            self.syncing = False
        self.clock.set(f'{i/self.fps:.2f} / {self.n/self.fps:.2f} s  ·  #{i}')
        self.draw_frame()
        self.update_current()
        self.draw_timeline()
        return True

    def draw_frame(self):
        self.canvas.delete('all')
        w, h = max(2, self.canvas.winfo_width()), max(2, self.canvas.winfo_height())
        if self.frame is None:
            self.canvas.create_text(w/2, h/2, text='SELECT A VIDEO OR SAVED RESULT', fill=MUTED, font=(FONT, 10))
            return
        frame = self.frame
        if self.crop_height is not None and not self.show_footer.get() and frame.shape[0] == self.crop_height+116:
            frame = frame[:self.crop_height]
        fh, fw = frame.shape[:2]
        scale = min(w/fw, h/fh)
        arr = cv2.resize(frame, (max(1, int(fw*scale)), max(1, int(fh*scale))), interpolation=cv2.INTER_AREA)
        self.photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)))
        self.canvas.create_image(w/2, h/2, image=self.photo)

    def slider_changed(self, value):
        if not self.syncing and self.cap is not None and int(float(value)) != self.index:
            self.seek(int(float(value)))

    def seek(self, i):
        if self.busy or self.cap is None:
            return
        self.pause()
        self.show_index(i)

    def toggle(self):
        if self.busy or self.cap is None:
            return
        if self.playing:
            self.pause()
            return
        if self.index >= self.n-1:
            self.show_index(0)
        self.playing = True
        self.play_btn.configure(text='Pause')
        self.tick()

    def keyboard_play(self, event):
        if isinstance(event.widget, (tk.Entry, ttk.Entry, ttk.Combobox, tk.Button)):
            return
        self.toggle()
        return 'break'

    def tick(self):
        self.timer = None
        if not self.playing:
            return
        if self.index >= self.n-1:
            self.pause()
            return
        start = time.monotonic()
        if self.show_index(self.index+1):
            interval = 1000/(self.fps*float(self.rate.get().rstrip('x')))
            self.timer = self.win.after(max(1, round(interval-(time.monotonic()-start)*1000)), self.tick)

    def pause(self):
        self.playing = False
        if self.timer is not None:
            self.win.after_cancel(self.timer)
            self.timer = None
        self.play_btn.configure(text='Play')

    def render_stats(self):
        for j, (action, conf, cov, bar, stat) in enumerate(self.cards):
            if self.summary is None:
                cov.configure(text='Usable pose —  |  Classified —')
                stat.configure(text='Action shares of full clip —')
            else:
                s = self.summary['fighters'][FIGHTERS[j]]
                t = 100*s['tracking_usable_frames']/self.n
                cov.configure(text=f"Usable pose {t:.1f}%  |  Classified {s['coverage_percent']:.1f}%")
                p = [s['actions'][c]['percent_total'] for c in CLASSES]
                stat.configure(text=f'Attack {p[0]:.1f}%    Defense {p[1]:.1f}%\nFootwork {p[2]:.1f}%    Unknown {p[3]:.1f}%')
            self.draw_bar(j)
        if self.summary is None:
            self.details_text.configure(text='Select a saved result to inspect the session.' if self.source is None else
                                        'Source preview. Select the same two people at every manual reset.')
        else:
            kind = session_type(self.summary['source'])
            a,b = (self.summary['fighters'][f]['valid_windows'] for f in FIGHTERS)
            resets = self.summary.get('manual_reset_frames', [])
            note = 'Sparring: exploratory action evaluation.' if kind.startswith('Sparring') else (
                'Training: tracking recovery demonstration, not a two-fighter accuracy test.' if kind.startswith('Mitt') else
                'Predictions require separate ground-truth review.')
            self.details_text.configure(text=f'{kind}  •  {self.n/self.fps:.2f} s  •  {self.fps:g} FPS\n'
                                        f'Complete windows: A {a} / B {b}  •  Manual resets: {len(resets)}\n{note}')
        self.update_current()
        self.draw_timeline()

    def draw_bar(self, j):
        _, _, _, bar, _ = self.cards[j]
        bar.delete('all')
        if self.summary is None:
            return
        width = bar.winfo_width()
        x = 0.
        for c, color in zip(CLASSES, COLORS):
            dx = width*self.summary['fighters'][FIGHTERS[j]]['actions'][c]['percent_total']/100
            if dx > 0:
                bar.create_rectangle(x, 0, x+dx, 9, fill=color, outline='')
            x += dx

    def update_current(self):
        for j, (a, c, *_rest) in enumerate(self.cards):
            if self.actions is None:
                a.configure(text='—', fg=FG); c.configure(text='Current confidence —')
            else:
                k = int(self.actions[self.index, j])
                a.configure(text=CLASSES[k], fg=COLORS[k])
                c.configure(text='Current confidence — (unclassified)' if k == 3 else f'Current confidence {self.scores[self.index, j]:.1%}')

    def draw_timeline(self):
        cv = self.timeline
        cv.delete('all')
        w = cv.winfo_width()
        x0, x1 = 100, max(101, w-25)
        if self.actions is None:
            cv.create_text(w/2, 48, text='Timeline appears after analysis.', fill=MUTED, font=(FONT, 10))
            return
        for j in range(2):
            y = 9 + 30*j
            cv.create_text(4, y+10, text=FIGHTERS[j], fill=FIGHTER_COLORS[j], anchor='w', font=(FONT, 9, 'bold'))
            values = self.actions[:, j]
            bounds = np.r_[0, np.flatnonzero(np.diff(values))+1, self.n]
            for a, b in zip(bounds[:-1], bounds[1:]):
                cv.create_rectangle(x0+(x1-x0)*a/self.n, y, x0+(x1-x0)*b/self.n, y+20,
                                    fill=COLORS[int(values[a])], outline='')
        for v in np.linspace(0, 1, 5):
            x = x0+(x1-x0)*v
            cv.create_line(x, 72, x, 77, fill=MUTED)
            cv.create_text(x, 87, text=f'{self.n/self.fps*v:.1f}s', fill=MUTED, font=(FONT, 9))
        x = x0+(x1-x0)*self.index/self.n
        cv.create_line(x, 3, x, 72, fill='white', width=2)

    def timeline_click(self, event):
        if self.actions is not None:
            x0, x1 = 100, max(101, self.timeline.winfo_width()-25)
            self.seek(round((event.x-x0)/(x1-x0)*self.n))

    def parse_resets(self):
        text = self.reset_values.get().strip()
        return sorted(set(int(x.strip()) for x in text.split(',') if x.strip())) if text else []

    def add_reset(self):
        if self.source is None:
            return
        if self.index <= 0:
            messagebox.showinfo('Reset frame', 'Frame 0 is always selected automatically. Choose a later frame.', parent=self.win)
            return
        try:
            values = sorted(set(self.parse_resets()+[self.index]))
            self.reset_values.set(', '.join(map(str, values)))
        except ValueError:
            messagebox.showerror('Reset frames', 'Use integer frame numbers separated by commas.', parent=self.win)

    def update_controls(self):
        for b in self.controls:
            b.configure(state='disabled' if self.busy else 'normal')
        self.combo.configure(state='disabled' if self.busy else 'readonly')
        self.cancel_btn.configure(state='normal' if self.busy else 'disabled')
        for b in (self.run_btn, self.add_btn):
            b.configure(state='normal' if self.source is not None and not self.busy else 'disabled')
        for b in (self.folder_btn, self.export_btn):
            b.configure(state='normal' if self.folder is not None and not self.busy else 'disabled')

    def analyze(self):
        if self.busy or self.source is None:
            return
        try:
            seconds = float(self.seconds.get())
            resets = self.parse_resets()
            if not math.isfinite(seconds) or not 2 <= seconds <= 15:
                raise ValueError('Seconds must be between 2 and 15.')
            if self.n/self.fps < 2:
                raise ValueError('The selected video must contain at least two seconds.')
            if any(r <= 0 or r >= min(self.n, int(seconds*self.fps)) for r in resets):
                raise ValueError('Each reset frame must be inside the selected analysis interval.')
            for name in ('p5_track_fighters.py', 'p5_track_fighters_v2.py', 'p6_predict_match.py'):
                if not (SCRIPTS / name).is_file():
                    raise FileNotFoundError(name)
        except Exception as e:
            messagebox.showerror('Analysis setup', str(e), parent=self.win); return
        if not messagebox.askokcancel('Start tracking', 'OpenCV selection windows will appear.\n'
                                      'Draw Fighter A, press Enter, then draw Fighter B and press Enter.\n'
                                      'At reset frames, select the SAME fighters again.\n'
                                      'If tracking is lost without a reset, the rest may be Unknown.', parent=self.win):
            return
        self.pause()
        self.busy = True
        self.stop.clear()
        self.update_controls()
        path = self.source
        self.status.set('P5 V2: starting tracking. Use the separate ROI windows when prompted.')
        threading.Thread(target=self.worker, args=(path, seconds, resets), daemon=True).start()

    def run_script(self, args):
        env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1')
        with self.process_lock:
            if self.stop.is_set():
                raise InterruptedError('Analysis cancelled.')
            p = subprocess.Popen([sys.executable, '-u', *map(str, args)], cwd=str(ROOT), env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                 encoding='utf-8', errors='replace')
            self.process = p
        lines = []
        try:
            for line in p.stdout:
                text = line.strip()
                if text:
                    lines.append(text)
                    print(text, flush=True)
                    if not text.startswith(('W0000', 'WARNING:', 'INFO:')):
                        self.events.put(('status', text))
            rc = p.wait()
            if self.stop.is_set():
                raise InterruptedError('Analysis cancelled.')
            if rc != 0:
                raise RuntimeError('\n'.join(lines[-12:]) or f'Process exited with code {rc}')
            saves = [line.partition('Saved:')[2].strip() for line in lines if line.startswith('Saved:')]
            if not saves or not Path(saves[-1]).is_dir():
                raise RuntimeError('Completed process did not report a result directory.')
            return Path(saves[-1]), lines
        finally:
            if p.stdout is not None:
                p.stdout.close()
            with self.process_lock:
                self.process = None

    def worker(self, path, seconds, resets):
        try:
            args = [SCRIPTS/'p5_track_fighters_v2.py', '--video', path, '--seconds', str(seconds)]
            for r in resets:
                args += ['--reset-frame', str(r)]
            run, lines = self.run_script(args)
            applied = []
            for line in lines:
                if line.startswith('Manual reset frames:'):
                    applied = json.loads(line.partition(':')[2].strip())
            if applied != resets:
                self.events.put(('status', f'Actual reset frames: {applied}.'))
            self.events.put(('status', 'P6: running existing Model F on valid tracking windows...'))
            args = [SCRIPTS/'p6_predict_match.py', '--run-dir', run]
            for r in applied:
                args += ['--reset-frame', str(r)]
            out, _ = self.run_script(args)
            self.events.put(('done', out))
        except InterruptedError as e:
            self.events.put(('cancelled', str(e)))
        except Exception as e:
            self.events.put(('error', str(e)))

    def cancel(self):
        self.stop.set()
        with self.process_lock:
            if self.process is not None and self.process.poll() is None:
                try:
                    self.process.terminate()
                except OSError:
                    pass
        self.status.set('Cancelling... partial files, if any, are retained.')

    def poll(self):
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == 'status':
                    if not self.stop.is_set():
                        self.status.set(value)
                else:
                    self.busy = False
                    if self.closing:
                        self.destroy(); return
                    self.update_controls()
                    if kind == 'done':
                        self.scan()
                        self.select_path(value)
                        self.load(value)
                    elif kind == 'error':
                        self.status.set('Analysis failed. Existing results were not overwritten.')
                        messagebox.showerror('Analysis failed', value, parent=self.win)
                    else:
                        self.status.set(value)
        except queue.Empty:
            pass
        self.poll_timer = self.win.after(80, self.poll)

    def show_folder(self):
        if self.folder:
            try:
                open_folder(self.folder)
            except Exception as e:
                messagebox.showerror('Open folder', str(e), parent=self.win)

    def export(self):
        if not self.folder:
            return
        parent = filedialog.askdirectory(parent=self.win, title='Choose export destination')
        if parent:
            try:
                dst = Path(parent) / (self.folder.parent.name + '_' + self.folder.name + '_export_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
                dst.mkdir()
                for f in OUTPUT_FILES:
                    shutil.copy2(self.folder/f, dst/f)
                self.status.set('Exported: '+str(dst))
            except Exception as e:
                messagebox.showerror('Export failed', str(e), parent=self.win)

    def close(self):
        if self.busy:
            if not messagebox.askyesno('Analysis running', 'Cancel the analysis and return home?', parent=self.win):
                return
            self.closing = True
            self.cancel()
        else:
            self.destroy()

    def destroy(self):
        self.pause()
        if self.poll_timer is not None:
            self.win.after_cancel(self.poll_timer)
            self.poll_timer = None
        if self.cap is not None:
            self.cap.release()
        self.win.destroy()
        self.app.match = None
        self.app.root.deiconify()
        self.app.root.lift()


class App:
    def __init__(self, root):
        self.root = root
        self.match = self.single_process = None
        root.title('Boxing Motion Lab')
        root.geometry('900x540')
        root.minsize(700, 440)
        root.configure(bg=BG)
        apply_theme(root)
        label(root, 'AI & MACHINE LEARNING  /  FINAL PROJECT', 10, MUTED, BG).pack(pady=(34, 7))
        label(root, 'BOXING MOTION LAB', 29, FG, BG, True).pack()
        label(root, 'Boxing Action Recognition & Analysis System', 12, MUTED, BG).pack(pady=(6, 25))
        cards = tk.Frame(root, bg=BG); cards.pack(fill='both', expand=True, padx=30)
        cards.columnconfigure((0,1), weight=1, uniform='home')
        cards.rowconfigure(0, weight=1)
        for j, (title, subtitle, desc, color, callback) in enumerate([
            ('Single Fighter', 'SINGLE-PERSON ANALYSIS', '3D skeleton visualization\nBaseline A vs Final F\nAction recognition & confidence', FIGHTER_COLORS[1], self.single),
            ('Match Analysis', 'DUAL-PERSON ANALYSIS', 'Two-person tracking & manual recovery\nModel F action classification\nTimeline, statistics & export', FIGHTER_COLORS[0], self.open_match)]):
            frame = tk.Frame(cards, bg=PANEL, padx=20, pady=18, highlightthickness=1, highlightbackground=LINE)
            frame.grid(row=0, column=j, sticky='nsew', padx=6)
            tk.Frame(frame, bg=color, height=3).pack(fill='x', pady=(0,14))
            label(frame, f'0{j+1}  /  {subtitle}', 9, color, bold=True).pack(anchor='w')
            label(frame, title, 20, bold=True).pack(anchor='w', pady=(10, 14))
            label(frame, desc, 11, MUTED, justify='left', anchor='w').pack(anchor='w')
            button(frame, 'Open ' + title, callback, primary=True).pack(side='bottom', fill='x', pady=(15, 0))
        label(root, 'MediaPipe  ·  PyTorch  ·  MLP     |     Offline analysis', 10, MUTED, BG).pack(pady=20)

    def single(self):
        path = SCRIPTS/'p4_demo_inference.py'
        if not path.is_file():
            messagebox.showerror('Single Fighter', 'Missing scripts/p4_demo_inference.py', parent=self.root); return
        if self.single_process is not None and self.single_process.poll() is None:
            messagebox.showinfo('Single Fighter', 'The existing Single Fighter window is already open.', parent=self.root); return
        try:
            self.single_process = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()), '--single'], cwd=str(ROOT))
            self.root.withdraw()
            self.root.after(200, self.poll_single)
        except Exception as e:
            messagebox.showerror('Single Fighter', str(e), parent=self.root)

    def poll_single(self):
        if self.single_process is not None and self.single_process.poll() is None:
            self.root.after(200, self.poll_single)
        else:
            rc = None if self.single_process is None else self.single_process.returncode
            self.single_process = None
            self.root.deiconify()
            self.root.lift()
            if rc not in (None, 0):
                messagebox.showerror('Single Fighter', 'Single Fighter exited with an error. Check the terminal.', parent=self.root)

    def open_match(self):
        if self.match is None:
            self.match = MatchWindow(self)
            self.root.withdraw()
        else:
            self.match.win.lift()


def apply_theme(root):
    root.configure(bg=BG)
    style = ttk.Style(root)
    style.theme_use('clam')
    style.configure('.', background=PANEL, foreground=FG, font=(FONT, 10), bordercolor=LINE,
                    lightcolor=PANEL, darkcolor=PANEL, troughcolor=INSET, fieldbackground=INSET)
    style.configure('TFrame', background=BG)
    style.configure('TLabelframe', background=PANEL, bordercolor=LINE)
    style.configure('TLabelframe.Label', background=PANEL, foreground=ACCENT, font=(FONT, 10, 'bold'))
    style.configure('TLabel', background=PANEL, foreground=FG)
    style.configure('Header.TLabel', background=BG, foreground=FG, font=(FONT, 21, 'bold'))
    style.configure('Subtitle.TLabel', background=BG, foreground=MUTED, font=(FONT, 10))
    style.configure('Title.TLabel', background=BG, foreground=FG, font=(FONT, 21, 'bold'))
    style.configure('Score.TLabel', background=PANEL, foreground=ACCENT, font=(FONT, 15, 'bold'))
    style.configure('TButton', padding=7, background='#26394C', foreground=FG, bordercolor=LINE, relief='flat')
    style.map('TButton', background=[('disabled', INSET), ('active','#38536D')],
              foreground=[('disabled','#73879A'),('!disabled',FG)])
    style.configure('Analyze.TButton', padding=7, background='#315C85', foreground=FG, font=(FONT, 10, 'bold'))
    style.map('Analyze.TButton', background=[('disabled', INSET), ('active','#4679A8')],
              foreground=[('disabled','#73879A'),('!disabled',FG)])
    style.configure('TCombobox', fieldbackground=INSET, background=PANEL, foreground=FG, arrowcolor=FG,
                    selectbackground='#315C85', selectforeground=FG, bordercolor=LINE)
    style.map('TCombobox', fieldbackground=[('readonly',INSET),('disabled',PANEL)], foreground=[('readonly',FG),('disabled',MUTED)],
              selectbackground=[('readonly',INSET)], selectforeground=[('readonly',FG)])
    style.configure('TScrollbar', background='#36516B', arrowcolor=FG, troughcolor=INSET)
    style.configure('TScale', background='#36516B', troughcolor=INSET)
    style.configure('TSeparator', background=LINE)
    root.option_add('*TCombobox*Listbox.background', INSET)
    root.option_add('*TCombobox*Listbox.foreground', FG)
    root.option_add('*TCombobox*Listbox.selectBackground', '#315C85')
    root.option_add('*TCombobox*Listbox.selectForeground', FG)


def make_single_demo(root):
    # Wrap the original GUI; its extraction, model inference and playback are unchanged.
    import p4_demo_inference as original

    class DarkDemo(original.Demo):
        def __init__(self, root):
            super().__init__(root)
            apply_theme(root)
            root.title('Boxing Motion Lab | Single Fighter')
            root.geometry(f'{min(1220,root.winfo_screenwidth()-60)}x{min(790,root.winfo_screenheight()-90)}')
            outer = self.video.master.master.master
            first = outer.winfo_children()[0]
            header = ttk.Frame(outer)
            header.pack(fill='x', before=first, pady=(0,6))
            button(header, 'Home', self.close).pack(side='left', padx=(0,14))
            ttk.Label(header, text='SINGLE FIGHTER', style='Header.TLabel').pack(side='left')
            label(header, '01  /  SINGLE-PERSON ANALYSIS', 9, ACCENT, BG).pack(side='right')
            first.pack_forget()
            for w in outer.winfo_children():
                if isinstance(w, ttk.Label) and w.cget('text').startswith('Offline inference'):
                    w.configure(style='Subtitle.TLabel', text='Offline inference  /  Model A vs. Model F  /  3D landmarks')
            self.windows.configure(background=INSET, foreground=FG, selectbackground='#315C85',
                                   selectforeground=FG, highlightbackground=LINE, highlightcolor=ACCENT)
            self.video.configure(background=original.BG)
            self.pose.configure(background=original.BG)
            self.render()

        def render(self):
            super().render()
            if hasattr(self, 'window_f'):
                j = self.active_window() if self.data is not None else None
                color = ACCENT
                if j is not None and self.truth.get() != 'Unknown':
                    color = GOOD if self.correct(self.data['f'][j]) else BAD
                self.window_f.configure(foreground=color)

        def refresh(self):
            super().refresh()
            if self.data is not None:
                for i,p in enumerate(self.data['f']):
                    known = self.truth.get() != 'Unknown'
                    self.windows.itemconfigure(i, foreground=(GOOD if self.correct(p) else BAD) if known else FG)

    original.torch.set_num_threads(1)
    return DarkDemo(root)


def main():
    root = tk.Tk()
    if '--single' in sys.argv[1:]:
        try:
            make_single_demo(root)
        except Exception as e:
            messagebox.showerror('Single Fighter', str(e), parent=root)
            root.destroy()
            raise
    else:
        App(root)
    root.mainloop()


if __name__ == '__main__':
    main()
