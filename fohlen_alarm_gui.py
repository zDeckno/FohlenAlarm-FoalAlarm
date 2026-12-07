import math
import os
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import tkinter as tk
import wave

import cv2
from PIL import Image, ImageTk
from ultralytics import YOLO

try:
    import paho.mqtt.client as mqtt
except ImportError:
    mqtt = None


APP_TITLE = "Fohlen-Alarm"
RTSP_URL = os.environ.get("RTSP_URL", "")
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.expanduser("~/stall_models/esel_stall_foal_ft2_20261204.pt"))
SOUND_FILE = os.environ.get("SOUND_FILE", os.path.expanduser("~/stall_alarm.wav"))

MQTT_HOST = os.environ.get("MQTT_HOST", "127.0.0.1")
MQTT_PORT = int(os.environ.get("MQTT_PORT", "1883"))
MQTT_TOPIC_STATE = os.environ.get("MQTT_TOPIC_STATE", "iot/Eselstall/FohlenErkannt")
MQTT_TOPIC_EVENT = os.environ.get("MQTT_TOPIC_EVENT", "iot/Eselstall/FohlenErkannt/Event")
MQTT_TOPIC_STATUS = os.environ.get("MQTT_TOPIC_STATUS", "iot/Eselstall/Status")

IMGSZ = int(os.environ.get("IMGSZ", "640"))
DETECT_EVERY_N = int(os.environ.get("DETECT_EVERY_N", "5"))
DEFAULT_CONF = float(os.environ.get("DEFAULT_CONF", "0.60"))
DEFAULT_COOLDOWN_S = float(os.environ.get("DEFAULT_COOLDOWN_S", "600.0"))
DEFAULT_VOLUME_PCT = int(os.environ.get("DEFAULT_VOLUME_PCT", "85"))
DROP_GRACE_S = float(os.environ.get("DROP_GRACE_S", "25.0"))
MAX_BOXES = 20

os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|stimeout;3000000|rw_timeout;3000000",
)


def _ensure_fallback_tone() -> str | None:
    fallback_path = os.path.join(tempfile.gettempdir(), "jetson_fohlen_alarm_fallback.wav")
    if os.path.exists(fallback_path):
        return fallback_path
    try:
        sample_rate = 22050
        duration_s = 1.4
        n_samples = int(sample_rate * duration_s)
        with wave.open(fallback_path, "w") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            frames = bytearray()
            for i in range(n_samples):
                t = i / sample_rate
                freq = 880.0 if (int(t * 4) % 2 == 0) else 660.0
                env = min(1.0, min(t * 25.0, (duration_s - t) * 25.0))
                val = int(max(-32767, min(32767, env * 0.65 * 32767.0 * math.sin(2.0 * math.pi * freq * t))))
                frames.extend(struct.pack("<h", val))
            wf.writeframes(bytes(frames))
        return fallback_path
    except Exception:
        return None


def _read_cpu_percent_sampler():
    prev_total = 0
    prev_idle = 0

    def _sample() -> float:
        nonlocal prev_total, prev_idle
        try:
            with open("/proc/stat", "r", encoding="utf-8") as f:
                parts = f.readline().split()[1:]
            vals = [int(x) for x in parts]
            idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
            total = sum(vals)
            dt = total - prev_total
            di = idle - prev_idle
            prev_total, prev_idle = total, idle
            if dt <= 0:
                return 0.0
            return max(0.0, min(100.0, (1.0 - (di / dt)) * 100.0))
        except Exception:
            return 0.0

    _sample()
    return _sample


def _read_mem_info() -> tuple[float, float, float]:
    try:
        mem = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                key, rest = line.split(":", 1)
                kb = float(rest.strip().split()[0])
                mem[key] = kb
        total_gb = mem.get("MemTotal", 0.0) / (1024.0 * 1024.0)
        avail_gb = mem.get("MemAvailable", mem.get("MemFree", 0.0)) / (1024.0 * 1024.0)
        used_gb = max(0.0, total_gb - avail_gb)
        pct = (used_gb / total_gb * 100.0) if total_gb > 0 else 0.0
        return used_gb, total_gb, pct
    except Exception:
        return 0.0, 0.0, 0.0


def _read_max_temp_c() -> float | None:
    temps = []
    base = "/sys/class/thermal"
    if not os.path.isdir(base):
        return None
    for name in os.listdir(base):
        if not name.startswith("thermal_zone"):
            continue
        t_path = os.path.join(base, name, "temp")
        try:
            with open(t_path, "r", encoding="utf-8") as f:
                raw = float(f.read().strip())
            c = raw / 1000.0 if raw > 200.0 else raw
            if 0.0 < c < 130.0:
                temps.append(c)
        except Exception:
            continue
    return max(temps) if temps else None


def _read_gpu_load_pct() -> float | None:
    for path in (
        "/sys/devices/gpu.0/load",
        "/sys/devices/platform/17000000.ga10b/load",
        "/sys/devices/platform/gpu.0/load",
    ):
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    val = float(f.read().strip())
                return max(0.0, min(100.0, val / 10.0 if val > 100.0 else val))
            except Exception:
                pass
    for root_dir, _, files in os.walk("/sys/devices"):
        if "load" in files and ("gpu" in root_dir.lower() or "ga10b" in root_dir.lower() or "nvgpu" in root_dir.lower()):
            p = os.path.join(root_dir, "load")
            try:
                with open(p, "r", encoding="utf-8") as f:
                    val = float(f.read().strip())
                return max(0.0, min(100.0, val / 10.0 if val > 100.0 else val))
            except Exception:
                pass
    return None


def _fmt_duration(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "-"
    sec = int(seconds)
    if sec < 60:
        return f"{sec}s"
    mins, rem = divmod(sec, 60)
    if mins < 60:
        return f"{mins}m {rem:02d}s"
    hrs, mins = divmod(mins, 60)
    return f"{hrs}h {mins:02d}m"


class ModernSlider(tk.Canvas):
    """Schlanker, flacher Custom-Slider ohne klobige Standard-Tk-Ränder."""

    def __init__(self, parent, from_: float, to: float, value: float, on_change, width: int = 136, height: int = 24, bg: str = "#161a22", accent: str = "#638cff"):
        super().__init__(parent, width=width, height=height, bg=bg, highlightthickness=0, bd=0, cursor="hand2")
        self.from_ = float(from_)
        self.to = float(to)
        self.value = float(value)
        self.on_change = on_change
        self.w = width
        self.h = height
        self.track_bg = "#283040"
        self.accent = accent
        self.thumb_fill = "#f3f6fc"

        self.bind("<Button-1>", self._pointer)
        self.bind("<B1-Motion>", self._pointer)
        self.redraw()

    def set_value(self, val: float, fire_callback: bool = False) -> None:
        clamped = max(self.from_, min(self.to, float(val)))
        self.value = clamped
        self.redraw()
        if fire_callback and self.on_change:
            self.on_change(self.value)

    def _pointer(self, event) -> None:
        pad = 8
        span = max(1.0, self.w - 2 * pad)
        frac = max(0.0, min(1.0, (event.x - pad) / span))
        val = self.from_ + frac * (self.to - self.from_)
        self.set_value(val, fire_callback=True)

    def redraw(self) -> None:
        self.delete("all")
        pad = 8
        cy = self.h // 2
        x0, x1 = pad, self.w - pad
        span = max(1.0, x1 - x0)
        frac = (self.value - self.from_) / max(1e-9, (self.to - self.from_))
        frac = max(0.0, min(1.0, frac))
        kx = x0 + frac * span

        self.create_line(x0, cy, x1, cy, fill=self.track_bg, width=4, capstyle=tk.ROUND)
        if kx > x0:
            self.create_line(x0, cy, kx, cy, fill=self.accent, width=4, capstyle=tk.ROUND)
        self.create_oval(kx - 6, cy - 6, kx + 6, cy + 6, fill=self.thumb_fill, outline=self.accent, width=2)


class PillChip(tk.Canvas):
    """Eleganter klickbarer Status-/Mode-Chip statt klobiger Checkbuttons."""

    def __init__(self, parent, label: str, active: bool, on_toggle, bg_parent: str = "#161a22", active_bg: str = "#1f355c", active_fg: str = "#9ec0ff", active_bd: str = "#4976d6"):
        self.label = label
        self.active = bool(active)
        self.on_toggle = on_toggle
        self.active_bg = active_bg
        self.active_fg = active_fg
        self.active_bd = active_bd
        self.idle_bg = "#1e2430"
        self.idle_fg = "#8f9bb0"
        self.idle_bd = "#2d3546"

        w = max(92, len(label) * 7 + 34)
        super().__init__(parent, width=w, height=28, bg=bg_parent, highlightthickness=0, bd=0, cursor="hand2")
        self.w = w
        self.h = 28
        self.bind("<Button-1>", self._click)
        self.redraw()

    def set_active(self, val: bool) -> None:
        self.active = bool(val)
        self.redraw()

    def _click(self, _event=None) -> None:
        self.active = not self.active
        self.redraw()
        if self.on_toggle:
            self.on_toggle(self.active)

    def redraw(self) -> None:
        self.delete("all")
        bg = self.active_bg if self.active else self.idle_bg
        fg = self.active_fg if self.active else self.idle_fg
        bd = self.active_bd if self.active else self.idle_bd
        dot = self.active_fg if self.active else "#5c667a"
        r = self.h // 2

        self.create_arc(1, 1, 2 * r - 1, self.h - 1, start=90, extent=180, fill=bg, outline=bd)
        self.create_arc(self.w - 2 * r + 1, 1, self.w - 1, self.h - 1, start=-90, extent=180, fill=bg, outline=bd)
        self.create_rectangle(r - 1, 1, self.w - r + 1, self.h - 1, fill=bg, outline="")
        self.create_line(r - 1, 1, self.w - r + 1, 1, fill=bd)
        self.create_line(r - 1, self.h - 2, self.w - r + 1, self.h - 2, fill=bd)

        self.create_oval(10, r - 3, 16, r + 3, fill=dot, outline="")
        self.create_text(22, r, text=self.label, fill=fg, anchor="w", font=("TkDefaultFont", 9, "bold"))


class SegmentedBar(tk.Canvas):
    """Feiner Segment-Schalter z. B. für Erkennungs-Tiefe (Fein / Normal / Schnell)."""

    def __init__(self, parent, options: list[tuple[str, int]], current_val: int, on_select, bg_parent: str = "#161a22"):
        self.options = options
        self.current_val = current_val
        self.on_select = on_select
        seg_w = 62
        h = 26
        total_w = seg_w * len(options) + 2
        super().__init__(parent, width=total_w, height=h, bg=bg_parent, highlightthickness=0, bd=0, cursor="hand2")
        self.seg_w = seg_w
        self.h = h
        self.total_w = total_w
        self.bind("<Button-1>", self._click)
        self.redraw()

    def _click(self, event) -> None:
        idx = int(max(0, min(len(self.options) - 1, (event.x - 1) // self.seg_w)))
        _, val = self.options[idx]
        self.current_val = val
        self.redraw()
        if self.on_select:
            self.on_select(val)

    def redraw(self) -> None:
        self.delete("all")
        self.create_rectangle(1, 1, self.total_w - 1, self.h - 1, fill="#1b202b", outline="#2d3546")
        for i, (title, val) in enumerate(self.options):
            x0 = 1 + i * self.seg_w
            x1 = x0 + self.seg_w
            active = val == self.current_val
            if active:
                self.create_rectangle(x0 + 1, 2, x1 - 1, self.h - 2, fill="#293b5e", outline="#4d79d8")
                fg = "#dceaff"
                fw = "bold"
            else:
                fg = "#8d99ae"
                fw = "normal"
            self.create_text((x0 + x1) / 2, self.h / 2, text=title, fill=fg, font=("TkDefaultFont", 8, fw))


class MetricBar(tk.Canvas):
    """Dezenter Taskmanager-Balken für CPU / RAM / GPU."""

    def __init__(self, parent, label: str, width: int = 92, height: int = 18, bg: str = "#161a22", fill: str = "#5c8df6"):
        super().__init__(parent, width=width, height=height, bg=bg, highlightthickness=0, bd=0)
        self.label = label
        self.w = width
        self.h = height
        self.fill_color = fill
        self.pct = 0.0
        self.text = f"{label} --%"
        self.redraw()

    def set_metric(self, pct: float, text: str) -> None:
        self.pct = max(0.0, min(100.0, float(pct)))
        self.text = text
        self.redraw()

    def redraw(self) -> None:
        self.delete("all")
        self.create_rectangle(0, 3, self.w, self.h - 3, fill="#222936", outline="")
        bar_w = int((self.w * self.pct) / 100.0)
        color = "#e05a5a" if self.pct >= 88 else ("#e5a93c" if self.pct >= 72 else self.fill_color)
        if bar_w > 0:
            self.create_rectangle(0, 3, bar_w, self.h - 3, fill=color, outline="")
        self.create_text(self.w / 2, self.h / 2, text=self.text, fill="#e5ebf5", font=("TkFixedFont", 8))


class FoalAlarmApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1380x840")
        self.root.minsize(1080, 660)

        self.stop_event = threading.Event()
        self.state_lock = threading.Lock()
        self.photo_image = None
        self._cpu_sampler = _read_cpu_percent_sampler()

        self.conf_val = DEFAULT_CONF
        self.cooldown_val = DEFAULT_COOLDOWN_S
        self.volume_val = DEFAULT_VOLUME_PCT
        self.test_mode = True
        self.mqtt_enabled = True
        self.detection_enabled = True
        self.detect_every_n = max(1, DETECT_EVERY_N)

        self.status_text = "Starte..."
        self.foal_badge_text = "FOHLEN · NEIN"
        self.alarm_badge_text = "ALARM · AUS"
        self.last_trigger_text = "Letzter Trigger: –"
        self.cooldown_left_text = "Cooldown: bereit"

        self.last_foal_seen_ts = 0.0
        self.foal_active = False
        self.last_alarm_ts: float | None = None
        self.alarm_active = False

        self.c_bg = "#101319"
        self.c_panel = "#161a22"
        self.c_line = "#242b38"
        self.c_text = "#e8edf5"
        self.c_sub = "#8d99ae"
        self.c_accent = "#638cff"

        self.root.configure(bg=self.c_bg)
        self._build_ui()
        self.model = self._load_model(MODEL_PATH)
        self.mqtt_client = self._setup_mqtt()

        self.worker_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.worker_thread.start()
        self.sys_thread = threading.Thread(target=self._telemetry_loop, daemon=True)
        self.sys_thread.start()
        self._schedule_timer_tick()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _make_btn(self, parent, text: str, cmd, accent: bool = False, danger: bool = False) -> tk.Label:
        if danger:
            bg, fg, hover, bd = "#2a181c", "#ff8a8a", "#3d2026", "#662b33"
        elif accent:
            bg, fg, hover, bd = "#1c2b47", "#9ec0ff", "#253a61", "#3b62b0"
        else:
            bg, fg, hover, bd = "#1c212c", "#d6deeb", "#262d3d", "#2e3748"

        lbl = tk.Label(
            parent,
            text=text,
            bg=bg,
            fg=fg,
            padx=12,
            pady=5,
            font=("TkDefaultFont", 9, "bold" if accent or danger else "normal"),
            cursor="hand2",
            highlightbackground=bd,
            highlightthickness=1,
        )
        lbl.bind("<Button-1>", lambda _e: cmd())
        lbl.bind("<Enter>", lambda _e: lbl.configure(bg=hover))
        lbl.bind("<Leave>", lambda _e: lbl.configure(bg=bg))
        return lbl

    def _build_ui(self) -> None:
        # Top-Leiste: Titel + Status-Pills links, Jetson-Taskmanager rechts
        top = tk.Frame(self.root, bg=self.c_panel, padx=14, pady=9, highlightbackground=self.c_line, highlightthickness=1)
        top.pack(fill=tk.X, padx=10, pady=(10, 6))

        left = tk.Frame(top, bg=self.c_panel)
        left.pack(side=tk.LEFT)

        tk.Label(
            left,
            text=APP_TITLE,
            bg=self.c_panel,
            fg=self.c_text,
            font=("TkDefaultFont", 13, "bold"),
        ).pack(side=tk.LEFT, padx=(0, 14))

        self.lbl_foal = tk.Label(
            left,
            text=self.foal_badge_text,
            bg="#152b20",
            fg="#5be39b",
            padx=10,
            pady=3,
            font=("TkDefaultFont", 9, "bold"),
        )
        self.lbl_foal.pack(side=tk.LEFT, padx=(0, 6))

        self.lbl_alarm = tk.Label(
            left,
            text=self.alarm_badge_text,
            bg="#182234",
            fg="#8bb4fa",
            padx=10,
            pady=3,
            font=("TkDefaultFont", 9, "bold"),
        )
        self.lbl_alarm.pack(side=tk.LEFT)

        # Jetson Taskmanager-Leiste
        telem = tk.Frame(top, bg=self.c_panel)
        telem.pack(side=tk.RIGHT)

        self.bar_cpu = MetricBar(telem, "CPU", width=86, height=18, bg=self.c_panel, fill="#5c8df6")
        self.bar_cpu.pack(side=tk.LEFT, padx=(0, 6))

        self.bar_ram = MetricBar(telem, "RAM", width=96, height=18, bg=self.c_panel, fill="#45b79a")
        self.bar_ram.pack(side=tk.LEFT, padx=(0, 6))

        self.bar_gpu = MetricBar(telem, "GPU", width=82, height=18, bg=self.c_panel, fill="#9b78f2")
        self.bar_gpu.pack(side=tk.LEFT, padx=(0, 8))

        self.lbl_temp = tk.Label(
            telem,
            text="TEMP --°C",
            bg="#1d2330",
            fg="#c9d3e6",
            padx=8,
            pady=2,
            font=("TkFixedFont", 8, "bold"),
        )
        self.lbl_temp.pack(side=tk.LEFT)

        # Kontroll-Leiste: Regler, Schalter & Aktionen
        bar = tk.Frame(self.root, bg=self.c_panel, padx=14, pady=8, highlightbackground=self.c_line, highlightthickness=1)
        bar.pack(fill=tk.X, padx=10, pady=(0, 8))

        r1 = tk.Frame(bar, bg=self.c_panel)
        r1.pack(fill=tk.X, pady=(0, 7))

        tk.Label(r1, text="Schwelle", bg=self.c_panel, fg=self.c_sub, font=("TkDefaultFont", 9)).pack(side=tk.LEFT)
        self.conf_slider = ModernSlider(r1, 0.20, 0.95, self.conf_val, self._on_conf_change, width=116, bg=self.c_panel)
        self.conf_slider.pack(side=tk.LEFT, padx=(4, 4))
        self.lbl_conf = tk.Label(r1, text=f"{self.conf_val:.2f}", bg=self.c_panel, fg=self.c_text, font=("TkFixedFont", 9, "bold"), width=4)
        self.lbl_conf.pack(side=tk.LEFT, padx=(0, 14))

        tk.Label(r1, text="Cooldown (s)", bg=self.c_panel, fg=self.c_sub, font=("TkDefaultFont", 9)).pack(side=tk.LEFT)
        self.ent_cooldown = tk.Entry(
            r1,
            width=6,
            bg="#1b202b",
            fg=self.c_text,
            insertbackground=self.c_text,
            relief=tk.FLAT,
            font=("TkFixedFont", 9),
            justify=tk.CENTER,
            highlightbackground="#2d3546",
            highlightthickness=1,
        )
        self.ent_cooldown.insert(0, str(int(self.cooldown_val)))
        self.ent_cooldown.pack(side=tk.LEFT, padx=(5, 14), ipady=2)

        tk.Label(r1, text="Lautstärke", bg=self.c_panel, fg=self.c_sub, font=("TkDefaultFont", 9)).pack(side=tk.LEFT)
        self.vol_slider = ModernSlider(r1, 0, 100, self.volume_val, self._on_vol_change, width=110, bg=self.c_panel, accent="#45b79a")
        self.vol_slider.pack(side=tk.LEFT, padx=(4, 4))
        self.lbl_vol = tk.Label(r1, text=f"{self.volume_val}%", bg=self.c_panel, fg=self.c_text, font=("TkFixedFont", 9, "bold"), width=4)
        self.lbl_vol.pack(side=tk.LEFT, padx=(0, 14))

        tk.Label(r1, text="Tiefe", bg=self.c_panel, fg=self.c_sub, font=("TkDefaultFont", 9)).pack(side=tk.LEFT, padx=(0, 5))
        self.depth_bar = SegmentedBar(
            r1,
            options=[("Fein", 2), ("Normal", 5), ("Schnell", 10)],
            current_val=self.detect_every_n,
            on_select=self._on_depth_change,
            bg_parent=self.c_panel,
        )
        self.depth_bar.pack(side=tk.LEFT)

        r2 = tk.Frame(bar, bg=self.c_panel)
        r2.pack(fill=tk.X)

        self.chip_det = PillChip(
            r2,
            "Erkennung",
            self.detection_enabled,
            self._on_toggle_detection,
            bg_parent=self.c_panel,
            active_bg="#163024",
            active_fg="#5ce09a",
            active_bd="#2f7d57",
        )
        self.chip_det.pack(side=tk.LEFT, padx=(0, 6))

        self.chip_test = PillChip(
            r2,
            "Testmodus",
            self.test_mode,
            self._on_toggle_test_mode,
            bg_parent=self.c_panel,
            active_bg="#332713",
            active_fg="#f5be58",
            active_bd="#8c6420",
        )
        self.chip_test.pack(side=tk.LEFT, padx=(0, 6))

        self.chip_mqtt = PillChip(
            r2,
            "MQTT",
            self.mqtt_enabled,
            self._on_toggle_mqtt,
            bg_parent=self.c_panel,
            active_bg="#1a2944",
            active_fg="#8cb8ff",
            active_bd="#3d69b8",
        )
        self.chip_mqtt.pack(side=tk.LEFT, padx=(0, 14))

        self._make_btn(r2, "Alarm testen", self._trigger_test_alarm, accent=True).pack(side=tk.LEFT, padx=(0, 6))
        self._make_btn(r2, "Ton testen", self._play_alarm_sound).pack(side=tk.LEFT, padx=(0, 6))
        self._make_btn(r2, "Reset", self._reset_alarm, danger=True).pack(side=tk.LEFT, padx=(0, 6))
        self._make_btn(r2, "Log leeren", self._clear_log).pack(side=tk.LEFT)

        timers = tk.Frame(r2, bg=self.c_panel)
        timers.pack(side=tk.RIGHT)

        self.lbl_last_trig = tk.Label(
            timers,
            text=self.last_trigger_text,
            bg="#1b202b",
            fg="#cfd8e8",
            padx=8,
            pady=3,
            font=("TkFixedFont", 8),
        )
        self.lbl_last_trig.pack(side=tk.LEFT, padx=(0, 6))

        self.lbl_cd_left = tk.Label(
            timers,
            text=self.cooldown_left_text,
            bg="#1b202b",
            fg="#9ec0ff",
            padx=8,
            pady=3,
            font=("TkFixedFont", 8, "bold"),
        )
        self.lbl_cd_left.pack(side=tk.LEFT)

        # Hauptbereich: Live-Bild & Protokoll
        main = tk.Frame(self.root, bg=self.c_bg)
        main.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        video_wrap = tk.Frame(main, bg=self.c_panel, padx=6, pady=6, highlightbackground=self.c_line, highlightthickness=1)
        video_wrap.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))

        self.video_label = tk.Label(
            video_wrap,
            bg="#0b0d12",
            fg=self.c_sub,
            text="Warte auf RTSP-Stream...",
            font=("TkDefaultFont", 11),
        )
        self.video_label.pack(fill=tk.BOTH, expand=True)

        side = tk.Frame(main, width=360, bg=self.c_panel, padx=12, pady=10, highlightbackground=self.c_line, highlightthickness=1)
        side.pack(side=tk.RIGHT, fill=tk.Y)
        side.pack_propagate(False)

        tk.Label(side, text="STREAM & STATUS", bg=self.c_panel, fg=self.c_sub, font=("TkDefaultFont", 8, "bold")).pack(anchor=tk.W)
        self.lbl_status = tk.Label(
            side,
            text=self.status_text,
            bg=self.c_panel,
            fg=self.c_text,
            font=("TkDefaultFont", 9),
            wraplength=332,
            justify=tk.LEFT,
        )
        self.lbl_status.pack(anchor=tk.W, pady=(3, 10))

        tk.Frame(side, bg=self.c_line, height=1).pack(fill=tk.X, pady=(0, 8))
        tk.Label(side, text="PROTOKOLL", bg=self.c_panel, fg=self.c_sub, font=("TkDefaultFont", 8, "bold")).pack(anchor=tk.W, pady=(0, 4))

        self.log_text = tk.Text(
            side,
            state=tk.DISABLED,
            wrap=tk.WORD,
            bg="#10131a",
            fg="#d8e0ed",
            insertbackground="#d8e0ed",
            relief=tk.FLAT,
            padx=8,
            pady=8,
            font=("TkFixedFont", 8),
            bd=0,
        )
        self.log_text.pack(fill=tk.BOTH, expand=True)

    def _on_conf_change(self, val: float) -> None:
        self.conf_val = round(float(val), 2)
        self.lbl_conf.configure(text=f"{self.conf_val:.2f}")

    def _on_vol_change(self, val: float) -> None:
        self.volume_val = max(0, min(100, int(round(float(val)))))
        self.lbl_vol.configure(text=f"{self.volume_val}%")

    def _on_depth_change(self, every_n: int) -> None:
        self.detect_every_n = max(1, int(every_n))
        mode_map = {2: "Fein (jeder 2. Frame)", 5: "Normal (jeder 5. Frame)", 10: "Schnell (jeder 10. Frame)"}
        self._log(f"Erkennungstiefe: {mode_map.get(self.detect_every_n, f'jeder {self.detect_every_n}. Frame')}.")

    def _on_toggle_detection(self, active: bool) -> None:
        self.detection_enabled = bool(active)
        if not self.detection_enabled:
            with self.state_lock:
                self.foal_active = False
                self.last_foal_seen_ts = 0.0
            self.lbl_foal.configure(text="FOHLEN · PAUSE", bg="#2c2414", fg="#f5be58")
            self._log("Erkennung deaktiviert.")
        else:
            self.lbl_foal.configure(text="FOHLEN · NEIN", bg="#152b20", fg="#5be39b")
            self._log("Erkennung aktiviert.")

    def _on_toggle_test_mode(self, active: bool) -> None:
        self.test_mode = bool(active)
        self._log("Testmodus aktiv (kein MQTT-Versand)." if self.test_mode else "Testmodus aus.")

    def _on_toggle_mqtt(self, active: bool) -> None:
        self.mqtt_enabled = bool(active)
        if self.mqtt_enabled and self.mqtt_client is None:
            self.mqtt_client = self._setup_mqtt()
        self._log("MQTT aktiviert." if self.mqtt_enabled else "MQTT deaktiviert.")

    def _clear_log(self) -> None:
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.delete("1.0", tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def _log(self, msg: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        line = f"[{stamp}] {msg}\n"

        def _append() -> None:
            if not self.root.winfo_exists():
                return
            self.log_text.configure(state=tk.NORMAL)
            self.log_text.insert(tk.END, line)
            self.log_text.see(tk.END)
            self.log_text.configure(state=tk.DISABLED)

        try:
            self.root.after(0, _append)
        except Exception:
            pass

    def _set_status(self, msg: str) -> None:
        try:
            self.root.after(0, lambda m=msg: self.lbl_status.configure(text=m))
        except Exception:
            pass

    def _load_model(self, path: str) -> YOLO:
        model = YOLO(path)
        self._log(f"Modell geladen: {path} | Klassen: {model.names}")
        return model

    def _setup_mqtt(self):
        if mqtt is None:
            self._log("Hinweis: paho-mqtt nicht installiert (MQTT deaktiviert).")
            return None
        connected_evt = threading.Event()
        try:
            client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)

            def _on_connect(_c, _userdata, _flags, reason_code, _properties=None):
                if getattr(reason_code, "is_failure", False):
                    self._log(f"MQTT ConnAck Fehler: {reason_code}")
                else:
                    connected_evt.set()

            client.on_connect = _on_connect
            client.connect(MQTT_HOST, MQTT_PORT, keepalive=30)
            try:
                client.will_set(MQTT_TOPIC_STATUS, payload="offline", qos=1, retain=True)
            except Exception:
                pass
            client.loop_start()
            if connected_evt.wait(timeout=2.0):
                self._log(f"MQTT verbunden: {MQTT_HOST}:{MQTT_PORT}")
                self._publish_mqtt(MQTT_TOPIC_STATUS, "online")
            else:
                self._log(f"MQTT Loop gestartet ({MQTT_HOST}:{MQTT_PORT}), warte auf Broker...")
            return client
        except Exception as exc:
            self._log(f"MQTT-Verbindung fehlgeschlagen: {exc}")
            return None

    def _publish_mqtt(self, topic: str, payload: str) -> None:
        if not self.mqtt_enabled:
            self._log(f"MQTT aus -> uebersprungen ({topic}={payload})")
            return
        if self.test_mode:
            self._log(f"Testmodus aktiv -> MQTT unterdrueckt ({topic}={payload})")
            return
        client = self.mqtt_client
        if client is None:
            client = self._setup_mqtt()
            self.mqtt_client = client
        if client is None:
            self._log(f"MQTT nicht verbunden -> uebersprungen ({topic}={payload})")
            return

        def _do_pub() -> None:
            try:
                info = client.publish(topic, payload, retain=True, qos=1)
                info.wait_for_publish(timeout=2.0)
                if info.is_published():
                    self._log(f"MQTT gesendet: {topic}={payload}")
                else:
                    self._log(f"MQTT Publish unbestaetigt RC={info.rc} ({topic}={payload})")
            except Exception as exc:
                self._log(f"MQTT-Publish-Fehler: {exc}")

        threading.Thread(target=_do_pub, daemon=True).start()
    def _resolve_sound_target(self) -> tuple[str | None, bool]:
        if SOUND_FILE and os.path.exists(SOUND_FILE):
            return SOUND_FILE, False
        fb = _ensure_fallback_tone()
        if fb:
            return fb, True
        return None, False

    def _play_alarm_sound(self) -> None:
        target_path, is_fallback = self._resolve_sound_target()
        if target_path is None:
            self._log("Kein Soundfile und kein Fallback-Ton verfuegbar.")
            return
        if is_fallback:
            self._log(f"Kein {SOUND_FILE} gefunden -> nutze eingebauten Fallback-Ton.")

        vol_pct = max(0, min(100, int(self.volume_val)))
        vol_unit = f"{vol_pct / 100.0:.2f}"
        env = os.environ.copy()
        uid = os.getuid()
        env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{uid}")
        env.setdefault("PIPEWIRE_RUNTIME_DIR", f"/run/user/{uid}")

        def _run_audio() -> None:
            try:
                if shutil.which("wpctl"):
                    subprocess.run(
                        ["wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", "0"],
                        env=env,
                        check=False,
                        timeout=3,
                    )
                    subprocess.run(
                        ["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", vol_unit],
                        env=env,
                        check=False,
                        timeout=3,
                    )
                elif shutil.which("pactl"):
                    subprocess.run(
                        ["pactl", "set-sink-mute", "@DEFAULT_SINK@", "0"],
                        env=env,
                        check=False,
                        timeout=3,
                    )
                    subprocess.run(
                        ["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{vol_pct}%"],
                        env=env,
                        check=False,
                        timeout=3,
                    )

                played = False
                for cmd in (
                    ["pw-play", target_path],
                    ["paplay", target_path],
                    ["aplay", "-q", target_path],
                ):
                    if shutil.which(cmd[0]):
                        res = subprocess.run(cmd, env=env, check=False, timeout=15)
                        if res.returncode == 0:
                            played = True
                            break

                if not played:
                    self._log("Wiedergabe fehlgeschlagen: weder pw-play, paplay noch aplay erfolgreich.")
            except Exception as exc:
                self._log(f"Audio-Wiedergabe fehlgeschlagen: {exc}")

        threading.Thread(target=_run_audio, daemon=True).start()

    def _get_cooldown_seconds(self) -> float:
        try:
            raw = self.ent_cooldown.get().strip().replace(",", ".")
            val = max(5.0, float(raw))
            self.cooldown_val = val
            return val
        except Exception:
            return self.cooldown_val

    def _schedule_timer_tick(self) -> None:
        if self.stop_event.is_set():
            return
        now = time.monotonic()
        cooldown = self._get_cooldown_seconds()
        with self.state_lock:
            last_ts = self.last_alarm_ts
            active = self.alarm_active

        if last_ts is None:
            last_str = "Letzter Trigger: –"
            cd_str = "Cooldown: bereit"
        else:
            elapsed = now - last_ts
            last_str = f"Letzter Trigger: vor {_fmt_duration(elapsed)}"
            rem = cooldown - elapsed
            if active and rem > 0:
                cd_str = f"Cooldown: {_fmt_duration(rem)}"
            else:
                if active and rem <= 0:
                    with self.state_lock:
                        self.alarm_active = False
                    self.lbl_alarm.configure(text="ALARM · AUS", bg="#182234", fg="#8bb4fa")
                cd_str = "Cooldown: bereit"

        try:
            self.lbl_last_trig.configure(text=last_str)
            self.lbl_cd_left.configure(text=cd_str)
            self.root.after(500, self._schedule_timer_tick)
        except Exception:
            pass

    def _trigger_alarm(self, reason: str) -> None:
        now = time.monotonic()
        cooldown = self._get_cooldown_seconds()
        with self.state_lock:
            if self.alarm_active and self.last_alarm_ts is not None and (now - self.last_alarm_ts) < cooldown:
                return
            self.alarm_active = True
            self.last_alarm_ts = now

        import json as _json
        event_payload = _json.dumps({"alarm": 1, "reason": reason, "ts": int(time.time())})
        self._log(f"ALARM AUSGELOEST ({reason})")
        self._play_alarm_sound()
        self._publish_mqtt(MQTT_TOPIC_EVENT, event_payload)
        self._publish_mqtt(MQTT_TOPIC_STATE, "1")
        self.root.after(0, lambda: self.lbl_alarm.configure(text="ALARM · AN", bg="#38161a", fg="#ff7878"))

    def _trigger_test_alarm(self) -> None:
        now = time.monotonic()
        with self.state_lock:
            self.last_alarm_ts = now
        self._log("Manueller Alarm-Test gestartet.")
        self._play_alarm_sound()
        self._publish_mqtt(MQTT_TOPIC_STATE, "1")
        self.root.after(0, lambda: self.lbl_alarm.configure(text="ALARM · TEST", bg="#332713", fg="#f5be58"))

    def _reset_alarm(self) -> None:
        with self.state_lock:
            self.alarm_active = False
            self.foal_active = False
            self.last_foal_seen_ts = 0.0
        self._publish_mqtt(MQTT_TOPIC_STATE, "0")
        self._log("Alarm zurueckgesetzt.")
        self.root.after(0, lambda: (
            self.lbl_alarm.configure(text="ALARM · AUS", bg="#182234", fg="#8bb4fa"),
            self.lbl_foal.configure(
                text="FOHLEN · NEIN" if self.detection_enabled else "FOHLEN · PAUSE",
                bg="#152b20" if self.detection_enabled else "#2c2414",
                fg="#5be39b" if self.detection_enabled else "#f5be58",
            ),
        ))

    def _open_capture(self):
        cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _predict_frame(self, frame, conf_thres: float):
        infer_conf = max(0.50, conf_thres)
        res = self.model.predict(
            frame,
            conf=infer_conf,
            imgsz=IMGSZ,
            max_det=MAX_BOXES,
            verbose=False,
        )[0]

        dets = []
        if res.boxes is None:
            return dets

        for box in res.boxes[:MAX_BOXES]:
            cls_id = int(box.cls.item())
            conf = float(box.conf.item())
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            label = self.model.names.get(cls_id, str(cls_id))
            dets.append({"cls": label, "conf": conf, "xyxy": (x1, y1, x2, y2)})
        return dets

    def _draw_overlay(self, frame, dets, conf_thres: float):
        out = frame.copy()
        for det in dets[:MAX_BOXES]:
            x1, y1, x2, y2 = det["xyxy"]
            cls_name = det["cls"]
            conf = det["conf"]
            is_foal = cls_name.lower() == "foal"
            above = conf >= conf_thres

            if is_foal and above:
                color = (0, 0, 255)
            elif is_foal:
                color = (0, 165, 255)
            else:
                color = (0, 200, 0)

            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                out,
                f"{cls_name} {conf:.2f}",
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
            )
        return out

    def _update_foal_logic(self, dets, conf_thres: float) -> None:
        now = time.monotonic()
        strong_foals = [
            d for d in dets if d["cls"].lower() == "foal" and d["conf"] >= conf_thres
        ]

        should_trigger = False
        reason = ""
        best_conf = 0.0
        clear_foal = False

        with self.state_lock:
            if strong_foals:
                self.last_foal_seen_ts = now
                self.foal_active = True
                best_conf = max(d["conf"] for d in strong_foals)
                cooldown = self._get_cooldown_seconds()
                if not self.alarm_active or self.last_alarm_ts is None or (now - self.last_alarm_ts) >= cooldown:
                    should_trigger = True
                    reason = f"foal erkannt (conf={best_conf:.2f} >= {conf_thres:.2f})"
            else:
                if self.foal_active and (now - self.last_foal_seen_ts) > DROP_GRACE_S:
                    self.foal_active = False
                    clear_foal = True

        if strong_foals:
            try:
                self.root.after(0, lambda c=best_conf: self.lbl_foal.configure(
                    text=f"FOHLEN · JA ({c:.2f})", bg="#38161a", fg="#ff7878"
                ))
            except Exception:
                pass
            if should_trigger:
                self._trigger_alarm(reason)
        elif clear_foal:
            try:
                self.root.after(0, lambda: self.lbl_foal.configure(
                    text="FOHLEN · NEIN", bg="#152b20", fg="#5be39b"
                ))
            except Exception:
                pass

    def _render_frame(self, bgr_frame) -> None:
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        w = max(320, self.video_label.winfo_width())
        h = max(240, self.video_label.winfo_height())
        pil_img.thumbnail((w, h), Image.Resampling.BILINEAR)

        imgtk = ImageTk.PhotoImage(pil_img)

        def _apply() -> None:
            if not self.root.winfo_exists():
                return
            self.photo_image = imgtk
            self.video_label.configure(image=imgtk, text="")

        try:
            self.root.after(0, _apply)
        except Exception:
            pass

    def _telemetry_loop(self) -> None:
        while not self.stop_event.is_set():
            cpu_pct = self._cpu_sampler()
            ram_used, ram_tot, ram_pct = _read_mem_info()
            temp_c = _read_max_temp_c()
            gpu_pct = _read_gpu_load_pct()

            def _apply_telem() -> None:
                if not self.root.winfo_exists():
                    return
                self.bar_cpu.set_metric(cpu_pct, f"CPU {cpu_pct:2.0f}%")
                self.bar_ram.set_metric(ram_pct, f"RAM {ram_used:.1f}/{ram_tot:.0f}G")
                if gpu_pct is not None:
                    self.bar_gpu.set_metric(gpu_pct, f"GPU {gpu_pct:2.0f}%")
                else:
                    self.bar_gpu.set_metric(0.0, "GPU –")
                if temp_c is not None:
                    t_fg = "#ff7878" if temp_c >= 75 else ("#f5be58" if temp_c >= 62 else "#c9d3e6")
                    self.lbl_temp.configure(text=f"{temp_c:.0f}°C", fg=t_fg)
                else:
                    self.lbl_temp.configure(text="–°C", fg="#8d99ae")

            try:
                self.root.after(0, _apply_telem)
            except Exception:
                pass
            self.stop_event.wait(2.0)

    def _capture_loop(self) -> None:
        cap = None
        frame_idx = 0
        last_dets = []

        while not self.stop_event.is_set():
            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                self._set_status("Verbinde RTSP-Stream...")
                cap = self._open_capture()
                time.sleep(0.5)
                continue

            ok, frame = cap.read()
            if not ok or frame is None:
                self._set_status("RTSP-Frame verloren, verbinde neu...")
                cap.release()
                cap = None
                time.sleep(0.5)
                continue

            conf_thres = float(self.conf_val or DEFAULT_CONF)
            frame_idx += 1

            if self.detection_enabled:
                if frame_idx % max(1, self.detect_every_n) == 0:
                    try:
                        last_dets = self._predict_frame(frame, conf_thres)
                        self._update_foal_logic(last_dets, conf_thres)
                    except Exception as exc:
                        self._log(f"Inferenz-Fehler: {exc}")
                vis = self._draw_overlay(frame, last_dets, conf_thres)
                summary = ", ".join(
                    f"{d['cls']}:{d['conf']:.2f}" for d in last_dets[:5]
                ) or "keine"
                self._set_status(
                    f"RTSP aktiv · Schwelle {conf_thres:.2f} · Tiefe /{self.detect_every_n}\nErkannt: {summary}"
                )
            else:
                vis = frame
                self._set_status(f"RTSP aktiv · Erkennung pausiert · Schwelle {conf_thres:.2f}")

            self._render_frame(vis)

        if cap is not None:
            cap.release()

    def _on_close(self) -> None:
        self.stop_event.set()
        if self.mqtt_client is not None:
            try:
                if self.mqtt_enabled and not self.test_mode:
                    info = self.mqtt_client.publish(MQTT_TOPIC_STATUS, "offline", retain=True, qos=1)
                    info.wait_for_publish(timeout=1.0)
                self.mqtt_client.loop_stop()
                self.mqtt_client.disconnect()
            except Exception:
                pass
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    FoalAlarmApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
