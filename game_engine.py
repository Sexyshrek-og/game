"""game_engine.py - physics, rendering and sound for Hill Climb Rally.

Pure Python (numpy + Pillow + stdlib). No JavaScript, no game libraries.
"""
from __future__ import annotations

import io
import math
import time
import wave
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
G = 9.81
MASS = 1200.0          # kg
WR = 0.32              # wheel radius, m
FINAL = 3.9            # final drive
EFF = 0.9              # drivetrain efficiency
CRR = 0.025            # rolling resistance on dirt/gravel
DRAG_K = 0.5 * 1.2 * 0.32 * 2.2   # 0.5*rho*Cd*A
MU = 1.0               # tyre grip
REAR_SHARE = 0.55      # share of weight on driven (rear) wheels
FB_MAX = 11000.0       # max brake force, N
IDLE = 900.0
REDLINE = 6500.0
GEARS = ["R", "N", "1", "2", "3", "4", "5"]
RATIOS = {"R": -3.4, "N": 0.0, "1": 3.6, "2": 2.1, "3": 1.4, "4": 1.0, "5": 0.8}
TQ_RPM = [0, 800, 1500, 2500, 3500, 4200, 5200, 6000, 6500, 6800]
TQ_NM = [0, 110, 160, 195, 215, 220, 205, 170, 120, 0]
FINISH_X = 2400.0
OUT_W, OUT_H = 800, 450


# --------------------------------------------------------------------------
# Terrain
# --------------------------------------------------------------------------
def _smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def terrain_h(x):
    """Ground height (m) at horizontal position x (scalar or array)."""
    x = np.asarray(x, dtype=float)
    env = 0.35 + 0.65 * np.clip(x / 1500.0, 0.0, 1.0)
    hills = env * (14 * np.sin(x / 110.0) + 6 * np.sin(x / 45.0 + 1.0)
                   + 1.2 * np.sin(x / 11.0 + 0.5))
    ramp = _smooth(0, 70, x) * (1 - _smooth(FINISH_X - 220, FINISH_X - 40, x))
    trend = 0.03 * np.minimum(x, FINISH_X - 220) * _smooth(0, 70, x)
    return hills * ramp + trend


def slope_angle(x, wheelbase=2.6):
    return math.atan2(float(terrain_h(x + wheelbase / 2) - terrain_h(x - wheelbase / 2)), wheelbase)


# --------------------------------------------------------------------------
# Vehicle physics
# --------------------------------------------------------------------------
@dataclass
class Sim:
    x: float = 0.0
    v: float = 0.0
    rpm: float = IDLE
    engine_on: bool = True
    t: float = 0.0
    finished: bool = False
    finish_time: float = 0.0
    wheel_ang: float = 0.0
    a: float = 0.0
    a_s: float = 0.0
    pitch_vis: float = 0.0
    slope_s: float = 0.0
    wheelspin: bool = False
    limiter: bool = False
    msg: str = ""
    last_t: float = field(default_factory=time.time)
    cam_y: float = 0.0

    def __post_init__(self):
        self.cam_y = float(terrain_h(self.x))

    # one fixed physics sub-step
    def _step(self, h, thr, brk, gear):
        ratio = RATIOS[gear]
        gr = abs(ratio) * FINAL
        th = slope_angle(self.x)
        s, c = math.sin(th), math.cos(th)
        wheel_rpm = abs(self.v) / WR * gr * 60 / (2 * math.pi)
        engaged = ratio != 0.0

        # stalling: too tall a gear at crawling speed
        if self.engine_on and engaged and gear in ("4", "5") and wheel_rpm < 500:
            self.engine_on = False
            self.msg = "STALLED - shift to N, then START ENGINE"

        if not self.engine_on:
            target = 0.0
        elif engaged:
            target = max(wheel_rpm, IDLE)
        else:
            target = IDLE + thr * (REDLINE + 300 - IDLE)
        self.rpm += (target - self.rpm) * min(1.0, h * (12 if engaged else 5))

        self.limiter = self.engine_on and self.rpm >= REDLINE
        thr_eff = 0.0 if self.limiter else thr

        f_pow = 0.0
        self.wheelspin = False
        if self.engine_on and engaged:
            torque = thr_eff * float(np.interp(self.rpm, TQ_RPM, TQ_NM))
            f_drive = torque * ratio * FINAL * EFF / WR
            fmax = MU * REAR_SHARE * MASS * G * c
            self.wheelspin = abs(f_drive) > fmax and thr > 0.2
            f_drive = max(-fmax, min(fmax, f_drive))
            t_eb = (18 + 0.012 * self.rpm) * (1 - thr_eff)
            f_eb = -math.tanh(self.v * 4) * t_eb * gr * EFF / WR
            f_pow = f_drive + f_eb

        f_grav = -MASS * G * s
        f_aero = -DRAG_K * self.v * abs(self.v)
        f_ex = f_pow + f_grav + f_aero
        f_res = CRR * MASS * G * c + brk * FB_MAX

        v = self.v
        if abs(v) < 0.05:
            if abs(f_ex) <= f_res:
                v_new, a = 0.0, 0.0
            else:
                a = (f_ex - math.copysign(f_res, f_ex)) / MASS
                v_new = v + a * h
        else:
            a = (f_ex - math.copysign(f_res, v)) / MASS
            v_new = v + a * h
            if v * v_new < 0:
                v_new = 0.0
        self.v = v_new
        self.a = a
        self.a_s += (a - self.a_s) * min(1.0, h * 5)
        self.x += self.v * c * h
        if self.x < 0:
            self.x, self.v = 0.0, max(self.v, 0.0)
        self.wheel_ang += self.v / WR * h
        if not self.finished and self.x >= FINISH_X:
            self.finished = True
            self.finish_time = self.t

    def advance(self, dt, thr, brk, gear):
        if self.finished:
            thr, brk = 0.0, 1.0
        else:
            self.t += dt
        n = max(1, int(math.ceil(dt * 120)))
        h = dt / n
        for _ in range(n):
            self._step(h, thr, brk, gear)
        if self.engine_on:
            self.msg = ""
        self.cam_y += (float(terrain_h(self.x)) - self.cam_y) * min(1.0, dt * 4)
        target = max(-0.06, min(0.06, 0.012 * self.a_s))
        self.pitch_vis += (target - self.pitch_vis) * min(1.0, dt * 6)
        self.slope_s += (slope_angle(self.x) - self.slope_s) * min(1.0, dt * 6)

    def try_start_engine(self, gear):
        if self.engine_on:
            return
        if gear != "N":
            self.msg = "Shift to N before starting the engine"
            return
        self.engine_on = True
        self.rpm = IDLE
        self.msg = ""


# --------------------------------------------------------------------------
# Engine sound (synthesised with numpy, looped WAV)
# --------------------------------------------------------------------------
SR = 16000


def sound_params(sim, thr):
    if not sim.engine_on:
        return None
    rb = round(sim.rpm / 250) * 250
    f = max(20, int(round(rb / 30 / 2)) * 2)          # 4-cyl firing frequency, even Hz
    tb = int(round(min(1.0, thr) * 3))
    wb = min(5, int(abs(sim.v) * 3.6 / 40))
    return (f, tb, wb, bool(sim.limiter))


@lru_cache(maxsize=300)
def make_wav(f, tb, wb, lim):
    n = SR
    t = np.arange(n) / SR
    w = 2 * np.pi * f * t
    amps = (1.0, 0.75, 0.55, 0.42, 0.30, 0.22, 0.15, 0.10)
    sig = np.zeros(n)
    for k, a in enumerate(amps, 1):
        sig += a * np.sin(k * w + 0.09 * k * k)
    sig += 0.5 * np.sin(0.5 * w + 0.3)                 # half-order engine "lope"
    sig = np.tanh(sig * (0.45 + 0.30 * tb))
    sig /= np.max(np.abs(sig)) + 1e-9
    rng = np.random.default_rng(7)
    sp = np.fft.rfft(rng.normal(size=n))
    fr = np.fft.rfftfreq(n, 1 / SR)
    low = np.fft.irfft(sp * (fr < 200 + 4 * f), n)
    low /= np.max(np.abs(low)) + 1e-9
    sig += (0.06 + 0.10 * tb) * low                    # intake roar
    if wb > 0:
        hi = np.fft.irfft(sp * ((fr > 600) & (fr < 3500)), n)
        hi /= np.max(np.abs(hi)) + 1e-9
        sig += 0.05 * wb * hi                          # wind / road noise
    if lim:
        sig *= 1 - 0.75 * (np.sin(2 * np.pi * 13 * t) > 0)   # rev limiter chop
    sig = sig / (np.max(np.abs(sig)) + 1e-9) * (0.35 + 0.15 * tb)
    pcm = (sig * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


# --------------------------------------------------------------------------
# Drawing helpers
# --------------------------------------------------------------------------
THEMES = {
    "Modern": dict(
        sky_top=(10, 14, 44), sky_bot=(255, 112, 150), sun=(255, 214, 120), cloud=(120, 70, 140),
        mount1=(36, 28, 86), mount2=(58, 44, 120),
        grass_a=(20, 128, 112), grass_b=(24, 142, 124), dirt=(70, 48, 62),
        road_a=(46, 50, 64), road_b=(54, 58, 74),
        rumble_a=(0, 229, 255), rumble_b=(240, 240, 255), line=(255, 255, 255),
        car=(255, 56, 96), car_dark=(150, 20, 52), glass=(20, 30, 60),
        tree=(16, 98, 92), tree2=(24, 120, 108),
        panel=(10, 14, 30), accent=(0, 229, 255), accent2=(255, 64, 200),
        text=(230, 240, 255), warn=(255, 80, 80), ok=(60, 255, 160), fog=(255, 112, 150),
    ),
    "Classic": dict(
        sky_top=(70, 150, 222), sky_bot=(252, 232, 176), sun=(255, 244, 200), cloud=(255, 255, 255),
        mount1=(120, 146, 176), mount2=(92, 150, 112),
        grass_a=(84, 150, 58), grass_b=(98, 166, 68), dirt=(150, 100, 52),
        road_a=(112, 98, 84), road_b=(124, 108, 92),
        rumble_a=(214, 48, 38), rumble_b=(250, 250, 250), line=(250, 240, 200),
        car=(214, 48, 38), car_dark=(130, 22, 18), glass=(150, 200, 230),
        tree=(34, 104, 52), tree2=(46, 124, 62),
        panel=(84, 54, 28), accent=(255, 176, 0), accent2=(214, 48, 38),
        text=(250, 234, 190), warn=(255, 90, 60), ok=(120, 220, 90), fog=(252, 232, 176),
    ),
}


@lru_cache(maxsize=64)
def font(size, mono=False):
    names = (["DejaVuSansMono-Bold.ttf"] if mono else []) + ["DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf"]
    for n in names:
        try:
            return ImageFont.truetype(n, max(6, int(size)))
        except Exception:
            pass
    try:
        return ImageFont.load_default(max(6, int(size)))
    except TypeError:
        return ImageFont.load_default()


def txt(d, xy, s, fnt, fill, anchor="mm"):
    try:
        d.text(xy, s, font=fnt, fill=fill, anchor=anchor)
    except Exception:
        d.text(xy, s, font=fnt, fill=fill)


def rect(d, x0, y0, x1, y1, fill=None, outline=None, width=1):
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    d.rectangle([x0, y0, x1, y1], fill=fill, outline=outline, width=width)


def ell(d, x0, y0, x1, y1, **kw):
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    d.ellipse([x0, y0, x1, y1], **kw)


def mix(c1, c2, t):
    t = max(0.0, min(1.0, t))
    return tuple(int(a + (b - a) * t) for a, b in zip(c1, c2))


def hash01(n):
    return (math.sin(n * 12.9898 + 78.233) * 43758.5453) % 1.0


@lru_cache(maxsize=8)
def sky_img(top, bot, w, h):
    t = np.linspace(0, 1, h)[:, None, None]
    arr = np.array(top, float)[None, None, :] * (1 - t) + np.array(bot, float)[None, None, :] * t
    arr = np.repeat(arr, w, axis=1).astype(np.uint8)
    return Image.fromarray(arr, "RGB")


def fmt_time(t):
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


# --------------------------------------------------------------------------
# Third-person (side-scrolling) renderer
# --------------------------------------------------------------------------
def render_tpp(sim, pal, w, h, thr, brk):
    img = sky_img(pal["sky_top"], pal["sky_bot"], w, h).copy()
    d = ImageDraw.Draw(img)
    ppm = w / 38.0
    sx0 = w * 0.33
    gy = sim.cam_y

    def X(wx):
        return (wx - sim.x) * ppm + sx0

    def Y(wy):
        return h * 0.64 - (wy - gy) * ppm

    r = h * 0.09
    ell(d, w * 0.78 - r, h * 0.16 - r, w * 0.78 + r, h * 0.16 + r, fill=pal["sun"])
    for i in range(5):
        cx = ((i * w * 0.42 - sim.x * ppm * 0.03) % (w * 1.4)) - w * 0.2
        cy = h * (0.10 + 0.07 * ((i * 37) % 5) / 4)
        for dx, dy, rr in ((0, 0, .045), (.04, .01, .035), (-.04, .012, .032)):
            rad = rr * h * 1.3
            ell(d, cx + dx * w - rad, cy + dy * h - rad * .6, cx + dx * w + rad, cy + dy * h + rad * .6, fill=pal["cloud"])

    xs = np.arange(0, w + 8, 8)
    for k, amp, base, col in ((0.04, 0.12, 0.50, pal["mount1"]), (0.10, 0.08, 0.58, pal["mount2"])):
        u = (xs + sim.x * ppm * k) / ppm
        ym = h * base - h * amp * (0.6 * np.sin(u / 18 + k * 50) + 0.4 * np.sin(u / 6.3 + k * 90)) + gy * ppm * k * 0.5
        pts = [(float(a), float(b)) for a, b in zip(xs, ym)] + [(w, h), (0, h)]
        d.polygon(pts, fill=col)

    step = max(2, int(w / 200))
    txs = np.arange(0, w + step, step)
    wx = sim.x + (txs - sx0) / ppm
    ty = h * 0.64 - (terrain_h(wx) - gy) * ppm
    top = [(float(a), float(b)) for a, b in zip(txs, ty)]
    d.polygon(top + [(w, h), (0, h)], fill=pal["dirt"])

    # trees (behind the road strip)
    x_left = sim.x - sx0 / ppm
    x_right = sim.x + (w - sx0) / ppm
    for m in range(int(x_left // 7) * 7, int(x_right) + 8, 7):
        rr = hash01(m)
        tx = m + rr * 6
        if rr < 0.45 and tx > 25 and abs(tx - FINISH_X) > 20:
            bx, by = X(tx), Y(float(terrain_h(tx)))
            sz = (3.2 + rr * 4.5) * ppm
            rect(d, bx - 0.18 * ppm, by - 1.3 * ppm, bx + 0.18 * ppm, by + 0.5 * ppm, fill=(80, 50, 30))
            d.polygon([(bx - sz * .38, by - 1.0 * ppm), (bx + sz * .38, by - 1.0 * ppm), (bx, by - sz)], fill=pal["tree"])
            d.polygon([(bx - sz * .30, by - sz * .45), (bx + sz * .30, by - sz * .45), (bx, by - sz * 1.1)], fill=pal["tree2"])

    gt = 0.9 * ppm
    d.polygon(top + [(float(a), float(b) + gt) for a, b in zip(txs[::-1], ty[::-1])], fill=pal["grass_a"])
    rd = [(a, b + 0.25 * ppm) for a, b in top]
    d.line(rd, fill=pal["road_a"], width=max(2, int(0.55 * ppm)), joint="curve")

    # distance posts
    fp = font(w * 0.022, True)
    for m in range(int(x_left // 100) * 100, int(x_right) + 100, 100):
        if m < 0 or m > FINISH_X:
            continue
        bx, by = X(m), Y(float(terrain_h(m)))
        rect(d, bx - .1 * ppm, by - 2.4 * ppm, bx + .1 * ppm, by, fill=pal["line"])
        rect(d, bx - 1.0 * ppm, by - 3.4 * ppm, bx + 1.0 * ppm, by - 2.2 * ppm, fill=pal["accent"])
        txt(d, (bx, by - 2.8 * ppm), str(int(FINISH_X - m)), fp, pal["panel"])

    # finish line
    fx = X(FINISH_X)
    if -8 * ppm < fx < w + 8 * ppm:
        by = Y(float(terrain_h(FINISH_X)))
        rect(d, fx - .15 * ppm, by - 9 * ppm, fx + .15 * ppm, by, fill=(235, 235, 235))
        cw = 0.6 * ppm
        for i in range(10):
            for j in range(4):
                col = (250, 250, 250) if (i + j) % 2 else (15, 15, 15)
                off = math.sin(sim.t * 6 + i * 0.5) * 0.12 * ppm * (i / 9)
                x1 = fx - .15 * ppm - i * cw
                rect(d, x1 - cw, by - 9 * ppm + j * cw + off, x1, by - 9 * ppm + (j + 1) * cw + off, fill=col)
        txt(d, (fx - 3.2 * ppm, by - 10.2 * ppm), "FINISH", font(w * 0.03, True), pal["text"])
        for i in range(8):
            rect(d, fx - 1.6 * ppm + i * 0.4 * ppm, by - .1 * ppm, fx - 1.2 * ppm + i * 0.4 * ppm, by + .3 * ppm,
                 fill=(250, 250, 250) if i % 2 else (15, 15, 15))

    # car geometry
    x = sim.x
    h0, h1 = float(terrain_h(x - 1.3)), float(terrain_h(x + 1.3))
    ang = math.atan2(h1 - h0, 2.6) + sim.pitch_vis
    ym = (h0 + h1) / 2
    ca, sa = math.cos(ang), math.sin(ang)

    def P(lx, ly):
        return (X(x + lx * ca - ly * sa), Y(ym + lx * sa + ly * ca))

    # dust
    spd = abs(sim.v)
    if spd > 3 or sim.wheelspin:
        k = int(sim.t * 25)
        n = 3 + (6 if sim.wheelspin else 0) + int(min(spd, 30) / 8)
        for i in range(n):
            rr = hash01(k * 7 + i)
            px, py = P(-1.6 - rr * 2.5 - i * 0.2, 0.2 + hash01(k + i * 3) * 0.7)
            rad = (0.15 + rr * 0.35) * ppm
            ell(d, px - rad, py - rad, px + rad, py + rad, fill=mix(pal["dirt"], (230, 230, 230), 0.45))

    body = [(-2.15, 0.38), (-2.2, 0.85), (-1.5, 0.95), (-0.95, 1.38), (0.55, 1.42), (1.25, 0.98), (2.15, 0.82), (2.2, 0.42)]
    d.polygon([P(*p) for p in body], fill=pal["car"])
    d.polygon([P(*p) for p in [(-2.2, 0.38), (-2.2, 0.56), (2.2, 0.58), (2.2, 0.42)]], fill=pal["car_dark"])
    d.polygon([P(*p) for p in [(-0.85, 1.0), (-0.5, 1.32), (0.45, 1.34), (0.95, 1.0)]], fill=pal["glass"])
    hx, hy = P(-0.05, 1.12)
    ell(d, hx - .17 * ppm, hy - .17 * ppm, hx + .17 * ppm, hy + .17 * ppm, fill=(60, 50, 50))
    d.polygon([P(*p) for p in [(-2.15, 0.95), (-2.3, 1.18), (-1.75, 1.2), (-1.6, 0.97)]], fill=pal["car_dark"])
    bl = (255, 40, 40) if brk > 0.1 else (120, 20, 20)
    d.polygon([P(*p) for p in [(-2.2, 0.68), (-2.2, 0.84), (-2.0, 0.84), (-2.0, 0.68)]], fill=bl)
    hl = P(2.12, 0.72)
    ell(d, hl[0] - .18 * ppm, hl[1] - .12 * ppm, hl[0] + .18 * ppm, hl[1] + .12 * ppm, fill=(255, 245, 170))
    for lx in (-1.3, 1.3):
        cx_, cy_ = P(lx, 0.34)
        rad = 0.36 * ppm
        ell(d, cx_ - rad, cy_ - rad, cx_ + rad, cy_ + rad, fill=(22, 22, 24))
        ell(d, cx_ - rad * .58, cy_ - rad * .58, cx_ + rad * .58, cy_ + rad * .58, fill=(190, 190, 196))
        for kk in range(4):
            a = sim.wheel_ang + kk * math.pi / 2
            d.line([(cx_, cy_), (cx_ + math.cos(a) * rad * .56, cy_ + math.sin(a) * rad * .56)], fill=(70, 70, 76),
                   width=max(1, int(ppm * .1)))
    return img


# --------------------------------------------------------------------------
# First-person (cockpit, pseudo-3D) renderer
# --------------------------------------------------------------------------
def render_fpv(sim, pal, w, h, thr, brk):
    img = sky_img(pal["sky_top"], pal["sky_bot"], w, h).copy()
    d = ImageDraw.Draw(img)
    focal = w * 0.85
    pitch = sim.slope_s + sim.pitch_vis
    shake = math.sin(sim.t * 45) * min(2.0, abs(sim.v) * 0.03) * (w / 800)
    base_h = h * 0.38
    yh = base_h + focal * math.tan(pitch) + shake          # true horizon on screen
    hmid = (float(terrain_h(sim.x - 1.3)) + float(terrain_h(sim.x + 1.3))) / 2
    cam_y = hmid + 1.25
    fog = pal["fog"]

    # mountains + sun on the horizon
    r = h * 0.09
    ell(d, w * 0.72 - r, yh - h * 0.22 - r, w * 0.72 + r, yh - h * 0.22 + r, fill=pal["sun"])
    xs = np.arange(0, w + 8, 8)
    for k, amp, col in ((0.02, 0.16, pal["mount1"]), (0.05, 0.09, pal["mount2"])):
        u = (xs + sim.x * w * 0.002 * k * 40) / (w / 60)
        ym = yh - h * amp * (0.55 + 0.45 * np.sin(u / 17 + k * 80)) - h * 0.0
        pts = [(float(a), float(b)) for a, b in zip(xs, ym)] + [(w, yh + 4), (0, yh + 4)]
        d.polygon(pts, fill=col)

    # road segments (geometric spacing)
    n = 96
    ds = [0.35] + [0.8 * 1.06 ** i for i in range(n - 1)]
    dsa = np.array(ds)
    hs = terrain_h(sim.x + dsa)
    sy = (base_h + shake) - focal * np.tan(np.arctan2(hs - cam_y, dsa) - pitch)
    cx = w / 2
    hw_m = 4.2

    objs = []
    m0 = int((sim.x + 2) // 10) * 10 + 10
    for m in range(m0, int(sim.x + 205), 10):
        for side in (-1, 1):
            rr = hash01(m * 2 + side)
            if rr < 0.5 and m > 25 and abs(m - FINISH_X) > 25:
                objs.append((m + hash01(m + side * 7) * 6 - sim.x, "tree", side * (7 + rr * 30), rr))
        if m % 50 == 0 and m < FINISH_X:
            for side in (-1, 1):
                objs.append((m - sim.x, "post", side * 5.1, 0))
    if 0.5 < FINISH_X - sim.x < 205:
        objs.append((FINISH_X - sim.x, "finish", 0, 0))
    objs.sort(key=lambda o: -o[0])
    oi = 0

    def fogt(dist):
        return min(1.0, dist / 200.0) ** 1.3 * 0.75

    for i in range(n - 1, -1, -1):
        dist = ds[i]
        band = int((sim.x + dist) // 6) % 2
        ft = fogt(dist)
        gc = mix(pal["grass_a"] if band else pal["grass_b"], fog, ft)
        y_i = float(sy[i])
        if y_i < h:
            rect(d, 0, max(0.0, y_i), w, h, fill=gc)
        if i > 0:
            s_i = focal / dist
            s_n = focal / ds[i - 1]
            y_n = float(sy[i - 1])
            rc = mix(pal["road_a"] if band else pal["road_b"], fog, ft)
            ru = mix(pal["rumble_a"] if band else pal["rumble_b"], fog, ft)
            hwi, hwn = hw_m * s_i, hw_m * s_n
            ri, rn = 0.45 * s_i, 0.45 * s_n
            d.polygon([(cx - hwi - ri, y_i), (cx - hwi, y_i), (cx - hwn, y_n), (cx - hwn - rn, y_n)], fill=ru)
            d.polygon([(cx + hwi, y_i), (cx + hwi + ri, y_i), (cx + hwn + rn, y_n), (cx + hwn, y_n)], fill=ru)
            d.polygon([(cx - hwi, y_i), (cx + hwi, y_i), (cx + hwn, y_n), (cx - hwn, y_n)], fill=rc)
            if band:
                lw_i, lw_n = 0.12 * s_i, 0.12 * s_n
                d.polygon([(cx - lw_i, y_i), (cx + lw_i, y_i), (cx + lw_n, y_n), (cx - lw_n, y_n)],
                          fill=mix(pal["line"], fog, ft))
        nd = ds[i - 1] if i > 0 else 0.0
        while oi < len(objs) and objs[oi][0] >= nd:
            od, kind, lat, rr = objs[oi]
            oi += 1
            if od < 0.6:
                continue
            gy_o = float(terrain_h(sim.x + od))
            oy = (base_h + shake) - focal * math.tan(math.atan2(gy_o - cam_y, od) - pitch)
            ox = cx + lat * focal / od
            s = focal / od
            of = fogt(od)
            if kind == "tree" and -4 * s < ox < w + 4 * s:
                sz = 3.5 + rr * 6
                rect(d, ox - .2 * s, oy - 1.4 * s, ox + .2 * s, oy, fill=mix((80, 50, 30), fog, of))
                d.polygon([(ox - sz * .4 * s, oy - 1.2 * s), (ox + sz * .4 * s, oy - 1.2 * s), (ox, oy - sz * s)],
                          fill=mix(pal["tree"], fog, of))
                d.polygon([(ox - sz * .3 * s, oy - sz * .5 * s), (ox + sz * .3 * s, oy - sz * .5 * s), (ox, oy - sz * 1.1 * s)],
                          fill=mix(pal["tree2"], fog, of))
            elif kind == "post":
                rect(d, ox - .1 * s, oy - 1.6 * s, ox + .1 * s, oy, fill=mix(pal["line"], fog, of))
                rect(d, ox - .35 * s, oy - 1.9 * s, ox + .35 * s, oy - 1.4 * s, fill=mix(pal["accent"], fog, of))
            elif kind == "finish":
                for sd in (-1, 1):
                    rect(d, cx + sd * 5.3 * s - .2 * s, oy - 7.5 * s, cx + sd * 5.3 * s + .2 * s, oy, fill=(235, 235, 235))
                bw = 10.6 * s
                cols = 14
                cwid = bw / cols
                for ci in range(cols):
                    for rj in range(3):
                        col = (250, 250, 250) if (ci + rj) % 2 else (15, 15, 15)
                        x1 = cx - bw / 2 + ci * cwid
                        rect(d, x1, oy - 7.5 * s + rj * 0.6 * s, x1 + cwid, oy - 7.5 * s + (rj + 1) * 0.6 * s, fill=col)

    # cockpit
    car, dark = pal["car"], (22, 22, 26)
    d.polygon([(w * .20, h * .80), (w * .80, h * .80), (w * .68, h * .70), (w * .32, h * .70)], fill=car)
    d.polygon([(w * .32, h * .70), (w * .68, h * .70), (w * .65, h * .685), (w * .35, h * .685)], fill=pal["car_dark"])
    d.polygon([(0, h * .86), (w * .25, h * .80), (w * .75, h * .80), (w, h * .86), (w, h), (0, h)], fill=dark)
    d.line([(0, h * .86), (w * .25, h * .80), (w * .75, h * .80), (w, h * .86)], fill=pal["accent"], width=max(1, int(h * .006)))
    d.polygon([(0, 0), (w * .085, 0), (w * .21, h * .80), (0, h * .86)], fill=dark)
    d.polygon([(w, 0), (w * .915, 0), (w * .79, h * .80), (w, h * .86)], fill=dark)
    rect(d, 0, 0, w, h * .05, fill=dark)
    ell(d, w * .30, h * .79, w * .70, h * 1.16, outline=(40, 40, 46), width=max(3, int(h * .035)))
    rect(d, w * .46, h * .86, w * .54, h * .97, fill=(40, 40, 46))
    rect(d, w * .44, h * .055, w * .56, h * .115, fill=mix(pal["sky_top"], pal["sky_bot"], .5), outline=(60, 60, 66), width=2)
    return img


# --------------------------------------------------------------------------
# HUD (classic analogue / modern digital)
# --------------------------------------------------------------------------
def panel(d, box, pal, theme):
    if theme == "Classic":
        d.rectangle(box, fill=pal["panel"], outline=pal["text"], width=3)
    else:
        d.rounded_rectangle(box, radius=10, fill=pal["panel"], outline=pal["accent"], width=2)


def gauge(d, cx, cy, r, val, vmax, pal, theme, label, disp, unit, major, red_from=None, div=1):
    f = max(0.0, min(1.0, val / vmax))
    a0 = 135
    if theme == "Classic":
        ell(d, cx - r - 6, cy - r - 6, cx + r + 6, cy + r + 6, fill=(190, 190, 198), outline=(90, 90, 96), width=3)
        ell(d, cx - r, cy - r, cx + r, cy + r, fill=(22, 20, 18))
        for i in range(major * 2 + 1):
            ang = math.radians(a0 + 270 * i / (major * 2))
            c, s = math.cos(ang), math.sin(ang)
            v = i * vmax / (major * 2)
            col = pal["warn"] if red_from is not None and v >= red_from else pal["text"]
            if i % 2 == 0:
                d.line([(cx + c * r * .80, cy + s * r * .80), (cx + c * r * .94, cy + s * r * .94)], fill=col, width=3)
                txt(d, (cx + c * r * .62, cy + s * r * .62), str(int(v / div)), font(r * .19, True), col)
            else:
                d.line([(cx + c * r * .87, cy + s * r * .87), (cx + c * r * .94, cy + s * r * .94)], fill=col, width=1)
        txt(d, (cx, cy + r * .30), label, font(r * .15, True), pal["text"])
        txt(d, (cx, cy + r * .58), disp, font(r * .2, True), pal["accent"])
        ang = math.radians(a0 + 270 * f)
        c, s = math.cos(ang), math.sin(ang)
        d.line([(cx - c * r * .15, cy - s * r * .15), (cx + c * r * .78, cy + s * r * .78)], fill=(255, 60, 40), width=4)
        ell(d, cx - r * .08, cy - r * .08, cx + r * .08, cy + r * .08, fill=(200, 200, 205))
    else:
        ell(d, cx - r, cy - r, cx + r, cy + r, fill=pal["panel"])
        bb = [cx - r + 4, cy - r + 4, cx + r - 4, cy + r - 4]
        wd = max(4, int(r * .12))
        d.arc(bb, a0, a0 + 270, fill=(40, 50, 78), width=wd)
        if red_from is not None:
            d.arc([cx - r + 4 - wd // 2, cy - r + 4 - wd // 2, cx + r - 4 + wd // 2, cy + r - 4 + wd // 2],
                  a0 + 270 * red_from / vmax, a0 + 270, fill=pal["warn"], width=3)
        if f > 0.005:
            col = pal["accent"] if f < .8 else pal["accent2"]
            d.arc([bb[0] - 3, bb[1] - 3, bb[2] + 3, bb[3] + 3], a0, a0 + 270 * f, fill=mix(col, pal["panel"], .65), width=wd + 6)
            d.arc(bb, a0, a0 + 270 * f, fill=col, width=wd)
        txt(d, (cx, cy - r * .05), disp, font(r * .5, False), pal["text"])
        txt(d, (cx, cy + r * .38), unit, font(r * .17, False), pal["accent"])
        txt(d, (cx, cy + r * .62), label, font(r * .14, False), mix(pal["text"], pal["panel"], .4))


def draw_hud(img, sim, theme, pal, thr, brk, gear, running, best):
    d = ImageDraw.Draw(img)
    W, H = img.size
    mono = theme == "Classic"
    kmh = abs(sim.v) * 3.6
    prog = max(0.0, min(1.0, sim.x / FINISH_X))

    panel(d, (10, 10, 175, 62), pal, theme)
    txt(d, (92, 27), "TIME  " + fmt_time(sim.finish_time if sim.finished else sim.t), font(17, mono), pal["text"])
    txt(d, (92, 48), "BEST  " + (fmt_time(best) if best else "--:--.-"), font(14, mono), pal["accent"])
    panel(d, (625, 10, 790, 62), pal, theme)
    txt(d, (707, 27), f"TO GO  {max(0, FINISH_X - sim.x):,.0f} m", font(16, mono), pal["text"])
    txt(d, (707, 48), f"ALT  {float(terrain_h(sim.x)):.0f} m", font(14, mono), pal["accent"])

    bx0, bx1, by = 200, 600, 30
    if theme == "Classic":
        rect(d, bx0, by - 8, bx1, by + 8, fill=pal["panel"], outline=pal["text"], width=2)
        rect(d, bx0 + 3, by - 5, bx0 + 3 + (bx1 - bx0 - 6) * prog, by + 5, fill=pal["accent"])
    else:
        d.rounded_rectangle((bx0, by - 6, bx1, by + 6), radius=6, fill=pal["panel"], outline=(50, 60, 90))
        if prog > 0.01:
            d.rounded_rectangle((bx0, by - 6, bx0 + (bx1 - bx0) * prog, by + 6), radius=6, fill=pal["accent"])
    mx = bx0 + (bx1 - bx0) * prog
    d.polygon([(mx, by + 12), (mx - 6, by + 22), (mx + 6, by + 22)], fill=pal["accent2"])
    txt(d, (bx1 + 14, by), "FIN", font(12, mono), pal["text"])

    gauge(d, 100, 350, 76, sim.rpm, 8000, pal, theme, "RPM", f"{sim.rpm / 1000:.1f}", "x1000", 8,
          red_from=REDLINE, div=1000)
    gauge(d, 700, 350, 76, kmh, 240, pal, theme, "KM/H", f"{kmh:.0f}", "km/h", 8)

    panel(d, (345, 365, 455, 440), pal, theme)
    txt(d, (400, 376), "GEAR", font(11, mono), pal["text"])
    txt(d, (400, 410), gear, font(48, mono), pal["warn"] if gear == "R" else pal["accent"])

    def bar(x0, frac, col, name):
        rect(d, x0, 340, x0 + 16, 440, fill=pal["panel"], outline=pal["text"], width=2)
        if frac > 0:
            rect(d, x0 + 3, 437 - 94 * frac, x0 + 13, 437, fill=col)
        txt(d, (x0 + 8, 331), name, font(11, mono), pal["text"])

    bar(300, thr, pal["ok"], "T")
    bar(484, brk, pal["warn"], "B")

    banner = None
    col = pal["warn"]
    if sim.finished:
        banner, col = f"FINISH!  {fmt_time(sim.finish_time)}", pal["ok"]
    elif not running:
        banner, col = "PAUSED - press START", pal["accent"]
    elif not sim.engine_on:
        banner = sim.msg or "ENGINE OFF"
    elif sim.limiter:
        banner = "REV LIMIT - shift up!"
    elif sim.wheelspin:
        banner, col = "WHEELSPIN", pal["accent"]
    elif sim.msg:
        banner = sim.msg
    if banner:
        fb = font(22, mono)
        wd = d.textlength(banner, font=fb) + 40 if hasattr(d, "textlength") else 300
        panel(d, (W / 2 - wd / 2, 74, W / 2 + wd / 2, 112), pal, theme)
        txt(d, (W / 2, 93), banner, fb, col)
    return img


def render_frame(sim, theme, cam, thr, brk, gear, running, best=None):
    pal = THEMES[theme]
    if theme == "Classic":
        rw, rh = OUT_W // 2, OUT_H // 2
    else:
        rw, rh = int(OUT_W * 1.4), int(OUT_H * 1.4)
    scene = (render_tpp if cam == "TPP" else render_fpv)(sim, pal, rw, rh, thr, brk)
    resample = Image.Resampling.NEAREST if theme == "Classic" else Image.Resampling.BOX
    img = scene.resize((OUT_W, OUT_H), resample)
    return draw_hud(img, sim, theme, pal, thr, brk, gear, running, best)
