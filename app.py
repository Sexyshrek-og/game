"""app.py - Hill Climb Rally, a pure-Python Streamlit driving game.

Run:  streamlit run app.py
"""
import time

import streamlit as st

from game_engine import GEARS, Sim, make_wav, render_frame, sound_params

st.set_page_config(page_title="Hill Climb Rally", page_icon="🏁", layout="centered")
TICK = 0.12   # seconds between frames

ss = st.session_state
if "sim" not in ss:
    ss.sim = Sim()
    ss.running = False
    ss.throttle = 0
    ss.brake = 0
    ss.gear = "N"
    ss.theme = "Modern"
    ss.cam = "TPP"
    ss.sound = True
    ss.best = None

# ------------------------------------------------------------------ callbacks
def cb_toggle():
    if ss.sim.finished:
        return
    ss.running = not ss.running
    ss.sim.last_t = time.time()


def cb_reset():
    ss.sim = Sim()
    ss.running = False
    ss.throttle, ss.brake, ss.gear = 0, 0, "N"


def cb_pedals(t, b):
    ss.throttle, ss.brake = t, b


def cb_shift(delta):
    i = GEARS.index(ss.gear) + delta
    ss.gear = GEARS[max(0, min(len(GEARS) - 1, i))]


def cb_engine():
    ss.sim.try_start_engine(ss.gear)


# ------------------------------------------------------------------ theming
CSS = {
    "Modern": """
    <style>
    .stApp {background: radial-gradient(circle at 20% 0%, #1b1f4a 0%, #0a0d1e 60%); color:#e6f0ff;}
    h1 {font-family: 'Segoe UI', sans-serif; letter-spacing: .08em; color:#00e5ff;
        text-shadow: 0 0 18px rgba(0,229,255,.55);}
    .stButton>button {border-radius: 14px; border: 1px solid #00e5ff; background:#0e1430; color:#e6f0ff;
        font-weight: 700; transition: all .15s;}
    .stButton>button:hover {background:#00e5ff; color:#04101a; box-shadow: 0 0 16px #00e5ff;}
    </style>""",
    "Classic": """
    <style>
    .stApp {background:#3a2616; color:#faeabe; font-family: 'Courier New', monospace;}
    h1, h2, h3, label, p, span {font-family: 'Courier New', monospace !important;}
    h1 {color:#ffb000; text-transform: uppercase; letter-spacing:.12em; text-shadow: 3px 3px 0 #000;}
    .stButton>button {border-radius: 0; border: 3px solid #faeabe; background:#54361c; color:#faeabe;
        font-family: 'Courier New', monospace; font-weight: 700; box-shadow: 4px 4px 0 #000;}
    .stButton>button:hover {background:#ffb000; color:#2a1a0c;}
    </style>""",
}
st.markdown(CSS[ss.theme], unsafe_allow_html=True)
st.title("🏁 Hill Climb Rally")


# ------------------------------------------------------------------ live game view
def build_view():
    @st.fragment(run_every=TICK if ss.running else None)
    def view():
        sim = ss.sim
        now = time.time()
        dt = min(max(now - sim.last_t, 0.0), 0.25)
        sim.last_t = now
        thr, brk = ss.throttle / 100.0, ss.brake / 100.0
        if ss.running:
            sim.advance(dt, thr, brk, ss.gear)
            if sim.finished and (ss.best is None or sim.finish_time < ss.best):
                ss.best = sim.finish_time
        st.image(render_frame(sim, ss.theme, ss.cam, thr, brk, ss.gear, ss.running, ss.best),
                 output_format="JPEG")
        params = sound_params(sim, thr) if (ss.sound and ss.running) else None
        if params:
            st.audio(make_wav(*params), format="audio/wav", loop=True, autoplay=True)
        if ss.running and sim.finished and abs(sim.v) < 0.05:
            ss.running = False
            st.rerun()

    return view


build_view()()

# ------------------------------------------------------------------ controls
c1, c2, c3, c4 = st.columns(4)
c1.button("⏸ Pause" if ss.running else "▶ Start", on_click=cb_toggle, use_container_width=True)
c2.button("↺ Reset", on_click=cb_reset, use_container_width=True)
c3.button("🔑 Start engine", on_click=cb_engine, use_container_width=True)
c4.toggle("🔊 Sound", key="sound")

p1, p2, p3 = st.columns(3)
p1.button("🟢 Floor it", on_click=cb_pedals, args=(100, 0), use_container_width=True)
p2.button("⚪ Coast", on_click=cb_pedals, args=(0, 0), use_container_width=True)
p3.button("🔴 Brake", on_click=cb_pedals, args=(0, 100), use_container_width=True)

s1, s2 = st.columns(2)
s1.slider("Throttle %", 0, 100, step=5, key="throttle")
s2.slider("Brake %", 0, 100, step=5, key="brake")

g1, g2, g3 = st.columns([1, 4, 1])
g1.button("⬇ Down", on_click=cb_shift, args=(-1,), use_container_width=True)
g2.radio("Gear", GEARS, key="gear", horizontal=True)
g3.button("⬆ Up", on_click=cb_shift, args=(1,), use_container_width=True)

v1, v2 = st.columns(2)
v1.radio("Camera", ["TPP", "FPV"], key="cam", horizontal=True,
         format_func=lambda c: "TPP - chase view" if c == "TPP" else "FPV - cockpit")
v2.radio("UI style", ["Modern", "Classic"], key="theme", horizontal=True)

with st.expander("How to play"):
    st.markdown(
        """
- Press **Start**, set the gear to **1** and hit **Floor it**. Reach the chequered flag 2,400 m away.
- Shift up as the RPM needle nears the red line (6,500). Use low gears on steep climbs.
- Gears 4 and 5 stall the engine at crawling speed: shift to **N**, press **Start engine**, go again.
- Too much throttle on a steep slope causes wheelspin. Ease off to regain grip.
- Downhill the car rolls: use engine braking (lift off in a low gear) and the brake.
- Sound autoplay needs a click on the page first; the Start button counts.
"""
    )
