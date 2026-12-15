"""Simulated human behaviour (no consented recordings exist yet, so every human session is labelled
source=simulated_human). Distributions and their sources are listed in docs/DATA.md:

- typing speed and inter-key intervals: Dhakal et al. 2018 (desktop, ~52 WPM mean, IKI ~239 ms mean) and
  Palin et al. 2019 (mobile, ~36 WPM mean); key hold times around 0.1 s as in the CMU keystroke benchmark
  (Killourhy & Maxion 2009);
- think time before an action: Keystroke-Level Model mental operator M = 1.35 s (Card, Moran & Newell 1983);
- pointing time: Fitts' law, Shannon form MT = a + b log2(D/W + 1) (MacKenzie 1992), b set so throughput is in the
  3.7-5 bits/s range reported for mice (Soukoreff & MacKenzie 2004);
- page dwell: Weibull with shape below 1 (Liu, White & Dumais 2010);
- assistive technology: speech-paced keyboard-only navigation for screen readers (our assumption, informed by
  Bigham et al. 2007) and scan-step-quantised input for switch access.
"""

from __future__ import annotations

import math

from ..core import FOCUSABLE, box, clamp, lognorm
from ..flows import Actor

DWELL_SCALE = {"login": 1500, "balance": 3500, "payee": 2500, "transfer": 2500, "pay": 2500, "confirm": 2500}
CHARSET_FACTOR = {"digits": 1.15, "secret": 1.1, "id": 1.05, "name": 1.0}


class TypingStyle:
    """Per-person keystroke parameters."""

    def __init__(self, rng, mode: str):
        r = rng
        self.mode = mode
        if mode == "mobile":
            wpm = clamp(r.gauss(36, 13), 12, 80)
            self.hold_med, self.err_p, self.sigma = r.uniform(60, 100), r.uniform(0.02, 0.07), r.uniform(0.3, 0.5)
        elif mode == "screen_reader":
            wpm = r.uniform(25, 45)
            self.hold_med, self.err_p, self.sigma = r.uniform(80, 120), r.uniform(0.005, 0.02), r.uniform(0.15, 0.22)
        else:  # desktop (also used for switch access fallbacks and for agents replaying human timing)
            wpm = clamp(r.gauss(52, 20), 18, 120)
            self.hold_med, self.err_p, self.sigma = r.uniform(80, 120), r.uniform(0.01, 0.06), r.uniform(0.3, 0.5)
        self.wpm = wpm
        self.iki_med = 12000.0 / wpm  # 1 word = 5 characters
        self.use_shift = r.random() < 0.85


def human_strokes(rng, st: TypingStyle, t0: int, n: int, charset: str, upper: int = 0, char_cls: str = "char",
                  shift: bool = True) -> list[tuple[int, int, str, int]]:
    """Strokes (down, up, class, delta) for typing n characters with typos and corrections."""
    med = st.iki_med * CHARSET_FACTOR.get(charset, 1.0)
    strokes: list[tuple[int, int, str, int]] = []
    t = float(t0) + lognorm(rng, 150, 0.3)

    def stroke(cls: str, delta: int) -> None:
        hold = max(15.0, lognorm(rng, st.hold_med, 0.25))
        strokes.append((int(t), int(t + hold), cls, delta))

    first = True
    pos = 0
    while pos < n:
        if not first:
            t += lognorm(rng, med, st.sigma)
            if rng.random() < 0.04:  # mid-field hesitation
                t += lognorm(rng, 700, 0.5)
        first = False
        if rng.random() < st.err_p:
            stroke(char_cls, 1)  # wrong character
            extra = min(rng.choice((0, 0, 1, 1, 2)), n - pos - 1)
            for _ in range(extra):
                t += lognorm(rng, med, st.sigma)
                stroke(char_cls, 1)
            t += lognorm(rng, 450, 0.4)  # notice the error
            for k in range(extra + 1):
                if k:
                    t += lognorm(rng, med * 0.7, 0.3)
                stroke("backspace", -1)
            t += lognorm(rng, 250, 0.3)
        stroke(char_cls, 1)
        pos += 1
    if upper and shift and st.use_shift and strokes:
        k = min(upper, len(strokes)) - 1
        down = max(t0, strokes[0][0] - int(lognorm(rng, 110, 0.3)))
        strokes.insert(0, (down, strokes[k][1] + int(lognorm(rng, 40, 0.4)), "other", 0))
    elif upper and shift and strokes:  # caps lock on, upper-case prefix, caps lock off
        k = min(upper, len(strokes))
        head, tail = strokes[:k], strokes[k:]
        on = max(t0, head[0][0] - int(lognorm(rng, 250, 0.3)))
        off = head[-1][1] + int(lognorm(rng, 200, 0.3))
        if tail:  # later characters start after caps lock is released
            delta = max(0, off + 120 - tail[0][0])
            tail = [(d + delta, u + delta, c, x) for d, u, c, x in tail]
        strokes = ([(on, on + int(lognorm(rng, 90, 0.2)), "other", 0)] + head
                   + [(off, off + int(lognorm(rng, 90, 0.2)), "other", 0)] + tail)
    return strokes


def mouse_move(rng, b, page: str, target: str, fitts_b: float, jitter: float = 6.0):
    """Human pointer movement to a target: returns (x, y, move_ms, path summary). Fitts' law timing, a curved,
    jittery path (straightness < 1) and occasional overshoot-and-correct."""
    cx, cy, w, h = box(page, target, b.vw)
    x = cx + clamp(rng.gauss(0, w / jitter), -w / 2 + 2, w / 2 - 2)
    y = cy + clamp(rng.gauss(0, h / jitter), -h / 2 + 2, h / 2 - 2)
    d = math.hypot(x - b.ptr[0], y - b.ptr[1])
    mt = (0.1 + fitts_b * math.log2(d / w + 1)) * 1000 * lognorm(rng, 1.0, 0.15)
    straight = rng.uniform(0.72, 0.97)
    path = d / straight
    if rng.random() < 0.2:
        path += 2 * rng.uniform(5, 30)
    moves = max(2, int(mt / rng.uniform(8, 17)))
    summary = {"moves": moves, "path_px": round(path, 1), "move_ms": int(mt),
               "straightness": round(d / path, 3) if path else 1.0}
    return round(x), round(y), mt, summary


class Human(Actor):
    """mode: desktop | mobile | screen_reader | switch_access."""

    def __init__(self, rng, device: dict, mode: str, hesitation: float = 1.0, paste_credentials: bool = False):
        super().__init__(rng, device)
        r = rng
        self.mode = mode
        self.hes = hesitation
        self.style = TypingStyle(r, "desktop" if mode == "switch_access" else mode)
        self.char_cls = "other" if device.get("kind") == "android" else "char"  # Android soft keyboards: key "Unidentified"
        self.m_med = r.uniform(700, 1500)  # KLM M: lognormal(median, 0.6) has mean ~1.3 s at median 1.1 s
        self.fitts_b = r.uniform(0.20, 0.27)
        self.tab_p = 0.35 if mode == "desktop" else 0.0
        self.enter_p = {"desktop": 0.4, "mobile": 0.2}.get(mode, 1.0)
        self.autofill = r.random() < {"desktop": 0.3, "mobile": 0.35, "screen_reader": 0.5}.get(mode, 0.6)
        self.paste_credentials = paste_credentials
        self.dwell_shape = r.uniform(0.7, 1.0)
        self.sr_step = r.uniform(900, 1600)  # screen-reader speech pacing per element
        self.scan = r.uniform(700, 1500)  # switch-access scan step

    # ---------------- timing
    def page_load(self, b) -> float:
        return lognorm(self.rng, 3 * b.rtt + 250, 0.3)

    def before(self, b, kind: str) -> None:
        r = self.rng
        if self.mode == "screen_reader":
            b.wait(lognorm(r, self.sr_step, 0.15))
        elif self.mode == "switch_access":
            b.wait(self.scan * r.randint(2, 6) + r.gauss(0, 25))
        else:
            factor = 1.8 if kind == "confirm" else 1.0
            b.wait(lognorm(r, self.m_med * factor * self.hes, 0.6))

    def on_page(self, b, page: str) -> None:
        r = self.rng
        if self.mode == "screen_reader":
            b.wait(lognorm(r, 1500, 0.2))  # page title announced
            for _ in range(r.randint(3, 6) if page == "login" else r.randint(4, 12)):
                b.wait(lognorm(r, self.sr_step, 0.12))
                b.key_tap("body", "nav", lognorm(r, 90, 0.2))
            return
        if self.mode == "switch_access":
            b.wait(self.scan * r.randint(4, 10))
            return
        dwell = 300 + min(r.weibullvariate(DWELL_SCALE.get(page, 2500) * self.hes, self.dwell_shape), 45_000)
        n_scroll = 0
        if page in ("balance", "confirm"):
            if self.mode == "mobile" and r.random() < 0.7:
                n_scroll = r.randint(2, 6)
            elif self.mode == "desktop" and r.random() < 0.4:
                n_scroll = r.randint(1, 3)
        if n_scroll:
            part = dwell / (n_scroll + 1)
            for _ in range(n_scroll):
                b.wait(max(260, part * r.uniform(0.5, 1.5)))
                b.scroll()
            b.wait(part)
        else:
            b.wait(dwell)

    # ---------------- pointer / focus primitives
    def _point_click(self, b, page: str, target: str) -> None:
        r = self.rng
        focusable = target in FOCUSABLE
        if self.mode == "desktop":
            x, y, mt, path = mouse_move(r, b, page, target, self.fitts_b)
            b.wait(mt)
            if focusable:
                b.focus(target)
            b.wait(lognorm(r, 95, 0.3))  # mousedown -> mouseup
            b.click(target, x, y, True, path)
        elif self.mode == "mobile":
            cx, cy, w, h = box(page, target, b.vw)
            b.wait(lognorm(r, 350, 0.35))
            if focusable:
                b.focus(target)
            b.wait(lognorm(r, 70, 0.3))
            b.click(target, round(cx + clamp(r.gauss(0, w / 5), -w / 2, w / 2)),
                    round(cy + clamp(r.gauss(0, h / 4), -h / 2, h / 2)), True)
        else:  # keyboard / switch activation: click with (0,0) but trusted
            if self.mode == "screen_reader":
                b.tab_to(target, lognorm(r, 90, 0.2))
                b.wait(lognorm(r, self.sr_step, 0.12))  # element announced
                if not focusable:
                    b.key_down(target, "enter")
                    b.click(target, 0, 0, True)
                    b.wait(lognorm(r, 90, 0.2))
                    b.key_up(target, "enter")
            else:
                b.wait(self.scan * r.randint(1, 4))
                if focusable:
                    b.focus(target)
                b.click(target, 0, 0, True)

    def _focus_field(self, b, page: str, field: str) -> None:
        r = self.rng
        if self.mode == "desktop" and b.focused in FOCUSABLE and r.random() < self.tab_p:
            b.wait(lognorm(r, 250, 0.3))
            b.tab_to(field, lognorm(r, self.style.hold_med, 0.25))
        else:
            self._point_click(b, page, field)

    # ---------------- actions
    def login(self, b, account_id: str) -> None:
        r = self.rng
        if self.autofill:
            self.before(b, "field")
            self._focus_field(b, "login", "account_id")
            b.wait(lognorm(r, 800, 0.4))  # pick the saved credential
            b.input_change("account_id", len(account_id))
            b.wait(r.randint(1, 4))
            b.input_change("password", 4)
            self.submit(b, "login", "login_form", "login_btn")
            return
        if self.paste_credentials:
            for field, n in (("account_id", len(account_id)), ("password", 4)):
                self.before(b, "field")
                self._focus_field(b, "login", field)
                self._paste(b, field, n)
            self.submit(b, "login", "login_form", "login_btn")
            return
        super().login(b, account_id)

    def _paste(self, b, field: str, n: int) -> None:
        r = self.rng
        b.wait(lognorm(r, 300, 0.3))
        if self.mode in ("desktop", "screen_reader"):
            b.key_down(field, "other")  # Ctrl / Cmd
            b.wait(lognorm(r, 120, 0.3))
            b.key_down(field, "char")  # V
            b.wait(1)
            b.paste(field, n)
            b.wait(lognorm(r, 80, 0.3))
            b.key_up(field, "char")
            b.wait(lognorm(r, 40, 0.4))
            b.key_up(field, "other")
        else:
            b.wait(lognorm(r, 900, 0.3))  # long-press menu
            b.paste(field, n)

    def fill(self, b, page, field, n, charset, upper=0, paste=False):
        r = self.rng
        self.before(b, "field")
        self._focus_field(b, page, field)
        if paste:
            self._paste(b, field, n)
            return
        if self.mode == "switch_access":
            strokes = []
            t = b.t
            for _ in range(n):
                t += self.scan * r.randint(2, 12) + r.gauss(0, 20)
                strokes.append((int(t), int(t + lognorm(r, 120, 0.1)), "char", 1))
            b.keys(field, strokes)
            return
        shift = self.mode != "mobile"
        b.keys(field, human_strokes(r, self.style, b.t, n, charset, upper, self.char_cls, shift))

    def select(self, b, page, field, n):
        r = self.rng
        self.before(b, "select")
        if self.mode == "screen_reader":
            b.tab_to(field, lognorm(r, 90, 0.2))
            for _ in range(r.randint(1, 3)):
                b.wait(lognorm(r, self.sr_step * 0.8, 0.15))
                b.key_down(field, "nav")
                b.wait(1)
                b.input_change(field, n)
                b.wait(lognorm(r, 90, 0.2))
                b.key_up(field, "nav")
            return
        self._point_click(b, page, field)
        if self.mode == "switch_access":
            b.wait(self.scan * r.randint(2, 6))
        else:
            b.wait(lognorm(r, 900 if self.mode == "desktop" else 1200, 0.4))
        b.input_change(field, n)

    def submit(self, b, page, form, button):
        r = self.rng
        self.before(b, "submit")
        if self.mode in ("desktop", "mobile") and b.focused in FOCUSABLE and r.random() < self.enter_p:
            target = b.focused
            b.key_down(target, "enter")
            b.wait(r.randint(1, 3))
            b.form_submit(form)
            b.wait(lognorm(r, 90, 0.3))
            b.key_up(target, "enter")
            return
        if self.mode == "screen_reader":
            b.tab_to(button, lognorm(r, 90, 0.2))
            b.wait(lognorm(r, self.sr_step, 0.12))
            b.key_down(button, "enter")
            b.click(button, 0, 0, True)
            b.wait(1)
            b.form_submit(form)
            b.wait(lognorm(r, 90, 0.2))
            b.key_up(button, "enter")
            return
        self._point_click(b, page, button)
        b.wait(r.randint(1, 3))
        b.form_submit(form)

    def press(self, b, page, target):
        self._point_click(b, page, target)
