"""LLM agents: browser-use-like, operator-like, computer-use-like and langchain-tools-like, plus human-spoofing
(hard-mode) variants. Simulated profiles, not recordings of the products: docs/DATA.md lists each assumption.

Common rhythm: every model call costs seconds (lognormal step latency), then the actions it planned run back to
back within milliseconds, so the event stream is bursts after long pauses. Every new page forces a new
observation (DOM read or screenshot), so the first action on a page always waits a full model call.
"""

from __future__ import annotations

import math

from .core import (CHROME_VERSIONS, FOCUSABLE, api_device, box, chrome_ua, chromium_hints, headless_hints,
                   lognorm, make_device, stealth_device)
from .flows import Actor
from .humans.model import TypingStyle, human_strokes, mouse_move

AGENT_FRAMEWORKS = ("browser_use", "operator", "computer_use", "langchain_tools")
AGENT_HTTP_UAS = ("python-httpx/0.28.1", "python-requests/2.32.3", "Python/3.12 aiohttp/3.11.11")
LATENCY = {"browser_use": (2500, 6000), "operator": (3000, 8000), "computer_use": (3500, 9000),
           "langchain_tools": (1200, 5000)}
ACTIONS_PER_STEP = {"browser_use": ((1, 2, 3, 4), (0.45, 0.3, 0.15, 0.1)), "operator": ((1,), (1.0,)),
                    "computer_use": ((1, 2), (0.85, 0.15)), "langchain_tools": ((1, 2), (0.8, 0.2))}
INTRA_GAP = {"browser_use": 150, "operator": 200, "computer_use": 90, "langchain_tools": 15}


def agent_device(rng, framework: str, spoof: bool) -> dict:
    if framework == "langchain_tools":
        return api_device(rng.choice(AGENT_HTTP_UAS))
    if spoof:
        return stealth_device(rng, leak_p=0.3)
    v = rng.choice(CHROME_VERSIONS)
    if framework == "browser_use":  # Playwright-driven headed Chromium: webdriver flag set
        os_name = rng.choice(("Linux", "macOS"))
        ch, sh = chromium_hints(v, os_name, brand="Chromium")
        return make_device(chrome_ua(os_name, v), ch, sh, True,
                           headless_hints(5, rng.choice((1, 2)), True, False, rng.choice((4, 8, 10)), "default"),
                           {"w": 1280, "h": 960, "screen_w": 1920, "screen_h": 1080}, kind="automation")
    if framework == "operator":  # cloud Chromium VM, screenshot-driven
        ch, sh = chromium_hints(v, "Linux")
        return make_device(chrome_ua("Linux", v), ch, sh, False,
                           headless_hints(5, 1, True, False, rng.choice((2, 4)), "denied"),
                           {"w": 1280, "h": 720, "screen_w": 1280, "screen_h": 720}, kind="cloud")
    # computer_use: desktop VM at 1024x768, Firefox ESR, OS-level (xdotool) input
    ua = "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0"
    return make_device(ua, None, None, False, headless_hints(5, 1, False, False, rng.choice((2, 4)), "default"),
                       {"w": 1024, "h": rng.choice((648, 662, 680)), "screen_w": 1024, "screen_h": 768}, kind="vm")


class Agent(Actor):
    def __init__(self, rng, device: dict, framework: str, spoof: bool):
        super().__init__(rng, device)
        r = rng
        self.fw = framework
        self.spoof = spoof
        self.channel = "api" if framework == "langchain_tools" else "browser"
        self.lat_med = r.uniform(*LATENCY[framework])
        self.remaining = 0
        self.check_txn = r.random() < 0.5
        self.style = TypingStyle(r, "desktop")  # spoofers replay human keystroke timing
        self.fitts_b = r.uniform(0.20, 0.27)
        self.m_med = r.uniform(700, 1500)

    # ---------------- rhythm
    def _model_call(self, b) -> None:
        r = self.rng
        b.wait(lognorm(r, self.lat_med, 0.35))
        n, w = ACTIONS_PER_STEP[self.fw]
        if self.spoof:  # plans several actions per call, then paces them like a person
            n, w = (2, 3, 4, 5), (0.3, 0.3, 0.2, 0.2)
        self.remaining = r.choices(n, weights=w)[0]

    def before(self, b, kind):
        r = self.rng
        if self.remaining <= 0:
            self._model_call(b)
        elif self.spoof:
            b.wait(lognorm(r, self.m_med, 0.6))
        else:
            b.wait(lognorm(r, INTRA_GAP[self.fw], 0.3))
        self.remaining -= 1

    def api_gap(self, b, kind):
        self.before(b, kind)

    def page_load(self, b) -> float:
        return lognorm(self.rng, 3 * b.rtt + 150, 0.2)

    def on_page(self, b, page):
        r = self.rng
        b.wait(r.uniform(300, 1000))  # wait for load / network idle, then observe
        self.remaining = 0
        if self.fw in ("operator", "computer_use") and page in ("balance", "confirm") and r.random() < 0.3:
            self.before(b, "scroll")
            b.scroll()
        elif self.spoof and page == "balance" and r.random() < 0.5:
            for _ in range(r.randint(1, 3)):
                b.wait(lognorm(r, 900, 0.5))
                b.scroll()

    # ---------------- primitives
    def _click(self, b, page, target):
        r = self.rng
        focusable = target in FOCUSABLE
        if self.spoof:
            x, y, mt, path = mouse_move(r, b, page, target, self.fitts_b)
            b.wait(mt)
            if focusable:
                b.focus(target)
            b.wait(lognorm(r, 95, 0.3))
            b.click(target, x, y, True, path)
            return
        cx, cy, w, h = box(page, target, b.vw)
        if self.fw == "browser_use":  # Playwright click on an indexed DOM element: exact centre
            x, y, hold = round(cx * 2) / 2, round(cy * 2) / 2, r.randint(0, 3)
        elif self.fw == "operator":  # coordinates chosen on a screenshot
            x, y, hold = round(cx + r.randint(-6, 6)), round(cy + r.randint(-4, 4)), lognorm(r, 50, 0.2)
        else:  # computer_use: xdotool mousemove + click
            x, y, hold = round(cx + r.randint(-10, 10)), round(cy + r.randint(-6, 6)), r.randint(1, 5)
        d = math.hypot(x - b.ptr[0], y - b.ptr[1])
        path = {"moves": 1, "path_px": round(d, 1), "move_ms": 0, "straightness": 1.0}
        if focusable:
            b.focus(target)
        b.wait(hold)
        b.click(target, x, y, True, path)

    def _xdotool_strokes(self, t0, n, upper):
        """xdotool type: fixed 12 ms delay per key, Shift pressed around each upper-case character."""
        r = self.rng
        strokes, t = [], t0
        for i in range(n):
            t += 12 + r.randint(0, 2)
            if i < upper:
                strokes.append((t, t + 3, "other", 0))
                t += 1
                strokes.append((t, t + 1 + r.randint(0, 1), "char", 1))
                t += 1
            else:
                strokes.append((t, t + 1 + r.randint(0, 2), "char", 1))
        return strokes

    # ---------------- actions
    def fill(self, b, page, field, n, charset, upper=0, paste=False):
        r = self.rng
        self.before(b, "field")
        self._click(b, page, field)
        if self.spoof:  # replay human timing with typos, char by char (no Shift: text is injected)
            b.keys(field, human_strokes(r, self.style, b.t, n, charset, upper, "char", shift=False))
        elif self.fw == "browser_use":  # clear + fill
            b.wait(r.randint(1, 5))
            b.input_change(field, n)
        elif self.fw == "operator":  # text inserted via the clipboard
            b.wait(lognorm(r, 40, 0.3))
            b.paste(field, n)
        else:
            b.keys(field, self._xdotool_strokes(b.t, n, upper))

    def select(self, b, page, field, n):
        r = self.rng
        self.before(b, "select")
        if self.fw == "browser_use" and not self.spoof:  # select_option from script
            b.wait(r.randint(1, 5))
            b.input_change(field, n, trusted=False)
            return
        self._click(b, page, field)
        self.before(b, "option")  # the open dropdown must be seen before choosing
        b.input_change(field, n, trusted=True)

    def submit(self, b, page, form, button):
        r = self.rng
        self.before(b, "submit")
        if self.fw == "computer_use" and not self.spoof and b.focused in FOCUSABLE and r.random() < 0.5:
            target = b.focused
            b.key_down(target, "enter")
            b.wait(1)
            b.form_submit(form)
            b.wait(2)
            b.key_up(target, "enter")
            return
        self._click(b, page, button)
        b.wait(r.randint(0, 2))
        b.form_submit(form)

    def press(self, b, page, target):
        self._click(b, page, target)
