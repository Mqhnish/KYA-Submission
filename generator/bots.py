"""Scripted bots: selenium-like, playwright-like, puppeteer-like and raw HTTP replay, plus humanised (hard-mode)
variants. These are simulated profiles of how each kind of tool behaves by default, not recordings of the tools;
docs/DATA.md lists each fingerprint and why we expect it.
"""

from __future__ import annotations

import math

from .core import (CHROME_VERSIONS, FOCUSABLE, api_device, box, chrome_ua, chromium_hints, headless_hints,
                   lognorm, make_device, stealth_device)
from .flows import Actor

BOT_FRAMEWORKS = ("selenium", "playwright", "puppeteer", "http_replay")
HTTP_UAS = ("python-requests/2.32.3", "curl/8.10.1", "Go-http-client/1.1", "python-httpx/0.28.1",
            "okhttp/4.12.0")


def bot_device(rng, framework: str, humanised: bool) -> dict:
    if framework == "http_replay":
        if humanised:  # copies a real browser's headers, but sends no page views or UI events
            v = rng.choice(CHROME_VERSIONS)
            os_name = rng.choice(("Windows", "macOS"))
            return api_device(chrome_ua(os_name, v), chromium_hints(v, os_name)[1])
        if rng.random() < 0.25:  # browser UA pasted in, but no client hints (inconsistent)
            return api_device(chrome_ua("Windows", rng.choice(CHROME_VERSIONS)))
        return api_device(rng.choice(HTTP_UAS))
    if humanised:
        return stealth_device(rng)
    v = rng.choice(CHROME_VERSIONS)
    hw = rng.choice((2, 4, 8))
    if framework == "playwright":  # headless shell, default 1280x720
        ch, sh = chromium_hints(v, "Linux", brand="HeadlessChrome")
        return make_device(chrome_ua("Linux", v, headless=True), ch, sh, True,
                           headless_hints(0, 1, False, True, hw, "denied"),
                           {"w": 1280, "h": 720, "screen_w": 1280, "screen_h": 720}, kind="headless")
    if framework == "puppeteer":  # new headless, default 800x600
        ch, sh = chromium_hints(v, "Linux", brand="HeadlessChrome")
        return make_device(chrome_ua("Linux", v, headless=True), ch, sh, True,
                           headless_hints(5, 1, True, False, hw, "denied"),
                           {"w": 800, "h": 600, "screen_w": 800, "screen_h": 600}, kind="headless")
    # selenium: chromedriver, headed on a desktop or VM, sometimes --headless=new
    os_name = rng.choice(("Windows", "Linux", "Linux"))
    headless = rng.random() < 0.4
    ch, sh = chromium_hints(v, os_name, brand="HeadlessChrome" if headless else "Google Chrome")
    screen = rng.choice(((1920, 1080), (1366, 768), (1280, 1024)))
    vp = {"w": screen[0] - 16, "h": screen[1] - 130, "screen_w": screen[0], "screen_h": screen[1]}
    return make_device(chrome_ua(os_name, v, headless=headless), ch, sh, True,
                       headless_hints(5, rng.choice((1, 2)), True, False, hw, "denied" if headless else "default"),
                       vp, kind="headless" if headless else "automation")


class Bot(Actor):
    def __init__(self, rng, device: dict, framework: str, humanised: bool):
        super().__init__(rng, device)
        r = rng
        self.fw = framework
        self.hm = humanised
        self.channel = "api" if framework == "http_replay" else "browser"
        # per-instance script configuration
        self.sleep = r.choice((300, 500, 1000, 1500, 2000))  # selenium time.sleep between steps
        self.overhead = r.uniform(15, 45)  # WebDriver round trip
        self.gap = r.uniform(25, 110)  # playwright/puppeteer actionability + CDP overhead
        self.explicit = r.choice((0, 0, 250, 500, 1000))  # playwright waitForTimeout
        self.delay = r.choice((0, 0, 5, 10, 20, 50, 100))  # puppeteer page.type delay
        self.js_click = r.random() < 0.5  # puppeteer element.click() via evaluate
        self.const = r.choice((0, 5, 10, 50, 100, 250))  # http replay fixed delay
        # humanised: uniform random waits, iid lognormal keystrokes, Bezier pointer
        self.lo, self.hi = r.uniform(300, 800), r.uniform(1500, 4000)
        self.iki, self.iki_sigma = r.uniform(110, 220), r.uniform(0.25, 0.45)
        self.check_txn = r.random() < 0.2

    # ---------------- timing
    def page_load(self, b) -> float:
        return lognorm(self.rng, 3 * b.rtt + 100, 0.15)

    def before(self, b, kind):
        r = self.rng
        if self.hm:
            b.wait(r.uniform(self.lo, self.hi))
        elif self.fw == "selenium":
            b.wait(self.sleep + lognorm(r, self.overhead, 0.25))
        elif self.fw == "playwright":
            b.wait(self.explicit + lognorm(r, self.gap, 0.15))
        else:
            b.wait(lognorm(r, self.gap, 0.15))

    def on_page(self, b, page):
        r = self.rng
        if self.hm:
            b.wait(r.uniform(800, 4000))
            if page == "balance" and r.random() < 0.5:
                for _ in range(r.randint(1, 3)):
                    b.wait(r.uniform(300, 1200))
                    b.scroll()
        elif self.fw == "selenium":
            b.wait(lognorm(r, self.overhead, 0.2))
        else:
            b.wait(lognorm(r, 15, 0.3))

    def api_gap(self, b, kind):
        r = self.rng
        if self.hm:
            b.wait(r.uniform(800, 6000))
        else:
            b.wait(self.const + lognorm(r, 3, 0.3))

    # ---------------- primitives
    def _click(self, b, page, target):
        r = self.rng
        focusable = target in FOCUSABLE
        cx, cy, w, h = box(page, target, b.vw)
        d = math.hypot(cx - b.ptr[0], cy - b.ptr[1])
        if self.hm:  # Bezier curve: smooth, slightly curved, timing not Fitts-like
            x, y = round(cx + r.uniform(-w / 4, w / 4)), round(cy + r.uniform(-h / 4, h / 4))
            path_px = d * r.uniform(1.03, 1.15)
            move_ms = r.uniform(300, 900)
            path = {"moves": r.randint(25, 70), "path_px": round(path_px, 1), "move_ms": int(move_ms),
                    "straightness": round(d / path_px, 3) if path_px else 1.0}
            b.wait(move_ms)
            if focusable:
                b.focus(target)
            b.wait(r.uniform(30, 120))
            b.click(target, x, y, True, path)
            return
        if self.fw == "puppeteer" and self.js_click:
            if focusable:
                b.focus(target)
                b.wait(r.randint(0, 2))
            b.click(target, 0, 0, trusted=False)
            return
        # WebDriver / CDP click: one synthetic move to the exact centre, then press
        path = {"moves": 1, "path_px": round(d, 1), "move_ms": 0, "straightness": 1.0}
        if focusable:
            b.focus(target)
        b.wait(r.randint(0, 3))
        b.click(target, round(cx * 2) / 2, round(cy * 2) / 2, True, path)

    def _fixed_strokes(self, t0, n, interval, hold):
        r = self.rng
        strokes, t = [], t0
        for _ in range(n):
            t += interval + r.randint(0, 1)
            strokes.append((t, t + hold + r.randint(0, 1), "char", 1))
        return strokes

    def _humanised_strokes(self, t0, n):
        r = self.rng
        strokes, t = [], float(t0)
        for i in range(n):
            t += lognorm(r, self.iki, self.iki_sigma)
            strokes.append((int(t), int(t + r.uniform(40, 110)), "char", 1))
            if r.random() < 0.02 and i < n - 1:  # injected typo, corrected after a fixed pause
                t += lognorm(r, self.iki, self.iki_sigma)
                strokes.append((int(t), int(t + r.uniform(40, 110)), "char", 1))
                t += 200
                strokes.append((int(t), int(t + r.uniform(40, 110)), "backspace", -1))
        return strokes

    # ---------------- actions
    def fill(self, b, page, field, n, charset, upper=0, paste=False):
        r = self.rng
        self.before(b, "field")
        if self.hm:
            self._click(b, page, field)
            b.keys(field, self._humanised_strokes(b.t, n))
        elif self.fw == "playwright":  # locator.fill(): focus + one input event, no key events
            b.focus(field)
            b.wait(r.randint(1, 3))
            b.input_change(field, n)
        elif self.fw == "selenium":  # send_keys: per-character key events, almost no spacing
            self._click(b, page, field)
            b.keys(field, self._fixed_strokes(b.t, n, r.randint(1, 3), 0))
        else:  # puppeteer page.type(sel, text, {delay}): hold = delay, down-to-down = delay
            self._click(b, page, field)
            b.keys(field, self._fixed_strokes(b.t, n, max(1, self.delay), self.delay))

    def select(self, b, page, field, n):
        r = self.rng
        self.before(b, "select")
        if self.hm or self.fw == "selenium":
            self._click(b, page, field)
            b.wait(r.uniform(200, 900) if self.hm else r.randint(5, 20))
            b.input_change(field, n, trusted=True)
        else:  # selectOption / page.select: value set by script, input event dispatched by script
            b.wait(r.randint(1, 3))
            b.input_change(field, n, trusted=False)

    def submit(self, b, page, form, button):
        self.before(b, "submit")
        self._click(b, page, button)
        b.wait(self.rng.randint(0, 2))
        b.form_submit(form, trusted=not (self.fw == "puppeteer" and self.js_click and not self.hm))

    def press(self, b, page, target):
        self._click(b, page, target)
