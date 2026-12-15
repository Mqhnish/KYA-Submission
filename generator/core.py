"""Shared building blocks: constants, random helpers, device profiles, page layout and the SessionBuilder.

The SessionBuilder emits events exactly as the mock bank would log them (mockbank/static/logger.js for client
events, mockbank/app.py for server events), as plain dicts with None fields left out.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

IST = timezone(timedelta(hours=5, minutes=30))
DATA_START_MS = int(datetime(2026, 9, 1, tzinfo=IST).timestamp() * 1000)
DAY_MS = 86_400_000
WINDOW_DAYS = 90

# Same catalogue as mockbank/app.py (checked by a test): id -> (name, ISO 18245 MCC)
MERCHANTS = {
    "MER001": ("Synthetic Grocery", "5411"),
    "MER002": ("Synthetic Electronics", "5732"),
    "MER003": ("Synthetic Travel", "4722"),
    "MER004": ("Synthetic Utilities", "4900"),
}


# ---------------------------------------------------------------- random helpers
def lognorm(rng, median: float, sigma: float) -> float:
    return median * math.exp(rng.gauss(0.0, sigma))


def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def weighted(rng, table: dict[str, float]) -> str:
    keys = list(table)
    return rng.choices(keys, weights=[table[k] for k in keys])[0]


def hexid(rng, n: int = 16) -> str:
    return f"{rng.getrandbits(4 * n):0{n}x}"


# ---------------------------------------------------------------- page layout (approximate CSS boxes)
# (x as a fraction of viewport width, y in px, width px, height px). Used only to place pointer coordinates.
LAYOUT = {
    "login": {"account_id": (0.5, 190, 320, 38), "password": (0.5, 262, 320, 38), "login_btn": (0.5, 330, 140, 42)},
    "balance": {"go_transfer": (0.42, 360, 170, 42), "go_pay": (0.58, 360, 170, 42)},
    "payee": {"payee_name": (0.5, 190, 320, 38), "payee_id": (0.5, 262, 320, 38), "add_payee_btn": (0.5, 330, 140, 42)},
    "transfer": {"payee_select": (0.5, 190, 320, 38), "amount": (0.5, 262, 320, 38), "transfer_btn": (0.5, 330, 140, 42)},
    "pay": {"merchant_select": (0.5, 190, 320, 38), "amount": (0.5, 262, 320, 38), "pay_btn": (0.5, 330, 140, 42)},
    "confirm": {"confirm_btn": (0.44, 230, 120, 42), "cancel_btn": (0.58, 230, 120, 42)},
}
NAV_X = {"nav_balance": 0.30, "nav_payee": 0.40, "nav_transfer": 0.50, "nav_pay": 0.60, "nav_logout": 0.70}
FOCUSABLE = {"account_id", "password", "payee_name", "payee_id", "payee_select", "merchant_select", "amount"}


def box(page: str, target: str, vw: int) -> tuple[float, float, float, float]:
    if target in NAV_X:
        fx, y, w, h = NAV_X[target], 24, 80, 24
    else:
        fx, y, w, h = LAYOUT.get(page, {}).get(target, (0.5, 300, 120, 40))
    w = min(w, vw - 32)
    return fx * vw, float(y), float(w), float(h)


# ---------------------------------------------------------------- devices
CHROME_VERSIONS = (150, 151, 152, 153, 154, 155)
FIREFOX_VERSIONS = (150, 151, 152, 153)
SCREENS_DESKTOP = ((1920, 1080), (1366, 768), (1536, 864), (1440, 900), (2560, 1440), (1280, 800), (1680, 1050))
SCREENS_MOBILE = ((390, 844), (393, 852), (412, 915), (360, 800), (384, 854), (430, 932))
UA_OS = {
    "Windows": "Windows NT 10.0; Win64; x64",
    "macOS": "Macintosh; Intel Mac OS X 10_15_7",
    "Linux": "X11; Linux x86_64",
}


def chrome_ua(os_name: str, v: int, headless: bool = False) -> str:
    name = "HeadlessChrome" if headless else "Chrome"
    return f"Mozilla/5.0 ({UA_OS[os_name]}) AppleWebKit/537.36 (KHTML, like Gecko) {name}/{v}.0.0.0 Safari/537.36"


def chromium_hints(v: int, platform: str, mobile: bool = False, brand: str = "Google Chrome") -> tuple[dict, dict]:
    """(client-side navigator.userAgentData as logger.js records it, server-side sec-ch-ua headers)."""
    brands = [("Chromium", v), (brand, v), ("Not_A Brand", 24)]
    client = {"brands": [f"{b};{ver}" for b, ver in brands], "mobile": mobile, "platform": platform}
    server = {
        "sec-ch-ua": ", ".join(f'"{b}";v="{ver}"' for b, ver in brands),
        "sec-ch-ua-mobile": "?1" if mobile else "?0",
        "sec-ch-ua-platform": f'"{platform}"',
    }
    return client, server


def headless_hints(plugins: int, languages: int, chrome_obj: bool, outer_zero: bool, hw: int, notif: str) -> dict:
    return {"plugins": plugins, "languages": languages, "has_chrome_obj": chrome_obj, "outer_zero": outer_zero,
            "hardware_concurrency": hw, "notification_perm": notif}


def make_device(ua, client_hints, server_hints, webdriver, hints, viewport, browser=True, kind="desktop") -> dict:
    return {"ua": ua, "client_hints": client_hints, "server_hints": server_hints, "webdriver": webdriver,
            "headless": hints, "viewport": viewport, "browser": browser, "kind": kind}


def desktop_viewport(rng, screen=None) -> dict:
    sw, sh = screen or rng.choice(SCREENS_DESKTOP)
    if rng.random() < 0.15:
        w = int(sw * rng.uniform(0.6, 0.95))
    else:
        w = sw - rng.choice((0, 0, 15, 17))
    return {"w": w, "h": sh - rng.randint(100, 190), "screen_w": sw, "screen_h": sh}


def human_desktop_device(rng) -> dict:
    os_name = rng.choices(("Windows", "macOS", "Linux"), weights=(0.6, 0.3, 0.1))[0]
    fam = rng.choices(("chrome", "edge", "firefox", "safari"),
                      weights=(0.65, 0.1, 0.1, 0.15 if os_name == "macOS" else 0.0))[0]
    vp = desktop_viewport(rng)
    hw = rng.choice((4, 8, 8, 12, 16))
    langs = rng.choice((1, 2, 2, 3))
    if fam in ("chrome", "edge"):
        v = rng.choice(CHROME_VERSIONS)
        ua = chrome_ua(os_name, v)
        brand = "Google Chrome"
        if fam == "edge":
            ua += f" Edg/{v}.0.0.0"
            brand = "Microsoft Edge"
        ch, sh = chromium_hints(v, os_name, brand=brand)
        hints = headless_hints(5, langs, True, False, hw, "default")
    elif fam == "firefox":
        v = rng.choice(FIREFOX_VERSIONS)
        ua = f"Mozilla/5.0 ({UA_OS[os_name]}; rv:{v}.0) Gecko/20100101 Firefox/{v}.0"
        ch = sh = None
        hints = headless_hints(5, langs, False, False, hw, "default")
    else:
        ua = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) "
              "Version/19.1 Safari/605.1.15")
        ch = sh = None
        hints = headless_hints(5, langs, False, False, 8, "default")
    return make_device(ua, ch, sh, False, hints, vp, kind="desktop")


def human_mobile_device(rng) -> dict:
    sw, sh_ = rng.choice(SCREENS_MOBILE)
    vp = {"w": sw, "h": sh_ - rng.randint(80, 140), "screen_w": sw, "screen_h": sh_}
    if rng.random() < 0.6:
        v = rng.choice(CHROME_VERSIONS)
        ua = (f"Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/{v}.0.0.0 "
              "Mobile Safari/537.36")
        ch, sh = chromium_hints(v, "Android", mobile=True)
        hints = headless_hints(0, 2, True, False, 8, "default")
        kind = "android"
    else:
        ua = ("Mozilla/5.0 (iPhone; CPU iPhone OS 18_6 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) "
              "Version/19.1 Mobile/15E148 Safari/604.1")
        ch = sh = None
        hints = headless_hints(0, 1, False, False, 4, "na")
        kind = "ios"
    return make_device(ua, ch, sh, False, hints, vp, kind=kind)


def stealth_device(rng, leak_p: float = 0.4) -> dict:
    """A desktop-Chrome fingerprint forged by an automation tool. With probability leak_p it leaks one inconsistency
    (client hints platform disagreeing with the UA, or a HeadlessChrome brand), as partial spoofs often do."""
    d = human_desktop_device(rng)
    v = rng.choice(CHROME_VERSIONS)
    os_name = rng.choice(("Windows", "Windows", "macOS"))
    ua = chrome_ua(os_name, v)
    leak = rng.random() < leak_p
    if leak and rng.random() < 0.6:
        ch, sh = chromium_hints(v, "Linux")
    elif leak:
        ch, sh = chromium_hints(v, os_name, brand="HeadlessChrome")
    else:
        ch, sh = chromium_hints(v, os_name)
    hints = headless_hints(5, rng.choice((1, 2)), True, False, rng.choice((2, 4, 8)), "default")
    return make_device(ua, ch, sh, False, hints, d["viewport"], kind="stealth")


def api_device(ua: str, server_hints: dict | None = None) -> dict:
    return make_device(ua, None, server_hints, None, None, None, browser=False, kind="api")


# ---------------------------------------------------------------- session builder
class SessionBuilder:
    """Accumulates events for one session with a monotone clock (ts_ms never decreases)."""

    def __init__(self, session_id: str, account_id: str, t0: int, device: dict, agent_id: str | None = None,
                 rtt_ms: float = 40.0, page_header: bool = True):
        self.sid = session_id
        self.acc = account_id
        self.t = int(t0)
        self.dev = device
        self.agent_id = agent_id
        self.rtt = rtt_ms
        self.page_header = page_header
        self.events: list[dict] = []
        self.page: str | None = None
        self.last_keydown: int | None = None
        self.focused: str | None = None
        vw = device["viewport"]["w"] if device.get("viewport") else 1280
        self.vw = vw
        self.ptr = (vw * 0.5, 420.0)

    # clock
    def wait(self, ms: float) -> None:
        if ms > 0:
            self.t += int(round(ms))

    def _emit(self, etype: str, page: str, target: str | None, fields: dict) -> dict:
        e = {"session_id": self.sid, "account_id": self.acc, "ts_ms": self.t, "type": etype, "page": page}
        if target is not None:
            e["target"] = target
        for k, v in fields.items():
            if v is not None:
                e[k] = v
        self.events.append(e)
        return e

    # client side (logger.js)
    def client(self, etype: str, target: str | None = None, **fields) -> dict:
        fields["source"] = "client"
        return self._emit(etype, self.page or "login", target, fields)

    def page_view(self, page: str) -> None:
        self.page = page
        self.last_keydown = None
        self.focused = None
        d = self.dev
        self.client("page_view", user_agent=d["ua"], client_hints=d["client_hints"], webdriver_flag=d["webdriver"],
                    headless_hints=d["headless"], viewport=d["viewport"])

    def focus(self, target: str) -> None:
        if self.focused == target:
            return
        if self.focused is not None:
            self.client("blur", self.focused)
        self.client("focus", target)
        self.focused = target

    def click(self, target: str, x: float, y: float, trusted: bool = True, path: dict | None = None) -> None:
        self.client("click", target, pointer={"x": round(float(x), 1), "y": round(float(y), 1)}, trusted=trusted,
                    meta={"pointer_path": path} if path else None)
        if x or y:
            self.ptr = (x, y)

    def key_tap(self, target: str, cls: str, hold: float, trusted: bool = True) -> None:
        iv = None if self.last_keydown is None else self.t - self.last_keydown
        self.client("key", target, key_interval_ms=iv, key_phase="down", key_class=cls, trusted=trusted)
        self.last_keydown = self.t
        self.wait(max(1, hold))
        self.client("key", target, key_interval_ms=self.t - self.last_keydown, key_phase="up", key_class=cls,
                    trusted=trusted)

    def key_down(self, target: str, cls: str, trusted: bool = True) -> None:
        iv = None if self.last_keydown is None else self.t - self.last_keydown
        self.client("key", target, key_interval_ms=iv, key_phase="down", key_class=cls, trusted=trusted)
        self.last_keydown = self.t

    def key_up(self, target: str, cls: str, trusted: bool = True) -> None:
        iv = 0 if self.last_keydown is None else self.t - self.last_keydown
        self.client("key", target, key_interval_ms=iv, key_phase="up", key_class=cls, trusted=trusted)

    def tab_to(self, target: str, hold: float) -> None:
        """Tab key: keydown on the focused element, focus moves, keyup lands on the new element."""
        self.key_down(self.focused or "body", "tab")
        self.wait(1)
        self.focus(target)
        self.wait(max(1, hold - 1))
        self.key_up(target, "tab")

    def keys(self, target: str, strokes: list[tuple[int, int, str, int]], length: int = 0, trusted: bool = True) -> int:
        """Emit keystrokes. Each stroke is (down_ms, up_ms, key_class, value_len delta). Overlapping strokes
        (key rollover) are merged in time order; key_interval_ms is computed the way logger.js does."""
        items = []
        for i, (td, tu, cls, dl) in enumerate(strokes):
            items.append((td, i, 0, cls, dl))
            if dl:
                items.append((td + (1 if tu - td > 1 else 0), i, 1, cls, dl))
            items.append((tu, i, 2, cls, dl))
        items.sort()
        for t, _i, ph, cls, dl in items:
            if t > self.t:
                self.t = t
            if ph == 0:
                self.key_down(target, cls, trusted)
            elif ph == 1:
                length = max(0, length + dl)
                self.client("input_change", target, value_len=length, trusted=trusted)
            else:
                self.key_up(target, cls, trusted)
        return length

    def input_change(self, target: str, n: int, trusted: bool = True) -> None:
        self.client("input_change", target, value_len=n, trusted=trusted)

    def paste(self, target: str, n: int) -> None:
        self.client("paste", target, value_len=n, trusted=True)
        self.client("input_change", target, value_len=n, trusted=True)

    def scroll(self) -> None:
        self.client("scroll", "window", trusted=True)

    def form_submit(self, form: str, trusted: bool = True) -> None:
        self.client("form_submit", form, trusted=trusted)

    # server side (mockbank/app.py)
    def server(self, etype: str, target: str | None = None, **fields) -> dict:
        d = self.dev
        fields.update(user_agent=d["ua"], client_hints=d["server_hints"] or None, source="server",
                      agent_id=self.agent_id)
        page = self.page if (self.page_header and self.page) else "api"
        return self._emit(etype, page, target, fields)

    def api(self, path: str) -> None:
        self.wait(self.rtt * 0.5)
        self.server("api_call", path)
