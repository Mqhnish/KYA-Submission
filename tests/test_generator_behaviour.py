"""Generator: each actor family leaves the fingerprint it is supposed to leave."""

import statistics
from collections import defaultdict

import pytest

from generator.core import MERCHANTS
from generator.dataset import generate
from kya_fixtures import FIXTURE_SEED


@pytest.fixture(scope="module")
def groups():
    g = defaultdict(list)
    for s in generate(FIXTURE_SEED, 0.1, validate=False):
        m = s["meta"]
        if m["scenario"] == "agent_session_takeover":  # two clients in one session: test_leakage.py checks the switch
            continue
        g[(m["framework"], m["variant"])].append(s["events"])
    return g


def char_ikis(sessions):
    """Down-to-down intervals between consecutive character keydowns in the same field."""
    out = []
    for ev in sessions:
        prev = None
        for e in ev:
            if e["type"] == "page_view":
                prev = None
            if e["type"] == "key" and e["key_phase"] == "down":
                if prev is not None and prev["target"] == e["target"] and prev["key_class"] == e["key_class"] == "char":
                    out.append(e["key_interval_ms"])
                prev = e
    return out


def events(sessions, etype):
    return [e for ev in sessions for e in ev if e["type"] == etype]


def test_merchants_match_mockbank():
    from mockbank.app import MERCHANTS as BANK

    assert MERCHANTS == BANK


def test_human_typing_in_published_range(groups):
    desk = statistics.median(char_ikis(groups[("human_desktop", "standard")]))
    mob = statistics.median(char_ikis(groups[("human_mobile", "standard")]))
    assert 150 < desk < 350  # Dhakal et al. 2018: mean IKI ~239 ms
    assert mob > desk  # Palin et al. 2019: mobile typing is slower
    keys = events(groups[("human_desktop", "standard")], "key")
    assert any(e["key_class"] == "backspace" for e in keys)  # typos get corrected


def test_human_mouse_paths_are_curved(groups):
    clicks = [e for e in events(groups[("human_desktop", "standard")], "click") if "meta" in e]
    assert clicks
    assert all(e["meta"]["pointer_path"]["straightness"] < 1.0 for e in clicks)
    assert all(e["meta"]["pointer_path"]["moves"] >= 2 for e in clicks)


def test_assistive_humans_keyboard_only_and_regular(groups):
    for fw in ("human_screen_reader", "human_switch_access"):
        sess = groups[(fw, "assistive")]
        clicks = events(sess, "click")
        assert clicks and all(e["pointer"] == {"x": 0.0, "y": 0.0} and e["trusted"] for e in clicks)
        assert not any("meta" in e for e in clicks)
        assert all(e["webdriver_flag"] is False for e in events(sess, "page_view"))
    sr = char_ikis(groups[("human_screen_reader", "assistive")])
    assert statistics.median(sr) > statistics.median(char_ikis(groups[("human_desktop", "standard")]))
    sw = char_ikis(groups[("human_switch_access", "assistive")])
    assert statistics.median(sw) > 1000  # scan-step quantised: seconds per character


def test_scripted_bots(groups):
    pv = events(groups[("playwright", "standard")], "page_view")
    assert all(e["webdriver_flag"] and "HeadlessChrome" in e["user_agent"] for e in pv)
    assert not events(groups[("playwright", "standard")], "key")  # fill(): no key events
    assert all(e["meta"]["pointer_path"]["straightness"] == 1.0
               for e in events(groups[("playwright", "standard")], "click"))
    pup = char_ikis(groups[("puppeteer", "standard")])
    assert statistics.pstdev(pup) < 3 or max(pup) <= 101  # fixed page.type delay
    sel = char_ikis(groups[("selenium", "standard")])
    assert max(sel) <= 5
    http = groups[("http_replay", "standard")]
    assert all(e["source"] == "server" for ev in http for e in ev)  # API calls without page views


def test_llm_agents_burst_after_pauses(groups):
    for fw in ("browser_use", "operator", "computer_use"):
        for ev in groups[(fw, "standard")]:
            gaps = [b["ts_ms"] - a["ts_ms"] for a, b in zip(ev, ev[1:])]
            assert max(gaps) > 1000, fw  # model latency
    assert any(e["type"] == "paste" for ev in groups[("operator", "standard")] for e in ev)
    bu = groups[("browser_use", "standard")]
    assert not events(bu, "key") and events(bu, "input_change")  # whole-field fill
    lc = groups[("langchain_tools", "standard")]
    assert all(e["source"] == "server" for ev in lc for e in ev)


def test_hard_mode_spoofs_fingerprint(groups):
    for key in (("playwright", "humanised"), ("browser_use", "human_spoof"), ("operator", "human_spoof")):
        sess = groups[key]
        assert all(e["webdriver_flag"] is False and "HeadlessChrome" not in e["user_agent"]
                   for e in events(sess, "page_view")), key
        assert statistics.median(char_ikis(sess)) > 80, key  # human-like typing speed


def test_payee_new_follows_mockbank_rule():
    """payee_new is True only until the first confirmed transfer to a payee the account never paid before."""
    from generator.dataset import Context

    ctx = Context(FIXTURE_SEED)
    t = ctx.test_ctx
    saved = {a: set(p["payees"]) for a, p in {**ctx.accounts, **ctx.rings, **t.accounts, **t.rings}.items()}
    for s in generate(FIXTURE_SEED, 0.05, validate=False):
        paid = set(saved[s["meta"]["account_id"]])
        for e in s["events"]:
            if e["type"] == "txn_initiate" and e["target"] == "transfer":
                assert e["payee_new"] == (e["payee_id"] not in paid)
            elif e["type"] == "txn_initiate":
                assert e["payee_new"] is False and e["mcc"] == MERCHANTS[e["payee_id"]][1]
            elif e["type"] == "txn_confirm" and e["target"] == "transfer":
                paid.add(e["payee_id"])
