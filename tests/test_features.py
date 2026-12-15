import math
import random
import time

import pytest
from nacl.signing import SigningKey

from kya import features as F
from kya.features import MISSING, AccountHistory, SessionState, extract, feature_names
from kya.mandate import issue_mandate
from kya.registry import AgentRegistry
from kya.schema import Event

T0 = 1_700_000_000_000
ISSUER = SigningKey(bytes(range(32)))
AGENT = SigningKey(bytes(range(3, 35)))


def ev(t, type_, page="transfer", **kw):
    d = {"session_id": "s1", "account_id": "ACC0001", "ts_ms": T0 + t, "type": type_, "page": page}
    d.update(kw)
    return d


def run(events, **kw):
    st = SessionState(**kw)
    for e in events:
        st.update(e)
    return st, st.features()


def typed_field(t, field, n, flight=180, hold=90, page="transfer", backspaces=0):
    """Human-like typing of n chars into a field: keydown, input_change, keyup per char."""
    out, length = [], 0
    out.append(ev(t, "focus", page, target=field))
    t += 300
    for i in range(n + backspaces):
        is_bs = i >= n
        out.append(ev(t, "key", page, target=field, key_phase="down", key_class="backspace" if is_bs else "char",
                      key_interval_ms=flight if i else None, trusted=True))
        length += -1 if is_bs else 1
        out.append(ev(t + 2, "input_change", page, target=field, value_len=length, trusted=True))
        out.append(ev(t + hold, "key", page, target=field, key_phase="up", key_class="char", key_interval_ms=hold,
                      trusted=True))
        t += flight
    return out, t


# ---------------------------------------------------------------- names, shape, schema compatibility

def test_feature_names_stable_and_described():
    names = feature_names()
    assert len(names) == len(set(names)) == len(F.FEATURES)
    assert names == list(F.FEATURE_NAMES)
    assert sorted(n for g in F.FEATURE_GROUPS.values() for n in g) == sorted(names)
    for n in names:
        assert F.describe(n) and len(F.describe(n)) > 10
    st, f = run([])
    assert list(f) == names and all(isinstance(v, float) for v in f.values())
    assert st.vector() == [f[n] for n in names]


def test_accepts_schema_events_and_dicts_equally():
    evs, _ = typed_field(0, "amount", 4)
    as_models = [Event.model_validate(e) for e in evs]
    assert extract(evs) == extract(as_models)


def test_defensive_garbage_and_out_of_order():
    st = SessionState()
    for e in [{}, {"type": "nonsense"}, {"type": "key"}, {"type": "click", "pointer": {"x": "a"}},
              {"type": "txn_initiate", "amount_inr": "lots"}, ev(500, "page_view"), ev(100, "click"),
              {"type": "input_change", "value_len": None}, None, 42]:
        st.update(e)
    f = st.features()
    assert st.out_of_order == 1
    assert all(isinstance(v, float) and not math.isnan(v) for v in f.values())
    assert f["txn_count"] == 1 and f["clicks"] == 2


# ---------------------------------------------------------------- timing

def test_timing_regular_vs_bursty():
    regular = [ev(i * 100, "click", pointer={"x": i, "y": 0}) for i in range(21)]
    _, f = run(regular)
    assert f["n_events"] == 21 and f["duration_s"] == 2.0
    assert f["iat_cv"] == pytest.approx(0.0)
    assert f["burstiness"] == pytest.approx(-1.0)
    assert f["iat_log_mean"] == pytest.approx(math.log1p(100))
    assert f["longest_pause_ratio"] == pytest.approx(0.05)

    rng = random.Random(0)
    t, bursty = 0, []
    for _ in range(10):
        t += rng.choice([5000, 8000])
        for _ in range(5):
            t += 5
            bursty.append(ev(t, "click"))
    _, g = run(bursty)
    assert g["burstiness"] > 0.3 and g["iat_cv"] > 1.5
    assert g["pause_then_burst_count"] == 9  # the first burst has no pause before it
    assert g["fano_factor"] > 1  # clustered counts per second


def test_fano_factor_poisson_like_and_missing():
    _, f = run([ev(0, "click")])
    assert f["fano_factor"] == MISSING and f["longest_pause_ratio"] == MISSING and f["iat_cv"] == MISSING
    # exactly one event per second -> zero variance
    _, g = run([ev(i * 1000, "click") for i in range(10)])
    assert g["fano_factor"] == pytest.approx(0.0)
    # gap of empty seconds is counted as zero-count windows
    _, h = run([ev(0, "click"), ev(1, "click"), ev(5000, "click"), ev(5001, "click")])
    counts = [2, 0, 0, 0, 0, 2]
    mean = sum(counts) / 6
    var = sum((c - mean) ** 2 for c in counts) / 6
    assert h["fano_factor"] == pytest.approx(var / mean)


def test_pause_then_burst_needs_a_pause():
    evs = [ev(i * 10, "click") for i in range(10)]  # burst with no pause before it
    _, f = run(evs)
    assert f["pause_then_burst_count"] == 0
    evs = [ev(0, "click"), ev(3000, "click"), ev(3010, "click"), ev(3020, "click"), ev(3030, "click")]
    _, f = run(evs)
    assert f["pause_then_burst_count"] == 1


def test_keystroke_timing():
    evs, _ = typed_field(0, "amount", 6, flight=200, hold=80)
    _, f = run(evs)
    assert f["key_flight_mean_ms"] == pytest.approx(200)
    assert f["key_flight_cv"] == pytest.approx(0.0)
    assert f["key_hold_mean_ms"] == pytest.approx(80)
    # irregular human-ish flights
    rng = random.Random(1)
    evs = []
    t = 0
    for i in range(30):
        fl = rng.randint(80, 400)
        t += fl
        evs.append(ev(t, "key", key_phase="down", key_class="char", key_interval_ms=fl if i else None))
    _, g = run(evs)
    assert 0.2 < g["key_flight_cv"] < 1.0
    # missing key_interval_ms is reconstructed from timestamps; long gaps (field changes) are excluded
    evs = [ev(0, "key", key_phase="down", key_class="char"), ev(150, "key", key_phase="down", key_class="char"),
           ev(5150, "key", key_phase="down", key_class="char")]
    _, h = run(evs)
    assert h["key_flight_mean_ms"] == pytest.approx(150)
    _, none = run([ev(0, "click")])
    assert none["key_flight_mean_ms"] == MISSING and none["key_hold_cv"] == MISSING


def test_think_time_before_submit():
    evs, t = typed_field(0, "amount", 3)
    evs += [ev(t + 1200, "click", target="send", pointer={"x": 10, "y": 10}), ev(t + 1210, "form_submit")]
    _, f = run(evs)
    last_edit = max(e["ts_ms"] for e in evs if e["type"] in ("key", "input_change")) - T0
    assert f["think_time_before_submit_ms"] == pytest.approx(t + 1210 - last_edit)
    # Enter key does not count as an edit
    _, g = run([ev(0, "input_change", target="a", value_len=3), ev(700, "key", key_phase="down", key_class="enter"),
                ev(705, "form_submit")])
    assert g["think_time_before_submit_ms"] == 705
    _, h = run([ev(0, "form_submit")])
    assert h["think_time_before_submit_ms"] == MISSING


# ---------------------------------------------------------------- input style

def test_input_style_human_typing():
    a, t = typed_field(0, "payee", 8)
    b, t = typed_field(t + 500, "amount", 4, backspaces=1)
    _, f = run(a + b)
    assert f["keystrokes_per_field"] == pytest.approx(12 / 2)
    assert f["paste_ratio"] == 0 and f["whole_field_fill_ratio"] == 0
    assert f["correction_rate"] == pytest.approx(1 / 13)
    assert f["input_without_keys_ratio"] == 0


def test_input_style_programmatic_fill_and_paste():
    evs = [ev(0, "focus", target="payee"), ev(5, "input_change", target="payee", value_len=10),
           ev(10, "input_change", target="amount", value_len=4),
           ev(20, "paste", target="note", value_len=12), ev(21, "input_change", target="note", value_len=12)]
    _, f = run(evs)
    assert f["keystrokes_per_field"] == 0
    assert f["whole_field_fill_ratio"] == pytest.approx(2 / 3)  # the pasted field is not a "fill"
    assert f["paste_ratio"] == pytest.approx(1 / 3)
    assert f["input_without_keys_ratio"] == 1.0
    assert f["correction_rate"] == MISSING
    _, g = run([ev(0, "click")])
    assert g["keystrokes_per_field"] == MISSING and g["whole_field_fill_ratio"] == MISSING


# ---------------------------------------------------------------- navigation

def test_navigation_browsing_human():
    evs = [ev(0, "page_view", "login"), ev(1000, "api_call", "login", target="/api/login", source="server"),
           ev(1500, "page_view", "balance"), ev(1600, "api_call", "balance", target="/api/balance"),
           ev(4000, "page_view", "transfer"), ev(4800, "click", "transfer", pointer={"x": 5, "y": 5}),
           ev(9000, "api_call", "transfer", target="/api/transfer"),
           ev(9001, "txn_initiate", "transfer", target="transfer", amount_inr=500, payee_id="P1"),
           ev(9500, "page_view", "balance")]
    _, f = run(evs)
    assert f["page_views"] == 4 and f["distinct_pages"] == 3
    assert f["revisit_ratio"] == 0.25
    assert f["page_views_before_txn"] == 3
    assert f["direct_to_txn"] == 0
    assert f["api_calls"] == 3 and f["api_calls_without_page_view"] == 0
    assert f["api_to_ui_ratio"] == pytest.approx(3 / 5)
    assert f["path_entropy"] == pytest.approx(math.log2(3))  # 3 distinct transitions, once each
    assert f["dom_to_action_ms"] == pytest.approx(800)


def test_navigation_raw_http_bot():
    evs = [ev(0, "api_call", "api", target="/api/login"), ev(30, "api_call", "api", target="/api/transfer"),
           ev(31, "txn_initiate", "api", target="transfer", amount_inr=9000, payee_id="MULE1", payee_new=True)]
    _, f = run(evs)
    assert f["page_views"] == 0 and f["path_entropy"] == 0
    assert f["api_calls_without_page_view"] == 2
    assert f["api_to_ui_ratio"] == 2
    assert f["direct_to_txn"] == 1 and f["page_views_before_txn"] == 0
    assert f["revisit_ratio"] == MISSING and f["dom_to_action_ms"] == MISSING


def test_path_entropy_repeated_loop_is_zero():
    evs = [ev(i, "page_view", "transfer") for i in range(5)]
    _, f = run(evs)
    assert f["path_entropy"] == pytest.approx(0.0)


# ---------------------------------------------------------------- pointer

def test_pointer_features():
    curved = [ev(i * 100, "click", pointer={"x": x, "y": y}) for i, (x, y) in
              enumerate([(0, 0), (100, 50), (200, 0), (300, 60)])]
    _, f = run(curved)
    assert f["clicks"] == 4 and f["pointer_moves"] == 3
    assert f["zero_pointer_clicks"] == 1 and f["zero_pointer_click_ratio"] == 0.25
    assert 0 < f["pointer_straightness"] < 1
    straight = [ev(i, "click", pointer={"x": 10 * i + 1, "y": 10 * i + 1}) for i in range(5)]
    _, g = run(straight)
    assert g["pointer_straightness"] == pytest.approx(1.0)
    script = [ev(i, "click", pointer={"x": 0, "y": 0}, trusted=False) for i in range(3)] + [ev(9, "click")]
    _, h = run(script)
    assert h["zero_pointer_clicks"] == 4 and h["zero_pointer_click_ratio"] == 1
    assert h["pointer_moves"] == 0 and h["pointer_straightness"] == MISSING
    assert h["untrusted_event_ratio"] == 1.0


# ---------------------------------------------------------------- client consistency

CHROME_MAC = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/124.0.0.0 Safari/537.36")
HINTS_MAC = {"brands": ["Chromium;124", "Google Chrome;124"], "mobile": False, "platform": "macOS"}


def test_client_consistent_browser():
    evs = [ev(0, "page_view", "login", user_agent=CHROME_MAC, client_hints=HINTS_MAC, webdriver_flag=False,
              headless_hints={"plugins": 5, "languages": 2, "has_chrome_obj": True, "outer_zero": False},
              viewport={"w": 1280, "h": 720, "screen_w": 1440, "screen_h": 900}),
           ev(10, "api_call", "login", source="server", user_agent=CHROME_MAC,
              client_hints={"sec-ch-ua": '"Chromium";v="124"', "sec-ch-ua-mobile": "?0",
                            "sec-ch-ua-platform": '"macOS"'})]
    _, f = run(evs)
    for k in ("webdriver_flag", "headless_hints", "ua_hints_mismatch", "ua_client_server_mismatch",
              "script_user_agent", "viewport_anomaly"):
        assert f[k] == 0, k
    assert f["distinct_user_agents"] == 1


def test_client_automation_signals():
    headless_ua = CHROME_MAC.replace("Chrome/", "HeadlessChrome/")
    evs = [ev(0, "page_view", "login", user_agent=headless_ua, webdriver_flag=True,
              client_hints={"brands": ["Chromium;124"], "mobile": False, "platform": "Linux"},
              headless_hints={"plugins": 0, "languages": 0, "has_chrome_obj": False, "outer_zero": True},
              viewport={"w": 0, "h": 0, "screen_w": 0, "screen_h": 0}),
           ev(5, "api_call", "login", source="server", user_agent="python-requests/2.32")]
    _, f = run(evs)
    assert f["webdriver_flag"] == 1
    assert f["headless_hints"] == 5
    assert f["ua_hints_mismatch"] == 1  # macOS UA, Linux client hint
    assert f["ua_client_server_mismatch"] == 1 and f["script_user_agent"] == 1
    assert f["viewport_anomaly"] == 1 and f["distinct_user_agents"] == 2


@pytest.mark.parametrize("ua,hints,expected", [
    (CHROME_MAC, HINTS_MAC, False),
    (CHROME_MAC, {"brands": ["Chromium;124"], "mobile": True, "platform": "macOS"}, True),
    ("Mozilla/5.0 (X11; Linux x86_64; rv:126.0) Gecko/20100101 Firefox/126.0", HINTS_MAC, True),
    (CHROME_MAC, {"brands": ["Foo;1"], "mobile": False}, True),
    (CHROME_MAC, None, False),
    (None, HINTS_MAC, False),
])
def test_ua_hints_mismatch(ua, hints, expected):
    assert F.ua_hints_mismatch(ua, hints) is expected


# ---------------------------------------------------------------- transaction semantics

def test_transaction_semantics_and_history():
    hist = AccountHistory.from_transactions([500, 800, 1200, 650], payees=["P1"], mccs=["5411"])
    evs = [ev(0, "page_view", "login"),
           ev(2000, "txn_initiate", target="transfer", amount_inr=700, payee_id="P1", payee_new=False, txn_id="t1"),
           ev(2600, "txn_confirm", target="transfer", amount_inr=700, payee_id="P1", txn_id="t1"),
           ev(5000, "txn_initiate", target="merchant", amount_inr=49000, payee_id="MER002", mcc="5732",
              payee_new=False, txn_id="t2"),
           ev(7000, "txn_initiate", target="transfer", amount_inr=100, payee_id="MULE", payee_new=True)]
    _, f = run(evs, history=hist)
    assert f["txn_count"] == 3 and f["distinct_payees"] == 3 and f["new_payee_txns"] == 1
    assert f["txn_amount_max_log"] == pytest.approx(math.log1p(49000))
    assert f["time_to_first_txn_s"] == 2.0 and f["confirm_lag_ms"] == 600
    assert f["has_history"] == 1 and f["amount_z_max"] > 5 and f["novel_mcc_txns"] == 1
    _, g = run(evs)  # no history: placeholders
    assert g["has_history"] == 0 and g["amount_z_max"] == 0 and g["novel_mcc_txns"] == 0
    _, h = run([ev(0, "click")])
    assert h["txn_count"] == 0 and h["time_to_first_txn_s"] == MISSING and h["confirm_lag_ms"] == MISSING
    assert h["page_views_before_txn"] == MISSING and h["direct_to_txn"] == MISSING


# ---------------------------------------------------------------- mandate and agent

def registry():
    reg = AgentRegistry()
    reg.register("shop-1", AGENT.verify_key, "SyntheticShopCo", "browser-use", approve_operator=True)
    return reg


def mandate(**kw):
    args = dict(signing_key=ISSUER, agent_id="shop-1", account_id="ACC0001",
                scopes={"max_amount_inr": 2000, "allow_new_payee": False}, expires_ms=T0 + 60_000,
                issued_ms=T0, mandate_id="m1", agent_key=AGENT.verify_key)
    args.update(kw)
    return issue_mandate(**args)


def agent_session(tok, amount=1000, payee_new=False):
    return [ev(0, "api_call", "api", target="/api/transfer", agent_id="shop-1", source="server"),
            ev(1, "mandate_present", "api", mandate=tok, agent_id="shop-1", source="server"),
            ev(2, "txn_initiate", "api", target="transfer", amount_inr=amount, payee_id="P1", payee_new=payee_new,
               mandate=tok, agent_id="shop-1", account_id="ACC0001")]


def test_mandate_valid_in_scope():
    st, f = run(agent_session(mandate()), mandate_key=ISSUER.verify_key, registry=registry())
    assert f["mandate_present"] == 1 and f["mandate_valid"] == 1 and f["mandate_scope_violations"] == 0
    assert f["agent_declared"] == 1 and f["agent_provenance_issues"] == 0 and f["agent_reputation"] == 0.5
    assert st.reason_codes() == []


def test_mandate_scope_violations_counted():
    st, f = run(agent_session(mandate(), amount=5000, payee_new=True), mandate_key=ISSUER.verify_key,
                registry=registry())
    assert f["mandate_valid"] == 1 and f["mandate_scope_violations"] == 2
    assert st.reason_codes() == ["SCOPE_AMOUNT_EXCEEDED", "SCOPE_NEW_PAYEE_NOT_ALLOWED"]


def test_mandate_forged_expired_missing_and_wrong_key():
    other = SigningKey(bytes(range(7, 39)))
    st, f = run(agent_session(mandate(signing_key=other)), mandate_key=ISSUER.verify_key, registry=registry())
    assert f["mandate_present"] == 1 and f["mandate_valid"] == 0
    assert st.reason_codes() == ["MANDATE_BAD_SIGNATURE"]

    st, f = run(agent_session(mandate(expires_ms=T0 + 1)), mandate_key=ISSUER.verify_key)
    assert f["mandate_valid"] == 0 and st.reason_codes() == ["MANDATE_EXPIRED"]
    assert f["agent_provenance_issues"] == MISSING  # no registry configured

    no_mandate = [e for e in agent_session(None) if e["type"] != "mandate_present"]
    st, f = run(no_mandate, mandate_key=ISSUER.verify_key, registry=registry())
    assert f["mandate_present"] == 0 and st.reason_codes() == ["MANDATE_MISSING"]

    st, f = run(agent_session(mandate()))  # no issuer key configured
    assert f["mandate_valid"] == 0 and st.reason_codes() == ["MANDATE_UNVERIFIABLE"]

    impostor = SigningKey(bytes(range(9, 41)))
    st, f = run(agent_session(mandate(agent_key=impostor.verify_key)), mandate_key=ISSUER.verify_key,
                registry=registry())
    assert f["agent_provenance_issues"] == 1 and st.reason_codes() == ["AGENT_KEY_MISMATCH"]


def test_human_session_has_no_mandate_codes():
    evs, _ = typed_field(0, "amount", 3)
    evs.append(ev(5000, "txn_initiate", target="transfer", amount_inr=300, payee_id="P1"))
    st, f = run(evs, mandate_key=ISSUER.verify_key, registry=registry())
    assert f["mandate_present"] == 0 and f["agent_declared"] == 0 and f["agent_reputation"] == MISSING
    assert st.reason_codes() == []


def test_mandate_frequency_counts_session_txns():
    tok = mandate(scopes={"max_txn_count": 1})
    evs = agent_session(tok) + [ev(10, "txn_initiate", "api", target="transfer", amount_inr=10, payee_id="P1",
                                   mandate=tok, agent_id="shop-1")]
    st, f = run(evs, mandate_key=ISSUER.verify_key)
    assert f["mandate_scope_violations"] == 1 and st.reason_codes() == ["SCOPE_FREQUENCY_EXCEEDED"]


# ---------------------------------------------------------------- speed

def _mixed_session(n):
    rng = random.Random(42)
    tok = mandate()
    t, out = 0, []
    kinds = ["key", "key", "key", "input_change", "click", "page_view", "api_call", "focus", "scroll",
             "txn_initiate", "mandate_present"]
    for i in range(n):
        t += rng.randint(1, 400)
        k = rng.choice(kinds)
        if k == "key":
            out.append(ev(t, "key", target="amount", key_phase=rng.choice(["down", "up"]), key_class="char",
                          key_interval_ms=rng.randint(50, 300), trusted=True))
        elif k == "input_change":
            out.append(ev(t, "input_change", target=rng.choice(["amount", "payee"]), value_len=rng.randint(0, 9)))
        elif k == "click":
            out.append(ev(t, "click", pointer={"x": rng.random() * 800, "y": rng.random() * 600}, trusted=True))
        elif k == "page_view":
            out.append(ev(t, "page_view", rng.choice(["balance", "transfer", "pay"]), user_agent=CHROME_MAC,
                          client_hints=HINTS_MAC, webdriver_flag=False, headless_hints={"plugins": 5},
                          viewport={"w": 1280, "h": 720, "screen_w": 1440, "screen_h": 900}))
        elif k == "api_call":
            out.append(ev(t, "api_call", target="/api/balance", source="server", user_agent=CHROME_MAC))
        elif k == "txn_initiate":
            out.append(ev(t, "txn_initiate", target="transfer", amount_inr=rng.randint(1, 5000), payee_id="P1",
                          payee_new=False, mandate=tok, agent_id="shop-1", txn_id=f"t{i}"))
        elif k == "mandate_present":
            out.append(ev(t, "mandate_present", mandate=tok, agent_id="shop-1", source="server"))
        else:
            out.append(ev(t, k, target="amount"))
    return out


def test_update_speed_well_under_budget():
    events = [Event.model_validate(e) for e in _mixed_session(5000)]
    st = SessionState(mandate_key=ISSUER.verify_key, registry=registry())
    st.update(events[0])  # warm up
    start = time.perf_counter()
    for e in events[1:]:
        st.update(e)
    per_event_ms = (time.perf_counter() - start) * 1000 / (len(events) - 1)
    assert per_event_ms < 0.05, per_event_ms  # budget is 0.1 ms; require half of it
    start = time.perf_counter()
    for _ in range(100):
        st.features()
    assert (time.perf_counter() - start) * 10 < 1.0  # features() < 1 ms each


# ---------------------------------------------------------------- end to end with the mock bank's own log

def test_features_from_mockbank_log(tmp_path):
    from fastapi.testclient import TestClient

    from kya.schema import read_sessions
    from mockbank.app import create_app

    log = tmp_path / "live.jsonl"
    c = TestClient(create_app(log_path=log))
    h = {"X-Session-Id": "agent-sess", "X-Agent-Id": "shop-1", "User-Agent": "python-requests/2.32"}
    tok = mandate(expires_ms=T0 + 10**12, scopes={"max_amount_inr": 2000, "allow_new_payee": False})
    assert c.post("/api/login", json={"account_id": "ACC0001", "password": "demo"}, headers=h).status_code == 200
    assert c.post("/api/payee", json={"payee_id": "MULE9"}, headers=h).status_code == 200
    r = c.post("/api/transfer", json={"payee_id": "MULE9", "amount_inr": 4999, "mandate": tok}, headers=h)
    assert r.status_code == 200
    assert c.post("/api/confirm", json={"txn_id": r.json()["txn_id"]}, headers=h).status_code == 200

    sess = read_sessions(str(log))["agent-sess"]
    st = SessionState(mandate_key=ISSUER.verify_key, registry=registry())
    for e in sess.events:
        st.update(e)
    f = st.features()
    assert f["page_views"] == 0 and f["api_calls"] == 4 and f["api_calls_without_page_view"] == 4
    assert f["script_user_agent"] == 1 and f["agent_declared"] == 1
    assert f["txn_count"] == 1 and f["new_payee_txns"] == 1 and f["confirm_lag_ms"] >= 0
    assert f["mandate_present"] == 1 and f["mandate_valid"] == 1 and f["mandate_scope_violations"] == 2
    assert st.reason_codes() == ["SCOPE_AMOUNT_EXCEEDED", "SCOPE_NEW_PAYEE_NOT_ALLOWED"]
