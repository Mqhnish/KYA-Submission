/* KYA event logger. Emits events in the kya/schema.py format and POSTs them to /events.
 *
 * Privacy: never records typed text, key identities, field values or page content. Only event types, element ids,
 * timings, lengths, coarse key classes, pointer coordinates and client attributes.
 *
 * Events are buffered in sessionStorage until the account id is known (after login), then stamped with it and
 * flushed every 1.5 s, when 25 events are queued, and on pagehide (sendBeacon).
 *
 * Delivery is at least once. Each event gets a per-session seq and an event_id (session id, seq, page-load tag). An event stays in
 * the buffer until the bank's POST /events reply acknowledges its event_id (or refuses it); a failed or unanswered
 * post is resent on the next flush, and the bank logs a resent event_id only once. One post is in flight at a time.
 * The pagehide beacon gets no reply, so its events stay buffered and the next page resends them.
 */
(function () {
  "use strict";
  var SS = window.sessionStorage;
  var PAGE = (document.body && document.body.dataset.page) || location.pathname.replace(/^\/+/, "") || "login";
  var lastKeyDown = null;
  var lastScroll = 0;
  // New on every page load. A duplicated tab copies sessionStorage, so it has the same session id and seq; without
  // this its events would repeat the first tab's event_ids and the bank would drop them as resends.
  var LOAD = Math.random().toString(36).slice(2, 10);

  function sid() {
    var s = SS.getItem("kya_sid");
    if (!s) {
      s = window.crypto && crypto.randomUUID ? crypto.randomUUID()
        : "s-" + Date.now() + "-" + Math.random().toString(36).slice(2);
      SS.setItem("kya_sid", s);
    }
    return s;
  }
  function account() { return SS.getItem("kya_acc"); }
  function nextSeq() { var n = Number(SS.getItem("kya_seq") || "0"); SS.setItem("kya_seq", String(n + 1)); return n; }
  function loadBuf() { try { return JSON.parse(SS.getItem("kya_buf") || "[]"); } catch (e) { return []; } }
  function saveBuf(b) { SS.setItem("kya_buf", JSON.stringify(b)); }

  function targetOf(el) {
    if (!el || el === document || el === window) return "window";
    var t = el.id || el.name || (el.dataset && el.dataset.kya) || (el.tagName ? el.tagName.toLowerCase() : null);
    return t ? String(t).slice(0, 128) : null;
  }

  function emit(type, fields) {
    var s = sid(), q = nextSeq();
    var ev = { session_id: s, ts_ms: Date.now(), type: type, page: PAGE, target: null, source: "client",
               seq: q, event_id: s + "-c" + q + "-" + LOAD };
    for (var k in fields) { if (fields[k] !== undefined && fields[k] !== null) ev[k] = fields[k]; }
    var b = loadBuf(); b.push(ev); saveBuf(b);
    if (b.length >= 25) flush();
  }

  var MAX_BATCH = 100;  // keeps a keepalive post under the browser's 64 KB limit
  var inflight = null;

  // The oldest buffered events, stamped with the account id; they stay in the buffer until acknowledged.
  function batch() {
    var acc = account();
    if (!acc) return null;
    var b = loadBuf();
    if (!b.length) return null;
    return b.slice(0, MAX_BATCH).map(function (e) {
      var c = {}; for (var k in e) c[k] = e[k];
      c.account_id = acc;
      return c;
    });
  }

  function drop(ids) {
    var gone = {};
    ids.forEach(function (i) { if (i) gone[i] = true; });
    saveBuf(loadBuf().filter(function (e) { return !gone[e.event_id]; }));
  }

  function flush() {
    if (inflight) return inflight;
    var evs = batch();
    if (!evs) return Promise.resolve();
    inflight = fetch("/events", { method: "POST", headers: { "Content-Type": "application/json" },
                                  body: JSON.stringify(evs), keepalive: true })
      .then(function (r) {
        if (r.ok) {
          return r.json().then(function (ack) {
            var refused = ack.rejected || [];
            if (refused.length) console.warn("KYA: /events refused", refused.length, "events:", refused[0].reason);
            drop((ack.acked || []).concat(refused.map(function (x) { return x.event_id; })));
          });
        }
        if (r.status >= 400 && r.status < 500 && r.status !== 408 && r.status !== 429) {
          console.warn("KYA: /events rejected the batch", r.status);  // permanent: resending would not help
          drop(evs.map(function (e) { return e.event_id; }));
        }
        // 408, 429 and 5xx: keep the events and resend on the next flush
      })
      .catch(function () { /* network error or unreadable reply: keep the events and resend */ })
      .then(function () { inflight = null; });
    return inflight;
  }

  // Flush until the buffer is empty or a round makes no progress (at most 10 rounds), e.g. before logout.
  function drain(rounds) {
    rounds = rounds === undefined ? 10 : rounds;
    var before = loadBuf().length;
    if (!before || !rounds || !account()) return Promise.resolve();
    return flush().then(function () { return loadBuf().length < before ? drain(rounds - 1) : undefined; });
  }

  function beacon() {
    var evs = batch();
    if (!evs || !navigator.sendBeacon) return;
    navigator.sendBeacon("/events", new Blob([JSON.stringify(evs)], { type: "application/json" }));
  }

  function keyClass(k) {
    if (k === "Backspace" || k === "Delete") return "backspace";
    if (k === "Enter") return "enter";
    if (k === "Tab") return "tab";
    if (/^(Arrow|Home|End|Page)/.test(k)) return "nav";
    if (k && k.length === 1) return "char";
    return "other";
  }

  function clientHints() {
    var d = navigator.userAgentData;
    if (!d) return null;
    return { brands: (d.brands || []).map(function (b) { return b.brand + ";" + b.version; }),
             mobile: !!d.mobile, platform: d.platform || "" };
  }

  function headlessHints() {
    return {
      plugins: navigator.plugins ? navigator.plugins.length : -1,
      languages: navigator.languages ? navigator.languages.length : -1,
      has_chrome_obj: !!window.chrome,
      outer_zero: window.outerWidth === 0 && window.outerHeight === 0,
      hardware_concurrency: navigator.hardwareConcurrency || -1,
      notification_perm: window.Notification ? Notification.permission : "na"
    };
  }

  // Pseudonymous participant and task codes for consented recordings, attached to every page_view as meta. The
  // recording bank supplies these at login. The optional ?participant=P07 and &task=T2 also set them for a tab.
  var participantPattern = /^P\d{2,3}$/;
  var taskPattern = /^T\d{1,2}$/;
  function readTags() {
    try { return JSON.parse(SS.getItem("kya_src") || "{}") || {}; } catch (e) { return {}; }
  }
  function publicTags(tags) {
    return tags.participant ? { participant: tags.participant, task: tags.task } : null;
  }
  function sourceTags() {
    var tags = readTags();
    var p = null, t = null;
    try {
      var q = new URLSearchParams(location.search || "");
      p = q.get("participant"); t = q.get("task");
    } catch (e) { /* no URL parameters available */ }
    var okP = !!(p && participantPattern.test(p)), okT = !!(t && taskPattern.test(t));
    var before = JSON.stringify(tags);
    if (okP && (p !== tags.participant || tags.by === "account")) {
      tags = { participant: p, task: okT ? t : "T1", by: "link" };
    }
    else if (okT) tags.task = t;
    else if (tags.participant && !tags.task) tags.task = "T1";
    // New codes in a reused tab (the next person, or a task redo): drop the not-yet-sent login-page events tagged
    // with the old codes and start a new session id, so no session mixes two people or two tasks. Only before
    // login, while no account is known; a logged-in session keeps its id.
    if (JSON.stringify(tags) !== before && before !== "{}" && !account()) {
      SS.removeItem("kya_buf"); SS.removeItem("kya_sid");
    }
    if (tags.participant || tags.task) SS.setItem("kya_src", JSON.stringify(tags));
    return publicTags(tags);
  }
  function setTags(tags) {
    if (!tags || typeof tags.participant !== "string" || typeof tags.task !== "string" ||
        !participantPattern.test(tags.participant) || !taskPattern.test(tags.task)) return;
    var source = { participant: tags.participant, task: tags.task };
    var previous = readTags();
    // Keep the link lock if the server just supplied the task number for that linked account.
    var linked = previous.participant && previous.by !== "account" &&
      Number(previous.participant.slice(1)) === Number(source.participant.slice(1));
    SS.setItem("kya_src", JSON.stringify({ participant: source.participant, task: source.task,
                                          by: linked ? "link" : "account" }));
    // The login page view was buffered before the server assigned the task. Keep its metadata consistent.
    var events = loadBuf();
    events.forEach(function (event) { if (event.type === "page_view") event.meta = source; });
    saveBuf(events);
  }
  // Only codes from a participant link carry over to the next login in this tab.
  function nextTask() {
    var tags = readTags();
    if (!tags.participant || tags.by === "account") { SS.removeItem("kya_src"); return; }
    var n = parseInt(String(tags.task || "T1").slice(1), 10) || 1;
    SS.setItem("kya_src", JSON.stringify({ participant: tags.participant, task: "T" + Math.min(n + 1, 99), by: "link" }));
  }

  function endSession() {
    ["kya_acc", "kya_sid", "kya_buf", "kya_seq"].forEach(function (k) { SS.removeItem(k); });
    nextTask();
  }

  // In a recording tab, the login page always starts a new session. If an earlier login never ended here (Back
  // instead of Log out, a bank restart, a duplicated tab), send what it buffered, then drop its account and session
  // id and reset the recording tags, so two people or two tasks never share a session. Tabs without a participant
  // code (agents, the demo) are unchanged.
  if (PAGE === "login" && account() && readTags().participant) {
    flush();
    endSession();
  }

  // Opt-in per-key timing (the bank serves data-key-timing="1" under KYA_KEY_TIMING=1). Pairs each keyup with its own
  // keydown, which key_interval_ms does not when presses overlap. The key code is used in memory for the pairing and
  // is never buffered or sent; only totals per field leave the page, on its blur or the form's submit.
  var KEY_TIMING = !!(document.body && document.body.dataset.keyTiming === "1");
  var MODIFIER = /^(Shift|Control|Alt|Meta|CapsLock|Fn)/;
  var held = {}, presses = 0, holdTotal = 0, overlaps = 0;
  function eventTime(e) { return typeof e.timeStamp === "number" ? e.timeStamp : Date.now(); }
  function pressed(e) {
    if (!KEY_TIMING || e.repeat || !e.code || MODIFIER.test(e.code) || held[e.code]) return;
    held[e.code] = { at: eventTime(e), overlap: Object.keys(held).length > 0 };
  }
  function released(e) {
    var k = KEY_TIMING && held[e.code];
    if (!k) return;
    delete held[e.code];
    presses += 1; holdTotal += Math.max(0, eventTime(e) - k.at); overlaps += k.overlap ? 1 : 0;
  }
  function forgetHeld() { held = {}; }
  function takeKeyTiming() {
    var out = presses ? { presses: presses, hold_mean_ms: Math.round(holdTotal / presses), overlaps: overlaps } : null;
    forgetHeld(); presses = holdTotal = overlaps = 0;
    return out;
  }

  // ---- listeners ----
  emit("page_view", {
    meta: sourceTags(),
    user_agent: navigator.userAgent.slice(0, 512),
    client_hints: clientHints(),
    webdriver_flag: !!navigator.webdriver,
    headless_hints: headlessHints(),
    viewport: { w: window.innerWidth, h: window.innerHeight, screen_w: screen.width, screen_h: screen.height }
  });

  document.addEventListener("click", function (e) {
    emit("click", { target: targetOf(e.target), pointer: { x: e.clientX, y: e.clientY }, trusted: e.isTrusted });
  }, true);

  document.addEventListener("keydown", function (e) {
    var now = Date.now();
    emit("key", { target: targetOf(e.target), key_phase: "down", key_class: keyClass(e.key),
                  key_interval_ms: lastKeyDown === null ? null : now - lastKeyDown, trusted: e.isTrusted });
    lastKeyDown = now;
    pressed(e);
  }, true);

  document.addEventListener("keyup", function (e) {
    emit("key", { target: targetOf(e.target), key_phase: "up", key_class: keyClass(e.key),
                  key_interval_ms: lastKeyDown === null ? null : Date.now() - lastKeyDown, trusted: e.isTrusted });
    released(e);
  }, true);

  document.addEventListener("input", function (e) {
    var v = e.target && typeof e.target.value === "string" ? e.target.value.length : null;
    emit("input_change", { target: targetOf(e.target), value_len: v, trusted: e.isTrusted });
  }, true);

  document.addEventListener("paste", function (e) {
    var t = e.clipboardData ? e.clipboardData.getData("text") : "";
    emit("paste", { target: targetOf(e.target), value_len: t.length, trusted: e.isTrusted });
  }, true);

  document.addEventListener("focusin", function (e) { emit("focus", { target: targetOf(e.target) }); });
  document.addEventListener("focusout", function (e) { emit("blur", { target: targetOf(e.target), key_timing: takeKeyTiming() }); });
  window.addEventListener("blur", forgetHeld);

  window.addEventListener("scroll", function (e) {
    var now = Date.now();
    if (now - lastScroll < 250) return;
    lastScroll = now;
    emit("scroll", { target: "window", trusted: e.isTrusted });
  }, { passive: true });

  document.addEventListener("submit", function (e) {
    emit("form_submit", { target: targetOf(e.target), trusted: e.isTrusted, key_timing: takeKeyTiming() });
  }, true);

  window.addEventListener("pagehide", beacon);
  setInterval(flush, 1500);

  window.KYA = {
    sid: sid,
    page: PAGE,
    flush: flush,
    drain: drain,
    pending: function () { return loadBuf().length; },
    emit: emit,
    setAccount: function (acc) { SS.setItem("kya_acc", acc); },
    setTags: setTags,
    tags: function () { return publicTags(readTags()); },
    endSession: endSession
  };
})();
