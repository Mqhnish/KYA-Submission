/*
 * KYA session recorder. Drop into any mock-bank page:
 *
 *   <script>window.KYA_RECORDER = { endpoint: "/events" };</script>   // optional config
 *   <script src="/static/recorder.js"></script>
 *
 * Records page views, clicks, keystrokes (key class only, never the key), pointer moves, scrolls and form
 * submits as the KYA event format (see README.md). Pages log their own transactions and API calls with
 * KYARecorder.log("transaction", {...}).
 *
 * Events are sent in batches to `endpoint` with navigator.sendBeacon. Every event is also kept in
 * sessionStorage, so a session can be saved with KYARecorder.download() when there is no server.
 *
 * Privacy: no typed text, no field values, no element text. Elements are named by id or name attribute only.
 */
(function () {
  "use strict";
  if (window.KYARecorder) return; // loaded twice

  var cfg = window.KYA_RECORDER || {};
  var ENDPOINT = cfg.endpoint === undefined ? "/events" : cfg.endpoint; // null or "" disables sending
  var FLUSH_EVERY = cfg.flushEvery || 25; // events
  var FLUSH_MS = cfg.flushMs || 2000;
  var MOVE_MS = cfg.pointerMoveMs || 50; // sample pointer moves at most this often
  var SCROLL_MS = cfg.scrollMs || 100;
  var STORE_KEY = "kya_events";
  var SID_KEY = "kya_session_id";
  var SRC_KEY = "kya_source";

  function store(k, v) {
    try {
      if (v === undefined) return sessionStorage.getItem(k);
      sessionStorage.setItem(k, v);
    } catch (e) {
      return null;
    }
  }

  function newId() {
    if (window.crypto && crypto.randomUUID) return crypto.randomUUID();
    return "s-" + Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 10);
  }

  // One session per browser tab, kept across page loads.
  var sessionId = store(SID_KEY);
  if (!sessionId) {
    sessionId = cfg.sessionId || newId();
    store(SID_KEY, sessionId);
  }

  // Pseudonymous participant/task codes from the URL (?participant=P07&task=T1), kept for the session.
  var source = {};
  try {
    source = JSON.parse(store(SRC_KEY) || "{}");
  } catch (e) {
    source = {};
  }
  var params = new URLSearchParams(location.search);
  ["participant", "task"].forEach(function (k) {
    var v = params.get(k);
    if (v && /^[A-Za-z0-9_-]{1,16}$/.test(v)) source[k] = v;
  });
  store(SRC_KEY, JSON.stringify(source));

  function client() {
    var coarse = window.matchMedia && matchMedia("(pointer: coarse)").matches;
    var fine = window.matchMedia && matchMedia("(pointer: fine)").matches;
    return {
      user_agent: navigator.userAgent,
      platform: navigator.platform || "",
      language: navigator.language || "",
      tz_offset_min: new Date().getTimezoneOffset(),
      screen_w: screen.width,
      screen_h: screen.height,
      viewport_w: window.innerWidth,
      viewport_h: window.innerHeight,
      device_pixel_ratio: window.devicePixelRatio || 1,
      pointer: fine ? "fine" : coarse ? "coarse" : "none",
      touch_points: navigator.maxTouchPoints || 0,
      webdriver: navigator.webdriver === true,
      hardware_concurrency: navigator.hardwareConcurrency || 0,
    };
  }
  // Client attributes ride on page_view and client_change events only, to keep sessions small.
  // Loaders forward-fill them onto every later event of the session (see README.md).
  var clientInfo = client();
  var resizeTimer = null;
  window.addEventListener("resize", function () {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(function () {
      clientInfo = client();
      log("client_change", { client: clientInfo });
    }, 300);
  });

  var seq = Number(store("kya_seq") || 0);
  var buffer = []; // not yet sent to the endpoint
  var saved = store(STORE_KEY) || ""; // all events of the session, JSONL
  var unsaved = []; // not yet written to sessionStorage
  var muted = false;

  function persist() {
    if (!unsaved.length) return;
    saved += unsaved.join("\n") + "\n";
    unsaved = [];
    store(STORE_KEY, saved);
    store("kya_seq", String(seq));
  }

  function now() {
    // Epoch ms from the monotonic clock, so steps in the wall clock don't reorder events.
    return Math.round(performance.timeOrigin + performance.now());
  }

  function elementName(el) {
    for (var i = 0; el && i < 4; i++, el = el.parentElement) {
      var n = el.id || el.getAttribute("name") || el.getAttribute("data-kya");
      if (n) return n;
    }
    return null;
  }

  function log(type, fields) {
    if (muted) return null;
    var ev = {
      session_id: sessionId,
      seq: seq++,
      ts: now(),
      type: type,
      page: location.pathname,
    };
    for (var k in fields) if (Object.prototype.hasOwnProperty.call(fields, k)) ev[k] = fields[k];
    unsaved.push(JSON.stringify(ev));
    buffer.push(ev);
    if (buffer.length >= FLUSH_EVERY) flush();
    if (typeof cfg.onEvent === "function") cfg.onEvent(ev);
    return ev;
  }

  function flush() {
    persist();
    if (!buffer.length || !ENDPOINT) {
      buffer = [];
      return;
    }
    var body = JSON.stringify({ session_id: sessionId, events: buffer });
    buffer = [];
    var sent = false;
    try {
      sent = navigator.sendBeacon(ENDPOINT, new Blob([body], { type: "application/json" }));
    } catch (e) {
      sent = false;
    }
    if (!sent && window.fetch) {
      fetch(ENDPOINT, { method: "POST", body: body, headers: { "Content-Type": "application/json" }, keepalive: true }).catch(
        function () {} // events stay in sessionStorage
      );
    }
  }
  setInterval(flush, FLUSH_MS);

  function keyClass(e) {
    var k = e.key || "";
    if (k === "Backspace" || k === "Delete") return "delete";
    if (k === "Enter") return "enter";
    if (k === "Tab") return "tab";
    if (k === " ") return "space";
    if (/^Arrow/.test(k) || k === "Home" || k === "End" || k === "PageUp" || k === "PageDown") return "nav";
    if (k === "Shift" || k === "Control" || k === "Alt" || k === "Meta" || k === "CapsLock") return "modifier";
    if (k.length === 1) return /[0-9]/.test(k) ? "digit" : "char";
    return "other";
  }

  // --- listeners (capture phase, passive) ---
  var opts = { capture: true, passive: true };

  ["keydown", "keyup"].forEach(function (name) {
    document.addEventListener(
      name,
      function (e) {
        log("keystroke", {
          phase: name === "keydown" ? "down" : "up",
          key_class: keyClass(e),
          repeat: !!e.repeat,
          field: elementName(e.target),
          trusted: e.isTrusted,
        });
      },
      opts
    );
  });

  document.addEventListener(
    "click",
    function (e) {
      log("click", {
        target: elementName(e.target),
        tag: e.target && e.target.tagName ? e.target.tagName.toLowerCase() : null,
        x: Math.round(e.clientX),
        y: Math.round(e.clientY),
        button: e.button,
        detail: e.detail, // 0 for synthetic clicks (element.click()) and keyboard activation
        trusted: e.isTrusted,
      });
    },
    opts
  );

  var lastMove = 0;
  document.addEventListener(
    "pointermove",
    function (e) {
      var t = now();
      if (t - lastMove < MOVE_MS) return;
      lastMove = t;
      log("pointer_move", { x: Math.round(e.clientX), y: Math.round(e.clientY), pointer_type: e.pointerType, trusted: e.isTrusted });
    },
    opts
  );

  var lastScroll = 0;
  window.addEventListener(
    "scroll",
    function () {
      var t = now();
      if (t - lastScroll < SCROLL_MS) return;
      lastScroll = t;
      log("scroll", { scroll_y: Math.round(window.scrollY) });
    },
    opts
  );

  document.addEventListener(
    "submit",
    function (e) {
      log("form_submit", { form: elementName(e.target), trusted: e.isTrusted });
      flush();
    },
    true
  );

  window.addEventListener("pagehide", flush);
  document.addEventListener("visibilitychange", function () {
    log("visibility", { state: document.visibilityState });
    if (document.visibilityState === "hidden") flush();
  });

  var ref = null;
  try {
    ref = document.referrer ? new URL(document.referrer).pathname : null;
  } catch (e) {}
  log("page_view", { referrer_page: ref, source: source, client: clientInfo });

  // --- public API ---
  window.KYARecorder = {
    sessionId: sessionId,
    log: log,
    flush: flush,
    events: function () {
      persist();
      return saved.split("\n").filter(Boolean).map(JSON.parse);
    },
    download: function (name) {
      persist();
      var blob = new Blob([saved], { type: "application/x-ndjson" });
      var a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = name || "session-" + sessionId + ".jsonl";
      document.body.appendChild(a);
      muted = true; // don't record our own synthetic click
      a.click();
      muted = false;
      a.remove();
    },
    // Start a fresh session in this tab (e.g. between volunteers).
    reset: function () {
      flush();
      muted = true; // stop recording until the page reloads
      [STORE_KEY, SID_KEY, SRC_KEY, "kya_seq"].forEach(function (k) {
        try {
          sessionStorage.removeItem(k);
        } catch (e) {}
      });
    },
  };
})();
