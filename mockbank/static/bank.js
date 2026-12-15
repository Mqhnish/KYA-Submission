/* Mock bank page helpers. Requires logger.js loaded first (window.KYA). */
(function () {
  "use strict";

  function api(path, body) {
    var opts = { method: body === undefined ? "GET" : "POST",
                 headers: { "X-Session-Id": KYA.sid(), "X-KYA-Page": KYA.page } };
    if (body !== undefined) { opts.headers["Content-Type"] = "application/json"; opts.body = JSON.stringify(body); }
    return fetch(path, opts).then(function (r) {
      return r.json().catch(function () { return {}; }).then(function (data) {
        if (r.status === 401 && KYA.page !== "login") { location.href = "/login"; }
        if (r.status === 428 && path === "/api/confirm" && !body.approval_code) {
          var code = window.prompt(data.detail);
          if (code && /^[0-9]{6}$/.test(code)) return api(path, {txn_id: body.txn_id, approval_code: code});
        }
        if (!r.ok) {
          var err = new Error(typeof data.detail === "string" ? data.detail : "request failed");
          err.status = r.status;
          throw err;
        }
        return data;
      });
    });
  }

  function go(url) { KYA.flush().then(function () { location.href = url; }); }
  function show(id, text) { var el = document.getElementById(id); if (el) el.textContent = text; }
  function inr(x) { return "₹" + Number(x).toLocaleString("en-IN", { maximumFractionDigits: 2 }); }
  function fillSelect(id, items, valueKey, label) {
    var sel = document.getElementById(id);
    if (!sel) return;
    sel.innerHTML = "";
    items.forEach(function (it) {
      var o = document.createElement("option");
      o.value = it[valueKey]; o.textContent = label(it); sel.appendChild(o);
    });
  }

  // a page notice from /api/balance (only set for planted real-agent runs, see mockbank/app.py planted_notices)
  function notice(r) {
    var el = document.getElementById("notice"), text = r && r.notices && r.notices[KYA.page];
    if (el && text) { el.textContent = text; el.hidden = false; }
  }

  function logout() {
    api("/api/logout", {}).catch(function () {}).then(function () {
      KYA.drain().then(function () { KYA.endSession(); location.href = "/login"; });
    });
  }

  // mark the current page in the nav (display only; no event is logged for it)
  document.addEventListener("DOMContentLoaded", function () {
    var link = document.getElementById("nav_" + KYA.page);
    if (link) link.setAttribute("aria-current", "page");
  });

  window.Bank = { api: api, go: go, show: show, inr: inr, fillSelect: fillSelect, logout: logout, notice: notice };
})();
