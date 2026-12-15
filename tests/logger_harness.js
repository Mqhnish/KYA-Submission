// Runs mockbank/static/logger.js under a tiny DOM shim and prints the events it posts (one JSON per line).
// Used by tests/test_mockbank.py::test_logger_js_runtime_output_matches_schema (skipped if node is missing).
// Optional argv[3]: comma-separated failures for the first posts, in order: net (no reply), 500, lost (the bank logs
// the events but the reply is lost). The fake bank acknowledges by event_id like mockbank/app.py. Every posted event
// is printed, repeats included; stderr gets {"pending": n, "posts": n} at the end.
const fs = require('fs'); const vm = require('vm');
const src = fs.readFileSync(process.argv[2], 'utf8');
const handlers = {}; const store = {}; const posted = [];
const fails = (process.argv[3] || '').split(',').filter(Boolean); let posts = 0;
const reply = evs => ({ ok: true, status: 200, json: () => Promise.resolve({ accepted: evs.length, acked: evs.map(e => e.event_id), duplicates: 0, rejected: [] }) });
const on = (t, f) => { (handlers[t] = handlers[t] || []).push(f); };
const ctx = {
  console, JSON, Date, Math, String, Promise, setInterval: () => 0,
  sessionStorage: { getItem: k => (k in store ? store[k] : null), setItem: (k, v) => { store[k] = String(v); }, removeItem: k => { delete store[k]; } },
  location: { pathname: '/login', search: '?participant=P07&task=T2&name=Bob' }, URLSearchParams,
  document: { body: { dataset: { page: 'login' } }, addEventListener: on },
  navigator: { userAgent: 'Mozilla/5.0 (synthetic)', webdriver: false, plugins: [1, 2], languages: ['en'], hardwareConcurrency: 8,
               userAgentData: { brands: [{ brand: 'X', version: '1' }], mobile: false, platform: 'macOS' }, sendBeacon: () => true },
  screen: { width: 1440, height: 900 }, innerWidth: 1280, innerHeight: 800, outerWidth: 1280, outerHeight: 860,
  crypto: { randomUUID: () => 'uuid-1' }, Blob: function () {},
  fetch: (url, o) => {
    const evs = JSON.parse(o.body); const f = fails[posts++];
    if (f === 'net') return Promise.reject(new TypeError('network'));
    if (f === '500') return Promise.resolve({ ok: false, status: 500, json: () => Promise.resolve({}) });
    posted.push(...evs);
    if (f === 'lost') return Promise.reject(new TypeError('reply lost'));
    return Promise.resolve(reply(evs));
  },
};
ctx.window = ctx; ctx.window.addEventListener = on; ctx.chrome = {};
vm.createContext(ctx); vm.runInContext(src, ctx);
const fire = (t, e) => (handlers[t] || []).forEach(f => f(Object.assign({ isTrusted: true }, e)));
const input = { id: 'account_id', tagName: 'INPUT', value: '' };
fire('focusin', { target: input });
for (const k of ['A', 'C', 'Backspace', 'C']) { fire('keydown', { target: input, key: k }); input.value = k === 'Backspace' ? input.value.slice(0, -1) : input.value + k; fire('input', { target: input }); fire('keyup', { target: input, key: k }); }
fire('paste', { target: input, clipboardData: { getData: () => '0001' } });
fire('focusout', { target: input });
fire('scroll', {});
fire('click', { target: { id: 'login_btn', tagName: 'BUTTON' }, clientX: 10, clientY: 20 });
fire('submit', { target: { id: 'login_form', tagName: 'FORM' } });
ctx.KYA.flush().then(() => {            // no account yet -> nothing sent
  if (posted.length) throw new Error('flushed before account known');
  ctx.KYA.setAccount('ACC0001');
  let chain = Promise.resolve();
  for (let i = 0; i <= fails.length; i++) chain = chain.then(() => ctx.KYA.flush());  // one flush per tick
  return chain;
}).then(() => {
  process.stdout.write(posted.map(e => JSON.stringify(e)).join('\n') + '\n');
  process.stderr.write(JSON.stringify({ pending: ctx.KYA.pending(), posts }) + '\n');
});
