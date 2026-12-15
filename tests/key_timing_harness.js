// Types overlapping keys into mockbank/static/logger.js with scripted clock times and prints the events it posts.
// Used by tests/test_key_timing.py. argv[3] is the page's data-key-timing value ("1" turns the totals on).
const fs = require('fs'); const vm = require('vm');
const handlers = {}; const store = { kya_acc: 'ACC0001' }; const posted = [];
const on = (t, f) => { (handlers[t] = handlers[t] || []).push(f); };
const ctx = {
  console, JSON, Date, Math, String, Promise, setInterval: () => 0, URLSearchParams,
  sessionStorage: { getItem: k => (k in store ? store[k] : null), setItem: (k, v) => { store[k] = String(v); }, removeItem: k => { delete store[k]; } },
  location: { pathname: '/transfer', search: '' },
  document: { body: { dataset: { page: 'transfer', keyTiming: process.argv[3] } }, addEventListener: on },
  navigator: { userAgent: 'Mozilla/5.0 (synthetic)', webdriver: false }, screen: { width: 1440, height: 900 },
  innerWidth: 1280, innerHeight: 800, crypto: { randomUUID: () => 'uuid-1' },
  fetch: (_, o) => { const evs = JSON.parse(o.body); posted.push(...evs);
    return Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve({ acked: evs.map(e => e.event_id) }) }); },
};
// window and document listeners are kept apart: a window blur is not a field blur
ctx.window = ctx; ctx.addEventListener = (t, f) => on('window:' + t, f);
vm.createContext(ctx); vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), ctx);
const fire = (t, e = {}) => (handlers[t] || []).forEach(f => f(Object.assign({ isTrusted: true }, e)));
const amount = { id: 'amount', tagName: 'INPUT', value: '' };
const key = (phase, code, at, more) => fire('key' + phase, { target: amount, code, key: code.slice(-1), timeStamp: at, ...more });
key('down', 'KeyQ', 0); key('down', 'KeyW', 60); key('up', 'KeyQ', 100); key('up', 'KeyW', 180);  // held 100 and 120
key('down', 'ShiftLeft', 200); key('down', 'KeyE', 210);                                          // a modifier is no overlap
key('down', 'KeyE', 250, { repeat: true }); key('up', 'KeyE', 290); key('up', 'ShiftLeft', 300);  // held 80, not 40
key('down', 'KeyR', 400); fire('window:blur'); key('up', 'KeyR', 9000);                           // released elsewhere
fire('focusout', { target: amount });
key('down', 'Enter', 9100); fire('submit', { target: { id: 'transfer_form', tagName: 'FORM' } });  // still held
key('up', 'Enter', 9200); key('down', 'KeyT', 9300); key('up', 'KeyT', 9350);
fire('submit', { target: { id: 'transfer_form', tagName: 'FORM' } });
ctx.KYA.flush().then(() => process.stdout.write(posted.map(e => JSON.stringify(e)).join('\n') + '\n'));
