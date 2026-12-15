// Loads mockbank/static/logger.js once per simulated page load in one browser tab (shared sessionStorage) and prints
// the participant/task tags each page sees, one JSON object per line.
// Used by tests/test_mockbank.py::test_logger_numbers_tasks_across_logouts (skipped if node is missing).
const fs = require('fs'); const vm = require('vm');
const src = fs.readFileSync(process.argv[2], 'utf8');
const store = {};
const posted = [];
const sessionIds = [];
function load(search, page = 'login') {
  const ctx = {
    console, JSON, Date, Math, String, Promise, setInterval: () => 0, parseInt,
    sessionStorage: { getItem: k => (k in store ? store[k] : null), setItem: (k, v) => { store[k] = String(v); },
                      removeItem: k => { delete store[k]; } },
    location: { pathname: '/' + page, search }, URLSearchParams,
    document: { body: { dataset: { page } }, addEventListener: () => {} },
    navigator: { userAgent: 'Mozilla/5.0 (synthetic)', webdriver: false, plugins: [], languages: ['en'],
                 sendBeacon: () => true },
    screen: { width: 1440, height: 900 }, innerWidth: 1280, innerHeight: 800, outerWidth: 1280, outerHeight: 860,
    crypto: { randomUUID: () => sessionIds.shift() || 'uuid-' + Math.random() }, Blob: function () {},
    fetch: (_, request) => {
      const events = JSON.parse(request.body);
      posted.push(...events);
      return Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve({ acked: events.map(e => e.event_id), rejected: [] }) });
    },
  };
  ctx.window = ctx; ctx.window.addEventListener = () => {};
  vm.createContext(ctx); vm.runInContext(src, ctx);
  return ctx;
}
function loginPage(html, search = '', response) {
  const ctx = load(search);
  let submit;
  let nextPage;
  const fields = {
    login_form: { addEventListener: (_, fn) => { submit = fn; } },
    account_id: {
      value: response?.account_id || '',
      placeholder: html.match(/id="account_id"[^>]*placeholder="([^"]+)"/)[1],
    },
    password: { value: 'demo' },
    rec: { hidden: true },
  };
  ctx.document.getElementById = id => fields[id];
  ctx.Bank = {
    api: (path, body) => {
      if (path !== '/api/login' || body.account_id !== response.account_id || body.session_id !== response.session_id) {
        throw Error('Login request does not match the TestClient response');
      }
      return Promise.resolve(response);
    },
    go: path => { nextPage = path.slice(1); },
    show: (_, message) => { throw Error(message); },
  };
  vm.runInContext(html.split('<script>')[1].split('</script>')[0], ctx);
  return {
    tags: ctx.KYA.tags(),
    sid: ctx.KYA.sid(),
    stored: JSON.parse(store.kya_src || 'null'),
    lock: ctx.recAcc,
    placeholder: fields.account_id.placeholder,
    noteHidden: fields.rec.hidden,
    async submit() {
      submit({ preventDefault: () => {} });
      await Promise.resolve();
      if (nextPage !== 'balance') throw Error('Expected navigation to balance');
      return load('', nextPage).KYA;
    },
  };
}

async function runLogins(html, responses) {
  sessionIds.push(...responses.map(response => response.session_id));
  for (const response of responses) {
    const page = loginPage(html, '', response);
    const balance = await page.submit();
    await balance.flush();
    balance.endSession();
  }
  process.stdout.write(JSON.stringify(posted));
}

const loginHtml = fs.readFileSync(process.argv[3], 'utf8');
if (process.argv[4]) {
  runLogins(loginHtml, JSON.parse(process.argv[4])).catch(err => {
    console.error(err);
    process.exitCode = 1;
  });
  return;
}

const seen = [];
const step = (label, search, logout, login) => {
  const k = load(search).KYA;
  if (login) k.setAccount(login);
  seen.push({ label, tags: k.tags(), sid: k.sid(), buffered: JSON.parse(store.kya_buf || '[]').map(e => e.meta) });
  if (logout) k.endSession();
};
step('no code', '', false);
step('start P16', '?participant=P16', true);    // first login, then logout
step('after logout 1', '', true);               // second login in the same tab
step('after logout 2', '', false);
step('reload, same code', '?participant=P16', false);
step('new person P17', '?participant=P17', false);  // same tab as P16, after P16 logged out
step('explicit redo', '?participant=P17&task=T3', true);
step('after redo', '', false);
step('bad code ignored', '?participant=Bob&task=x', false);
step('P18 logs in, skips logout', '?participant=P18', false, 'ACC0018');
step('Back to login, logs in again', '', false, 'ACC0018');   // stale login closed: next task, new session
step('next person opened while logged in', '?participant=P19', false);
// An agent tab (no participant code) that revisits the login page while logged in keeps its session.
for (const k of Object.keys(store)) delete store[k];
step('agent logs in', '', false, 'ACC0110');
step('agent back on login', '', false);
for (const key of Object.keys(store)) delete store[key];
const k = load('').KYA;
k.setTags({ participant: 'P17', task: 'T1', ignored: 'extra' });
step('server tags', '', false);
k.setTags({ participant: 'Alice', task: 'T4' });
k.setTags({ participant: 'P18', task: 'bad' });
k.setTags(null);
step('invalid server tags ignored', '', false);
for (const key of Object.keys(store)) delete store[key];
let tab = load('').KYA;
tab.setTags({ participant: 'P16', task: 'T1' });
tab.setAccount('ACC0016');
tab.endSession();
seen.push({ label: 'account after logout', ...loginPage(loginHtml) });
tab = load('').KYA;
tab.setTags({ participant: 'P16', task: 'T1' });
tab.setAccount('ACC0016');
const staleSid = tab.sid();
const beforeBack = posted.length;
seen.push({ label: 'account after Back', ...loginPage(loginHtml), staleSid,
            flushed: posted.slice(beforeBack) });
for (const key of Object.keys(store)) delete store[key];
tab = load('?participant=P16').KYA;
tab.setTags({ participant: 'P16', task: 'T1' });
tab.setAccount('ACC0016');
tab.endSession();
seen.push({ label: 'linked account after logout', ...loginPage(loginHtml) });
process.stdout.write(seen.map(s => JSON.stringify(s)).join('\n') + '\n');
