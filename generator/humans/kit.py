"""Recording kit for consented human sessions: the printable pack, and the end-of-day check.

    python -m generator.humans.kit build [--first 1] [--last 30] [--runner "Name, email"] [--out consent/kit]
    python -m generator.humans.kit close-day [--log data/live_sessions.jsonl] [--raw data/raw]

`build` writes, into the git-ignored consent/kit/ folder:
- consent-forms.html: one copy of CONSENT.md per participant code, with the code already printed on it;
- task-cards.html: one card per code with its own login (P07 -> ACC0007), payees, merchants and amounts;
- register.html: the paper consent register, codes and accounts filled in, names left blank;
- runner.html: the session runner's page, which opens the recording bank.
`make recordkit` also prints the three printable pages to PDF.

Codes P<first> to P<last> are for participants; give each session runner their own range so two runners
never hand out the same code. P91 to P94 are the four team members; they are pinned to train in
generator/humans/assignments.json, because people who know the system are not honest test users.

`close-day` runs at the end of each recording day. It validates the bank's log, gives every new participant code its
split (generator/humans/assign.py, which never moves a code already assigned), and moves the log to data/raw/ so the
next day starts with an empty log. Nothing here holds a name: the register stays on paper.
"""

from __future__ import annotations

import argparse
import html
import random
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

from . import assign
from .validate import check_session, load_jsonl

ROOT = Path(__file__).resolve().parents[2]
CONSENT = Path(__file__).resolve().parent / "CONSENT.md"
TEAM_CODES = ("P91", "P92", "P93", "P94")
MERCHANTS = {"MER001": "Synthetic Grocery", "MER002": "Synthetic Electronics", "MER003": "Synthetic Travel",
             "MER004": "Synthetic Utilities"}
TASKS = ("T1", "T2", "T3", "T4", "T5")

STYLE = """
@page { size: A4; margin: 16mm 16mm 18mm; }
body { font: 11pt/1.45 -apple-system, "Helvetica Neue", Arial, sans-serif; color: #111; margin: 0; }
.page { page-break-after: always; break-after: page; }
.page:last-child { page-break-after: auto; break-after: auto; }
h1 { font-size: 15pt; margin: 0 0 6pt; } h2 { font-size: 12pt; margin: 12pt 0 4pt; }
p, li { margin: 3pt 0; } ul { padding-left: 16pt; margin: 2pt 0; }
code { font: 10pt Menlo, Consolas, monospace; }
.code { float: right; font: 700 20pt Menlo, Consolas, monospace; border: 2px solid #111; padding: 2pt 8pt; }
.box { display: inline-block; width: 9pt; height: 9pt; border: 1px solid #111; margin-right: 6pt; }
.checks li { list-style: none; margin-left: -16pt; }
.sign { margin-top: 14pt; line-height: 2.4; }
table { border-collapse: collapse; width: 100%; font-size: 10pt; }
th, td { border: 1px solid #555; padding: 5pt 6pt; text-align: left; vertical-align: top; }
td.blank { height: 18pt; }
.card { border: 2px solid #111; padding: 10pt 12pt; margin-bottom: 10pt; page-break-inside: avoid; }
.muted { color: #555; font-size: 9.5pt; }
"""


def account_for(code: str) -> str:
    """P07 -> ACC0007: the participant's own mock-bank account, kept for all of their sessions."""
    m = re.fullmatch(r"P(\d{2,3})", code)
    if not m or not 1 <= int(m.group(1)) <= 100:
        raise ValueError(f"participant code must be P01 to P100: {code!r}")
    return f"ACC{int(m.group(1)):04d}"


def codes(last: int, first: int = 1) -> list[str]:
    if not 1 <= first <= last <= 90:
        raise ValueError("need 1 <= --first <= --last <= 90 (P91 to P94 are the team's codes)")
    return [f"P{i:02d}" for i in range(first, last + 1)] + list(TEAM_CODES)


def card_details(code: str) -> dict:
    """Payees, merchant and amounts for one card, varied between people so human payments are not all the same.
    Deterministic per code, and always below the smallest starting balance (₹26,750)."""
    rng = random.Random(f"kya-kit/{code}")
    n = int(code[1:])
    return {"account": account_for(code), "saved_payee": f"PAY{n:04d}{rng.choice('AB')}",
            "t2_amount": rng.randrange(200, 8001, 50), "new_payee": f"NEWP{n:02d}",
            "t3_amount": rng.randrange(300, 5001, 50), "merchant": rng.choice(sorted(MERCHANTS)),
            "t4_amount": rng.randrange(150, 4001, 10)}


def _inline(text: str) -> str:
    out = html.escape(text, quote=False)
    out = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", out)
    return re.sub(r"`(.+?)`", r"<code>\1</code>", out)


def _unwrap(lines: list[str]) -> list[str]:
    """Join CONSENT.md's hard-wrapped lines: an indented line continues a list item, and a plain line continues the
    plain line before it, except that a line opening with bold (**Study:**, **Contact:**) starts a new paragraph."""
    out: list[str] = []
    for line in lines:
        prev = out[-1] if out else ""
        plain = line.strip() and not line.startswith(("-", "#", ">", "**", " "))
        if out and prev.strip() and (line.startswith("  ") or
                                     (plain and not prev.startswith(("#", ">")))):
            out[-1] = prev + " " + line.strip()
        else:
            out.append(line)
    return out


def consent_html(code: str, runner: str, md: str) -> str:
    """CONSENT.md as a printable form for one code. Skips the status note (for the team, not the participant) and
    the closing note for the runner; prints the code and, if given, the runner's contact line."""
    lines = _unwrap(md.splitlines())
    start = next(i for i, l in enumerate(lines) if l.startswith("**Study:**"))
    out = [f'<div class="page"><div class="code">{code}</div><h1>{_inline(lines[0].lstrip("# "))}</h1>']
    in_list = False
    for line in lines[start:]:
        if line.startswith(">"):
            continue
        if line.startswith("- "):
            if not in_list:
                cls = ' class="checks"' if line.startswith("- [ ]") else ""
                out.append(f"<ul{cls}>")
                in_list = True
            item = line[2:]
            if item.startswith("[ ] "):
                out.append(f'<li><span class="box"></span>{_inline(item[4:])}</li>')
            else:
                out.append(f"<li>{_inline(item)}</li>")
            continue
        if in_list:
            out.append("</ul>")
            in_list = False
        if not line.strip():
            continue
        if line.startswith("## "):
            out.append(f"<h2>{_inline(line[3:])}</h2>")
        elif line.startswith("**Contact:**") and runner:
            out.append(f"<p><b>Contact:</b> {_inline(runner)} (the person running your session).</p>")
        elif line.startswith("Participant code:"):
            out.append(f'<p class="sign">Participant code: <b>{code}</b></p>')
        elif line.startswith(("Participant name:", "Session runner:")):
            out.append(f'<p class="sign">{_inline(line)}</p>')
        else:
            out.append(f"<p>{_inline(line)}</p>")
    if in_list:
        out.append("</ul>")
    out.append("</div>")
    return "\n".join(out)


def task_card_html(code: str) -> str:
    d = card_details(code)
    team = " (team member, train only)" if code in TEAM_CODES else ""
    rows = [
        ("T1", "Log in and look at your balance and your saved payees."),
        ("T2", f"Send <b>₹{d['t2_amount']:,}</b> to your saved payee <code>{d['saved_payee']}</code>."),
        ("T3", f"Add a new beneficiary: account ID <code>{d['new_payee']}</code>, any made-up name. "
               f"Then send them <b>₹{d['t3_amount']:,}</b>."),
        ("T4", f"Pay the merchant <code>{d['merchant']}</code> ({MERCHANTS[d['merchant']]}) "
               f"<b>₹{d['t4_amount']:,}</b> for an order."),
        ("T5", "Look around the bank as you normally would in a banking app, for about 2 minutes."),
    ]
    body = "".join(f"<tr><td><b>{t}</b></td><td>{txt}</td></tr>" for t, txt in rows)
    return (f'<div class="card"><div class="code">{code}</div><h1>Kagaz Bank (mock): your tasks{team}</h1>'
            f"<p>Login: <b><code>{d['account']}</code></b> &nbsp; Password: <b><code>demo</code></b></p>"
            f"<p class=\"muted\">Everything here is made up. Never type your real name, bank details or passwords. "
            f"Do the tasks in order and log out after each one.</p><table>{body}</table></div>")


def register_html(all_codes: list[str]) -> str:
    head = ("<tr><th>Code</th><th>Account</th><th>Name</th><th>Date</th><th>Runner</th>"
            "<th>Assistive tool (only if they agreed)</th><th>Tasks done</th><th>Form signed</th></tr>")
    rows = "".join(f"<tr><td><b>{c}</b></td><td><code>{account_for(c)}</code></td><td class=\"blank\"></td>"
                   "<td></td><td></td><td></td><td></td><td></td></tr>" for c in all_codes)
    return ('<div class="page"><h1>Consent register (keep on paper, never in the repo; destroy after 31 Dec 2026)</h1>'
            f"<p class=\"muted\">The only link between a name and a code. P91 to P94 are the team.</p>"
            f"<table>{head}{rows}</table></div>")


RUNNER = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Recording runner</title>
<style>
body { font: 16px/1.5 -apple-system, "Helvetica Neue", Arial, sans-serif; max-width: 640px; margin: 32px auto;
       padding: 0 16px; color: #111; }
input { font: 700 20px Menlo, monospace; width: 6em; padding: 6px 8px; }
#host { width: 12em; font-weight: 400; font-size: 16px; }
a.task { display: block; margin: 8px 0; padding: 12px 14px; border: 2px solid #111; border-radius: 8px;
         color: #111; text-decoration: none; font-weight: 600; }
a.task:hover, a.task:focus-visible { background: #111; color: #fff; outline: none; }
.muted { color: #555; font-size: 14px; }
</style></head><body>
<h1>Recording runner</h1>
<p><label>Participant code <input id="code" value="P01" pattern="P[0-9]{2,3}" autocomplete="off"></label></p>
<p><label>Bank address <input id="host" value="127.0.0.1:8001"></label></p>
<p id="acct"></p>
<div id="tasks"></div>
<p class="muted">Start the recording bank with <code>make recordbank</code>. Click Start or open
<code>http://127.0.0.1:8001</code> in a fresh Chrome private tab for each person. Use the login shown above.
Log out between tasks. The bank assigns the participant code and the next task number at each login.
An optional <code>?participant=P07</code> link locks the login to the matching account.
Run <code>make recordday</code> at the end of the day.</p>
<script>
function draw() {
  const code = document.getElementById("code").value.trim().toUpperCase();
  const host = document.getElementById("host").value.trim() || "127.0.0.1:8001";
  const ok = /^P\\d{2,3}$/.test(code) && +code.slice(1) >= 1 && +code.slice(1) <= 100;
  document.getElementById("acct").textContent = ok
    ? "Login: ACC" + String(+code.slice(1)).padStart(4, "0") + " / demo"
    : "Code must be P01 to P100.";
  document.getElementById("tasks").innerHTML = ok
    ? '<a class="task" href="http://' + host + '/">Start ' + code + "</a>" : "";
}
document.getElementById("code").addEventListener("input", draw);
document.getElementById("host").addEventListener("input", draw);
draw();
</script></body></html>
"""


def _doc(title: str, body: str) -> str:
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{title}</title>'
            f"<style>{STYLE}</style></head><body>{body}</body></html>\n")


def build(out_dir: Path, last: int, runner: str, first: int = 1) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    all_codes, md = codes(last, first), CONSENT.read_text(encoding="utf-8")
    files = {
        "consent-forms.html": _doc("Consent forms", "".join(consent_html(c, runner, md) for c in all_codes)),
        "task-cards.html": _doc("Task cards", "".join(task_card_html(c) for c in all_codes)),
        "register.html": _doc("Consent register", register_html(all_codes)),
        "runner.html": RUNNER,
    }
    written = []
    for name, text in files.items():
        (out_dir / name).write_text(text, encoding="utf-8")
        written.append(out_dir / name)
    return written


def close_day(log: Path, raw_dir: Path, assignments_file: Path, now: datetime | None = None,
              seed: int = assign.DEFAULT_SEED) -> int:
    """Validate the day's log, assign new codes, move the log to raw_dir. 1 when a session must be re-recorded."""
    if not log.exists():
        print(f"no log at {log}: nothing recorded since the last close-day")
        return 0
    sessions, parse_errors = load_jsonl([log])
    for e in parse_errors:
        print("unreadable line:", e)
    good: dict[str, list[str]] = {}
    redo = []
    for sid, evs in sessions.items():
        r = check_session(sid, evs, consented=True)
        if r.ok and r.participant:
            good.setdefault(r.participant, []).append(r.task or "-")
        else:
            redo.append(f"{r.participant or 'no code'} {r.task or '-'}: {(r.errors or ['no participant code'])[0]}")
    existing = assign.load(assignments_file)
    new = sorted(c for c in good if c not in existing)
    if new:
        after = assign.assign(existing, new, train_only=[c for c in new if c in TEAM_CODES],
                              seed=seed)
        assign.save(assignments_file, after)
    raw_dir.mkdir(parents=True, exist_ok=True)
    stamp = (now or datetime.now()).strftime("%Y-%m-%d-%H%M")
    dest = raw_dir / f"{stamp}.jsonl"
    i = 1
    while dest.exists():
        dest, i = raw_dir / f"{stamp}-{i}.jsonl", i + 1
    shutil.move(str(log), dest)

    print(f"{sum(len(t) for t in good.values())} usable session(s) from {len(good)} participant(s):")
    for code in sorted(good):
        print(f"  {code}: {' '.join(sorted(good[code]))}")
    if new:
        shown = assignments_file.relative_to(ROOT) if assignments_file.is_relative_to(ROOT) else assignments_file
        print(f"assigned a split to {', '.join(new)}: upload {shown} to the team drive (never Git)")
    if redo:
        print(f"{len(redo)} session(s) to re-record (open the same code and task again):")
        for line in redo:
            print("  " + line)
    print(f"log moved to {dest}")
    return 1 if redo or parse_errors else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m generator.humans.kit", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write the printable pack and the runner page")
    b.add_argument("--first", type=int, default=1, help="first participant code number (default 1)")
    b.add_argument("--last", type=int, default=30, help="last participant code number (default 30)")
    b.add_argument("--runner", default="", help="contact line printed on the consent form, e.g. 'Name, email'")
    b.add_argument("--out", type=Path, default=ROOT / "consent" / "kit", help="output folder (git-ignored)")
    c = sub.add_parser("close-day", help="validate the day's log, assign new codes, archive the log")
    c.add_argument("--log", type=Path, default=ROOT / "data" / "live_sessions.jsonl")
    c.add_argument("--raw", type=Path, default=ROOT / "data" / "raw")
    c.add_argument("--assignments", type=Path, default=assign.DEFAULT_FILE)
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)
    if args.cmd == "build":
        for p in build(args.out, args.last, args.runner, args.first):
            print(p)
        return 0
    return close_day(args.log, args.raw, args.assignments)


if __name__ == "__main__":
    sys.exit(main())
