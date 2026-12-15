# Consent form: KYA human banking sessions

**Status: ready to use, not yet used.** No real human sessions have been recorded yet. Every human session in
`data/sessions.jsonl` so far is simulated by `generator/humans/model.py` and labelled `source = simulated_human`.
Recorded sessions are labelled `source = consented_human` and kept apart from simulated ones in every reported number.

**Study:** Know Your Agent (KYA), Team Tokenisers, Perfios × IIT Bombay Techfest "Agentic AI in BFSI" Hackathon 2026.
**Contact:** the team member running your session (name and email are written on your printed copy).

Please read this sheet. Ask us anything before you sign. You can say no, and nothing happens if you do.

## What we are building
A system that tells apart people, simple bots and AI agents using a banking website. To train and test it we need
examples of real people using a fake banking website (Kagaz Bank, a mock bank we built). You are one of those people.

## What you will do
- Use the mock bank in a browser, on a laptop we provide or on your own computer, for about 5 to 10 minutes.
- Follow a short task card: log in, check a balance, add a payee, send a payment, pay a merchant.
- You get a made-up login (for example `ACC0007`, password `demo`), a made-up account and made-up money. Never type
  your real name, real bank details, real passwords or any other real personal information.
- You may be asked to do the tasks 2 or 3 times, in separate sessions.

## What we record
- The time of each page view, click, scroll, focus change, form submission, and key press or release.
- For key presses, only a coarse class (character, backspace, enter, tab, arrow, other), never which key. Form fields
  are recorded only as lengths, for example "7 characters". We cannot rebuild what you typed.
- Click positions on the page in pixels, and whether each event came from a real input device.
- Browser and device attributes: user-agent string, screen and window size, a few browser capability flags.
- Server-side events: which mock-bank page or function was used and when, and the made-up amounts, payees and
  merchants of the made-up payments.

## What we do not record
- No names, emails, phone numbers, photos, audio, video, screenshots or screen recordings.
- No text you type, no real passwords, no location, no IP address in the dataset.
- Your sessions are stored under a random participant code such as `P07`. The list linking your name to that code
  is kept on paper or offline by the session runner, is never put in the repository, and is destroyed when the
  hackathon ends (31 Dec 2026).

## How the data is used
- To train and test the KYA models, and in results reported to the hackathon judges.
- The anonymised sessions (participant code, timings, event types, made-up transactions) will be published in the
  team's code repository so others can reproduce the results. Once published, they cannot be fully withdrawn.

## Your rights
- Taking part is voluntary. You can stop at any time during a session without giving a reason.
- You can ask us to delete your sessions before the dataset is published (planned 14 Dec 2026), by giving your
  participant code or asking the session runner.
- You must be 18 or older to take part.
- If you use assistive technology (a screen reader, switch access, voice control, a magnifier), you are welcome to
  use it as you normally would. Tell us only if you are happy to. We use it to check the system does not unfairly
  flag such users, and we report that result separately. You do not have to tell us.

## Consent
Tick each box and sign.

- [ ] I have read this sheet and had the chance to ask questions.
- [ ] I am 18 or older.
- [ ] I will use only the made-up details I am given, not my real personal or banking information.
- [ ] I agree that my interaction timings and event types are recorded as described above.
- [ ] I agree that the anonymised sessions may be published in a public repository and used in hackathon results.
- [ ] I understand I can stop at any time and ask for deletion before publication.
- [ ] (Optional) I agree to my sessions being tagged as "assistive technology used": ______________ (which tool)

Participant code: `P____`

Participant name: ______________________ Signature: ______________________ Date: ____________

Session runner: ______________________ Signature: ______________________ Date: ____________

> Keep signed forms off the repository. Store them with the consent register described in `README.md`.
