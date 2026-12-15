# KYA · Know Your Agent

Team Tokenisers | Perfios × Techfest | Problem 2

KYA estimates whether a human, scripted bot or language model agent controls a banking session. It checks signed payment permissions and recommends an action with reasons. The local demo bank checks that decision before debit.

[Slides](report/slides/index.html) · [Speaker script](report/PRESENTATION-SCRIPT.pdf) · [Technical report](report/REPORT.pdf) · [Results](report/RESULTS.md) · [Live demo](report/JUDGE-REHEARSAL.md)

## Run locally

Use one laptop with Python 3.14 and Make. On the first run, connect to the internet to install the pinned packages. Run this from the repository root.

```sh
make demo
```

Open [http://127.0.0.1:8000/demo](http://127.0.0.1:8000/demo) when the server starts. Keep the terminal open for verification codes. Sign in as `ACC0101` with password `demo` and send ₹500 to a saved payee. Select **Dashboard** to inspect the decision. Then run **Authorised script** and **Redirect script** in order. These are scripted stand-ins using synthetic money. [See the demo guide and API example](report/JUDGE-REHEARSAL.md).

## Optional checks

After setup, press Ctrl+C to stop the demo. Install Node.js for the JavaScript checks. The browser tests skip when Playwright or Chromium is missing.

```sh
make test
```

```sh
make public-check
```

To include the optional browser checks, install Chromium and the pinned browser driver after setup, then rerun the tests.

```sh
.venv/bin/python -m pip install -r requirements-agents.txt
```

```sh
.venv/bin/python -m playwright install chromium
```

```sh
make test
```

## Score your own sessions

With `make demo` running, send a JSON file containing one session to `/score`, or send a file containing a `sessions` array to `/score/batch`. Batch responses preserve input order and report validation errors per session. See the [request examples and event schema](docs/SCHEMA.md).

```sh
curl --fail-with-body -sS http://127.0.0.1:8000/score/batch \
  -H 'Content-Type: application/json' --data-binary @submission.json
```

## Evidence and reproduction

The public demo trains on synthetic development sessions. A20 used private consented sessions and browser runs. It was selected after a result on the same test split, so it needs independent confirmation. The rehearsal model does not reproduce A20 scores.

Run `make slides` to rebuild the offline presentation from the [saved aggregates](eval/results-human-fix.json). See [results and methods](report/RESULTS.md) for the metric definitions, denominators and training settings. No raw recordings, credentials or fitted models are distributed.

[Event contract](docs/SCHEMA.md) · [Data](docs/DATA.md) · [Sources](docs/SOURCES.md) · [Security](docs/SECURITY-DESIGN.md) · [Competition brief](docs/problem-statement.md)

Check the table fields without loading any sessions.

```sh
.venv/bin/python -m report.fill_report --report report/REPORT.template.md --results eval/results-human-fix.json --check
```
