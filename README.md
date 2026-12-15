# KYA · Know Your Agent

Team Tokenisers | Perfios × Techfest | Problem 2

KYA estimates whether a human, scripted bot or language model agent controls a banking session. It checks signed payment permissions and recommends an action with reasons. The local demo bank checks that decision before debit.

[Slides](report/slides/index.html) · [Speaker script](report/PRESENTATION-SCRIPT.pdf) · [Technical report](report/REPORT.pdf) · [Results](report/RESULTS.md) · [Live demo](report/JUDGE-REHEARSAL.md)

## Run locally

Use Python 3.14 on macOS with Make. Install the pinned dependencies with internet access. Install Node.js to run the JavaScript checks. The optional browser tests skip when Playwright or Chromium is missing. The bank uses synthetic money. No private input files or API keys are needed for the public demo.

```sh
make venv
make test
make public-check
```

To include the optional browser checks, install Chromium and the pinned browser driver after setup, then rerun the tests.

```sh
.venv/bin/python -m pip install -r requirements-agents.txt
.venv/bin/python -m playwright install chromium
make test
```

Start the scorer in one terminal.

```sh
make serve-public
```

Start the bank in another.

```sh
make bank-public
```

Open the [live dashboard](http://127.0.0.1:8000/dashboard?live=3) and [bank](http://127.0.0.1:8011) on the same computer. Follow the [three demo cases](report/JUDGE-REHEARSAL.md). The two automated demos are scripted stand-ins. Check the bank response for actual execution.

## Evidence and reproduction

The public demo trains on synthetic development sessions. A20 used private consented sessions and browser runs. It was selected after a result on the same test split, so it needs independent confirmation. The rehearsal model does not reproduce A20 scores.

Run `make slides` to rebuild the offline presentation from the [saved aggregates](eval/results-human-fix.json). See [results and methods](report/RESULTS.md) for the metric definitions, denominators and training settings. No raw recordings, credentials or fitted models are distributed.

[Event contract](docs/SCHEMA.md) · [Data](docs/DATA.md) · [Sources](docs/SOURCES.md) · [Security](docs/SECURITY-DESIGN.md) · [Competition brief](docs/problem-statement.md)

Check the table fields without loading any sessions.

```sh
.venv/bin/python -m report.fill_report --report report/REPORT.template.md --results eval/results-human-fix.json --check
```
