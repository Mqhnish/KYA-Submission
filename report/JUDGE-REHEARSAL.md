# KYA public rehearsal

This kit runs locally with synthetic accounts. It builds a demonstration model from synthetic development data. It contains no recorded users, fitted models, dashboard replays or private evaluation inputs. It cannot reproduce the A20 benchmark.

## One laptop, one page

From the repository root on macOS with Python 3.14 and Make, run the command below. The first launch needs internet access to install packages and builds the model locally. Rehearse once before presenting.

```sh
make demo
```

Open [http://127.0.0.1:8000/demo](http://127.0.0.1:8000/demo) when the server starts. Keep this terminal open. The bank and scorer share port 8000.

1. **Bank**. Sign in as `ACC0101` with password `demo`. Transfer ₹500 to a saved payee. If prompted, check the account, payee and amount in the terminal before entering the six-digit code. Show the bank response, then select **Dashboard**.
2. **Authorised script**. Watch the request for ₹2,500 to a saved payee. Look for HTTP 200 and a ₹2,500 debit.
3. **Redirect script**. The script asks for ₹2,500 outside its signed mandate. Look for HTTP 403 and an unchanged balance.

For each session, read the predicted class, trust score, action and reasons on the dashboard. Use the bank response to establish whether money moved. Both scripts are stand-ins. Neither runs an LLM. Each completed script runs once per launch. To rehearse again, press Ctrl+C, run `make demo` and refresh the page. Each launch has its own logs in the folder printed at startup.

## What to say on stage

| When | Say |
|---|---|
| Open the bank | “This is Kagaz Bank. KYA looks at the session and recommends what the bank should do. We’ll check the balance to see what the bank actually did.” |
| Pay ₹500 by hand | “I’m paying someone I’ve paid before. Here’s the predicted class, trust score and the reason for the decision.” If it asks for a code, add “The bank needs me to confirm this payment before it moves the money.” |
| Run **Authorised script** | “This script stands in for an agent. Its signed mandate names the payee. The request is for ₹2,500.” If the bank pays, show the debit. |
| Run **Redirect script** | “The amount is the same, but the script asks to pay a new beneficiary outside the mandate. Here’s the reason on the dashboard. The unchanged balance shows the bank stopped the payment.” Use that last line only if the balance is unchanged. |

## Check a new session

The [competition brief](../docs/problem-statement.md) requires a scoring function or API and three live sessions. It does not specify a hidden-test runner. A judge could submit a time-ordered event list directly to `POST /score` without opening the bank. With the demo running, try this synthetic request in a second terminal.

```sh
curl -fsS http://127.0.0.1:8000/score -H 'Content-Type: application/json' \
  -d '[{"session_id":"example","account_id":"DEMO","ts_ms":1000,"type":"txn_initiate","page":"transfer","target":"transfer","source":"server","amount_inr":500,"payee_id":"P1","payee_new":true,"txn_id":"T1"}]'
```

Check the class, trust score, action, reasons and latency in the response. This endpoint scores the supplied events without making a payment. See the [event schema](../docs/SCHEMA.md) for supported fields.

If an export repeats an identical event with the same `event_id`, batch scoring counts it once. Two different events with the same ID return HTTP 422. Events without an ID are kept individually.

## Optional checks after setup

Later launches verify the model SHA-256 against the local build record. Only use a folder you trust. A checksum in the same folder cannot authenticate a downloaded model.

```sh
make public-check
```

Read the last JSON line. Look for 900 valid cases, 100 request checks and an empty safety_failures list. The command exits with an error on a broken contract, an invalid receipt chain or an unsafe mandate decision. Read the action counts as well. These scripted cases test behaviour, and their labels do not establish operator accuracy. The p95 measures scorer latency on this machine.

The default public model can reconsider a preliminary step-up or hold on a single transfer of up to ₹10,000 to a previously paid beneficiary. For a lone transaction with initial risk from 60% to below 90%, two partial-session models must agree that approval costs less. A block stands. The bank must supply the payment history flag. The local scoring endpoint accepts caller-supplied events, so a request alone cannot prove that a payee was paid before. See the [synthetic approval checks](APPROVAL-CHECK.md).

## Check the direct approval profile

For the optional stage-two risk model use this command after setup. It trains on the synthetic training accounts only, runs the public checks and then exercises the 20 short transfers.

```sh
make direct-check
```

To present that profile, use the following pair in separate terminals in place of the public pair below. Keep both processes on the same profile. The direct build uses data/dev/public-rehearsal-v3-direct/ and its own bank log.

```sh
make serve-direct
```

```sh
make bank-direct
```

The model estimates risk for a single payment to a previously paid beneficiary. It can reconsider a hold or block only if its own prior ledger confirms the payee, the amount is typical and at most ₹3,000, and the other risk checks pass. The policy still has to prefer allowing the payment. A missing login and missing history together give no extra approval. A familiar payee alone cannot prove who controls an account.

## Alternative setup with separate servers

Stop `make demo` first. Use separate terminals in the same folder. Start scoring first.

```sh
make serve-public
```

Check [readiness](http://127.0.0.1:8000/ready). Open the [live dashboard](http://127.0.0.1:8000/dashboard?live=3). Use the live link because replay samples are excluded.

```sh
make bank-public
```

First, open [Kagaz Bank](http://127.0.0.1:8011) and log in as `ACC0101` with password `demo`. Send ₹500 to a saved beneficiary. Check the bank terminal for a verification code if prompted. Then run each scripted stand-in once in a third terminal. Neither uses a browser or an LLM. Keep the explicit bank address on both commands.

```sh
.venv/bin/python -m demo.scripted_agent legit --account ACC0103 --bank http://127.0.0.1:8011
```

```sh
.venv/bin/python -m demo.scripted_agent injected --account ACC0104 --bank http://127.0.0.1:8011
```

The first payment uses a saved payee. The second redirects the payment outside the signed mandate. Compare the payees, recommendations and reasons. The rehearsal bank checks the exact transaction before debit. Look for `confirmed: true` on the saved payee and HTTP 403 with no debit on the redirect. The injected script exits with status 1 when payment fails, as expected. The standard bank and recording bank retain advisory behaviour.

## Verify a short checkout

Run the separate synthetic owner drill in a temporary bank. It opens no ports and checks actual balance changes against the bank log.

```sh
make checkout-public
```

For a manual transfer, open [Kagaz Bank](http://127.0.0.1:8011) and use a synthetic account such as ACC0101, password `demo`. Choose a saved beneficiary. When prompted, compare the account, beneficiary and amount in the bank terminal. Enter the six-digit code only for the intended transfer. Codes expire after two minutes and allow three attempts. This is a local simulation of a separate factor. Anyone who can see the terminal can see the code.

The dashboard displays the scorer’s recommendation. The bank may offer a separate verification step on a short, single transfer of at most ₹10,000 to a previously paid beneficiary, subject to account, automation and mandate checks. The bank never automatically approves a final hold or block. A missing decision, mismatched transaction or invalid mandate prevents execution. The demo has no production authentication, durable review queue or external settlement.

Stop each server with Ctrl+C. The local build, bank log and receipt files remain under data/dev/public-rehearsal-v3/. Keep them private. Use a fresh unpacked folder to start over. If a port is busy, use the in-process public check. It opens no listening socket.

## What judges can infer

The checks compare stream and full decisions, exercise malformed requests, retries and late events, and verify signed receipts. Two additional bank flows compare confirmed transactions with the live score and check that a refresh keeps its receipt. This does not measure performance on unseen controllers. Sparse telemetry and rejection of legitimate requests remain important limitations.

For independent evidence, a separate evaluator must reserve unused accounts, participants, task histories and controllers before collection. Obtain consent, record provenance and check overlap against all earlier rounds. Freeze the code, model digest, category definitions, input schema and acceptance criteria before scoring. Keep the planned 3,000 labelled sessions and 1,000 challenge cases separate from this public drill. Report every outcome, including false alarms, by source and account. Do not tune on those results.
