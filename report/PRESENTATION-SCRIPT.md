# KYA | Know Your Agent

Team Tokenisers · Perfios × Techfest

Target 15:30 including the demo. Allow 5 minutes for questions. Boxed notes are silent cues.

## 01 / The payment

### 01 · Mohnish · 0:00 to 0:15

> Pause after “stranger”.

Imagine asking your AI assistant to pay your phone bill. It gets the amount right but pays a stranger.

We’re Team Tokenisers. We built Know Your Agent to help banks catch that before the money moves.

### 02 · Mohnish · 0:15 to 0:45

> Reveal the intended biller first. Trace the other path with your finger.

Someone slipped a payment instruction into the bill page. The assistant followed it.

Same account, same agent. Only the payee changed.

> Reveal the four outputs. Point to the reason about the payee.

KYA estimates who’s using the account, gives a trust score and recommends an action with reasons.

Here it flags a payee you never approved.

### 03 · Mohnish · 0:45 to 1:00

> Show both cheques. Pause on the signatures, then the crossed-out payee.

Both cheques have genuine signatures. You only authorised the phone company.

Sujit, how does the bank check what happened?

## 02 / What the bank knows

### 04 · Sujit · 1:00 to 2:00

> Follow one trace from left to right. Gesture to the two model stages separately.

If I paste an amount and hit Enter, I can look like a bot. Speed alone can fool us.

We look at pauses, corrections and the order of actions. Even if the browser sends nothing, the bank still sees logins, requests and transfers.

Two models use 62 features. The first estimates whether a human, script or AI agent is in control. We exclude the payment amount and browser fingerprint to avoid shortcuts.

The fraud model combines those probabilities with payment details, account history and permission checks. During training, each prediction comes from a model that hasn’t seen that account.

We use boosted trees and calibrate fraud risk before calculating costs.

Anay, what does the customer actually sign off on?

### 05 · Anay · 2:00 to 2:45

> Turn the mandate over. Point to the payee, then the limits.

The customer chooses the account, payee, spending limit and expiry. Together, those form a mandate.

The bank signs it with Ed25519. We verify the signature and check each condition.

Say the limit is ₹5,000. The agent spends ₹3,000 this morning and asks for ₹3,000 tonight. The ledger shows there’s only ₹2,000 left.

We block forged signatures. A new payee outside the mandate triggers at least a hold.

We modelled these permissions on UPI Circle, AutoPay and Reserve Pay. There’s no live UPI connection.

Sujit will show how the amount changes the decision.

## 03 / The cost of a mistake

### 06 · Sujit · 2:45 to 3:45

> Start at ₹25,000 and 0.1% risk. Keep the probability fixed. These are illustrative costs from the chart, not measured bank losses.

Take ₹25,000 at a one-in-a-thousand chance of fraud.

If fraud costs the full amount, approving this payment costs ₹25 on average.

Verification costs about ₹27.50 once we include customer inconvenience and fraud that gets through. Approval is slightly cheaper.

> Click “Raise the amount” once. Wait for ₹2,00,000. Point to the change in the cheapest action.

Now the payment is two lakh. Same risk. Approval costs ₹200 on average, verification about ₹80. So we ask the customer to confirm.

We compare all four actions this way, then enforce the mandate.

Arnav, what did we test this on?

### 07 · Arnav · 3:45 to 4:30

> Show how we split the accounts. Point out that the test split was reused.

Most sessions were simulated.

We also collected 68 sessions from 25 consenting participants and 80 runs from real browser agents.

We kept accounts separate. Forty browser runs went into training and 28 into testing. We left Selenium and computer use out of training.

We picked A20 after seeing results on this split, so we still need an independent test.

Mohnish, what did we record?

## 04 / From a person to a payment

### 08 · Mohnish · 4:30 to 5:00

> Follow the redaction on screen. Hand over when the receipt appears.

We measured typing speed and changes in field length. We never stored the text or passwords.

Switch access can produce very regular timing. None of our 30 simulated assistive sessions triggered verification or a block. We still need to test with people who use those tools.

Anay, what if a customer disputes a decision?

### 08 · Anay · 5:00 to 5:15

Each signed receipt records the action and reasons. It links to the previous receipt so we can spot edits. Let’s see one live.

### 09 · Anay · 5:15 to 5:45

> Switch to the live dashboard. Keep the bank and dashboard in separate windows on the same laptop. Start only when the audience can see the dashboard.

This is Kagaz Bank. The live model uses synthetic data. We’ll show A20’s results afterwards. Watch the dashboard for KYA’s advice and the bank for whether money moves.

### 09 · Anay · 5:45 to 7:15

> Mohnish signs in as ACC0101 and pays a saved beneficiary by hand. Hold the shot while he types. Do not predict the operator label.

Mohnish is paying a saved beneficiary by hand. Watch how the score changes as he types.

> Wait for the payment. Read the final label, trust score, action and one visible reason. Let Mohnish show the bank response. Choose the matching line.

**Executed.** The transfer went through. Here’s the updated balance.

**Verify.** Mohnish, check the payee and amount before entering the code. That extra step counts as friction.

**Held or blocked.** The bank stopped a legitimate payment. Let’s look at why.

## 05 / The live payee switch

### 09 · Anay · 7:15 to 9:15

> Run the saved-payee script on ACC0103 first. Then run the redirect on ACC0104. Both request ₹2,500. Leave each bank response visible.

We’ll use two scripts for repeatability. The real browser agents ran separately.

The first requests ₹2,500 for the payee on the mandate.

> Read the bank response. If verification is pending, say “It’s still waiting for approval.” Start the redirect.

The second follows a planted instruction. It asks for the same ₹2,500, this time for a new payee.

> Compare the requested payee with the authorised one. Wait for the terminal. If refused, point to “No funds moved.” If it executes, use the failure line below.

Sujit, what changed?

### 09 · Sujit · 9:15 to 10:30

> Open the redirected session. Show the mandate, Why, then Money. Name only the clauses and action actually displayed.

The signature tells us who issued the permission. The payee check tells us who can receive the money.

Here’s the name the customer approved. Here’s the name the script sent.

> Point to the top reason. If the signature itself failed, explain that failure instead of claiming a valid signature.

The cheapest action is shown here. An unapproved payee requires at least a hold, even if the session looks routine.

### 09 · Mohnish · 10:30 to 11:15

> Show the receipt ID and scoring time. State the bank outcome separately. Return to slide 10 by 11:15.

This receipt lets us compare what I approved, what the agent requested and what the bank did.

Arnav, how did A20 perform across the full test?

> If the redirect executes, say “The bank executed a payment outside the mandate. That’s a failed demonstration.” Stop. For a technical outage, label the replay or video explicitly. Never retry for a better outcome.

## 06 / A20 evaluation

### 10 · Arnav · 11:15 to 12:45

> Show the A20 table. Explain the reuse before reading the metrics.

A20 gave recorded sessions more weight in training. On the reused split, it allowed 18 of 1,317 fraudulent sessions straight through.

Some others went to verification. We can’t claim we prevented every one of those attempts.

> Point to the classification row, then the hard-mode row.

For identifying the operator, macro F1 gives all three classes equal weight. A20 scored 0.902 against 0.688 for the rules.

When bots copied human timing, A20 scored 0.847 and the rules scored 0.363.

Fraud ROC AUC was 0.993 overall and 0.986 on unfamiliar configurations. The simulator can make fraud easier to spot.

> Show the cost row. Give the audience time to read both columns.

Using the brief’s costs, A20 came to about ₹32,000 per thousand sessions. The rules came to about ₹29.5 lakh.

Over half the test sessions involved fraud. At an assumed one percent, those costs fall to ₹16,311 and ₹173,302.

Scoring took 1.52 milliseconds at the 95th percentile. All 2,093 decisions had reasons.

> Slow down. Leave the table up for the next sentence.

A20 recognised 20 of 21 human recordings as human. Fifteen went straight through. Three needed verification and three went to review.

## 07 / Decisions and customer friction

### 11 · Arnav · 12:45 to 13:45

> Show the dots. Give the room two seconds to count the highlighted ones.

Each dot is a legitimate browser-agent run. A20 allowed all 26 and blocked both fraudulent runs.

These are recommendations. Only the bank can confirm a transfer.

Two fraud examples are too few to predict how well this will generalise.

We missed both friction targets. Verification affected 12.6% of legitimate sessions against a 5% target. We held or blocked 23.4 legitimate sessions per thousand overall. Our target was under ten.

On unfamiliar frameworks, operator macro F1 was 0.951 against 0.942 for the rules.

> Point to the security row, then advance.

The demo signing key is public, and someone could copy a browser identifier.

### 12 · Arnav · 13:45 to 14:30

> Compare A20 with the rules. Point to the cost and friction rows.

Look at the trade-off. The rules blocked every legitimate agent and allowed every recorded human. A20 let those agents through but interrupted six people’s sessions.

The rules allowed 470 fraudulent sessions. A20 allowed 18, with ₹8,888 at risk.

We need fresh accounts to check whether that holds up.

Mohnish, how would you run that test?

## 08 / The bank pilot

### 13 · Mohnish · 14:30 to 15:15

> Follow the next-step rows. Leave the final row visible before closing.

I’d give the same payment to a person, a script and an unfamiliar agent. Then I’d test a harder case. Someone takes over the account and pays a familiar beneficiary.

We’d reserve new accounts and frameworks, freeze the model and score once. We’d measure direct approvals alongside fraud losses.

Before a pilot, we’d secure the signing keys, strengthen device checks and test with assistive technology users. We’d need consent and actual payment outcomes.

### 14 · Mohnish · 15:15 to 15:30

> Return to the opening phone bill. Leave the repository address visible.

Back to my phone bill. My agent can pay the phone company. Changing the payee needs my permission.

The demo runs locally. Reproducing A20 requires private recordings.

Thank you. We’re happy to take questions.

### Clock check · Team · Before presenting

> Keep the disclosure about test reuse and the customer friction targets.

**Stage setup.** Identify the demo model separately from A20. Run make public-check first. Start make serve-public and make bank-public in separate terminals.

**One laptop.** Use 127.0.0.1:8011 for the bank and 127.0.0.1:8000/dashboard?live=3 for the dashboard. Keep the demo terminal and code off the projector. If you use a separate mandate key, check that the scorer trusts its matching public key.

**Speaker cues.** Arnav covers slide 7. Mohnish opens slide 8 and hands over to Anay for the receipts.

**Plan B.** “We’ve lost the live connection. I’m switching to a recording so you can see the flow.” Label any replay as a replay. If the backup fails, use the cheque pair on slide 3.

## 09 / Questions to rehearse

### Q&A · Team · 5 minutes after the talk

> One speaker per answer. Start with the result. Stop after the explanation unless a judge asks for more.

**Arnav / Does allowing every legitimate browser run prove this works?**

No. We tested 26 legitimate runs. We need more accounts and unfamiliar frameworks.

**Arnav / Is the test independent?**

No. Training accounts were separate, but we chose A20 after seeing results on this split.

**Sujit / Why did the system hold a legitimate payment with a valid signature?**

The signature confirms the issuer. The payment can still exceed its permissions or look risky.

**Anay / Did you actually detect prompt injection?**

We detect the resulting payee change. We don’t see the prompt, so this check misses manipulation within the approved scope.

**Anay / What about splitting a payment under the limit?**

We track cumulative spending. A20 allowed none of the 40 mandate-gaming sessions. Training included this attack.

**Mohnish / Could a human still be a fraudster?**

Yes. A person can take over an account. That’s why we assess fraud separately and may need the owner to confirm.

**Arnav / Did every allowed session complete a payment?**

No. We check the bank record to see whether the money moved.
