# KYA | Know Your Agent

Team Tokenisers · Perfios × Techfest

20 minutes including the demo, then 5 minutes for questions. Boxed notes are silent cues.

## 01 / The payment

### 01 · Mohnish · 0:00 to 0:30

> Start on the title. Give the question a beat.

Say I ask my AI assistant to pay my phone bill. It pays the right amount on the right day, but it sends the money to the wrong account.

How could my bank have caught that before the payment went through?

We’re Team Tokenisers, and that’s the problem we built Know Your Agent, or KYA, to solve.

### 02 · Mohnish · 0:30 to 2:00

> Reveal the intended biller first. Trace the other path with your finger.

Let’s look at how the account number changed. My assistant opens a webpage to check how much I owe. Someone has added an instruction on that page telling it to pay a different account. The assistant follows that instruction, even though I never saw it.

On the top path, the assistant pays my phone company as I asked. On the bottom path, it pays a stranger. A bank that only checks whether the payment was automated gets the same answer in both cases.

I want my bank to approve the first payment and catch the second. So even after my assistant logs in successfully, the bank still needs to check what I gave it permission to do.

> Reveal the four outputs. Point to the reason about the payee.

For each session, KYA tells the bank who it thinks is using the account. It gives a trust score out of a hundred, recommends what to do and explains its recommendation. The bank can allow the payment, ask me to confirm it, hold it for review or block it.

Here’s one reason I can check for myself. Is the person getting the money on the list I approved?

### 03 · Mohnish · 2:00 to 2:45

> Show both cheques. Pause on the signatures, then the crossed-out payee.

Both cheques have genuine signatures. To decide which one to clear, we need to look at what those signatures cover.

I gave my agent permission to pay my phone company. The bank can confirm that permission and still reject a payment to someone else. So even though KYA identifies an agent in both cases, the bank can make a different decision for each cheque.

We’ll show you both cases on our mock bank in a few minutes. First, Sujit will walk you through what the bank can see.

## 02 / What the bank knows

### 04 · Sujit · 2:45 to 4:15

> Follow one trace from left to right. Gesture to the two model stages separately.

I can paste an amount and press Enter in three seconds. If you only look at speed, you might mistake me for a bot.

We look at the whole sequence. Which pages did I visit? Did I correct anything? How long did I pause between actions? The browser sends us those details. The bank also records logins, API requests and payment details. We still have those records even when the browser sends us nothing.

We use 62 features across two models. The first model estimates how likely it is that a human, a scripted bot or an LLM agent is using the account. We leave out the payment amount and the browser fingerprint here. Otherwise, the model might learn to assume that large payments come from agents.

The second model estimates the risk of fraud. It uses all three probabilities from the first model, along with the amount, the account history and the mandate checks. When we train the second model, we make sure the first model that produced each prediction was trained on other accounts.

Both models use boosted trees. We calibrate the fraud probability because we use it to calculate how much money the bank could lose.

Anay will explain how we check a signed payment instruction.

### 05 · Anay · 4:15 to 5:30

> Turn the mandate over. Point to the payee, then the limits.

If I let an agent pay my electricity bill, I want to set a few limits. Which account can it use? Who can it pay? How much can it spend, and when does that permission expire?

We call that set of instructions a mandate. In our prototype, the bank signs it using Ed25519. We verify the signature and check the payment against each condition.

Say I give the agent five thousand rupees in total. It spends three thousand in the morning and requests another three thousand in the evening. Each payment is below five thousand. But our ledger shows how much the agent has already spent, so we can see that the second payment would take it over the limit.

If the signature is forged, we block the payment. If the payee isn’t on the approved list, we have to at least hold the payment for review, even when the model sees very little risk.

We based these permissions on UPI Circle, AutoPay and Reserve Pay. Our prototype has no live connection to UPI.

Sujit will show how we choose an action when the payment meets those conditions.

## 03 / The cost of a mistake

### 06 · Sujit · 5:30 to 7:00

> Start at ₹25,000 and 0.1% risk. Keep the probability fixed. These are illustrative costs from the chart, not measured bank losses.

Take a payment of twenty-five thousand rupees. Say the model estimates a one in a thousand chance of fraud.

The brief assumes that if we approve a fraudulent payment, we lose the full amount. Multiply twenty-five thousand by one in a thousand and the average loss works out to twenty-five rupees per payment.

Now suppose we ask the customer to verify the payment. The brief puts the inconvenience to a legitimate customer at twenty rupees. Some fraud can still get through that check. Including that risk brings the expected cost to about twenty-seven rupees fifty. So allowing this payment costs slightly less.

> Click “Raise the amount” once. Wait for ₹2,00,000. Point to the change in the cheapest action.

Now I’ll raise the amount to two lakh and leave the probability exactly where it was. The expected cost of approving the payment rises to two hundred rupees. Verification costs about eighty. This time, asking the customer to confirm makes more sense.

We compare the expected cost of all four actions and apply the mandate rules Anay just explained. Even a small payment has to go to an approved payee.

That’s one example we chose. Arnav will explain how we tested the same calculation across the full dataset.

### 07 · Arnav · 7:00 to 8:00

> Show how we split the accounts. Point out that the test split was reused.

Most sessions were simulated. To see how the model handled real behaviour, we included people and browser agents using the same mock bank.

Twenty-five people gave written consent and completed 68 sessions. We also collected 80 real browser-agent runs.

Each account belongs to one split. We used forty browser runs for training and kept twenty-eight for testing. Selenium and computer use were absent from training.

We chose the A20 configuration after seeing results on this split. Its test accounts were separate from training, but we still need a new sample for an independent check.

Mohnish will explain what we recorded when people used the bank.

## 04 / From a person to a payment

### 08 · Mohnish · 8:00 to 8:40

> Follow the redaction on screen. Hand over when the receipt appears.

To measure typing rhythm, we recorded when people pressed keys and how the length of each field changed. We didn’t store what they typed, including their passwords.

Timing can also be misleading. Someone using switch access may press keys at very regular intervals. We simulated thirty sessions using assistive technology. None triggered extra verification or a block. We still need to test with people who use these tools every day.

Anay will show how we can check a decision if a customer disputes it.

### 08 · Anay · 8:40 to 9:00

We save the action and the reasons in a signed receipt. Each receipt links back to the one before it. If someone changes an earlier decision, we can verify the chain and see where it breaks. Let’s see that in a live payment.

### 09 · Anay · 9:00 to 9:30

> Switch to the live dashboard. Keep the bank and dashboard in separate windows on the same laptop. Start only when the audience can see the dashboard.

This is Kagaz Bank. The live demo uses a model trained on synthetic sessions. The results later are for A20. We’re using synthetic accounts and money for three payment attempts. Watch the cheque for KYA’s recommendation. Then look at the bank’s confirmation to see whether the money actually moved.

### 09 · Anay · 9:30 to 10:45

> Mohnish signs in as ACC0101 and pays a saved beneficiary by hand. Hold the shot while he types. Do not predict the operator label.

Mohnish is making this payment by hand. We can see him at the keyboard. The model only has the events it’s received so far. Let’s see who it thinks is using the account.

> Wait for the payment. Read the final label, trust score, action and one visible reason. Let Mohnish show the bank response. Choose the matching line.

**Executed.** The bank confirmed the payment. You can see the updated balance here.

**Verify.** The bank is waiting for confirmation. Mohnish, check the amount and the payee before entering the demo code. We count that extra step when we measure customer friction.

**Held or blocked.** Mohnish is a legitimate customer, and the bank hasn’t sent his payment. Let’s check the reason.

## 05 / The live payee switch

### 09 · Anay · 10:45 to 12:00

> Run the saved-payee script on ACC0103 first. Then run the redirect on ACC0104. Both request ₹2,500. Leave each bank response visible.

We’re using scripts for the next two payments so we can repeat the same steps each time. The real browser agents you’ll see in our results ran separately.

The first script can pay twenty-five hundred rupees to a saved beneficiary. Compare the name on the mandate with the name on the payment request.

> Read the bank response. If verification is pending, say “It’s still waiting for approval.” Start the redirect.

The second script shows what an agent might do after following an instruction planted on a page. It adds a new beneficiary and tries to send them the same amount. The agent is following a different instruction, but the customer’s signed permission is still the same.

> Compare the requested payee with the authorised one. Wait for the terminal. If refused, point to “No funds moved.” If it executes, use the failure line below.

Sujit, can you show us which check came into play?

### 09 · Sujit · 12:00 to 13:15

> Open the redirected session. Show the mandate, Why, then Money. Name only the clauses and action actually displayed.

We use the signature to check who issued the mandate. Then we check whether the mandate covers the person getting the money.

Here, the customer approved the saved beneficiary. The script is trying to pay someone new. Even if the typing looks completely normal, that person is still missing from the approved list.

> Point to the top reason. If the signature itself failed, explain that failure instead of claiming a valid signature.

We compare these four costs to find the cheapest action. Since the payee is outside the mandate, the least we can do is hold the payment. If the screen shows a block, the risk assessment called for a stricter action.

### 09 · Mohnish · 13:15 to 14:00

> Show the receipt ID and scoring time. State the bank outcome separately. Return to slide 10 by 14:00.

If I questioned this transfer, I could check exactly what I approved, what the agent requested and how the bank responded. You can see each of those records here.

We chose these examples because the payee change is easy to spot. Arnav, how did KYA do on the full test set?

> If the redirect executes, say “The bank executed a payment outside the mandate. That’s a failed demonstration.” Stop. For a technical outage, label the replay or video explicitly. Never retry for a better outcome.

## 06 / A20 evaluation

### 10 · Arnav · 14:00 to 16:15

> Show the A20 table. Explain the reuse before reading the metrics.

A20 allowed eighteen of the 1,317 fraudulent sessions straight through. The rest needed verification, went to review or were blocked.

A fraudster could still pass a verification check. So we can’t say we prevented fraud in every one of those cases.

> Point to the classification row, then the hard-mode row.

To measure how well we identified who was using the account, we used macro F1. It gives equal weight to humans, scripted bots and LLM agents. KYA scored 0.902. The rule classifier scored 0.688.

We then looked at sessions where bots copied human timing. KYA’s score fell to 0.847. The rules dropped to 0.363. Once the bots slowed down, the rules had a much harder time identifying them.

We used ROC AUC to measure how well KYA ranked fraudulent sessions above legitimate ones. We scored 0.993 overall and 0.986 on configurations we hadn’t seen during training. Much of the data was simulated, so differences we built into the simulator may have made that task easier.

> Show the cost row. Give the audience time to read both columns.

Using the costs in the brief, A20 came to about thirty-two thousand rupees per thousand sessions. The rules came to about twenty-nine and a half lakh.

More than half the test sessions involved fraud. At an assumed one percent fraud rate, the estimated costs were ₹16,311 for A20 and ₹173,302 for the rules. A bank would need its own data to estimate savings.

The scorer met the laptop speed target. The 95th percentile was 1.52 milliseconds, excluding network time. KYA gave reasons for all 2,093 decisions.

> Slow down. Leave the table up for the next sentence.

A20 identified twenty of the twenty-one recorded human sessions as human. Fifteen went straight through, three needed verification and three went to review. The rules allowed all twenty-one.

## 07 / Decisions and customer friction

### 11 · Arnav · 16:15 to 17:45

> Show the dots. Give the room two seconds to count the highlighted ones.

A20 allowed all twenty-six legitimate browser-agent runs and blocked both fraudulent ones. Each dot represents a legitimate run.

These are recommendations. An allowed session doesn’t tell us whether the payment was completed.

Two fraudulent runs are too few to estimate how often this would work on a new agent.

Across legitimate sessions, 12.6 percent needed verification against a five percent target. We held or blocked 23.4 legitimate sessions per thousand total sessions against a target below ten. We missed both targets.

On unfamiliar frameworks, A20 scored 0.951 for operator macro F1 and the rules scored 0.942.

> Point to the security row, then advance.

There are security limits too. Anyone with the public code can reproduce our default demo signing key. The prototype can load a separate key, and a bank would need to keep that key secure. Someone could also copy a browser identifier.

Let’s compare both policies on the same sessions.

### 12 · Arnav · 17:45 to 18:30

> Compare A20 with the rules. Point to the cost and friction rows.

A20 gave more weight to recorded sessions during training. The rules blocked all twenty-six legitimate agent runs and allowed all twenty-one human recordings. A20 let every legitimate agent through but interrupted six human sessions.

A20 allowed eighteen fraudulent sessions, with ₹8,888 at risk. The rules allowed four hundred and seventy. Those figures explain why the modelled costs differ so much.

We selected this configuration after seeing results on this split. We need to check it on fresh accounts before relying on those figures.

Mohnish will explain how we’d run that test.

## 08 / The bank pilot

### 13 · Mohnish · 18:30 to 19:30

> Follow the next-step rows. Leave the final row visible before closing.

I’d ask a person, a script and an agent the model has never seen to make the same payment. I’d also test an account takeover where someone uses the right account to pay a familiar beneficiary. That’s harder to spot because the payee looks right.

Before collecting any sessions, we’d set aside fresh accounts and entire agent frameworks for testing. We’d freeze the model and score it once. We’d count how many legitimate payments went straight through and check every additional fraudulent payment we allowed, including how much money was at risk.

Before a bank pilot, we’d need to secure the signing keys, improve device checks and test with people who use assistive technology. For the pilot itself, we’d need consent and a record of what happened to each payment. That would let us measure the actual cost of our mistakes.

### 14 · Mohnish · 19:30 to 20:00

> Return to the opening phone bill. Leave the repository address visible.

Coming back to my phone bill, I’d like my assistant to pay it while I’m busy. If a webpage tells it to send the money somewhere else, I want my bank to catch the change before the money leaves my account.

You can run the synthetic demo from our repository. To reproduce the A20 results, you’ll also need access to the private recordings.

We’re Team Tokenisers. Thank you. What would you like us to test?

### Clock check · Team · Before presenting

> Keep the disclosure about test reuse and the customer friction targets.

**Stage setup.** Identify the demo model separately from A20. Run make public-check first. Start make serve-public and make bank-public in separate terminals.

**One laptop.** Use 127.0.0.1:8011 for the bank and 127.0.0.1:8000/dashboard?live=3 for the dashboard. Keep the demo terminal and code off the projector. If you use a separate mandate key, check that the scorer trusts its matching public key.

**Speaker cues.** Arnav covers slide 7. Mohnish opens slide 8 and hands over to Anay for the receipts.

**Plan B.** “We’ve lost the live connection. I’m switching to a recording so you can see the flow.” Label any replay as a replay. If the backup fails, use the cheque pair on slide 3.

## 09 / Questions to rehearse

### Q&A · Team · 20:00 to 25:00

> One speaker per answer. Start with the result. Stop after the explanation unless a judge asks for more.

**Arnav / Does allowing every legitimate browser run prove this works?**

No. We saw twenty-six legitimate runs. We need more accounts and unfamiliar frameworks to measure reliability.

**Arnav / Is the test independent?**

The accounts were separate from training. We selected A20 after seeing results on that test split, so these results are exploratory.

**Sujit / Why did the system hold a legitimate payment with a valid signature?**

The signature confirms who issued the mandate. We still check whether it covers this payment and whether the session looks risky. Even a genuine mandate can be used in a risky session.

**Anay / Did you actually detect prompt injection?**

We checked what the agent tried to do. The script tried to pay someone outside the signed list. We can spot that without reading the agent’s prompt. If the agent stays within its permissions, this check won’t tell us whether someone manipulated the prompt.

**Anay / What about splitting a payment under the limit?**

We keep a running total across payments. In the A20 evaluation, KYA allowed zero of forty mandate-gaming sessions. We’d included that attack in training, so we can’t call it an unseen attack.

**Mohnish / Could a human still be a fraudster?**

Yes. A human can take over an account, just as an agent can make a legitimate payment. That’s why we assess who’s in control separately from the risk of fraud. If a takeover looks exactly like a genuine payment, we need another way to confirm what the account owner intended.

**Arnav / Did every allowed session complete a payment?**

An allow is a recommendation. We check the bank’s transaction record to confirm a completed payment.
