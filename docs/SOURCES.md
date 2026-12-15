# External sources

Every external source cited in the Round 1 abstract (`abstract.html`, `Tokenisers_KYA_Abstract.pdf`), with its URL
and the claim it supports. The numbers match the footnotes in the PDF. We describe our design as "modelled on" or
"inspired by" these documents. None of them is a compliance claim.

| # | Source | URL | What it supports in the abstract |
|---|---|---|---|
| 1 | NPCI, UPI Consolidated Circular v1.0, 18 Sep 2026: §14 AutoPay, §16 Reserve Pay, §17 UPI Circle | https://www.npci.org.in/uploads/UPI_Consolidated_Circular_f9c023a0ef.pdf | The three delegation profiles. AutoPay: per-debit maximum for variable mandates (§14.6) and the ₹15,000 no-AFA threshold for later debits (§14.11 to §14.13). Reserve Pay: one merchant's block, checked and drawn down before each debit (§16.2, §16.4, §16.8). Circle: full delegation within the primary user's limits, with device identifiers validated on each payment (§17.4). |
| 2 | NBSL press release, BHIM goes live with UPI Circle full delegation, 25 Nov 2025 | https://www.npci.org.in/uploads/NBSL_Press_release_BHIM_Goes_Live_with_UPI_Circle_Full_Delegation_Enabling_Authorised_UPI_Payments_within_set_limits_7b308e643d.pdf | The Circle profile's limits: a monthly spending limit up to ₹15,000 and an expiry of up to five years. |
| 3 | RBI, Authentication Mechanisms for Digital Payment Transactions Directions, 2025 (RBI/2025-26/79, 25 Sep 2025) | https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=12898&Mode=0 | Step-up meaning an additional factor of authentication (para 6). Issuers may assess transactions against behavioural and contextual parameters and add checks (para 8), which is where KYA sits. The issuer compensates the customer in full for losses from non-compliance (para 9), which is why the decision receipts keep evidence. |
| 4 | Supreme Court of India, Pragya Prasun and Amar Jain v. Union of India, 2025 INSC 599, 30 Apr 2025 (copy of the judgment) | https://www.verdictum.in/pdf_upload/2025-insc-599-1708300.pdf | Accessibility-safe friction. Direction (xii): digital payment systems must be accessible to persons with disabilities. Direction (xvi): a mechanism for human review, with an officer empowered to override automated rejections. The petition lists 30-second OTP verification as a barrier, which motivates a non-timed step-up. |
| 5 | Agent Payments Protocol (AP2) specification | https://ap2-protocol.org/ap2/specification/ | The mandate token is inspired by AP2 open mandates (constraints for payments made while the human is not present). AP2 mandates and receipts together are what our signed decision receipts are modelled on. Our token uses Ed25519 for simplicity and is not AP2-compliant. |
| 6a | PIB, DPDP Rules 2025 explainer, Nov 2025 | https://static.pib.gov.in/WriteReadData/specificdocs/documents/2025/nov/doc20251117695301.pdf | The Rules were notified with an 18-month phased compliance period; the Act's principles include purpose limitation, data minimisation and storage limitation, which is why events carry no typed text, page content or personal data. |
| 6b | DPDP Rules 2025, secondary copy (not checked against the gazette) | https://dpdpa.com/DPDP_Rules_2025_English_only.pdf | Rule 6(1)(e), keeping logs for one year, as given in this copy. The receipt log is meant to be kept one year on that model; retention and deletion stay with the bank. |
| 7 | Razorpay newsroom, 9 Oct 2025: Razorpay, NPCI and OpenAI launch agentic payments | https://razorpay.com/newsroom/razorpay-npci-and-openai-come-together-to-launch-agentic-payments-ushering-in-ai-driven-commerce-at-national-scale/ | Agent payments on UPI already exist as a pilot, using UPI Reserve Pay and UPI Circle, so the problem is relevant to Indian banks now. |
| 8 | BioCatch, AiRE (Agentic AI Risk Essentials) launch, 10 Nov 2026 | https://www.biocatch.com/press-release/biocatch-launches-agentic-ai-detection | Behavioural detection of human versus agent control already exists commercially. The release does not describe mandate-relative trust, rupee-cost decisions or plain-language reasons, which is the basis for "we did not find a public system that joins them". |

## Other material in the PDF

- Fonts: Anek Latin and Mukta by Ek Type, SIL Open Font License 1.1, vendored in `dashboard/fonts/` with their
  licence files (`OFL-AnekLatin.txt`, `OFL-Mukta.txt`). The PDF embeds them; nothing loads from the network.
- Every number in the abstract comes from the single `make eval` run on the synthetic held-out test split
  (`report/RESULTS.md`, `eval/results.json`). The two cheque-leaf sessions and the ladder on the diagram page are
  the `legit_agent` and `malicious_agent` samples in `dashboard/samples.json`, scored by the saved model.
