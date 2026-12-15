"""Build or serve the public synthetic rehearsal model without private recordings."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import json
import os
from pathlib import Path

from generator.dataset import write_dataset
from kya import model

HOME = model.ROOT / "data" / "dev" / "public-rehearsal-v3"
PROFILE = "synthetic-rehearsal-v3"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def public_risk(data):
    from generator.matched_dev import checked_rows, development_manifest
    from kya.checkout import fit_transfer_risk
    train = ((r["meta"], model.decision_prefix(r["events"]))
             for part, r in checked_rows(data, development_manifest(data)) if part == "train")
    risk = fit_transfer_risk(train, [10000]).get(10000)
    if risk is None:
        raise ValueError("insufficient training evidence for direct approvals")
    return risk


def fit_partial(data, fitted):
    """Give each training session unit weight across its observed and masked views."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from eval.dev_direct import views
    from generator.matched_dev import checked_rows, development_manifest

    x, y, weights = [], [], []
    for part, row in checked_rows(data, development_manifest(data)):
        if part != "train":
            continue
        vectors = [v for name, v, _ in views(fitted, row) if name in ("full", "server", "transaction")]
        for vector in vectors:
            x.append(vector)
            y.append(int(row["meta"]["is_fraud"]))
            weights.append(1 / len(vectors))
    return HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, l2_regularization=1,
                                          early_stopping=False, random_state=0).fit(x, y, sample_weight=weights)


def fit_agreement(fitted):
    import copy
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as root:
        other = Path(root) / "development"
        write_dataset(other, seed=918201, scale=.4, development_only=True,
                      assignments_path=other / "no-participants.json")
        context = copy.copy(fitted)
        context.histories = model.load_histories(other / "history.json")
        context.ledgers = model.load_ledgers(other / "history.json")
        context.registry = model.load_registry(other / "registry.json")
        return fit_partial(other, context)


def prepare(home=HOME, *, direct=False):
    """Only create a new output directory. Reuse a previously verified local build."""
    profile = "synthetic-direct" if direct else PROFILE
    if direct:
        home = home.with_name(home.name + "-direct")
    path = home / "model.joblib"
    record = home / "build.json"
    if not home.exists():
        home.mkdir(mode=0o700, parents=True)
        data = home / "synthetic"
        info = write_dataset(data, seed=831641, scale=.4, development_only=True,
                             assignments_path=home / "no-participants.json")
        fitted = model.train_from_data(data, out_path=None)
        risk = public_risk(data)
        fitted.transfer_risk = risk
        fitted.ledger_limit = 3000 if direct else 0
        fitted.info.update(transfer_risk=asdict(risk), ledger_limit=fitted.ledger_limit)
        if not direct:
            fitted.bare_risk = replace(risk, cap=1000)
            fitted.info["bare_risk"] = asdict(fitted.bare_risk)
            fitted.partial_model = fit_partial(data, fitted)
            fitted.partial_limit = 10000
            fitted.agreement_model = fit_agreement(fitted)
            fitted.info.update(partial_limit=fitted.partial_limit, agreement_seed=918201)
        fitted.info["profile"] = profile
        fitted.save(path)
        record.write_text(json.dumps(dict(profile=profile, sessions=info["sessions"],
                                          fingerprint=fitted.info["data_fingerprint"],
                                          sha256=digest(path)), indent=2) + "\n")
    if not record.is_file() or not path.is_file():
        raise ValueError("Incomplete public rehearsal directory. Choose a fresh directory with --work.")
    meta = json.loads(record.read_text())
    if meta["profile"] != profile or digest(path) != meta["sha256"]:
        raise ValueError("Public rehearsal model identity or digest mismatch")
    print(f'{profile} | synthetic sessions {meta["sessions"]} | SHA-256 {meta["sha256"]}', flush=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=HOME, help="new or trusted local rehearsal directory")
    parser.add_argument("--direct", action="store_true", help="fit and use the synthetic ledger profile")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--bank", action="store_true", help="serve the rehearsal bank on loopback port 8011")
    mode.add_argument("--serve", action="store_true", help="serve scoring API on loopback port 8000")
    args = parser.parse_args()
    path = prepare(args.work, direct=args.direct)
    if args.bank:
        import uvicorn
        from mockbank.app import create_app
        from demo.gate import PaymentGate
        log = path.parent / "bank.jsonl"
        bank = create_app(log_path=log, recording=False, gate=PaymentGate(model.KYAModel.load(path), log))
        uvicorn.run(bank, host="127.0.0.1", port=8011)
    elif args.serve:
        import uvicorn
        os.environ["KYA_MODEL"] = str(path)
        os.environ["KYA_RECEIPTS"] = str(path.parent / "receipts" / "decisions.jsonl")
        os.environ["KYA_LIVE_LOG"] = str(path.parent / "bank.jsonl")
        uvicorn.run("kya.api:app", host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
