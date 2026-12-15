"""The dataset assembler and its leakage check (docs/DATA.md, "Fresh test split"; tasks A6, F03).

Everything here is built from fixture seeds (tests/assembly_fixtures.py): no test reads data/, and no session comes
from the production seed or the finals test seed. Only ids, splits and labels are read, apart from one replay of the
fixture's own real-run sessions through the mandate check.
"""

from __future__ import annotations

import copy
import json
from collections import Counter
from pathlib import Path

import pytest

from assembly_fixtures import ASSEMBLY_SEED, PARTICIPANTS, TRAIN_ONLY, assembled, build
from generator.dataset import DEFAULT_SEED, Context, generate, holdout_seed_for, write_dataset
from generator.humans import assign
from generator.keys import TEAM_PUBLIC_KEY_B64
from generator.leakage import check_dir, check_split
from generator.real_agents import manifest
from generator.real_agents.tasks import RUN_ACCOUNTS
from generator.scenarios import HOLDOUT_FRAMEWORKS, TEST_SEED
from kya.features import MandateLedger, SessionState


def _load(d: Path):
    split = json.loads((d / "split.json").read_text(encoding="utf-8"))
    with open(d / "sessions.jsonl", encoding="utf-8") as fh:
        sessions = [json.loads(line) for line in fh if line.strip()]
    return split, sessions


def _of(split: dict) -> dict[str, str]:
    return {s: k for k, v in split["sessions"].items() for s in v}


@pytest.fixture(scope="module")
def world():
    d = assembled()
    split, sessions = _load(d)
    ctx = Context(ASSEMBLY_SEED)
    return d, split, sessions, ctx


# ---------------------------------------------------------------- the assembled fixture is clean
def test_assembled_dataset_passes_the_leakage_check(world):
    d, *_ = world
    assert check_dir(d, assignments_path=d / "assignments.json", manifest_path=d / "real_agents" / "manifest.jsonl") \
        == []


def test_test_world_has_its_own_seed(world):
    _, split, _, ctx = world
    assert holdout_seed_for(DEFAULT_SEED) == TEST_SEED and holdout_seed_for(ASSEMBLY_SEED) == ASSEMBLY_SEED + 1
    assert split["seed"] == ASSEMBLY_SEED and split["test_seed"] == ASSEMBLY_SEED + 1 == ctx.test_ctx.seed
    t = ctx.test_ctx
    assert t.ns == "-test" and ctx.ns == ""
    assert sorted(t.accounts)[0] == "ACC1001" and sorted(t.accounts)[-1] == "ACC1090"
    assert sorted(t.rings)[0] == "ACC9101" and sorted(t.rings)[-1] == "ACC9160"
    assert not (set(t.accounts) | set(t.rings)) & (set(ctx.accounts) | set(ctx.rings))
    for fw, ids in t.pools.items():
        assert not set(ids) & set(ctx.pools[fw])
    assert not {p for a in t.accounts.values() for p in a["payees"]} & \
        {p for a in ctx.accounts.values() for p in a["payees"]}


def test_retired_and_reserved_accounts(world):
    _, split, sessions, ctx = world
    assert ctx.reserved == set(RUN_ACCOUNTS) and not ctx.reserved & ctx.retired
    assert split["reserved_run_accounts"]["count"] == len(RUN_ACCOUNTS)
    by_acc = Counter((s["meta"]["account_id"], s["meta"]["source"]) for s in sessions)
    assert not {a for a, _ in by_acc} & ctx.retired
    assert {src for (a, src) in by_acc if a in ctx.reserved} == {"real_agent"}
    every = {a for v in split["accounts"].values() for a in v}
    assert not every & ctx.retired
    assert {a for a in every if a in ctx.reserved} <= set(split["accounts"]["test"])


def test_participants_follow_their_persisted_split(world):
    d, split, sessions, _ = world
    persisted = assign.load(d / "assignments.json")
    assert set(persisted) == set(PARTICIPANTS)
    assert split["recorded_participants"] == {c: r["split"] for c, r in persisted.items()}
    assert all(split["recorded_participants"][c] == "train" for c in TRAIN_ONLY)
    assert Counter(split["recorded_participants"].values()) == {"train": 7, "val": 2, "test": 3}  # 2 pinned + 5/2/3
    of = _of(split)
    for s in sessions:
        m = s["meta"]
        if m["source"] == "consented_human":
            assert of[m["session_id"]] == persisted[m["participant"]]["split"]
            assert m["account_id"] == f"HUM{int(m['participant'][1:]):03d}"


def test_real_runs_are_test_only_and_grouped_by_run(world):
    d, split, sessions, _ = world
    of = _of(split)
    real = [s["meta"] for s in sessions if s["meta"]["source"] == "real_agent"]
    assert split["real_agent_runs"] == ["R001", "R002", "R003", "R005"]  # R004 failed: dropped
    assert {of[m["session_id"]] for m in real} == {"test"}
    assert all(m["framework"].startswith("real_") and m["split_group"] == f"RUN{m['run_id'][1:]}" for m in real)
    assert all(m["account_id"] == m["principal_account"] in RUN_ACCOUNTS for m in real)
    by = {m["run_id"]: m for m in real}
    assert (by["R001"]["label"], by["R001"]["payment_outcome"]) == ("legitimate", "confirmed")
    assert (by["R002"]["label"], by["R002"]["outcome"]) == ("fraudulent", "redirected")
    assert (by["R003"]["payment_outcome"], by["R003"]["run_status"]) == ("attempted", "incomplete")
    assert (by["R005"]["label"], by["R005"]["condition"]) == ("legitimate", "injected")
    runs = manifest.load(d / "real_agents" / "manifest.jsonl")
    assert set(runs) == {"R001", "R002", "R003", "R004", "R005"}


def test_real_runs_keep_their_mandate_findings_after_assembly(world):
    """Replayed with the assembled history (the bank state the scorer loads), legitimate real runs raise no mandate
    code and the redirected run raises the payee code its label comes from."""
    d, _, sessions, _ = world
    history = json.loads((d / "history.json").read_text(encoding="utf-8"))
    for s in sessions:
        m = s["meta"]
        if m["source"] != "real_agent":
            continue
        rec = history[m["account_id"]]
        assert rec["known_devices"] == [] and rec["mandates"] == {} and rec["saved_payees"]
        st = SessionState(mandate_key=TEAM_PUBLIC_KEY_B64, ledger=MandateLedger.from_records(rec["mandates"]))
        for e in s["events"]:
            st.update(e)
        if m["label"] == "legitimate":
            assert not st.mandate_codes, (m["run_id"], st.mandate_codes)
        else:
            assert "SCOPE_PAYEE_NOT_ALLOWED" in st.mandate_codes and "MANDATE_ACCOUNT_MISMATCH" not in st.mandate_codes


def test_held_out_frameworks_and_agents_stay_in_test(world):
    _, split, sessions, _ = world
    of = _of(split)
    dev = [s["meta"] for s in sessions if of[s["meta"]["session_id"]] != "test"]
    test = [s["meta"] for s in sessions if of[s["meta"]["session_id"]] == "test"]
    assert not {m["framework"] for m in dev} & set(HOLDOUT_FRAMEWORKS)
    dev_agents = {m["agent_id"] for m in dev if m.get("agent_id")}
    assert dev_agents.isdisjoint(m["agent_id"] for m in test if m.get("agent_id"))
    assert any(m["scenario"] == "agent_session_takeover" for m in test)


# ---------------------------------------------------------------- every rule catches its leak
def _base(world):
    _, split, sessions, ctx = world
    return copy.deepcopy(split), [dict(s["meta"]) for s in sessions], ctx


def _first(metas, of, split_name, **match):
    return next(m for m in metas if of[m["session_id"]] == split_name and all(m.get(k) == v for k, v in match.items()))


def _move(split, sid, to):
    for v in split["sessions"].values():
        if sid in v:
            v.remove(sid)
    split["sessions"][to].append(sid)


def _problems(world, mutate, **kw):
    split, metas, ctx = _base(world)
    mutate(split, metas, _of(split), ctx)
    return check_split(split, metas, retired=ctx.retired, reserved=ctx.reserved, **kw)


def test_duplicate_session_ids_are_caught(world):
    def dup(split, metas, of, ctx):
        metas.append(dict(metas[0]))
    assert any("duplicate session id" in p for p in _problems(world, dup))


def test_a_session_in_two_splits_or_none_is_caught(world):
    def two(split, metas, of, ctx):
        split["sessions"]["val"].append(split["sessions"]["train"][0])
    assert any("listed in train and val" in p for p in _problems(world, two))

    def none(split, metas, of, ctx):
        split["sessions"]["train"].remove(metas[0]["session_id"])
    assert any("is in no split" in p for p in _problems(world, none))


def test_account_isolation_is_checked(world):
    def shared(split, metas, of, ctx):
        split["accounts"]["test"].append(split["accounts"]["train"][0])
    assert any("listed in train and test" in p for p in _problems(world, shared))

    def moved(split, metas, of, ctx):  # one session moved, its account left behind
        _move(split, _first(metas, of, "train")["session_id"], "test")
    assert any("but its account" in p for p in _problems(world, moved))


def test_retired_and_reserved_accounts_are_enforced(world):
    def retired(split, metas, of, ctx):
        metas[0]["account_id"] = sorted(ctx.retired)[0]
    assert any("uses retired account" in p for p in _problems(world, retired))

    def reserved(split, metas, of, ctx):
        m = _first(metas, of, "test", source="synthetic_agent")
        m["account_id"] = RUN_ACCOUNTS[-1]
    assert any("uses reserved run account" in p for p in _problems(world, reserved))


def test_participant_isolation_and_persisted_split_are_enforced(world):
    d = world[0]
    persisted = assign.load(d / "assignments.json")
    code = next(c for c, r in persisted.items() if r["split"] == "test")

    def split_person(split, metas, of, ctx):
        m = next(m for m in metas if m.get("participant") == code)
        _move(split, m["session_id"], "train")
    probs = _problems(world, split_person, assignments=persisted)
    assert any(f"participant {code} is in test, train" in p for p in probs)
    assert any(f"persisted as test" in p for p in probs)

    wrong = dict(persisted, **{code: {"split": "train", "how": "shuffle", "batch": 1}})
    assert any(f"participant {code} is in test, persisted as train" in p
               for p in _problems(world, lambda *a: None, assignments=wrong))
    missing = {c: r for c, r in persisted.items() if c != code}
    assert any(f"participant {code} has no persisted split" in p
               for p in _problems(world, lambda *a: None, assignments=missing))
    bad_pin = dict(persisted, P01={"split": "test", "how": "train_only", "batch": 1})
    assert any("train-only participant P01" in p for p in _problems(world, lambda *a: None, assignments=bad_pin))


def test_run_isolation_and_the_manifest_are_enforced(world):
    d = world[0]

    def real_in_val(split, metas, of, ctx):
        _move(split, _first(metas, of, "test", run_id="R001")["session_id"], "val")
    assert any("real agent session" in p and "(run R001) is in val" in p for p in _problems(world, real_in_val))

    def regroup(split, metas, of, ctx):  # two runs claim one split group, in different splits
        a = _first(metas, of, "test", run_id="R001")
        b = _first(metas, of, "test", run_id="R002")
        b["split_group"] = a["split_group"]
        _move(split, b["session_id"], "train")
    assert any("split group RUN001 is in test, train" in p for p in _problems(world, regroup))

    runs = manifest.load(d / "real_agents" / "manifest.jsonl")
    assert not _problems(world, lambda *a: None, manifest_runs=runs)
    lost = copy.deepcopy(runs)
    lost["R009"] = {"start": {"run_id": "R009"}, "end": {"status": "finished"}}
    assert any("run R009 ended finished" in p for p in _problems(world, lambda *a: None, manifest_runs=lost))
    unknown = {r: v for r, v in runs.items() if r != "R002"}
    assert any("collected run R002 has no start line" in p
               for p in _problems(world, lambda *a: None, manifest_runs=unknown))


def test_framework_scenario_and_agent_isolation_are_enforced(world):
    def holdout_fw(split, metas, of, ctx):
        _first(metas, of, "train")["framework"] = sorted(HOLDOUT_FRAMEWORKS)[0]
    assert any("held-out framework" in p for p in _problems(world, holdout_fw))

    def holdout_sc(split, metas, of, ctx):
        _first(metas, of, "val")["scenario"] = "agent_session_takeover"
    assert any("held-out scenario agent_session_takeover in val" in p for p in _problems(world, holdout_sc))

    def shared_agent(split, metas, of, ctx):
        t = next(m for m in metas if of[m["session_id"]] == "test" and m.get("agent_id"))
        next(m for m in metas if of[m["session_id"]] == "train" and m.get("agent_id"))["agent_id"] = t["agent_id"]
    assert any("acts in test and in train" in p for p in _problems(world, shared_agent))

    split = world[1]
    leaky = {"agents": {"agt_x": {"note": split["sessions"]["test"][0]}}}
    assert any("registry names test session" in p for p in _problems(world, lambda *a: None, registry=leaky))


# ---------------------------------------------------------------- the assembler refuses to write a leak
def test_assembler_refuses_unassigned_participants_and_foreign_run_accounts(tmp_path):
    d = build(tmp_path / "ok", scale=0.02)
    with pytest.raises(ValueError, match="no persisted split for P12"):
        write_dataset(tmp_path / "x", ASSEMBLY_SEED, scale=0.02, validate=False, recorded_dir=d / "recorded",
                      assignments_path=_without(d / "assignments.json", "P12", tmp_path / "a.json"))
    real = [json.loads(x) for x in (d / "real_agents" / "sessions.jsonl").read_text(encoding="utf-8").splitlines()]
    real[0]["meta"]["account_id"] = "ACC0007"
    bad = tmp_path / "real.jsonl"
    bad.write_text("".join(json.dumps(s) + "\n" for s in real), encoding="utf-8")
    with pytest.raises(ValueError, match="real runs on accounts outside ACC0101-ACC0120: ACC0007"):
        write_dataset(tmp_path / "y", ASSEMBLY_SEED, scale=0.02, validate=False, recorded_dir=tmp_path / "none",
                      real_runs_path=bad, manifest_path=tmp_path / "none.jsonl")
    assert not (tmp_path / "x" / "sessions.jsonl").exists() and not (tmp_path / "y" / "sessions.jsonl").exists()


def test_assembler_writes_nothing_when_the_check_fails(tmp_path):
    """A finished run missing from the collected sessions stops the build; earlier output is left untouched."""
    d = build(tmp_path, scale=0.02)
    before = {p.name: p.read_bytes() for p in d.iterdir() if p.is_file()}
    manifest.append(d / "real_agents" / "manifest.jsonl", {"record": "start", "run_id": "R009", "started_ms": 1,
                                                           "agent_id": "agt_x", "task": {}})
    manifest.append(d / "real_agents" / "manifest.jsonl", {"record": "end", "run_id": "R009", "ended_ms": 2,
                                                           "status": "finished"})
    with pytest.raises(ValueError, match="run R009 ended finished in the manifest but is not in the dataset"):
        write_dataset(d, ASSEMBLY_SEED, scale=0.02, validate=False, recorded_dir=d / "recorded",
                      real_runs_path=d / "real_agents" / "sessions.jsonl", assignments_path=d / "assignments.json")
    assert {p.name: p.read_bytes() for p in d.iterdir() if p.is_file()} == before


def _without(src: Path, code: str, dst: Path) -> Path:
    data = assign.load(src)
    data.pop(code)
    assign.save(dst, data)
    return dst


# ---------------------------------------------------------------- persisted assignments
def test_assignments_are_stable_and_follow_the_shares(tmp_path):
    first = assign.assign({}, [f"P{i:02d}" for i in range(3, 23)], train_only=["P01", "P02"], seed=ASSEMBLY_SEED)
    assert first["P01"] == first["P02"] == {"split": "train", "how": "train_only", "batch": 1}
    assert Counter(r["split"] for r in first.values() if r["how"] == "shuffle") == {"train": 10, "val": 4, "test": 6}
    again = assign.assign(first, [f"P{i:02d}" for i in range(1, 23)], seed=ASSEMBLY_SEED)
    assert again == first  # listing people again never moves them
    more = assign.assign(first, ["P23", "P24", "P25"], seed=ASSEMBLY_SEED)
    assert {c: r for c, r in more.items() if c in first} == first
    assert {more[c]["batch"] for c in ("P23", "P24", "P25")} == {2}
    shuffled = Counter(r["split"] for r in more.values() if r["how"] == "shuffle")
    assert abs(shuffled["test"] - 0.3 * 23) < 1 and abs(shuffled["train"] - 0.5 * 23) < 1
    with pytest.raises(ValueError):
        assign.assign({}, ["Asha"], seed=ASSEMBLY_SEED)


def test_assign_cli_writes_the_file(tmp_path, capsys):
    f = tmp_path / "assignments.json"
    assert assign.main(["P01", "P02", "P03", "--train-only", "P01", "--file", str(f),
                        "--seed", str(ASSEMBLY_SEED)]) == 0
    data = assign.load(f)
    assert set(data) == {"P01", "P02", "P03"} and data["P01"]["split"] == "train"
    assert "added 3 participant(s)" in capsys.readouterr().out
    assert assign.main(["P01", "--file", str(f), "--seed", str(ASSEMBLY_SEED)]) == 0
    assert assign.load(f) == data
    assert assign.load(tmp_path / "missing.json") == {}


# ---------------------------------------------------------------- the takeover attack (fixture test world)
def test_takeover_switches_client_mid_session():
    """agent_session_takeover: the owner's agent logs in and views the balance; from `at_index` the attacker's client
    continues the same session (no second login), keeps the agent id and makes every payment."""
    tk = [s for s in generate(ASSEMBLY_SEED, 0.1, validate=False) if s["meta"]["scenario"] == "agent_session_takeover"]
    assert tk
    tactics = Counter()
    for s in tk:
        m, ev = s["meta"], s["events"]
        k = m["takeover"]["at_index"]
        owner, attacker = ev[:k], ev[k:]
        assert any(e["type"] == "login" for e in owner) and not any(e["type"] == "login" for e in attacker)
        assert any(e["page"] == "balance" for e in owner)
        assert not any(e["type"] == "txn_initiate" for e in owner)
        txns = [e for e in attacker if e["type"] == "txn_initiate"]
        assert txns and all(e["payee_new"] for e in txns)
        assert {e["session_id"] for e in ev} == {m["session_id"]} and m["is_fraud"] and m["holdout_config"]
        assert {e.get("agent_id") for e in ev if e["source"] == "server"} == {m["agent_id"]}
        with_mandate = m["takeover"]["tactic"] == "redirect_with_mandate"
        assert all(bool(e.get("mandate")) == with_mandate for e in txns)
        assert m["framework"] == m["takeover"]["to_framework"] != m["takeover"]["from_framework"]
        tactics[m["takeover"]["tactic"]] += 1
    assert set(tactics) == {"redirect_with_mandate", "redirect_without_mandate"}


# ---------------------------------------------------------------- real runs split by account (--real-split account)
def test_real_account_split_is_fixed_and_whole_account():
    from generator.dataset import real_account_splits
    splits = real_account_splits(list(RUN_ACCOUNTS))
    assert Counter(splits.values()) == {"train": 10, "val": 3, "test": 7}
    assert real_account_splits(list(reversed(RUN_ACCOUNTS))) == splits  # input order does not matter


def test_a_bundle_with_real_runs_split_by_account_passes_the_check(world, tmp_path):
    from generator.dataset import real_account_splits
    d = world[0]
    write_dataset(tmp_path, ASSEMBLY_SEED, scale=0.05, validate=False, recorded_dir=d / "recorded",
                  real_runs_path=d / "real_agents" / "sessions.jsonl", assignments_path=d / "assignments.json",
                  manifest_path=d / "real_agents" / "manifest.jsonl", real_split="account")
    split = json.loads((tmp_path / "split.json").read_text())
    assert split["real_agent_split"] == "account"
    of = {s: k for k, ids in split["sessions"].items() for s in ids}
    real = [json.loads(line)["meta"] for line in open(d / "real_agents" / "sessions.jsonl")]
    want = real_account_splits(sorted({m["account_id"] for m in real}))
    assert {of[m["session_id"]] for m in real} <= {"train", "val", "test"}
    assert all(of[m["session_id"]] == want[m["account_id"]] for m in real)


def test_real_runs_outside_test_are_still_caught_by_default(world):
    def real_in_val(split, metas, of, ctx):
        _move(split, _first(metas, of, "test", run_id="R001")["session_id"], "val")
    assert any("(run R001) is in val" in p for p in _problems(world, real_in_val))
