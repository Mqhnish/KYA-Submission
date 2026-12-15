import pytest
from nacl.signing import SigningKey

from kya.mandate import public_key_b64
from kya.registry import REASON_TEXT, AgentRegistry, explain

K1 = SigningKey(bytes(range(32)))
K2 = SigningKey(bytes(range(1, 33)))


def make():
    reg = AgentRegistry()
    reg.add_operator("SyntheticShopCo")
    reg.register("shop-1", K1.verify_key, "SyntheticShopCo", "browser-use")
    reg.register("rogue-1", K2.verify_key, "UnknownOps", "custom")
    return reg


def test_provenance_ok_and_failures():
    reg = make()
    assert reg.check_provenance("shop-1", K1.verify_key) == []
    assert reg.check_provenance("shop-1", public_key_b64(K1)) == []
    assert reg.check_provenance("shop-1") == []
    assert reg.check_provenance("shop-1", K2.verify_key) == ["AGENT_KEY_MISMATCH"]
    assert reg.check_provenance("shop-1", operator="Other") == ["AGENT_OPERATOR_MISMATCH"]
    assert reg.check_provenance("rogue-1") == ["AGENT_OPERATOR_UNKNOWN"]
    assert reg.check_provenance("ghost") == ["AGENT_UNKNOWN"]
    assert reg.check_provenance(None) == ["AGENT_UNDECLARED"]
    reg.revoke("shop-1")
    assert reg.check_provenance("shop-1", K2.verify_key) == ["AGENT_REVOKED", "AGENT_KEY_MISMATCH"]


def test_reputation_updates_from_outcomes():
    reg = make()
    assert reg.reputation("shop-1") == 0.5
    assert reg.reputation("ghost") == 0.5
    for _ in range(3):
        reg.record_outcome("shop-1", "legit")
    assert reg.reputation("shop-1") == pytest.approx(4 / 5)
    reg.record_outcome("shop-1", False)
    assert reg.reputation("shop-1") == pytest.approx(4 / 6)
    for _ in range(5):
        reg.record_outcome("rogue-1", "fraud")
    assert reg.reputation("rogue-1") == pytest.approx(1 / 7)
    assert "AGENT_LOW_REPUTATION" in reg.check_provenance("rogue-1")
    assert reg.record_outcome("ghost", "fraud") == 0.5  # unknown agents are ignored
    with pytest.raises(ValueError):
        reg.record_outcome("shop-1", "maybe")


def test_low_reputation_needs_evidence():
    reg = make()
    reg.record_outcome("shop-1", "fraud")
    reg.record_outcome("shop-1", "fraud")
    assert reg.reputation("shop-1") < 0.3
    assert reg.check_provenance("shop-1") == []  # only 2 outcomes, below min_outcomes


def test_reregister_keeps_history_and_rekeys():
    reg = make()
    reg.record_outcome("shop-1", "legit")
    reg.register("shop-1", K2.verify_key, "SyntheticShopCo", "browser-use")
    assert reg.agents["shop-1"].good == 1
    assert reg.check_provenance("shop-1", K2.verify_key) == []


def test_round_trip_json(tmp_path):
    reg = make()
    reg.record_outcome("shop-1", "legit")
    reg.revoke("rogue-1")
    path = tmp_path / "reg.json"
    reg.save(str(path))
    back = AgentRegistry.load(str(path))
    assert back.to_dict() == reg.to_dict()
    assert back.check_provenance("rogue-1") == reg.check_provenance("rogue-1")


def test_deterministic_and_texts():
    a, b = make(), make()
    assert a.to_dict() == b.to_dict()
    for code, text in REASON_TEXT.items():
        assert explain(code) == text and text.endswith(".")
