from types import SimpleNamespace

from tools.run_classify import _ledger_lane, _record_llm_cost


class StubDB:
    def __init__(self):
        self.calls = []

    def record_cost(self, **kw):
        self.calls.append(kw)
        return 1


def _result(cost=0.002, i=1000, o=500):
    return SimpleNamespace(cost_usd=cost, input_tokens=i, output_tokens=o)


def test_deepseek_call_writes_ledger_row():
    db = StubDB()
    _record_llm_cost(
        db,
        provider_name="deepseek",
        candidate={"candidate_id": 7, "lane": "web_search"},
        result=_result(),
    )
    assert len(db.calls) == 1
    c = db.calls[0]
    assert c["provider"] == "deepseek"
    assert c["lane"] == "search"
    assert c["candidate_id"] == 7
    assert c["units"] == 1500
    assert abs(c["amount_usd"] - 0.002) < 1e-12
    assert c["run_id"] is None


def test_mock_call_not_written():
    db = StubDB()
    _record_llm_cost(
        db,
        provider_name="mock",
        candidate={"candidate_id": 7, "lane": "inbox"},
        result=_result(),
    )
    assert db.calls == []


def test_lane_mapping():
    assert _ledger_lane("web_search") == "search"
    assert _ledger_lane("inbox") == "inbox"
    assert _ledger_lane("registry") == "registry"
    assert _ledger_lane(None) == "registry"