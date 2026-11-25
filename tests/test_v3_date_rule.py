import json

from scout.classify import classify_candidate
from scout.llm import LLMResult

TEXT = "The Minister adopted Decision 123 on 5 May 2026."
EVID = "The Minister adopted Decision 123 on 5 May 2026."


class FakeProvider:
    name = "deepseek"
    model = "deepseek-chat"

    def __init__(self, payload):
        self.payload = payload

    def complete_json(self, system, user):
        return LLMResult(
            raw_text=json.dumps(self.payload),
            parsed=self.payload,
            model=self.model,
            input_tokens=100,
            output_tokens=50,
            estimated_cost=0.001,
        )


def _payload(**over):
    base = {
        "is_adopted_instrument": True,
        "adoption_evidence": EVID,
        "criteria_met": [1],
        "exclusion_triggered": None,
        "temporal_ok": None,
        "in_scope_country": True,
        "rationale": "Adopted decision.",
        "confidence": "Medium",
    }
    base.update(over)
    return base


def _run(payload):
    return classify_candidate(
        candidate_id=1,
        text=TEXT,
        source_country="Cambodia",
        source_name="s",
        provider=FakeProvider(payload),
        prompt_template={
            "version": "pass1_v3",
            "system": "{temporal_scope} {criteria} {exclusions} {adoption_test}",
            "user": "{article_text}",
        },
        schema={"temporal_scope": "", "criteria": ["c1"]},
        rubrics={"exclusions": [], "adoption_test": ""},
        llm_cfg={"min_text_chars": 1, "max_chars_per_article": 10000},
    )


def test_undated_adopted_passes_with_blank_date_and_flag():
    r = _run(_payload(temporal_ok=None))
    assert r.passed is True
    assert r.reason == "passed"
    assert r.date_unknown is True
    assert r.raw_json["pipeline_verdict"]["date_unknown"] is True


def test_stated_pre_2026_date_still_fails():
    r = _run(_payload(temporal_ok=False))
    assert r.passed is False
    assert r.reason == "temporal_not_ok"
    assert r.date_unknown is False