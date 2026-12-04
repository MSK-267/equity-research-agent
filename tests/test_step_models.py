"""The step log must tag each LLM step with the model that answered *that* step."""
import agent.gemini_client as gc
import agent.orchestrator as orch


def test_model_tag_belongs_to_the_step_that_used_it(monkeypatch):
    monkeypatch.setattr(gc, "reset_token_ledger", lambda: None, raising=False)
    monkeypatch.setattr(gc, "get_token_summary", lambda: {"total_tokens": 0, "call_count": 0}, raising=False)
    monkeypatch.setattr(orch, "PIPELINE", ["FETCH_MACRO", "IDENTIFY_PEERS", "FETCH_MACRO"])
    monkeypatch.setattr(orch, "get_macro_snapshot", lambda: {})
    monkeypatch.setattr(orch, "get_risk_free_rate", lambda: 0.04)
    monkeypatch.setattr(orch, "get_company_info",
                        lambda t: {"name": "X", "sector": "Tech", "industry": "Software"})

    def fake_peers(name, sector, industry):
        gc.last_used_model = "gemini-3-flash"
        return ["AAA", "BBB"]

    monkeypatch.setattr(orch, "identify_peers_via_gemini", fake_peers)
    gc.last_used_model = "model-from-an-earlier-request"

    events = []
    orch.run_analysis("TEST", progress_callback=lambda s, a, r, m=None: events.append((s, a, m)))

    assert events == [
        (1, "FETCH_MACRO", None),          # stale model from an earlier request is not shown
        (2, "IDENTIFY_PEERS", None),       # start: model not known yet
        (2, "IDENTIFY_PEERS", "gemini-3-flash"),  # finish: the model that answered
        (3, "FETCH_MACRO", None),          # not inherited by the next step
    ]
