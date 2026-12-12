"""Offline tests for the retry, fallback and error handling logic.

Run with:  python test_providers.py
"""
import providers
from providers import call_with_fallback, classify, summary_hint, Result

providers.BACKOFF_BASE = 0  # no waiting in tests


class FakeError(Exception):
    def __init__(self, status, msg="error"):
        super().__init__(msg)
        self.status_code = status


def test_classify():
    assert classify(FakeError(401)) == "auth"
    assert classify(FakeError(404)) == "model_not_found"
    assert classify(FakeError(429)) == "rate_limit"
    assert classify(FakeError(503)) == "overloaded"
    assert classify(FakeError(400)) == "bad_request"
    assert classify(TimeoutError("request timed out")) == "network"
    assert classify(providers.EmptyResponse()) == "empty"
    assert classify(ValueError("weird")) == "unknown"


def test_retry_then_success():
    calls = {"n": 0}

    def call(model):
        calls["n"] += 1
        if calls["n"] < 3:
            raise FakeError(503, "overloaded")
        return "answer", 3, 5

    r = call_with_fallback("X", ["m1"], call)
    assert r.ok and r.attempts == 3 and r.model == "m1"


def test_auth_stops_immediately():
    calls = []

    def call(model):
        calls.append(model)
        raise FakeError(401, "invalid api key")

    r = call_with_fallback("X", ["m1", "m2"], call)
    assert r.error_kind == "auth" and calls == ["m1"]


def test_falls_back_to_next_model():
    def call(model):
        if model == "old":
            raise FakeError(404, "model not found")
        return "ok", 1, 1

    r = call_with_fallback("X", ["old", "new"], call)
    assert r.ok and r.model == "new"


def test_all_fail_reports_most_useful_error():
    def call(model):
        raise FakeError(404 if model == "a" else 429)

    r = call_with_fallback("X", ["a", "b"], call)
    assert r.error_kind == "rate_limit"
    assert "a ->" in r.detail and "b ->" in r.detail


def test_empty_response_is_an_error():
    r = call_with_fallback("X", ["m"], lambda m: ("   ", 0, 0))
    assert r.error_kind == "empty"


def test_summary_hint():
    assert summary_hint([Result(name="A", text="x")]) is None
    failed = [Result(name="A", error_kind="rate_limit"), Result(name="B", error_kind="rate_limit")]
    assert "rate limit" in summary_hint(failed)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"{len(tests)} tests passed")