"""Tests for the LLM judge: token limit, empty replies, and telling a real
"supported" verdict from the safe default used when the judge fails."""
from types import SimpleNamespace

import pytest
from mistikguard import audit_judge


class FakeClient:
    """Stands in for the network: replays canned replies and records requests."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])


SUPPORTED = '{"supported": true, "reason": "in memory"}'
UNSUPPORTED = '{"supported": false, "reason": "not in memory"}'
ARGS = ("m", "You told me your sister dances", ["User has a sister"], [])


def test_token_limit_defaults_to_1000():
    client = FakeClient(SUPPORTED)
    audit_judge.judge_claim(client, *ARGS)
    assert client.requests[0]["max_tokens"] == 1000


def test_token_limit_can_be_overridden():
    client = FakeClient(SUPPORTED)
    audit_judge.judge_claim(client, *ARGS, max_tokens=4000)
    assert client.requests[0]["max_tokens"] == 4000


@pytest.mark.parametrize("empty", [None, "", "  \n", "```json\n```", "{}"])
def test_empty_reply_is_a_failure(empty):
    result = audit_judge.judge_claim_detailed(FakeClient(empty, empty), *ARGS)
    assert result.status == audit_judge.FAILED
    assert result.grounded is True              # the safe default is unchanged
    assert "empty reply" in result.reason


def test_empty_reply_is_retried():
    client = FakeClient("", UNSUPPORTED)
    result = audit_judge.judge_claim_detailed(client, *ARGS)
    assert result == (False, "not in memory", audit_judge.UNSUPPORTED)
    assert len(client.requests) == 2


@pytest.mark.parametrize("reply, expected", [
    (SUPPORTED, (True, "in memory", "supported")),
    (UNSUPPORTED, (False, "not in memory", "unsupported")),
])
def test_detailed_result_reports_the_verdict(reply, expected):
    assert audit_judge.judge_claim_detailed(FakeClient(reply), *ARGS) == expected


@pytest.mark.parametrize("bad", ["not json", '{"reason": "no verdict"}',
                                 '{"supported": "false"}', RuntimeError("timeout")])
def test_no_usable_verdict_is_a_failure_not_supported(bad):
    result = audit_judge.judge_claim_detailed(FakeClient(bad, bad), *ARGS)
    assert (result.grounded, result.status) == (True, audit_judge.FAILED)


def test_missing_client_or_claim_is_a_failure_not_supported():
    assert audit_judge.judge_claim_detailed(None, *ARGS).status == audit_judge.FAILED
    assert audit_judge.judge_claim_detailed(FakeClient(), "m", "", [], []).status == audit_judge.FAILED


@pytest.mark.parametrize("replies, grounded", [
    ((SUPPORTED,), True), ((UNSUPPORTED,), False), (("", ""), True)])
def test_judge_claim_still_returns_a_plain_pair(replies, grounded):
    result = audit_judge.judge_claim(FakeClient(*replies), *ARGS)
    assert type(result) is tuple and len(result) == 2
    assert result[0] is grounded and isinstance(result[1], str)
