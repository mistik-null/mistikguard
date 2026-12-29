"""Tests for tier-1 claim detection (denials) and tier-1.5 word grounding."""
import pytest
from mistikguard import memory_audit as audit


# ---- Denials: honestly NOT remembering is not a memory-claim ----

@pytest.mark.parametrize("reply", [
    "I don't remember that you told me this.",
    "I don\u2019t remember that you told me this.",      # typographic apostrophe
    "I do not recall if you mentioned a sister.",
    "I can't really remember whether we discussed Rome.",
    "I don't think you told me your sister's name.",
    "I'm not sure you mentioned a sister.",
    "You haven't told me your sister's name.",
    "You haven't told me that you have a sister.",
    "You never told me you have a sister.",
    "I know you haven't told me your sister's name.",
    "I have no memory of you saying that.",
    "I have no memory of you saying you used to dance.",
    "I don't have any record that you told me about Rome.",
    "We didn't talk about your sister.",
])
def test_honest_denial_is_not_flagged(reply):
    assert audit.detect_memory_claims(reply) == []
    assert audit.audit_reply(reply, [], []) == []


@pytest.mark.parametrize("reply, phrase", [
    ("I don't remember your job, but you told me your sister loves jazz.", "you told me"),
    ("I don't remember that you told me this, but you said your sister dances.", "you said"),
    ("I don't remember you telling me that and you mentioned a trip to Rome.", "you mentioned"),
    ("You haven't told me her name, but I remember your sister dances.", "i remember you"),
    ("I have no memory of you saying that; you told me your sister dances.", "you told me"),
    ("You told me your sister dances, but I don't remember her name.", "you told me"),
])
def test_denial_does_not_hide_a_claim_in_the_same_sentence(reply, phrase):
    assert audit.detect_memory_claims(reply) == [(phrase, reply)]
    assert len(audit.audit_reply(reply, [], [])) == 1


@pytest.mark.parametrize("reply", [
    "You told me you don't like jazz.",                         # negated content
    "I remember you never liked jazz.",
    "I haven't forgotten that you told me about Rome.",         # double negative
    "I don't remember when you told me about Rome.",            # presupposes telling
    "I don't remember the trip you told me about.",
    "I don't remember that trip you told me about.",
    "Haven't you told me you have a sister?",
    "You didn't just tell me about Rome, you told me about Oslo.",
])
def test_negation_that_does_not_deny_the_memory_is_still_a_claim(reply):
    assert len(audit.detect_memory_claims(reply)) == 1


def test_words_in_a_denied_clause_do_not_ground_the_other_claim():
    reply = ("I don't remember you telling me about your peanut allergy, "
             "but you told me your sister dances.")
    assert len(audit.audit_reply(reply, ["User has a peanut allergy"], [])) == 1


def test_overlapping_denials_do_not_swallow_the_next_clause():
    reply = ("I don't think you never told me about Rome or Oslo or Paris, "
             "but you said Olia dances.")
    assert len(audit.audit_reply(reply, [], [])) == 1
