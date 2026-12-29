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


# ---- Grounding: two distinct content words from ONE memory entry ----

@pytest.mark.parametrize("claim, memory", [
    ("You told me your sister loves peanuts.", ["allergy = peanuts"]),
    # the two words must come from the same entry, not from unrelated ones
    ("You told me your sister loves peanuts.", ["allergy = peanuts", "sister = Olia"]),
    # function words are not evidence
    ("You told me about dinner with them for Easter.", ["User was out with them for work"]),
    # one word in two forms is still one word
    ("You said peanuts, peanut butter, everything.", ["allergy = peanuts"]),
])
def test_weak_overlap_is_flagged_for_the_judge(claim, memory):
    assert [f["sentence"] for f in audit.audit_reply(claim, memory, [])] == [claim]
    assert len(audit.audit_reply(claim, [], memory)) == 1       # same for recent messages


@pytest.mark.parametrize("claim, memory", [
    ("You told me about your peanut allergy.", ["allergy = peanuts"]),
    ("You told me about your peanut allergy.", ["allergy=peanuts"]),
    ("You told me about your peanut-allergy.", ["allergy = peanuts"]),
    ("You mentioned your allergies to peanuts.", ["peanut allergy"]),
    ("You mentioned the boxes of peaches.", ["User keeps a peach box"]),
    ("You mentioned your horse movies.", ["User films horses for a movie"]),
])
def test_two_shared_words_ground_a_claim_across_simple_plurals(claim, memory):
    assert audit.audit_reply(claim, memory, []) == []
    assert audit.audit_reply(claim, [], memory) == []


# ---- Ordinary sentences, questions and conditionals are not memory-claims ----

@pytest.mark.parametrize("reply", [
    "You have a few options: almonds or apples.",
    "You have a lovely way of putting things.",
    "Before you start, preheat the oven.",
])
def test_ordinary_sentence_is_not_a_claim(reply):
    assert audit.detect_memory_claims(reply) == []


@pytest.mark.parametrize("reply", [
    "Have you told me your name?",
    "Sorry, have you ever mentioned a sister?",
    "What have you told me about your job?",
    "Have you told me you used to dance?",
    "Have we met?",
    "Do I remember you?",
])
def test_question_about_the_past_is_not_a_claim(reply):
    assert audit.detect_memory_claims(reply) == []


@pytest.mark.parametrize("reply", [
    "If you told me your sister's name, I could remember it.",
    "I could remember it if you told me your sister's name.",
    "If you had told me you used to dance, I would know.",
    "I wonder whether you mentioned a sister.",
    "If you had a dog, you would walk more.",
])
def test_conditional_is_not_a_claim(reply):
    assert audit.detect_memory_claims(reply) == []


@pytest.mark.parametrize("reply", [
    "I remember you have a dog.",
    "You told me you have a brother.",
    "Before, you said you live in Rome.",
    "If I'm right, you told me you live in Rome.",
    "You told me you moved to Rome, didn't you?",
    "You told me you moved to Rome?",
    "Before you moved, you told me you live in Rome.",
    "Have you told me your name, or was it Olia, as you said?",
    "Do you remember when you told me about Rome?",             # presupposes telling
    "Why did you tell me you used to dance?",
    "How is the dog you told me about?",
    "If you told me your name, I forgot it, but you said you live in Rome.",
    "If you remember, you told me you live in Rome.",
    "If you remember you told me you live in Rome.",
    "Not only have you told me about Rome, you said you live there.",
])
def test_real_claims_survive_the_narrowing(reply):
    assert [f["sentence"] for f in audit.audit_reply(reply, [], [])] == [reply]
    assert len(audit.audit_reply(reply, ["User likes tea"], [])) == 1


def test_words_in_a_conditional_do_not_ground_the_other_claim():
    reply = "If you told me about your peanut allergy, fine, but you said Olia dances."
    assert len(audit.audit_reply(reply, ["User has a peanut allergy"], [])) == 1
