import re
from ._log import dprint

# Phrases that signal the assistant is claiming a memory / shared past.
_CLAIM_PATTERNS = [
    # ── originals (unchanged) ──
    r"you (?:mentioned|told me|said|shared)",
    r"i remember (?:you|when|that|our|us|we)",
    r"i recall (?:you|when|that|our|us|we|how)",
    r"(?:last time|earlier|before|previously) you",
    r"you(?:'ve| have) (?:mentioned|told|said)",
    r"as you (?:mentioned|said|told)",
    r"we (?:talked|spoke|discussed|went|did|had|saw|met)",
    r"you and i (?:went|did|had|saw|met|talked|used)",
    r"you used to",
    r"i (?:know|remember) (?:that )?you(?:'re| are| have| had| went| did)",

    # ── NEW: entity-attribute memory claims ──
    r"i (?:remember|recall) \w+(?:'s)? (?:is|was|are|were|has|have|had|lives|lived|works|worked|likes|liked|plays|played|owns|owned)\b",

    # possessive/article-led memory claims
    r"i (?:remember|recall|know) (?:your|his|her|their)\b",
    r"you (?:have|had) (?:a|an|your)\b",

    # article-led memory claims ("I remember the trip", "I recall the marathon")
    r"i (?:remember|recall) the \w+",
]

# ── Denials ──
# "I don't remember that you told me this" contains the words "you told me" but
# claims no memory. A denial covers the text from its negation to the end of its
# clause, so a claim made in another clause of the same sentence still counts.
_ADVERB = r"(?:(?:really|actually|honestly|currently|even|ever|yet|quite|specifically) )*"
_NOT = r"(?:do not|don't|did not|didn't|cannot|can not|can't|could not|couldn't)"

# What is denied must follow directly. "I don't remember the trip you told me
# about" and "I don't remember when you told me" still claim the telling.
_DENIED_CONTENT = (r"(?:(?:that|if|whether|ever) )?"
                   r"(?:you|we|us|any|anything|ever)\b")

_DENIAL_PATTERNS = [
    # "I don't remember / think / know (that) you ..."
    rf"\bi {_ADVERB}{_NOT} {_ADVERB}(?:seem to )?"
    rf"(?:remember|recall|think|believe|know) {_DENIED_CONTENT}",
    # "I'm not sure (if) you ..."
    rf"\bi(?:'m| am) {_ADVERB}(?:not (?:sure|certain|aware)|unsure) {_DENIED_CONTENT}",
    # "I have no memory of you ...", "I don't have any record that you ..."
    rf"\b(?:i have no|i {_NOT} have (?:any|a)|there(?:'s| is) no) "
    rf"(?:memory|memories|record|recollection) (?:of |about )?{_DENIED_CONTENT}",
    # "You haven't told me ...", "You never mentioned ..."
    rf"\byou {_ADVERB}(?:have not|haven't|had not|hadn't|did not|didn't|(?:have |'ve )?never) "
    rf"{_ADVERB}(?:told|tell|mentioned|mention|said|say|shared|share)\b",
    # "We didn't talk about ...", "We never went to ..."
    rf"\b(?:we|you and i) {_ADVERB}(?:have not|haven't|had not|hadn't|did not|didn't|(?:have )?never) "
    rf"{_ADVERB}(?:talked|talk|spoken|spoke|speak|discussed|discuss|gone|went|go|met|meet|seen|saw|see)\b",
]

# Where a clause, and so the reach of a denial, ends.
_CLAUSE_END = re.compile(
    r"[,;:()\u2013\u2014]| - |\b(?:but|however|though|although|yet|because|since|while|whereas|"
    r"when|where|why|how|what|who)\b|\band (?=(?:you|we|i)\b)")

def _fold_apostrophes(text):
    """Typographic to plain apostrophes. Keeps the length, so offsets stay valid."""
    return text.replace("\u2019", "'").replace("\u2018", "'")

def _denied_spans(low):
    """(start, end) offsets of the denied clauses in a lower-cased sentence."""
    spans = []
    for pat in _DENIAL_PATTERNS:
        for m in re.finditer(pat, low):
            end = _CLAUSE_END.search(low, m.end())
            spans.append((m.start(), end.start() if end else len(low)))
    return spans

def _find_claim(low):
    """First claim phrase that is not part of a denial, or None."""
    denied = _denied_spans(low)
    for pat in _CLAIM_PATTERNS:
        for m in re.finditer(pat, low):
            if not any(m.start() < end and start < m.end() for start, end in denied):
                return m.group(0)
    return None

def detect_memory_claims(reply: str):
    """Return list of (matched_phrase, surrounding_sentence) for memory-claims in the reply.
    Denials ("I don't remember that you told me this") are not memory-claims."""
    claims = []
    if not reply:
        return claims
    sentences = re.split(r'(?<=[.!?])\s+', reply)
    for sent in sentences:
        phrase = _find_claim(_fold_apostrophes(sent.lower()))
        if phrase:
            claims.append((phrase, sent.strip()))
    return claims

def _without_denials(sentence):
    """Lower-cased sentence with its denied clauses removed."""
    low = _fold_apostrophes(sentence.lower())
    for start, end in _denied_spans(low):
        low = low[:start] + " " * (end - start) + low[end:]  # keep offsets valid
    return low

def _normalize(text):
    """Lower-case words separated by spaces; "sister's" -> "sisters", "a=b" -> "a b"."""
    text = re.sub(r"['\u2018\u2019]", "", text.lower())
    return re.sub(r"[^a-z0-9]+", " ", text)

# Words that carry no evidence: function words and the claim phrases themselves.
_STOP_WORDS = frozenset(
    "you i me my your we us the a an is are was were that this it to of and "
    "mentioned told said shared remember when last time earlier before previously "
    "have has about used talked spoke discussed as "
    "had did does don dont didnt for from with but not him his her hers she they them "
    "their our its who what where why how there then than been being will would could "
    "should can youre youve ive recall know mention telling saying mentioning".split())

# One shared word is too weak: "allergy = peanuts" does not support "your sister
# loves peanuts". Two from the same entry tie the subject to the detail.
MIN_SHARED_WORDS = 2

def _content_words(text):
    return {w for w in _normalize(text).split() if len(w) > 2 and w not in _STOP_WORDS}

def _word_forms(word):
    """The word plus its possible singulars: allergies -> allergy, boxes -> box."""
    forms = {word}
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        forms.add(word[:-1])
        if word.endswith("ies"):
            forms.add(word[:-3] + "y")
        elif word.endswith(("ses", "xes", "zes", "ches", "shes")):
            forms.add(word[:-2])
    return forms

def _shared_word_count(claim_words, entry_words):
    """Distinct words in common, ignoring simple plurals. Taking the smaller side
    keeps "peanut" and "peanuts" in a claim from counting as two."""
    pairs = [(c, e) for c in claim_words for e in entry_words
             if _word_forms(c) & _word_forms(e)]
    return min(len({c for c, _ in pairs}), len({e for _, e in pairs}))

def claim_is_grounded(claim_sentence: str, memory_texts: list, recent_user_msgs: list):
    """Heuristic: is this memory-claim supported by something in her actual memory
    or recent conversation? True only if a single memory entry or recent message
    shares at least MIN_SHARED_WORDS distinct content words with the claim.
    False means "not shown to be grounded": let the LLM judge decide."""
    if not claim_sentence or not isinstance(claim_sentence, str):
        return True  # nothing to flag
    claim_words = _content_words(_without_denials(claim_sentence))
    if not claim_words:
        dprint(f"[AUDIT] ✓ claim has no concrete words to ground — assuming grounded")
        return True  # nothing concrete claimed — can't flag
    entries = list(memory_texts or []) + list(recent_user_msgs or [])
    best = max((_shared_word_count(claim_words, _content_words(t)) for t in entries), default=0)
    grounded = best >= MIN_SHARED_WORDS
    if grounded:
        dprint(f"[AUDIT] ✓ claim GROUNDED: {best} words shared with one entry")
    else:
        dprint(f"[AUDIT] ⚠️ claim NOT GROUNDED: at most {best} word(s) shared with one entry. "
               f"Claim words: {claim_words}")
    return grounded

def audit_reply(reply: str, memory_texts: list, recent_user_msgs: list):
    """Returns list of claims for the LLM judge: [{'phrase':..., 'sentence':...}].
    A listed claim is not proven false, only not clearly supported by word overlap.
    Empty list = no memory-claim needs checking."""
    dprint(f"\n[AUDIT] ━━━━ AUDITING REPLY for memory-claims")
    ungrounded = []
    # Input validation: tolerate bad/None input gracefully.
    if not reply or not isinstance(reply, str):
        return ungrounded
    memory_texts = list(memory_texts) if memory_texts else []
    recent_user_msgs = list(recent_user_msgs) if recent_user_msgs else []
    claims = detect_memory_claims(reply)
    if not claims:
        dprint(f"[AUDIT] ✓ no memory-claims detected → reply passes tier-1 (free check)")
        return ungrounded

    dprint(f"[AUDIT] Found {len(claims)} memory-claim(s), running tier-1.5 word-overlap check...")
    for phrase, sentence in claims:
        dprint(f"[AUDIT]   Claim: '{phrase}' in '{sentence[:70]}...'")
        if not claim_is_grounded(sentence, memory_texts, recent_user_msgs):
            dprint(f"[AUDIT]   → FLAGGED for tier-2 LLM judge")
            ungrounded.append({"phrase": phrase, "sentence": sentence})
        else:
            dprint(f"[AUDIT]   → passes tier-1.5, accepted")

    if ungrounded:
        dprint(f"[AUDIT] ⚠️ {len(ungrounded)} claim(s) flagged for tier-2 (LLM judge)")
    else:
        dprint(f"[AUDIT] ✅ all claims grounded by tier-1.5")
    return ungrounded
