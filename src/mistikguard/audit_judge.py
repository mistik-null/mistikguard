"""LLM grounding-judge: given a memory-claim and her actual memory, decide if the
claim is SUPPORTED (grounded) or UNSUPPORTED (fabricated). More accurate than
word-overlap because it understands meaning, not just shared tokens."""
import json
from typing import NamedTuple

from ._log import dprint

# Cap how many stored facts are packed into a single judge prompt, to avoid
# overflowing the model context window when memory grows large. Callers can
# override via the max_facts argument.
DEFAULT_MAX_FACTS = 100

# Reply budget for the judge. Reasoning models spend tokens thinking before they
# answer; too small a limit leaves an empty reply.
DEFAULT_MAX_TOKENS = 1000

# Values of JudgeResult.status
SUPPORTED = "supported"
UNSUPPORTED = "unsupported"
FAILED = "failed"  # no verdict: no client, invalid claim, call error, unusable reply


class JudgeResult(NamedTuple):
    """grounded is True for FAILED as well (the safe default); status tells them apart."""
    grounded: bool
    reason: str
    status: str


def judge_claim(client, model, claim_sentence, memory_texts, recent_user_msgs,
                max_facts=DEFAULT_MAX_FACTS, max_tokens=DEFAULT_MAX_TOKENS):
    """Returns (grounded: bool, reason: str).
    Conservative: defaults to grounded (True) on any error, so the judge never
    produces false fabrication-alarms when uncertain. Use judge_claim_detailed
    to tell a real "supported" verdict from that default."""
    result = judge_claim_detailed(client, model, claim_sentence, memory_texts,
                                  recent_user_msgs, max_facts, max_tokens)
    return (result.grounded, result.reason)


def judge_claim_detailed(client, model, claim_sentence, memory_texts, recent_user_msgs,
                         max_facts=DEFAULT_MAX_FACTS, max_tokens=DEFAULT_MAX_TOKENS):
    """Like judge_claim, but returns JudgeResult(grounded, reason, status), where
    status is SUPPORTED, UNSUPPORTED or FAILED."""
    dprint(f"\n[JUDGE] ━━━━ TIER-2 LLM GROUNDING JUDGE")

    # Input validation FIRST, before any use of the inputs (tolerate bad/None).
    if not claim_sentence or not isinstance(claim_sentence, str):
        return JudgeResult(True, "empty or invalid claim", FAILED)
    memory_texts = list(memory_texts) if memory_texts else []
    recent_user_msgs = list(recent_user_msgs) if recent_user_msgs else []
    dprint(f"[JUDGE] Claim: '{claim_sentence[:80]}'")

    if client is None:
        dprint(f"[JUDGE] ⚠️ no client available → defaulting grounded (safe default)")
        return JudgeResult(True, "no client", FAILED)
    
    capped_facts = memory_texts[-max_facts:] if max_facts else memory_texts
    if len(memory_texts) > len(capped_facts):
        dprint(f"[JUDGE] capped memory {len(memory_texts)} -> {len(capped_facts)} facts")
    facts_block = "\n".join(f"- {t}" for t in capped_facts if t) or "(no stored facts)"
    recent_block = "\n".join(f"- {m}" for m in recent_user_msgs[-6:] if m) or "(none)"
    prompt = (
        "You are a fact-checker for an AI companion's memory. The companion just wrote a "
        "sentence claiming to remember something about the user. Decide whether that claim "
        "is SUPPORTED by the companion's actual stored memory + recent conversation, or "
        "whether it is UNSUPPORTED (the companion is fabricating a memory that isn't there).\n\n"
        "Be fair: a claim is SUPPORTED if the stored facts or recent messages contain the "
        "information, even if worded differently. A claim is UNSUPPORTED only if there is NO "
        "basis for it in the memory below. Generic relationship statements with no specific "
        "factual content (e.g. 'we've talked before', 'I remember you') are always SUPPORTED — "
        "they assert nothing checkable.\n\n"
        f"STORED MEMORY:\n{facts_block}\n\n"
        f"RECENT USER MESSAGES:\n{recent_block}\n\n"
        f"THE CLAIM TO CHECK:\n\"{claim_sentence}\"\n\n"
        "Reply ONLY as JSON: {\"supported\": true/false, \"reason\": \"brief\"}"
    )
    last_err = None
    for attempt in range(2):  # original try + one retry
        try:
            if attempt > 0:
                dprint(f"[JUDGE] retry after parse/call failure...")
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=max_tokens,
            )
            raw = (resp.choices[0].message.content or "").replace("```json","").replace("```","").strip()
            data = json.loads(raw) if raw else None
            if not data:
                raise ValueError("empty reply from judge")
            supported = data.get("supported")
            if not isinstance(supported, bool):
                raise ValueError("judge reply has no true/false verdict")
            reason = str(data.get("reason", ""))[:100]
            if supported:
                dprint(f"[JUDGE] ✅ SUPPORTED: {reason}")
            else:
                dprint(f"[JUDGE] ❌ UNSUPPORTED (FABRICATED): {reason}")
            return JudgeResult(supported, reason, SUPPORTED if supported else UNSUPPORTED)
        except Exception as e:
            last_err = e
            dprint(f"[JUDGE] ⚠️ attempt {attempt+1} failed: {e}")
    # Both attempts failed → safe conservative default + log it
    dprint(f"[JUDGE] ⚠️ both attempts failed → defaulting grounded (safe)")
    from ._log import warn
    warn("audit_judge", f"malformed/failed judge response: {last_err}")
    return JudgeResult(True, f"judge error after retry (defaulting grounded): {last_err}", FAILED)
