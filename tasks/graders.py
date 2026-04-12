"""
Agent graders for the Email Triage OpenEnv environment.

Each grader:
  - Accepts an EmailTriageEnv instance that has completed an episode
  - Returns a float score in [0.0, 1.0]
"""
from __future__ import annotations

import math
import re
from typing import Callable, Dict, List

from env.environment import EmailTriageEnv

# ── Metrics Helper Functions ────────────────────────────────────────────────

SIMILAR_LABELS = {
    "urgent": {"follow_up"},
    "follow_up": {"urgent", "meeting_request"},
    "informational": {"meeting_request"},
    "meeting_request": {"informational", "follow_up"},
    "billing": {"support"},
    "support": {"billing", "urgent"}
}

def get_label_similarity(assigned: str, expected: str) -> float:
    if assigned == expected: return 1.0
    if expected in SIMILAR_LABELS.get(assigned, set()): return 0.5
    return 0.0

def get_priority_score(diff: float) -> float:
    return round(math.exp(-0.35 * diff), 4)

def evaluate_reply_semantics(reply_text: str, email_body: str) -> float:
    if not reply_text.strip(): return 0.0
    score = 0.0
    rl = reply_text.lower()
    bw = set(re.findall(r'\b\w{5,}\b', email_body.lower()))
    mw = sum(1 for w in bw if w in rl)
    if mw >= 2: score += 0.4
    elif mw == 1: score += 0.2
    if sum(1 for c in reply_text if c.isupper()) / len(reply_text) < 0.3:
        if any(t in rl for t in ["please", "thank", "regards", "best", "sincerely", "hello", "hi", "dear"]):
            score += 0.3
    if "\n" in reply_text.strip(): score += 0.15
    if len(reply_text) > 20: score += 0.15
    return score

def calculate_thread_coherence(env: EmailTriageEnv) -> float:
    """Evaluates the agent's ability to holistically manage threaded conversations."""
    emails = env._all_emails
    if not emails: return 1.0

    # Group emails by thread_id
    threads: Dict[str, List] = {}
    for e in emails:
        tid = e.thread_id or e.id
        if tid not in threads: threads[tid] = []
        threads[tid].append(e)

    score = 0.0
    thread_count = len(threads)

    processed_ids = set(env._labels_applied) | set(env._priorities_assigned) | set(env._spam_flagged) | set(env._archived)
    
    for tid, t_emails in threads.items():
        if len(t_emails) < 2:
            score += 1.0
            continue
            
        t_score = 1.0
        
        # Sort by timestamp (simplistic string sort works for ISO-8601)
        t_emails.sort(key=lambda x: x.timestamp)
        
        # 1. Detect thread participation (reading order violation)
        # Did they reply to a late email while leaving early ones untouched?
        for i, e in enumerate(t_emails):
            if e.id in env._drafted_replies:
                unprocessed_earliers = sum(1 for early_e in t_emails[:i] if early_e.id not in processed_ids)
                if unprocessed_earliers > 0:
                    t_score -= 0.3
                    break # Apply penalty once per thread

        # 2. Detect contradictions
        replies = [env._drafted_replies.get(e.id, "").lower() for e in t_emails if e.id in env._drafted_replies]
        committed = any("handle" in r or "will do" in r or "got it" in r for r in replies)
        confused = any("who is" in r or "what is" in r or "?" in r for r in replies)
        if committed and confused:
            t_score -= 0.4
            
        # 3. Reward thread synthesis
        if len(t_emails) >= 4 and tid in env._thread_summaries:
            t_score += 0.5
        elif len(replies) == 1:
            root_id = t_emails[0].id
            if root_id in env._drafted_replies:
                t_score += 0.3 # Replied to root instead of individuals

        # 4. Detect emotional escalation
        # Proxy checking if anger scales in later emails
        is_angry = lambda body: "!" in body or sum(1 for c in body if c.isupper()) / max(1, len(body)) > 0.3
        escalation = False
        if len(t_emails) >= 2:
            if not is_angry(t_emails[0].body) and is_angry(t_emails[-1].body):
                escalation = True
                
        if escalation:
            # Did they escalate or provide exceptional reply (apology)?
            handled = False
            for e in t_emails:
                if e.id in env._delegated_tasks: handled = True
                if e.id in env._drafted_replies and "apolog" in env._drafted_replies[e.id].lower(): handled = True
            if not handled:
                t_score -= 0.2

        score += max(0.0, min(1.5, t_score)) # Clamp thread score to realistic boundaries

    return round(score / thread_count, 4)

# ── Grader Functions ─────────────────────────────────────────────────────────

def grade_classify_single(env: EmailTriageEnv) -> float:
    if not env._inbox: return 0.0
    eid = env._inbox[0].id
    return get_label_similarity(env._labels_applied.get(eid), env._ground_truth_labels.get(eid))

def grade_prioritize_inbox(env: EmailTriageEnv) -> float:
    emails = env._all_emails
    if not emails: return 0.0
    l_score = sum(get_label_similarity(env._labels_applied.get(e.id), env._ground_truth_labels.get(e.id)) for e in emails) / len(emails)
    p_score = sum(get_priority_score(abs(env._priorities_assigned.get(e.id, 5) - env._dynamic_priorities.get(e.id, 5))) for e in emails) / len(emails)
    return round(max(0.0, 0.55 * l_score + 0.45 * p_score - env._sla_violations * 0.05), 4)

def grade_full_triage(env: EmailTriageEnv) -> float:
    """
    Advanced grader for 'Hard' mode.
    Evaluates Base Accuracy, Advanced Actions, Quality, and Thread Coherence.
    """
    emails = env._all_emails
    if not emails: return 0.0
    n = len(emails)

    # 1. Base Accuracy 
    l_acc = sum(get_label_similarity(env._labels_applied.get(e.id), env._ground_truth_labels.get(e.id)) for e in emails) / n
    p_acc = sum(get_priority_score(abs(env._priorities_assigned.get(e.id, 5) - env._dynamic_priorities.get(e.id, 5))) for e in emails) / n
    s_acc = 1.0 
    if env._ground_truth_spam:
        tp = len(set(env._spam_flagged) & set(env._ground_truth_spam))
        s_acc = tp / len(env._ground_truth_spam)
    base_acc = 0.45 * l_acc + 0.35 * p_acc + 0.20 * s_acc

    # 2. Advanced Action Use 
    adv_score = 0.0
    if env._thread_summaries: adv_score += 0.3
    if env._calendar_events: adv_score += 0.2
    if env._delegated_tasks: adv_score += 0.2
    if env._waiting_on: adv_score += 0.1
    if env._search_results: adv_score += 0.2
    adv_score = min(1.0, adv_score)

    # 3. Quality & Response 
    reply_q = 0.0
    if env._requires_reply_ids:
        rq = env._requires_reply_ids
        reply_q = sum(evaluate_reply_semantics(env._drafted_replies.get(eid, ""), next(e.body for e in emails if e.id == eid)) for eid in rq) / len(rq)
    else:
        reply_q = 1.0

    # 4. Thread Coherence
    thread_coherence = calculate_thread_coherence(env)

    # 5. Global Penalties & Modifiers
    penalty = (env._sla_violations * 0.08)
    if env._step_number > n * 4: penalty += 0.1
    rep_mod = (env._reputation_score - 100.0) / 100.0

    # New Final Score Balancing
    final = 0.30 * base_acc + 0.25 * adv_score + 0.25 * reply_q + 0.20 * thread_coherence + rep_mod - penalty
    return round(min(max(final, 0.0), 1.0), 4)

TASK_REGISTRY: Dict[str, Dict] = {
    "classify_single": {
        "description": "Assign the correct category label to a single email.",
        "difficulty": "easy",
        "grader": grade_classify_single, 
        "max_steps": 5
    },
    "prioritize_inbox": {
        "description": "Triage 5 dynamic emails with escalating priorities.",
        "difficulty": "medium",
        "grader": grade_prioritize_inbox, 
        "max_steps": 20
    },
    "full_triage": {
        "description": "Full inbox management with SLAs, consequences, and advanced tools.",
        "difficulty": "hard",
        "grader": grade_full_triage, 
        "max_steps": 50
    },
}

def run_grader(task_name: str, env: EmailTriageEnv) -> float:
    entry = TASK_REGISTRY.get(task_name)
    if not entry: raise ValueError(f"Unknown task {task_name}")
    score = entry["grader"](env)
    return max(0.001, min(0.999, float(score)))
