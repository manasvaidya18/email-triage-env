"""
Agent graders for the Email Triage OpenEnv environment.

Each grader:
  - Accepts an EmailTriageEnv instance that has completed an episode
  - Returns a float score in [0.0, 1.0]
  - Is deterministic and reproducible

Task registry maps task_name → grader function.
"""
from __future__ import annotations

from typing import Callable, Dict

from env.environment import EmailTriageEnv


# ---------------------------------------------------------------------------
# Task 1 — Easy: classify_single
# ---------------------------------------------------------------------------

def grade_classify_single(env: EmailTriageEnv) -> float:
    """
    Score for the classify_single task.

    Success criteria:
      - The single email has been assigned the correct label.

    Score:
      1.0  → correct label
      0.0  → wrong or no label
    """
    if not env._inbox:
        return 0.0

    email_id = env._inbox[0].id
    assigned = env._labels_applied.get(email_id)
    expected = env._ground_truth_labels.get(email_id)

    return 1.0 if assigned == expected else 0.0


# ---------------------------------------------------------------------------
# Task 2 — Medium: prioritize_inbox
# ---------------------------------------------------------------------------

def grade_prioritize_inbox(env: EmailTriageEnv) -> float:
    """
    Score for the prioritize_inbox task (5 emails).

    Success criteria:
      - Each email should have a correct label (55% weight)
      - Each email should have a priority within ±1 of ground truth (45% weight)

    Partial credit awarded for each email independently.
    """
    emails = env._inbox
    if not emails:
        return 0.0

    n = len(emails)
    label_score = 0.0
    priority_score = 0.0

    for email in emails:
        eid = email.id
        # label
        if env._labels_applied.get(eid) == env._ground_truth_labels.get(eid):
            label_score += 1.0

        # priority: within ±1 gets half credit, exact match full
        assigned_pri = env._priorities_assigned.get(eid)
        expected_pri = env._ground_truth_priorities.get(eid, 3)
        if assigned_pri is not None:
            diff = abs(assigned_pri - expected_pri)
            priority_score += max(0.0, 1.0 - diff * 0.5)

    label_score /= n
    priority_score /= n

    return round(0.55 * label_score + 0.45 * priority_score, 4)


# ---------------------------------------------------------------------------
# Task 3 — Hard: full_triage
# ---------------------------------------------------------------------------

def grade_full_triage(env: EmailTriageEnv) -> float:
    """
    Score for the full_triage task (10 emails).

    Dimensions:
      - Label accuracy        (35%)
      - Priority accuracy     (25%)
      - Reply quality         (25%): non-empty draft ≥20 chars for reply-required emails
      - Spam detection        (15%): precision/recall on spam flags

    Each dimension scored in [0, 1].
    """
    emails = env._inbox
    if not emails:
        return 0.0

    n = len(emails)

    # ── label accuracy ──────────────────────────────────────────────────────
    label_score = sum(
        1.0 for e in emails
        if env._labels_applied.get(e.id) == env._ground_truth_labels.get(e.id)
    ) / n

    # ── priority accuracy ───────────────────────────────────────────────────
    priority_score = 0.0
    for email in emails:
        eid = email.id
        assigned = env._priorities_assigned.get(eid)
        expected = env._ground_truth_priorities.get(eid, 3)
        if assigned is not None:
            diff = abs(assigned - expected)
            priority_score += max(0.0, 1.0 - diff * 0.4)
    priority_score /= n

    # ── reply quality ───────────────────────────────────────────────────────
    reply_score = 0.0
    reply_required = env._requires_reply_ids
    if reply_required:
        drafted_ok = sum(
            1 for eid in reply_required
            if len(env._drafted_replies.get(eid, "")) >= 20
        )
        reply_score = drafted_ok / len(reply_required)

    # ── spam detection ──────────────────────────────────────────────────────
    spam_score = 0.0
    ground_spam = set(env._ground_truth_spam)
    flagged_spam = set(env._spam_flagged)
    if ground_spam:
        tp = len(flagged_spam & ground_spam)
        fp = len(flagged_spam - ground_spam)
        recall = tp / len(ground_spam)
        precision = tp / len(flagged_spam) if flagged_spam else 0.0
        # F1-like combined metric
        if precision + recall > 0:
            spam_score = 2 * precision * recall / (precision + recall)
        spam_score = max(0.0, spam_score)

    final = (
        0.35 * label_score
        + 0.25 * priority_score
        + 0.25 * reply_score
        + 0.15 * spam_score
    )
    return round(min(max(final, 0.0), 1.0), 4)


# ---------------------------------------------------------------------------
# Task registry
# ---------------------------------------------------------------------------

TASK_REGISTRY: Dict[str, Dict] = {
    "classify_single": {
        "grader": grade_classify_single,
        "description": "Assign the correct label to a single email.",
        "difficulty": "easy",
        "max_steps": 5,
        "seed": 42,
    },
    "prioritize_inbox": {
        "grader": grade_prioritize_inbox,
        "description": "Label and prioritise 5 diverse emails.",
        "difficulty": "medium",
        "max_steps": 20,
        "seed": 42,
    },
    "full_triage": {
        "grader": grade_full_triage,
        "description": "Full triage of 10 emails: label, prioritise, draft replies, flag spam.",
        "difficulty": "hard",
        "max_steps": 50,
        "seed": 42,
    },
}


def run_grader(task_name: str, env: EmailTriageEnv) -> float:
    """Convenience function: look up task grader from registry and call it."""
    entry = TASK_REGISTRY.get(task_name)
    if entry is None:
        raise ValueError(f"Unknown task '{task_name}'. Available: {list(TASK_REGISTRY)}")
    grader: Callable[[EmailTriageEnv], float] = entry["grader"]
    raw_score = grader(env)
    # Ensure score is strictly between 0 and 1
    return max(0.001, min(0.999, float(raw_score)))
