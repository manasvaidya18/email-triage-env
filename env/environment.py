"""
EmailTriageEnv — core OpenEnv environment class.

Implements the OpenEnv interface:
    reset()  → initial EmailTriageObservation
    step()   → (EmailTriageObservation, float, bool, dict)
    state()  → current EmailTriageObservation
"""
from __future__ import annotations

import copy
import uuid
from typing import Any, Dict, List, Optional, Tuple

from .models import (
    Email,
    EmailTriageAction,
    EmailTriageObservation,
    EmailTriageReward,
)
from .data_generator import generate_email_batch


# ---------------------------------------------------------------------------
# Correct answers per task scenario  (task_name → expected answers)
# ---------------------------------------------------------------------------

CORRECT_LABELS: Dict[str, Dict[str, str]] = {}
CORRECT_PRIORITIES: Dict[str, Dict[str, int]] = {}
CORRECT_SPAM_IDS: Dict[str, List[str]] = {}

# ── reward weights ──────────────────────────────────────────────────────────
LABEL_WEIGHT     = 0.35
PRIORITY_WEIGHT  = 0.25
REPLY_WEIGHT     = 0.25
SPAM_WEIGHT      = 0.15
NO_OP_PENALTY    = -0.05
WRONG_ACTION_PENALTY = -0.02


class StepResult:
    """Mirrors OpenEnv step() return contract."""
    __slots__ = ("observation", "reward", "done", "info")

    def __init__(
        self,
        observation: EmailTriageObservation,
        reward: float,
        done: bool,
        info: Dict[str, Any],
    ):
        self.observation = observation
        self.reward = reward
        self.done = done
        self.info = info


class ResetResult:
    """Mirrors OpenEnv reset() return contract."""
    __slots__ = ("observation", "done")

    def __init__(self, observation: EmailTriageObservation, done: bool = False):
        self.observation = observation
        self.done = done


class EmailTriageEnv:
    """
    Email Triage OpenEnv Environment.

    Simulates a realistic email inbox that an AI agent must triage by:
      - Assigning labels (category)
      - Setting priorities (1–5)
      - Drafting replies where needed
      - Identifying and flagging spam

    Three built-in tasks of increasing difficulty:
        easy   → classify_single    (1 email, label only)
        medium → prioritize_inbox   (5 emails, label + priority)
        hard   → full_triage        (10 emails, label + priority + reply drafts + spam)
    """

    VALID_LABELS = {
        "urgent", "follow_up", "informational", "spam",
        "meeting_request", "billing", "support",
    }

    TASKS = {
        "classify_single": {
            "description": (
                "You have 1 email in your inbox. Assign the correct category label to it. "
                "Valid labels: urgent, follow_up, informational, spam, meeting_request, billing, support."
            ),
            "num_emails": 1,
            "max_steps": 5,
            "requires_reply": False,
            "difficulty": "easy",
        },
        "prioritize_inbox": {
            "description": (
                "You have 5 emails in your inbox. For each email assign the correct label AND a priority "
                "(1=highest urgency, 5=lowest). Process all emails to complete the task."
            ),
            "num_emails": 5,
            "max_steps": 20,
            "requires_reply": False,
            "difficulty": "medium",
        },
        "full_triage": {
            "description": (
                "You have 10 emails in your inbox. For each email: assign a label, set priority, "
                "draft a reply for urgent/follow_up/billing emails, and flag spam. "
                "Complete and accurate triage of the full inbox is required."
            ),
            "num_emails": 10,
            "max_steps": 50,
            "requires_reply": True,
            "difficulty": "hard",
        },
    }

    def __init__(self, task_name: str = "classify_single", seed: int = 42):
        if task_name not in self.TASKS:
            raise ValueError(f"Unknown task '{task_name}'. Choose from: {list(self.TASKS)}")
        self.task_name = task_name
        self.seed = seed
        self._task_cfg = self.TASKS[task_name]

        # state (populated on reset)
        self._inbox: List[Email] = []
        self._ground_truth_labels: Dict[str, str] = {}
        self._ground_truth_priorities: Dict[str, int] = {}
        self._ground_truth_spam: List[str] = []
        self._requires_reply_ids: List[str] = []

        self._labels_applied: Dict[str, str] = {}
        self._priorities_assigned: Dict[str, int] = {}
        self._drafted_replies: Dict[str, str] = {}
        self._spam_flagged: List[str] = []
        self._archived: List[str] = []

        self._step_number: int = 0
        self._done: bool = False
        self._cumulative_reward: float = 0.0
        self._last_action_result: str = ""
        self._initialized: bool = False

    # ─────────────────────────────────────────────
    # OpenEnv API
    # ─────────────────────────────────────────────

    def reset(self) -> ResetResult:
        """Return a fresh initial observation."""
        cfg = self._task_cfg
        batch = generate_email_batch(
            n=cfg["num_emails"],
            seed=self.seed,
            include_spam=(self.task_name == "full_triage"),
        )
        self._inbox = batch["emails"]
        self._ground_truth_labels = batch["labels"]
        self._ground_truth_priorities = batch["priorities"]
        self._ground_truth_spam = batch["spam_ids"]
        self._requires_reply_ids = batch["reply_required_ids"]

        self._labels_applied = {}
        self._priorities_assigned = {}
        self._drafted_replies = {}
        self._spam_flagged = []
        self._archived = []
        self._step_number = 0
        self._done = False
        self._cumulative_reward = 0.0
        self._last_action_result = "Inbox loaded. Begin triaging emails."
        self._initialized = True

        return ResetResult(observation=self._build_observation())

    def step(self, action: EmailTriageAction) -> StepResult:
        """Process one agent action and return (obs, reward, done, info)."""
        if not self._initialized:
            raise RuntimeError("Call reset() before step().")
        if self._done:
            raise RuntimeError("Episode is done. Call reset() to start a new episode.")

        self._step_number += 1
        reward_obj = self._compute_reward(action)
        reward = round(reward_obj.value, 4)
        self._cumulative_reward += reward
        self._last_action_result = reward_obj.explanation

        # check terminal condition
        self._done = self._is_done()

        obs = self._build_observation()
        info = {
            "reward_breakdown": reward_obj.model_dump(),
            "cumulative_reward": round(self._cumulative_reward, 4),
            "steps_taken": self._step_number,
        }
        return StepResult(observation=obs, reward=reward, done=self._done, info=info)

    def state(self) -> EmailTriageObservation:
        """Return current observation without advancing the episode."""
        if not self._initialized:
            raise RuntimeError("Call reset() before state().")
        return self._build_observation()

    def final_score(self) -> float:
        """
        Compute a normalised [0, 1] score over the full episode.
        Used by graders after the episode ends.
        """
        score = 0.0
        n = len(self._inbox)
        if n == 0:
            return 0.0

        # label accuracy
        correct_labels = sum(
            1 for eid, lbl in self._labels_applied.items()
            if self._ground_truth_labels.get(eid) == lbl
        )
        label_score = correct_labels / n

        # priority accuracy (within ±1 is partial credit)
        priority_score = 0.0
        for eid, pri in self._priorities_assigned.items():
            gt = self._ground_truth_priorities.get(eid, 3)
            diff = abs(pri - gt)
            priority_score += max(0.0, 1.0 - diff * 0.4)
        priority_score /= n

        # reply quality (simple heuristic: non-empty, >= 20 chars)
        reply_score = 0.0
        if self._task_cfg["requires_reply"] and self._requires_reply_ids:
            drafted = sum(
                1 for eid in self._requires_reply_ids
                if len(self._drafted_replies.get(eid, "")) >= 20
            )
            reply_score = drafted / len(self._requires_reply_ids)

        # spam accuracy
        spam_score = 0.0
        if self._ground_truth_spam:
            tp = len(set(self._spam_flagged) & set(self._ground_truth_spam))
            fp = len(set(self._spam_flagged) - set(self._ground_truth_spam))
            spam_score = max(0.0, tp / len(self._ground_truth_spam) - 0.2 * fp)

        # weight combination based on task
        if self.task_name == "classify_single":
            score = label_score
        elif self.task_name == "prioritize_inbox":
            score = 0.55 * label_score + 0.45 * priority_score
        else:  # full_triage
            score = (
                LABEL_WEIGHT    * label_score
                + PRIORITY_WEIGHT * priority_score
                + REPLY_WEIGHT    * reply_score
                + SPAM_WEIGHT     * spam_score
            )

        return round(min(max(score, 0.0), 1.0), 4)

    # ─────────────────────────────────────────────
    # Internal helpers
    # ─────────────────────────────────────────────

    def _build_observation(self) -> EmailTriageObservation:
        processed = set(self._labels_applied) | set(self._priorities_assigned) | set(self._spam_flagged) | set(self._archived)
        return EmailTriageObservation(
            inbox=self._inbox,
            current_email_id=self._inbox[0].id if self._inbox else None,
            processed_count=len(processed),
            total_emails=len(self._inbox),
            step_number=self._step_number,
            task_name=self.task_name,
            task_description=self._task_cfg["description"],
            last_action_result=self._last_action_result,
            drafted_replies=dict(self._drafted_replies),
            labels_applied=dict(self._labels_applied),
            priorities_assigned=dict(self._priorities_assigned),
        )

    def _is_done(self) -> bool:
        cfg = self._task_cfg
        # exceed max steps
        if self._step_number >= cfg["max_steps"]:
            return True
        # all emails have been labelled (minimum completion criterion)
        if len(self._labels_applied) >= len(self._inbox):
            if cfg["requires_reply"]:
                # also need replies for reply-required emails
                all_replied = all(
                    eid in self._drafted_replies
                    for eid in self._requires_reply_ids
                )
                return all_replied
            return True
        return False

    def _compute_reward(self, action: EmailTriageAction) -> EmailTriageReward:
        """Map an action to a reward with a rich partial-credit breakdown."""
        atype = action.action_type
        eid = action.email_id

        # validate email_id exists
        valid_ids = {e.id for e in self._inbox}
        if eid and eid not in valid_ids:
            return EmailTriageReward(
                value=WRONG_ACTION_PENALTY,
                penalty=WRONG_ACTION_PENALTY,
                explanation=f"Unknown email_id '{eid}'.",
            )

        # ── no_op ──────────────────────────────────────────────────────────
        if atype == "no_op":
            return EmailTriageReward(
                value=NO_OP_PENALTY,
                penalty=NO_OP_PENALTY,
                explanation="no_op action — small penalty to discourage inaction.",
            )

        # ── label_email ────────────────────────────────────────────────────
        if atype == "label_email":
            if not eid or not action.label:
                return EmailTriageReward(
                    value=WRONG_ACTION_PENALTY,
                    penalty=WRONG_ACTION_PENALTY,
                    explanation="label_email requires email_id and label.",
                )
            if action.label not in self.VALID_LABELS:
                return EmailTriageReward(
                    value=WRONG_ACTION_PENALTY,
                    penalty=WRONG_ACTION_PENALTY,
                    explanation=f"Invalid label '{action.label}'.",
                )
            if eid in self._labels_applied:
                return EmailTriageReward(
                    value=-0.01,
                    penalty=-0.01,
                    explanation="Email already labelled — minimal penalty for re-labelling.",
                )
            self._labels_applied[eid] = action.label
            gt = self._ground_truth_labels.get(eid)
            if action.label == gt:
                r = 0.4
                expl = f"Correct label '{action.label}' for email {eid}. +0.40"
            else:
                r = -0.1
                expl = f"Wrong label '{action.label}' (expected '{gt}') for email {eid}. -0.10"
            return EmailTriageReward(value=r, label_accuracy=r if r > 0 else 0.0, penalty=r if r < 0 else 0.0, explanation=expl)

        # ── set_priority ───────────────────────────────────────────────────
        if atype == "set_priority":
            if not eid or action.priority is None:
                return EmailTriageReward(
                    value=WRONG_ACTION_PENALTY,
                    penalty=WRONG_ACTION_PENALTY,
                    explanation="set_priority requires email_id and priority.",
                )
            self._priorities_assigned[eid] = action.priority
            gt = self._ground_truth_priorities.get(eid, 3)
            diff = abs(action.priority - gt)
            r = round(max(0.0, 0.3 - diff * 0.1), 3)
            expl = f"Priority {action.priority} set (expected {gt}), diff={diff}. Reward={r:.2f}"
            return EmailTriageReward(value=r, priority_accuracy=r, explanation=expl)

        # ── draft_reply ────────────────────────────────────────────────────
        if atype == "draft_reply":
            if not eid or not action.reply_text:
                return EmailTriageReward(
                    value=WRONG_ACTION_PENALTY,
                    penalty=WRONG_ACTION_PENALTY,
                    explanation="draft_reply requires email_id and reply_text.",
                )
            self._drafted_replies[eid] = action.reply_text
            length = len(action.reply_text)
            if length < 10:
                r, expl = -0.05, f"Reply too short ({length} chars). -0.05"
            elif length < 30:
                r, expl = 0.1, f"Brief reply accepted ({length} chars). +0.10"
            elif length < 150:
                r, expl = 0.25, f"Good reply length ({length} chars). +0.25"
            else:
                r, expl = 0.3, f"Detailed reply ({length} chars). +0.30"
            # bonus if this email is in reply_required list
            if eid in self._requires_reply_ids:
                r = min(r + 0.05, 0.35)
                expl += " (+0.05 reply-required bonus)"
            return EmailTriageReward(value=r, reply_quality=r if r > 0 else 0.0, explanation=expl)

        # ── archive_email ──────────────────────────────────────────────────
        if atype == "archive_email":
            if not eid:
                return EmailTriageReward(value=WRONG_ACTION_PENALTY, penalty=WRONG_ACTION_PENALTY, explanation="archive_email requires email_id.")
            if eid in self._archived:
                return EmailTriageReward(value=-0.01, penalty=-0.01, explanation="Already archived.")
            self._archived.append(eid)
            # archiving spam is good; archiving non-spam loses label opportunity
            if eid in self._ground_truth_spam:
                r, expl = 0.1, f"Correctly archived spam email {eid}. +0.10"
            elif eid in self._labels_applied:
                r, expl = 0.05, f"Archived labelled email {eid}. +0.05"
            else:
                r, expl = 0.02, f"Archived email {eid} without labelling first. +0.02"
            return EmailTriageReward(value=r, explanation=expl)

        # ── flag_spam ──────────────────────────────────────────────────────
        if atype == "flag_spam":
            if not eid:
                return EmailTriageReward(value=WRONG_ACTION_PENALTY, penalty=WRONG_ACTION_PENALTY, explanation="flag_spam requires email_id.")
            if eid in self._spam_flagged:
                return EmailTriageReward(value=-0.01, penalty=-0.01, explanation="Already flagged spam.")
            self._spam_flagged.append(eid)
            if eid in self._ground_truth_spam:
                r, expl = 0.3, f"Correctly flagged spam email {eid}. +0.30"
            else:
                r, expl = -0.2, f"False-positive spam flag on {eid}. -0.20"
            return EmailTriageReward(
                value=r,
                spam_accuracy=r if r > 0 else 0.0,
                penalty=r if r < 0 else 0.0,
                explanation=expl,
            )

        # ── unknown action ─────────────────────────────────────────────────
        return EmailTriageReward(
            value=WRONG_ACTION_PENALTY,
            penalty=WRONG_ACTION_PENALTY,
            explanation=f"Unknown action_type '{atype}'.",
        )
