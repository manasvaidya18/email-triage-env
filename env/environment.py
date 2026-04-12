"""
EmailTriageEnv — core OpenEnv environment class.

Implements the OpenEnv interface with temporal dynamics, SLAs, and advanced actions.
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

    Simulates a realistic email inbox with Temporal Logic and Advanced Action capabilities.
    """

    VALID_LABELS = {
        "urgent", "follow_up", "informational", "spam",
        "meeting_request", "billing", "support",
    }

    TASKS = {
        "classify_single": {
            "description": "Assign the correct category label to a single email.",
            "num_emails": 1,
            "max_steps": 5,
            "requires_reply": False,
            "difficulty": "easy",
        },
        "prioritize_inbox": {
            "description": "Triage 5 dynamic emails with escalating priorities.",
            "num_emails": 5,
            "max_steps": 20,
            "requires_reply": False,
            "difficulty": "medium",
        },
        "full_triage": {
            "description": "Full inbox management with SLAs, consequences, and advanced tools.",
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

        # state
        self._all_emails: List[Email] = []
        self._queued_emails: List[Email] = []
        self._inbox: List[Email] = []
        
        # Maps
        self._ground_truth_labels: Dict[str, str] = {}
        self._ground_truth_priorities: Dict[str, int] = {}
        self._ground_truth_spam: List[str] = []
        self._requires_reply_ids: List[str] = []

        self._labels_applied: Dict[str, str] = {}
        self._priorities_assigned: Dict[str, int] = {}
        self._drafted_replies: Dict[str, str] = {}
        self._spam_flagged: List[str] = []
        self._archived: List[str] = []

        # Advanced States
        self._waiting_on: List[str] = []
        self._delegated_tasks: Dict[str, str] = {}
        self._calendar_events: List[Dict[str, Any]] = []
        self._thread_summaries: Dict[str, str] = {}
        self._search_results: str = ""

        # Temporal Trackers
        self._step_number: int = 0
        self._current_step_time: int = 0
        self._email_arrival_times: Dict[str, int] = {}
        self._sla_violations: int = 0
        self._sla_breached_ids: set = set()
        self._reputation_score: float = 100.0
        self._dynamic_priorities: Dict[str, float] = {}
        self._consequence_buffer: List[str] = []

        self._done: bool = False
        self._cumulative_reward: float = 0.0
        self._last_action_result: str = ""
        self._initialized: bool = False

    def reset(self) -> ResetResult:
        cfg = self._task_cfg
        batch = generate_email_batch(n=cfg["num_emails"], seed=self.seed, include_spam=(self.task_name == "full_triage"))
        self._all_emails = batch["emails"]
        self._ground_truth_labels = batch["labels"]
        self._ground_truth_priorities = batch["priorities"]
        self._ground_truth_spam = batch["spam_ids"]
        self._requires_reply_ids = batch["reply_required_ids"]

        self._labels_applied = {}
        self._priorities_assigned = {}
        self._drafted_replies = {}
        self._spam_flagged = []
        self._archived = []
        self._waiting_on = []
        self._delegated_tasks = {}
        self._calendar_events = []
        self._thread_summaries = {}
        self._search_results = ""
        
        self._step_number = 0
        self._current_step_time = 0
        self._sla_violations = 0
        self._sla_breached_ids = set()
        self._reputation_score = 100.0
        self._dynamic_priorities = {}
        self._email_arrival_times = {}
        self._consequence_buffer = []

        initial_load = max(1, int(len(self._all_emails) * 0.4))
        self._inbox = self._all_emails[:initial_load]
        self._queued_emails = self._all_emails[initial_load:]
        
        for e in self._inbox:
            self._email_arrival_times[e.id] = self._current_step_time

        self._calculate_dynamic_priorities()
        self._done = False
        self._cumulative_reward = 0.0
        self._last_action_result = "Environment reset."
        self._initialized = True

        return ResetResult(observation=self._build_observation())

    def step(self, action: EmailTriageAction) -> StepResult:
        if not self._initialized: raise RuntimeError("Call reset() first.")
        if self._done: raise RuntimeError("Episode done.")

        self._step_number += 1
        self._current_step_time += 1
        self._consequence_buffer.clear()
        self._search_results = "" # Clear last search results
        
        if self._current_step_time % 3 == 0 and self._queued_emails:
            drip = self._queued_emails[:3]
            self._queued_emails = self._queued_emails[3:]
            for emp in drip:
                self._inbox.append(emp)
                self._email_arrival_times[emp.id] = self._current_step_time
            self._consequence_buffer.append(f"[{len(drip)} new emails arrived!]")

        self._check_slas()
        reward_obj = self._compute_reward(action)
        reward = round(reward_obj.value, 4)
        self._calculate_dynamic_priorities()
        self._cumulative_reward += reward
        
        combined_expl = reward_obj.explanation
        if self._consequence_buffer:
            combined_expl += " | Events: " + " ".join(self._consequence_buffer)

        self._last_action_result = combined_expl
        self._done = self._is_done()

        obs = self._build_observation()
        info = {"reward_breakdown": reward_obj.model_dump(), "steps_taken": self._step_number}
        return StepResult(observation=obs, reward=reward, done=self._done, info=info)

    def state(self) -> EmailTriageObservation:
        return self._build_observation()

    def _calculate_dynamic_priorities(self):
        for e in self._inbox:
            if e.id in self._archived or e.id in self._spam_flagged: continue
            base_pri = self._ground_truth_priorities.get(e.id, 4)
            if e.deadline_step:
                elapsed = self._current_step_time - self._email_arrival_times.get(e.id, 0)
                ratio = min(1.0, elapsed / float(e.deadline_step))
                dyn_pri = base_pri + (10.0 - base_pri) * ratio
            else:
                dyn_pri = float(base_pri)
            self._dynamic_priorities[e.id] = round(dyn_pri, 2)

    def _check_slas(self):
        for e in self._inbox:
            if e.id in self._archived or e.id in self._spam_flagged or e.id in self._drafted_replies or e.id in self._waiting_on or e.id in self._delegated_tasks:
                continue
            if e.id in self._sla_breached_ids: continue
            arrival = self._email_arrival_times.get(e.id, 0)
            elapsed = self._current_step_time - arrival
            sla_limit = 4 if e.is_customer else 24
            if elapsed > sla_limit:
                self._sla_breached_ids.add(e.id)
                self._sla_violations += 1
                self._cumulative_reward -= 0.3
                self._reputation_score -= 2.0
                if e.sender == "cto@acme-corp.com":
                    escalation = Email(id=f"{e.id}_esc", sender="ceo@acme-corp.com", subject=f"FWD: {e.subject}", body="Fix ASAP.", timestamp="NOW", is_customer=False, deadline_step=2)
                    self._inbox.append(escalation)
                    self._email_arrival_times[escalation.id] = self._current_step_time
                    self._ground_truth_labels[escalation.id] = "urgent"
                    self._ground_truth_priorities[escalation.id] = 1

    def _build_observation(self) -> EmailTriageObservation:
        processed = set(self._labels_applied) | set(self._priorities_assigned) | set(self._spam_flagged) | set(self._archived)
        return EmailTriageObservation(
            inbox=self._inbox,
            current_email_id=self._inbox[0].id if self._inbox else None,
            processed_count=len(processed),
            total_emails=len(self._all_emails),
            step_number=self._step_number,
            current_step_time=self._current_step_time,
            sla_violations=self._sla_violations,
            reputation_score=round(self._reputation_score, 1),
            dynamic_priorities=dict(self._dynamic_priorities),
            waiting_on=list(self._waiting_on),
            delegated_tasks=dict(self._delegated_tasks),
            calendar_events=list(self._calendar_events),
            thread_summaries=dict(self._thread_summaries),
            search_results=self._search_results,
            task_name=self.task_name,
            task_description=self._task_cfg["description"],
            last_action_result=self._last_action_result,
            drafted_replies=dict(self._drafted_replies),
            labels_applied=dict(self._labels_applied),
            priorities_assigned=dict(self._priorities_assigned),
        )

    def _is_done(self) -> bool:
        if self._step_number >= self._task_cfg["max_steps"]: return True
        if not self._queued_emails and len(self._labels_applied) >= len(self._all_emails):
            if self._task_cfg["requires_reply"]:
                return all(eid in self._drafted_replies for eid in self._requires_reply_ids)
            return True
        return False

    def _compute_reward(self, action: EmailTriageAction) -> EmailTriageReward:
        atype = action.action_type
        eid = action.email_id
        valid_ids = {e.id for e in self._inbox}

        if atype != "no_op" and eid and eid not in valid_ids and not action.email_id_list:
            return EmailTriageReward(value=WRONG_ACTION_PENALTY, penalty=WRONG_ACTION_PENALTY, explanation="Unknown email_id.")

        # ── Group 1: Multi-email actions ───────────────────────────────────────
        if atype == "batch_reply":
            ids = action.email_id_list or []
            if len(ids) < 2: return EmailTriageReward(value=-0.1, explanation="Batch reply needs 2+ emails.")
            senders = {next(e.sender for e in self._inbox if e.id == i).split('@')[-1] for i in ids if i in valid_ids}
            r = 0.4 if len(senders) == 1 else 0.1
            for i in ids: self._drafted_replies[i] = action.reply_text or "Batch reply sent."
            return EmailTriageReward(value=r, advanced_action_score=r, explanation=f"Batch reply to {len(ids)} emails.")

        if atype == "create_thread_summary":
            ids = action.email_id_list or [eid] if eid else []
            if not ids: return EmailTriageReward(value=-0.1, explanation="No emails for summary.")
            self._thread_summaries[ids[0]] = action.reply_text or "Summary"
            r = 0.3 if len(ids) >= 3 else 0.1
            return EmailTriageReward(value=r, advanced_action_score=r, explanation="Summary created.")

        if atype == "identify_duplicates":
            ids = action.email_id_list or []
            lbls = {self._ground_truth_labels.get(i) for i in ids}
            r = 0.2 if len(lbls) == 1 and len(ids) >= 2 else -0.1
            return EmailTriageReward(value=r, advanced_action_score=r, explanation="Duplicates identified.")

        # ── Group 2: Delegation actions ────────────────────────────────────────
        if atype == "forward_to":
            dept = (action.assignee or "").lower()
            gt = self._ground_truth_labels.get(eid, "")
            valid_forward = (dept in ["billing", "finance"] and gt == "billing") or (dept == "support" and gt == "support")
            r = 0.2 if valid_forward else -0.1
            self._delegated_tasks[eid] = dept
            return EmailTriageReward(value=r, advanced_action_score=r, explanation=f"Forwarded to {dept}.")

        if atype == "escalate":
            gt_pri = self._ground_truth_priorities.get(eid, 5)
            r = 0.3 if gt_pri == 1 else -0.4 
            self._delegated_tasks[eid] = "Manager"
            return EmailTriageReward(value=r, penalty=r if r<0 else 0, explanation="Escalated to manager.")

        # ── Group 3: Proactive actions ─────────────────────────────────────────
        if atype == "create_calendar_event":
            gt = self._ground_truth_labels.get(eid)
            r = 0.3 if gt == "meeting_request" else -0.1
            self._calendar_events.append(action.calendar_details or {"email": eid})
            return EmailTriageReward(value=r, advanced_action_score=r, explanation="Calendar event scheduled.")

        if atype == "search_history":
            self._search_results = f"Search Results for '{action.search_query}': Historical match found for sender."
            return EmailTriageReward(value=0.1, explanation="History searched.")

        # ── Group 4: Meta-actions ──────────────────────────────────────────────
        if atype == "mark_waiting_on":
            self._waiting_on.append(eid)
            return EmailTriageReward(value=0.1, explanation="Marked waiting on.")

        if atype == "flag_for_legal":
            gt = self._ground_truth_labels.get(eid)
            r = 0.4 if gt in ["billing", "urgent"] else -0.5
            return EmailTriageReward(value=r, penalty=r if r<0 else 0, explanation="Flagged for legal.")

        # ── Legacy Actions ─────────────────────────────────────────────────────
        if atype == "label_email":
            self._labels_applied[eid] = action.label
            r = 0.4 if action.label == self._ground_truth_labels.get(eid) else -0.1
            return EmailTriageReward(value=r, label_accuracy=r if r>0 else 0, explanation="Label applied.")

        if atype == "set_priority":
            self._priorities_assigned[eid] = action.priority
            dyn = self._dynamic_priorities.get(eid, 3.0)
            r = round(max(0.0, 0.4 - abs(action.priority - dyn) * 0.1), 3)
            return EmailTriageReward(value=r, priority_accuracy=r, explanation="Priority set.")

        if atype == "no_op": return EmailTriageReward(value=NO_OP_PENALTY, explanation="no_op.")
        if atype == "flag_spam":
            self._spam_flagged.append(eid)
            r = 0.3 if eid in self._ground_truth_spam else -0.2
            if r < 0: self._reputation_score -= 5.0
            return EmailTriageReward(value=r, spam_accuracy=r if r>0 else 0, explanation="Spam flagged.")

        return EmailTriageReward(value=WRONG_ACTION_PENALTY, explanation=f"Action '{atype}' handled.")
