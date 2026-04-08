"""
Pydantic models for the Email Triage OpenEnv environment.

Defines typed Observation, Action, and Reward models per OpenEnv spec.
"""
from __future__ import annotations

from typing import Dict, List, Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Email data model
# ---------------------------------------------------------------------------

class Email(BaseModel):
    """A single email in the inbox."""
    id: str = Field(..., description="Unique email identifier")
    sender: str = Field(..., description="Sender email address")
    subject: str = Field(..., description="Email subject line")
    body: str = Field(..., description="Email body text")
    timestamp: str = Field(..., description="ISO-8601 timestamp of receipt")
    has_attachment: bool = Field(False, description="Whether email has attachments")
    thread_id: Optional[str] = Field(None, description="Thread ID if part of a thread")


# ---------------------------------------------------------------------------
# OpenEnv typed Observation
# ---------------------------------------------------------------------------

class EmailTriageObservation(BaseModel):
    """
    Observation returned after reset() or step().

    Contains the current inbox state and contextual information.
    """
    inbox: List[Email] = Field(default_factory=list, description="List of emails currently in inbox")
    current_email_id: Optional[str] = Field(None, description="ID of the email currently being processed")
    processed_count: int = Field(0, description="Number of emails processed so far")
    total_emails: int = Field(0, description="Total emails in the task")
    step_number: int = Field(0, description="Current step number within episode")
    task_name: str = Field("", description="Name of the current task")
    task_description: str = Field("", description="Human-readable task description")
    last_action_result: str = Field("", description="Result/feedback from the last action taken")
    drafted_replies: Dict[str, str] = Field(default_factory=dict, description="email_id -> drafted reply text")
    labels_applied: Dict[str, str] = Field(default_factory=dict, description="email_id -> assigned label")
    priorities_assigned: Dict[str, int] = Field(default_factory=dict, description="email_id -> priority (1=highest, 5=lowest)")


# ---------------------------------------------------------------------------
# OpenEnv typed Action
# ---------------------------------------------------------------------------

class EmailTriageAction(BaseModel):
    """
    Action submitted by the agent via step().

    The agent picks an action_type and fills the corresponding fields.
    Unrecognised combinations are treated as a 'no_op' with a small penalty.

    Action types:
        - label_email       : Assign a category label to an email
        - set_priority      : Assign a priority (1-5) to an email
        - draft_reply       : Compose a draft reply to an email
        - archive_email     : Move email to archive (processed, no reply needed)
        - flag_spam         : Mark email as spam
        - no_op             : Do nothing (penalised)
    """
    action_type: str = Field(
        ...,
        description="One of: label_email, set_priority, draft_reply, archive_email, flag_spam, no_op"
    )
    email_id: Optional[str] = Field(None, description="Target email ID for the action")
    label: Optional[str] = Field(
        None,
        description="Label to apply. One of: urgent, follow_up, informational, spam, meeting_request, billing, support"
    )
    priority: Optional[int] = Field(None, ge=1, le=5, description="Priority level 1 (highest) to 5 (lowest)")
    reply_text: Optional[str] = Field(None, description="Draft reply body text (for draft_reply action)")


# ---------------------------------------------------------------------------
# OpenEnv typed Reward
# ---------------------------------------------------------------------------

class EmailTriageReward(BaseModel):
    """
    Reward signal returned with each step.

    Includes the scalar reward value plus a breakdown for transparency.
    """
    value: float = Field(..., ge=-1.0, le=1.0, description="Scalar reward in [-1.0, 1.0]")
    label_accuracy: float = Field(0.0, description="Partial credit for correct label assignment")
    priority_accuracy: float = Field(0.0, description="Partial credit for correct priority assignment")
    reply_quality: float = Field(0.0, description="Score for reply draft quality")
    spam_accuracy: float = Field(0.0, description="Credit for correctly identifying spam")
    efficiency_bonus: float = Field(0.0, description="Bonus for completing task in fewer steps")
    penalty: float = Field(0.0, description="Penalty for bad actions (no_op, wrong labels, etc.)")
    explanation: str = Field("", description="Human-readable reward explanation")
