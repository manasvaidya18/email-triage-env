"""
Pydantic models for the Email Triage OpenEnv environment.

Defines typed Observation, Action, and Reward models per OpenEnv spec.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Email data model
# ---------------------------------------------------------------------------

class Email(BaseModel):
    """A single email in the inbox or queue."""
    id: str = Field(..., description="Unique email identifier")
    sender: str = Field(..., description="Sender email address")
    subject: str = Field(..., description="Email subject line")
    body: str = Field(..., description="Email body text")
    timestamp: str = Field(..., description="ISO-8601 timestamp of receipt")
    has_attachment: bool = Field(False, description="Whether email has attachments")
    thread_id: Optional[str] = Field(None, description="Thread ID if part of a thread")
    deadline_step: Optional[int] = Field(None, description="Step count at which this email is critically overdue")
    is_customer: bool = Field(False, description="True if sender is an external customer, False if internal")


# ---------------------------------------------------------------------------
# OpenEnv typed Observation
# ---------------------------------------------------------------------------

class EmailTriageObservation(BaseModel):
    """
    Observation returned after reset() or step().

    Contains the current inbox state and contextual information.
    """
    inbox: List[Email] = Field(default_factory=list, description="List of emails currently in active inbox")
    current_email_id: Optional[str] = Field(None, description="ID of the email currently being processed")
    processed_count: int = Field(0, description="Number of emails processed so far")
    total_emails: int = Field(0, description="Total emails in the task (includes queued ones)")
    
    # Temporal & Realism Additions
    step_number: int = Field(0, description="Current action step within episode")
    current_step_time: int = Field(0, description="Simulated temporal clock (1 step = 1 hour)")
    sla_violations: int = Field(0, description="Cumulative count of expired SLAs")
    reputation_score: float = Field(100.0, description="Agent reputation score (0-100)")
    dynamic_priorities: Dict[str, float] = Field(default_factory=dict, description="email_id -> dynamically escalated priority")
    
    # Advanced State Trackers
    waiting_on: List[str] = Field(default_factory=list, description="List of email IDs pending external response")
    delegated_tasks: Dict[str, str] = Field(default_factory=dict, description="email_id -> assignee/department")
    calendar_events: List[Dict[str, Any]] = Field(default_factory=list, description="List of scheduled calendar events")
    thread_summaries: Dict[str, str] = Field(default_factory=dict, description="thread_id or email_id -> summary text")
    search_results: str = Field("", description="Output from search_history actions")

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

    Action types:
        - label_email, set_priority, draft_reply, archive_email, flag_spam, no_op
        - batch_reply, create_thread_summary, identify_duplicates
        - forward_to, escalate, assign_to_team_member
        - create_calendar_event, set_reminder, search_history
        - request_clarification, mark_waiting_on, flag_for_legal
    """
    action_type: str = Field(
        ...,
        description="Type of action to perform."
    )
    email_id: Optional[str] = Field(None, description="Target email ID for the action")
    
    # Standard fields
    label: Optional[str] = Field(None, description="Label to apply")
    priority: Optional[int] = Field(None, ge=1, le=5, description="Priority level 1-5")
    reply_text: Optional[str] = Field(None, description="Reply or summary text")
    
    # Advanced fields
    email_id_list: Optional[List[str]] = Field(None, description="List of email IDs for batch actions")
    assignee: Optional[str] = Field(None, description="Assignee or department")
    reason: Optional[str] = Field(None, description="Reason for escalation or legal flag")
    calendar_details: Optional[Dict[str, Any]] = Field(None, description="Details for calendar event (title, time)")
    reminder_days: Optional[int] = Field(None, description="Days/steps until reminder")
    search_query: Optional[str] = Field(None, description="Query string for history search")


# ---------------------------------------------------------------------------
# OpenEnv typed Reward
# ---------------------------------------------------------------------------

class EmailTriageReward(BaseModel):
    """
    Reward signal returned with each step.
    """
    value: float = Field(..., ge=-10.0, le=10.0, description="Scalar reward")
    label_accuracy: float = Field(0.0, description="Credit for label assignment")
    priority_accuracy: float = Field(0.0, description="Credit for priority assignment")
    reply_quality: float = Field(0.0, description="Score for quality")
    spam_accuracy: float = Field(0.0, description="Credit for spam detection")
    efficiency_bonus: float = Field(0.0, description="Bonus for efficiency")
    advanced_action_score: float = Field(0.0, description="Score for appropriate use of advanced actions")
    penalty: float = Field(0.0, description="Penalty for bad actions")
    explanation: str = Field("", description="Human-readable reward explanation")
