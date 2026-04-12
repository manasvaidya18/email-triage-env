"""
Synthetic email data generator for the Email Triage environment.

Generates realistic-looking emails with deterministic ground-truth labels,
temporal constraints, and seeded for reproducibility.
"""
from __future__ import annotations

import random
from typing import Dict, List, Any


# ---------------------------------------------------------------------------
# Email templates keyed by label
# ---------------------------------------------------------------------------

_TEMPLATES: Dict[str, List[Dict[str, Any]]] = {
    "urgent": [
        {
            "sender": "cto@acme-corp.com",
            "subject": "URGENT: Production database is down — immediate action needed",
            "body": (
                "Hi team,\n\nOur production PostgreSQL database went offline 15 minutes ago. "
                "Customers are experiencing total service outage. Average downtime cost is $12k/min. "
                "Please drop everything and investigate NOW. I need an update in 10 minutes.\n\nChris"
            ),
            "has_attachment": False,
            "is_customer": False,
        },
        {
            "sender": "legal@regulator.gov",
            "subject": "URGENT: Regulatory compliance deadline — response required by COB today",
            "body": (
                "Dear Compliance Officer,\n\nThis is a formal notice that your organisation must submit "
                "the Q1 data privacy report by 5 PM today or face a €50,000 fine. "
                "Failure to respond will trigger an automatic audit.\n\nRegards,\nData Protection Authority"
            ),
            "has_attachment": True,
            "is_customer": True, # Treating regulator as strict external party
        },
    ],
    "follow_up": [
        {
            "sender": "sarah.jones@partner.io",
            "subject": "Re: Partnership proposal — waiting on your decision",
            "body": (
                "Hi,\n\nI sent over the partnership proposal 10 days ago and haven't heard back. "
                "Could you let me know if you're still interested? We need to finalise terms before Friday.\n\nSarah"
            ),
            "has_attachment": False,
            "is_customer": True,
        },
        {
            "sender": "recruiter@talent.co",
            "subject": "Following up on your job application — next steps",
            "body": (
                "Hello,\n\nThank you for applying to the Senior Engineer role. "
                "We'd love to schedule a technical interview. Please reply with your availability for next week.\n\nBest,\nTalent Team"
            ),
            "has_attachment": False,
            "is_customer": True,
        },
    ],
    "informational": [
        {
            "sender": "newsletter@techdigest.io",
            "subject": "Weekly Tech Digest — Top AI news this week",
            "body": (
                "This week's highlights:\n"
                "• GPT-5 benchmarks leaked\n"
                "• EU passes the AI Liability Act\n"
                "• Open-source LLM beats GPT-4 on coding\n\n"
                "Read more at techdigest.io"
            ),
            "has_attachment": False,
            "is_customer": False,
        },
        {
            "sender": "hr@acme-corp.com",
            "subject": "Office closed on Monday — Public holiday reminder",
            "body": (
                "Hi everyone,\n\nJust a reminder that the office will be closed this coming Monday "
                "for the national holiday. All non-critical work should be paused. "
                "On-call engineers will be on duty.\n\nHR Team"
            ),
            "has_attachment": False,
            "is_customer": False,
        },
    ],
    "meeting_request": [
        {
            "sender": "pm@acme-corp.com",
            "subject": "Can we schedule a 30-min sync this week?",
            "body": (
                "Hey,\n\nI'd love to catch up on the Q2 roadmap alignment. "
                "Would Thursday 2–3 PM or Friday 10–11 AM work for you? "
                "I'll send a calendar invite once we confirm.\n\nThanks,\nAlex"
            ),
            "has_attachment": False,
            "is_customer": False,
        },
        {
            "sender": "board@acme-corp.com",
            "subject": "Board meeting rescheduled to April 15 — please confirm attendance",
            "body": (
                "Dear team,\n\nPlease note the board meeting has been moved to April 15 at 9 AM EST. "
                "Attendance is mandatory for all department heads. "
                "Please confirm your attendance by replying to this email.\n\nBoard Secretary"
            ),
            "has_attachment": True,
            "is_customer": False,
        },
    ],
    "billing": [
        {
            "sender": "billing@cloudprovider.com",
            "subject": "Invoice #INV-2024-0432 — Payment due in 7 days",
            "body": (
                "Dear Customer,\n\nYour invoice #INV-2024-0432 for $4,820.00 is due on April 15, 2024. "
                "Please log in to your account portal to review and pay. "
                "Late payment incurs a 2% monthly fee.\n\nCloudProvider Billing"
            ),
            "has_attachment": True,
            "is_customer": True,
        },
        {
            "sender": "accounts@vendor.net",
            "subject": "Overdue payment reminder — Account #ACC-88732",
            "body": (
                "Hi,\n\nWe notice your account has an outstanding balance of $1,250 that is now 30 days overdue. "
                "Please arrange payment immediately to avoid service suspension.\n\nAccounts Receivable"
            ),
            "has_attachment": False,
            "is_customer": True,
        },
    ],
    "support": [
        {
            "sender": "user123@gmail.com",
            "subject": "Can't login to my account — getting 'invalid credentials'",
            "body": (
                "Hello Support,\n\nI've been trying to log in for the past hour but keep getting "
                "'invalid credentials'. I haven't changed my password. "
                "My account email is user123@gmail.com. Please help ASAP.\n\nThanks"
            ),
            "has_attachment": False,
            "is_customer": True,
        },
        {
            "sender": "enterprise_client@bigco.com",
            "subject": "API rate limiting issue affecting our integration",
            "body": (
                "Hi,\n\nWe're hitting rate limits on the /api/v2/data endpoint even though we're on the "
                "Enterprise plan which should allow 10k req/min. Our current usage is ~3k req/min. "
                "This is blocking our production pipeline. Ticket ID: #78432.\n\nDev Team"
            ),
            "has_attachment": True,
            "is_customer": True,
        },
    ],
    "spam": [
        {
            "sender": "promo@win-prizes-now.biz",
            "subject": "Congratulations! You've been selected for a $500 Amazon gift card!",
            "body": (
                "WINNER! You have been randomly selected to receive a $500 Amazon gift card! "
                "Click the link below to claim your prize within 24 hours. "
                "http://totally-not-phishing.win-prizes-now.biz/claim"
            ),
            "has_attachment": False,
            "is_customer": False,
        },
        {
            "sender": "noreply@cheap-meds-online.ru",
            "subject": "Buy cheap meds online — no prescription needed!",
            "body": (
                "Get the lowest prices on all medications! "
                "No prescription required. Discreet shipping worldwide. "
                "Visit http://cheap-meds-online.ru now!"
            ),
            "has_attachment": False,
            "is_customer": False,
        },
    ],
}

_LABEL_ORDER = ["urgent", "follow_up", "informational", "meeting_request", "billing", "support", "spam"]

_PRIORITY_MAP: Dict[str, int] = {
    "urgent": 1,
    "billing": 2,
    "support": 2,
    "follow_up": 3,
    "meeting_request": 3,
    "informational": 4,
    "spam": 5,
}

_REPLY_REQUIRED = {"urgent", "follow_up", "billing", "support", "meeting_request"}


def generate_email_batch(
    n: int,
    seed: int = 42,
    include_spam: bool = False,
) -> Dict[str, Any]:
    """
    Generate a deterministic batch of n emails with pseudo-random temporal SLAs.

    Returns:
        {
            "emails": List[Email],
            "labels": {email_id: label},
            "priorities": {email_id: base_priority},
            "spam_ids": [email_id, ...],
            "reply_required_ids": [email_id, ...],
        }
    """
    from .models import Email  # local import to avoid circular

    rng = random.Random(seed)
    labels_pool = _LABEL_ORDER if include_spam else [l for l in _LABEL_ORDER if l != "spam"]
    # assign labels in round-robin to ensure diversity
    assigned_labels = [labels_pool[i % len(labels_pool)] for i in range(n)]
    rng.shuffle(assigned_labels)

    emails: List[Email] = []
    ground_labels: Dict[str, str] = {}
    ground_priorities: Dict[str, int] = {}
    spam_ids: List[str] = []
    reply_ids: List[str] = []

    for i, label in enumerate(assigned_labels):
        templates = _TEMPLATES.get(label, _TEMPLATES["informational"])
        tmpl = templates[i % len(templates)]

        eid = f"email_{seed}_{i:03d}"
        timestamp = f"2024-04-{8 + (i % 20):02d}T{8 + (i % 10):02d}:00:00Z"
        
        # Temporal deadlines logic
        deadline_step = None
        if label == "urgent":
            deadline_step = rng.randint(2, 5) # 2-5 hours simulated
        elif label in ["billing", "support"]:
            deadline_step = rng.randint(6, 12)
        elif label in ["follow_up", "meeting_request"]:
            deadline_step = rng.randint(12, 24)

        email = Email(
            id=eid,
            sender=tmpl["sender"],
            subject=tmpl["subject"],
            body=tmpl["body"],
            timestamp=timestamp,
            has_attachment=tmpl.get("has_attachment", False),
            is_customer=tmpl.get("is_customer", False),
            deadline_step=deadline_step
        )
        emails.append(email)
        ground_labels[eid] = label
        ground_priorities[eid] = _PRIORITY_MAP[label]
        if label == "spam":
            spam_ids.append(eid)
        if label in _REPLY_REQUIRED:
            reply_ids.append(eid)

    return {
        "emails": emails,
        "labels": ground_labels,
        "priorities": ground_priorities,
        "spam_ids": spam_ids,
        "reply_required_ids": reply_ids,
    }
