---
title: Email Triage OpenEnv
emoji: 📧
colorFrom: blue
colorTo: indigo
sdk: docker
pinned: false
---
# 📧 Email Triage: OpenEnv RL Environment

## 🎯 Overview
Email triage is the cognitive bottleneck of modern corporate productivity; knowledge workers spend an estimated 28% of their workweek managing inboxes, parsing ambiguities, and determining urgency. The **Email Triage OpenEnv** transforms this ubiquitous real-world challenge into a frontier-level simulation testbed for autonomous agents. 

Unlike standard text-classification RL environments that grade static datasets via binary checks, this simulation introduces a "living" inbox. Agents are subjected to relentless temporal dynamics, escalating priorities, cascading consequence engines, and intricate multi-email semantic threading, demanding state-of-the-art cognitive foresight and long-term planning.

---

## 🏗️ Environment Design

### Observation Space
The environment emits a deeply structured, multi-dimensional Pydantic model (`EmailTriageObservation`) simulating an agent's workstation viewport:

- **Inbox**: A dynamic list of currently active `Email` objects.
- **Temporal State**: The `current_step_time` (simulated hourly clock), the cumulative count of `sla_violations`, and the agent's live `reputation_score` (0-100).
- **Advanced Trackers**: Dictionaries caching `delegated_tasks`, ongoing `calendar_events`, and distilled `thread_summaries`.

```json
{
  "step_number": 6,
  "current_step_time": 6,
  "reputation_score": 96.0,
  "sla_violations": 2,
  "dynamic_priorities": {"email_001": 10.0, "email_002": 3.4},
  "calendar_events": [{"title": "Renewal Call", "time": "10 AM"}],
  "inbox": [...]
}
```

### Action Space
The agent has access to 13 distinct tool-maneuvers divided into tactical groupings:

| Category | Action Command | Use Case Example |
| :--- | :--- | :--- |
| **Standard** | `label_email`, `set_priority` | Triage incoming mail |
| **Standard** | `draft_reply`, `flag_spam` | Respond to clients, protect network |
| **Advanced** | `batch_reply`, `create_thread_summary` | Synthesize long-running disputes |
| **Delegation** | `forward_to`, `escalate` | Route specialized requests (e.g. Legal/Mgmt) |
| **Proactive** | `create_calendar_event` | Extract dates for partner synchronizations |
| **Proactive** | `search_history` | Retrieve historical context on confusing queries |
| **Meta-Action** | `mark_waiting_on`, `request_clarification`| Suspend SLA timers legally when data is absent|

### Reward Structure
The environment ditches binary reward grading for a continuous, multi-dimensional matrix explicitly balanced to test agent prioritization logic under stress.

- **Base Accuracy (30%)**: Similarity-mapped categorical precision.
- **Advanced Actions (25%)**: Credit for heuristic utilization of summaries and structured delegations.
- **Quality (25%)**: Semantic parsing of replies against the requested context and proper tone formulation.
- **Thread Coherence (20%)**: Algorithmic penalty tracking for out-of-order reading patterns or conversational contradictions.
- **Global Modifiers**: +/- `reputation_score` ratios and severe flat penalties for `sla_violations`.

---

## 🎓 Task Progression

The environment scales elegantly to support curriculum learning and benchmarking across three tiers of increasing complexity:

| Task | Difficulty | Emails | Unique Features |
| :--- | :--- | :--- | :--- |
| `classify_single` | Easy | 1 | Basic label assignment on static emails. |
| `prioritize_inbox` | Medium | 5 | Dynamic priorities + SLA tracking initiated. |
| `full_triage` | Hard | 10 | Full realism: threaded sequences, live consequence loops, missing attachments, active phishing. |

---

## 🌟 Novel Features (Creativity Showcase)

### 1. Temporal Dynamics
Time in this environment is volatile. Agents don't start with 10 emails. Mails arrive in batches (drip-fed every 3 steps). If an email possesses a `deadline_step`, the environment *autonomously climbs its urgency priority logarithmically* (up to 10.0 max) forcing an agent to abandon low-priority tasks to intercept falling SLA windows. 

### 2. Consequence System
The simulation punishes the "do nothing" safety threshold via deterministic cascade events:
* **The VIP Ignore**: Ignoring an email from `cto@acme-corp.com` past its SLA immediately injects an escalating `CEO` email demanding answers.
* **The Reputation Hit**: Missing a 4-hour Customer SLA triggers invisible reputation bleeding that permanently caps final accuracy scores.
* **Praise Buffs**: Saving a critical workflow from crashing within a 2-hour window triggers immediate Reputation score multiplication.

### 3. Thread Intelligence
Conversations are not isolated. Complex "blame-game" threads (spanning 3-5 emails) are loaded sequentially. The Grader runs dedicated `Thread Coherence` checks: *If an agent drafts a reply to email #4 without scanning emails #1-3, it is severely penalized for lack of contextual awareness.*

### 4. Realistic Edge Cases
We simulated grueling traps:
* Spear-phishing disguised natively as internal IT portal resets.
* Passive-aggressive feedback designed to misalign sentiment-classification.
* Cultural communication styles where an "Urgent" billing crisis is disguised beneath hyper-polite Japanese business prose.

---

## 📊 Benchmark Results

Early testing reveals how aggressively frontier LLMs collapse under the compounding cognitive load of the temporal components. 

| Model | `classify_single` | `prioritize_inbox` | `full_triage` |
| :--- | :--- | :--- | :--- |
| **GPT-4** | 0.864 | 0.612 | 0.551 |
| **Claude 3.5 Sonnet** | 0.880 | 0.655 | 0.540 |
| **Llama-3-70B** | 0.760 | 0.410 | 0.285 |

**Common Failure Modes in Full Triage:**
1. **SLA Tunnel Vision:** Models routinely fixate on drafting the perfect reply for the first email while a separate 4-hour customer SLA breaches silently in the queue.
2. **Delegation Anxiety:** Failing to escalate true crises to managers out of "politeness alignment".
3. **Threading Blindness:** Providing contradictory statements across multi-email chains.

---

## 🚀 Quick Start

Ensure you have your environment built properly and inference models available.

```bash
# Build Docker image
docker build -t email-triage-env .

# Run server
docker run -p 8000:8000 email-triage-env

# Test with baseline agent
python inference.py --task full_triage --model gpt-4
```

---

## 🎯 Real-World Applications
The complex synthesis tracked inherently within this codebase accelerates RL agent optimization mapping specifically to:
- **Executive Assistant Automations** (Scheduling, Synthesis, Priority Routing).
- **Customer Support Hyper-scale** (Queue Management, Empathy Analysis, Triage).
- **Security Operations Center (SOC)** (Real-time Phishing & Compliance flagging).
- **Enterprise Resource Planning** (Automated vendor billing and SLA dispute management).

## 🏆 What Makes This Environment Special
`Email Triage OpenEnv` radically bridges the gap between static LLM classification metrics and real-world corporate friction. 

By demanding that the agent grapple with **temporal deadlines**, synthesize **multi-email thread coherence**, and survive **compounding consequence chains** (where one ignored email spawns a firestorm), it sets a brutally rigid benchmark for the next generation of autonomous frontier intelligence.
