---
title: Email Triage OpenEnv
emoji: 📧
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---
# OpenEnv: Email Triage Environment

## Overview

**Email Triage** is a real-world reinforcement learning environment built on the [OpenEnv](https://github.com/openenv) spec. It simulates a corporate email inbox where an AI agent must process emails by classifying them, assigning priorities, drafting replies, and identifying spam — exactly how a human assistant would.

This environment is designed to benchmark agent capabilities in:
- **Language understanding** (reading email content)
- **Multi-step decision making** (triage pipeline)
- **Instruction following** (structured action space)
- **Partial-credit reasoning** (shaped reward function)

---

## Motivation

Email triage is one of the most common knowledge-worker tasks. A capable AI assistant should be able to handle a realistic inbox with urgency detection, reply drafting, and spam filtering — all of which require genuine natural language understanding. This environment fills a gap in the OpenEnv ecosystem by providing a high-quality, reproducible NLP task grounded in everyday business operations.

---

## Observation Space

Each `reset()` or `step()` returns an `EmailTriageObservation` object:

| Field | Type | Description |
|---|---|---|
| `inbox` | `List[Email]` | All emails in the current episode (id, sender, subject, body, timestamp, has_attachment) |
| `current_email_id` | `str` | ID of the first unprocessed email |
| `processed_count` | `int` | Emails with at least one action applied |
| `total_emails` | `int` | Total inbox size |
| `step_number` | `int` | Current episode step |
| `task_name` | `str` | Active task |
| `task_description` | `str` | Natural language instructions |
| `last_action_result` | `str` | Feedback from last action |
| `labels_applied` | `Dict[str,str]` | email_id → label |
| `priorities_assigned` | `Dict[str,int]` | email_id → priority |
| `drafted_replies` | `Dict[str,str]` | email_id → reply draft |

---

## Action Space

Each `step()` receives an `EmailTriageAction`:

| `action_type` | Required Fields | Description |
|---|---|---|
| `label_email` | `email_id`, `label` | Assign a category label |
| `set_priority` | `email_id`, `priority` | Assign urgency 1–5 |
| `draft_reply` | `email_id`, `reply_text` | Write a reply |
| `flag_spam` | `email_id` | Mark as spam |
| `archive_email` | `email_id` | Archive handled email |
| `no_op` | — | Do nothing (penalised) |

**Valid labels:** `urgent`, `follow_up`, `informational`, `spam`, `meeting_request`, `billing`, `support`

---

## Tasks

| Task | Difficulty | Emails | Max Steps | Success Threshold |
|---|---|---|---|---|
| `classify_single` | 🟢 Easy | 1 | 5 | 1.0 |
| `prioritize_inbox` | 🟡 Medium | 5 | 20 | 0.6 |
| `full_triage` | 🔴 Hard | 10 | 50 | 0.5 |

### Task 1: `classify_single` (Easy)
One email is presented. The agent must assign the correct category label. Tests basic reading comprehension and label understanding.

### Task 2: `prioritize_inbox` (Medium)
Five diverse emails across all categories. Agent must assign correct labels **and** appropriate priorities (1–5). Tests multi-step reasoning and urgency detection.

### Task 3: `full_triage` (Hard)
Ten emails including spam. Agent must: assign labels, set priorities, draft context-aware replies for action-required emails, and flag spam. Tests the full triage pipeline.

---

## Reward Function

Per-step shaped rewards encourage meaningful partial progress:

| Action | Reward |
|---|---|
| Correct label | `+0.40` |
| Wrong label | `-0.10` |
| Priority exact match | `+0.30` |
| Priority off by 1 | `+0.20` |
| Priority off by 2+ | `+0.10 or less` |
| Good reply (≥150 chars) | `+0.30` |
| Good reply (30–150 chars) | `+0.25` |
| Reply-required bonus | `+0.05` |
| Correct spam flag | `+0.30` |
| False-positive spam | `-0.20` |
| `no_op` | `-0.05` |
| Unknown email_id | `-0.02` |

Final episode scores are computed by each task's grader (0.0–1.0).

---

## Baseline Scores

Measured using `Qwen/Qwen2.5-72B-Instruct` via Hugging Face Inference API:

| Task | Score | Success |
|---|---|---|
| `classify_single` | ~0.80 | ✅ |
| `prioritize_inbox` | ~0.55 | ✅ |
| `full_triage` | ~0.40 | ❌ |
| **Average** | **~0.58** | |

---

## Setup & Usage

### Local Development

```bash
# 1. Clone and enter project
cd email_triage_env

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start the server
uvicorn server.main:app --host 0.0.0.0 --port 7860

# 4. Run inference (in another terminal)
export HF_TOKEN=hf_your_token_here
export API_BASE_URL=https://router.huggingface.co/v1
export MODEL_NAME=Qwen/Qwen2.5-72B-Instruct
python inference.py
```

### Docker

```bash
docker build -t email-triage-openenv .
docker run -p 7860:7860 \
  -e HF_TOKEN=hf_your_token \
  -e API_BASE_URL=https://router.huggingface.co/v1 \
  -e MODEL_NAME=Qwen/Qwen2.5-72B-Instruct \
  email-triage-openenv
```

### API Quick Reference

```bash
# Reset environment
curl -X POST http://localhost:7860/reset \
  -H "Content-Type: application/json" \
  -d '{"task_name": "classify_single", "seed": 42}'

# Submit action
curl -X POST http://localhost:7860/step \
  -H "Content-Type: application/json" \
  -d '{"action": {"action_type": "label_email", "email_id": "email_42_000", "label": "urgent"}}'

# Get current state
curl http://localhost:7860/state

# List tasks
curl http://localhost:7860/tasks
```

---

## Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `HF_TOKEN` | ✅ | — | Hugging Face / API key |
| `API_BASE_URL` | ✅ | `https://router.huggingface.co/v1` | LLM endpoint |
| `MODEL_NAME` | ✅ | `Qwen/Qwen2.5-72B-Instruct` | Model identifier |
| `ENV_BASE_URL` | ❌ | `http://localhost:7860` | Environment server URL |
| `EMAIL_TASK` | ❌ | all 3 tasks | Specific task to run |

---

## Project Structure

```
email_triage_env/
├── env/
│   ├── __init__.py
│   ├── models.py          # Pydantic: Email, Observation, Action, Reward
│   ├── environment.py     # EmailTriageEnv (reset/step/state)
│   └── data_generator.py  # Deterministic synthetic email generator
├── tasks/
│   ├── __init__.py
│   └── graders.py         # Task graders + TASK_REGISTRY
├── server/
│   ├── __init__.py
│   └── main.py            # FastAPI HTTP server
├── inference.py           # Baseline inference script
├── openenv.yaml           # OpenEnv metadata
├── requirements.txt
├── Dockerfile
└── README.md
```
