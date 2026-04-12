"""
inference.py — Baseline inference script for Email Triage OpenEnv environment.

Mandatory stdout format:
    [START] task=<task_name> env=<benchmark> model=<model_name>
    [STEP]  step=<n> action=<action_str> reward=<0.00> done=<true|false> error=<msg|null>
    [END]   success=<true|false> steps=<n> score=<score> rewards=<r1,r2,...,rn>

Env vars:
    API_BASE_URL    LLM endpoint  (default: https://router.huggingface.co/v1)
    MODEL_NAME      Model ID      (default: Qwen/Qwen2.5-72B-Instruct)
    HF_TOKEN        API key
    EMAIL_TASK      Task to run   (default: runs all 3 tasks)
"""
from __future__ import annotations

import json
import os
import sys
import textwrap
from typing import Any, Dict, List, Optional

import requests
from openai import OpenAI

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

API_BASE_URL  = os.getenv("API_BASE_URL",  "https://router.huggingface.co/v1")
MODEL_NAME    = os.getenv("MODEL_NAME",    "Qwen/Qwen2.5-72B-Instruct")
HF_TOKEN      = os.getenv("HF_TOKEN")
API_KEY       = HF_TOKEN or os.getenv("OPENAI_API_KEY")
ENV_BASE_URL  = os.getenv("ENV_BASE_URL",  "http://localhost:7860")
BENCHMARK     = "email_triage_v1"

MAX_STEPS     = 30          # hard cap per episode (well within 20-min limit)
TEMPERATURE   = 0.2
MAX_TOKENS    = 512
SUCCESS_SCORE_THRESHOLD = 0.5   # score ≥ 0.5 → success

TASKS_TO_RUN = ["classify_single", "prioritize_inbox", "full_triage"]

VALID_LABELS = ["urgent", "follow_up", "informational", "spam",
                "meeting_request", "billing", "support"]

# ---------------------------------------------------------------------------
# Stdout log helpers (mandatory format)
# ---------------------------------------------------------------------------

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val  = str(done).lower()
    print(f"[STEP] step={step} action={action} reward={reward:.2f} done={done_val} error={error_val}", flush=True)


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}", flush=True)


# ---------------------------------------------------------------------------
# Environment HTTP client helpers
# ---------------------------------------------------------------------------

def env_reset(task_name: str, seed: int = 42) -> Dict[str, Any]:
    r = requests.post(f"{ENV_BASE_URL}/reset", json={"task_name": task_name, "seed": seed}, timeout=30)
    r.raise_for_status()
    return r.json()


def env_step(action: Dict[str, Any]) -> Dict[str, Any]:
    r = requests.post(f"{ENV_BASE_URL}/step", json={"action": action}, timeout=30)
    r.raise_for_status()
    return r.json()


def env_grade() -> float:
    r = requests.post(f"{ENV_BASE_URL}/grade", timeout=30)
    r.raise_for_status()
    return r.json().get("score", 0.0)


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = textwrap.dedent("""
You are an expert email triage assistant. Given an inbox of emails, you must process each email
by choosing ONE action per turn from the following:

ACTION TYPES:
  label_email            — assign a category label
  set_priority           — assign priority (1=urgent to 5=low)
  draft_reply            — write a reply for an email
  flag_spam              — mark an email as spam
  archive_email          — archive a processed email
  no_op                  — do nothing (avoid this, it incurs a penalty)
  batch_reply            — Reply addressing multiple related emails
  create_thread_summary  — Synthesizes email thread into an executive brief
  identify_duplicates    — Marks emails asking the same question
  forward_to             — Send email to appropriate department (Sales/Legal/Support)
  escalate               — Flag for manager review with reason
  assign_to_team_member  — Delegate with context
  create_calendar_event  — Extract meeting details and schedule
  set_reminder           — Follow up on email in N days
  search_history         — Look up previous emails from this sender
  request_clarification  — Reply asking for missing information
  mark_waiting_on        — Track emails pending external response
  flag_for_legal         — Send to compliance review

VALID LABELS: urgent, follow_up, informational, spam, meeting_request, billing, support

You MUST respond with a single valid JSON object and nothing else. Example formats:
  {"action_type": "label_email", "email_id": "email_42_000", "label": "urgent"}
  {"action_type": "set_priority", "email_id": "email_42_000", "priority": 1}
  {"action_type": "draft_reply", "email_id": "email_42_000", "reply_text": "Thank you."}
  {"action_type": "forward_to", "email_id": "email_42_000", "assignee": "Legal"}
  {"action_type": "create_calendar_event", "email_id": "email_42_000", "calendar_details": {"time": "10am"}}

Strategy:
1. Read all emails in the inbox first.
2. For each email, label it, then set its priority.
3. Manage threads coherently: process older emails first or create thread summaries.
4. Escalate crises and use valid delegation routing.
5. Archive emails once handled.
""").strip()


def build_user_prompt(obs: Dict[str, Any], step: int) -> str:
    inbox = obs.get("inbox", [])
    labels_applied = obs.get("labels_applied", {})
    priorities_assigned = obs.get("priorities_assigned", {})
    drafted_replies = obs.get("drafted_replies", {})
    last_result = obs.get("last_action_result", "")
    task_desc = obs.get("task_description", "")
    processed = obs.get("processed_count", 0)
    total = obs.get("total_emails", 0)

    email_summaries = []
    for e in inbox:
        eid = e["id"]
        label_status = labels_applied.get(eid, "— NOT LABELLED")
        pri_status = priorities_assigned.get(eid, "— NOT SET")
        reply_status = "drafted" if eid in drafted_replies else "not drafted"
        email_summaries.append(
            f"  [{eid}] From: {e['sender']}\n"
            f"  Subject: {e['subject']}\n"
            f"  Body: {e['body'][:200]}{'...' if len(e['body']) > 200 else ''}\n"
            f"  Attachment: {e['has_attachment']} | Label: {label_status} | Priority: {pri_status} | Reply: {reply_status}"
        )

    emails_block = "\n\n".join(email_summaries) if email_summaries else "No emails."

    return textwrap.dedent(f"""
        TASK: {task_desc}
        Step: {step} | Processed: {processed}/{total}
        Last action result: {last_result}

        === INBOX ===
        {emails_block}

        Choose your next action. Reply with a single valid JSON object only.
    """).strip()


# ---------------------------------------------------------------------------
# LLM action selection
# ---------------------------------------------------------------------------

def get_agent_action(
    client: OpenAI,
    obs: Dict[str, Any],
    step: int,
    history: List[Dict],
) -> Dict[str, Any]:
    """Call the LLM and parse a valid action JSON. Fallback to no_op on failure."""
    import re
    user_msg = build_user_prompt(obs, step)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *history[-6:],          # last 3 turns of context
        {"role": "user", "content": user_msg},
    ]

    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
        )
        raw = (completion.choices[0].message.content or "").strip()
        
        # Robustly extract JSON object using regex (non-greedy)
        match = re.search(r"\{.*?\}", raw, re.DOTALL)
        if match:
            json_str = match.group(0)
            action = json.loads(json_str)
        else:
            raise ValueError("No JSON object found in response.")
            
        history.append({"role": "assistant", "content": raw})
        return action
    except Exception as exc:
        print(f"[DEBUG] LLM parse error: {exc}", flush=True)
        return {"action_type": "no_op"}


# ---------------------------------------------------------------------------
# Single-task episode runner
# ---------------------------------------------------------------------------

def run_task(client: OpenAI, task_name: str) -> Dict[str, Any]:
    """
    Run one full episode for the given task.
    Returns {"score": float, "steps": int, "rewards": [...], "success": bool}
    """
    log_start(task=task_name, env=BENCHMARK, model=MODEL_NAME)

    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False
    history: List[Dict] = []

    try:
        reset_data = env_reset(task_name, seed=42)
        obs = reset_data.get("observation", {})
        done = reset_data.get("done", False)

        for step in range(1, MAX_STEPS + 1):
            if done:
                break

            action = get_agent_action(client, obs, step, history)
            action_str = json.dumps(action, separators=(",", ":"))

            try:
                step_data = env_step(action)
                obs      = step_data.get("observation", obs)
                reward   = float(step_data.get("reward", 0.0))
                done     = step_data.get("done", False)
                info     = step_data.get("info", {})
                # final score arrives from server when done=True
                if done and step_data.get("score") is not None:
                    score = float(step_data["score"])
                error = info.get("error") or None
            except Exception as exc:
                reward = 0.0
                done   = True
                error  = str(exc)
                print(f"[DEBUG] step error: {exc}", flush=True)

            rewards.append(reward)
            steps_taken = step
            log_step(step=step, action=action_str, reward=reward, done=done, error=error)

            if done:
                break

        # if server didn't return score, grade manually
        if score == 0.0:
            try:
                score = env_grade()
            except Exception:
                pass

        score   = min(max(score, 0.001), 0.999)
        success = score >= SUCCESS_SCORE_THRESHOLD

    except Exception as exc:
        print(f"[DEBUG] episode error: {exc}", flush=True)

    finally:
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

    return {"score": score, "steps": steps_taken, "rewards": rewards, "success": success}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    task_arg = os.getenv("EMAIL_TASK", "").strip()
    tasks = [task_arg] if task_arg else TASKS_TO_RUN

    all_results: Dict[str, Dict] = {}
    for task_name in tasks:
        print(f"\n{'='*60}", flush=True)
        print(f"Running task: {task_name}", flush=True)
        print('='*60, flush=True)
        result = run_task(client, task_name)
        all_results[task_name] = result

    # summary
    print("\n\n=== BASELINE SUMMARY ===", flush=True)
    total_score = 0.0
    for task_name, res in all_results.items():
        print(f"  {task_name:<22} score={res['score']:.3f}  success={res['success']}  steps={res['steps']}", flush=True)
        total_score += res["score"]
    if all_results:
        avg = total_score / len(all_results)
        print(f"\n  Average score: {avg:.3f}", flush=True)
        print(f"  Tasks passed (score≥{SUCCESS_SCORE_THRESHOLD}): "
              f"{sum(1 for r in all_results.values() if r['success'])}/{len(all_results)}", flush=True)


if __name__ == "__main__":
    main()
