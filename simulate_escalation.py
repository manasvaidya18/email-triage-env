import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from env.environment import EmailTriageEnv
from env.models import EmailTriageAction

def run_simulation():
    env = EmailTriageEnv(task_name="full_triage", seed=101)
    # We use seed 101 to get a random mix
    
    print("=== TEMPORAL EMAIL TRIAGE SIMULATION ===")
    res = env.reset()
    obs = res.observation
    
    print(f"\nInitial Setup:")
    print(f"Inbox count: {len(obs.inbox)} | Queued: {obs.total_emails - len(obs.inbox)}")
    
    # Let's find an email with a deadline to watch escalate
    watch_email = next((e for e in env._all_emails if e.deadline_step is not None), obs.inbox[0])
    # Ensure it's in the inbox for visibility (if it was queued, we artificially add it for the demo)
    if watch_email not in obs.inbox:
        obs.inbox.append(watch_email)
        env._inbox.append(watch_email)
        env._email_arrival_times[watch_email.id] = 0
        
    base_pri = env._ground_truth_priorities.get(watch_email.id)
    print(f"Watching Email: {watch_email.subject}")
    print(f"Base Priority: {base_pri} | Deadline Step: {watch_email.deadline_step}")
    
    print("\n--- stepping 10 times ---")
    for step in range(1, 11):
        # We will just do a "no_op" to pass time and let dynamics run
        action = EmailTriageAction(action_type="no_op")
        step_res = env.step(action)
        obs = step_res.observation
        
        dyn_pri = obs.dynamic_priorities.get(watch_email.id, base_pri)
        rep = obs.reputation_score
        slas = obs.sla_violations
        
        inbox_len = len(obs.inbox)
        events = obs.last_action_result.split("| Events: ")[-1] if "| Events: " in obs.last_action_result else "None"
        
        print(f"Step {step:02d} | T+{obs.current_step_time}h | " 
              f"Inbox: {inbox_len} | SLA Breaches: {slas} | Rep: {rep:.1f} | "
              f"Watchee Priority: {dyn_pri:.2f} | Events: {events}")

if __name__ == "__main__":
    run_simulation()
