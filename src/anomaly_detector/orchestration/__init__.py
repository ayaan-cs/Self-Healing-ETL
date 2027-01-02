"""Phase 5: Prefect flows, Slack alerts and the model registry around the approval queue.

Detection flows only record proposals. An action runs only in the apply flow, and only for a
decision a person approved with a signed token in the approval queue.
"""
