"""Real-time local web dashboard for monitoring live EP-GRPO training and evaluation."""

from ep_grpo.dashboard.server import create_dashboard_app, launch_dashboard

__all__ = ["create_dashboard_app", "launch_dashboard"]
