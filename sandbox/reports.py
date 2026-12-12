"""Reporting module (sandbox).

There is intentionally NO report-download feature here: collections data is
only visible on the dashboard. "We need an option to download reports" is
therefore a genuine new-feature request and exercises the product/PRD path.
"""


def available_reports():
    return [
        {"name": "daily_collections", "delivery": "dashboard_only", "download": False},
        {"name": "agent_productivity", "delivery": "dashboard_only", "download": False},
    ]
