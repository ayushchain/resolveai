"""Collections dashboard aggregation.

KNOWN SEEDED BUG (for the assignment demo): the dashboard day boundary uses
UTC instead of the business timezone (Asia/Kolkata, IST = UTC+5:30), so
payments made between 00:00 and 05:30 IST are attributed to the previous
day and "today's collections" under-reports in the evening.
"""
from datetime import datetime, timedelta, timezone

# Offset of the dashboard's reporting day boundary from UTC.
# Business timezone is Asia/Kolkata (UTC+5:30) per config.business_timezone.
DAY_BOUNDARY_OFFSET = timedelta(hours=0)


def day_start_epoch(now_epoch, offset=None):
    """Epoch of the start of the reporting day containing now_epoch."""
    offset = DAY_BOUNDARY_OFFSET if offset is None else offset
    tz = timezone(offset)
    local = datetime.fromtimestamp(now_epoch, tz)
    start = local.replace(hour=0, minute=0, second=0, microsecond=0)
    return int(start.timestamp())


def today_collections(conn, now_epoch):
    """What the dashboard shows: successful payments since day boundary."""
    start = day_start_epoch(now_epoch)
    row = conn.execute(
        "SELECT COALESCE(SUM(amount),0) AS total, COUNT(*) AS n FROM payments"
        " WHERE status='success' AND paid_at >= ? AND paid_at <= ?",
        (start, now_epoch)).fetchone()
    return {"total": row["total"], "count": row["n"], "day_start_epoch": start}
