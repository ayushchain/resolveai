"""Dialer calling-window enforcement.

The 19:00 IST cutoff is an intentional COMPLIANCE rule (config rows flagged
compliance=1), not a bug: outbound collection calls are only permitted
09:00-19:00 IST. Agents reporting "cannot call after 7 PM" are hitting this
rule working as designed.
"""
from datetime import datetime, timedelta, timezone

IST = timezone(timedelta(hours=5, minutes=30))


def calling_window(conn):
    rows = dict(conn.execute(
        "SELECT key, value FROM config WHERE key IN"
        " ('calling_window_start','calling_window_end')").fetchall())
    return rows["calling_window_start"], rows["calling_window_end"]


def can_call(conn, epoch):
    start, end = calling_window(conn)
    local = datetime.fromtimestamp(epoch, IST).strftime("%H:%M")
    if start <= local < end:
        return True, "within calling window %s-%s IST" % (start, end)
    return False, ("outside_calling_window: calls permitted %s-%s IST "
                   "(compliance rule), attempted at %s IST" % (start, end, local))
