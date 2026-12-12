"""WhatsApp reminder sender (sandbox).

Seeded condition: the configured template payment_reminder_v3 is still
pending Meta approval, so sends fail with template_not_approved while the
older approved template payment_reminder_v2 works. Investigable via
app_logs + whatsapp_messages.
"""

APPROVED_TEMPLATES = {"payment_reminder_v2", "otp_login_v1"}


def send_reminder(conn, customer_id, now_epoch):
    template = conn.execute(
        "SELECT value FROM config WHERE key='whatsapp_template'").fetchone()["value"]
    if template not in APPROVED_TEMPLATES:
        error = "template_not_approved: %s pending Meta approval" % template
        conn.execute(
            "INSERT INTO whatsapp_messages (customer_id, template, status, sent_at, error)"
            " VALUES (?,?,?,?,?)", (customer_id, template, "failed", now_epoch, error))
        conn.execute(
            "INSERT INTO app_logs (ts, level, component, message) VALUES (?,?,?,?)",
            (now_epoch, "ERROR", "whatsapp",
             "send failed template=%s error=template_not_approved" % template))
        conn.commit()
        return {"status": "failed", "template": template, "error": error}
    conn.execute(
        "INSERT INTO whatsapp_messages (customer_id, template, status, sent_at, error)"
        " VALUES (?,?,?,?,?)", (customer_id, template, "delivered", now_epoch, None))
    conn.commit()
    return {"status": "delivered", "template": template, "error": None}
