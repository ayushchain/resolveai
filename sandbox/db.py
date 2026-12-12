"""Sandbox database: schema + deterministic seed data.

The sandbox simulates "now" as 20:30 IST on the day it is seeded, so the
dashboard timezone bug is reproducible whenever the demo is run: payments
made in the early IST morning fall on the previous UTC day and are dropped
by the buggy UTC day-boundary aggregation.
"""
import os
import sqlite3
from datetime import datetime, timedelta, timezone

IST = timezone(timedelta(hours=5, minutes=30))
DEFAULT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "sandbox.db")

SCHEMA = """
CREATE TABLE agents (id INTEGER PRIMARY KEY, name TEXT, team TEXT);
CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, phone TEXT, segment TEXT);
CREATE TABLE payments (
    id INTEGER PRIMARY KEY, txn_id TEXT UNIQUE, customer_id INTEGER,
    agent_id INTEGER, amount REAL, status TEXT, paid_at INTEGER);
CREATE TABLE whatsapp_messages (
    id INTEGER PRIMARY KEY, customer_id INTEGER, template TEXT,
    status TEXT, sent_at INTEGER, error TEXT);
CREATE TABLE call_attempts (
    id INTEGER PRIMARY KEY, agent_id INTEGER, customer_id INTEGER,
    attempted_at INTEGER, outcome TEXT, reason TEXT);
CREATE TABLE config (key TEXT PRIMARY KEY, value TEXT, compliance INTEGER DEFAULT 0);
CREATE TABLE app_logs (
    id INTEGER PRIMARY KEY, ts INTEGER, level TEXT, component TEXT, message TEXT);
"""


def connect(path=None):
    path = path or DEFAULT_PATH
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def _epoch(dt):
    return int(dt.timestamp())


def seed(path=None, now=None):
    """(Re)create the sandbox DB. `now` defaults to today 20:30 IST."""
    path = path or DEFAULT_PATH
    if os.path.exists(path):
        os.remove(path)
    conn = connect(path)
    conn.executescript(SCHEMA)

    if now is None:
        today_ist = datetime.now(IST).date()
        now = datetime(today_ist.year, today_ist.month, today_ist.day, 20, 30, tzinfo=IST)
    day = now.date()

    def at(d, hh, mm):
        return _epoch(datetime(d.year, d.month, d.day, hh, mm, tzinfo=IST))

    yesterday = day - timedelta(days=1)

    conn.executemany("INSERT INTO agents VALUES (?,?,?)", [
        (1, "Priya Nair", "Collections North"),
        (2, "Rahul Verma", "Collections North"),
        (3, "Sneha Kulkarni", "Collections West"),
    ])
    conn.executemany("INSERT INTO customers VALUES (?,?,?,?)", [
        (1, "Amit Sharma", "+91-9810000001", "retail"),
        (2, "Kavita Singh", "+91-9810000002", "retail"),
        (3, "Mohd Faizan", "+91-9810000003", "sme"),
        (4, "Lakshmi Iyer", "+91-9810000004", "retail"),
        (5, "Vikram Joshi", "+91-9810000005", "sme"),
    ])

    # Payments. The 00:15 IST payment is the one the UTC-boundary bug drops:
    # 00:15 IST = 18:45 UTC on the *previous* UTC day.
    payments = [
        ("TXN-9001", 1, 1, 12500.0, "success", at(day, 0, 15)),
        ("TXN-9002", 2, 1, 8200.0, "success", at(day, 9, 40)),
        ("TXN-9003", 3, 2, 21000.0, "success", at(day, 13, 5)),
        ("TXN-9004", 4, 3, 4750.0, "success", at(day, 17, 55)),
        ("TXN-9005", 5, 2, 19999.0, "success", at(day, 20, 5)),
        ("TXN-9006", 1, 1, 3000.0, "refunded", at(day, 11, 20)),
        ("TXN-8990", 2, 3, 15600.0, "success", at(yesterday, 16, 30)),
        ("TXN-8991", 3, 1, 9900.0, "success", at(yesterday, 23, 30)),
    ]
    conn.executemany(
        "INSERT INTO payments (txn_id, customer_id, agent_id, amount, status, paid_at)"
        " VALUES (?,?,?,?,?,?)", payments)

    conn.executemany(
        "INSERT INTO whatsapp_messages (customer_id, template, status, sent_at, error)"
        " VALUES (?,?,?,?,?)", [
            (1, "payment_reminder_v3", "failed", at(day, 10, 0),
             "template_not_approved: payment_reminder_v3 pending Meta approval"),
            (2, "payment_reminder_v3", "failed", at(day, 10, 1),
             "template_not_approved: payment_reminder_v3 pending Meta approval"),
            (3, "payment_reminder_v2", "delivered", at(yesterday, 10, 0), None),
        ])

    conn.executemany(
        "INSERT INTO call_attempts (agent_id, customer_id, attempted_at, outcome, reason)"
        " VALUES (?,?,?,?,?)", [
            (1, 1, at(day, 18, 45), "connected", None),
            (2, 3, at(day, 19, 5), "blocked", "outside_calling_window"),
            (3, 4, at(day, 19, 20), "blocked", "outside_calling_window"),
            (1, 5, at(day, 20, 10), "blocked", "outside_calling_window"),
        ])

    conn.executemany("INSERT INTO config VALUES (?,?,?)", [
        ("business_timezone", "Asia/Kolkata", 0),
        ("calling_window_start", "09:00", 1),
        ("calling_window_end", "19:00", 1),
        ("whatsapp_template", "payment_reminder_v3", 0),
        ("dashboard_cache_ttl_seconds", "60", 0),
        ("simulated_now_epoch", str(_epoch(now)), 0),
    ])

    logs = [
        (at(day, 8, 0), "INFO", "dashboard", "daily aggregation job started"),
        (at(day, 8, 1), "INFO", "dashboard", "cache refreshed, ttl=60s"),
        (at(day, 10, 0), "ERROR", "whatsapp",
         "send failed template=payment_reminder_v3 error=template_not_approved"),
        (at(day, 10, 1), "ERROR", "whatsapp",
         "send failed template=payment_reminder_v3 error=template_not_approved"),
        (at(day, 19, 5), "WARN", "dialer",
         "call blocked agent=2 reason=outside_calling_window window_end=19:00 IST"),
        (at(day, 19, 20), "WARN", "dialer",
         "call blocked agent=3 reason=outside_calling_window window_end=19:00 IST"),
        (at(day, 20, 29), "INFO", "dashboard", "cache refreshed, ttl=60s"),
    ]
    conn.executemany(
        "INSERT INTO app_logs (ts, level, component, message) VALUES (?,?,?,?)", logs)

    conn.commit()
    return conn


def simulated_now(conn):
    row = conn.execute(
        "SELECT value FROM config WHERE key='simulated_now_epoch'").fetchone()
    return int(row["value"])
