# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Error reports a visitor chooses to send: a failed run's log and settings, by email.

Off unless the host's environment (a Space's secrets) names a mail server, so the code says
nothing of where reports go:

    DEMO_REPORT_SMTP       host:port (465: TLS from the start; otherwise STARTTLS)
    DEMO_REPORT_USER       its login
    DEMO_REPORT_PASSWORD   its password (an app password or an API key)
    DEMO_REPORT_TO         who receives the reports
    DEMO_REPORT_FROM       the sender address (default: DEMO_REPORT_USER)
"""
import os
import smtplib
import ssl
import threading
import time
from email.message import EmailMessage

#: Reports sent from one session, and from the whole app in a day, at most: a button anyone
#: can press must not fill an inbox.
PER_SESSION, PER_DAY = 5, 100
_sent: dict[str, int] = {}
_day: list = [0.0, 0]   # [start of the counted day, reports that day]
_lock = threading.Lock()


def enabled() -> bool:
    """Whether reports can be sent (the mail server and the recipient are configured)."""
    return all(os.environ.get(k) for k in ("DEMO_REPORT_SMTP", "DEMO_REPORT_USER",
                                           "DEMO_REPORT_PASSWORD", "DEMO_REPORT_TO"))


def take_slot(session: str) -> bool:
    """Count one report from ``session``; False when it or the app is over its limit."""
    with _lock:
        if time.time() - _day[0] > 86400:
            _day[:] = [time.time(), 0]
        if _sent.get(session, 0) >= PER_SESSION or _day[1] >= PER_DAY:
            return False
        _sent[session] = _sent.get(session, 0) + 1
        _day[1] += 1
        return True


def send(subject: str, body: str, attachments: dict[str, str]) -> None:
    """Email one report: ``attachments`` are ``{file name: text}``. Raises on failure
    (``OSError``, ``smtplib.SMTPException``)."""
    env = os.environ
    host, _, port = env["DEMO_REPORT_SMTP"].rpartition(":")
    msg = EmailMessage()
    msg["Subject"], msg["To"] = subject, env["DEMO_REPORT_TO"]
    msg["From"] = env.get("DEMO_REPORT_FROM") or env["DEMO_REPORT_USER"]
    msg.set_content(body)
    for name, text in attachments.items():
        msg.add_attachment(text.encode(), maintype="text", subtype="plain", filename=name)
    tls = ssl.create_default_context()   # the server's certificate checked: the password
    if port == "465":                      # goes to it
        server = smtplib.SMTP_SSL(host, int(port), timeout=30, context=tls)
    else:
        server = smtplib.SMTP(host, int(port), timeout=30)
    with server:
        if port != "465":
            server.starttls(context=tls)
        server.login(env["DEMO_REPORT_USER"], env["DEMO_REPORT_PASSWORD"])
        server.send_message(msg)
