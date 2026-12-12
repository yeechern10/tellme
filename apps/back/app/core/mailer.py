"""Email for the daily digest: an SMTP sender and the digest message."""

import html
import smtplib
from email.message import EmailMessage
from typing import Optional, Protocol

from ..core.config import Settings


class Mailer(Protocol):
    def send(self, to: str, subject: str, text: str, html: str) -> None: ...


class SmtpMailer:
    def __init__(self, settings: Settings):
        self.settings = settings

    def send(self, to: str, subject: str, text: str, html_body: str) -> None:
        s = self.settings
        message = EmailMessage()
        message["From"], message["To"], message["Subject"] = s.SMTP_FROM, to, subject
        message.set_content(text)
        message.add_alternative(html_body, subtype="html")
        with smtplib.SMTP(s.SMTP_HOST, s.SMTP_PORT, timeout=30) as smtp:
            if s.SMTP_STARTTLS:
                smtp.starttls()
            if s.SMTP_USERNAME:
                smtp.login(s.SMTP_USERNAME, s.SMTP_PASSWORD.get_secret_value() if s.SMTP_PASSWORD else "")
            smtp.send_message(message)


def mailer_from_settings(settings: Settings) -> Optional[Mailer]:
    """An SMTP mailer, or None when SMTP_HOST or SMTP_FROM is unset (no emails are sent)."""
    if not settings.SMTP_HOST or not settings.SMTP_FROM:
        return None
    return SmtpMailer(settings)


def _when(event) -> str:
    start, end = event.published_at_range_start, event.published_at_range_end
    if start and end and start.date() != end.date():
        return f"{start:%Y-%m-%d} to {end:%Y-%m-%d}"
    return f"{(end or start):%Y-%m-%d}" if (end or start) else ""


def render_digest(user: dict, items: list) -> tuple[str, str, str]:
    """(subject, text, html) for a user's digest; items are (event, rank, matched_by) as Today returns them."""
    count = len(items)
    subject = f"TellMe: {count} event{'s' if count != 1 else ''} for you"
    text_parts, html_parts = [f"Hello {user.get('username', '')},", ""], [
        f"<p>Hello {html.escape(user.get('username', ''))},</p>"]
    for event, _rank, matched in items:
        why = ", ".join(m["label"] for m in matched)
        importance = f"{event.importance_score:.2f}" if event.importance_score is not None else "-"
        text_parts += [event.title, f"{_when(event)} | importance {importance} | why: {why}", event.summary or "", ""]
        html_parts.append(
            f"<h3>{html.escape(event.title)}</h3><p><small>{html.escape(_when(event))} | importance {importance} | "
            f"why: {html.escape(why)}</small></p><p>{html.escape(event.summary or '')}</p>")
    return subject, "\n".join(text_parts), "\n".join(html_parts)
