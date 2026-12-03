"""Asynchronous external violation alerting (Telegram, Webhook, Email) with snapshot attachments."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.message import EmailMessage
import os
import queue
import smtplib
import threading
import time
from typing import Any

import cv2
import httpx
import numpy as np

from ppe_detector.config import load_yaml_config


@dataclass
class AlertDeliveryRecord:
    """Result record for a dispatched external alert."""

    channel: str
    status: str
    detail: str
    timestamp: str


@dataclass
class AlertConfig:
    """Resolved alert channel settings from config.yaml + environment variables."""

    cooldown_seconds: float = 15.0
    telegram_enabled: bool = False
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    webhook_enabled: bool = False
    webhook_url: str = ""
    email_enabled: bool = False
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_pass: str = ""
    email_to: str = ""

    @classmethod
    def from_env_and_yaml(cls) -> AlertConfig:
        raw = load_yaml_config()
        alerts_cfg = raw.get("alerts", {}) if isinstance(raw.get("alerts"), dict) else {}
        tg_cfg = alerts_cfg.get("telegram", {}) if isinstance(alerts_cfg.get("telegram"), dict) else {}
        wh_cfg = alerts_cfg.get("webhook", {}) if isinstance(alerts_cfg.get("webhook"), dict) else {}
        em_cfg = alerts_cfg.get("email", {}) if isinstance(alerts_cfg.get("email"), dict) else {}

        tg_token = os.environ.get(str(tg_cfg.get("bot_token_env", "TELEGRAM_BOT_TOKEN")), "").strip()
        tg_chat = os.environ.get(str(tg_cfg.get("chat_id_env", "TELEGRAM_CHAT_ID")), "").strip()
        tg_mode = tg_cfg.get("enabled", "auto")
        tg_on = bool(tg_token and tg_chat) if tg_mode in ("auto", True, "true") else False
        if tg_mode is False:
            tg_on = False

        wh_url = os.environ.get(str(wh_cfg.get("url_env", "PPE_WEBHOOK_URL")), "").strip()
        wh_mode = wh_cfg.get("enabled", "auto")
        wh_on = bool(wh_url) if wh_mode in ("auto", True, "true") else False
        if wh_mode is False:
            wh_on = False

        smtp_host = os.environ.get(str(em_cfg.get("smtp_host_env", "SMTP_HOST")), "").strip()
        smtp_port = int(os.environ.get("SMTP_PORT", em_cfg.get("smtp_port", 587)))
        smtp_user = os.environ.get(str(em_cfg.get("smtp_user_env", "SMTP_USER")), "").strip()
        smtp_pass = os.environ.get(str(em_cfg.get("smtp_pass_env", "SMTP_PASS")), "").strip()
        email_to = os.environ.get(str(em_cfg.get("to_env", "ALERT_EMAIL_TO")), "").strip()
        em_mode = em_cfg.get("enabled", "auto")
        em_on = (
            bool(smtp_host and smtp_user and smtp_pass and email_to)
            if em_mode in ("auto", True, "true")
            else False
        )
        if em_mode is False:
            em_on = False

        return cls(
            cooldown_seconds=float(alerts_cfg.get("external_cooldown_seconds", 15.0)),
            telegram_enabled=tg_on,
            telegram_bot_token=tg_token,
            telegram_chat_id=tg_chat,
            webhook_enabled=wh_on,
            webhook_url=wh_url,
            email_enabled=em_on,
            smtp_host=smtp_host,
            smtp_port=smtp_port,
            smtp_user=smtp_user,
            smtp_pass=smtp_pass,
            email_to=email_to,
        )


@dataclass
class _AlertJob:
    source: str
    violations: str
    track_id: int
    confidence: float
    in_danger_zone: bool
    jpeg_bytes: bytes | None
    created_at: str


class AlertDispatcher:
    """Non-blocking background dispatcher for Telegram, Webhook, and Email alerts."""

    def __init__(self, config: AlertConfig | None = None) -> None:
        self.config = config or AlertConfig.from_env_and_yaml()
        self._lock = threading.Lock()
        self._last_sent: dict[tuple[str, int, str], float] = {}
        self._history: list[AlertDeliveryRecord] = []
        self._queue: queue.Queue[_AlertJob | None] = queue.Queue(maxsize=64)
        self._stop = False
        self._thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._thread.start()

    @property
    def has_any_channel(self) -> bool:
        with self._lock:
            cfg = self.config
        return (
            cfg.telegram_enabled
            or cfg.webhook_enabled
            or cfg.email_enabled
        )

    def update_config(self, config: AlertConfig) -> None:
        """Update alert delivery configuration safely at runtime."""
        with self._lock:
            self.config = config
            self._last_sent.clear()

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            cfg = self.config
            recent = [
                {
                    "channel": r.channel,
                    "status": r.status,
                    "detail": r.detail,
                    "timestamp": r.timestamp,
                }
                for r in self._history[-20:][::-1]
            ]
        return {
            "channels": {
                "telegram": cfg.telegram_enabled,
                "webhook": cfg.webhook_enabled,
                "email": cfg.email_enabled,
            },
            "cooldown_seconds": cfg.cooldown_seconds,
            "recent_deliveries": recent,
        }

    def notify_violation(
        self,
        source: str,
        violations: str,
        track_id: int,
        confidence: float,
        in_danger_zone: bool = False,
        frame: np.ndarray | None = None,
        force: bool = False,
    ) -> bool:
        """Queue an external alert if a channel is enabled and cooldown has elapsed."""
        if not self.has_any_channel:
            return False

        now = time.monotonic()
        key = (source, track_id, violations)
        with self._lock:
            prev = self._last_sent.get(key)
            if not force and prev is not None and (now - prev) < self.config.cooldown_seconds:
                return False
            self._last_sent[key] = now

        jpeg_bytes: bytes | None = None
        if frame is not None:
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            if ok:
                jpeg_bytes = buf.tobytes()

        job = _AlertJob(
            source=source,
            violations=violations,
            track_id=track_id,
            confidence=round(float(confidence), 3),
            in_danger_zone=in_danger_zone,
            jpeg_bytes=jpeg_bytes,
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        try:
            self._queue.put_nowait(job)
            return True
        except queue.Full:
            return False

    def _record_delivery(self, channel: str, status: str, detail: str) -> None:
        rec = AlertDeliveryRecord(
            channel=channel,
            status=status,
            detail=detail,
            timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        with self._lock:
            self._history.append(rec)
            if len(self._history) > 100:
                self._history = self._history[-100:]

    def _worker_loop(self) -> None:
        while not self._stop:
            try:
                job = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if job is None:
                break
            self._dispatch_job(job)

    def _dispatch_job(self, job: _AlertJob) -> None:
        zone_tag = " [DANGER ZONE]" if job.in_danger_zone else ""
        caption = (
            f"🚨 PPE GUARD ALERT{zone_tag}\n"
            f"Violation: {job.violations}\n"
            f"Camera/Source: {job.source}\n"
            f"Worker ID: #{job.track_id} (conf {job.confidence})\n"
            f"Time (UTC): {job.created_at}"
        )

        if self.config.telegram_enabled:
            self._send_telegram(caption, job.jpeg_bytes)
        if self.config.webhook_enabled:
            self._send_webhook(job, caption)
        if self.config.email_enabled:
            self._send_email(job, caption)

    def _send_telegram(self, caption: str, jpeg_bytes: bytes | None) -> None:
        base = f"https://api.telegram.org/bot{self.config.telegram_bot_token}"
        try:
            with httpx.Client(timeout=10.0) as client:
                if jpeg_bytes:
                    resp = client.post(
                        f"{base}/sendPhoto",
                        data={"chat_id": self.config.telegram_chat_id, "caption": caption},
                        files={"photo": ("ppe_violation.jpg", jpeg_bytes, "image/jpeg")},
                    )
                else:
                    resp = client.post(
                        f"{base}/sendMessage",
                        json={"chat_id": self.config.telegram_chat_id, "text": caption},
                    )
                if resp.is_success:
                    self._record_delivery("telegram", "sent", "Delivered via Bot API")
                else:
                    self._record_delivery("telegram", "error", f"HTTP {resp.status_code}: {resp.text[:120]}")
        except Exception as exc:
            self._record_delivery("telegram", "error", str(exc)[:160])

    def _send_webhook(self, job: _AlertJob, caption: str) -> None:
        payload: dict[str, Any] = {
            "text": caption,
            "content": caption,
            "source": job.source,
            "violations": job.violations,
            "track_id": job.track_id,
            "confidence": job.confidence,
            "in_danger_zone": job.in_danger_zone,
            "created_at": job.created_at,
        }
        if job.jpeg_bytes:
            payload["snapshot_base64"] = base64.b64encode(job.jpeg_bytes).decode("ascii")
        try:
            with httpx.Client(timeout=10.0) as client:
                resp = client.post(self.config.webhook_url, json=payload)
                if resp.is_success:
                    self._record_delivery("webhook", "sent", f"HTTP {resp.status_code}")
                else:
                    self._record_delivery("webhook", "error", f"HTTP {resp.status_code}: {resp.text[:120]}")
        except Exception as exc:
            self._record_delivery("webhook", "error", str(exc)[:160])

    def _send_email(self, job: _AlertJob, caption: str) -> None:
        try:
            msg = EmailMessage()
            msg["Subject"] = f"[PPE Guard AI] {job.violations} on {job.source}"
            msg["From"] = self.config.smtp_user
            msg["To"] = self.config.email_to
            msg.set_content(caption)
            if job.jpeg_bytes:
                msg.add_attachment(
                    job.jpeg_bytes,
                    maintype="image",
                    subtype="jpeg",
                    filename="ppe_violation.jpg",
                )
            with smtplib.SMTP(self.config.smtp_host, self.config.smtp_port, timeout=10.0) as srv:
                srv.starttls()
                srv.login(self.config.smtp_user, self.config.smtp_pass)
                srv.send_message(msg)
            self._record_delivery("email", "sent", f"Sent to {self.config.email_to}")
        except Exception as exc:
            self._record_delivery("email", "error", str(exc)[:160])

    def close(self) -> None:
        self._stop = True
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=2.0)
