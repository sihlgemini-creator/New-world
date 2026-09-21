"""Telegram notifier + alert_emitter integration tests (fully offline)."""

from __future__ import annotations

from stgy01 import runtime
from stgy01.config import Settings
from stgy01.nodes.alert_emitter import alert_emitter
from stgy01.notify.telegram import TelegramNotifier


class FakeNotifier:
    configured = True

    def __init__(self) -> None:
        self.sent: list[str] = []

    def send(self, text: str) -> bool:
        self.sent.append(text)
        return True


def _settings(tmp_path) -> Settings:
    return Settings(chroma_dir=str(tmp_path / "chroma"), project_root=tmp_path)


def test_notifier_unconfigured_is_noop(monkeypatch):
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("network called")),
    )
    notifier = TelegramNotifier("", "")
    assert notifier.configured is False
    assert notifier.send("hello") is False  # never touches the network


def test_notifier_failure_is_swallowed(monkeypatch):
    import urllib.error

    def boom(*a, **k):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr("urllib.request.urlopen", boom)
    notifier = TelegramNotifier("token", "123")
    assert notifier.configured is True
    assert notifier.send("hello") is False  # logs a warning, does not raise


def test_notifier_send_format(monkeypatch):
    captured: dict = {}

    class Resp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        captured["url"] = req.full_url
        captured["body"] = req.data.decode("utf-8")
        return Resp()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    notifier = TelegramNotifier("TOK123", "456")
    assert notifier.send("P&L +1325 INR") is True
    assert captured["url"] == "https://api.telegram.org/botTOK123/sendMessage"
    assert "chat_id=456" in captured["body"]
    assert "P%26L" in captured["body"] or "P&L" in captured["body"]


def test_alert_emitter_sends_telegram(tmp_path):
    runtime.reset_runtime()
    runtime.configure(settings=_settings(tmp_path), notifier=FakeNotifier())
    try:
        state = {
            "cycle": 7,
            "alerts": ["earlier alert", "ORDER FIRED X"],
            "alerts_emitted_count": 1,
        }
        result = alert_emitter(state)

        notifier = runtime.get_notifier()
        assert len(notifier.sent) == 1
        assert "STGY-01 MONITOR | cycle 7" in notifier.sent[0]
        assert "ORDER FIRED X" in notifier.sent[0]
        assert "earlier alert" not in notifier.sent[0]  # only NEW alerts
        assert result["alerts_emitted_count"] == 2

        # no new alerts -> no new telegram message
        alert_emitter({**state, **result})
        assert len(notifier.sent) == 1
    finally:
        runtime.reset_runtime()


def test_alert_emitter_skips_telegram_when_unconfigured(tmp_path, monkeypatch):
    runtime.reset_runtime()
    runtime.configure(
        settings=_settings(tmp_path),
        notifier=TelegramNotifier("", ""),
    )
    try:
        monkeypatch.setattr(
            "urllib.request.urlopen",
            lambda *a, **k: (_ for _ in ()).throw(AssertionError("network called")),
        )
        result = alert_emitter({"cycle": 1, "alerts": ["TRADING HALTED: test"], "alerts_emitted_count": 0})
        assert result["alerts_emitted_count"] == 1  # logged locally, telegram skipped
    finally:
        runtime.reset_runtime()
