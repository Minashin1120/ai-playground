"""Regression tests for queueing thread searches instead of dropping them."""

from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent


def test_thread_search_queues_latest_query_and_retries_busy_response():
    part = (
        APP_ROOT / "static" / "js" / "chat_core_parts"
        / "chat_core.part27_updatethreadhighlighting.js"
    ).read_text(encoding="utf-8")

    assert "pendingThreadSearchReload" in part
    assert "loadThreads-queued" in part
    assert "loadThreads-reload-queued" in part
    assert "loadThreads-skipped-busy" not in part
    assert "r.status === 429" in part
    assert "Retry-After" in part
