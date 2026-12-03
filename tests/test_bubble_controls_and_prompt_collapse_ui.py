"""Regression tests for sticky bubble controls and auto-collapsing user prompt bubbles (Web & Android)."""

from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent


def _latest_chat_custom_css() -> Path:
    candidates = sorted(
        p for p in (APP_ROOT / "static" / "css").glob("chat.custom.v*.css")
        if ".min." not in p.name
    )
    assert candidates, "chat.custom.v*.css not found"
    return candidates[-1]


def test_web_sticky_bubble_controls_and_prompt_collapse_styles():
    css = _latest_chat_custom_css().read_text(encoding="utf-8")
    min_css_path = _latest_chat_custom_css().with_name(
        _latest_chat_custom_css().name.replace("chat.custom.", "chat.custom.min.")
    )
    min_css = min_css_path.read_text(encoding="utf-8")

    # Sticky bubble controls anchor & focus/hover visibility
    assert ".msg-controls-sticky" in css
    assert "position: sticky;" in css
    assert ".message-group:focus-within .msg-controls" in css
    assert "#chat-container > .message-group:hover," in css
    assert "content-visibility: visible;" in css

    # Prompt bubble auto-collapse & fade
    assert ".prompt-collapsible.is-collapsed .content-area" in css
    assert "max-height: 180px;" in css
    assert "mask-image: linear-gradient(to bottom, #000 68%, transparent 100%);" in css
    assert ".prompt-collapse-toggle" in css

    # Minified stylesheet updated
    assert ".msg-controls-sticky" in min_css
    assert ".prompt-collapse-toggle" in min_css


def test_web_sticky_controls_and_prompt_collapse_js_hooks():
    part24 = (APP_ROOT / "static" / "js" / "chat_core_parts" / "chat_core.part24_updatesearchbox.js").read_text(encoding="utf-8")
    part25 = (APP_ROOT / "static" / "js" / "chat_core_parts" / "chat_core.part25_selectslashcommand.js").read_text(encoding="utf-8")
    part27 = (APP_ROOT / "static" / "js" / "chat_core_parts" / "chat_core.part27_updatethreadhighlighting.js").read_text(encoding="utf-8")
    part28 = (APP_ROOT / "static" / "js" / "chat_core_parts" / "chat_core.part28_ensurecurrentchatheaderticker.js").read_text(encoding="utf-8")
    part30 = (APP_ROOT / "static" / "js" / "chat_core_parts" / "chat_core.part30_renderaccounts.js").read_text(encoding="utf-8")

    # Sticky controls wrapper
    assert '<div class="msg-controls-sticky"><div class="msg-controls">' in part24
    assert ".msg-controls-sticky" in part25
    assert ".msg-controls-sticky" in part30

    # User prompt bubble collapsible wrapper & JS helpers
    assert 'class="prompt-collapsible"' in part24
    assert 'class="prompt-collapse-toggle hidden"' in part24
    assert "PROMPT_COLLAPSE_THRESHOLD_PX = 220" in part24
    assert "function syncPromptBubbleCollapse(" in part24
    assert "function togglePromptBubbleCollapse(" in part24
    assert "window.togglePromptBubbleCollapse = togglePromptBubbleCollapse;" in part24
    assert "すべて表示" in part24
    assert "折りたたむ" in part24

    # Wired into thread history load & thread switch / new chat reset
    assert "syncPromptBubbleCollapse(container)" in part27
    assert "resetPromptBubbleCollapseState()" in part27
    assert "resetPromptBubbleCollapseState()" in part28


def test_android_sticky_controls_and_prompt_collapse_parity():
    bubble_kt = (
        APP_ROOT / "android" / "app" / "src" / "main" / "java" / "com" / "minashin1120" / "aiplayground" / "ui" / "MessageBubble.kt"
    ).read_text(encoding="utf-8")
    conv_kt = (
        APP_ROOT / "android" / "app" / "src" / "main" / "java" / "com" / "minashin1120" / "aiplayground" / "ui" / "PlaygroundConversation.kt"
    ).read_text(encoding="utf-8")

    # Sticky bubble controls offset clamping
    assert "controlsTopOffsetPx: (() -> Pair<Int, Int>?)? = null" in bubble_kt
    assert "controlsTopOffsetPx = {" in conv_kt
    assert "info.viewportStartOffset" in conv_kt
    assert "IntOffset(0, baseY + slideOffset)" in bubble_kt

    # Prompt bubble auto-collapse (user bubbles only)
    assert "PROMPT_COLLAPSE_THRESHOLD_LINES = 10" in bubble_kt
    assert "PROMPT_COLLAPSE_MAX_LINES = 8" in bubble_kt
    assert "promptCollapsedOverrides" in conv_kt
    assert "promptCollapsedOverride" in bubble_kt
    assert "onTogglePromptCollapsed" in bubble_kt
    assert "BlendMode.DstIn" in bubble_kt
    assert "すべて表示" in bubble_kt
    assert "折りたたむ" in bubble_kt
    assert "R.drawable.fa_solid_chevron_down" in bubble_kt
    assert "R.drawable.fa_solid_chevron_up" in bubble_kt
