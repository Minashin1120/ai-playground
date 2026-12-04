"""Regression tests for the fullscreen prompt composer expand button (Web & Android)."""

from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent


def _latest_chat_custom_css() -> Path:
    candidates = sorted(
        p for p in (APP_ROOT / "static" / "css").glob("chat.custom.v*.css")
        if ".min." not in p.name
    )
    assert candidates, "chat.custom.v*.css not found"
    return candidates[-1]


def test_web_prompt_expand_template_and_styles():
    composer_html = (APP_ROOT / "templates" / "chat" / "composer.html").read_text(encoding="utf-8")
    input_html = (APP_ROOT / "templates" / "chat" / "composer_input.html").read_text(encoding="utf-8")
    css = _latest_chat_custom_css().read_text(encoding="utf-8")
    icon_css = (APP_ROOT / "static" / "vendor" / "icons" / "fa-subset.css").read_text(encoding="utf-8")

    assert 'id="prompt-expand-backdrop"' in composer_html
    assert 'class="composer-right-actions' in input_html
    assert 'id="prompt-expand-btn"' in input_html
    assert 'aria-expanded="false"' in input_html
    assert 'fa-expand-alt' in input_html
    # Expand button sits above send button inside the right-actions column
    assert input_html.index('id="prompt-expand-btn"') < input_html.index('id="send-btn"')

    assert ".composer-right-actions" in css
    assert ".composer-expand-btn" in css
    assert "#prompt-input:focus ~ .composer-right-actions .composer-expand-btn" in css
    assert "#prompt-input:not(:placeholder-shown) ~ .composer-right-actions .composer-expand-btn" in css
    assert ".composer-input-shell:hover .composer-expand-btn" not in css
    assert "body.prompt-expanded .composer-dock" in css
    assert "body.prompt-expanded.prompt-expanded-open .composer-dock" in css
    assert "body.prompt-expanded.prompt-expanded-closing .composer-dock" in css
    assert "body.prompt-expanded #prompt-input" in css
    assert "field-sizing: fixed !important;" in css
    assert ".fa-expand-alt" in icon_css
    assert ".fa-compress-alt" in icon_css


def test_web_prompt_expand_js_hooks():
    part16 = (APP_ROOT / "static" / "js" / "chat_core_parts" / "chat_core.part16_setuptotp.js").read_text(encoding="utf-8")
    part25 = (APP_ROOT / "static" / "js" / "chat_core_parts" / "chat_core.part25_selectslashcommand.js").read_text(encoding="utf-8")
    part09 = (APP_ROOT / "static" / "js" / "chat_core_parts" / "chat_core.part09_models.js").read_text(encoding="utf-8")

    assert "function setPromptExpanded(" in part16
    assert "window.setPromptExpanded = setPromptExpanded;" in part16
    assert "get('prompt-expand-btn')" in part16
    assert "get('prompt-expand-backdrop')" in part16
    assert "prompt-expanded-open" in part16
    assert "prompt-expanded-closing" in part16
    assert "fa-compress-alt" in part16
    assert "window.setPromptExpanded(false)" in part25
    assert "window.setPromptExpanded(false)" in part09


def test_android_prompt_expand_parity():
    composer_kt = (
        APP_ROOT / "android" / "app" / "src" / "main" / "java" / "com" / "minashin1120" / "aiplayground" / "ui" / "Composer.kt"
    ).read_text(encoding="utf-8")
    expanded_kt = (
        APP_ROOT / "android" / "app" / "src" / "main" / "java" / "com" / "minashin1120" / "aiplayground" / "ui" / "ComposerExpanded.kt"
    ).read_text(encoding="utf-8")
    expand_icon = APP_ROOT / "android" / "app" / "src" / "main" / "res" / "drawable" / "fa_solid_expand_alt.xml"
    compress_icon = APP_ROOT / "android" / "app" / "src" / "main" / "res" / "drawable" / "fa_solid_compress_alt.xml"

    assert expand_icon.is_file()
    assert compress_icon.is_file()
    assert "ModalHost(promptExpanded && !voiceDock)" in composer_kt
    assert "ExpandedPromptDialog(" in composer_kt
    assert "val showExpand = expanded || focused || state.draft.isNotEmpty()" in composer_kt
    assert "visible = showExpand" in composer_kt
    assert "ExpandPromptButton(" in composer_kt
    assert "Alignment.TopEnd" in composer_kt
    assert "ModalPanelMotion(" in expanded_kt
    assert "WebModalScrim(" in expanded_kt
    assert "modalBackdropDismiss(" in expanded_kt
    assert "modalPanelTaps()" in expanded_kt
    assert "R.drawable.fa_solid_expand_alt" in expanded_kt
    assert "R.drawable.fa_solid_compress_alt" in expanded_kt
    assert "入力欄を拡大" in expanded_kt
    assert "入力欄を元に戻す" in expanded_kt
