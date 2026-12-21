import json
import os
import mimetypes
import subprocess
import textwrap
import types
import unittest
from pathlib import Path
from tests.app_source import read_chat_core_source

import httpx

from tests.app_source import read_app_source
from tests.chat_template import read_chat_markup

APP_ROOT = Path(__file__).resolve().parents[1]
APP_SOURCE = read_app_source()
CHAT_JS_ASSETS = list((APP_ROOT / "static" / "js").glob("chat_core.v4.8.*.js"))
assert len(CHAT_JS_ASSETS) == 1, "Only the latest versioned chat core asset should remain"
CHAT_JS = CHAT_JS_ASSETS[0].read_text(encoding="utf-8")
CHAT_HTML = read_chat_markup()
SETUP_HTML = (APP_ROOT / "templates" / "setup.html").read_text(encoding="utf-8")
MODEL_IDS = ("ideogram-4.6", "ideogram-4.5", "ideogram-4.0", "ideogram-3.0", "ideogram-2a", "ideogram-2.0")


def _load_ideogram():
    """Run server/ideogram.py in its own namespace, as app.py does with every server part."""
    namespace = {"json": json, "httpx": httpx}
    exec(compile((APP_ROOT / "server/model_usage.py").read_text(), "model_usage.py", "exec"), namespace)
    exec(compile((APP_ROOT / 'server/model_usage_pricing.py').read_text(), 'model_usage_pricing.py', 'exec'), namespace)
    source = (APP_ROOT / "server" / "ideogram.py").read_text(encoding="utf-8")
    exec(compile(source, "server/ideogram.py", "exec"), namespace)
    return types.SimpleNamespace(**namespace)


IDEOGRAM = _load_ideogram()
PNG = ("a.png", b"\x89PNG-data", "image/png")


class IdeogramRegistrationTests(unittest.TestCase):
    def test_models_are_registered_in_backend_and_ui(self):
        valid_ids = APP_SOURCE[APP_SOURCE.index("ALL_VALID_MODEL_IDS"): APP_SOURCE.index("def is_sts_model")]
        for model_id in MODEL_IDS:
            self.assertIn(f'"{model_id}"', valid_ids)
            self.assertIn(f'id: "{model_id}"', CHAT_JS)
            start = CHAT_JS.index(f'id: "{model_id}"')
            expected_date = "2026-11-28" if model_id == "ideogram-4.6" else "2026-10-03"
            self.assertIn(f'implementedAt: "{expected_date}"', CHAT_JS[start:start + 160])
            self.assertIn(f'<option value="{model_id}"', SETUP_HTML)

    def test_provider_key_is_wired_end_to_end(self):
        self.assertIn("ideogram_api_key = db.Column", APP_SOURCE)
        self.assertIn("def ensure_user_ideogram_api_key_column", APP_SOURCE)
        self.assertIn("ALTER TABLE user ADD COLUMN ideogram_api_key TEXT", APP_SOURCE)
        self.assertIn('user_or_admin_env("ideogram_api_key", "IDEOGRAM_API_KEY")', APP_SOURCE)
        self.assertIn("'ideogram_key': _masked_secret(current_user.ideogram_api_key)", APP_SOURCE)
        self.assertIn("current_user.ideogram_api_key = encrypt_val(d['ideogram_key'])", APP_SOURCE)
        self.assertIn('"ideogram_api_key"', APP_SOURCE[APP_SOURCE.index("ACCOUNT_SECRET_FIELDS"):][:400])
        self.assertIn("('ideogram_key', 'ideogram_api_key')", APP_SOURCE)
        self.assertIn("keyField: 'ideogram_key'", CHAT_JS)
        self.assertIn('id="set-ideogram"', CHAT_HTML)
        self.assertIn('name="ideogram_key"', SETUP_HTML)
        self.assertIn("b.ideogram_key = get('set-ideogram').value", CHAT_JS)

    def test_server_part_is_loaded_and_documented(self):
        parts = APP_SOURCE[APP_SOURCE.index("_SERVER_PARTS"):][:1200]
        self.assertIn('"ideogram.py"', parts)
        self.assertIn("`ideogram.py`", (APP_ROOT / "server" / "README.md").read_text(encoding="utf-8"))

    def test_generation_branch_and_options_are_forwarded(self):
        self.assertIn("elif is_ideogram:", APP_SOURCE)
        self.assertIn("ideogram_request(", APP_SOURCE)
        for field in ("operation", "aspect", "resolution", "quality", "speed", "magic_prompt", "style_type", "negative_prompt", "count", "seed"):
            self.assertIn(f"'ideogram_{field}': data.get('ideogram_{field}')", APP_SOURCE)
            self.assertIn(f"ideogram_{field}: isIdeogramModel()", CHAT_JS)
        for element in ("ideogram-image-options", "modal-ideogram-image-options", "ideogram-image-aspect", "modal-ideogram-image-aspect"):
            self.assertIn(f'id="{element}"', CHAT_HTML)

    def test_provider_classification(self):
        source = (APP_ROOT / "server" / "providers.py").read_text(encoding="utf-8")
        start = source.index("def get_model_api_provider")
        self.assertIn('mk.startswith("ideogram-")', source[start:start + 900])


class IdeogramComposerTests(unittest.TestCase):
    def test_background_mode_disables_input_and_sends_without_text_or_attachments(self):
        source = read_chat_core_source()
        helpers = source[source.index("        const isIdeogramModelKey"):source.index("        const IDEOGRAM_IMAGE_FIELDS")]
        script = r"""
const assert = require('node:assert/strict');
const input = {value: '/settings private draft', placeholder: 'normal', disabled: false,
    dataset: {}, classList: {toggle() {}}};
const model = {value: 'ideogram-4.5'};
const operation = {value: 'generate'};
const get = (id) => ({'prompt-input': input, 'model-select': model, 'ideogram-image-operation': operation})[id];
""" + helpers + r"""
updateIdeogramPromptInputUi();
assert.equal(input.disabled, false);
operation.value = 'remove_background';
updateIdeogramPromptInputUi();
assert.equal(input.disabled, true);
assert.equal(input.value, '');
assert.match(input.placeholder, /送信ボタン/);
// The existing send guard now accepts the action with no draft and no uploads.
const rawText = ideogramPromptForSend(input.value);
const imageUrlsToSend = [];
assert.equal(!rawText.trim() && imageUrlsToSend.length === 0, false);
assert.equal(rawText, '背景を削除');
updateIdeogramPromptInputUi();
operation.value = 'generate';
updateIdeogramPromptInputUi();
assert.equal(input.value, '/settings private draft');
assert.equal(input.disabled, false);
assert.equal(input.placeholder, 'normal');
assert.equal(ideogramPromptForSend('  normal prompt  '), '  normal prompt  ');
operation.value = 'remove_background';
updateIdeogramPromptInputUi();
model.value = 'gpt-image-2';
updateIdeogramPromptInputUi();
assert.equal(input.disabled, false);
assert.equal(input.value, '/settings private draft');
assert.equal(ideogramPromptForSend('other provider'), 'other provider');
"""
        subprocess.run(["node", "-e", script], check=True, capture_output=True, text=True)
        send_source = read_chat_core_source()
        self.assertIn("const rawText = ideogramPromptForSend(get('prompt-input').value)", send_source)
        self.assertIn("if (pendingSlashCommand && !removeBackground)", send_source)
        self.assertIn("updateIdeogramPromptInputUi();", read_chat_core_source())


class IdeogramRequestTests(unittest.TestCase):
    def test_worker_edits_last_output_of_selected_branch(self):
        source = (APP_ROOT / "server" / "background_stream_ideogram.py").read_text(encoding="utf-8")
        start = source.index('        # Edit the last model output')
        end = source.index('\n        if remove_background:', start)
        selection = textwrap.dedent(source[start:end])
        background_source = (APP_ROOT / "server" / "background_history.py").read_text(encoding="utf-8")
        loader_start = background_source.index('def background_history_image_parts(')
        loader_end = background_source.index('def background_message_history_images(', loader_start)
        loader = textwrap.dedent(background_source[loader_start:loader_end])
        def message(role, *names):
            return dict(role=role, image_url=json.dumps(list(names)))
        def image(name):
            return (name, name.encode(), "image/png")
        branch_a = [message("user", "original.png"),
                    message("assistant", "old.png"), message("user", "past-ref.png"),
                    message("assistant", "a1.png", "a2.png"), message("assistant")]
        branch_b = [message("user", "original.png"), message("assistant", "b.png")]
        for history, current, expected, limited, operation, model in (
            (branch_a, ["ref.png"], ["a2.png", "ref.png"], False, "generate", "ideogram-4.5"),
            (branch_a, [], ["a2.png"], False, "generate", "ideogram-4.5"),
            (branch_b, ["ref.png"], ["b.png", "ref.png"], False, "generate", "ideogram-4.5"),
            ([], ["original.png", "ref.png"], ["original.png", "ref.png"], False, "generate", "ideogram-4.5"),
            ([message("user", "original.png")], [], ["original.png"], False, "generate", "ideogram-4.5"),
            ([], [], [], False, "generate", "ideogram-4.5"),
            (branch_a, ["ref.png"], ["a2.png", "ref.png"], True, "generate", "ideogram-4.5"),
            (branch_a, ["ref.png"], ["ref.png"], False, "remove_background", "ideogram-4.0"),
            (branch_a, [], ["a2.png"], True, "remove_background", "ideogram-2.0"),
            (branch_b, [], ["b.png"], False, "remove_background", "ideogram-4.5"),
            ([], ["one.png", "two.png"], ["one.png", "two.png"], False, "remove_background", "ideogram-4.5"),
            ([], [], [], False, "remove_background", "ideogram-3.0"),
        ):
            with self.subTest(expected=expected, limited=limited, operation=operation):
                namespace = dict(vars(IDEOGRAM), os=os, json=json, mimetypes=mimetypes,
                    options={"ideogram_operation": operation}, model_key_l=model, MAX_CONTEXT_MESSAGES=int(limited), MAX_CONTEXT_TOKENS=0,
                    history=[] if limited else history, _HISTORY_IMAGE_MAX_ITEMS=16, _HISTORY_IMAGE_MAX_BYTES=0,
                    _normalize_upload_ref=lambda ref: ref, _get_file_disk_info=lambda ref: {"exists": True},
                    _load_user_file_bytes=lambda ref, info: ref.encode(), _normalize_media_mime=lambda ref, mime: mime,
                    loaded_files=[dict(name=name, bytes=name.encode(), mime="image/png") for name in current],
                    thread_id=1, user_id=1, msg=types.SimpleNamespace(parent_id=2),
                    _iter_chat_history_ancestors=lambda *args: iter(types.SimpleNamespace(**m) for m in reversed(history)))
                exec(loader, namespace)
                namespace["_load_history_image_parts"] = (
                    lambda *args, **kwargs: namespace["background_history_image_parts"](
                        namespace["history"], *args, **kwargs)
                )
                exec(selection, namespace)
                self.assertEqual([image(name) for name in expected], namespace["ideogram_sources"])

    def test_last_output_stays_the_target_when_references_are_attached(self):
        reference = ("ref.png", b"reference", "image/png")
        older_output = ("old.png", b"older output", "image/png")
        sources = IDEOGRAM.ideogram_select_sources([reference], [PNG, older_output])
        _, kwargs, _, edit = self.build("ideogram-4.5", images=sources)
        self.assertTrue(edit)
        self.assertEqual([("image", PNG), ("reference_images", reference)], kwargs["files"])
        self.assertEqual([PNG], IDEOGRAM.ideogram_select_sources([], [PNG, older_output]))

    def test_source_selection_first_turn_deduplication_and_reference_limit(self):
        refs = [(f"ref{i}.png", b"reference", "image/png") for i in range(6)]
        self.assertEqual([], IDEOGRAM.ideogram_select_sources([], []))
        self.assertEqual([PNG], IDEOGRAM.ideogram_select_sources([PNG, PNG], []))
        self.assertEqual([PNG] + refs[:4], IDEOGRAM.ideogram_select_sources(refs + [PNG], [PNG]))

    def build(self, model, options=None, images=None, prompt="a cat"):
        return IDEOGRAM.ideogram_build_request(model, prompt, options or {}, images)

    @staticmethod
    def form(kwargs):
        return {key: value[1] for key, value in kwargs["files"] if value[0] is None}

    def test_background_removal_uses_one_image_and_no_generation_fields(self):
        for model in MODEL_IDS:
            url, kwargs, count, edit = self.build(model, {
                "ideogram_operation": "remove_background", "ideogram_count": "8",
                "ideogram_seed": "42", "ideogram_quality": "high"}, [PNG], prompt="ignored")
            self.assertEqual("https://api.ideogram.ai/v2/image/remove-background/ideogram-1", url)
            self.assertEqual({"files": [("image", PNG)]}, kwargs)
            self.assertEqual((1, True), (count, edit))

    def test_background_removal_rejects_missing_multiple_unsupported_and_large_images(self):
        for images in ([], [PNG, PNG], [("a.gif", b"GIF", "image/gif")],
                       [("a.png", b"x" * (IDEOGRAM.IDEOGRAM_MAX_IMAGE_BYTES + 1), "image/png")]):
            with self.subTest(count=len(images)), self.assertRaises(ValueError):
                self.build("ideogram-4.0", {"ideogram_operation": "remove_background"}, images)

    def test_background_removal_handles_errors_inside_successful_http_response(self):
        original = httpx.post
        httpx.post = lambda *args, **kwargs: httpx.Response(200, json={"error": "failed", "status_code": 401})
        try:
            with self.assertRaisesRegex(RuntimeError, "APIキー"):
                IDEOGRAM.ideogram_request("key", "ideogram-4.0", "", {"ideogram_operation": "remove_background"}, [PNG])
        finally:
            httpx.post = original

    def test_ideogram_45_generate_uses_multipart_size_and_quality(self):
        url, kwargs, count, edit = self.build("ideogram-4.5", {
            "ideogram_aspect": "16:9", "ideogram_resolution": "2k", "ideogram_quality": "high",
            "ideogram_count": "2", "ideogram_seed": "7", "ideogram_magic_prompt": "off"})
        self.assertEqual("https://api.ideogram.ai/v2/image/generate/ideogram-4-5", url)
        self.assertEqual((2, False), (count, edit))
        self.assertEqual({"prompt": "a cat", "num_images": "2", "seed": "7", "magic_prompt": "off",
                          "quality": "high", "size": "2560x1440"}, self.form(kwargs))

    def test_ideogram_45_very_low_requires_source_images(self):
        _, kwargs, _, _ = self.build("ideogram-4.5", {"ideogram_quality": "very_low"})
        self.assertNotIn("quality", self.form(kwargs))
        url, kwargs, _, edit = self.build("ideogram-4.5", {"ideogram_quality": "very_low", "ideogram_aspect": "1:1"}, [PNG])
        self.assertEqual("https://api.ideogram.ai/v2/image/generate/ideogram-4-5", url)
        self.assertTrue(edit)
        self.assertEqual("very_low", self.form(kwargs)["quality"])
        self.assertEqual("1024x1024", self.form(kwargs)["size"])
        self.assertEqual([("images", PNG)], [(k, v) for k, v in kwargs["files"] if v[0] is not None])
        url_auto, kwargs_auto, _, edit_auto = self.build("ideogram-4.5", {"ideogram_quality": "very_low", "ideogram_aspect": "auto"}, [PNG])
        self.assertEqual("https://api.ideogram.ai/v2/image/precise-edit/ideogram-4-5", url_auto)
        self.assertTrue(edit_auto)
        self.assertEqual("very_low", kwargs_auto["data"]["quality"])

    def test_ideogram_45_edit_sends_image_references_and_no_size(self):
        url, kwargs, _, edit = self.build("ideogram-4.5", {"ideogram_aspect": "auto"}, [PNG] + [PNG] * 6)
        self.assertEqual("https://api.ideogram.ai/v2/image/precise-edit/ideogram-4-5", url)
        self.assertTrue(edit)
        names = [name for name, _ in kwargs["files"]]
        self.assertEqual(["image"] + ["reference_images"] * 4, names)
        self.assertNotIn("size", kwargs["data"])

        # Explicit aspect ratio routes to /generate with `images` + `size` so Ideogram reshapes the output.
        url_resize, kwargs_resize, _, edit_resize = self.build(
            "ideogram-4.5", {"ideogram_aspect": "16:9", "ideogram_resolution": "2k"}, [PNG] + [PNG] * 6
        )
        self.assertEqual("https://api.ideogram.ai/v2/image/generate/ideogram-4-5", url_resize)
        self.assertTrue(edit_resize)
        self.assertEqual("2560x1440", self.form(kwargs_resize)["size"])
        self.assertEqual(["images"] * 5, [k for k, v in kwargs_resize["files"] if v[0] is not None])

    def test_only_ideogram_46_and_45_accept_images(self):
        for model in MODEL_IDS[2:]:
            with self.assertRaises(ValueError):
                self.build(model, images=[PNG])

    def test_ideogram_46_generate_supports_4k_auto_tiers_and_very_low(self):
        url, kwargs, count, edit = self.build("ideogram-4.6", {
            "ideogram_aspect": "16:9", "ideogram_resolution": "4k", "ideogram_quality": "high",
            "ideogram_count": "2", "ideogram_seed": "7", "ideogram_magic_prompt": "off"})
        self.assertEqual("https://api.ideogram.ai/v2/image/generate/ideogram-4-6", url)
        self.assertEqual((2, False), (count, edit))
        self.assertEqual({"prompt": "a cat", "num_images": "2", "seed": "7", "magic_prompt": "off",
                          "quality": "high", "size": "5120x2880"}, self.form(kwargs))

        _, auto4k, _, _ = self.build("ideogram-4.6", {"ideogram_aspect": "auto", "ideogram_resolution": "4k", "ideogram_quality": "medium"})
        self.assertEqual("auto_4k", self.form(auto4k)["size"])
        _, auto2k, _, _ = self.build("ideogram-4.6", {"ideogram_aspect": "auto", "ideogram_resolution": "2k"})
        self.assertEqual("auto_2k", self.form(auto2k)["size"])

        # very_low is allowed on Ideogram 4.6 generate, but capped at 2K.
        _, vlow_exact, _, _ = self.build("ideogram-4.6", {"ideogram_quality": "very_low", "ideogram_aspect": "16:9", "ideogram_resolution": "4k"})
        self.assertEqual("very_low", self.form(vlow_exact)["quality"])
        self.assertEqual("2560x1440", self.form(vlow_exact)["size"])
        _, vlow_auto, _, _ = self.build("ideogram-4.6", {"ideogram_quality": "very_low", "ideogram_aspect": "auto", "ideogram_resolution": "4k"})
        self.assertEqual("auto_2k", self.form(vlow_auto)["size"])

    def test_ideogram_46_edit_and_usage_record_default_medium_and_4k_output(self):
        url, kwargs, _, edit = self.build("ideogram-4.6", {"ideogram_aspect": "auto"}, [PNG, PNG])
        self.assertEqual("https://api.ideogram.ai/v2/image/precise-edit/ideogram-4-6", url)
        self.assertTrue(edit)
        self.assertEqual(["image", "reference_images"], [name for name, _ in kwargs["files"]])

        # Explicit aspect ratio routes to /generate with `images` + `size` (including 4K).
        url_resize, kwargs_resize, _, edit_resize = self.build(
            "ideogram-4.6", {"ideogram_aspect": "3:1", "ideogram_resolution": "4k", "ideogram_quality": "high"}, [PNG, PNG]
        )
        self.assertEqual("https://api.ideogram.ai/v2/image/generate/ideogram-4-6", url_resize)
        self.assertTrue(edit_resize)
        self.assertEqual("6144x2048", self.form(kwargs_resize)["size"])
        self.assertEqual(["images", "images"], [k for k, v in kwargs_resize["files"] if v[0] is not None])

        original = httpx.post
        httpx.post = lambda *args, **kwargs: httpx.Response(200, json={
            "data": [{"url": "https://ideogram.ai/4k.png", "resolution": "4096x4096", "is_image_safe": True}]
        })
        ledger = IDEOGRAM.ModelUsageLedger()
        token = IDEOGRAM._MODEL_USAGE_CONTEXT.set(ledger)
        try:
            IDEOGRAM.ideogram_request("key", "ideogram-4.6", "edit", {}, [PNG])
            IDEOGRAM.ideogram_request("key", "ideogram-4.6", "gen", {"ideogram_quality": "very_low"}, None)
        finally:
            IDEOGRAM._MODEL_USAGE_CONTEXT.reset(token)
            httpx.post = original
        snap = ledger.snapshot()
        self.assertEqual(("edit", "medium", "4k"), (snap[0]["operation"], snap[0]["quality"], snap[0]["resolution"]))
        self.assertEqual(("generate", "very_low", "2k"), (snap[1]["operation"], snap[1]["quality"], snap[1]["resolution"]))

    def test_ideogram_4_uses_exact_resolutions_as_json(self):
        url, kwargs, count, _ = self.build("ideogram-4.0", {
            "ideogram_aspect": "9:16", "ideogram_resolution": "1k", "ideogram_speed": "turbo", "ideogram_count": "99"})
        self.assertEqual("https://api.ideogram.ai/v2/image/generate/ideogram-4", url)
        self.assertEqual(8, count)
        self.assertEqual("720x1280", kwargs["json"]["resolution"])
        self.assertEqual("turbo", kwargs["json"]["rendering_speed"])
        _, auto_kwargs, _, _ = self.build("ideogram-4.0", {"ideogram_aspect": "auto"})
        self.assertNotIn("resolution", auto_kwargs["json"])

    def test_every_size_preset_matches_the_documented_resolutions(self):
        documented = {
            "1024x1024", "896x1120", "1120x896", "864x1152", "1152x864", "832x1248", "1248x832", "720x1280", "1280x720",
            "800x1280", "1280x800", "720x1440", "1440x720", "512x1536", "1536x512", "2048x2048", "1792x2240", "2240x1792",
            "1728x2304", "2304x1728", "1664x2496", "2496x1664", "1440x2560", "2560x1440", "1600x2560", "2560x1600",
            "1440x2880", "2880x1440", "1024x3072", "3072x1024",
        }
        presets = {size for pair in IDEOGRAM.IDEOGRAM_SIZE_PRESETS.values() for size in pair}
        self.assertEqual(documented, presets)

    def test_legacy_models_use_x_separated_aspect_ratio(self):
        url, kwargs, _, _ = self.build("ideogram-3.0", {
            "ideogram_aspect": "4:3", "ideogram_style_type": "realistic", "ideogram_negative_prompt": "blur", "ideogram_speed": "quality"})
        self.assertEqual("https://api.ideogram.ai/v2/image/generate/ideogram-3", url)
        self.assertEqual({"prompt": "a cat", "aspect_ratio": "4x3", "num_images": "1", "rendering_speed": "quality",
                          "style_type": "realistic", "negative_prompt": "blur"}, self.form(kwargs))
        _, v2, _, _ = self.build("ideogram-2.0", {"ideogram_aspect": "auto", "ideogram_style_type": "anime", "ideogram_negative_prompt": "blur"})
        self.assertEqual("auto", v2["json"]["aspect_ratio"])
        self.assertEqual("anime", v2["json"]["style_type"])
        self.assertEqual("blur", v2["json"]["negative_prompt"])
        _, v2a, _, _ = self.build("ideogram-2a", {"ideogram_negative_prompt": "blur", "ideogram_style_type": "fiction"})
        self.assertNotIn("negative_prompt", v2a["json"])
        self.assertNotIn("style_type", v2a["json"])
        _, v3_invalid, _, _ = self.build("ideogram-3.0", {"ideogram_style_type": "anime"})
        self.assertNotIn("style_type", self.form(v3_invalid))

    def test_request_sends_api_key_and_returns_items(self):
        captured = {}

        def fake_post(url, headers=None, timeout=None, **kwargs):
            captured.update(url=url, headers=headers, timeout=timeout)
            return httpx.Response(200, json={"data": [{"url": "https://ideogram.ai/x.png", "is_image_safe": True}]})

        original = httpx.post
        httpx.post = fake_post
        try:
            items, edit = IDEOGRAM.ideogram_request("key-1", "ideogram-4.0", "a cat", {}, None)
        finally:
            httpx.post = original
        self.assertEqual("key-1", captured["headers"]["Api-Key"])
        self.assertEqual("https://ideogram.ai/x.png", items[0]["url"])
        self.assertFalse(edit)

    def test_error_responses_are_translated(self):
        def fail(status, body):
            def fake_post(url, headers=None, timeout=None, **kwargs):
                return httpx.Response(status, text=body)
            original = httpx.post
            httpx.post = fake_post
            try:
                with self.assertRaises(RuntimeError) as ctx:
                    IDEOGRAM.ideogram_request("k", "ideogram-4.0", "p", {}, None)
            finally:
                httpx.post = original
            return str(ctx.exception)

        self.assertIn("APIキー", fail(401, "{}"))
        self.assertIn("安全性", fail(422, "{}"))
        self.assertIn("insufficient_funds", fail(402, json.dumps({"error": "no credit", "reject_reason": "insufficient_funds"})))
        self.assertIn("boom", fail(500, json.dumps({"error": "boom"})))


if __name__ == "__main__":
    unittest.main()
