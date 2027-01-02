"""数学ステップ解説（Web）の描画・操作・mathsvg・進捗保存の回帰テスト。

Chromium がない環境ではブラウザー部をスキップし、ソース上の契約だけを検証する。
"""
import importlib.util
import json
import unittest
from pathlib import Path
from unittest import mock
from urllib.parse import urlparse

APP_ROOT = Path(__file__).resolve().parents[1]
ORIGIN = 'https://chat.example.test'
STEP_TEXT = '\n'.join([
    '## ステップ 1 問題を整理する',
    'まず、わかっていることを書き出します。',
    '',
    '```mathsvg',
    '<svg viewBox="0 0 120 60" xmlns="http://www.w3.org/2000/svg">',
    '<rect x="5" y="5" width="110" height="50" fill="#e0f2fe"/>',
    '</svg>',
    '```',
    '',
    '## ステップ 2 式を立てる',
    '次に式を作ります。$x + 2 = 5$',
    '',
    '## ステップ 3 答えを確認する',
    '最後に代入して確かめます。',
])


def _read(relative):
    return (APP_ROOT / relative).read_text(encoding='utf-8')


class MathStepsSourceContractTests(unittest.TestCase):
    def test_new_part_is_last_and_wired(self):
        parts = sorted((APP_ROOT / 'static/js/chat_core_parts').glob('chat_core.part*.js'))
        self.assertTrue(any(p.name.startswith('chat_core.part32_') for p in parts), [p.name for p in parts])
        source = _read('static/js/chat_core_parts/chat_core.part32_mathsteps.js')
        for name in ('parseMathSteps', 'parseMathStepSections', 'buildMathStepsHtml', 'renderMathStepsInto',
                     'buildMathSvgRenderHtml', 'buildMathStepsPdfHtml', 'prepareMathStepsCopyText',
                     'openMathStepsModal', 'saveMathStepsConfig', 'applyMathStepsChatDefaults',
                     'navigateMathStepsStep'):
            self.assertIn(f'window.{name} =', source, name)
        motion = _read('static/js/chat_core_parts/chat_core.part40_mathsteps_motion.js')
        for name in ('captureMathStepsOutgoingPane', 'animateMathStepsTransition', 'scrollMathStepsBubbleTop', 'initMathStepsSwipeGesture'):
            self.assertIn(f'window.{name} =', motion, name)

    def test_mathsvg_stays_image_only_and_svg_is_unchanged(self):
        renderer = _read('static/js/chat_core_parts/chat_core.part12_toggleoptions.js')
        self.assertIn("lowerLang === 'mathsvg'", renderer)
        self.assertIn('window.buildMathSvgRenderHtml', renderer)
        self.assertIn("token !== 'svg' && token !== 'xml' && token !== 'image/svg+xml' && token !== 'mathsvg'",
                      _read('static/js/chat_core_parts/chat_core.part22_initmarkercanvas.js'))

    def test_settings_and_composer_controls_exist(self):
        settings = _read('templates/chat/overlay_settings.html')
        self.assertIn('id="set-math-steps-enabled"', settings)
        self.assertIn('id="set-default-math-steps"', settings)
        controls = _read('templates/chat/composer_controls.html')
        self.assertIn('id="enable-math-steps"', controls)
        self.assertIn('id="math-steps-container"', controls)
        self.assertIn('openMathStepsModal()', controls)
        modal = _read('templates/chat/overlay_dialogs.html')
        for control in ('math-steps-config-modal', 'math-steps-cfg-basics', 'math-steps-cfg-level',
                        'math-steps-cfg-step-size', 'math-steps-cfg-diagrams', 'math-steps-cfg-animation'):
            self.assertIn(f'id="{control}"', modal, control)

    def test_message_state_and_send_options_are_passed(self):
        self.assertIn('m.math_steps_state', _read('static/js/chat_core_parts/chat_core.part27_updatethreadhighlighting.js'))
        self.assertIn('math_steps: (typeof window.collectMathStepsSendOption',
                      _read('static/js/chat_core_parts/chat_core.part26_proceed.js'))
        self.assertIn('math_steps: (typeof window.collectMathStepsSendOption',
                      _read('static/js/chat_core_parts/chat_core.part25_selectslashcommand.js'))

    def test_math_steps_selection_explain_buttons_exist_alongside_quote(self):
        chrome = _read('templates/chat/chrome.html')
        self.assertIn('id="quote-popover"', chrome)
        self.assertIn('id="quote-math-explain-popover"', chrome)
        bars = _read('templates/chat/composer_context_bars.html')
        self.assertIn('id="quote-confirm-btn"', bars)
        self.assertIn('id="quote-math-explain-bar-btn"', bars)
        quote_js = _read('static/js/chat_core_parts/chat_core.part08_getsettingstabsmaxscroll.js')
        self.assertIn('function isSelectionInsideMathSteps(sel)', quote_js)
        self.assertIn('function triggerMathStepsSelectionExplain(text, messageId)', quote_js)

    def test_math_steps_simplify_error_message_maps_codes_without_raw_leak(self):
        part43 = _read('static/js/chat_core_parts/chat_core.part43_mathsteps_progress_simplify.js')
        start = part43.index('function mathStepsSimplifyErrorMessage(')
        end = part43.index('\n        const mathStepsSimplifyStages', start)
        fn_src = part43[start:end]
        self.assertNotIn("return code || 'やさしい説明を作れませんでした'", fn_src)
        self.assertIn("if (code === 'message_not_found')", fn_src)
        self.assertIn("if (code === 'empty_result')", fn_src)
        self.assertIn("return 'やさしい説明を作れませんでした';", fn_src)

    def test_math_steps_slash_fraction_normalizer_wired_and_accurate(self):
        part32 = _read('static/js/chat_core_parts/chat_core.part32_mathsteps.js')
        part39 = _read('static/js/chat_core_parts/chat_core.part39_mathsteps_fractions.js')
        self.assertIn('window.normalizeMathStepSlashFractions', part32)
        self.assertIn('window.normalizeMathStepSlashFractions = normalizeMathStepSlashFractions;', part39)

        import shutil
        import subprocess
        node = shutil.which('node')
        if not node:
            self.skipTest('node is not installed')
        script = (
            'const window = {};\n'
            + part39
            + '\nconst fn = window.normalizeMathStepSlashFractions;\n'
            + 'const assert = require("assert");\n'
            + 'const src = [\n'
            + '  "最後の座標の \\\\(y\\\\) 成分が \\\\(3/2\\\\) なら、\\\\(5/2\\\\) に直します。",\n'
            + '  "ノートの $-18/6=-3$ と $(0+2)/2=1$ と $f(-1/3)$ と $(x+1)/(x-2)$。",\n'
            + '  "単位 $\\\\text{km/h}$ や三連 $1/2/3$ や日付 2026/12/18 や `3/2` はそのまま。",\n'
            + '  "```mathsvg",\n'
            + '  "<svg viewBox=\\"0 0 10 10\\"><text x=\\"1\\" y=\\"5\\">-13/27</text></svg>",\n'
            + '  "```"\n'
            + '].join("\\n");\n'
            + 'const out = fn(src);\n'
            + 'assert(out.includes("\\\\(\\\\frac{3}{2}\\\\)"), out);\n'
            + 'assert(out.includes("\\\\(\\\\frac{5}{2}\\\\)"), out);\n'
            + 'assert(out.includes("$-\\\\frac{18}{6}=-3$"), out);\n'
            + 'assert(out.includes("$\\\\frac{0+2}{2}=1$"), out);\n'
            + 'assert(out.includes("$f(-\\\\frac{1}{3})$"), out);\n'
            + 'assert(out.includes("$\\\\frac{x+1}{x-2}$"), out);\n'
            + 'assert(out.includes("$\\\\text{km/h}$"), out);\n'
            + 'assert(out.includes("$1/2/3$"), out);\n'
            + 'assert(out.includes("2026/12/18"), out);\n'
            + 'assert(out.includes("`3/2`"), out);\n'
            + 'assert(out.includes("-13/27"), out);\n'
        )
        proc = subprocess.run([node, '-e', script], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)

    def test_math_steps_header_badges_wrap_without_vertical_collapse(self):
        sections_kt = _read(
            'android/app/src/main/java/com/minashin1120/aiplayground/ui/MathStepsSections.kt'
        )
        for fn_name in ('fun MathStepProblemBadge(', 'fun MathStepBadge('):
            start = sections_kt.index(fn_name)
            snippet = sections_kt[start:start + 700]
            self.assertIn('maxLines = 1', snippet, fn_name)
            self.assertIn('softWrap = false', snippet, fn_name)
            self.assertIn('overflow = TextOverflow.Ellipsis', snippet, fn_name)

        views_kt = _read(
            'android/app/src/main/java/com/minashin1120/aiplayground/ui/MathStepsViews.kt'
        )
        for fn_name in ('fun MathStepsAllStepsList(', 'fun MathStepsStickyHeader('):
            start = views_kt.index(fn_name)
            next_comp = views_kt.find('\n@Composable', start + len(fn_name))
            snippet = views_kt[start:] if next_comp < 0 else views_kt[start:next_comp]
            self.assertIn('FlowRow(', snippet, fn_name)
            self.assertIn('itemVerticalAlignment = Alignment.CenterVertically', snippet, fn_name)

        css_files = sorted(
            p for p in (APP_ROOT / 'static/css').glob('chat.custom.v*.css')
            if '.min.' not in p.name
        )
        self.assertTrue(css_files)
        css = css_files[-1].read_text(encoding='utf-8')
        for selector in ('.math-steps-header {', '.math-steps-all-head {'):
            start = css.index(selector)
            block = css[start:css.index('}', start)]
            self.assertIn('flex-wrap: wrap;', block, selector)
        for selector in ('.math-steps-counter {', '.math-steps-problem-badge {', '.math-steps-badge {'):
            start = css.index(selector)
            block = css[start:css.index('}', start)]
            self.assertIn('white-space: nowrap;', block, selector)


@unittest.skipUnless(importlib.util.find_spec('playwright'), 'playwright is not installed')
class MathStepsBrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from playwright.sync_api import sync_playwright
        cls._pw = sync_playwright().start()
        try:
            cls.browser = cls._pw.chromium.launch()
        except Exception as e:
            cls._pw.stop()
            raise unittest.SkipTest(f'Chromium is not available: {e}')

    @classmethod
    def tearDownClass(cls):
        cls.browser.close()
        cls._pw.stop()

    def setUp(self):
        import app as target
        self.target = target
        target.app.config.update(TESTING=True, MAINTENANCE_MODE=False, TRUSTED_HOSTS=['localhost'])
        target._ensure_temp_chat_monitor_running = lambda: None
        with target.app.app_context():
            target.db.session.remove()
            target.db.drop_all()
            target.db.create_all()
            user = target.User(username='math-steps-test', is_setup_completed=True)
            user.set_password('test-password')
            target.db.session.add(user)
            target.db.session.commit()
            user_id = user.id
        patcher = mock.patch.object(target, '_bot_turnstile_active', return_value=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        client = target.app.test_client()
        with client.session_transaction() as sess:
            sess['_user_id'] = str(user_id)
            sess['_fresh'] = True
        response = client.get('/', base_url='https://localhost')
        self.assertEqual(response.status_code, 200)
        self.html = response.get_data(as_text=True).replace('"globalEnabled": true', '"globalEnabled": false')

    def assertNoPageErrors(self, errors):
        relevant = [e for e in errors if 'serviceWorker' not in e]
        self.assertEqual(relevant, [])

    def open_page(self, progress_requests=None, settings_requests=None, simplify_requests=None):
        context = self.browser.new_context(service_workers='block')
        self.addCleanup(context.close)
        page = context.new_page()
        errors = []
        page.on('pageerror', lambda error: errors.append(str(error).splitlines()[0]))
        progress_requests = progress_requests if progress_requests is not None else []
        settings_requests = settings_requests if settings_requests is not None else []
        simplify_requests = simplify_requests if simplify_requests is not None else []

        def handle(route):
            url = urlparse(route.request.url)
            if f'{url.scheme}://{url.netloc}' != ORIGIN:
                return route.abort()
            if url.path == '/':
                return route.fulfill(status=200, content_type='text/html', body=self.html)
            if url.path.startswith('/static/'):
                path = (APP_ROOT / url.path.lstrip('/')).resolve()
                if path.is_file() and (APP_ROOT / 'static') in path.parents:
                    return route.fulfill(status=200, path=str(path))
                return route.fulfill(status=404, body='')
            if url.path == '/api/math_steps/progress':
                progress_requests.append(route.request.post_data or '')
                return route.fulfill(status=200, content_type='application/json', body='{"status":"ok","math_steps_state":{"current":1,"max_reached":1}}')
            if url.path == '/api/math_steps/simplify':
                post_data = route.request.post_data or ''
                simplify_requests.append(post_data)
                if '"all_steps":true' in post_data:
                    body = (
                        '{"status":"ok","all_steps":true,"math_steps_state":{"current":0,"max_reached":3,'
                        '"simplified":{},"expanded":{'
                        '"0":[{"title":"全整理1","body":"全本文1"},{"title":"全整理2","body":"全本文2"}],'
                        '"1":[{"title":"全式1","body":"全本文3"}],'
                        '"2":[{"title":"全答え1","body":"全本文4"}]}}}'
                    )
                    return route.fulfill(status=200, content_type='application/json', body=body)
                body = (
                    '{"status":"ok","text":"やさしい説明です\\n\\nやさしい計算です",'
                    '"steps":[{"title":"やさしく整理","body":"やさしい説明です"},'
                    '{"title":"やさしく計算","body":"やさしい計算です"}],'
                    '"step_index":0,"math_steps_state":{"current":0,"max_reached":2,'
                    '"simplified":{},"expanded":{"0":[{"title":"やさしく整理","body":"やさしい説明です"},'
                    '{"title":"やさしく計算","body":"やさしい計算です"}]}}}'
                )
                return route.fulfill(status=200, content_type='application/json', body=body)
            if url.path == '/api/settings' and route.request.method == 'POST':
                settings_requests.append(route.request.post_data or '')
                return route.fulfill(status=200, content_type='application/json', body='{"status":"ok"}')
            return route.fulfill(status=200, content_type='application/json', body='{}')

        page.route('**/*', handle)
        page.goto(ORIGIN + '/', wait_until='load')
        page.wait_for_timeout(1200)
        return page, errors

    def render(self, page, text, streaming=False, message_id=42):
        page.evaluate(
            "([text, streaming, messageId]) => {"
            "  const welcome = document.getElementById('welcome-screen');"
            "  if (welcome) welcome.classList.add('hidden');"
            "  const host = document.createElement('div');"
            "  host.id = 'math-steps-test-host';"
            "  document.getElementById('chat-container').appendChild(host);"
            "  return renderAiMarkdownInto(host, text, { streaming, mathSteps: { messageId, streaming } });"
            "}",
            [text, streaming, message_id],
        )

    def test_steps_render_one_at_a_time_with_image_only_mathsvg(self):
        page, errors = self.open_page()
        self.render(page, STEP_TEXT, streaming=True)
        self.assertEqual(page.locator('#math-steps-test-host .math-steps').count(), 1)
        self.assertIn('1 / 3+', page.inner_text('#math-steps-test-host .math-steps-counter'))
        self.assertEqual(page.locator('#math-steps-test-host .math-steps-body .math-steps-prose').count(), 1)
        body = page.inner_text('#math-steps-test-host .math-steps-prose')
        self.assertIn('問題を整理する', page.inner_text('#math-steps-test-host .math-steps-title'))
        self.assertIn('まず、わかっていること', body)
        self.assertNotIn('式を作ります', page.inner_text('#math-steps-test-host .math-steps'))
        # mathsvg is an image without the code wrapper/preview/download UI.
        self.assertEqual(page.locator('#math-steps-test-host .mathsvg-render img').count(), 1)
        self.assertEqual(page.locator('#math-steps-test-host .code-wrapper').count(), 0)
        self.assertEqual(page.locator('#math-steps-test-host .mathsvg-render .copy-btn').count(), 0)
        # While streaming the last parsed step cannot be advanced yet.
        self.assertNoPageErrors(errors)

    def test_next_back_restart_and_finish(self):
        page, errors = self.open_page()
        self.render(page, STEP_TEXT, streaming=False)
        self.assertIn('1 / 3', page.inner_text('#math-steps-test-host .math-steps-counter'))
        page.click('#math-steps-test-host .math-steps-next')
        self.assertIn('2 / 3', page.inner_text('#math-steps-test-host .math-steps-counter'))
        self.assertIn('式を作ります', page.inner_text('#math-steps-test-host .math-steps-prose'))
        page.click('#math-steps-test-host .math-steps-next')
        self.assertIn('3 / 3', page.inner_text('#math-steps-test-host .math-steps-counter'))
        next_btn = page.locator('#math-steps-test-host .math-steps-next')
        self.assertEqual(next_btn.inner_text(), '完了')
        self.assertTrue(next_btn.is_disabled())
        page.click('#math-steps-test-host .math-steps-prev')
        self.assertIn('2 / 3', page.inner_text('#math-steps-test-host .math-steps-counter'))
        page.click('#math-steps-test-host .math-steps-restart')
        self.assertIn('1 / 3', page.inner_text('#math-steps-test-host .math-steps-counter'))
        self.assertNoPageErrors(errors)

    def test_progress_is_posted_after_step_change(self):
        progress = []
        page, errors = self.open_page(progress_requests=progress)
        self.render(page, STEP_TEXT, streaming=False)
        page.click('#math-steps-test-host .math-steps-next')
        page.wait_for_timeout(900)
        self.assertTrue(progress, 'progress request was not sent')
        self.assertIn('"current":1', progress[-1])
        self.assertIn('"message_id":42', progress[-1])
        self.assertNoPageErrors(errors)

    def test_simplify_splits_the_current_step_and_can_be_restored(self):
        progress = []
        page, errors = self.open_page(progress_requests=progress)
        self.render(page, STEP_TEXT, streaming=False)
        page.click('#math-steps-test-host .math-steps-simplify')
        page.wait_for_selector('#math-steps-test-host .math-steps-restore', timeout=3000)
        self.assertIn('1 / 4', page.inner_text('#math-steps-test-host .math-steps-counter'))
        body = page.inner_text('#math-steps-test-host .math-steps-prose')
        self.assertIn('やさしい説明です', body)
        self.assertNotIn('まず、わかっていること', body)
        self.assertEqual(page.locator('#math-steps-test-host .math-steps-restore').count(), 1)
        # The new smaller steps are navigable, then the untouched original step follows.
        page.click('#math-steps-test-host .math-steps-next')
        self.assertIn('2 / 4', page.inner_text('#math-steps-test-host .math-steps-counter'))
        self.assertIn('やさしい計算です', page.inner_text('#math-steps-test-host .math-steps-prose'))
        page.click('#math-steps-test-host .math-steps-next')
        self.assertIn('3 / 4', page.inner_text('#math-steps-test-host .math-steps-counter'))
        self.assertIn('式を立てる', page.inner_text('#math-steps-test-host .math-steps-title'))
        # Restoring collapses the split back to the original step.
        page.click('#math-steps-test-host .math-steps-prev')
        page.click('#math-steps-test-host .math-steps-restore')
        self.assertIn('1 / 3', page.inner_text('#math-steps-test-host .math-steps-counter'))
        self.assertIn('まず、わかっていること', page.inner_text('#math-steps-test-host .math-steps-prose'))
        page.wait_for_timeout(600)
        self.assertTrue(any('remove_expanded' in body for body in progress),
                        'restore must remove the saved expanded step')
        self.assertNoPageErrors(errors)

    def test_simplify_again_on_a_split_substep_sends_part_index(self):
        simplify = []
        page, errors = self.open_page(simplify_requests=simplify)
        self.render(page, STEP_TEXT, streaming=False)
        page.click('#math-steps-test-host .math-steps-simplify')
        page.wait_for_selector('#math-steps-test-host .math-steps-restore', timeout=3000)
        self.assertIn('1 / 4', page.inner_text('#math-steps-test-host .math-steps-counter'))
        self.assertIn('"step_index":0', simplify[-1])
        self.assertNotIn('part_index', simplify[-1])
        page.click('#math-steps-test-host .math-steps-next')
        page.click('#math-steps-test-host .math-steps-simplify')
        page.wait_for_timeout(850)
        self.assertIn('"step_index":0', simplify[-1])
        self.assertIn('"part_index":1', simplify[-1])
        self.assertNoPageErrors(errors)

    def test_long_press_simplify_sends_all_steps(self):
        simplify = []
        page, errors = self.open_page(simplify_requests=simplify)
        self.render(page, STEP_TEXT, streaming=False)
        btn = page.locator('#math-steps-test-host .math-steps-simplify')
        btn.dispatch_event('pointerdown', {'pointerType': 'touch', 'button': 0})
        page.wait_for_timeout(700)
        btn.dispatch_event('pointerup', {'pointerType': 'touch', 'button': 0})
        page.wait_for_selector('#math-steps-test-host .math-steps-restore', timeout=3000)
        self.assertTrue(simplify, 'long press must trigger simplify request')
        self.assertIn('"all_steps":true', simplify[-1])
        self.assertIn('1 / 4', page.inner_text('#math-steps-test-host .math-steps-counter'))
        self.assertIn('全本文1', page.inner_text('#math-steps-test-host .math-steps-prose'))
        # Long press while already on part 2 of an expanded step preserves partIndex instead of jumping back to part 1.
        page.click('#math-steps-test-host .math-steps-next')
        self.assertIn('2 / 4', page.inner_text('#math-steps-test-host .math-steps-counter'))
        self.assertIn('全本文2', page.inner_text('#math-steps-test-host .math-steps-prose'))
        btn.dispatch_event('pointerdown', {'pointerType': 'touch', 'button': 0})
        page.wait_for_timeout(700)
        btn.dispatch_event('pointerup', {'pointerType': 'touch', 'button': 0})
        page.wait_for_timeout(300)
        self.assertIn('2 / 4', page.inner_text('#math-steps-test-host .math-steps-counter'))
        self.assertIn('全本文2', page.inner_text('#math-steps-test-host .math-steps-prose'))
        self.assertNoPageErrors(errors)

    def test_streaming_single_step_shows_disabled_preparing_button(self):
        page, errors = self.open_page()
        self.render(page, '## ステップ 1 準備\n本文', streaming=True)
        self.assertIn('1 / 1+', page.inner_text('#math-steps-test-host .math-steps-counter'))
        next_btn = page.locator('#math-steps-test-host .math-steps-next')
        self.assertIn('次のステップを準備中', next_btn.inner_text())
        self.assertTrue(next_btn.is_disabled())
        self.assertNoPageErrors(errors)

    def test_without_step_headings_normal_markdown_is_unchanged(self):
        page, errors = self.open_page()
        self.render(page, '見出しのない普通の回答です。\n\n```svg\n<svg viewBox="0 0 10 10"><rect width="10" height="10"/></svg>\n```')
        self.assertEqual(page.locator('#math-steps-test-host .math-steps').count(), 0)
        self.assertEqual(page.locator('#math-steps-test-host .svg-code-render').count(), 1)
        self.assertNoPageErrors(errors)

    def test_pdf_and_copy_helpers_expand_steps_and_diagrams(self):
        page, errors = self.open_page()
        pdf = page.evaluate(
            "text => buildMathStepsPdfHtml(text, { current: 1, max_reached: 2, simplified: { '1': 'やさしい式の説明' } })",
            STEP_TEXT,
        )
        self.assertIn('ステップ 1', pdf)
        self.assertIn('ステップ 2', pdf)
        self.assertIn('やさしい式の説明', pdf)
        self.assertIn('mathsvg-render', pdf)
        copy_text = page.evaluate('text => prepareMathStepsCopyText(text)', STEP_TEXT)
        self.assertIn('## ステップ 1', copy_text)
        self.assertIn('［図］', copy_text)
        self.assertNotIn('mathsvg', copy_text)
        self.assertNotIn('<svg', copy_text)
        self.assertNoPageErrors(errors)

    def test_master_off_hides_chip_and_gear_modal_saves_partial_config(self):
        saved = []
        page, errors = self.open_page(settings_requests=saved)
        # The mocked settings payload has no math_steps_enabled, so the master is OFF.
        self.assertIn('hidden', page.get_attribute('#math-steps-container', 'class') or '')
        page.evaluate("openMathStepsModal()")
        page.wait_for_timeout(150)
        self.assertIn('modal-open', page.get_attribute('#math-steps-config-modal', 'class') or '')
        page.check('#math-steps-cfg-basics')
        page.select_option('#math-steps-cfg-level', 'detailed')
        page.select_option('#math-steps-cfg-step-size', 'small')
        page.select_option('#math-steps-cfg-diagrams', 'off')
        page.uncheck('#math-steps-cfg-animation')
        page.click('#math-steps-config-save')
        page.wait_for_timeout(300)
        self.assertTrue(saved, 'settings were not saved')
        self.assertIn('"math_steps_config"', saved[-1])
        self.assertIn('"basics":true', saved[-1])
        self.assertIn('"level":"detailed"', saved[-1])
        self.assertIn('"step_size":"small"', saved[-1])
        self.assertIn('"diagrams":"off"', saved[-1])
        self.assertIn('"animation":false', saved[-1])
        # Master is still OFF, so the prompt-bar chip must stay hidden.
        self.assertIn('hidden', page.get_attribute('#math-steps-container', 'class') or '')
        self.assertNoPageErrors(errors)

    def test_selection_explain_button_appears_only_in_math_steps_bubbles_with_quote(self):
        page, errors = self.open_page()
        page.set_viewport_size({'width': 1280, 'height': 800})
        page.evaluate(
            "text => {"
            "  const welcome = document.getElementById('welcome-screen');"
            "  if (welcome) welcome.classList.add('hidden');"
            "  const chat = document.getElementById('chat-container');"
            "  const mathWrap = document.createElement('div');"
            "  mathWrap.id = 'msg-42';"
            "  mathWrap.className = 'message-group';"
            "  const mathHost = document.createElement('div');"
            "  mathWrap.appendChild(mathHost);"
            "  chat.appendChild(mathWrap);"
            "  renderAiMarkdownInto(mathHost, text, { streaming: false, mathSteps: { messageId: 42, streaming: false } });"
            "  const normalWrap = document.createElement('div');"
            "  normalWrap.id = 'msg-99';"
            "  normalWrap.className = 'message-group';"
            "  const normalHost = document.createElement('div');"
            "  normalWrap.appendChild(normalHost);"
            "  chat.appendChild(normalWrap);"
            "  renderAiMarkdownInto(normalHost, '普通の回答テキストです。', { streaming: false });"
            "}",
            STEP_TEXT,
        )
        # Selecting text inside a math steps bubble shows BOTH Quote and わからない buttons.
        page.evaluate(
            "() => {"
            "  const el = document.querySelector('#msg-42 .math-steps-prose p');"
            "  const range = document.createRange();"
            "  range.selectNodeContents(el);"
            "  const sel = window.getSelection();"
            "  sel.removeAllRanges();"
            "  sel.addRange(range);"
            "  document.dispatchEvent(new MouseEvent('mouseup', { bubbles: true }));"
            "}"
        )
        self.assertTrue(page.locator('#quote-popover').is_visible())
        self.assertTrue(page.locator('#quote-math-explain-popover').is_visible())

        # Clicking わからない populates the quote, sets the explain prompt, and invokes send.
        result = page.evaluate(
            "() => {"
            "  let sent = null;"
            "  const input = document.getElementById('prompt-input');"
            "  const origFetch = window.fetch;"
            "  window.fetch = (url, init) => {"
            "    if (String(url).includes('/chat_stream')) {"
            "      sent = JSON.parse(init.body);"
            "      return Promise.reject(new DOMException('aborted', 'AbortError'));"
            "    }"
            "    return origFetch(url, init);"
            "  };"
            "  document.getElementById('quote-math-explain-popover').click();"
            "  return new Promise(resolve => setTimeout(() => {"
            "    window.fetch = origFetch;"
            "    resolve({ sent, promptVal: input.value });"
            "  }, 200));"
            "}"
        )
        self.assertIsNotNone(result['sent'])
        self.assertIn('まず、わかっていること', result['sent']['quote_text'])
        self.assertEqual(result['sent']['quote_message_id'], 42)
        self.assertEqual(result['sent']['message'], 'この部分がわかりません。わかりやすく説明してください。')

        # Selecting text inside a normal bubble shows Quote ONLY, not わからない.
        page.evaluate(
            "() => {"
            "  const el = document.querySelector('#msg-99 p');"
            "  const range = document.createRange();"
            "  range.selectNodeContents(el);"
            "  const sel = window.getSelection();"
            "  sel.removeAllRanges();"
            "  sel.addRange(range);"
            "  document.dispatchEvent(new MouseEvent('mouseup', { bubbles: true }));"
            "}"
        )
        self.assertTrue(page.locator('#quote-popover').is_visible())
        self.assertFalse(page.locator('#quote-math-explain-popover').is_visible())

        # Mobile layout: quote bar preview shows BOTH 引用する and わからない ONLY for math steps.
        page.set_viewport_size({'width': 390, 'height': 844})
        page.evaluate(
            "() => {"
            "  const el = document.querySelector('#msg-42 .math-steps-prose p');"
            "  const range = document.createRange();"
            "  range.selectNodeContents(el);"
            "  const sel = window.getSelection();"
            "  sel.removeAllRanges();"
            "  sel.addRange(range);"
            "  document.dispatchEvent(new MouseEvent('mouseup', { bubbles: true }));"
            "}"
        )
        self.assertTrue(page.locator('#quote-confirm-btn').is_visible())
        self.assertTrue(page.locator('#quote-math-explain-bar-btn').is_visible())
        page.evaluate(
            "() => {"
            "  const el = document.querySelector('#msg-99 p');"
            "  const range = document.createRange();"
            "  range.selectNodeContents(el);"
            "  const sel = window.getSelection();"
            "  sel.removeAllRanges();"
            "  sel.addRange(range);"
            "  document.dispatchEvent(new MouseEvent('mouseup', { bubbles: true }));"
            "}"
        )
        self.assertTrue(page.locator('#quote-confirm-btn').is_visible())
        self.assertFalse(page.locator('#quote-math-explain-bar-btn').is_visible())
        self.assertNoPageErrors(errors)

    def test_toggle_all_steps_and_jump_back_to_single_step(self):
        page, errors = self.open_page()
        self.render(page, STEP_TEXT, streaming=False)
        toggle = page.locator('#math-steps-test-host .math-steps-toggle-all')
        self.assertEqual(toggle.count(), 1)
        self.assertEqual(toggle.inner_text(), 'すべて表示')
        toggle.click()
        self.assertEqual(toggle.inner_text(), '1つずつ')
        self.assertIn('全 3 ステップ', page.inner_text('#math-steps-test-host .math-steps-counter'))
        self.assertEqual(page.locator('#math-steps-test-host .math-steps-all-item').count(), 3)
        # Clicking the 2nd step header jumps to step 2 in single-step mode.
        page.locator('#math-steps-test-host .math-steps-all-head[data-step-index="1"]').click()
        self.assertEqual(toggle.inner_text(), 'すべて表示')
        self.assertIn('2 / 3', page.inner_text('#math-steps-test-host .math-steps-counter'))
        self.assertIn('式を作ります', page.inner_text('#math-steps-test-host .math-steps-prose'))
        self.assertNoPageErrors(errors)

    def test_step_sections_render_as_distinct_cards_and_depth_badge(self):
        sectioned_text = '\n'.join([
            '先に結論の1文です。',
            '',
            '## ステップ 1 公式に当てはめる',
            '### 説明',
            '乗法公式を使います。',
            '',
            '```text',
            '### ノートに書く式',
            'これはフェンス内',
            '```',
            '',
            '### ノートに書く式',
            '$(x + 3)^2 = x^2 + 6x + 9$',
            '',
            '## ステップ 2 答え',
            '### 答え',
            '$x^2 + 6x + 9$',
        ])
        page, errors = self.open_page()
        self.render(page, sectioned_text, streaming=False)
        self.assertEqual(page.locator('#math-steps-test-host .math-steps-body .math-steps-prose').count(), 1)
        self.assertEqual(page.locator('#math-steps-test-host .math-steps-sec-explain').count(), 1)
        self.assertEqual(page.locator('#math-steps-test-host .math-steps-sec-calc').count(), 1)
        self.assertIn('説明', page.inner_text('#math-steps-test-host .math-steps-sec-explain .math-steps-sec-label'))
        self.assertIn('先に結論の1文です。', page.inner_text('#math-steps-test-host .math-steps-sec-explain'))
        self.assertIn('乗法公式を使います。', page.inner_text('#math-steps-test-host .math-steps-sec-explain'))
        self.assertIn('これはフェンス内', page.inner_text('#math-steps-test-host .math-steps-sec-explain'))
        self.assertIn('ノートに書く式', page.inner_text('#math-steps-test-host .math-steps-sec-calc .math-steps-sec-label'))
        # Step 2 renders answer card.
        page.click('#math-steps-test-host .math-steps-next')
        self.assertEqual(page.locator('#math-steps-test-host .math-steps-sec-answer').count(), 1)
        self.assertIn('答え', page.inner_text('#math-steps-test-host .math-steps-sec-answer .math-steps-sec-label'))
        # Show-all and PDF also preserve section cards.
        page.click('#math-steps-test-host .math-steps-toggle-all')
        self.assertEqual(page.locator('#math-steps-test-host .math-steps-sec-explain').count(), 1)
        self.assertEqual(page.locator('#math-steps-test-host .math-steps-sec-calc').count(), 1)
        self.assertEqual(page.locator('#math-steps-test-host .math-steps-sec-answer').count(), 1)
        pdf_html = page.evaluate('(text) => window.buildMathStepsPdfHtml(text, {})', sectioned_text)
        self.assertIn('math-steps-sec-explain', pdf_html)
        self.assertIn('math-steps-sec-calc', pdf_html)
        self.assertIn('math-steps-sec-answer', pdf_html)
        # Expanded step with depth=2 displays the level and position badge.
        page.evaluate(
            "([text]) => {"
            "  const host = document.getElementById('math-steps-test-host');"
            "  host.innerHTML = '';"
            "  window.renderMathStepsInto(host, text, {"
            "    streaming: false,"
            "    state: {"
            "      current: 0, max_reached: 0, simplified: {},"
            "      expanded: {'0': [{ title: '小さい数で考える', body: '### 説明\\nたとえ話', depth: 2 }, { title: '式にする', body: '### ノートに書く式\\n$1+1=2$', depth: 2 }]}"
            "    }"
            "  });"
            "}",
            [sectioned_text],
        )
        badge = page.locator('#math-steps-test-host .math-steps-header .math-steps-badge')
        self.assertTrue(badge.is_visible())
        self.assertEqual(badge.inner_text(), 'やさしい説明 Lv.2 1/2')
        self.assertNoPageErrors(errors)

    def test_step_animation_progress_bar_and_horizontal_swipe(self):
        page, errors = self.open_page()
        self.render(page, STEP_TEXT, streaming=False)
        fill = page.locator('#math-steps-test-host .math-steps-progress-fill')
        self.assertEqual(fill.count(), 1)
        self.assertIn('33%', fill.get_attribute('style') or '')
        page.click('#math-steps-test-host .math-steps-next')
        self.assertIn('2 / 3', page.inner_text('#math-steps-test-host .math-steps-counter'))
        self.assertIn('67%', fill.get_attribute('style') or '')
        self.assertIn('is-transitioning', page.get_attribute('#math-steps-test-host .math-steps-body', 'class') or '')
        self.assertIn('math-steps-anim-next', page.get_attribute('#math-steps-test-host .math-steps-body', 'class') or '')
        self.assertEqual(page.locator('#math-steps-test-host .math-steps-pane.is-outgoing').count(), 1)
        self.assertEqual(page.locator('#math-steps-test-host .math-steps-pane.is-incoming').count(), 1)
        page.wait_for_timeout(380)
        self.assertEqual(page.locator('#math-steps-test-host .math-steps-pane.is-outgoing').count(), 0)
        page.click('#math-steps-test-host .math-steps-prev')
        self.assertIn('1 / 3', page.inner_text('#math-steps-test-host .math-steps-counter'))
        self.assertIn('math-steps-anim-prev', page.get_attribute('#math-steps-test-host .math-steps-body', 'class') or '')
        page.wait_for_timeout(380)

        def dispatch_touch_swipe(pid, dx, dy, slow_ms=260):
            page.evaluate(
                "async ([pid, dx, dy, slowMs]) => {"
                "  const target = document.querySelector('#math-steps-test-host .math-steps-prose p') || document.querySelector('#math-steps-test-host .math-steps-body');"
                "  const rect = target.getBoundingClientRect();"
                "  const sx = rect.left + rect.width / 2;"
                "  const sy = rect.top + 10;"
                "  const mk = (type, x, y) => new PointerEvent(type, { bubbles: true, cancelable: true, isPrimary: true, pointerId: pid, pointerType: 'touch', clientX: x, clientY: y });"
                "  target.dispatchEvent(mk('pointerdown', sx, sy));"
                "  document.dispatchEvent(mk('pointermove', sx + dx * 0.25, sy + dy * 0.25));"
                "  await new Promise(r => setTimeout(r, Math.round(slowMs / 2)));"
                "  document.dispatchEvent(mk('pointermove', sx + dx * 0.65, sy + dy * 0.65));"
                "  await new Promise(r => setTimeout(r, Math.round(slowMs / 2)));"
                "  document.dispatchEvent(mk('pointermove', sx + dx, sy + dy));"
                "  document.dispatchEvent(mk('pointerup', sx + dx, sy + dy));"
                "}",
                [pid, dx, dy, slow_ms],
            )

        # Short slow drag must NOT accidentally switch steps.
        dispatch_touch_swipe(10, -44, 2, slow_ms=320)
        self.assertIn('1 / 3', page.inner_text('#math-steps-test-host .math-steps-counter'))
        # Diagonal drag (vertical ratio too high) must NOT switch steps.
        dispatch_touch_swipe(11, -130, -90, slow_ms=220)
        self.assertIn('1 / 3', page.inner_text('#math-steps-test-host .math-steps-counter'))
        # Deliberate horizontal touch swipe left advances to step 2.
        dispatch_touch_swipe(12, -190, 4, slow_ms=240)
        self.assertIn('2 / 3', page.inner_text('#math-steps-test-host .math-steps-counter'))
        page.wait_for_timeout(380)
        # Vertical gesture must not trigger step switch.
        dispatch_touch_swipe(13, -25, -140, slow_ms=200)
        self.assertIn('2 / 3', page.inner_text('#math-steps-test-host .math-steps-counter'))
        # Deliberate swipe right returns to step 1.
        dispatch_touch_swipe(14, 190, 2, slow_ms=240)
        self.assertIn('1 / 3', page.inner_text('#math-steps-test-host .math-steps-counter'))
        self.assertNoPageErrors(errors)

    def test_next_button_scrolls_answer_bubble_top_below_header(self):
        page, errors = self.open_page()
        page.set_viewport_size({'width': 412, 'height': 600})
        tall_step1 = '\n'.join([f'- ステップ1の長い説明行 {i} です。途中の考え方と式の意味を丁寧に確認します。' for i in range(1, 55)])
        tall_step2 = '\n'.join([f'- ステップ2の長い説明行 {i} です。次の計算手順と確認を順番に追います。' for i in range(1, 55)])
        tall_text = f'## ステップ 1 確認\n{tall_step1}\n\n## ステップ 2 計算\n{tall_step2}'
        page.evaluate(
            "text => {"
            "  const welcome = document.getElementById('welcome-screen');"
            "  if (welcome) welcome.classList.add('hidden');"
            "  const chat = document.getElementById('chat-container');"
            "  chat.style.scrollBehavior = 'auto';"
            "  const spacer = document.createElement('div');"
            "  spacer.style.height = '600px';"
            "  chat.appendChild(spacer);"
            "  const wrap = document.createElement('div');"
            "  wrap.className = 'message-group';"
            "  const bubble = document.createElement('div');"
            "  bubble.className = 'message-bubble';"
            "  bubble.id = 'math-scroll-bubble';"
            "  const host = document.createElement('div');"
            "  host.id = 'math-steps-test-host';"
            "  bubble.appendChild(host);"
            "  wrap.appendChild(bubble);"
            "  chat.appendChild(wrap);"
            "  renderAiMarkdownInto(host, text, { streaming: false, mathSteps: { messageId: 77, streaming: false } });"
            "  const style = document.createElement('style');"
            "  style.textContent = '#math-steps-test-host .math-steps-body { min-height: 1100px; }';"
            "  document.head.appendChild(style);"
            "  chat.scrollTop = chat.scrollHeight;"
            "}",
            tall_text,
        )
        page.wait_for_timeout(100)
        page.evaluate("() => { const chat = document.getElementById('chat-container'); chat.scrollTop = chat.scrollHeight; }")
        before_top = page.evaluate(
            "() => document.getElementById('math-scroll-bubble').getBoundingClientRect().top - document.getElementById('chat-container').getBoundingClientRect().top"
        )
        self.assertLess(before_top, -50, f'expected bubble top scrolled above viewport, got {before_top}')
        page.click('#math-steps-test-host .math-steps-next')
        page.wait_for_function(
            "() => {"
            "  const top = document.getElementById('math-scroll-bubble').getBoundingClientRect().top - document.getElementById('chat-container').getBoundingClientRect().top;"
            "  return top >= 0 && top <= 40;"
            "}",
            timeout=3000,
        )
        self.assertIn('2 / 2', page.inner_text('#math-steps-test-host .math-steps-counter'))
        after_top = page.evaluate(
            "() => document.getElementById('math-scroll-bubble').getBoundingClientRect().top - document.getElementById('chat-container').getBoundingClientRect().top"
        )
        self.assertGreaterEqual(after_top, 0, f'bubble top must not be hidden behind header, got {after_top}')
        self.assertLessEqual(after_top, 40, f'bubble top should sit directly below header, got {after_top}')
        self.assertNoPageErrors(errors)


    def test_all_steps_card_tap_problem_label_and_proof_section(self):
        multi_text = '\n'.join([
            '## ステップ 1 【大問1（1）】 解き方を確認する',
            '### 説明',
            '方針を決めます。',
            '',
            '## ステップ 2 【大問1（2）】 証明を書く',
            '### 説明',
            '二項定理に代入します。',
            '',
            '### ノートに書く証明',
            '二項定理より $(a+b)^n = \\cdots$ である。',
            '両辺に $a=1, b=1$ を代入すると $(1+1)^n = 2^n$ が成り立つ。',
            '',
            '## ステップ 3 【基礎問142】 答え',
            '### 証明の方針',
            'これは計算カードではなく見出しのまま残る。',
            '',
            '### 答え',
            '以上より成り立つ。',
        ])
        page, errors = self.open_page()
        self.render(page, multi_text, streaming=False)
        # Single-step header shows problem label badge separately from the title.
        prob_badge = page.locator('#math-steps-test-host .math-steps-header .math-steps-problem-badge')
        self.assertTrue(prob_badge.is_visible())
        self.assertEqual(prob_badge.inner_text(), '大問1（1）')
        self.assertEqual(page.inner_text('#math-steps-test-host .math-steps-header .math-steps-title'), '解き方を確認する')
        # Open all-steps view and verify card badges + proof card classification.
        page.click('#math-steps-test-host .math-steps-toggle-all')
        card_badges = page.locator('#math-steps-test-host .math-steps-all-item .math-steps-problem-badge')
        self.assertEqual(card_badges.count(), 3)
        self.assertEqual(card_badges.nth(0).inner_text(), '大問1（1）')
        self.assertEqual(card_badges.nth(1).inner_text(), '大問1（2）')
        self.assertEqual(card_badges.nth(2).inner_text(), '基礎問142')
        self.assertEqual(page.locator('#math-steps-test-host .math-steps-sec-calc').count(), 1)
        self.assertIn('ノートに書く証明', page.inner_text('#math-steps-test-host .math-steps-sec-calc .math-steps-sec-label'))
        # Clicking the body of card 2 (not the header button) switches to step 2 in single-step view.
        page.locator('#math-steps-test-host .math-steps-all-item[data-step-index="1"] .math-steps-sec-calc').click()
        self.assertEqual(page.locator('#math-steps-test-host .math-steps-toggle-all').inner_text(), 'すべて表示')
        self.assertIn('2 / 3', page.inner_text('#math-steps-test-host .math-steps-counter'))
        self.assertEqual(prob_badge.inner_text(), '大問1（2）')
        self.assertEqual(page.inner_text('#math-steps-test-host .math-steps-header .math-steps-title'), '証明を書く')
        # Expanded sub-steps inherit parent problem label when the sub-step omits it.
        page.evaluate(
            "([text]) => {"
            "  const host = document.getElementById('math-steps-test-host');"
            "  host.innerHTML = '';"
            "  window.renderMathStepsInto(host, text, {"
            "    streaming: false,"
            "    state: {"
            "      current: 0, max_reached: 0, simplified: {},"
            "      expanded: {'0': [{ title: '小さい数で確かめる', body: '### 説明\\n確認します。', depth: 1 }]}"
            "    }"
            "  });"
            "}",
            [multi_text],
        )
        self.assertEqual(
            page.locator('#math-steps-test-host .math-steps-header .math-steps-problem-badge').inner_text(),
            '大問1（1）',
        )
        # PDF export retains the problem label.
        pdf_html = page.evaluate('(text) => window.buildMathStepsPdfHtml(text, {})', multi_text)
        self.assertIn('【大問1（1）】', pdf_html)
        self.assertNoPageErrors(errors)

    def test_streaming_completed_prefix_holds_incomplete_blocks_and_renders_progressively(self):
        page, errors = self.open_page()
        page.evaluate(
            "() => {"
            "  let host = document.getElementById('math-steps-test-host');"
            "  if (!host) {"
            "    host = document.createElement('div');"
            "    host.id = 'math-steps-test-host';"
            "    document.body.appendChild(host);"
            "  }"
            "  host.innerHTML = '';"
            "}"
        )
        # 1. Partial first heading should hold the waiting Math Steps frame, not raw `## ステ`.
        page.evaluate(
            "() => window.renderMathStepsInto(document.getElementById('math-steps-test-host'), '## ステ', { streaming: true, mathSteps: { streaming: true, expected: true } })"
        )
        self.assertEqual(page.locator('#math-steps-test-host .math-steps[data-math-steps-waiting="1"]').count(), 1)
        self.assertNotIn('## ステ', page.inner_text('#math-steps-test-host'))

        # 2. Completed heading + completed clause + unclosed mathsvg -> renders completed text and diagram pending badge.
        partial_svg = (
            '## ステップ 1 整理する\n'
            '### 説明\n'
            'まず、条件を確認します。\n'
            '```mathsvg\n'
            '<svg viewBox="0 0 100 60"><rect x="0" y="0" width="50"'
        )
        page.evaluate(
            "(t) => window.renderMathStepsInto(document.getElementById('math-steps-test-host'), t, { streaming: true, mathSteps: { streaming: true, expected: true } })",
            partial_svg,
        )
        self.assertIn('1 / 1+', page.inner_text('#math-steps-test-host .math-steps-counter'))
        self.assertIn('まず、条件を確認します。', page.inner_text('#math-steps-test-host .math-steps-prose'))
        self.assertEqual(page.locator('#math-steps-test-host .mathsvg-render').count(), 0)
        self.assertIn('図を描いています', page.inner_text('#math-steps-test-host .math-steps-stream-pending'))

        # 3. Once the fence closes, the completed SVG renders immediately.
        closed_svg = partial_svg + ' height="40"/></svg>\n```\n'
        page.evaluate(
            "(t) => window.renderMathStepsInto(document.getElementById('math-steps-test-host'), t, { streaming: true, mathSteps: { streaming: true, expected: true } })",
            closed_svg,
        )
        self.assertEqual(page.locator('#math-steps-test-host .mathsvg-render').count(), 1)
        self.assertEqual(page.locator('#math-steps-test-host .math-steps-stream-pending').count(), 0)
        self.assertNoPageErrors(errors)

    def test_simplify_ndjson_stream_blurs_and_reveals_progressively(self):
        context = self.browser.new_context(service_workers='block')
        self.addCleanup(context.close)
        page = context.new_page()
        errors = []
        page.on('pageerror', lambda error: errors.append(str(error).splitlines()[0]))

        ndjson_lines = '\n'.join([
            '{"type":"start","step_index":0,"part_index":null,"depth":1}',
            '{"type":"delta","step_index":0,"content":"## ステップ 1 やさしく整理\\n### 説明\\n"}',
            '{"type":"delta","step_index":0,"content":"ゆっくり確認します。\\n"}',
            '{"type":"done","status":"ok","text":"### 説明\\nゆっくり確認します。","steps":[{"title":"やさしく整理","body":"### 説明\\nゆっくり確認します。","depth":1}],"step_index":0,"depth":1,"math_steps_state":{"current":0,"max_reached":0,"simplified":{},"expanded":{"0":[{"title":"やさしく整理","body":"### 説明\\nゆっくり確認します。","depth":1}]}}}',
        ]) + '\n'

        def handle(route):
            url = urlparse(route.request.url)
            if f'{url.scheme}://{url.netloc}' != ORIGIN:
                return route.abort()
            if url.path == '/':
                return route.fulfill(status=200, content_type='text/html', body=self.html)
            if url.path.startswith('/static/'):
                path = (APP_ROOT / url.path.lstrip('/')).resolve()
                if path.is_file() and (APP_ROOT / 'static') in path.parents:
                    return route.fulfill(status=200, path=str(path))
                return route.fulfill(status=404, body='')
            if url.path == '/api/math_steps/simplify':
                return route.fulfill(status=200, content_type='application/x-ndjson', body=ndjson_lines)
            return route.fulfill(status=200, content_type='application/json', body='{}')

        page.route('**/*', handle)
        page.goto(ORIGIN + '/', wait_until='domcontentloaded')
        page.wait_for_function("() => typeof window.renderMathStepsInto === 'function'")
        self.render(page, STEP_TEXT, streaming=False)

        # Verify in-flight visual structure: slow blur fade-in + feathered mask, no physical curtain/bar.
        in_flight = page.evaluate(
            "() => new Promise(resolve => {"
            "  const root = document.querySelector('#math-steps-test-host .math-steps');"
            "  const origFetch = window.fetch;"
            "  let releaseFetch = null;"
            "  window.fetch = (url, init) => {"
            "    if (String(url).includes('/api/math_steps/simplify')) {"
            "      return new Promise((_, reject) => { releaseFetch = () => reject(new Error('abort-check')); });"
            "    }"
            "    return origFetch(url, init);"
            "  };"
            "  root.querySelector('.math-steps-simplify').click();"
            "  const stage = root.querySelector('.math-steps-simplify-stage');"
            "  const initialBlurred = stage ? stage.classList.contains('is-blurred') : null;"
            "  const oldEl = stage ? stage.querySelector('.math-steps-simplify-old') : null;"
            "  const oldTransition = oldEl ? getComputedStyle(oldEl).transitionDuration : '';"
            "  const hasCurtain = !!(stage && stage.querySelector('.math-steps-simplify-curtain, .math-steps-simplify-curtain-edge, .math-steps-simplify-curtain-veil'));"
            "  const hasStatusFloat = !!(stage && stage.querySelector('.math-steps-simplify-status-float .math-steps-simplify-pill'));"
            "  requestAnimationFrame(() => requestAnimationFrame(() => {"
            "    const afterRafBlurred = stage ? stage.classList.contains('is-blurred') : null;"
            "    stage.classList.add('is-revealing');"
            "    const newEl = stage.querySelector('.math-steps-simplify-new');"
            "    const newStyle = getComputedStyle(newEl);"
            "    const oldStyle = getComputedStyle(oldEl);"
            "    const maskNew = newStyle.maskImage || newStyle.webkitMaskImage || '';"
            "    const maskOld = oldStyle.maskImage || oldStyle.webkitMaskImage || '';"
            "    const clipNew = newStyle.clipPath || '';"
            "    window.fetch = origFetch;"
            "    if (releaseFetch) releaseFetch();"
            "    setTimeout(() => resolve({ initialBlurred, afterRafBlurred, oldTransition, hasCurtain, hasStatusFloat, maskNew, maskOld, clipNew }), 50);"
            "  }));"
            "})"
        )
        self.assertFalse(in_flight['initialBlurred'], 'blur must fade in on rAF rather than snapping on frame 0')
        self.assertTrue(in_flight['afterRafBlurred'], 'blur class must activate after initial unblurred paint')
        self.assertIn('0.68s', in_flight['oldTransition'])
        self.assertFalse(in_flight['hasCurtain'], 'physical curtain/veil/bar elements must not exist')
        self.assertTrue(in_flight['hasStatusFloat'], 'lightweight floating status pill must exist')
        self.assertIn('linear-gradient', in_flight['maskNew'])
        self.assertIn('linear-gradient', in_flight['maskOld'])
        self.assertEqual(in_flight['clipNew'], 'none')

        # Now run the actual NDJSON stream simplify end-to-end and verify live DOM promotion (no rewrite after finish).
        page.click('#math-steps-test-host .math-steps-simplify')
        page.wait_for_timeout(850)
        self.assertIn('ゆっくり確認します。', page.inner_text('#math-steps-test-host .math-steps-prose'))
        self.assertEqual(page.locator('#math-steps-test-host .math-steps-sec-explain').count(), 1)
        self.assertEqual(page.locator('#math-steps-test-host .math-steps-restore').count(), 1)
        # Restore button lives outside .math-steps-body so showing it never rewrites the step body.
        self.assertEqual(page.locator('#math-steps-test-host .math-steps-body .math-steps-restore').count(), 0)
        self.assertTrue(page.locator('#math-steps-test-host .math-steps-restore-wrap .math-steps-restore').is_visible())
        self.assertNoPageErrors(errors)

    def test_simplify_creates_branch_preserves_dom_and_restore_deletes_branch(self):
        context = self.browser.new_context(service_workers='block')
        self.addCleanup(context.close)
        page = context.new_page()
        errors = []
        delete_requests = []
        page.on('pageerror', lambda error: errors.append(str(error).splitlines()[0]))

        branch_state = {
            'current': 0,
            'max_reached': 0,
            'simplified': {},
            'expanded': {'0': [{'title': 'やさしく整理', 'body': '### 説明\nゆっくり確認します。', 'depth': 1}]},
            'simplify_source_id': 42,
        }
        branch_msg = {
            'id': 99,
            'role': 'assistant',
            'parent_id': 10,
            'content': STEP_TEXT,
            'model': 'gemini-3.6-flash',
            'math_steps_state': branch_state,
        }
        ndjson_lines = '\n'.join([
            '{"type":"start","step_index":0,"part_index":null,"depth":1}',
            '{"type":"delta","step_index":0,"content":"## ステップ 1 やさしく整理\\n### 説明\\nゆっくり確認します。\\n"}',
            json.dumps({
                'type': 'done',
                'status': 'ok',
                'text': '### 説明\nゆっくり確認します。',
                'steps': [{'title': 'やさしく整理', 'body': '### 説明\nゆっくり確認します。', 'depth': 1}],
                'step_index': 0,
                'depth': 1,
                'branch_message_id': 99,
                'source_message_id': 42,
                'message': branch_msg,
                'math_steps_state': branch_state,
            }, ensure_ascii=False),
        ]) + '\n'

        def handle(route):
            url = urlparse(route.request.url)
            if f'{url.scheme}://{url.netloc}' != ORIGIN:
                return route.abort()
            if url.path == '/':
                return route.fulfill(status=200, content_type='text/html', body=self.html)
            if url.path.startswith('/static/'):
                path = (APP_ROOT / url.path.lstrip('/')).resolve()
                if path.is_file() and (APP_ROOT / 'static') in path.parents:
                    return route.fulfill(status=200, path=str(path))
                return route.fulfill(status=404, body='')
            if url.path == '/api/math_steps/simplify':
                return route.fulfill(status=200, content_type='application/x-ndjson', body=ndjson_lines)
            if url.path.startswith('/api/messages/') and route.request.method == 'DELETE':
                delete_requests.append(f'{url.path}?{url.query}')
                return route.fulfill(
                    status=200, content_type='application/json',
                    body=json.dumps({'status': 'ok', 'scope': 'branch', 'deleted_ids': [99]}),
                )
            return route.fulfill(status=200, content_type='application/json', body='{}')

        page.route('**/*', handle)
        page.goto(ORIGIN + '/', wait_until='domcontentloaded')
        page.wait_for_function("() => typeof window.renderMathStepsInto === 'function'")

        # Seed a real bubble inside #chat-container with allMessages so branch promotion & undo work end-to-end.
        page.evaluate(
            "(stepText) => {"
            "  const w = document.getElementById('welcome-screen'); if (w) w.classList.add('hidden');"
            "  allMessages = ["
            "    { id: 10, role: 'user', parent_id: null, content: '質問' },"
            "    { id: 42, role: 'assistant', parent_id: 10, content: stepText, model: 'gemini-3.6-flash', math_steps_state: null }"
            "  ];"
            "  messageStore[10] = '質問';"
            "  messageStore[42] = stepText;"
            "  currentLeafId = 42;"
            "  renderThreadTree({ animate: false });"
            "}",
            STEP_TEXT,
        )

        # Trigger simplify and tag the streamed section node to verify it is promoted without DOM rebuild.
        page.evaluate(
            "() => {"
            "  const root = document.querySelector('#msg-42 .math-steps');"
            "  const obs = new MutationObserver(() => {"
            "    const sec = root.querySelector('.math-steps-simplify-new .math-steps-sec-explain');"
            "    if (sec && !sec.dataset.keepCheck) sec.dataset.keepCheck = 'live';"
            "  });"
            "  obs.observe(root, { childList: true, subtree: true });"
            "  window.__testKeepObs = obs;"
            "  root.querySelector('.math-steps-simplify').click();"
            "}"
        )
        page.wait_for_timeout(850)
        promoted = page.evaluate(
            "() => {"
            "  if (window.__testKeepObs) window.__testKeepObs.disconnect();"
            "  const group = document.getElementById('msg-99');"
            "  const sec = group ? group.querySelector('.math-steps-sec-explain') : null;"
            "  const switcher = group ? group.querySelector('[data-version-switcher=\"1\"]') : null;"
            "  return {"
            "    hasMsg99: !!group,"
            "    hasMsg42: !!document.getElementById('msg-42'),"
            "    keptLiveNode: sec ? sec.dataset.keepCheck === 'live' : false,"
            "    switcherText: switcher ? switcher.textContent.replace(/\\s+/g, ' ').trim() : '',"
            "    allIds: allMessages.map(m => m.id),"
            "    currentLeafId,"
            "  };"
            "}"
        )
        self.assertTrue(promoted['hasMsg99'])
        self.assertFalse(promoted['hasMsg42'])
        self.assertTrue(promoted['keptLiveNode'], 'streamed section node must be promoted live without DOM rewrite')
        self.assertEqual(promoted['switcherText'], '2 / 2')
        self.assertEqual(promoted['allIds'], [10, 42, 99])
        self.assertEqual(promoted['currentLeafId'], 99)

        # Clicking 「元の説明に戻す」 deletes branch 99 with scope=branch and switches back to branch 42.
        page.click('#msg-99 .math-steps-restore')
        page.wait_for_selector('#msg-42', timeout=3000)
        self.assertEqual(delete_requests, ['/api/messages/99?scope=branch'])
        after_restore = page.evaluate(
            "() => ({ allIds: allMessages.map(m => m.id), currentLeafId, switcherCount: document.querySelectorAll('#msg-42 [data-version-switcher=\"1\"]').length })"
        )
        self.assertEqual(after_restore['allIds'], [10, 42])
        self.assertEqual(after_restore['currentLeafId'], 42)
        self.assertEqual(after_restore['switcherCount'], 0)
        self.assertNoPageErrors(errors)

    def test_why_button_and_two_finger_double_and_triple_tap(self):
        page, errors = self.open_page()
        requests = []

        def handle_simplify(route):
            body = json.loads(route.request.post_data or '{}')
            requests.append(body)
            is_all = body.get('all_steps') is True
            part = {'title': '理由つき', 'body': '### 説明\nなぜその操作をするかの理由を追加しました。', 'depth': 1, 'mode': 'why'}
            expanded = {'0': [part], '1': [part], '2': [part]} if is_all else {'0': [part]}
            route.fulfill(
                status=200,
                content_type='application/json',
                body=json.dumps({
                    'status': 'ok',
                    'mode': body.get('mode', 'simplify'),
                    'all_steps': is_all,
                    'steps': [part],
                    'depth': 1,
                    'math_steps_state': {'current': 0, 'max_reached': 0, 'simplified': {}, 'expanded': expanded},
                }),
            )

        page.route('**/api/math_steps/simplify', handle_simplify)
        self.render(page, STEP_TEXT, streaming=False)

        # Why button is rendered alongside simplify button.
        why_btn = page.locator('#math-steps-test-host .math-steps-why')
        self.assertEqual(why_btn.count(), 1)
        self.assertIn('なぜか', why_btn.inner_text())

        # Clicking 「なぜか」 sends mode="why" and displays 「理由を追加」 badge.
        why_btn.click()
        page.wait_for_timeout(450)
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0].get('mode'), 'why')
        self.assertNotIn('all_steps', requests[0])
        badge = page.locator('#math-steps-test-host .math-steps-header .math-steps-badge')
        self.assertEqual(badge.inner_text(), '理由を追加')

        # Two-finger double-tap triggers mode="why" on the current step.
        def dispatch_two_finger_tap():
            page.evaluate(
                "() => {"
                "  const target = document.querySelector('#math-steps-test-host .math-steps-body');"
                "  const rect = target.getBoundingClientRect();"
                "  const x1 = rect.left + rect.width * 0.4, y1 = rect.top + 30;"
                "  const x2 = rect.left + rect.width * 0.6, y2 = rect.top + 30;"
                "  const t1 = { identifier: 1, clientX: x1, clientY: y1, target };"
                "  const t2 = { identifier: 2, clientX: x2, clientY: y2, target };"
                "  const mk = (type, touches) => { const e = new Event(type, { bubbles: true, cancelable: true }); Object.defineProperty(e, 'touches', { value: touches }); return e; };"
                "  target.dispatchEvent(mk('touchstart', [t1, t2]));"
                "  target.dispatchEvent(mk('touchend', []));"
                "}"
            )

        self.render(page, STEP_TEXT, streaming=False)
        requests.clear()
        dispatch_two_finger_tap()
        page.wait_for_timeout(80)
        dispatch_two_finger_tap()
        page.wait_for_timeout(450)
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0].get('mode'), 'why')
        self.assertNotIn('all_steps', requests[0])

        # Two-finger triple-tap triggers mode="why" with all_steps=true.
        self.render(page, STEP_TEXT, streaming=False)
        requests.clear()
        dispatch_two_finger_tap()
        page.wait_for_timeout(60)
        dispatch_two_finger_tap()
        page.wait_for_timeout(60)
        dispatch_two_finger_tap()
        page.wait_for_timeout(350)
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0].get('mode'), 'why')
        self.assertTrue(requests[0].get('all_steps'))
        self.assertNoPageErrors(errors)


if __name__ == '__main__':
    unittest.main()
