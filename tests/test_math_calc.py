"""筆算・縦書き計算図アセット（mathcalc）の生成・Web/Android同期・ブラウザ描画の回帰テスト。"""
import importlib.util
import json
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MATH_CALC_JS = ROOT / "static" / "js" / "math_calc.js"
MATH_CALC_MIN_JS = ROOT / "static" / "js" / "math_calc.min.js"


def _read_chat_core_source() -> str:
    parts = sorted((ROOT / "static" / "js" / "chat_core_parts").glob("chat_core.part*.js"))
    return "".join(p.read_text(encoding="utf-8") for p in parts)


def _run_node(script: str) -> str:
    res = subprocess.run(
        ["node", "-e", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if res.returncode != 0:
        raise AssertionError(f"node failed ({res.returncode}):\n{res.stderr}\n{res.stdout}")
    return res.stdout


class MathCalcAssetTests(unittest.TestCase):
    def test_all_six_calculation_types_render_clean_svg(self):
        out = _run_node(
            f"""
            const mc = require({json.dumps(str(MATH_CALC_JS))});
            const cases = [
                {{ name: 'polydiv_auto', spec: 'type: polydiv\\ndivisor: x - 3\\ndividend: 2x^3 + 2x^2 - 23x + 10', expect: ['整式の割り算の筆算', '13', '2x'] }},
                {{ name: 'polydiv_stage', spec: 'type: polydiv\\ndivisor: x - 3\\ndividend: 2x^3 + 2x^2 - 23x + 10\\nstage: 1', expect: ['8x'] }},
                {{ name: 'polydiv_missing_terms', spec: 'type: polydiv\\ndivisor: x - 1\\ndividend: x^3 - 1', expect: ['x', '0'] }},
                {{ name: 'polydiv_explicit_symbolic', spec: 'type: polydiv\\ndivisor: x - a\\ndividend: x^3 | - a^3\\nquotient: | x^2 | + ax | + a^2\\nsteps:\\n  - x^3 | - ax^2\\n  = | ax^2 | - a^3', expect: ['ax', 'a'] }},
                {{ name: 'longdiv_auto', spec: 'type: longdiv\\ndivisor: 208\\ndividend: 871', expect: ['数の割り算の筆算', '8', '3', '9'] }},
                {{ name: 'longdiv_decimals', spec: 'type: longdiv\\ndivisor: 4\\ndividend: 1\\ndecimals: 2', expect: ['.'] }},
                {{ name: 'longdiv_shift', spec: 'type: longdiv\\ndivisor: 1.2\\ndividend: 15.6', expect: ['×10'] }},
                {{ name: 'add_decimal', spec: 'type: add\\noperands: 12.34, 5.6', expect: ['足し算の筆算', '.'] }},
                {{ name: 'sub_int', spec: 'type: sub\\noperands: 1000, 347', expect: ['引き算の筆算'] }},
                {{ name: 'mul_multi', spec: 'type: mul\\noperands: 123, 45', expect: ['掛け算の筆算', '6', '5'] }},
                {{ name: 'synthetic_jp', spec: 'type: synthetic\\ncoeffs: 2, 2, -23, 10\\nroot: 3', expect: ['組立除法', '13', '24'] }},
                {{ name: 'synthetic_frac', spec: 'type: synthetic\\ncoeffs: 2, -1, 3\\nroot: 1/2', expect: ['組立除法', '1/2'] }},
                {{ name: 'synthetic_left', spec: 'type: synthetic\\nstyle: left\\ncoeffs: 1, -4, 3\\nroot: 1', expect: ['組立除法'] }},
                {{ name: 'ladder_gcd', spec: 'type: ladder\\nnumbers: 24, 36', expect: ['すだれ算', '24', '36'] }},
                {{ name: 'ladder_factor', spec: 'type: ladder\\nnumbers: 72', expect: ['すだれ算', '72'] }},
                {{ name: 'ladder_lcm3', spec: 'type: ladder\\nmode: lcm\\nnumbers: 12, 18, 30', expect: ['すだれ算', '30'] }},
                {{ name: 'ladder_explicit', spec: 'type: ladder\\nsteps:\\n  2 | 24, 36\\n  2 | 12, 18\\n    | 6, 9', expect: ['すだれ算', '18'] }},
                {{ name: 'tasuki_ok', spec: 'type: tasuki\\nleft: 2, 3\\nright: 3, 1\\ntarget: 11\\ncaption: (2x + 3)(3x + 1)', expect: ['たすき掛け', '11 ○', '(2x + 3)(3x + 1)'] }},
                {{ name: 'tasuki_ng', spec: 'type: tasuki\\nleft: 2, 3\\nright: 1, 3\\ntarget: 11', expect: ['9 ×'] }},
            ];
            for (const c of cases) {{
                const svg = mc.renderSvg(c.spec);
                if (!svg.startsWith('<svg ') || !svg.endsWith('</svg>')) {{
                    throw new Error('Invalid SVG for ' + c.name);
                }}
                for (const token of c.expect) {{
                    if (!svg.includes(token)) {{
                        throw new Error(c.name + ' missing expected token: ' + token);
                    }}
                }}
            }}
            // Invalid spec returns empty string (so Markdown falls back to code block)
            if (mc.renderSvg('type: unknown_xyz\\nfoo: bar') !== '') {{
                throw new Error('Expected empty string for invalid type');
            }}
            // XML escaping prevents injection
            const escaped = mc.renderSvg('type: tasuki\\nleft: 2, 3\\nright: 3, 1\\ncaption: <script>alert(1)</script>');
            if (escaped.includes('<script>') || !escaped.includes('&lt;script&gt;')) {{
                throw new Error('XML escaping failed');
            }}
            console.log('ALL_OK:' + cases.length);
            """
        )
        self.assertIn("ALL_OK:19", out)

    def test_minified_asset_exists_and_is_valid(self):
        self.assertTrue(MATH_CALC_MIN_JS.is_file(), "static/js/math_calc.min.js must be built")
        res = subprocess.run(["node", "--check", str(MATH_CALC_MIN_JS)], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)


class MathCalcAutoNoticeAndSyncTests(unittest.TestCase):
    def test_server_notice_registered_and_synced_across_web_and_android(self):
        import app as target

        self.assertIn("mathcalc", target.AUTO_SYSTEM_PROMPT_NOTICE_KEYS)
        self.assertIn("mathcalc", target.AUTO_SYSTEM_PROMPT_NOTICE_LABELS)
        self.assertIn("mathcalc", target.AUTO_SYSTEM_PROMPT_NOTICE_DEFAULTS)
        default_text = target.AUTO_SYSTEM_PROMPT_NOTICE_DEFAULTS["mathcalc"]
        for keyword in ("polydiv", "longdiv", "synthetic", "ladder", "tasuki", "mathcalc"):
            self.assertIn(keyword, default_text)

        # Default config enables mathcalc
        cfg = target._build_default_auto_system_prompt_notices_config()
        self.assertTrue(cfg["mathcalc"]["enabled"])

        # Server background injects mathcalc only when enabled
        bg_src = (ROOT / "server" / "background.py").read_text(encoding="utf-8")
        self.assertIn('_auto_notice_enabled("mathcalc")', bg_src)
        self.assertIn('_auto_notice_text("mathcalc")', bg_src)

        # Web settings list includes mathcalc right after mathjax
        chat_src = _read_chat_core_source()
        self.assertIn("{ key: 'mathcalc', label: '筆算・縦書き計算図（mathcalc）' }", chat_src)
        self.assertIn("lowerLang === 'mathcalc'", chat_src)

        # Template loads math_calc.min.js
        scripts_html = (ROOT / "templates" / "chat" / "scripts.html").read_text(encoding="utf-8")
        self.assertIn("js/math_calc.min.js", scripts_html)

        # Android Models.kt, SystemPromptBuilder.kt, MarkdownBlocks.kt, serverless-defaults.json
        models_kt = (ROOT / "android/app/src/main/java/com/minashin1120/aiplayground/data/Models.kt").read_text(encoding="utf-8")
        self.assertIn('Triple("mathcalc", "筆算・縦書き計算図（mathcalc）", "")', models_kt)

        builder_kt = (ROOT / "android/app/src/main/java/com/minashin1120/aiplayground/data/direct/SystemPromptBuilder.kt").read_text(encoding="utf-8")
        self.assertIn('notices.enabled("mathcalc")', builder_kt)

        blocks_kt = (ROOT / "android/app/src/main/java/com/minashin1120/aiplayground/ui/MarkdownBlocks.kt").read_text(encoding="utf-8")
        self.assertIn('"mathcalc"', blocks_kt)
        self.assertIn("MathCalcRenderer.renderSvg", blocks_kt)

        serverless = json.loads(
            (ROOT / "android/app/src/main/assets/serverless-defaults.json").read_text(encoding="utf-8")
        )
        self.assertIn("mathcalc", serverless["auto_system_prompt_notices_config"])
        self.assertEqual(
            serverless["auto_system_prompt_notices_config"]["mathcalc"]["text"],
            default_text,
        )

    def test_math_steps_prompt_uses_mathcalc_even_when_diagrams_off(self):
        import app as target

        prompt_auto = target.build_math_steps_system_prompt({"diagrams": "auto"})
        prompt_off = target.build_math_steps_system_prompt({"diagrams": "off"})
        self.assertIn("```mathcalc", prompt_auto)
        self.assertIn("mathcalc も省略しない", prompt_off)
        self.assertNotIn('<svg viewBox="0 0 430 274"', prompt_auto)


@unittest.skipUnless(importlib.util.find_spec("playwright") is not None, "playwright not installed")
class MathCalcBrowserRenderTests(unittest.TestCase):
    def test_renders_mathcalc_in_normal_chat_and_math_steps_in_chromium(self):
        from playwright.sync_api import sync_playwright

        marked_matches = sorted((ROOT / "static" / "vendor").glob("marked-*.min.js"))
        dompurify_matches = sorted((ROOT / "static" / "vendor").glob("dompurify-*.min.js"))
        self.assertTrue(marked_matches, "marked vendor script not found")
        self.assertTrue(dompurify_matches, "dompurify vendor script not found")
        marked_path = marked_matches[-1]
        dompurify_path = dompurify_matches[-1]

        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            try:
                page = browser.new_page(viewport={"width": 900, "height": 700})
                page.set_content("<!doctype html><html><body><div id='out'></div></body></html>")
                page.add_script_tag(path=str(marked_path))
                page.add_script_tag(path=str(dompurify_path))
                page.add_script_tag(path=str(MATH_CALC_MIN_JS))

                dims = page.evaluate(
                    """async () => {
                        window.marked.use({
                            renderer: {
                                code(c, i) {
                                    const l = ((i || '').match(/\\S*/) || [''])[0].toLowerCase();
                                    if (l === 'mathcalc') {
                                        const html = window.MathCalc.renderHtml(c || '');
                                        if (html) return html;
                                    }
                                    return '<pre><code>' + (c || '') + '</code></pre>';
                                }
                            }
                        });
                        const md = [
                            '通常のチャットでの整式の割り算:',
                            '```mathcalc',
                            'type: polydiv',
                            'divisor: x - 3',
                            'dividend: 2x^3 + 2x^2 - 23x + 10',
                            '```',
                            'たすき掛け:',
                            '```mathcalc',
                            'type: tasuki',
                            'left: 2, 3',
                            'right: 3, 1',
                            'target: 11',
                            '```',
                        ].join('\\n');
                        document.getElementById('out').innerHTML = window.DOMPurify.sanitize(window.marked.parse(md));
                        const imgs = Array.from(document.querySelectorAll('.mathcalc-render img'));
                        await Promise.all(imgs.map((img) => img.complete ? Promise.resolve() : new Promise((r) => { img.onload = r; img.onerror = r; })));
                        return imgs.map((img) => ({
                            w: img.naturalWidth,
                            h: img.naturalHeight,
                            srcPrefix: (img.getAttribute('src') || '').slice(0, 24),
                        }));
                    }"""
                )
                self.assertEqual(len(dims), 2)
                for item in dims:
                    self.assertGreater(item["w"], 100)
                    self.assertGreater(item["h"], 80)
                    self.assertEqual(item["srcPrefix"], "data:image/svg+xml;chars")
            finally:
                browser.close()


if __name__ == "__main__":
    unittest.main()
