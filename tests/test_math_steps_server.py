import json
import os
import unittest
from pathlib import Path
from datetime import datetime
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("FLASK_SECRET_KEY", "math-steps-test-secret")
os.environ.setdefault("DATABASE_URL", "sqlite:////tmp/ai-chat-math-steps-tests.db")
os.environ.setdefault("REDIS_URL", "redis://127.0.0.1:6399/15")
os.environ.setdefault("RUN_SCHEMA_MIGRATIONS", "0")
os.environ.setdefault("VERBOSE_DEBUG_LOGS", "0")

import app as target


class MathStepsServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        target.app.config.update(TESTING=True, MAINTENANCE_MODE=False, TRUSTED_HOSTS=["localhost"])
        target._ensure_temp_chat_monitor_running = lambda: None

    def setUp(self):
        self._turnstile_gate_patcher = mock.patch.object(target, "_bot_turnstile_active", return_value=False)
        self._turnstile_gate_patcher.start()
        self.addCleanup(self._turnstile_gate_patcher.stop)
        with target.app.app_context():
            target.db.session.remove()
            target.db.drop_all()
            target.db.create_all()
            self.user = target.User(username="math-owner", is_setup_completed=True)
            self.user.set_password("test-password")
            self.other = target.User(username="math-other", is_setup_completed=True)
            self.other.set_password("test-password")
            target.db.session.add_all([self.user, self.other])
            target.db.session.commit()
            self.user_id, self.other_id = self.user.id, self.other.id
            step_content = "## ステップ 1 整理する\n本文1\n\n## ステップ 2 計算する\n本文2"
            self.thread = target.Thread(
                user_id=self.user_id,
                public_id=target.generate_thread_public_id(),
                title="Math",
                include_global_instruction=False,
            )
            target.db.session.add(self.thread)
            target.db.session.flush()
            self.message = target.Message(
                thread_id=self.thread.id, role="assistant", model="gemini-3.6-flash",
                content=step_content, job_id="job_math_1",
            )
            target.db.session.add(self.message)
            other_thread = target.Thread(
                user_id=self.other_id,
                public_id=target.generate_thread_public_id(),
                title="Other",
                include_global_instruction=False,
            )
            target.db.session.add(other_thread)
            target.db.session.flush()
            self.other_message = target.Message(
                thread_id=other_thread.id, role="assistant", model="gemini-3.6-flash",
                content=step_content,
            )
            target.db.session.add(self.other_message)
            target.db.session.commit()
            self.thread_public_id = self.thread.public_id
            self.message_id = self.message.id
            self.other_message_id = self.other_message.id

    def tearDown(self):
        with target.app.app_context():
            target.db.session.remove()

    def client(self, user_id=None):
        client = target.app.test_client()
        with client.session_transaction() as sess:
            sess["_user_id"] = str(user_id or self.user_id)
            sess["_fresh"] = True
            sess["csrf_token"] = "csrf-test-token"
        return client

    def call(self, client, method, path, **kwargs):
        headers = kwargs.pop("headers", {})
        headers.setdefault("X-CSRF-Token", "csrf-test-token")
        return client.open(path, method=method, headers=headers, base_url="https://localhost", **kwargs)

    def test_config_defaults_and_prompt_builder(self):
        self.assertEqual(target.normalize_math_steps_config(None), target.MATH_STEPS_DEFAULTS)
        normalized = target.normalize_math_steps_config({
            "basics": "true", "level": "bogus", "step_size": "large",
            "diagrams": "off", "animation": 0,
        })
        self.assertEqual(normalized, {
            "basics": True, "level": "easy", "step_size": "large",
            "diagrams": "off", "animation": False,
        })
        prompt = target.build_math_steps_system_prompt(normalized)
        self.assertIn("## ステップ 1", prompt)
        self.assertIn("mathsvg", prompt)
        self.assertNotIn("{{math_", prompt)
        self.assertIn("図は使わない", prompt)

    def test_prompt_continues_from_a_handwritten_note(self):
        prompt = target.build_math_steps_system_prompt(target.MATH_STEPS_DEFAULTS)
        for phrase in (
            "問題を最初から解き直さない",
            "消しゴムで消して",
            "なぜそこが間違っていて、なぜその式に直すのか",
            "書き直す正しい式",
            "指摘だけで終わらせない",
            "1回で全部書く",
            "最初の見出しを「問題を整理する」にしない",
        ):
            self.assertIn(phrase, prompt)
        for basics in (False, True):
            built = target.build_math_steps_system_prompt({"basics": basics})
            self.assertIn("ノートの続き", built)
        self.assertNotIn("{{math_", prompt)

    def test_prompt_expands_model_answer_in_image_with_full_math_steps(self):
        for basics in (False, True):
            prompt = target.build_math_steps_system_prompt({"basics": basics})
            for phrase in (
                "その模範解答の解法の方針・流れ・文字の置き方・使う公式を骨格（ベース）にして",
                "分かりやすく拡張（肉付け）する形でステップ解説を作る",
                "学習者がその模範解答を見ている・理解している前提で話さない",
                "非公開の指導書",
                "解答・解説の存在や記述に言及する言い回し",
                "模範解答で省略されている途中計算（1行1操作）",
                "印刷された模範解答・解説は学習者自身の手書きノートとは区別する",
            ):
                self.assertIn(phrase, prompt)
        simplify_prompt = target.build_math_steps_simplify_prompt(target.MATH_STEPS_DEFAULTS)
        for phrase in (
            "模範解答・解説の画像を見ている前提の言い回しを使わない・引き継がない",
            "学習者の手元に模範解答・解説の画像はない前提で書き直す",
        ):
            self.assertIn(phrase, simplify_prompt)
        self.assertNotIn("{{math_", prompt)

    def test_prompt_answers_a_quoted_step_without_restarting_from_basics(self):
        for basics in (False, True):
            prompt = target.build_math_steps_system_prompt({"basics": basics})
            for phrase in (
                "Context (User Quote)",
                "問題全体を最初から解き直さない",
                "最初の見出しを「問題を整理する」「基礎を確認する」「前提の確認」にしない",
                "前提の復習を独立したステップにしない",
                "引用部分の説明に必要なステップだけ",
                "引用がどのステップ・式か特定できないときは、推測で別の式を解説せず",
            ):
                self.assertIn(phrase, prompt)
            self.assertNotIn("{{math_", prompt)

    def test_prompt_handles_a_short_follow_up_without_a_quote(self):
        for basics in (False, True):
            prompt = target.build_math_steps_system_prompt({"basics": basics})
            for phrase in (
                "引用がない短い追加質問",
                "直前の回答への追加質問として扱い",
                "1〜3ステップで答える",
                "最初の1文で質問への答えを言い切ってから",
                "1〜3ステップに圧縮してはならない",
                "同じ説明や同じ解き方を繰り返さず",
                "その数がどこから出たか",
                "式変形の向きを言葉で明示する",
                "別の文字を勝手に導入しない",
                "展開・代入で確かめ",
            ):
                self.assertIn(phrase, prompt)
            self.assertNotIn("{{math_", prompt)

    def test_prompt_prioritizes_standard_methods_concrete_examples_and_self_contained_steps(self):
        prompt = target.build_math_steps_system_prompt(target.MATH_STEPS_DEFAULTS)
        for phrase in (
            "参考書・教科書の王道手順（再現できる定石）を最優先する",
            "着眼点（「なぜその一手を選ぶか」）",
            "なぜ今その操作をするのか",
            "なぜその式・変形・ルールが成り立つのか",
            "そうすると何が分かり、次にどうつながるのか",
            "抽象的な考え方は小さな具体例で先に腑に落とす",
            "数学と無関係なこじつけの日常たとえ話は禁止",
            "冒頭の見取り図（最初から解くとき）",
            "この系統の問題（〇〇を求める問題／〇〇の形の因数分解など）は、①〇〇 → ②〇〇 → ③〇〇 という流れで解きます",
            "見取り図では抽象的な文字式や専門記号",
            "同じ種類の問題に共通する王道の解き方の流れ",
            "複数の小問（(1)〜(5)など）があるとき",
            "小問ごとに系統・型が変わる場合は各小問の最初のステップの冒頭でも",
            "1ステップ完結（前の式を省略しない・図も省略しない）",
            "説明とノートに書く式の書き分け",
            "### 説明",
            "### ノートに書く式",
            "### 答え",
            "分数は斜線 `/` を使わず、必ず縦分数 `\\frac{分子}{分母}` を使う",
            "英語流の記号",
            "いきなり本番の計算まで詰め込まず",
            "なぜその数を選んだか・どうやって見当をつけたか",
            "## ステップ 1` より前には何も書かない",
            "小問ごとの答えの見出しには必ず問題番号を付ける",
            "オウム返し厳禁",
            "必ず小さな具体的な数字の例",
        ):
            self.assertIn(phrase, prompt)

    def test_prompt_keeps_the_explanation_when_only_the_wording_changes(self):
        for basics in (False, True):
            prompt = target.build_math_steps_system_prompt({"basics": basics})
            for phrase in (
                "書き方の変更を求められたとき",
                "説明を短くしたり省略したりしない",
                "指摘された部分だけを言い換え",
                "説明そのものを止めない",
                "謝罪や前置きだけで終わらせない",
                "直前の回答のステップ数と詳しさを保つ",
                "書き方の変更には適用しない",
                "見出しを付けずに1〜2文だけで終えない",
            ):
                self.assertIn(phrase, prompt)
            self.assertNotIn("{{math_", prompt)

    def test_prompt_presents_formulas_right_before_equations_and_reuses_them(self):
        for basics in (False, True):
            prompt = target.build_math_steps_system_prompt({"basics": basics})
            for phrase in (
                "基礎知識・公式の提示と再利用",
                "独立ステップ（「基礎を確認する」「使う公式を確認する」など）は作らない",
                "「立式直前」に説明する",
                "教科書・参考書の標準公式を一から導出・証明しない",
                "問題自体が公式の導出・証明を求めている場合",
                "一般の文字式を展開・係数比較して一から求め直してはならない",
                "公式導出の途中式を `### ノートに書く式` に並べたりせず",
                "先ほど説明した〇〇の公式（実際の公式）より、",
                "公式の名前だけを書いて実際の公式を省略したり",
            ):
                self.assertIn(phrase, prompt)
            self.assertNotIn("「そういう公式だから」で押し切らず", prompt)
            for ctrl in ("\x07", "\x08", "\f", "\t"):
                self.assertNotIn(ctrl, prompt)
            self.assertNotIn("{{math_", prompt)
        simplify_prompt = target.build_math_steps_simplify_prompt(target.MATH_STEPS_DEFAULTS)
        self.assertIn("一般の文字式で展開・係数比較して一から求め直す回り道ステップは作らない", simplify_prompt)

    def test_prompt_requires_diagrams_and_variation_tables(self):
        prompt_auto = target.build_math_steps_system_prompt({"diagrams": "auto"})
        for phrase in (
            "図と増減表について",
            "ヒストグラム",
            "度数分布表",
            "必ず mathsvg で分かりやすい図を描く",
            "1つの回答の図の個数を2個までに制限しない",
            "図が必要なステップでは前のステップに図があっても必ず描く",
            "ノートの続きから解くときであっても",
            "必ず増減表（Markdownの表形式",
            "計算の流れに合わせて増減表へ埋めながら進める",
            "積極的に使う",
            "個数制限なし",
        ):
            self.assertIn(phrase, prompt_auto)
        self.assertNotIn("最大2個", prompt_auto)
        prompt_off = target.build_math_steps_system_prompt({"diagrams": "off"})
        self.assertIn("図は使わない", prompt_off)
        self.assertIn("増減表などの表は省略しない", prompt_off)

    def test_simplify_prompt_explains_known_values_and_direction(self):
        prompt = target.build_math_steps_simplify_prompt(target.MATH_STEPS_DEFAULTS)
        for phrase in (
            "なぜそうするのか・なぜそうなるのか・そうすると何が分かり次にどうできるのか",
            "オウム返し厳禁",
            "数学と無関係なこじつけの日常たとえ話は禁止",
            "学習者のノート添削・間違い直しステップでは、修正指示を絶対に削らない",
            "ノートのどこまで合っているか",
            "ノートのどこを消すか",
            "消したあとにノートへ書き直す正しい式",
            "図（mathsvg）が必要なステップでは、元のステップに図がなくても必ず描く",
            "新しい文字の勝手な導入・背理法や一般文字の厳密証明は禁止",
            "無意味な水増し・回り道・往復変形は禁止",
            "小さな具体的な数の計算例",
            "すでに説明した内容のやり直し・重複は厳禁",
            "もう一度説明し直したり",
            "元の説明とほぼ同じ短さ・同じ抽象度で言い換えただけにしない",
            "数学的な中身とノート修正指示は保ちつつ、分かりにくい文章はゼロから分かりやすく書き直す",
            "### 説明",
            "### ノートに書く式",
            "なぜこうなる？",
            "1つの項ずつ計算して見せる",
            "検算だけでやり方を代用しない",
            "具体的な簡単な数を実際に代入して",
            "値・式・条件の出どころ",
            "式変形の向き",
            "「〇〇の公式」と実際の公式を書いてから「より、」でつなげて",
            "先ほど説明した〇〇の公式（実際の公式）より、",
            "3行以上べた書きで続く長い段落にしない",
            "分数は説明文のインライン数式も含めて",
            "\\frac{分子}{分母}",
            "参考情報自体は書き直さず",
            "## ステップ N 見出し",
        ):
            self.assertIn(phrase, prompt)
        self.assertNotIn("元のステップに mathsvg がある場合だけ", prompt)

        prompt_no_diag = target.build_math_steps_simplify_prompt({"diagrams": "off"})
        self.assertIn("図の設定はOFFのため", prompt_no_diag)
        self.assertNotIn("元のステップに mathsvg がなくても", prompt_no_diag)

        substep_prompt = target.build_math_steps_simplify_prompt(
            target.MATH_STEPS_DEFAULTS, is_substep=True, simplify_depth=2
        )
        for phrase in (
            "小ステップの再説明 Lv.2",
            "すでに分割された小ステップのルール",
            "数学と無関係な日常たとえ話は使わず",
            "すでに説明した内容のやり直し・重複は厳禁",
        ):
            self.assertIn(phrase, substep_prompt)
        self.assertNotIn("お菓子を同じ数ずつ", substep_prompt)

        deep_prompt = target.build_math_steps_simplify_prompt(
            target.MATH_STEPS_DEFAULTS, is_substep=True, simplify_depth=3
        )
        for phrase in (
            "超かみくだき Lv.3",
            "3回目以降の超かみくだきルール",
            "説明を無理に削って短く済ませず",
        ):
            self.assertIn(phrase, deep_prompt)
        self.assertNotIn("150〜250文字以内", deep_prompt)

        all_prompt = target.build_math_steps_simplify_all_prompt(
            target.MATH_STEPS_DEFAULTS,
            [{"title": "整理", "body": "式A"}, {"title": "計算", "body": "式B"}],
        )
        self.assertIn("[[[STEP 0]]]", all_prompt)
        self.assertIn("[[[STEP 1]]]", all_prompt)

    def test_prompt_requires_explaining_math_symbols(self):
        system_prompt = target.build_math_steps_system_prompt(target.MATH_STEPS_DEFAULTS)
        simplify_prompt = target.build_math_steps_simplify_prompt(target.MATH_STEPS_DEFAULTS)
        for text in (system_prompt, simplify_prompt):
            for phrase in ("\\binom{n}{k}", "読み方", "何を意味する記号か", "小さい具体的な数の例", "\\binom{6}{4}"):
                self.assertIn(phrase, text)
        self.assertIn("数式記号・表記の意味を省略しない", simplify_prompt)
        self.assertIn("Lv.2・Lv.3以降", simplify_prompt)

    def test_prompt_requires_origin_reason_and_unskipped_steps(self):
        self.assertNotIn("\t", target.MATH_STEPS_FORMAT_PROMPT)
        self.assertNotIn("\f", target.MATH_STEPS_FORMAT_PROMPT)
        for level in target.MATH_STEPS_LEVELS:
            for step_size in target.MATH_STEPS_STEP_SIZES:
                prompt = target.build_math_steps_system_prompt({
                    "basics": True, "level": level, "step_size": step_size,
                })
                for phrase in (
                    "出どころ・理由・途中計算の省略禁止",
                    "1ステップにつき1つの小さな操作・考え方だけに絞り",
                    "遠慮なくステップを細かく分ける",
                    "問題文・図・与えられた条件",
                    "前のステップで求めた数や式",
                    "1行につき1操作だけ示し",
                    "検算だけで、変形のやり方の説明を代用してはならない",
                    "説明を短くするために「どこから来たか」「なぜそうするか」「途中の計算手順」を省いてはならない",
                    "複数の操作（例: 代入と因数分解）を1ステップに詰め込んだり",
                    "使う直前に丁寧に添える",
                ):
                    self.assertIn(phrase, prompt)
                self.assertNotIn("{{math_", prompt)
        detailed = target.build_math_steps_system_prompt({"level": "detailed"})
        self.assertIn("1操作ごとの途中計算", detailed)
        self.assertIn("すべての行のあいだに言葉で理由を添える", detailed)
        easy = target.build_math_steps_system_prompt({"level": "easy"})
        self.assertIn("1操作も省かず書く", easy)
        normal = target.build_math_steps_system_prompt({"level": "normal"})
        self.assertIn("式変形のやり方を毎回明示する", normal)

    def test_android_math_steps_prompt_values_stay_in_sync_with_server(self):
        kt = Path(
            "android/app/src/main/java/com/minashin1120/aiplayground/data/MathSteps.kt"
        ).read_text(encoding="utf-8")
        for basics in (True, False):
            self.assertIn(target._basics_instruction(basics), kt)
        for level in target.MATH_STEPS_LEVELS:
            self.assertIn(target._level_instruction(level), kt)
        for step_size in target.MATH_STEPS_STEP_SIZES:
            self.assertIn(target._step_size_instruction(step_size), kt)
        for diagrams in target.MATH_STEPS_DIAGRAM_MODES:
            self.assertIn(target._diagram_instruction(diagrams), kt)

    def test_background_and_browser_fast_inject_the_math_prompt(self):
        background = Path("server/background.py").read_text()
        projects = Path("server/projects.py").read_text()
        browser_fast = Path("server/routes_browser_fast.py").read_text()
        self.assertIn("combine_system_prompt_layers", background)
        self.assertIn('options.get("math_steps")', projects)
        self.assertIn("build_math_steps_system_prompt", projects)
        self.assertIn("math_steps_system_prompt", browser_fast)

    def test_strip_python_artifacts_and_image_only_simplify_context(self):
        raw_with_pyexec = (
            "```python\nimport os\nos.listdir('/mnt/data')\n```\n\n"
            "**Output:**\n```\n['a.png']\n```\n"
            "## ステップ 1 整理する\n本文1\n\n"
            "## ステップ 2 答え\n本文2\n"
            "![Agentic View](/files/1/x.png)\n"
            '```pyexec\n{"code":"import os\\nos.listdir(\'/mnt/data\')","output":"[\'a.png\']"}\n```\n'
        )
        cleaned = target.strip_math_steps_python_artifacts(raw_with_pyexec)
        self.assertNotIn("os.listdir", cleaned)
        self.assertNotIn("pyexec", cleaned)
        self.assertNotIn("Agentic View", cleaned)
        steps = target.extract_math_steps(cleaned)
        self.assertEqual([s["body"] for s in steps], ["本文1", "本文2"])
        # Ordinary Python block without pyexec / Agentic View stays untouched.
        plain_code = "## ステップ 1 例\n```python\nprint(1 + 2)\n```\n"
        self.assertEqual(target.strip_math_steps_python_artifacts(plain_code), plain_code)

        with target.app.app_context():
            u_msg = target.Message(
                thread_id=self.thread.id, role="user", model="gemini-3.6-flash",
                content="", image_url='["1/test.webp"]',
            )
            target.db.session.add(u_msg)
            target.db.session.flush()
            a_msg = target.Message(
                thread_id=self.thread.id, role="assistant", model="gemini-3.6-flash",
                parent_id=u_msg.id, content=raw_with_pyexec,
            )
            target.db.session.add(a_msg)
            target.db.session.commit()
            extracted = target.extract_math_steps(target._math_steps_message_content(a_msg))
            ctx, _ = target._build_math_steps_simplify_context(a_msg, extracted, {}, 0, None)
            self.assertIn("問題文や学習者のノートは画像で送られておりテキストはありません", ctx)
            self.assertIn("ノートの修正指示", ctx)
            self.assertIn("この回答の全体見出し一覧", ctx)
            self.assertIn("1. 整理する ← 今回の対象", ctx)
            self.assertIn("2. 答え", ctx)

    def test_extract_math_steps_ignores_fenced_headings(self):
        text = (
            "前置き\n## ステップ 1 整理する\n本文1\n```mathsvg\n"
            "## ステップ 9 図の中\n```\n### Step 2 計算する\n本文2\n"
        )
        steps = target.extract_math_steps(text)
        self.assertEqual([step["title"] for step in steps], ["整理する", "計算する"])
        self.assertEqual([step["index"] for step in steps], [0, 1])
        self.assertIn("本文1", steps[0]["body"])
        self.assertEqual(steps[0]["title"], "整理する")
        self.assertIn("本文2", steps[1]["body"])

    def test_encrypted_math_steps_state_round_trip(self):
        with target.app.app_context():
            message = target.db.session.get(target.Message, self.message_id)
            message.is_encrypted = True
            message.content = target.encrypt_val(message.content)
            message.math_steps_state = target.encrypt_val(json.dumps({
                "current": 2, "max_reached": 3, "simplified": {"0": "暗号化された説明"},
                "expanded": {"1": [{"title": "やさしい", "body": "暗号化された分割"}]},
            }, ensure_ascii=False))
            target.db.session.commit()

        payload = self.call(self.client(), "GET", f"/api/threads/{self.thread_public_id}")
        self.assertEqual(payload.status_code, 200)
        row = next(r for r in payload.get_json()["messages"] if r["id"] == self.message_id)
        self.assertEqual(row["math_steps_state"]["current"], 2)
        self.assertEqual(row["math_steps_state"]["simplified"]["0"], "暗号化された説明")
        self.assertEqual(
            row["math_steps_state"]["expanded"]["1"][0]["body"], "暗号化された分割"
        )

        saved = self.call(self.client(), "POST", "/api/math_steps/progress", json={
            "message_id": self.message_id, "current": 3, "max_reached": 4,
        })
        self.assertEqual(saved.status_code, 200, saved.get_data(as_text=True))
        self.assertEqual(saved.get_json()["math_steps_state"]["current"], 3)
        with target.app.app_context():
            message = target.db.session.get(target.Message, self.message_id)
            self.assertTrue(message.math_steps_state)
            self.assertNotIn("max_reached\", 4", message.math_steps_state)
            self.assertEqual(
                json.loads(target.decrypt_val(message.math_steps_state))["max_reached"], 4
            )

    def test_settings_get_and_post_math_steps(self):
        client = self.client()
        got = self.call(client, "GET", "/api/settings")
        self.assertEqual(got.status_code, 200)
        payload = got.get_json()
        self.assertFalse(payload["math_steps_enabled"])
        self.assertEqual(payload["math_steps_config"], target.MATH_STEPS_DEFAULTS)

        saved = self.call(client, "POST", "/api/settings", json={
            "math_steps_enabled": True,
            "math_steps_config": {"basics": True, "level": "bogus", "animation": False},
            "default_math_steps": True,
        })
        self.assertEqual(saved.status_code, 200, saved.get_data(as_text=True))
        payload = self.call(client, "GET", "/api/settings").get_json()
        self.assertTrue(payload["math_steps_enabled"])
        self.assertTrue(payload["default_math_steps"])
        self.assertEqual(payload["math_steps_config"], {
            "basics": True, "level": "easy", "step_size": "normal",
            "diagrams": "auto", "animation": False,
        })

    def test_progress_api_ownership_and_clamping(self):
        client = self.client()
        ok = self.call(client, "POST", "/api/math_steps/progress", json={
            "message_id": self.message_id, "current": 1, "max_reached": 2,
        })
        self.assertEqual(ok.status_code, 200, ok.get_data(as_text=True))
        state = ok.get_json()["math_steps_state"]
        self.assertEqual((state["current"], state["max_reached"]), (1, 2))

        back = self.call(client, "POST", "/api/math_steps/progress", json={
            "message_id": self.message_id, "current": 999, "max_reached": 1,
        })
        state = back.get_json()["math_steps_state"]
        self.assertEqual((state["current"], state["max_reached"]), (120, 120))

        by_job = self.call(client, "POST", "/api/math_steps/progress", json={
            "job_id": "job_math_1", "current": 0, "max_reached": 5,
        })
        self.assertEqual(by_job.status_code, 200)

        foreign = self.call(self.client(self.other_id), "POST", "/api/math_steps/progress", json={
            "message_id": self.message_id, "current": 1, "max_reached": 1,
        })
        self.assertEqual(foreign.status_code, 404)

    def test_simplify_validation_and_success(self):
        client = self.client()
        no_step = self.call(client, "POST", "/api/math_steps/simplify", json={
            "message_id": self.message_id, "step_index": 9,
        })
        self.assertEqual(no_step.status_code, 400)

        foreign = self.call(self.client(self.other_id), "POST", "/api/math_steps/simplify", json={
            "message_id": self.message_id, "step_index": 0,
        })
        self.assertEqual(foreign.status_code, 404)

        with target.app.app_context():
            empty = target.Message(
                thread_id=target.Thread.query.filter_by(user_id=self.user_id).first().id,
                role="assistant", model="gemini-3.6-flash", content="",
            )
            target.db.session.add(empty)
            target.db.session.commit()
            empty_id = empty.id
        empty_resp = self.call(client, "POST", "/api/math_steps/simplify", json={
            "message_id": empty_id, "step_index": 0,
        })
        self.assertEqual(empty_resp.status_code, 409)

        with mock.patch.object(
            target, "_call_math_steps_simplify_model",
            return_value=(
                "## ステップ 1 やさしく整理\nやさしい本文1\n\n"
                "## ステップ 2 やさしく計算\nやさしい本文2",
                None,
            ),
        ):
            done = self.call(client, "POST", "/api/math_steps/simplify", json={
                "message_id": self.message_id, "step_index": 1,
            })
        self.assertEqual(done.status_code, 200, done.get_data(as_text=True))
        body = done.get_json()
        branch1_id = body["branch_message_id"]
        self.assertNotEqual(branch1_id, self.message_id)
        self.assertEqual(body["source_message_id"], self.message_id)
        self.assertEqual(body["message"]["id"], branch1_id)
        self.assertEqual(body["math_steps_state"]["simplify_source_id"], self.message_id)
        self.assertEqual(body["depth"], 1)
        self.assertEqual([step["title"] for step in body["steps"]], ["やさしく整理", "やさしく計算"])
        self.assertEqual([step["depth"] for step in body["steps"]], [1, 1])
        self.assertIn("やさしい本文1", body["text"])
        self.assertIn("やさしい本文2", body["text"])
        self.assertNotIn("1", body["math_steps_state"]["simplified"])
        self.assertEqual(
            body["math_steps_state"]["expanded"]["1"][1]["body"], "やさしい本文2"
        )
        # Original message stays untouched as the source branch.
        with target.app.app_context():
            orig = target.db.session.get(target.Message, self.message_id)
            orig_state = target._read_math_steps_state(orig)
            self.assertEqual(orig_state["expanded"], {})

        # Splitting one of the new sub-steps again creates another branch and escalates depth.
        seen_substep_prompts = []

        def fake_substep(user, model_key, prompt, gemini_free_tier=False):
            seen_substep_prompts.append(prompt)
            return (
                "## ステップ 1 さらに分ける\nさらに本文A\n\n"
                "## ステップ 2 続き\nさらに本文B",
                None,
            )

        with mock.patch.object(
            target, "_call_math_steps_simplify_model", side_effect=fake_substep
        ):
            again = self.call(client, "POST", "/api/math_steps/simplify", json={
                "message_id": branch1_id, "step_index": 1, "part_index": 0,
            })
            branch2_id = again.get_json()["branch_message_id"]
            again_deep = self.call(client, "POST", "/api/math_steps/simplify", json={
                "message_id": branch2_id, "step_index": 1, "part_index": 0,
            })
        self.assertEqual(again.status_code, 200, again.get_data(as_text=True))
        self.assertEqual(again.get_json()["depth"], 2)
        self.assertEqual(again.get_json()["math_steps_state"]["simplify_source_id"], branch1_id)
        self.assertIn("小ステップの再説明 Lv.2", seen_substep_prompts[0])
        parts = again.get_json()["math_steps_state"]["expanded"]["1"]
        self.assertEqual(len(parts), 3)
        self.assertEqual(parts[0]["body"], "さらに本文A")
        self.assertEqual(parts[0]["depth"], 2)
        self.assertEqual(parts[2]["body"], "やさしい本文2")
        self.assertEqual(parts[2]["depth"], 1)
        self.assertEqual(again_deep.status_code, 200, again_deep.get_data(as_text=True))
        self.assertEqual(again_deep.get_json()["depth"], 3)
        self.assertEqual(again_deep.get_json()["math_steps_state"]["simplify_source_id"], branch2_id)
        self.assertIn("超かみくだき Lv.3", seen_substep_prompts[1])
        self.assertEqual(again_deep.get_json()["math_steps_state"]["expanded"]["1"][0]["depth"], 3)

        invalid_part = self.call(client, "POST", "/api/math_steps/simplify", json={
            "message_id": branch1_id, "step_index": 1, "part_index": 9,
        })
        self.assertEqual(invalid_part.status_code, 400)

        # A model that ignores the heading rule still yields one easier step.
        with mock.patch.object(
            target, "_call_math_steps_simplify_model", return_value=("見出しなしの本文", None)
        ):
            fallback = self.call(client, "POST", "/api/math_steps/simplify", json={
                "message_id": self.message_id, "step_index": 0,
            })
        self.assertEqual(fallback.status_code, 200, fallback.get_data(as_text=True))
        self.assertEqual(fallback.get_json()["steps"][0]["body"], "見出しなしの本文")

        restored = self.call(client, "POST", "/api/math_steps/progress", json={
            "message_id": branch1_id,
            "current": 1,
            "max_reached": 1,
            "remove_simplified": [1],
            "remove_expanded": [1],
        })
        self.assertEqual(restored.status_code, 200, restored.get_data(as_text=True))
        self.assertNotIn("1", restored.get_json()["math_steps_state"]["simplified"])
        self.assertNotIn("1", restored.get_json()["math_steps_state"]["expanded"])

    def test_simplify_allows_more_than_eight_substeps_and_supports_all_steps(self):
        client = self.client()
        self.assertEqual(target.MATH_STEPS_MAX_EXPANDED_PER_STEP, 24)
        self.assertEqual(target.MATH_STEPS_MAX_DISPLAY_STEPS, 120)

        # Repeatedly splitting sub-steps beyond 8 parts succeeds up to 24.
        many_parts = "\n\n".join(
            f"## ステップ {i} 小{i}\n本文{i}" for i in range(1, 5)
        )
        with mock.patch.object(
            target, "_call_math_steps_simplify_model", return_value=(many_parts, None)
        ):
            r1 = self.call(client, "POST", "/api/math_steps/simplify", json={
                "message_id": self.message_id, "step_index": 0,
            })
            self.assertEqual(r1.status_code, 200)
            b1 = r1.get_json()["branch_message_id"]
            r2 = self.call(client, "POST", "/api/math_steps/simplify", json={
                "message_id": b1, "step_index": 0, "part_index": 0,
            })
            self.assertEqual(r2.status_code, 200)
            b2 = r2.get_json()["branch_message_id"]
            r3 = self.call(client, "POST", "/api/math_steps/simplify", json={
                "message_id": b2, "step_index": 0, "part_index": 0,
            })
            self.assertEqual(r3.status_code, 200)
            b3 = r3.get_json()["branch_message_id"]
            self.assertEqual(len(r3.get_json()["math_steps_state"]["expanded"]["0"]), 10)

        # all_steps=True preserves already-expanded step 0 and only simplifies unexpanded step 1.
        seen_prompts = []

        def fake_all_call(user, model_key, prompt, gemini_free_tier=False):
            seen_prompts.append(prompt)
            if "整理する" in prompt.split("分けるステップ:")[-1]:
                return (
                    "## ステップ 1 整理A\n詳しいA\n\n## ステップ 2 整理B\n詳しいB",
                    None,
                )
            return (
                "## ステップ 1 計算A\n詳しいC\n\n## ステップ 2 計算B\n詳しいD\n\n## ステップ 3 計算C\n詳しいE",
                None,
            )

        with mock.patch.object(
            target, "_call_math_steps_simplify_model", side_effect=fake_all_call
        ):
            all_resp = self.call(client, "POST", "/api/math_steps/simplify", json={
                "message_id": b3, "all_steps": True,
            })
        self.assertEqual(all_resp.status_code, 200, all_resp.get_data(as_text=True))
        self.assertEqual(len(seen_prompts), 1)
        self.assertIn("それまでのステップ（参考・書き直さない）:", seen_prompts[0])
        self.assertIn("### 説明済み:", seen_prompts[0])
        self.assertIn("本文1", seen_prompts[0])
        all_json = all_resp.get_json()
        b_all = all_json["branch_message_id"]
        self.assertNotEqual(b_all, b3)
        self.assertTrue(all_json["all_steps"])
        exp = all_json["math_steps_state"]["expanded"]
        self.assertEqual(len(exp["0"]), 10)
        self.assertEqual(len(exp["1"]), 3)

        # Calling all_steps again when all steps are already expanded does not re-call the model or create a duplicate branch.
        seen_prompts.clear()
        with mock.patch.object(
            target, "_call_math_steps_simplify_model", side_effect=fake_all_call
        ):
            repeat_resp = self.call(client, "POST", "/api/math_steps/simplify", json={
                "message_id": b_all, "all_steps": True,
            })
        self.assertEqual(repeat_resp.status_code, 200, repeat_resp.get_data(as_text=True))
        self.assertEqual(len(seen_prompts), 0)
        self.assertTrue(repeat_resp.get_json().get("already_expanded"))
        self.assertEqual(repeat_resp.get_json().get("branch_message_id"), b_all)

        # Fresh unexpanded message: all_steps=True runs a dedicated call per original step.
        with target.app.app_context():
            fresh = target.Message(
                thread_id=self.thread.id, role="assistant", model="gemini-3.6-flash",
                content="## ステップ 1 整理する\n本文1\n\n## ステップ 2 計算する\n本文2",
            )
            target.db.session.add(fresh)
            target.db.session.commit()
            fresh_id = fresh.id
        seen_prompts.clear()
        with mock.patch.object(
            target, "_call_math_steps_simplify_model", side_effect=fake_all_call
        ):
            fresh_resp = self.call(client, "POST", "/api/math_steps/simplify", json={
                "message_id": fresh_id, "all_steps": True,
            })
        self.assertEqual(fresh_resp.status_code, 200, fresh_resp.get_data(as_text=True))
        self.assertEqual(len(seen_prompts), 2)
        fresh_exp = fresh_resp.get_json()["math_steps_state"]["expanded"]
        self.assertEqual(len(fresh_exp["0"]), 2)
        self.assertEqual(len(fresh_exp["1"]), 3)

    def test_simplify_passes_preceding_steps_and_parent_question_as_context(self):
        client = self.client()
        with target.app.app_context():
            user_msg = target.Message(
                thread_id=self.thread.id,
                role="user",
                model="gemini-3.6-flash",
                is_encrypted=True,
                content=target.encrypt_val("極限 lim(x->2) (x^2+ax+b)/(x-2) = 6 を解いて"),
            )
            target.db.session.add(user_msg)
            target.db.session.flush()
            assistant_msg = target.Message(
                thread_id=self.thread.id,
                parent_id=user_msg.id,
                role="assistant",
                model="gemini-3.6-flash",
                is_encrypted=True,
                content=target.encrypt_val(
                    "## ステップ 1 条件を直す\nx=2を代入して b=-2a-4\n\n"
                    "## ステップ 2 分子を因数分解する\nx^2+ax-2a-4=(x-2)(x+a+2)\n\n"
                    "## ステップ 3 答えの確認\na=2, b=-8"
                ),
            )
            target.db.session.add(assistant_msg)
            target.db.session.commit()
            msg_id = assistant_msg.id

        captured = []

        def fake_call(user, model_key, prompt, gemini_free_tier=False):
            captured.append(prompt)
            return (
                "## ステップ 1 並び替える\n展開パートA\n\n"
                "## ステップ 2 くくる\n展開パートB",
                None,
            )

        with mock.patch.object(target, "_call_math_steps_simplify_model", side_effect=fake_call):
            resp = self.call(client, "POST", "/api/math_steps/simplify", json={
                "message_id": msg_id, "step_index": 1,
            })
        self.assertEqual(resp.status_code, 200, resp.get_data(as_text=True))
        self.assertEqual(len(captured), 1)
        prompt_text = captured[0]
        self.assertIn("元の質問（参考・書き直さない）:", prompt_text)
        self.assertIn("lim(x->2)", prompt_text)
        self.assertIn("それまでのステップ（参考・書き直さない）:", prompt_text)
        self.assertIn("学習者がすでに読み終えた説明です", prompt_text)
        self.assertIn("### 説明済み: 条件を直す", prompt_text)
        self.assertIn("b=-2a-4", prompt_text)
        self.assertNotIn("a=2, b=-8", prompt_text)
        self.assertNotIn("小ステップの再説明", prompt_text)
        target_section = prompt_text.split("分けるステップ:\n", 1)[1]
        self.assertIn("分子を因数分解する", target_section)
        self.assertNotIn("b=-2a-4", target_section)

        # Splitting the second sub-step on the newly created branch includes the first sub-step in prior context
        # and activates the substep anti-bloat prompt.
        branch_id = resp.get_json()["branch_message_id"]
        with mock.patch.object(target, "_call_math_steps_simplify_model", side_effect=fake_call):
            sub_resp = self.call(client, "POST", "/api/math_steps/simplify", json={
                "message_id": branch_id, "step_index": 1, "part_index": 1,
            })
        self.assertEqual(sub_resp.status_code, 200, sub_resp.get_data(as_text=True))
        sub_prompt = captured[1]
        self.assertIn("小ステップの再説明", sub_prompt)
        self.assertIn("展開パートA", sub_prompt.split("分けるステップ:\n", 1)[0])
        self.assertIn("展開パートB", sub_prompt.split("分けるステップ:\n", 1)[1])

    def test_simplify_dedupes_identical_parts_and_keeps_recent_prior_context(self):
        parts = target._parse_math_steps_simplify_parts(
            "## ステップ 1 同じ説明\n交点では f(x)=a です。\n\n"
            "## ステップ 2 同じ説明の繰り返し\n交点では   f(x)=a   です。\n\n"
            "## ステップ 3 次の話\n異なる3か所で交わります。",
            "フォールバック",
        )
        self.assertEqual(len(parts), 2)
        self.assertEqual(parts[0]["title"], "同じ説明")
        self.assertEqual(parts[1]["title"], "次の話")

        # When prior steps exceed the history budget, the immediately preceding step is preserved.
        long_steps = [
            {"index": 0, "title": "最初", "body": "古い説明 " + ("A" * 5000)},
            {"index": 1, "title": "直前", "body": "直前の重要な説明 " + ("B" * 4000)},
            {"index": 2, "title": "対象", "body": "これから説明するステップ"},
        ]
        with target.app.app_context():
            msg = target.db.session.get(target.Message, self.message_id)
            ctx, _ = target._build_math_steps_simplify_context(
                msg, long_steps, {"expanded": {}, "simplified": {}}, 2, None
            )
        self.assertIn("直前の重要な説明", ctx)

    def test_prompt_options_and_message_payload(self):
        record = target._build_prompt_options_record({"math_steps": True})
        self.assertIn('"math_steps":true', record)

        with target.app.app_context():
            message = target.db.session.get(target.Message, self.message_id)
            message.math_steps_state = json.dumps({"current": 1, "max_reached": 2, "simplified": {"0": "簡単"}})
            target.db.session.commit()
        payload = self.call(self.client(), "GET", f"/api/threads/{self.thread_public_id}")
        self.assertEqual(payload.status_code, 200)
        message_payload = next(row for row in payload.get_json()["messages"] if row["id"] == self.message_id)
        self.assertEqual(message_payload["math_steps_state"]["current"], 1)
        self.assertEqual(message_payload["math_steps_state"]["simplified"]["0"], "簡単")

    def test_mobile_preferences_math_steps(self):
        client = self.client()

        def fake_mobile_session():
            now = datetime.utcnow()
            target.g.mobile_session = SimpleNamespace(
                created_at=now, last_seen_at=now, ip_address=None, user_agent=None,
            )

        target.app.before_request_funcs.setdefault(None, []).insert(0, fake_mobile_session)
        self.addCleanup(
            target.app.before_request_funcs[None].remove, fake_mobile_session
        )
        with mock.patch.object(target, "MOBILE_ENDPOINT_METHODS", {}):
            got = client.get("/api/mobile/v1/preferences", base_url="https://localhost")
            self.assertEqual(got.status_code, 200, got.get_data(as_text=True))
            self.assertEqual(got.get_json()["math_steps_config"], target.MATH_STEPS_DEFAULTS)

            saved = client.put(
                "/api/mobile/v1/preferences", base_url="https://localhost",
                json={
                    "math_steps_enabled": True,
                    "default_math_steps": True,
                    "math_steps_config": {"level": "detailed", "diagrams": "off"},
                },
            )
        self.assertEqual(saved.status_code, 200, saved.get_data(as_text=True))
        payload = saved.get_json()
        self.assertTrue(payload["math_steps_enabled"])
        self.assertTrue(payload["default_math_steps"])
        self.assertEqual(payload["math_steps_config"]["level"], "detailed")
        self.assertEqual(payload["math_steps_config"]["diagrams"], "off")

    def test_browser_fast_bootstrap_returns_math_prompt(self):
        client = self.client()
        with mock.patch.object(
            target, "_get_browser_fast_mode_user_key", return_value=("fake-key", "gemini_common")
        ):
            resp = self.call(client, "POST", "/api/browser_fast_mode/bootstrap", json={
                "model": "gemini-3.6-flash", "math_steps": True,
            })
        self.assertEqual(resp.status_code, 200, resp.get_data(as_text=True))
        prompt = resp.get_json()["math_steps_system_prompt"]
        self.assertIn("## ステップ 1", prompt)
        self.assertIn("mathsvg", prompt)
        self.assertIn("消しゴム", prompt)
        self.assertIn("問題を最初から解き直さない", prompt)

    def test_prompt_forbids_putting_final_answer_at_the_beginning(self):
        prompt = target.build_math_steps_system_prompt(target.MATH_STEPS_DEFAULTS)
        for phrase in (
            "最初に答え・結論を挟まない（ネタバレ厳禁）",
            "まだ途中計算の数値・結論・最終答えは絶対に先出ししない",
            "最終答えは必ず最終ステップ（`### 答え`）で初めて明かす",
            "後のステップや最終答えを先に明かさない",
        ):
            self.assertIn(phrase, prompt)
        self.assertNotIn("- 質問に答えるときは、最初の1文で答えを言い切ってから説明する。", prompt)
        simplify_prompt = target.build_math_steps_simplify_prompt(target.MATH_STEPS_DEFAULTS)
        self.assertIn("最終答えを冒頭に先出し・先取りしたりしない", simplify_prompt)

    def test_prompt_covers_all_problems_proof_prose_and_problem_labels(self):
        prompt = target.build_math_steps_system_prompt(target.MATH_STEPS_DEFAULTS)
        for phrase in (
            "画像内に複数の問題があるとき（基礎問・例題・演習問題・練習・類題・複数の大問など）",
            "特定の1問（特に「演習問題」や「練習」など）だけを選んで他を省略してはならない",
            "画像内に写っているすべての問題",
            "複数問題では全ステップに問題ラベルを付ける",
            "【大問1（1）】",
            "見出し15文字以内の制限に含めない",
            "### ノートに書く証明",
            "式だけを並べて終わらせてはならない",
            "実際に答案・ノートへそのまま書いて通る文章",
            "証明の結びの文を必ず添える",
        ):
            self.assertIn(phrase, prompt)
        simplify_prompt = target.build_math_steps_simplify_prompt(target.MATH_STEPS_DEFAULTS)
        self.assertIn("`【大問1（1）】` などの問題ラベルがある場合は", simplify_prompt)
        self.assertIn("### ノートに書く証明", simplify_prompt)
        self.assertIn("論理のつなぎの言葉を必ず残す", simplify_prompt)

    def test_repair_diagram_mobile_auth_and_logging_schema(self):
        self.assertIn("math_steps_repair_diagram", target.MOBILE_ENDPOINT_METHODS)
        self.assertIn("POST", target.MOBILE_ENDPOINT_METHODS["math_steps_repair_diagram"])
        schema_path = Path(target.__file__).resolve().parent / "server" / "logging_schema.json"
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        self.assertIn("/api/math_steps/repair_diagram", schema["routes"])
        for event in (
            "math_steps.repair_diagram_start",
            "math_steps.repair_diagram_done",
            "math_steps.repair_diagram_error",
        ):
            self.assertIn(event, schema["events"])

    def test_simplify_single_step_ndjson_stream(self):
        client = self.client()
        chunks = [
            "## ステップ 1 やさしく整理\n",
            "### 説明\nまず、ゆっくり確認します。\n\n",
            "## ステップ 2 やさしく計算\n",
            "### ノートに書く式\n$$1 + 1 = 2$$\n",
        ]

        def fake_iter(user, model_key, prompt, gemini_free_tier=False, usage_box=None):
            call = target.ModelUsageCall(model_key, "gemini")
            call.finished = True
            if isinstance(usage_box, dict):
                usage_box["call"] = call
            for piece in chunks:
                yield piece

        with mock.patch.object(target, "_iter_math_steps_simplify_model", side_effect=fake_iter):
            resp = self.call(
                client,
                "POST",
                "/api/math_steps/simplify",
                json={"message_id": self.message_id, "step_index": 0, "stream": True},
            )
            raw_body = resp.get_data(as_text=True)
        self.assertEqual(resp.status_code, 200)
        self.assertIn("application/x-ndjson", resp.content_type)
        self.assertEqual(resp.headers.get("X-Accel-Buffering"), "no")
        events = [json.loads(line) for line in raw_body.splitlines() if line.strip()]
        types = [ev["type"] for ev in events]
        self.assertEqual(types[0], "start")
        self.assertIn("delta", types)
        self.assertEqual(types[-1], "done")
        joined_deltas = "".join(ev["content"] for ev in events if ev["type"] == "delta")
        self.assertEqual(joined_deltas, "".join(chunks))
        done_ev = events[-1]
        self.assertEqual(done_ev["status"], "ok")
        self.assertEqual(len(done_ev["steps"]), 2)
        self.assertEqual(done_ev["steps"][0]["title"], "やさしく整理")
        branch_id = done_ev["branch_message_id"]
        self.assertNotEqual(branch_id, self.message_id)
        self.assertEqual(done_ev["source_message_id"], self.message_id)
        self.assertEqual(done_ev["message"]["id"], branch_id)
        with target.app.app_context():
            orig = target.db.session.get(target.Message, self.message_id)
            self.assertEqual(target._read_math_steps_state(orig)["expanded"], {})
            branch_msg = target.db.session.get(target.Message, branch_id)
            self.assertEqual(branch_msg.parent_id, orig.parent_id)
            saved_state = target._read_math_steps_state(branch_msg)
            self.assertEqual(len(saved_state["expanded"]["0"]), 2)
            self.assertEqual(saved_state["simplify_source_id"], self.message_id)

    def test_simplify_all_steps_ndjson_stream(self):
        client = self.client()

        def fake_stream(user, model_key, prompt, gemini_free_tier=False, on_delta=None):
            text = "## ステップ 1 焦点整理\n### 説明\nていねいに解説します。"
            for piece in ("## ステップ 1 焦点整理\n", "### 説明\nていねいに解説します。"):
                if on_delta:
                    on_delta(piece)
            return text, target.ModelUsageCall(model_key, "gemini")

        def fake_call(user, model_key, prompt, gemini_free_tier=False):
            return "## ステップ 1 次の整理\n### 説明\n別のステップもやさしく。", target.ModelUsageCall(model_key, "gemini")

        with mock.patch.object(target, "_resolve_chat_model_auth", return_value={"provider": "gemini", "api_key": "k"}), \
             mock.patch.object(target, "_stream_math_steps_simplify_model", side_effect=fake_stream), \
             mock.patch.object(target, "_call_math_steps_simplify_model", side_effect=fake_call):
            resp = self.call(
                client,
                "POST",
                "/api/math_steps/simplify",
                json={"message_id": self.message_id, "all_steps": True, "stream": True, "focus_step_index": 0},
            )
            raw_body = resp.get_data(as_text=True)
        self.assertEqual(resp.status_code, 200)
        self.assertIn("application/x-ndjson", resp.content_type)
        events = [json.loads(line) for line in raw_body.splitlines() if line.strip()]
        types = [ev["type"] for ev in events]
        self.assertEqual(types[0], "start")
        self.assertIn("delta", types)
        self.assertIn("step_done", types)
        self.assertEqual(types[-1], "done")
        done_ev = events[-1]
        self.assertTrue(done_ev["all_steps"])
        self.assertIn("0", done_ev["math_steps_state"]["expanded"])
        self.assertIn("1", done_ev["math_steps_state"]["expanded"])
        branch_id = done_ev["branch_message_id"]
        self.assertNotEqual(branch_id, self.message_id)
        self.assertEqual(done_ev["source_message_id"], self.message_id)
        with target.app.app_context():
            orig = target.db.session.get(target.Message, self.message_id)
            self.assertEqual(target._read_math_steps_state(orig)["expanded"], {})
            branch_msg = target.db.session.get(target.Message, branch_id)
            saved_state = target._read_math_steps_state(branch_msg)
            self.assertIn("0", saved_state["expanded"])
            self.assertIn("1", saved_state["expanded"])
            self.assertEqual(saved_state["simplify_source_id"], self.message_id)

    def test_simplify_branch_delete_scope_preserves_siblings(self):
        client = self.client()
        with target.app.app_context():
            user_msg = target.Message(
                thread_id=self.thread.id, role="user", model="gemini-3.6-flash",
                content="二次方程式を解いて",
            )
            target.db.session.add(user_msg)
            target.db.session.flush()
            orig_ai = target.Message(
                thread_id=self.thread.id, parent_id=user_msg.id, role="assistant",
                model="gemini-3.6-flash",
                content="## ステップ 1 整理\n本文1\n\n## ステップ 2 解く\n本文2",
            )
            target.db.session.add(orig_ai)
            target.db.session.flush()
            orig_followup = target.Message(
                thread_id=self.thread.id, parent_id=orig_ai.id, role="user",
                model="gemini-3.6-flash", content="元のブランチでの続きの質問",
            )
            target.db.session.add(orig_followup)
            target.db.session.commit()
            user_id = user_msg.id
            orig_id = orig_ai.id
            orig_followup_id = orig_followup.id

        with mock.patch.object(
            target, "_call_math_steps_simplify_model",
            return_value=("## ステップ 1 やさしく\n### 説明\nていねいな本文", None),
        ):
            resp = self.call(client, "POST", "/api/math_steps/simplify", json={
                "message_id": orig_id, "step_index": 0,
            })
        self.assertEqual(resp.status_code, 200, resp.get_data(as_text=True))
        branch_id = resp.get_json()["branch_message_id"]

        with target.app.app_context():
            branch_msg = target.db.session.get(target.Message, branch_id)
            self.assertEqual(branch_msg.parent_id, user_id)
            branch_child = target.Message(
                thread_id=self.thread.id, parent_id=branch_id, role="user",
                model="gemini-3.6-flash", content="やさしいブランチ側の質問",
            )
            target.db.session.add(branch_child)
            target.db.session.commit()
            branch_child_id = branch_child.id

        del_resp = self.call(client, "DELETE", f"/api/messages/{branch_id}?scope=branch")
        self.assertEqual(del_resp.status_code, 200, del_resp.get_data(as_text=True))
        del_json = del_resp.get_json()
        self.assertEqual(del_json["scope"], "branch")
        self.assertEqual(set(del_json["deleted_ids"]), {branch_id, branch_child_id})
        with target.app.app_context():
            self.assertIsNone(target.db.session.get(target.Message, branch_id))
            self.assertIsNone(target.db.session.get(target.Message, branch_child_id))
            self.assertIsNotNone(target.db.session.get(target.Message, orig_id))
            self.assertIsNotNone(target.db.session.get(target.Message, orig_followup_id))

    def test_simplify_stream_error_event(self):
        client = self.client()

        def fake_iter_error(user, model_key, prompt, gemini_free_tier=False, usage_box=None):
            raise RuntimeError("boom")
            yield ""  # pragma: no cover

        with mock.patch.object(target, "_iter_math_steps_simplify_model", side_effect=fake_iter_error):
            resp = self.call(
                client,
                "POST",
                "/api/math_steps/simplify",
                json={"message_id": self.message_id, "step_index": 0, "stream": True},
            )
            raw_body = resp.get_data(as_text=True)
        self.assertEqual(resp.status_code, 200)
        events = [json.loads(line) for line in raw_body.splitlines() if line.strip()]
        self.assertEqual(events[-1]["type"], "error")
        self.assertEqual(events[-1]["error"], "simplify_failed")

    def test_why_mode_single_and_all_steps_and_invalid_mode(self):
        client = self.client()
        with mock.patch.object(target, "rate_limit", return_value=True):
            # Invalid mode returns 400.
            bad = self.call(client, "POST", "/api/math_steps/simplify", json={
                "message_id": self.message_id, "step_index": 0, "mode": "unknown",
            })
            self.assertEqual(bad.status_code, 400)
            self.assertEqual(bad.get_json()["error"], "invalid_mode")

            # Single-step why mode uses build_math_steps_why_prompt and preserves mode="why" on parts.
            seen_prompts = []

            def fake_why_call(user, model_key, prompt, gemini_free_tier=False):
                seen_prompts.append(prompt)
                return ("## ステップ 1 整理する\n### 説明\n両辺から3を引くのは、左辺をxだけにして解きやすくするためです。", None)

            with mock.patch.object(target, "_call_math_steps_simplify_model", side_effect=fake_why_call):
                resp = self.call(client, "POST", "/api/math_steps/simplify", json={
                    "message_id": self.message_id, "step_index": 0, "mode": "why",
                })
            self.assertEqual(resp.status_code, 200, resp.get_data(as_text=True))
            self.assertEqual(len(seen_prompts), 1)
            self.assertIn("[Math Steps / なぜか（理由の追加）]", seen_prompts[0])
            self.assertIn("理由を追加するステップ:", seen_prompts[0])
            payload = resp.get_json()
            self.assertEqual(payload["mode"], "why")
            self.assertEqual(payload["steps"][0]["mode"], "why")
            self.assertEqual(payload["math_steps_state"]["expanded"]["0"][0]["mode"], "why")

            # all_steps=True with mode="why" applies to both already-expanded and unexpanded steps.
            b1 = payload["branch_message_id"]
            seen_prompts.clear()

            def fake_why_all(user, model_key, prompt, gemini_free_tier=False):
                seen_prompts.append(prompt)
                return (f"## ステップ 1 理由補完\n### 説明\nさらに詳しい理由（呼び出し{len(seen_prompts)}）", None)

            with mock.patch.object(target, "_call_math_steps_simplify_model", side_effect=fake_why_all):
                all_resp = self.call(client, "POST", "/api/math_steps/simplify", json={
                    "message_id": b1, "all_steps": True, "mode": "why",
                })
            self.assertEqual(all_resp.status_code, 200, all_resp.get_data(as_text=True))
            self.assertEqual(len(seen_prompts), 2)
            self.assertTrue(all("[Math Steps / なぜか（理由の追加）]" in p for p in seen_prompts))
            all_json = all_resp.get_json()
            self.assertEqual(all_json["mode"], "why")
            exp = all_json["math_steps_state"]["expanded"]
            self.assertEqual(exp["0"][0]["mode"], "why")
            self.assertEqual(exp["1"][0]["mode"], "why")


if __name__ == "__main__":
    unittest.main()
