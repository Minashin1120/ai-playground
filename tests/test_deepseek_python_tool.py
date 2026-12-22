import ast
import copy
import json
import os
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


from tests.app_source import read_app_source
os.environ.setdefault("FLASK_SECRET_KEY", "deepseek-python-tool-test-secret")
os.environ.setdefault("DATABASE_URL", "sqlite:////tmp/ai-chat-deepseek-python-tool-tests.db")
os.environ.setdefault("REDIS_URL", "redis://127.0.0.1:6399/15")
os.environ.setdefault("RUN_SCHEMA_MIGRATIONS", "0")
os.environ.setdefault("VERBOSE_DEBUG_LOGS", "0")

import app as target


APP_ROOT = Path(__file__).resolve().parents[1]


class DeepSeekPythonToolTests(unittest.TestCase):
    def test_merges_streamed_tool_call_name_and_argument_fragments(self):
        state = {}
        target.accumulate_deepseek_tool_call_deltas(
            state,
            [
                SimpleNamespace(
                    index=0,
                    id="call_python",
                    type="function",
                    function=SimpleNamespace(name="execute_", arguments='{"code":"print'),
                )
            ],
        )
        target.accumulate_deepseek_tool_call_deltas(
            state,
            [
                SimpleNamespace(
                    index=0,
                    id=None,
                    type=None,
                    function=SimpleNamespace(name="python", arguments='(6 * 7)"}'),
                )
            ],
        )

        self.assertEqual(state[0]["id"], "call_python")
        self.assertEqual(state[0]["name"], "execute_python")
        self.assertEqual(state[0]["arguments"], '{"code":"print(6 * 7)"}')

    def test_supports_parallel_dict_tool_call_fragments(self):
        state = {}
        target.accumulate_deepseek_tool_call_deltas(
            state,
            [
                {
                    "index": 1,
                    "id": "second",
                    "type": "function",
                    "function": {"name": "execute_python", "arguments": '{"code":"print(2)"}'},
                },
                {
                    "index": 0,
                    "id": "first",
                    "type": "function",
                    "function": {"name": "execute_python", "arguments": '{"code":"print(1)"}'},
                },
            ],
        )

        self.assertEqual(state[0]["id"], "first")
        self.assertEqual(state[1]["id"], "second")

    def test_python_sandbox_uses_interpreter_visible_inside_namespace(self):
        with patch("subprocess.run") as run:
            result = target.safe_execute_python("print(3 - 1)")

        self.assertEqual(result, "Success (No output)")
        command = run.call_args.args[0]
        self.assertIn("/usr/bin/python3", command)
        self.assertNotIn("/home/ai-chat-minashin1120/app/venv/bin/python3", command)
        self.assertIn("--nproc=256", command)
        self.assertNotIn("--nproc=64", command)
        self.assertIn("/opt/pydeps", command)
        self.assertIn("PYTHONPATH", command)

    def test_python_sandbox_can_import_pillow(self):
        result = target.safe_execute_python("from PIL import Image; print(Image.__name__)")
        self.assertEqual(result.strip(), "PIL.Image")

    def test_python_sandbox_does_not_inherit_service_environment(self):
        with patch.dict(os.environ, {"SANDBOX_LEAK_CHECK_SECRET": "must-not-leak"}), \
                patch("subprocess.run") as run:
            target.safe_execute_python("print(1)")

        command = run.call_args.args[0]
        self.assertIn("--clearenv", command)
        self.assertLess(command.index("--clearenv"), command.index("/usr/bin/python3"))
        env = run.call_args.kwargs.get("env")
        self.assertIsInstance(env, dict)
        self.assertNotIn("SANDBOX_LEAK_CHECK_SECRET", env)
        self.assertNotIn("FLASK_SECRET_KEY", env)
        self.assertNotIn("must-not-leak", " ".join(command))

    def test_python_sandbox_redacts_host_paths_from_execution_output(self):
        def emit_host_path_error(*args, **kwargs):
            kwargs["stdout"].write(
                b"bwrap: execvp /home/ai-chat-minashin1120/app/venv/bin/python3: No such file or directory\n"
            )

        with patch("subprocess.run", side_effect=emit_host_path_error):
            result = target.safe_execute_python("print(3 - 1)")

        self.assertIn("[host path redacted]", result)
        self.assertNotIn("/home/ai-chat-minashin1120", result)
        self.assertNotIn("venv/bin/python3", result)

    def test_execution_guidance_respects_notice_and_python_switches(self):
        source = (APP_ROOT / "server/background_stream_deepseek.py").read_text(encoding="utf-8")
        notice_start = source.index('        if options.get("enable_python") and _auto_notice_enabled("deepseek_python"):')
        notice_end = source.index('        # region: image inputs', notice_start)
        notice_snippet = textwrap.dedent(source[notice_start:notice_end])
        tools_start = source.index('        python_tools = []')
        tools_end = source.index('        if options.get("enable_file_creation"):', tools_start)
        tools_snippet = textwrap.dedent(source[tools_start:tools_end])
        for python_enabled in (False, True):
            for notice_enabled in (False, True):
                with self.subTest(python=python_enabled, notice=notice_enabled):
                    messages = []
                    read_notice = Mock(return_value="Custom Python instructions")
                    namespace = dict(
                        options={"enable_python": python_enabled},
                        messages=messages,
                        _auto_notice_enabled=lambda key: notice_enabled,
                        _auto_notice_text=read_notice,
                        _build_list_branch_images_tool_schema=target._build_list_branch_images_tool_schema,
                        _build_import_branch_images_tool_schema=target._build_import_branch_images_tool_schema,
                    )
                    exec(compile(notice_snippet, "deepseek-notice-setup-test", "exec"), namespace)
                    exec(compile(tools_snippet, "deepseek-tool-setup-test", "exec"), namespace)
                    self.assertEqual(bool(namespace["python_tools"]), python_enabled)
                    self.assertEqual(messages, [{"role": "system", "content": "Custom Python instructions"}]
                                     if python_enabled and notice_enabled else [])
                    if python_enabled and notice_enabled:
                        read_notice.assert_called_once_with("deepseek_python")
                    else:
                        read_notice.assert_not_called()

    def test_sandbox_returns_generated_images_and_skips_symlinks_and_inputs(self):
        image = target._encode_png(1, 1, 6, 8, [b"\xff\x00\x00\xff"])
        outputs = []

        def run(command, **kwargs):
            work = command[command.index("--bind") + 1]
            Path(work, "plot.png").write_bytes(image)
            Path(work, "input_1.png").write_bytes(image)
            Path(work, "link.png").symlink_to(Path(work, "plot.png"))
            kwargs["stdout"].write(b"done")

        with patch("subprocess.run", side_effect=run):
            result = target.safe_execute_python("pass", on_image=outputs.append)
        self.assertEqual(result, "done")
        self.assertEqual(outputs, [image])

    def test_python_request_calls_runtime_and_returns_real_result_to_model(self):
        self._assert_python_rounds(1)

    def test_tool_budget_leaves_one_request_to_write_the_final_answer(self):
        self._assert_python_rounds(20)

    def test_split_deepseek_dsml_stream_buffer_preserves_normal_angle_brackets(self):
        emit, buf, started = target.split_deepseek_dsml_stream_buffer("x < y and <div>ok</div>")
        self.assertEqual((emit, buf, started), ("x < y and <div>ok</div>", "", False))

        emit, buf, started = target.split_deepseek_dsml_stream_buffer("hello <｜｜")
        self.assertEqual((emit, buf, started), ("hello ", "<｜｜", False))

        emit, buf, started = target.split_deepseek_dsml_stream_buffer(buf + "DSML｜｜ calls>")
        self.assertEqual((emit, buf, started), ("", "", True))

    def test_dsml_stream_suppresses_raw_markup_and_emits_fallback_at_budget(self):
        events, requests, ctx = self._run_dsml_scenario(
            rounds_before_dsml=20,
            dsml_chunks=[
                "\n\n<｜｜DS",
                "ML｜｜ calls>\n<｜｜DSML｜｜ invoke name=\"execute_python\">\n",
                "<｜｜DSML｜｜ parameter name=\"code\" string=\"true\">print(123)</｜｜DSML｜｜ parameter>\n",
                "</｜｜DSML｜｜ invoke>\n</｜｜DSML｜｜ calls>",
            ],
        )
        content_text = "".join(payload for kind, payload in events if kind == "content")
        self.assertNotIn("DSML", content_text)
        self.assertNotIn("execute_python", content_text)
        self.assertIn("ツール実行回数の上限に達したため", content_text)
        self.assertEqual(requests[-1]["tool_choice"], "auto")
        self.assertNotIn("DSML", ctx[-1]["content"])

    def test_dsml_markup_before_budget_recovers_and_executes_python_tool(self):
        events, requests, ctx = self._run_dsml_scenario(
            rounds_before_dsml=0,
            dsml_chunks=[
                "Checking image...\n<｜｜DSML｜｜ calls>\n",
                "<｜｜DSML｜｜ invoke name=\"execute_python\">\n",
                "<｜｜DSML｜｜ parameter name=\"code\" string=\"true\">print(6 * 7)</｜｜DSML｜｜ parameter>\n",
                "</｜｜DSML｜｜ invoke>\n</｜｜DSML｜｜ calls>",
            ],
            follow_up_text="The recovered result is 42.",
        )
        content_text = "".join(payload for kind, payload in events if kind == "content")
        self.assertNotIn("DSML", content_text)
        self.assertIn("Checking image...", content_text)
        self.assertIn("The recovered result is 42.", content_text)
        self.assertEqual(len(requests), 2)
        self.assertEqual(requests[1]["messages"][-1]["role"], "tool")
        self.assertEqual(requests[1]["messages"][-1]["content"], "42\n")

    def _run_dsml_scenario(self, rounds_before_dsml, dsml_chunks, follow_up_text=None):
        source = (APP_ROOT / "server/background_stream_deepseek.py").read_text(encoding="utf-8")
        start = source.index('    log_force("Routing: DeepSeek V4 Branch (Chat Completions)")')
        end = source.index('    return (full_res, m, search_used,', start)
        branch = textwrap.dedent(source[start:end])
        module = ast.parse("def run_branch():\n    global thought_accumulated, final_openai_usage\n    full_res = ''\n" + textwrap.indent(branch, "    "))
        requests = []
        events = []
        ctx = []
        execute = Mock(return_value="42\n")

        def chunk(content=None, reasoning=None, calls=None):
            return SimpleNamespace(usage=None, choices=[SimpleNamespace(delta=SimpleNamespace(
                content=content, reasoning_content=reasoning, tool_calls=calls))])

        def create(**kwargs):
            requests.append(copy.deepcopy(kwargs))
            req_idx = len(requests)
            if req_idx <= rounds_before_dsml:
                return iter([chunk(reasoning="step"), chunk(calls=[SimpleNamespace(
                    index=0, id=f"call_{req_idx}", type="function", function=SimpleNamespace(
                        name="execute_python", arguments=json.dumps({"code": "print(6 * 7)"})))])])
            if req_idx == rounds_before_dsml + 1:
                return iter([chunk(content=c) for c in dsml_chunks])
            return iter([chunk(content=follow_up_text or "Done.")])

        namespace = dict(
            time=time,
            log_force=lambda *a: None, check_stop=lambda: False,
            o_client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))),
            options={"enable_python": True, "enable_thinking": True},
            model_key="deepseek-v4.1-flash", model_key_l="deepseek-v4.1-flash",
            msg=None, _prompt_context_record=target._prompt_context_record, safe_db_commit=lambda: None,
            history=[], quote_text="", message_text="Inspect image",
            loaded_files=[], req_reasoning_effort="high", user_id=7,
            _auto_notice_enabled=lambda key: True,
            _auto_notice_text=lambda key: target.AUTO_SYSTEM_PROMPT_NOTICE_DEFAULTS[key],
            _ensure_mcp_env=lambda: None, _deepseek_api_model_id=target._deepseek_api_model_id,
            _deepseek_reasoning_effort=lambda: "high", _mark_provider_request_started=lambda: None,
            _latency_mark_once=lambda *a: None, job_id="test", _refresh_pending_job=lambda: None,
            final_message_text="Inspect image",
            thought_accumulated="", full_res="", deepseek_tool_context=ctx,
            BACKGROUND_STREAM_EARLY_RETURN=object(),
            accumulate_deepseek_tool_call_deltas=target.accumulate_deepseek_tool_call_deltas,
            split_deepseek_dsml_stream_buffer=target.split_deepseek_dsml_stream_buffer,
            strip_deepseek_dsml_blocks=target.strip_deepseek_dsml_blocks,
            extract_deepseek_dsml_tool_calls=target.extract_deepseek_dsml_tool_calls,
            _DEEPSEEK_DSML_START_RE=target._DEEPSEEK_DSML_START_RE,
            safe_execute_python=execute, _markdown_fence_for_code=target._markdown_fence_for_code,
            _build_list_branch_images_tool_schema=target._build_list_branch_images_tool_schema,
            _build_import_branch_images_tool_schema=target._build_import_branch_images_tool_schema,
            _skills_tool_enabled=False,
            _project_files_tool_enabled=False,
            PROJECT_FILE_TOOL_NAME=getattr(target, "PROJECT_FILE_TOOL_NAME", "read_project_file"),
            build_project_file_tool_openai_chat=getattr(target, "build_project_file_tool_openai_chat", lambda: {}),
            _execute_project_file_tool=lambda *a, **kw: "",
            PROJECT_FILE_READ_DEFAULT_LIMIT=getattr(target, "PROJECT_FILE_READ_DEFAULT_LIMIT", 50),
            SKILL_TOOL_NAME=target.SKILL_TOOL_NAME,
            build_skill_tool_openai_chat=target.build_skill_tool_openai_chat,
            _execute_skill_tool=lambda name: "",
            _execute_list_branch_images=target._execute_list_branch_images,
            _execute_import_branch_images=target._execute_import_branch_images,
            _execute_openai_compat_builtin_tool=target._execute_openai_compat_builtin_tool,
            _guess_image_extension=target._guess_image_extension,
            json=json, pub=lambda *a: events.append(a),
        )
        exec(compile(module, "deepseek-dsml-test", "exec"), namespace)
        namespace["run_branch"]()
        return events, requests, ctx

    def _assert_python_rounds(self, rounds):
        # Run the production provider branch without a database, Redis, or API key.
        source = (APP_ROOT / "server/background_stream_deepseek.py").read_text(encoding="utf-8")
        start = source.index('    log_force("Routing: DeepSeek V4 Branch (Chat Completions)")')
        end = source.index('    return (full_res, m, search_used,', start)
        branch = textwrap.dedent(source[start:end])
        module = ast.parse("def run_branch():\n    global thought_accumulated, final_openai_usage\n    full_res = ''\n" + textwrap.indent(branch, "    "))
        requests = []
        events = []
        execute = Mock(return_value="42\n")

        def chunk(content=None, reasoning=None, calls=None):
            return SimpleNamespace(usage=None, choices=[SimpleNamespace(delta=SimpleNamespace(
                content=content, reasoning_content=reasoning, tool_calls=calls))])

        def create(**kwargs):
            requests.append(copy.deepcopy(kwargs))
            if len(requests) <= rounds:
                return iter([chunk(reasoning="I will calculate."), chunk(calls=[SimpleNamespace(
                    index=0, id="call_python", type="function", function=SimpleNamespace(
                        name="execute_python", arguments=json.dumps({"code": "print(6 * 7)"})))])])
            return iter([chunk(content="The result is 42.")])

        namespace = dict(
            time=time,
            log_force=lambda *a: None, check_stop=lambda: False,
            o_client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))),
            options={"enable_python": True, "enable_thinking": True},
            model_key="deepseek-v4.1-flash", model_key_l="deepseek-v4.1-flash",
            msg=None, _prompt_context_record=target._prompt_context_record, safe_db_commit=lambda: None,
            history=[], quote_text="", message_text="Run print(6 * 7) in Python.",
            loaded_files=[], req_reasoning_effort="high", user_id=7,
            _auto_notice_enabled=lambda key: True,
            _auto_notice_text=lambda key: target.AUTO_SYSTEM_PROMPT_NOTICE_DEFAULTS[key],
            _ensure_mcp_env=lambda: None, _deepseek_api_model_id=target._deepseek_api_model_id,
            _deepseek_reasoning_effort=lambda: "high", _mark_provider_request_started=lambda: None,
            _latency_mark_once=lambda *a: None, job_id="test", _refresh_pending_job=lambda: None,
            final_message_text="Calculate 6 * 7",
            thought_accumulated="", full_res="", deepseek_tool_context=[],
            BACKGROUND_STREAM_EARLY_RETURN=object(),
            accumulate_deepseek_tool_call_deltas=target.accumulate_deepseek_tool_call_deltas,
            split_deepseek_dsml_stream_buffer=target.split_deepseek_dsml_stream_buffer,
            strip_deepseek_dsml_blocks=target.strip_deepseek_dsml_blocks,
            extract_deepseek_dsml_tool_calls=target.extract_deepseek_dsml_tool_calls,
            _DEEPSEEK_DSML_START_RE=target._DEEPSEEK_DSML_START_RE,
            safe_execute_python=execute, _markdown_fence_for_code=target._markdown_fence_for_code,
            _build_list_branch_images_tool_schema=target._build_list_branch_images_tool_schema,
            _build_import_branch_images_tool_schema=target._build_import_branch_images_tool_schema,
            _skills_tool_enabled=False,
            _project_files_tool_enabled=False,
            PROJECT_FILE_TOOL_NAME=getattr(target, "PROJECT_FILE_TOOL_NAME", "read_project_file"),
            build_project_file_tool_openai_chat=getattr(target, "build_project_file_tool_openai_chat", lambda: {}),
            _execute_project_file_tool=lambda *a, **kw: "",
            PROJECT_FILE_READ_DEFAULT_LIMIT=getattr(target, "PROJECT_FILE_READ_DEFAULT_LIMIT", 50),
            SKILL_TOOL_NAME=target.SKILL_TOOL_NAME,
            build_skill_tool_openai_chat=target.build_skill_tool_openai_chat,
            _execute_skill_tool=lambda name: "",
            _execute_list_branch_images=target._execute_list_branch_images,
            _execute_import_branch_images=target._execute_import_branch_images,
            _execute_openai_compat_builtin_tool=target._execute_openai_compat_builtin_tool,
            _guess_image_extension=target._guess_image_extension,
            json=json, pub=lambda *a: events.append(a),
        )
        exec(compile(module, "deepseek-provider-test", "exec"), namespace)
        namespace["run_branch"]()
        self.assertFalse([event for event in events if event[0] == "error"], events)
        self.assertEqual(execute.call_count, rounds)
        self.assertEqual(execute.call_args.args, ("print(6 * 7)",))
        self.assertTrue(callable(execute.call_args.kwargs["on_image"]))
        self.assertEqual(execute.call_args.kwargs["input_images"], [])
        self.assertEqual(len(requests), rounds + 1)
        self.assertEqual(requests[-1]["tool_choice"], "auto")
        self.assertEqual(requests[0]["tools"][0]["function"]["name"], "execute_python")
        self.assertTrue(any("call execute_python" in m.get("content", "")
                            for m in requests[0]["messages"] if m["role"] == "system"))
        assistant, result = requests[1]["messages"][-2:]
        self.assertEqual(assistant["reasoning_content"], "I will calculate.")
        self.assertEqual(result, {"role": "tool", "tool_call_id": "call_python", "content": "42\n"})
        self.assertIn(("python", {"id": "call_python", "code": "print(6 * 7)", "output": "42\n"}), events)
        self.assertIn(("content", "The result is 42."), events)

    def test_deepseek_prefix_cache_stability_across_turns(self):
        source = (APP_ROOT / "server/background_stream_deepseek.py").read_text(encoding="utf-8")
        start = source.index('    log_force("Routing: DeepSeek V4 Branch (Chat Completions)")')
        end = source.index('    return (full_res, m, search_used,', start)
        branch = textwrap.dedent(source[start:end])
        module = ast.parse("def run_branch():\n    global thought_accumulated, final_openai_usage\n    full_res = ''\n" + textwrap.indent(branch, "    "))

        def chunk(content=None, reasoning=None, calls=None, usage=None):
            return SimpleNamespace(usage=usage, choices=[SimpleNamespace(delta=SimpleNamespace(
                content=content, reasoning_content=reasoning, tool_calls=calls))])

        def run_turn(history_items, user_msg, prompt_text):
            requests = []
            events = []
            ctx = []

            def create(**kwargs):
                requests.append(copy.deepcopy(kwargs))
                if len(requests) == 1:
                    return iter([chunk(reasoning="Think 1", calls=[SimpleNamespace(
                        index=0, id="call_1", type="function", function=SimpleNamespace(
                            name="execute_python", arguments=json.dumps({"code": "print(1)"})))])])
                return iter([chunk(
                    content="Done.",
                    usage={"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110,
                           "prompt_tokens_details": {"cached_tokens": 80}},
                )])

            namespace = dict(
                time=time,
                log_force=lambda *a: None, check_stop=lambda: False,
                o_client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))),
                options={"enable_python": True, "enable_thinking": True, "system_prompt": "Base system."},
                model_key="deepseek-v4.1-flash", model_key_l="deepseek-v4.1-flash",
                msg=user_msg, _prompt_context_record=target._prompt_context_record, safe_db_commit=lambda: None,
                history=history_items, quote_text="", message_text=prompt_text,
                loaded_files=[], req_reasoning_effort="high", user_id=7,
                _auto_notice_enabled=lambda key: True,
                _auto_notice_text=lambda key: target.AUTO_SYSTEM_PROMPT_NOTICE_DEFAULTS[key],
                _ensure_mcp_env=lambda: None, _deepseek_api_model_id=target._deepseek_api_model_id,
                _deepseek_reasoning_effort=lambda: "high", _mark_provider_request_started=lambda: None,
                _latency_mark_once=lambda *a: None, job_id="test", _refresh_pending_job=lambda: None,
                final_message_text=prompt_text,
                thought_accumulated="", full_res="", final_openai_usage=None, deepseek_tool_context=ctx,
                BACKGROUND_STREAM_EARLY_RETURN=object(),
                accumulate_deepseek_tool_call_deltas=target.accumulate_deepseek_tool_call_deltas,
                split_deepseek_dsml_stream_buffer=target.split_deepseek_dsml_stream_buffer,
                strip_deepseek_dsml_blocks=target.strip_deepseek_dsml_blocks,
                extract_deepseek_dsml_tool_calls=target.extract_deepseek_dsml_tool_calls,
                _DEEPSEEK_DSML_START_RE=target._DEEPSEEK_DSML_START_RE,
                safe_execute_python=lambda *a, **kw: "1\n", _markdown_fence_for_code=target._markdown_fence_for_code,
                _build_list_branch_images_tool_schema=target._build_list_branch_images_tool_schema,
                _build_import_branch_images_tool_schema=target._build_import_branch_images_tool_schema,
                _skills_tool_enabled=False,
                _project_files_tool_enabled=False,
                PROJECT_FILE_TOOL_NAME=getattr(target, "PROJECT_FILE_TOOL_NAME", "read_project_file"),
                build_project_file_tool_openai_chat=getattr(target, "build_project_file_tool_openai_chat", lambda: {}),
                _execute_project_file_tool=lambda *a, **kw: "",
                PROJECT_FILE_READ_DEFAULT_LIMIT=getattr(target, "PROJECT_FILE_READ_DEFAULT_LIMIT", 50),
                SKILL_TOOL_NAME=target.SKILL_TOOL_NAME,
                build_skill_tool_openai_chat=target.build_skill_tool_openai_chat,
                _execute_skill_tool=lambda name: "",
                _execute_list_branch_images=target._execute_list_branch_images,
                _execute_import_branch_images=target._execute_import_branch_images,
                _execute_openai_compat_builtin_tool=target._execute_openai_compat_builtin_tool,
                _guess_image_extension=target._guess_image_extension,
                json=json, pub=lambda *a: events.append(a),
            )
            exec(compile(module, "deepseek-cache-prefix-test", "exec"), namespace)
            namespace["run_branch"]()
            return requests, ctx, namespace.get("final_openai_usage")

        msg1 = SimpleNamespace(prompt_options="{}")
        reqs1, ctx1, usage1 = run_turn([], msg1, "First question")
        saved_reminder1 = json.loads(msg1.prompt_options)["deepseek_latest_reminder"]
        self.assertEqual([m["role"] for m in reqs1[0]["messages"]], ["system", "system", "latest_reminder", "user"])
        self.assertEqual(usage1["prompt_tokens_details"]["cached_tokens"], 80)

        history_for_turn2 = [
            {"role": "user", "content": "First question", "deepseek_latest_reminder": saved_reminder1},
            {"role": "assistant", "content": "Done.", "deepseek_tool_context": ctx1},
        ]
        msg2 = SimpleNamespace(prompt_options="{}")
        reqs2, _, _ = run_turn(history_for_turn2, msg2, "Second question")
        turn1_final_prefix = reqs1[-1]["messages"] + [ctx1[-1]]
        self.assertEqual(reqs2[0]["messages"][:len(turn1_final_prefix)], turn1_final_prefix)

    def test_deepseek_max_tool_rounds_handles_tool_calls_gracefully(self):
        source = (APP_ROOT / "server/background_stream_deepseek.py").read_text(encoding="utf-8")
        start = source.index('    log_force("Routing: DeepSeek V4 Branch (Chat Completions)")')
        end = source.index('    return (full_res, m, search_used,', start)
        branch = textwrap.dedent(source[start:end])
        module = ast.parse("def run_branch():\n    global thought_accumulated, final_openai_usage\n    full_res = ''\n" + textwrap.indent(branch, "    "))
        requests = []
        events = []
        ctx = []

        def chunk(content=None, reasoning=None, calls=None):
            return SimpleNamespace(usage=None, choices=[SimpleNamespace(delta=SimpleNamespace(
                content=content, reasoning_content=reasoning, tool_calls=calls))])

        def create(**kwargs):
            requests.append(copy.deepcopy(kwargs))
            return iter([chunk(reasoning="step", calls=[SimpleNamespace(
                index=0, id=f"call_{len(requests)}", type="function", function=SimpleNamespace(
                    name="execute_python", arguments=json.dumps({"code": "print(1)"})))])])

        namespace = dict(
            time=time,
            log_force=lambda *a: None, check_stop=lambda: False,
            o_client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))),
            options={"enable_python": True, "enable_thinking": True},
            model_key="deepseek-v4.1-flash", model_key_l="deepseek-v4.1-flash",
            msg=None, _prompt_context_record=target._prompt_context_record, safe_db_commit=lambda: None,
            history=[], quote_text="", message_text="Loop",
            loaded_files=[], req_reasoning_effort="high", user_id=7,
            _auto_notice_enabled=lambda key: True,
            _auto_notice_text=lambda key: target.AUTO_SYSTEM_PROMPT_NOTICE_DEFAULTS[key],
            _ensure_mcp_env=lambda: None, _deepseek_api_model_id=target._deepseek_api_model_id,
            _deepseek_reasoning_effort=lambda: "high", _mark_provider_request_started=lambda: None,
            _latency_mark_once=lambda *a: None, job_id="test", _refresh_pending_job=lambda: None,
            final_message_text="Loop",
            thought_accumulated="", full_res="", deepseek_tool_context=ctx,
            BACKGROUND_STREAM_EARLY_RETURN=object(),
            accumulate_deepseek_tool_call_deltas=target.accumulate_deepseek_tool_call_deltas,
            split_deepseek_dsml_stream_buffer=target.split_deepseek_dsml_stream_buffer,
            strip_deepseek_dsml_blocks=target.strip_deepseek_dsml_blocks,
            extract_deepseek_dsml_tool_calls=target.extract_deepseek_dsml_tool_calls,
            _DEEPSEEK_DSML_START_RE=target._DEEPSEEK_DSML_START_RE,
            safe_execute_python=lambda *a, **kw: "1\n", _markdown_fence_for_code=target._markdown_fence_for_code,
            _build_list_branch_images_tool_schema=target._build_list_branch_images_tool_schema,
            _build_import_branch_images_tool_schema=target._build_import_branch_images_tool_schema,
            _skills_tool_enabled=False,
            _project_files_tool_enabled=False,
            PROJECT_FILE_TOOL_NAME=getattr(target, "PROJECT_FILE_TOOL_NAME", "read_project_file"),
            build_project_file_tool_openai_chat=getattr(target, "build_project_file_tool_openai_chat", lambda: {}),
            _execute_project_file_tool=lambda *a, **kw: "",
            PROJECT_FILE_READ_DEFAULT_LIMIT=getattr(target, "PROJECT_FILE_READ_DEFAULT_LIMIT", 50),
            SKILL_TOOL_NAME=target.SKILL_TOOL_NAME,
            build_skill_tool_openai_chat=target.build_skill_tool_openai_chat,
            _execute_skill_tool=lambda name: "",
            _execute_list_branch_images=target._execute_list_branch_images,
            _execute_import_branch_images=target._execute_import_branch_images,
            _execute_openai_compat_builtin_tool=target._execute_openai_compat_builtin_tool,
            _guess_image_extension=target._guess_image_extension,
            json=json, pub=lambda *a: events.append(a),
        )
        exec(compile(module, "deepseek-max-rounds-fallback-test", "exec"), namespace)
        namespace["run_branch"]()
        self.assertFalse([event for event in events if event[0] == "error"], events)
        self.assertEqual(len(requests), 21)
        self.assertTrue(all(r["tool_choice"] == "auto" for r in requests))
        content_text = "".join(payload for kind, payload in events if kind == "content")
        self.assertIn("ツール実行回数の上限に達したため", content_text)

    def test_deepseek_ui_and_backend_enable_the_python_tool(self):
        js_assets = list((APP_ROOT / "static/js").glob("chat_core.v4.8.*.js"))
        self.assertEqual(len(js_assets), 1)
        js_source = js_assets[0].read_text(encoding="utf-8")
        app_source = read_app_source()
        deepseek_branch = app_source[
            app_source.index('log_force("Routing: DeepSeek V4 Branch (Chat Completions)")'):
            app_source.index('elif is_kimi:', app_source.index('log_force("Routing: DeepSeek V4 Branch (Chat Completions)")'))
        ]

        self.assertIn("if (isLlmModel())", js_source)
        self.assertNotIn("if (isLlmModel() && !isDeepSeek)", js_source)
        self.assertIn('"name": "execute_python"', deepseek_branch)
        self.assertIn('deepseek_kwargs["tools"] = python_tools', deepseek_branch)
        self.assertIn('assistant_tool_message["reasoning_content"] = round_reasoning', deepseek_branch)
        self.assertIn("safe_execute_python(code, on_image=publish_python_image, input_images=image_files)", deepseek_branch)
        self.assertIn("max_tool_rounds = 20", deepseek_branch)
        self.assertIn('"deepseek_tool_context"', app_source)


if __name__ == "__main__":
    unittest.main()
