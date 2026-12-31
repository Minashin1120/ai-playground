"""Offline regression tests for multi-provider prompt caching & usage attribution."""
import ast
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


def _load_prompt_cache_helpers():
    src = (ROOT / 'server/prompt_cache_helpers.py').read_text(encoding='utf-8')
    ns = {
        're': re,
        'json': json,
        'hashlib': hashlib,
        'time': time,
    }
    exec(compile(ast.parse(src), '<prompt_cache_helpers>', 'exec'), ns)
    return ns


def test_openai_never_auto_enables_when_prompt_cache_off():
    h = _load_prompt_cache_helpers()
    apply_fn = h['_apply_openai_prompt_cache_kwargs']

    # Pre-5.6 models: nothing added when OFF
    for model in ('gpt-4.1', 'gpt-5', 'gpt-5.1', 'gpt-5.2', 'gpt-5.4', 'gpt-5.5', 'gpt-4o'):
        kw = {}
        apply_fn(kw, model, {'enable_prompt_caching': False, 'prompt_cache_key': 'thread-1'}, is_grok=False)
        assert 'prompt_cache_key' not in kw
        assert 'prompt_cache_retention' not in kw
        assert 'prompt_cache_options' not in kw
        assert 'extra_body' not in kw

    # GPT-5.6+ / GPT-6.x: explicit mode with no breakpoints via extra_body disables unintended 1.25x automatic writes
    for model in ('gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-sol', 'gpt-6.1-terra', 'gpt-6.3-astra'):
        kw = {}
        apply_fn(kw, model, {'enable_prompt_caching': False, 'prompt_cache_key': 'thread-1'}, is_grok=False)
        assert 'prompt_cache_key' not in kw
        assert 'prompt_cache_retention' not in kw
        assert 'prompt_cache_options' not in kw
        assert kw['extra_body'] == {'prompt_cache_options': {'mode': 'explicit'}}


def test_openai_on_isolates_per_thread_and_sets_model_specific_ttl_or_retention():
    h = _load_prompt_cache_helpers()
    apply_fn = h['_apply_openai_prompt_cache_kwargs']

    # GPT-5.6+ / GPT-6.x always keep thread-scoped prompt_cache_key (never shared across threads)
    kw = {}
    apply_fn(kw, 'gpt-6.3-astra', {'enable_prompt_caching': True, 'prompt_cache_key': 'thread-abc', 'prompt_cache_ttl': '12h'})
    assert kw == {
        'prompt_cache_key': 'thread-abc',
        'extra_body': {'prompt_cache_options': {'mode': 'implicit', 'ttl': '12h'}},
    }

    kw_default = {}
    apply_fn(kw_default, 'gpt-5.6-sol', {'enable_prompt_caching': True, 'prompt_cache_key': 'thread-abc', 'prompt_cache_ttl': ''})
    assert kw_default == {
        'prompt_cache_key': 'thread-abc',
        'extra_body': {'prompt_cache_options': {'mode': 'implicit', 'ttl': '30m'}},
    }

    # GPT-5.5 / 5.5-pro: 24h only
    kw55 = {}
    apply_fn(kw55, 'gpt-5.5', {'enable_prompt_caching': True, 'prompt_cache_key': 'thread-55', 'prompt_cache_ttl': 'in_memory'})
    assert kw55 == {'prompt_cache_key': 'thread-55', 'prompt_cache_retention': '24h'}

    # GPT-5.4 / 5.2 / 5.1 / 5 / 4.1: support in_memory or 24h
    kw54_mem = {}
    apply_fn(kw54_mem, 'gpt-5.4', {'enable_prompt_caching': True, 'prompt_cache_key': 'thread-54', 'prompt_cache_ttl': 'in_memory'})
    assert kw54_mem == {'prompt_cache_key': 'thread-54', 'prompt_cache_retention': 'in_memory'}

    kw41_24 = {}
    apply_fn(kw41_24, 'gpt-4.1', {'enable_prompt_caching': True, 'prompt_cache_key': 'thread-41', 'prompt_cache_ttl': '24h'})
    assert kw41_24 == {'prompt_cache_key': 'thread-41', 'prompt_cache_retention': '24h'}

    # Non-extended-retention models (e.g. gpt-5.4-mini, gpt-4o): only prompt_cache_key
    kw_mini = {}
    apply_fn(kw_mini, 'gpt-5.4-mini', {'enable_prompt_caching': True, 'prompt_cache_key': 'thread-m', 'prompt_cache_ttl': '24h'})
    assert kw_mini == {'prompt_cache_key': 'thread-m'}


def test_grok_never_receives_openai_only_cache_params():
    h = _load_prompt_cache_helpers()
    apply_fn = h['_apply_openai_prompt_cache_kwargs']
    kw_on = {}
    apply_fn(kw_on, 'grok-4.7', {'enable_prompt_caching': True, 'prompt_cache_key': 'thread-g', 'prompt_cache_ttl': '12h'}, is_grok=True)
    assert kw_on == {'prompt_cache_key': 'thread-g'}
    kw_off = {}
    apply_fn(kw_off, 'grok-4.7', {'enable_prompt_caching': False, 'prompt_cache_key': 'thread-g'}, is_grok=True)
    assert kw_off == {}


def test_claude_and_kimi_ttl_helpers():
    h = _load_prompt_cache_helpers()
    assert h['_claude_prompt_cache_control']({'prompt_cache_ttl': '5m'}) == {'type': 'ephemeral'}
    assert h['_claude_prompt_cache_control']({'prompt_cache_ttl': '1h'}) == {'type': 'ephemeral', 'ttl': '1h'}
    assert h['_kimi_prompt_cache_options']({'prompt_cache_ttl': '5m'}) == {'mode': 'implicit', 'ttl': '5m'}
    assert h['_kimi_prompt_cache_options']({'prompt_cache_ttl': '1h'}) == {'mode': 'implicit', 'ttl': '1h'}


def test_dynamic_system_notices_append_after_stable_prefix():
    h = _load_prompt_cache_helpers()
    opts = {'system_prompt': 'Core user instructions'}
    h['_append_dynamic_system_notice'](opts, 'Python tool instructions', case_insensitive=True)
    h['_append_dynamic_system_notice'](opts, 'Available skills:\n- foo', dedup_substring='Available skills:')
    assert opts['system_prompt'].startswith('Core user instructions\n\nPython tool instructions')
    stable, dynamic = h['_split_system_prompt_layers'](opts, extra_dynamic='Web search guidance')
    assert stable == 'Core user instructions'
    assert 'Python tool instructions' in dynamic
    assert 'Available skills:' in dynamic
    assert dynamic.endswith('Web search guidance')


def test_gemini_explicit_cache_model_and_ttl_classification():
    h = _load_prompt_cache_helpers()
    assert h['_is_gemini_4_model']('gemini-4-neon')
    assert not h['_is_gemini_explicit_cache_model']('gemini-4-neon')
    assert h['_is_gemini_explicit_cache_model']('gemini-3.8-flash')
    assert h['_is_gemini_explicit_cache_model']('gemini-3.1-pro-preview')
    assert h['_is_gemini_explicit_cache_model']('gemini-2.5-pro')
    assert not h['_is_gemini_explicit_cache_model']('gemini-3.1-flash-image')
    assert not h['_is_gemini_explicit_cache_model']('gemini-3.8-flash-tts')
    assert h['_gemini_explicit_cache_ttl_seconds']('implicit') is None
    assert h['_gemini_explicit_cache_ttl_seconds']('5m') == 300
    assert h['_gemini_explicit_cache_ttl_seconds']('15m') == 900
    assert h['_gemini_explicit_cache_ttl_seconds']('1h') == 3600


def test_http_usage_hook_classifies_all_providers_correctly():
    src = (ROOT / 'server/model_usage_http.py').read_text(encoding='utf-8')
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_observe_usage_request')
    recorded = []

    class _Ledger:
        def begin(self, model, provider):
            recorded.append((model, provider))
            return SimpleNamespace(record={})

    ns = {
        '_MODEL_USAGE_CONTEXT': SimpleNamespace(get=lambda: _Ledger()),
        '_usage_model_from_request': lambda req: 'test-model',
        '_configure_pricing_request': lambda call, req: None,
        're': re,
    }
    exec(compile(ast.Module(body=[fn], type_ignores=[]), '<http>', 'exec'), ns)
    observe = ns['_observe_usage_request']

    for host, path, expected in [
        ('api.openai.com', '/v1/responses', 'openai'),
        ('api.anthropic.com', '/v1/messages', 'anthropic'),
        ('api.x.ai', '/v1/responses', 'xai'),
        ('api.deepseek.com', '/v1/chat/completions', 'deepseek'),
        ('api.z.ai', '/api/paas/v4/chat/completions', 'zai'),
        ('api.moonshot.ai', '/v1/chat/completions', 'kimi'),
        ('api.mistral.ai', '/v1/ocr', 'mistral'),
        ('generativelanguage.googleapis.com', '/v1beta/models/gemini-4-neon:streamGenerateContent', 'google'),
    ]:
        recorded.clear()
        req = SimpleNamespace(method='POST', url=SimpleNamespace(host=host, path=path), extensions={})
        observe(req)
        assert recorded == [('test-model', expected)], (host, recorded)


def test_web_model_modal_cache_pricing_formatter_covers_all_models():
    pricing = json.loads((ROOT / 'static/model_pricing.json').read_text(encoding='utf-8'))
    part11 = (ROOT / 'static/js/chat_core_parts/chat_core.part11_getmodelcapabilitysearchterms.js').read_text(encoding='utf-8')
    part30 = (ROOT / 'static/js/chat_core_parts/chat_core.part30_renderaccounts.js').read_text(encoding='utf-8')

    fn_rate = part30[part30.index('function costRate('):part30.index('function addRequestCost(')]
    fn_fmt = part11[part11.index('function formatCacheUsdPerMillion('):part11.index('function refreshModelModalCachePricing(')]

    script = f"""
{fn_rate}
{fn_fmt}
const pricing = {json.dumps(pricing)};
const checks = {{}};
for (const id of Object.keys(pricing.models)) {{
  const line = formatModelCachePricingLine({{ id, apiId: id }}, pricing);
  if (!line || !line.startsWith('Cache: ') || line.includes('undefined') || line.includes('NaN')) {{
    throw new Error('Bad cache pricing line for ' + id + ': ' + line);
  }}
  checks[id] = line;
}}
console.log(JSON.stringify({{
  total: Object.keys(checks).length,
  gpt63: checks['gpt-6.3-astra'],
  gpt54: checks['gpt-5.4'],
  gemini4: checks['gemini-4-neon'],
  gemini38: checks['gemini-3.8-flash'],
  claude: checks['claude-sonnet-4-6'],
  deepseek: checks['deepseek-v4.1-flash'],
  tts: checks['gpt-4o-mini-tts'],
}}));
"""
    proc = subprocess.run(['node', '-e', script], capture_output=True, text=True, check=True)
    out = json.loads(proc.stdout)
    assert out['total'] == len(pricing['models'])
    assert 'Read $0.4/1M' in out['gpt63'] and '30m $10.00' in out['gpt63'] and '12h $20.00' in out['gpt63']
    assert 'Read $0.25/1M' in out['gpt54'] and 'Write 無料' in out['gpt54']
    assert '2027-01-12〜' in out['gemini4'] and '5m $3.75' in out['gemini4']
    assert 'Storage $0.5/1M·h' in out['gemini38']
    assert '5m $3.75' in out['claude'] and '1h $6.00' in out['claude']
    assert 'Peak $0.006' in out['deepseek']
    assert out['tts'] == 'Cache: —'


def test_prompt_cache_config_normalization_and_serialization():
    h = _load_prompt_cache_helpers()
    norm = h['normalize_prompt_cache_config']
    dump = h['dump_prompt_cache_config']

    assert norm(None) == {'auto_enable_enabled': False, 'auto_enable_threshold': 10000}
    assert norm('invalid-json') == {'auto_enable_enabled': False, 'auto_enable_threshold': 10000}
    assert norm({'auto_enable_enabled': True, 'auto_enable_threshold': 25000}) == {
        'auto_enable_enabled': True,
        'auto_enable_threshold': 25000,
    }
    assert norm({'auto_enable_enabled': 'true', 'auto_enable_threshold': 0}) == {
        'auto_enable_enabled': True,
        'auto_enable_threshold': 1,
    }
    assert norm({'auto_enable_enabled': True, 'auto_enable_threshold': 99_999_999}) == {
        'auto_enable_enabled': True,
        'auto_enable_threshold': 10_000_000,
    }
    assert norm({'auto_enable_enabled': True, 'auto_enable_threshold': True}) == {
        'auto_enable_enabled': True,
        'auto_enable_threshold': 10000,
    }
    dumped = dump({'auto_enable_enabled': True, 'auto_enable_threshold': 32000})
    assert norm(dumped) == {'auto_enable_enabled': True, 'auto_enable_threshold': 32000}


def test_web_and_android_prompt_cache_gear_ui_and_auto_enable_logic():
    composer_html = (ROOT / 'templates/chat/composer_controls.html').read_text(encoding='utf-8')
    dialogs_html = (ROOT / 'templates/chat/overlay_dialogs.html').read_text(encoding='utf-8')
    part05 = (ROOT / 'static/js/chat_core_parts/chat_core.part05_updatependingskeletonstatus.js').read_text(encoding='utf-8')
    part44 = (ROOT / 'static/js/chat_core_parts/chat_core.part44_prompt_cache_settings.js').read_text(encoding='utf-8')

    assert 'id="prompt-cache-settings-btn"' in composer_html
    assert 'onclick="openPromptCacheModal()"' in composer_html
    assert 'id="prompt-cache-modal"' in dialogs_html
    assert 'id="prompt-cache-ttl"' in dialogs_html
    assert 'id="prompt-cache-cfg-auto-enable"' in dialogs_html
    assert 'id="prompt-cache-cfg-auto-threshold"' in dialogs_html
    assert "key: 'promptcache'" in part05 and 'openPromptCacheModal' in part05

    # Android parity checks
    chips_kt = (ROOT / 'android/app/src/main/java/com/minashin1120/aiplayground/ui/ComposerChips.kt').read_text(encoding='utf-8')
    minimal_kt = (ROOT / 'android/app/src/main/java/com/minashin1120/aiplayground/ui/MinimalOptions.kt').read_text(encoding='utf-8')
    composer_kt = (ROOT / 'android/app/src/main/java/com/minashin1120/aiplayground/ui/Composer.kt').read_text(encoding='utf-8')
    assert 'GearButton("PromptCache Settings", onPromptCacheSettings)' in chips_kt
    assert 'gear = onPromptCacheSettings' in minimal_kt
    assert 'PromptCacheSettingsDialog(' in composer_kt

    # Verify JS auto-enable behavior in Node
    script = f"""
const window = {{}};
const document = {{ readyState: 'complete', addEventListener: () => {{}} }};
const location = {{ pathname: '/' }};
const history = {{ pushState: () => {{}}, back: () => {{}} }};
const toasts = [];
let currentThreadId = 'thread-1';
const cacheChk = {{ checked: false, disabled: false }};
const elems = {{ 'enable-prompt-cache': cacheChk }};
const get = (id) => elems[id] || null;
const showToast = (msg) => toasts.push(msg);
const updatePromptCacheUi = () => {{}};
const refreshMinimalOptionItems = () => {{}};
{part44}

// Disabled by default
window.applyPromptCacheSettings({{ prompt_cache_config: {{ auto_enable_enabled: false, auto_enable_threshold: 10000 }} }});
window.onConversationTotalTokensUpdated(50000);
if (cacheChk.checked) throw new Error('Should not auto-enable when disabled');

// Enabling auto-enable on a chat that is already above threshold turns it ON immediately
window.applyPromptCacheSettings({{ prompt_cache_config: {{ auto_enable_enabled: true, auto_enable_threshold: 15000 }} }});
if (!cacheChk.checked) throw new Error('Should auto-enable immediately when already above threshold');
if (toasts.length !== 1) throw new Error('Expected 1 toast, got ' + toasts.length);

// Reset for a fresh chat below threshold
currentThreadId = 'thread-1b';
cacheChk.checked = false;
window.resetPromptCacheAutoStateForChat(false);
window.onConversationTotalTokensUpdated(14999);
if (cacheChk.checked) throw new Error('Should not auto-enable below threshold');

// Reaches threshold
window.onConversationTotalTokensUpdated(15000);
if (!cacheChk.checked) throw new Error('Should auto-enable at threshold');
if (toasts.length !== 2) throw new Error('Expected 2 toasts, got ' + toasts.length);

// Manual disable suppresses auto-enable for the same chat
cacheChk.checked = false;
window.markPromptCacheAutoSuppressed();
window.onConversationTotalTokensUpdated(30000);
if (cacheChk.checked) throw new Error('Should stay OFF after manual disable in same chat');

// Different chat is not suppressed
currentThreadId = 'thread-2';
window.resetPromptCacheAutoStateForChat(false);
window.onConversationTotalTokensUpdated(16000);
if (!cacheChk.checked) throw new Error('Should auto-enable in a different chat');

// Unsupported model (disabled checkbox) does not auto-enable
currentThreadId = 'thread-3';
cacheChk.checked = false;
cacheChk.disabled = true;
window.resetPromptCacheAutoStateForChat(false);
window.onConversationTotalTokensUpdated(50000);
if (cacheChk.checked) throw new Error('Should not auto-enable when model does not support PromptCache');
console.log('OK');
"""
    proc = subprocess.run(['node', '-e', script], capture_output=True, text=True, check=True)
    assert proc.stdout.strip() == 'OK'


def test_auxiliary_openai_and_gemini4_calls_opt_out_of_prompt_cache():
    """Math steps, coding repair, vision, and AI settings must not trigger implicit cache writes."""
    h = _load_prompt_cache_helpers()
    math_src = (ROOT / 'server/routes_math_steps.py').read_text(encoding='utf-8')
    coding_src = (ROOT / 'server/background_coding.py').read_text(encoding='utf-8')
    settings_ai_src = (ROOT / 'server/settings_ai.py').read_text(encoding='utf-8')
    routes_settings_ai_src = (ROOT / 'server/routes_settings_ai.py').read_text(encoding='utf-8')

    # Verify AST / wiring for all auxiliary paths
    assert math_src.count('_apply_openai_prompt_cache_kwargs(') >= 2
    assert math_src.count('_apply_gemini4_cache_opt_out(') >= 2
    assert '_apply_openai_prompt_cache_kwargs(' in coding_src
    assert '_apply_gemini4_cache_opt_out(' in coding_src
    assert '_is_openai_gpt56_or_later(' in settings_ai_src
    assert '_apply_gemini4_cache_opt_out(' in settings_ai_src
    assert '_is_openai_gpt56_or_later(' in routes_settings_ai_src
    assert '_apply_gemini4_cache_opt_out(' in routes_settings_ai_src

    # Execute actual math_steps OpenAI Responses helpers with mocked client
    tree = ast.parse(math_src)
    captured_calls = []

    class FakeResponses:
        def create(self, **kwargs):
            captured_calls.append(kwargs)
            if kwargs.get('stream'):
                return iter([
                    {'type': 'response.output_text.delta', 'delta': '## ステップ 1\nok'},
                    {'type': 'response.completed', 'response': SimpleNamespace(usage=None)},
                ])
            return SimpleNamespace(output_text='## ステップ 1\nok', usage=None)

    class FakeCall:
        def __init__(self, model, provider):
            self.record = {'model': model, 'provider': provider}
            self.finished = False

    ns = {
        're': re,
        'json': json,
        '_MATH_STEPS_SIMPLIFY_AUTH_TLS': SimpleNamespace(resolved=None),
        '_resolve_chat_model_auth': lambda user, model_key, gemini_free_tier=False: {
            'provider': 'openai', 'api_key': 'sk-test',
        },
        'ModelUsageCall': FakeCall,
        '_pricing_key_metadata_from_auth': lambda resolved: {},
        '_openai_compat_provider_base_url': lambda provider: None,
        '_get_openai_client': lambda api_key, base_url=None: SimpleNamespace(responses=FakeResponses()),
        '_apply_openai_prompt_cache_kwargs': h['_apply_openai_prompt_cache_kwargs'],
        '_apply_gemini4_cache_opt_out': h['_apply_gemini4_cache_opt_out'],
        '_math_steps_usage_observe': lambda call, usage: None,
        '_extract_openai_response_text': lambda resp: resp.output_text,
        'log_force': lambda msg: None,
    }
    wanted = {'_iter_math_steps_simplify_model', '_call_math_steps_simplify_model'}
    sub_mod = ast.Module(
        body=[node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in wanted],
        type_ignores=[],
    )
    exec(compile(sub_mod, '<routes_math_steps>', 'exec'), ns)

    # GPT-6 Luna (streaming & non-streaming) must send mode=explicit via extra_body without prompt_cache_key
    chunks = list(ns['_iter_math_steps_simplify_model'](None, 'gpt-6-luna', 'simplify prompt'))
    assert ''.join(chunks) == '## ステップ 1\nok'
    text, _ = ns['_call_math_steps_simplify_model'](None, 'gpt-6-luna', 'repair prompt')
    assert text == '## ステップ 1\nok'
    assert len(captured_calls) == 2
    import inspect
    import openai
    valid_params = set(inspect.signature(openai.OpenAI(api_key='sk-test').responses.create).parameters)
    for kw in captured_calls:
        assert kw['model'] == 'gpt-6-luna'
        assert 'prompt_cache_options' not in kw
        assert kw['extra_body'] == {'prompt_cache_options': {'mode': 'explicit'}}
        assert 'prompt_cache_key' not in kw
        assert set(kw.keys()).issubset(valid_params)

    # Legacy OpenAI model (gpt-4o) must not receive prompt_cache_options
    captured_calls.clear()
    ns['_call_math_steps_simplify_model'](None, 'gpt-4o', 'repair prompt')
    assert len(captured_calls) == 1
    assert 'prompt_cache_options' not in captured_calls[0]
    assert 'extra_body' not in captured_calls[0]


def test_openai_batch_flattens_extra_body():
    """OpenAI Batch JSONL body must flatten extra_body to top-level keys."""
    bg_src = (ROOT / 'server/background.py').read_text(encoding='utf-8')
    assert "extra_body = request_body.pop('extra_body', None)" in bg_src
    assert 'request_body.update(extra_body)' in bg_src

