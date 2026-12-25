"""Official cache partitions and hosted tools, using synthetic responses only."""
import json
import subprocess
import pytest
from tests.test_model_cost_estimates import SOURCE, answer, estimate
from tests.test_model_usage_ledger import usage_scope


def cost(model, **usage):
    row = dict(dict(model=model, input_tokens=100, output_tokens=1000, complete=True), **usage)
    return estimate([answer(model, None, None, thought_data=json.dumps({'pricing_calls': [row]}))])


def test_openai_cache_reads_and_two_write_lifetimes_replace_normal_input():
    result = cost('gpt-6.1-sol', input_tokens=12000, cache_read_tokens=4000, cache_write_tokens=7000,
                  cache_write_30m_tokens=3000, cache_write_12h_tokens=4000)
    assert result['low'] == pytest.approx((1000*2 + 4000*.1 + 3000*2*1.25 + 4000*2*2.5 + 1000*10)/1e6)
    assert result['unpriced'] == 0


def test_anthropic_cache_writes_are_not_counted_as_regular_input_too():
    result = cost('claude-sonnet-4-6', input_tokens=2000, cache_read_tokens=900, cache_write_tokens=1000,
                  cache_write_5m_tokens=600, cache_write_1h_tokens=400)
    assert result['low'] == pytest.approx((100*3 + 900*.3 + 600*3*1.25 + 400*3*2 + 1000*15)/1e6)


def test_long_context_is_decided_using_all_input_including_cache():
    result = cost('gpt-6.1-sol', input_tokens=300000, cache_read_tokens=290000)
    assert result['low'] == pytest.approx((10000*4 + 290000*.2 + 1000*15)/1e6)
    assert result['long'] == 1


@pytest.mark.parametrize('model,read_rate', [('gemini-3.1-pro-preview', .2), ('glm-5.3', .26), ('kimi-k3', .3)])
def test_other_provider_cached_input(model, read_rate):
    result = cost(model, cache_read_tokens=80)
    assert result['low'] > 0 and result['unpriced'] == 0


def test_token_detail_summary_splits_cache_read_and_ttl_writes():
    thought = json.dumps({'pricing_calls': [
        {'model': 'gpt-6.1-sol', 'cache_read_tokens': 4000, 'cache_write_tokens': 7000,
         'cache_write_30m_tokens': 3000, 'cache_write_12h_tokens': 4000},
        {'model': 'gpt-6.1-sol', 'cache_read_tokens': 1000, 'cache_write_tokens': 500},
    ]})
    script = ('const fetch = () => new Promise(() => {});\n' + SOURCE
              + '\nconsole.log(JSON.stringify(costCacheUsage(' + json.dumps(thought) + ')));')
    result = subprocess.run(['node', '-e', script], check=True, capture_output=True, text=True)
    summary = json.loads(result.stdout)
    assert summary == {'read': 5000, 'write': 7500, 'ttls': {'30m': 3000, '12h': 4000}}


def test_token_detail_summary_is_hidden_without_cache_fields():
    script = ('const fetch = () => new Promise(() => {});\n' + SOURCE
              + '\nconsole.log(JSON.stringify(costCacheUsage(' + json.dumps(json.dumps({'pricing_calls': [
                  {'model': 'gpt-6.1-sol', 'input_tokens': 100, 'output_tokens': 10, 'complete': True}]})) + ')));')
    result = subprocess.run(['node', '-e', script], check=True, capture_output=True, text=True)
    assert json.loads(result.stdout) is None


def test_unknown_write_lifetime_shows_a_range_and_partial_status():
    result = cost('gpt-6.1-sol', cache_write_tokens=100)
    assert result['high'] > result['low'] and result['unpriced'] == 1


def test_web_search_fee_is_separate_from_tokens_and_batch_discount():
    row = answer('gpt-6.1-sol', None, None, batch_job={'state':'JOB_STATE_SUCCEEDED'},
        thought_data=json.dumps({'pricing_calls':[{'model':'gpt-6.1-sol','input_tokens':100,'output_tokens':1000,'web_search_calls':2,'complete':True}]}))
    result = estimate([row])
    assert result['low'] == pytest.approx(.0102*.5 + .02)


def test_preview_search_and_fixed_mini_search_content_prices():
    assert cost('gpt-4o', web_search_calls=1, search_preview=True)['low'] == pytest.approx(.01025+.025)
    assert cost('gpt-4o-mini', web_search_calls=2)['low'] == pytest.approx(.000615+.02+16000*.15/1e6)


def test_gemini_grounding_counts_queries_for_new_models_and_prompts_for_25():
    a = cost('gemini-3.1-pro-preview', grounding_queries=3)
    b = cost('gemini-2.5-pro', grounding_queries=3)
    assert a['low'] == pytest.approx(.0122+.042)
    assert b['low'] == pytest.approx(.010125+.035)


def test_xai_reported_charge_includes_tools_and_cache_without_double_counting():
    result = cost('grok-4.7', cost_in_usd_ticks=400000000, web_search_calls=99, cache_read_tokens=100)
    assert result['low'] == pytest.approx(.04) and result['high'] == pytest.approx(.04)


def test_execution_runtime_and_explicit_cache_storage_are_marked_incomplete():
    assert cost('gpt-6.1-sol', code_execution_calls=2, container_sessions=1)['unpriced'] == 1
    assert cost('gemini-3.1-pro-preview', explicit_cache=True, cache_read_tokens=50)['unpriced'] == 1
    assert cost('claude-sonnet-4-6', code_execution_calls=1)['lowerBound']
    assert cost('claude-sonnet-4-6', code_execution_calls=1, code_execution_free=True)['unpriced'] == 0


def test_openai_container_runtime_is_a_range_from_the_five_minute_minimum():
    tokens = (100*.1 + 1000*.5)/1e6
    result = cost('gpt-6-luna', code_execution_calls=3, container_sessions=1)
    assert result['low'] == pytest.approx(tokens + .0075)
    assert result['high'] == pytest.approx(tokens + .03)
    assert result['unpriced'] == 1
    big = cost('gpt-6-luna', code_execution_calls=1, container_sessions=1, container_memory_gb=4)
    assert big['low'] == pytest.approx(tokens + .03) and big['high'] == pytest.approx(tokens + .12)
    shared = cost('gpt-6-luna', code_execution_calls=1, container_sessions=0)
    assert shared['low'] == pytest.approx(tokens) and shared['high'] == pytest.approx(tokens)


def test_observer_keeps_cache_partitions_but_no_search_text_or_tool_ids():
    scope = usage_scope(); ledger = scope['ModelUsageLedger'](); call = ledger.begin('gpt-6.1-sol', 'openai')
    event = {'item': {'id':'SECRET_TOOL_ID','type':'web_search_call','status':'completed','action':{'type':'search','query':'SECRET_QUERY'}}}
    call.observe(event); call.observe(event)
    call.observe({'item': {'id':'OPEN_PAGE','type':'web_search_call','status':'completed','action':{'type':'open_page'}}})
    call.observe({'usage':{'input_tokens':12000,'output_tokens':1000,'input_tokens_details':{'cached_tokens':4000,'cache_write_tokens':7000,'cache_write_tokens_details':{'ttl_30m_tokens':3000,'ttl_12h_tokens':4000}}}})
    row = call.snapshot()
    assert row['web_search_calls'] == 1 and row['cache_write_12h_tokens'] == 4000
    assert 'SECRET' not in json.dumps(row) and 'OPEN_PAGE' not in json.dumps(row)


def test_google_and_claude_normalization_and_mobile_sanitizing():
    scope = usage_scope()
    google = scope['ModelUsageCall']('gemini-3.1-pro-preview','google')
    evt = {'candidates':[{'groundingMetadata':{'webSearchQueries':['SECRET_QUERY','SECRET_QUERY','OTHER_QUERY']}}], 'usageMetadata':{'promptTokenCount':1000,'cachedContentTokenCount':900,'candidatesTokenCount':100}}
    google.observe(evt); google.observe(evt)
    assert google.snapshot()['grounding_queries'] == 2 and google.snapshot()['cache_read_tokens'] == 900
    claude = scope['ModelUsageCall']('claude-sonnet-4-6','anthropic')
    claude.observe({'usage':{'input_tokens':100,'cache_read_input_tokens':900,'cache_creation_input_tokens':1000,'cache_creation':{'ephemeral_5m_input_tokens':600,'ephemeral_1h_input_tokens':400},'output_tokens':1000,'server_tool_use':{'web_search_requests':2}}})
    clean = scope['_sanitize_pricing_calls']([claude.snapshot(), dict(google.snapshot(), prompt='SECRET_PROMPT')])
    assert clean[0]['input_tokens'] == 2000 and clean[0]['web_search_calls'] == 2
    assert 'SECRET' not in json.dumps(clean) and clean[1]['grounding_queries'] == 2


def test_xai_cost_ticks_preserve_values_above_32bit_in_sync():
    scope = usage_scope(); call = scope['ModelUsageCall']('grok-4.7','xai')
    call.update_usage({'prompt_tokens':100,'completion_tokens':1000,'cost_in_usd_ticks':4000000000})
    assert scope['_sanitize_pricing_calls']([call.snapshot()])[0]['cost_in_usd_ticks'] == 4000000000


def test_shared_container_within_one_generation_is_not_charged_twice():
    scope = usage_scope(); ledger = scope['ModelUsageLedger']()
    for index in range(2):
        call = ledger.begin('gpt-6.1-sol', 'openai')
        call.observe({'output':[{'id':f'code_{index}', 'type':'code_interpreter_call', 'status':'completed', 'container_id':'PRIVATE_CONTAINER'}], 'usage':{'input_tokens':100,'output_tokens':1000}})
        call.finished = True
    records = ledger.snapshot()
    assert [r['container_sessions'] for r in records] == [1, 0]
    result = estimate([answer('gpt-6.1-sol', None, None, thought_data=json.dumps({'pricing_calls':records}))])
    assert result['low'] == pytest.approx(.0102*2 + .0075)
    assert result['high'] == pytest.approx(.0102*2 + .03)
    assert 'PRIVATE_CONTAINER' not in json.dumps(records)


def test_modality_input_with_cache_write_does_not_double_count():
    # 10,000 input = 4,000 cached + 5,000 written (30m 1.25x) + 1,000 ordinary.
    # Even when text_input_tokens reports the full 10,000, ordinary text must clamp to 1,000.
    result = cost(
        'gpt-6.1-sol',
        input_tokens=10000,
        output_tokens=1000,
        text_input_tokens=10000,
        cache_read_tokens=4000,
        cache_write_tokens=5000,
        cache_write_30m_tokens=5000,
    )
    expected = (1000 * 2 + 4000 * 0.1 + 5000 * 2 * 1.25 + 1000 * 10) / 1e6
    assert result['low'] == pytest.approx(expected)
    assert result['high'] == pytest.approx(expected)
    assert result['unpriced'] == 0


def test_gemini_free_tier_is_billed_zero_for_eligible_models():
    row = answer(
        'gemini-3.8-flash', None, None,
        prompt_options={'gemini_free_tier': True},
        thought_data=json.dumps({'pricing_calls': [{
            'model': 'gemini-3.8-flash', 'input_tokens': 5000, 'output_tokens': 1000,
            'api_key_source': 'gemini_free', 'complete': True,
        }]}),
    )
    result = estimate([row])
    assert result['low'] == 0.0 and result['high'] == 0.0 and result['priced'] == 1 and result['unpriced'] == 0


def test_gemini_31_pro_flex_keeps_standard_cached_rate():
    row = answer(
        'gemini-3.1-pro-preview', None, None,
        prompt_options={'gemini_flex': True},
        thought_data=json.dumps({'pricing_calls': [{
            'model': 'gemini-3.1-pro-preview', 'input_tokens': 10000, 'output_tokens': 1000,
            'cache_read_tokens': 8000, 'complete': True,
        }]}),
    )
    result = estimate([row])
    # Ordinary 2000 * $2 * 0.5 + Output 1000 * $12 * 0.5 + Cached 8000 * $0.20 (NOT halved to $0.10)
    expected = (2000 * 2 * 0.5 + 1000 * 12 * 0.5 + 8000 * 0.2) / 1e6
    assert result['low'] == pytest.approx(expected)
    assert result['unpriced'] == 0


def test_gemini_4_cache_write_starts_on_2027_01_12():
    call_row = {
        'model': 'gemini-4-neon', 'input_tokens': 10000, 'output_tokens': 1000,
        'cache_write_tokens': 6000, 'cache_write_5m_tokens': 6000, 'complete': True,
    }
    after = estimate([answer('gemini-4-neon', None, None, created_at='2027-01-15T00:00:00Z',
                             thought_data=json.dumps({'pricing_calls': [call_row]}))])
    expected = (4000 * 3 + 6000 * 3 * 1.25 + 1000 * 15) / 1e6
    assert after['low'] == pytest.approx(expected)
    assert after['unpriced'] == 0


def test_gemini_explicit_cache_storage_call_is_priced():
    storage_row = {
        'model': 'gemini-3.8-flash', 'explicit_cache': True,
        'cache_storage_tokens': 100000, 'cache_storage_ttl_seconds': 3600, 'complete': True,
    }
    result = estimate([answer('gemini-3.8-flash', None, None, thought_data=json.dumps({'pricing_calls': [storage_row]}))])
    # 100,000 tokens * $0.50/1M/hour * 1 hour = $0.05
    assert result['low'] == pytest.approx(0.05)
    assert result['high'] == pytest.approx(0.05)
    assert result['unpriced'] == 0


def test_deepseek_peak_vs_off_peak_utc_windows():
    # Wednesday 2026-12-23T02:00:00Z -> Peak window (01:00-04:00 UTC) => [Off-Peak, 2x Peak] range
    peak_row = {'model': 'deepseek-v4.1-flash', 'input_tokens': 10000, 'output_tokens': 1000,
                'cache_read_tokens': 5000, 'created_at': '2026-12-23T02:00:00Z', 'complete': True}
    peak = estimate([answer('deepseek-v4.1-flash', None, None, created_at='2026-12-23T02:00:00Z',
                            thought_data=json.dumps({'pricing_calls': [peak_row]}))])
    base = (5000 * 0.15 + 5000 * 0.003 + 1000 * 0.6) / 1e6
    assert peak['low'] == pytest.approx(base)
    assert peak['high'] == pytest.approx(base * 2)

    # Sunday 2026-12-27T02:00:00Z -> Weekend is always Off-Peak (1x)
    weekend_row = dict(peak_row, created_at='2026-12-27T02:00:00Z')
    weekend = estimate([answer('deepseek-v4.1-flash', None, None, created_at='2026-12-27T02:00:00Z',
                               thought_data=json.dumps({'pricing_calls': [weekend_row]}))])
    assert weekend['low'] == pytest.approx(base)
    assert weekend['high'] == pytest.approx(base)


def test_usage_cost_summary_updates_total_dom_element_not_wrapper():
    from pathlib import Path
    part31 = (Path(__file__).resolve().parents[1] / 'static/js/chat_core_parts/chat_core.part31_estimateconversationcost.js').read_text(encoding='utf-8')
    assert 'el.total.textContent = costAmountText(cost)' in part31
    assert 'el.total.title = COST_ESTIMATE_NOTE' in part31


def test_xai_grpc_cached_prompt_text_tokens_extracted():
    scope = usage_scope()
    call = scope['ModelUsageCall']('grok-4.7', 'xai')
    call.update_usage({'prompt_tokens': 500, 'completion_tokens': 100, 'cached_prompt_text_tokens': 320})
    assert call.snapshot()['cache_read_tokens'] == 320
