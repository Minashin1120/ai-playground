import json
import subprocess
from pathlib import Path

import app as app_module


APP_DIR = Path(__file__).resolve().parents[1]


def test_usage_ledger_last_input_tokens_prefers_latest_single_call():
    ledger = app_module.ModelUsageLedger()
    c1 = ledger.begin("deepseek-chat", "deepseek")
    c1.update_usage({"prompt_tokens": 50000, "completion_tokens": 300})
    c1.finished = True
    c2 = ledger.begin("deepseek-chat", "deepseek")
    c2.update_usage({"prompt_tokens": 62000, "completion_tokens": 800})
    c2.finished = True

    totals = ledger.token_totals()
    assert totals["input_tokens"] == 112000
    assert ledger.last_input_tokens() == 62000


def test_web_estimate_context_tokens_and_pagination_invariance():
    part05 = (
        APP_DIR / "static/js/chat_core_parts/chat_core.part05_updatependingskeletonstatus.js"
    ).read_text(encoding="utf-8")
    start = part05.index("function nonNegTokenInt(")
    end = part05.index("function syncTokenBarVisibility(")
    snippet = part05[start:end]

    script = f"""
    function costCacheUsage() {{ return null; }}
    {snippet}
    const olderTurn = [
        {{ id: 1, role: 'user', tokens_in: 5000 }},
        {{ id: 2, role: 'assistant', tokens: 20000, tokens_in: 15000, tokens_out: 5000, tokens_content: 4000, tokens_thought: 1000 }},
    ];
    const recentTurns = [
        {{ id: 3, role: 'user', tokens_in: 500 }},
        {{
            id: 4,
            role: 'assistant',
            tokens: 113000,
            tokens_in: 112000,
            tokens_out: 1000,
            tokens_content: 700,
            tokens_thought: 300,
            thought_data: JSON.stringify({{
                pricing_calls: [
                    {{ model: 'deepseek-chat', input_tokens: 50000, output_tokens: 200 }},
                    {{ model: 'deepseek-chat', input_tokens: 62000, output_tokens: 800 }},
                ]
            }})
        }},
        {{ id: 5, role: 'user', tokens_in: 400 }},
    ];
    const fullTotals = buildTokenTotals([...olderTurn, ...recentTurns]);
    const paginatedTotals = buildTokenTotals(recentTurns);
    const explicit = buildTokenTotals([
        {{
            id: 10,
            role: 'assistant',
            tokens_in: 150000,
            tokens_out: 1000,
            tokens_thought: 200,
            thought_data: JSON.stringify({{ context_input_tokens: 75000 }})
        }}
    ]);
    console.log(JSON.stringify({{
        fullContext: fullTotals.tokens_context,
        paginatedContext: paginatedTotals.tokens_context,
        fullTotal: fullTotals.tokens_total,
        paginatedTotal: paginatedTotals.tokens_total,
        explicitContext: explicit.tokens_context,
    }}));
    """
    proc = subprocess.run(
        ["node", "-e", script],
        check=True,
        capture_output=True,
        text=True,
    )
    data = json.loads(proc.stdout.strip())
    assert data["fullContext"] == 62000 + 700 + 400
    assert data["paginatedContext"] == data["fullContext"]
    assert data["fullTotal"] > data["paginatedTotal"]
    assert data["explicitContext"] == 75000 + 800
