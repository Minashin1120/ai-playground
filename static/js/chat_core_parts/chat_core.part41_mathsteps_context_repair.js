
        // region: Math Steps active-step context bar, mathsvg repair, and body tap gestures
        const MATH_STEPS_REPAIR_DIAGRAM_ROUTE = '/api/math_steps/repair_diagram';
        let activeMathStepContext = null;
        const dismissedMathStepKeys = new Set();

        function mathStepContextKey(ctx) {
            if (!ctx) return '';
            return `${ctx.messageId || ''}:${ctx.stepIndex}`;
        }

        function syncMathStepContextBar() {
            const bar = typeof get === 'function' ? get('math-step-context-bar') : document.getElementById('math-step-context-bar');
            const textEl = typeof get === 'function' ? get('math-step-context-text') : document.getElementById('math-step-context-text');
            if (!bar) return;
            const enabled = !!(mathStepsUiState.master && mathStepsUiState.enabled);
            const ctx = activeMathStepContext;
            const visible = !!(enabled && ctx && ctx.body && !dismissedMathStepKeys.has(mathStepContextKey(ctx)));
            bar.classList.toggle('visible', visible);
            if (visible && textEl) {
                const label = `表示中: ステップ ${ctx.stepIndex + 1}/${ctx.totalSteps}${ctx.title ? ` ${ctx.title}` : ''}`;
                textEl.textContent = label;
            }
        }
        window.syncMathStepContextBar = syncMathStepContextBar;

        function setActiveMathStepFromRoot(root) {
            if (!root) return;
            const state = getMathStepsRootState(root);
            if (!state || !state.steps || !state.steps.length) return;
            const messageId = root.getAttribute('data-message-id') || '';
            if (state.showAll || state.streaming) {
                if (activeMathStepContext && activeMathStepContext.root === root) {
                    activeMathStepContext = null;
                    syncMathStepContextBar();
                }
                return;
            }
            const step = state.steps[state.current];
            if (!step) return;
            const rawBody = mathStepsStepMarkdown(state, state.current);
            const cleanBody = prepareMathStepsCopyText(rawBody);
            if (!cleanBody) return;
            activeMathStepContext = {
                root,
                messageId: messageId && /^\d+$/.test(String(messageId)) ? Number(messageId) : null,
                stepIndex: state.current,
                totalSteps: state.steps.length,
                title: String(step.title || '').trim(),
                body: cleanBody
            };
            syncMathStepContextBar();
        }
        window.setActiveMathStepFromRoot = setActiveMathStepFromRoot;

        function clearMathStepContext() {
            if (activeMathStepContext) {
                dismissedMathStepKeys.add(mathStepContextKey(activeMathStepContext));
            }
            syncMathStepContextBar();
        }
        window.clearMathStepContext = clearMathStepContext;

        function collectMathStepsCurrentStepContext() {
            if (!mathStepsUiState.master || !mathStepsUiState.enabled) return null;
            const ctx = activeMathStepContext;
            if (!ctx || !ctx.body) return null;
            if (dismissedMathStepKeys.has(mathStepContextKey(ctx))) return null;
            return {
                message_id: ctx.messageId,
                step_index: ctx.stepIndex,
                total_steps: ctx.totalSteps,
                title: ctx.title,
                body: ctx.body
            };
        }
        window.collectMathStepsCurrentStepContext = collectMathStepsCurrentStepContext;

        function closeAllMathSvgRepairBars(exceptEl = null) {
            document.querySelectorAll('.mathsvg-render.is-repair-open').forEach((el) => {
                if (el !== exceptEl) el.classList.remove('is-repair-open');
            });
        }

        function ensureMathSvgRepairBar(svgEl) {
            if (!svgEl) return null;
            let bar = svgEl.querySelector('.mathsvg-repair-bar');
            if (!bar) {
                bar = document.createElement('div');
                bar.className = 'mathsvg-repair-bar';
                bar.innerHTML = '<button type="button" class="mathsvg-repair-btn" data-math-steps-action="repair-diagram" title="ほかの本文を変えず、この図だけを修正します">'
                    + '<i class="fas fa-wrench" aria-hidden="true"></i><span>この図を修正</span></button>';
                svgEl.appendChild(bar);
            }
            return bar;
        }

        function requestMathStepsRepairDiagram(root, svgEl, button) {
            const state = getMathStepsRootState(root);
            const target = mathStepsRootTargets(root);
            if (!state || !target) return;
            if (!target.message_id) {
                showToast('回答が保存された後に図を修正できます', 'info', false);
                return;
            }
            if (state.streaming) {
                showToast('回答の生成が終わってから図を修正できます', 'info', false);
                return;
            }
            const allItem = svgEl.closest('.math-steps-all-item[data-step-index]');
            const displayIdx = allItem
                ? clampMathStepsIndex(allItem.getAttribute('data-step-index'), state.steps.length - 1)
                : state.current;
            const step = state.steps[displayIdx];
            if (!step) return;
            const scopeEl = allItem || root.querySelector('.math-steps-body') || root;
            const svgs = Array.from(scopeEl.querySelectorAll('.mathsvg-render'));
            const diagramIndex = Math.max(0, svgs.indexOf(svgEl));
            if (button) {
                button.dataset.busy = '1';
                button.disabled = true;
                button.innerHTML = '<i class="fas fa-circle-notch fa-spin" aria-hidden="true"></i><span>図を修正しています…</span>';
            }
            mathStepsStatus(root, 'この図だけを修正しています…');
            apiFetch(MATH_STEPS_REPAIR_DIAGRAM_ROUTE, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    message_id: target.message_id,
                    step_index: step.sourceIndex,
                    part_index: (step.partIndex !== null && step.partIndex !== undefined) ? step.partIndex : null,
                    diagram_index: diagramIndex
                })
            }).then(async (res) => {
                const data = await res.json().catch(() => ({}));
                if (!res.ok || !data || data.status !== 'ok' || !data.updated_body) {
                    throw new Error((data && data.error) ? '図を修正できませんでした' : '図を修正できませんでした');
                }
                const key = String(step.sourceIndex);
                if (data.target === 'expanded' && data.math_steps_state && data.math_steps_state.expanded) {
                    state.expanded = Object.assign({}, state.expanded, normalizeMathStepsExpanded(data.math_steps_state.expanded));
                    state.steps = buildMathStepsDisplaySteps(state.originalSteps, state.expanded);
                } else if (data.target === 'simplified') {
                    state.simplified = Object.assign({}, state.simplified, { [key]: data.updated_body });
                } else {
                    const orig = state.originalSteps.find((s) => s.index === step.sourceIndex);
                    if (orig) orig.body = data.updated_body;
                    state.steps = buildMathStepsDisplaySteps(state.originalSteps, state.expanded);
                    // Also keep the in-memory raw message text in sync for copy / re-render.
                    const rebuilt = state.originalSteps.map((s) => `## ステップ ${s.number || (s.index + 1)}${s.title ? ` ${s.title}` : ''}\n${s.body}`).join('\n\n');
                    mathStepsTextByRoot.set(root, rebuilt);
                    if (typeof messageStore === 'object' && messageStore && target.message_id) {
                        messageStore[target.message_id] = rebuilt;
                        messageStore[String(target.message_id)] = rebuilt;
                    }
                    if (typeof allMessages !== 'undefined' && Array.isArray(allMessages) && target.message_id) {
                        const msg = allMessages.find((m) => m && String(m.id) === String(target.message_id));
                        if (msg) msg.content = rebuilt;
                    }
                }
                closeAllMathSvgRepairBars();
                mathStepsStatus(root, '図を修正しました');
                showToast('図を修正しました', 'success', false);
                paintMathStepsRoot(root, { direction: 'fade' });
            }).catch((error) => {
                mathStepsStatus(root, '');
                showToast(error && error.message ? error.message : '図を修正できませんでした', 'error', true);
                if (button) {
                    delete button.dataset.busy;
                    button.disabled = false;
                    button.innerHTML = '<i class="fas fa-wrench" aria-hidden="true"></i><span>この図を修正</span>';
                }
            });
        }
        window.requestMathStepsRepairDiagram = requestMathStepsRepairDiagram;

        function initMathStepsContextAndRepair() {
            document.addEventListener('click', (event) => {
                try {
                    const target = event && event.target;
                    if (!target || !target.closest) return;
                    if (target.closest('.mathsvg-repair-bar')) return;
                    const svgEl = target.closest('.math-steps .mathsvg-render');
                    if (svgEl) {
                        ensureMathSvgRepairBar(svgEl);
                        const willOpen = !svgEl.classList.contains('is-repair-open');
                        closeAllMathSvgRepairBars(willOpen ? svgEl : null);
                        svgEl.classList.toggle('is-repair-open', willOpen);
                    } else {
                        closeAllMathSvgRepairBars();
                    }
                } catch (e) { console.error(e); }
            });
            const clearStepBtn = typeof get === 'function' ? get('clear-math-step-context-btn') : document.getElementById('clear-math-step-context-btn');
            if (clearStepBtn) {
                clearStepBtn.addEventListener('click', (event) => {
                    event.preventDefault();
                    clearMathStepContext();
                });
            }
            const jumpStepBtn = typeof get === 'function' ? get('math-step-context-jump') : document.getElementById('math-step-context-jump');
            if (jumpStepBtn) {
                jumpStepBtn.addEventListener('click', (event) => {
                    event.preventDefault();
                    if (activeMathStepContext && activeMathStepContext.root && typeof window.scrollMathStepsBubbleTop === 'function') {
                        try { window.scrollMathStepsBubbleTop(activeMathStepContext.root); } catch (e) {}
                    }
                });
            }
            // Double-tap on the step body triggers 「もっとやさしく」; triple-tap toggles 「すべて表示」.
            let bodyTapRoot = null;
            let bodyTapCount = 0;
            let bodyTapLastAt = 0;
            let bodyTapTimer = null;
            const BODY_TAP_WINDOW_MS = 350;
            const BODY_DOUBLE_WAIT_MS = 280;
            const clearBodyTap = () => {
                if (bodyTapTimer) {
                    clearTimeout(bodyTapTimer);
                    bodyTapTimer = null;
                }
                bodyTapCount = 0;
                bodyTapRoot = null;
            };
            document.addEventListener('click', (event) => {
                try {
                    const target = event && event.target;
                    if (!target || !target.closest) return;
                    if (target.closest('button, a, summary, input, textarea, select, [data-math-steps-action]')) {
                        clearBodyTap();
                        return;
                    }
                    const body = target.closest('.math-steps-body');
                    const root = body ? body.closest('.math-steps') : null;
                    if (!body || !root) {
                        clearBodyTap();
                        return;
                    }
                    try {
                        const sel = window.getSelection ? window.getSelection() : null;
                        if (sel && String(sel.toString() || '').trim()) {
                            clearBodyTap();
                            return;
                        }
                    } catch (e) {}
                    const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
                    if (bodyTapRoot === root && now - bodyTapLastAt <= BODY_TAP_WINDOW_MS) {
                        bodyTapCount += 1;
                    } else {
                        clearBodyTap();
                        bodyTapRoot = root;
                        bodyTapCount = 1;
                    }
                    bodyTapLastAt = now;
                    if (bodyTapTimer) {
                        clearTimeout(bodyTapTimer);
                        bodyTapTimer = null;
                    }
                    if (bodyTapCount === 2) {
                        const targetRoot = root;
                        bodyTapTimer = setTimeout(() => {
                            bodyTapTimer = null;
                            bodyTapCount = 0;
                            bodyTapRoot = null;
                            const state = getMathStepsRootState(targetRoot);
                            if (!state || state.showAll || state.streaming) return;
                            const btn = targetRoot.querySelector('.math-steps-simplify');
                            if (!btn || btn.disabled || btn.dataset.busy === '1') return;
                            requestMathStepsSimplify(targetRoot, btn);
                        }, BODY_DOUBLE_WAIT_MS);
                    } else if (bodyTapCount >= 3) {
                        const targetRoot = root;
                        clearBodyTap();
                        const state = getMathStepsRootState(targetRoot);
                        if (!state || state.steps.length <= 1) return;
                        const wasShowAll = !!state.showAll;
                        state.showAll = !state.showAll;
                        const focusIdx = state.current;
                        mathStepsStatus(targetRoot, state.showAll ? '全ステップを表示しています' : `ステップ ${state.current + 1} を表示しています`);
                        paintMathStepsRoot(targetRoot, { direction: 'fade' });
                        if (!wasShowAll && state.showAll && typeof window.scrollMathStepsAllItem === 'function') {
                            window.requestAnimationFrame(() => {
                                window.requestAnimationFrame(() => {
                                    try { window.scrollMathStepsAllItem(targetRoot, focusIdx); } catch (e) {}
                                });
                            });
                        }
                    }
                } catch (e) { console.error(e); }
            });
        }
        window.initMathStepsContextAndRepair = initMathStepsContextAndRepair;
        document.addEventListener('DOMContentLoaded', () => {
            try { initMathStepsContextAndRepair(); } catch (e) { console.error('math steps context/repair init failed', e); }
        }, { once: true });
        // endregion
