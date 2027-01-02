
        // region: Math Steps active-step context bar, mathsvg repair, and body tap gestures
        const MATH_STEPS_REPAIR_DIAGRAM_ROUTE = '/api/math_steps/repair_diagram';
        let activeMathStepContext = null;
        let editingMathStepContext = null;
        let editingMathStepSuppressed = false;
        const dismissedMathStepKeys = new Set();

        function mathStepContextKey(ctx) {
            if (!ctx) return '';
            return `${ctx.messageId || ''}:${ctx.stepIndex}`;
        }

        function extractMathStepAttachment(mathStepsState) {
            try {
                let parsed = mathStepsState;
                if (typeof parsed === 'string') {
                    parsed = JSON.parse(parsed);
                }
                const attached = parsed && typeof parsed === 'object' ? parsed.attached_step : null;
                if (!attached || typeof attached !== 'object') return null;
                const stepIndex = Math.max(0, Number(attached.step_index) || 0);
                const totalSteps = Math.max(stepIndex + 1, Number(attached.total_steps) || 1);
                const rawMid = attached.message_id;
                const messageId = (rawMid !== null && rawMid !== undefined && /^\d+$/.test(String(rawMid)))
                    ? Number(rawMid)
                    : null;
                return {
                    messageId,
                    stepIndex,
                    totalSteps,
                    title: String(attached.title || '').trim(),
                };
            } catch (e) {
                return null;
            }
        }

        function resolveMathStepBodyFromMessage(messageId, stepIndex) {
            if (!messageId || !Array.isArray(allMessages)) return { body: '', title: '', totalSteps: 0 };
            try {
                const target = allMessages.find((m) => String(m.id) === String(messageId));
                if (!target || !target.content) return { body: '', title: '', totalSteps: 0 };
                const origSteps = parseMathSteps(target.content);
                if (!origSteps || !origSteps.length) return { body: '', title: '', totalSteps: 0 };
                const msState = normalizeMathStepsMessageState(target.math_steps_state);
                const displaySteps = buildMathStepsDisplaySteps(origSteps, msState.expanded);
                if (!displaySteps || !displaySteps.length || stepIndex < 0 || stepIndex >= displaySteps.length) {
                    return { body: '', title: '', totalSteps: displaySteps ? displaySteps.length : 0 };
                }
                const step = displaySteps[stepIndex];
                const renderState = { steps: displaySteps, simplified: msState.simplified, showOriginal: new Set() };
                const rawBody = mathStepsStepMarkdown(renderState, stepIndex);
                const cleanBody = prepareMathStepsCopyText(rawBody);
                return {
                    body: cleanBody || '',
                    title: String((step && step.title) || '').trim(),
                    totalSteps: displaySteps.length,
                };
            } catch (e) {
                return { body: '', title: '', totalSteps: 0 };
            }
        }

        function restoreMathStepContextForEdit(mathStepsState) {
            const attached = extractMathStepAttachment(mathStepsState);
            if (!attached) {
                editingMathStepContext = null;
                editingMathStepSuppressed = true;
                syncMathStepContextBar();
                return;
            }
            const resolved = resolveMathStepBodyFromMessage(attached.messageId, attached.stepIndex);
            const totalSteps = Math.max(attached.stepIndex + 1, attached.totalSteps, resolved.totalSteps || 1);
            editingMathStepContext = {
                root: null,
                messageId: attached.messageId,
                stepIndex: attached.stepIndex,
                totalSteps,
                title: attached.title || resolved.title || '',
                body: resolved.body || '',
            };
            editingMathStepSuppressed = false;
            syncMathStepContextBar();
        }
        window.restoreMathStepContextForEdit = restoreMathStepContextForEdit;

        function resetMathStepEditContext() {
            editingMathStepContext = null;
            editingMathStepSuppressed = false;
            syncMathStepContextBar();
        }
        window.resetMathStepEditContext = resetMathStepEditContext;

        function syncMathStepContextBar() {
            const bar = typeof get === 'function' ? get('math-step-context-bar') : document.getElementById('math-step-context-bar');
            const textEl = typeof get === 'function' ? get('math-step-context-text') : document.getElementById('math-step-context-text');
            if (!bar) return;
            const enabled = !!(mathStepsUiState.master && mathStepsUiState.enabled);
            let ctx = null;
            let visible = false;
            if (editingMathStepContext) {
                ctx = editingMathStepContext;
                visible = true;
            } else if (!editingMathStepSuppressed) {
                ctx = activeMathStepContext;
                visible = !!(enabled && ctx && ctx.body && !dismissedMathStepKeys.has(mathStepContextKey(ctx)));
            }
            bar.classList.toggle('visible', visible);
            if (visible && textEl && ctx) {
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
            if (editingMathStepContext) {
                editingMathStepContext = null;
                editingMathStepSuppressed = true;
            } else if (activeMathStepContext && !editingMathStepSuppressed) {
                dismissedMathStepKeys.add(mathStepContextKey(activeMathStepContext));
            }
            syncMathStepContextBar();
        }
        window.clearMathStepContext = clearMathStepContext;

        function collectMathStepsCurrentStepContext() {
            if (!mathStepsUiState.master || !mathStepsUiState.enabled) return null;
            if (editingMathStepContext) {
                if (!editingMathStepContext.body) return null;
                return {
                    message_id: editingMathStepContext.messageId,
                    step_index: editingMathStepContext.stepIndex,
                    total_steps: editingMathStepContext.totalSteps,
                    title: editingMathStepContext.title,
                    body: editingMathStepContext.body
                };
            }
            if (editingMathStepSuppressed) return null;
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
                    + '<i class="fas fa-screwdriver-wrench" aria-hidden="true"></i><span>この図を修正</span></button>';
                svgEl.appendChild(bar);
            }
            return bar;
        }

        function svgElementToDataUri(containerEl) {
            if (!containerEl) return '';
            const img = containerEl.querySelector('img');
            if (img && (img.currentSrc || img.src)) return img.currentSrc || img.src;
            const svgNode = containerEl.tagName && containerEl.tagName.toLowerCase() === 'svg'
                ? containerEl
                : containerEl.querySelector('svg');
            if (!svgNode) return '';
            try {
                let raw = new XMLSerializer().serializeToString(svgNode);
                raw = raw.replace(/<svg\b([^>]*)>/i, (tag, attrs) => {
                    let next = attrs;
                    if (!/\sxmlns\s*=/i.test(next)) next = ` xmlns="http://www.w3.org/2000/svg"${next}`;
                    if (/\bxlink:/i.test(raw) && !/\sxmlns:xlink\s*=/i.test(next)) next = ` xmlns:xlink="http://www.w3.org/1999/xlink"${next}`;
                    return `<svg${next}>`;
                });
                return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(raw)}`;
            } catch (e) {
                return '';
            }
        }

        function requestMathStepsRepairDiagram(root, svgEl, button, opts) {
            const onDone = opts && typeof opts.onDone === 'function' ? opts.onDone : null;
            const state = getMathStepsRootState(root);
            const target = mathStepsRootTargets(root);
            if (!state || !target) { if (onDone) onDone(false, ''); return; }
            if (!target.message_id) {
                showToast('回答が保存された後に図を修正できます', 'info', false);
                if (onDone) onDone(false, '');
                return;
            }
            if (state.streaming) {
                showToast('回答の生成が終わってから図を修正できます', 'info', false);
                if (onDone) onDone(false, '');
                return;
            }
            const allItem = svgEl ? svgEl.closest('.math-steps-all-item[data-step-index]') : null;
            const displayIdx = (opts && typeof opts.displayIdx === 'number')
                ? clampMathStepsIndex(opts.displayIdx, state.steps.length - 1)
                : (allItem
                    ? clampMathStepsIndex(allItem.getAttribute('data-step-index'), state.steps.length - 1)
                    : state.current);
            const isAllMode = Boolean((opts && opts.isAllMode) || allItem);
            const step = state.steps[displayIdx];
            if (!step) { if (onDone) onDone(false, ''); return; }
            const scopeEl = allItem || root.querySelector('.math-steps-body') || root;
            const svgs = Array.from(scopeEl.querySelectorAll('.mathsvg-render'));
            const diagramIndex = (opts && typeof opts.diagramIndex === 'number' && opts.diagramIndex >= 0)
                ? opts.diagramIndex
                : Math.max(0, svgs.indexOf(svgEl));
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
                let updatedUrl = '';
                try {
                    const nextScope = isAllMode
                        ? root.querySelector(`.math-steps-all-item[data-step-index="${displayIdx}"]`)
                        : (root.querySelector('.math-steps-body') || root);
                    const nextSvgs = nextScope ? Array.from(nextScope.querySelectorAll('.mathsvg-render')) : [];
                    const refreshed = nextSvgs[diagramIndex] || null;
                    if (refreshed) updatedUrl = svgElementToDataUri(refreshed);
                } catch (e) {}
                if (onDone) onDone(true, updatedUrl);
            }).catch((error) => {
                mathStepsStatus(root, '');
                showToast(error && error.message ? error.message : '図を修正できませんでした', 'error', true);
                if (button) {
                    delete button.dataset.busy;
                    button.disabled = false;
                    button.innerHTML = '<i class="fas fa-screwdriver-wrench" aria-hidden="true"></i><span>この図を修正</span>';
                }
                if (onDone) onDone(false, '');
            });
        }
        window.requestMathStepsRepairDiagram = requestMathStepsRepairDiagram;

        function initMathStepsContextAndRepair() {
            document.addEventListener('click', (event) => {
                try {
                    const target = event && event.target;
                    if (!target || !target.closest) return;
                    if (target.closest('.mathsvg-repair-bar')) return;
                    const mathSvgEl = target.closest('.math-steps .mathsvg-render');
                    if (mathSvgEl) {
                        const url = svgElementToDataUri(mathSvgEl);
                        if (url && typeof openViewerWithItems === 'function') {
                            event.preventDefault();
                            const root = mathSvgEl.closest('.math-steps');
                            const state = root ? getMathStepsRootState(root) : null;
                            const allItem = mathSvgEl.closest('.math-steps-all-item[data-step-index]');
                            const displayIdx = allItem && state
                                ? clampMathStepsIndex(allItem.getAttribute('data-step-index'), state.steps.length - 1)
                                : (state ? state.current : 0);
                            const scopeEl = allItem || (root && root.querySelector('.math-steps-body')) || root;
                            const svgs = scopeEl ? Array.from(scopeEl.querySelectorAll('.mathsvg-render')) : [];
                            const diagramIndex = Math.max(0, svgs.indexOf(mathSvgEl));
                            const isAllMode = Boolean(allItem);
                            openViewerWithItems([{
                                url,
                                filename: 'diagram.svg',
                                element: mathSvgEl.querySelector('img') || mathSvgEl,
                                isSvg: true,
                                onRepair: root ? (btn, done) => requestMathStepsRepairDiagram(root, mathSvgEl, btn, {
                                    onDone: done,
                                    displayIdx,
                                    diagramIndex,
                                    isAllMode,
                                }) : null,
                            }], 0);
                        }
                        return;
                    }
                    const svgBox = target.closest('.svg-render-box');
                    if (svgBox) {
                        const url = svgElementToDataUri(svgBox);
                        if (url && typeof openViewerWithItems === 'function') {
                            event.preventDefault();
                            openViewerWithItems([{
                                url,
                                filename: 'diagram.svg',
                                element: svgBox.querySelector('img') || svgBox,
                                isSvg: true,
                            }], 0);
                        }
                        return;
                    }
                    closeAllMathSvgRepairBars();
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
            // Double-tap on the step body triggers 「もっとやさしく」; triple-tap simplifies all steps.
            // Two-finger double-tap triggers 「なぜか」 (reason addition); two-finger triple-tap applies to all steps.
            let bodyTapRoot = null;
            let bodyTapCount = 0;
            let bodyTapLastAt = 0;
            let bodyTapTimer = null;
            let suppressClickTapUntil = 0;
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

            let twoFingerRoot = null;
            let twoFingerCount = 0;
            let twoFingerLastAt = 0;
            let twoFingerTimer = null;
            let activeTwoFinger = null;
            const TWO_FINGER_TAP_WINDOW_MS = 400;
            const TWO_FINGER_DOUBLE_WAIT_MS = 300;
            const TWO_FINGER_MAX_DURATION_MS = 380;
            const TWO_FINGER_MAX_MOVE_PX = 24;
            const clearTwoFingerTap = () => {
                if (twoFingerTimer) {
                    clearTimeout(twoFingerTimer);
                    twoFingerTimer = null;
                }
                twoFingerCount = 0;
                twoFingerRoot = null;
            };

            document.addEventListener('touchstart', (event) => {
                try {
                    const touches = event && event.touches ? event.touches : null;
                    if (!touches || touches.length === 0) return;
                    const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
                    if (touches.length === 1) {
                        const target = event.target;
                        if (!target || !target.closest) { activeTwoFinger = null; return; }
                        if (target.closest('button, a, summary, input, textarea, select, [data-math-steps-action], .math-steps-all-item')) {
                            activeTwoFinger = null;
                            clearTwoFingerTap();
                            return;
                        }
                        const body = target.closest('.math-steps-body');
                        const root = body ? body.closest('.math-steps') : null;
                        if (!body || !root) {
                            activeTwoFinger = null;
                            return;
                        }
                        const t0 = touches[0];
                        activeTwoFinger = {
                            root,
                            startedAt: now,
                            maxTouches: 1,
                            moved: false,
                            starts: { [t0.identifier]: { x: t0.clientX, y: t0.clientY } },
                            midX: t0.clientX,
                            midY: t0.clientY
                        };
                    } else if (touches.length === 2) {
                        const target = event.target;
                        const body = target && target.closest ? target.closest('.math-steps-body') : null;
                        const root = body ? body.closest('.math-steps') : (activeTwoFinger ? activeTwoFinger.root : null);
                        if (!root) { activeTwoFinger = null; return; }
                        if (target && target.closest && target.closest('button, a, summary, input, textarea, select, [data-math-steps-action], .math-steps-all-item')) {
                            activeTwoFinger = null;
                            clearTwoFingerTap();
                            return;
                        }
                        const t0 = touches[0];
                        const t1 = touches[1];
                        if (!activeTwoFinger || activeTwoFinger.root !== root) {
                            activeTwoFinger = {
                                root,
                                startedAt: now,
                                maxTouches: 2,
                                moved: false,
                                starts: {
                                    [t0.identifier]: { x: t0.clientX, y: t0.clientY },
                                    [t1.identifier]: { x: t1.clientX, y: t1.clientY }
                                },
                                midX: (t0.clientX + t1.clientX) / 2,
                                midY: (t0.clientY + t1.clientY) / 2
                            };
                        } else {
                            activeTwoFinger.maxTouches = Math.max(activeTwoFinger.maxTouches, 2);
                            if (!activeTwoFinger.starts[t0.identifier]) activeTwoFinger.starts[t0.identifier] = { x: t0.clientX, y: t0.clientY };
                            if (!activeTwoFinger.starts[t1.identifier]) activeTwoFinger.starts[t1.identifier] = { x: t1.clientX, y: t1.clientY };
                            activeTwoFinger.midX = (t0.clientX + t1.clientX) / 2;
                            activeTwoFinger.midY = (t0.clientY + t1.clientY) / 2;
                        }
                        clearBodyTap();
                        suppressClickTapUntil = now + 450;
                    } else if (touches.length >= 3) {
                        if (activeTwoFinger) activeTwoFinger.maxTouches = touches.length;
                        clearTwoFingerTap();
                    }
                } catch (e) { console.error(e); }
            }, { passive: true });

            document.addEventListener('touchmove', (event) => {
                if (!activeTwoFinger || activeTwoFinger.moved) return;
                const touches = event && event.touches ? event.touches : null;
                if (!touches) return;
                for (let i = 0; i < touches.length; i += 1) {
                    const t = touches[i];
                    const st = activeTwoFinger.starts[t.identifier];
                    if (st && Math.hypot(t.clientX - st.x, t.clientY - st.y) > TWO_FINGER_MAX_MOVE_PX) {
                        activeTwoFinger.moved = true;
                        break;
                    }
                }
            }, { passive: true });

            document.addEventListener('touchcancel', () => {
                activeTwoFinger = null;
            }, { passive: true });

            document.addEventListener('touchend', (event) => {
                try {
                    if (!activeTwoFinger) return;
                    const touches = event && event.touches ? event.touches : null;
                    if (touches && touches.length > 0) return;
                    const gesture = activeTwoFinger;
                    activeTwoFinger = null;
                    const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
                    if (gesture.maxTouches !== 2 || gesture.moved || (now - gesture.startedAt) > TWO_FINGER_MAX_DURATION_MS) {
                        return;
                    }
                    try {
                        const sel = window.getSelection ? window.getSelection() : null;
                        if (sel && String(sel.toString() || '').trim()) {
                            clearTwoFingerTap();
                            return;
                        }
                    } catch (e) {}
                    clearBodyTap();
                    suppressClickTapUntil = now + 450;
                    const root = gesture.root;
                    if (twoFingerRoot === root && now - twoFingerLastAt <= TWO_FINGER_TAP_WINDOW_MS) {
                        twoFingerCount += 1;
                    } else {
                        clearTwoFingerTap();
                        twoFingerRoot = root;
                        twoFingerCount = 1;
                    }
                    twoFingerLastAt = now;
                    if (twoFingerTimer) {
                        clearTimeout(twoFingerTimer);
                        twoFingerTimer = null;
                    }
                    if (twoFingerCount === 2) {
                        const targetRoot = root;
                        const tapX = gesture.midX;
                        const tapY = gesture.midY;
                        twoFingerTimer = setTimeout(() => {
                            twoFingerTimer = null;
                            twoFingerCount = 0;
                            twoFingerRoot = null;
                            const state = getMathStepsRootState(targetRoot);
                            if (!state || state.showAll || state.streaming) return;
                            const btn = targetRoot.querySelector('.math-steps-why');
                            if (!btn || btn.disabled || btn.dataset.busy === '1') return;
                            requestMathStepsSimplify(targetRoot, btn, { mode: 'why', fromTap: true, clientX: tapX, clientY: tapY });
                        }, TWO_FINGER_DOUBLE_WAIT_MS);
                    } else if (twoFingerCount >= 3) {
                        const targetRoot = root;
                        const tapX = gesture.midX;
                        const tapY = gesture.midY;
                        clearTwoFingerTap();
                        const state = getMathStepsRootState(targetRoot);
                        if (!state || state.streaming) return;
                        const btn = targetRoot.querySelector('.math-steps-why');
                        if (btn && (btn.disabled || btn.dataset.busy === '1')) return;
                        requestMathStepsSimplify(targetRoot, btn, { mode: 'why', allSteps: true, fromTap: true, clientX: tapX, clientY: tapY });
                    }
                } catch (e) { console.error(e); }
            }, { passive: true });

            document.addEventListener('click', (event) => {
                try {
                    const nowClick = typeof performance !== 'undefined' ? performance.now() : Date.now();
                    if (nowClick < suppressClickTapUntil) {
                        clearBodyTap();
                        return;
                    }
                    const target = event && event.target;
                    if (!target || !target.closest) return;
                    if (target.closest('button, a, summary, input, textarea, select, [data-math-steps-action], .math-steps-all-item')) {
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
                        const tapX = typeof event.clientX === 'number' ? event.clientX : null;
                        const tapY = typeof event.clientY === 'number' ? event.clientY : null;
                        bodyTapTimer = setTimeout(() => {
                            bodyTapTimer = null;
                            bodyTapCount = 0;
                            bodyTapRoot = null;
                            const state = getMathStepsRootState(targetRoot);
                            if (!state || state.showAll || state.streaming) return;
                            const btn = targetRoot.querySelector('.math-steps-simplify');
                            if (!btn || btn.disabled || btn.dataset.busy === '1') return;
                            requestMathStepsSimplify(targetRoot, btn, { fromTap: true, clientX: tapX, clientY: tapY });
                        }, BODY_DOUBLE_WAIT_MS);
                    } else if (bodyTapCount >= 3) {
                        const targetRoot = root;
                        const tapX = typeof event.clientX === 'number' ? event.clientX : null;
                        const tapY = typeof event.clientY === 'number' ? event.clientY : null;
                        clearBodyTap();
                        const state = getMathStepsRootState(targetRoot);
                        if (!state || state.streaming) return;
                        const btn = targetRoot.querySelector('.math-steps-simplify');
                        if (btn && (btn.disabled || btn.dataset.busy === '1')) return;
                        requestMathStepsSimplify(targetRoot, btn, { allSteps: true, fromTap: true, clientX: tapX, clientY: tapY });
                    }
                } catch (e) { console.error(e); }
            });
        }
        window.initMathStepsContextAndRepair = initMathStepsContextAndRepair;
        document.addEventListener('DOMContentLoaded', () => {
            try { initMathStepsContextAndRepair(); } catch (e) { console.error('math steps context/repair init failed', e); }
        }, { once: true });
        // endregion
