        function promoteMathStepsSimplifyBranch(root, state, data) {
            if (!root || !data || !data.message || !data.branch_message_id) return;
            const branchMsg = data.message;
            const branchId = Number(data.branch_message_id);
            const sourceId = Number(data.source_message_id || root.getAttribute('data-message-id') || 0);
            if (!Number.isFinite(branchId) || branchId <= 0) return;

            if (typeof allMessages !== 'undefined' && Array.isArray(allMessages)) {
                const existingIdx = allMessages.findIndex((m) => m && Number(m.id) === branchId);
                if (existingIdx >= 0) allMessages[existingIdx] = branchMsg;
                else allMessages.push(branchMsg);
            }
            if (typeof messageStore === 'object' && messageStore && typeof branchMsg.content === 'string') {
                messageStore[branchId] = branchMsg.content;
                messageStore[String(branchId)] = branchMsg.content;
            }
            if (typeof currentLeafId !== 'undefined') currentLeafId = branchId;
            if (typeof currentParentId !== 'undefined' && (!currentParentId || Number(currentParentId) === sourceId)) {
                currentParentId = branchId;
            }

            const serializedState = JSON.stringify(branchMsg.math_steps_state || {});
            root.setAttribute('data-message-id', String(branchId));
            root.setAttribute('data-math-steps-state', serializedState);
            if (state) {
                state.simplifySourceId = (branchMsg.math_steps_state && branchMsg.math_steps_state.simplify_source_id)
                    ? Number(branchMsg.math_steps_state.simplify_source_id)
                    : (sourceId > 0 ? sourceId : null);
            }

            const bubble = root.closest ? root.closest('.message-bubble') : null;
            const group = root.closest ? root.closest('.message-group') : null;
            if (group) {
                group.id = `msg-${branchId}`;
                // Messages after this bubble belonged to the previous sibling branch; remove from active view.
                let nextSibling = group.nextElementSibling;
                while (nextSibling) {
                    const toRemove = nextSibling;
                    nextSibling = nextSibling.nextElementSibling;
                    if (toRemove.classList && toRemove.classList.contains('message-group')) {
                        toRemove.remove();
                    }
                }
            }
            if (bubble) {
                bubble.setAttribute('data-message-id', String(branchId));
                bubble.setAttribute('data-math-steps-state', serializedState);
                if (sourceId > 0) {
                    const oldStr = String(sourceId);
                    const newStr = String(branchId);
                    bubble.querySelectorAll('[onclick]').forEach((el) => {
                        const oc = el.getAttribute('onclick') || '';
                        if (oc.includes(`'${oldStr}'`)) {
                            el.setAttribute('onclick', oc.split(`'${oldStr}'`).join(`'${newStr}'`));
                        }
                    });
                    bubble.querySelectorAll(`[data-msg-id="${oldStr}"]`).forEach((el) => {
                        el.setAttribute('data-msg-id', newStr);
                    });
                }
                // Update or insert version switcher (< 2 / 2 >) cleanly in place at the bottom of the bubble.
                if (typeof allMessages !== 'undefined' && Array.isArray(allMessages)) {
                    const parentId = branchMsg.parent_id;
                    const siblings = allMessages
                        .filter((m) => m && (parentId ? Number(m.parent_id) === Number(parentId) : !m.parent_id))
                        .map((m) => m.id);
                    const curPos = siblings.indexOf(branchId);
                    let switcher = bubble.querySelector('[data-version-switcher="1"]');
                    if (siblings.length > 1 && curPos >= 0) {
                        const prevId = siblings[curPos - 1];
                        const nextId = siblings[curPos + 1];
                        const switcherHtml = `<button class="hover:text-white disabled:opacity-30" onclick="switchVersion(${prevId})" ${!prevId ? 'disabled' : ''}><i class="fas fa-chevron-left"></i></button>`
                            + `<span>${curPos + 1} / ${siblings.length}</span>`
                            + `<button class="hover:text-white disabled:opacity-30" onclick="switchVersion(${nextId})" ${!nextId ? 'disabled' : ''}><i class="fas fa-chevron-right"></i></button>`;
                        if (!switcher) {
                            switcher = document.createElement('div');
                            switcher.className = 'flex items-center gap-2 text-[10px] text-gray-400 mt-1 select-none';
                            switcher.setAttribute('data-version-switcher', '1');
                            const footer = bubble.querySelector('.message-footer-meta');
                            if (footer) footer.before(switcher);
                            else bubble.appendChild(switcher);
                        }
                        switcher.innerHTML = switcherHtml;
                    }
                }
            }
        }

        async function restoreMathStepsSimplifyBranch(root, state) {
            if (!root || !state) return;
            const msgId = Number(root.getAttribute('data-message-id') || 0);
            if (!Number.isFinite(msgId) || msgId <= 0) return;
            const hasChildren = (typeof allMessages !== 'undefined' && Array.isArray(allMessages))
                && allMessages.some((m) => m && Number(m.parent_id) === msgId);
            if (hasChildren) {
                if (!confirm('このやさしい説明のブランチとその続きのメッセージを削除して元の説明に戻しますか？')) return;
            }
            const restoreBtn = root.querySelector('.math-steps-restore');
            if (restoreBtn) restoreBtn.disabled = true;
            try {
                const url = CHAT_CONFIG.urls.deleteMessage.replace('0', String(msgId)) + '?scope=branch';
                const res = await apiFetch(url, { method: 'DELETE' });
                if (!res || !res.ok) throw new Error('元の説明に戻せませんでした');
                const payload = await res.json().catch(() => ({}));
                const deletedSet = new Set(
                    Array.isArray(payload.deleted_ids) && payload.deleted_ids.length
                        ? payload.deleted_ids.map((v) => Number(v))
                        : [msgId]
                );
                if (typeof allMessages !== 'undefined' && Array.isArray(allMessages)) {
                    // Collect any client-known descendants as well.
                    let grew = true;
                    while (grew) {
                        grew = false;
                        allMessages.forEach((m) => {
                            if (m && deletedSet.has(Number(m.parent_id)) && !deletedSet.has(Number(m.id))) {
                                deletedSet.add(Number(m.id));
                                grew = true;
                            }
                        });
                    }
                    const currentMsg = allMessages.find((m) => m && Number(m.id) === msgId);
                    const parentId = currentMsg ? currentMsg.parent_id : null;
                    const remaining = allMessages.filter((m) => m && !deletedSet.has(Number(m.id)));
                    allMessages.length = 0;
                    remaining.forEach((m) => allMessages.push(m));
                    const sourceId = Number(state.simplifySourceId || 0);
                    let restoreTargetId = (sourceId > 0 && remaining.some((m) => Number(m.id) === sourceId))
                        ? sourceId
                        : null;
                    if (!restoreTargetId) {
                        const siblings = remaining.filter((m) => (parentId ? Number(m.parent_id) === Number(parentId) : !m.parent_id));
                        if (siblings.length) restoreTargetId = siblings[siblings.length - 1].id;
                        else if (parentId && remaining.some((m) => Number(m.id) === Number(parentId))) restoreTargetId = parentId;
                    }
                    if (restoreTargetId && typeof switchVersion === 'function') {
                        switchVersion(restoreTargetId);
                    } else if (typeof renderThreadTree === 'function') {
                        currentLeafId = remaining.length ? remaining[remaining.length - 1].id : null;
                        renderThreadTree({ animate: false });
                    }
                } else if (typeof loadMessages === 'function' && typeof currentThreadId !== 'undefined' && currentThreadId) {
                    loadMessages(currentThreadId);
                }
                showToast('元の説明に戻しました', 'success', false);
            } catch (error) {
                showToast(error && error.message ? error.message : '元の説明に戻せませんでした', 'error', true);
                if (restoreBtn) restoreBtn.disabled = false;
            }
        }
        window.restoreMathStepsSimplifyBranch = restoreMathStepsSimplifyBranch;

        function requestMathStepsSimplify(root, button, options = {}) {
            const state = getMathStepsRootState(root);
            const target = mathStepsRootTargets(root);
            if (!state || !target) return;
            const mode = (options && options.mode === 'why') ? 'why' : 'simplify';
            const isWhy = mode === 'why';
            if (!target.message_id) {
                showToast(isWhy ? '回答が保存された後に「なぜか」を使えます' : '回答が保存された後に「もっとやさしく」を使えます', 'info', false);
                return;
            }
            if (state.streaming) {
                showToast('回答の生成が終わってから使えます', 'info', false);
                return;
            }
            if (root && root.dataset && root.dataset.simplifying) return;
            const allSteps = !!(options && options.allSteps);
            const current = state.steps[state.current];
            if (!allSteps && !current) return;
            const prevSourceIndex = current ? current.sourceIndex : 0;
            const prevPartIndex = (current && current.partIndex !== null && current.partIndex !== undefined)
                ? current.partIndex
                : null;
            const payload = allSteps
                ? { message_id: target.message_id, all_steps: true, stream: true, focus_step_index: prevSourceIndex }
                : { message_id: target.message_id, step_index: current.sourceIndex, stream: true };
            if (isWhy) payload.mode = 'why';
            if (!allSteps && current.partIndex !== null && current.partIndex !== undefined) {
                payload.part_index = current.partIndex;
            }
            const idleBtnHtml = isWhy
                ? '<i class="fas fa-circle-question" aria-hidden="true"></i>なぜか'
                : '<i class="fas fa-wand-magic-sparkles" aria-hidden="true"></i>もっとやさしく';
            const busyBtnText = isWhy
                ? (allSteps ? '全ステップに理由を追加しています…' : '理由を追加しています…')
                : (allSteps ? '全ステップをやさしくしています…' : 'やさしくしています…');
            const otherBtn = root ? root.querySelector(isWhy ? '.math-steps-simplify' : '.math-steps-why') : null;
            if (button) {
                button.dataset.busy = '1';
                button.disabled = true;
                button.innerHTML = `<i class="fas fa-circle-notch fa-spin" aria-hidden="true"></i>${busyBtnText}`;
                if (options && options.fromTap) {
                    button.classList.remove('math-steps-simplify-pulse');
                    void button.offsetWidth;
                    button.classList.add('math-steps-simplify-pulse');
                }
            }
            if (otherBtn) {
                otherBtn.disabled = true;
                otherBtn.setAttribute('aria-disabled', 'true');
            }
            if (root) {
                root.dataset.simplifying = allSteps ? 'all' : 'single';
            }
            const stageInfo = !state.showAll ? startMathStepsSimplifyReveal(root, allSteps, mode) : null;
            if (options && options.fromTap) {
                playMathStepsSimplifyTapEffect(root, Object.assign({}, options, { mode }));
            }
            mathStepsStatus(
                root,
                isWhy
                    ? (allSteps
                        ? '全ステップに、なぜそうするかの理由を追加しています…'
                        : 'このステップに、なぜそうするかの理由を追加しています…')
                    : (allSteps
                        ? '全ステップを、やさしい説明に分けています…'
                        : 'このステップを、やさしい複数のステップに分けています…')
            );

            const resetButtons = () => {
                if (root) delete root.dataset.simplifying;
                if (button) {
                    delete button.dataset.busy;
                    button.classList.remove('math-steps-simplify-pulse');
                    button.disabled = false;
                    button.setAttribute('aria-disabled', 'false');
                    button.innerHTML = idleBtnHtml;
                }
                if (otherBtn) {
                    otherBtn.disabled = !!state.streaming;
                    otherBtn.setAttribute('aria-disabled', state.streaming ? 'true' : 'false');
                }
            };

            const applyFinalPayload = (data, resStatus) => {
                if (allSteps) {
                    const nextState = data ? normalizeMathStepsMessageState(data.math_steps_state || {}) : null;
                    const hasExpanded = nextState && nextState.expanded && Object.keys(nextState.expanded).length > 0;
                    if (!data || data.status !== 'ok' || !hasExpanded) {
                        throw new Error(mathStepsSimplifyErrorMessage(resStatus, data, mode));
                    }
                    state.simplified = {};
                    state.expanded = Object.assign({}, nextState.expanded);
                    state.steps = buildMathStepsDisplaySteps(state.originalSteps, state.expanded);
                    let matchedIndex = -1;
                    if (prevPartIndex !== null) {
                        matchedIndex = state.steps.findIndex(
                            (step) => step.sourceIndex === prevSourceIndex && step.partIndex === prevPartIndex
                        );
                    }
                    if (matchedIndex < 0) {
                        matchedIndex = state.steps.findIndex((step) => step.sourceIndex === prevSourceIndex);
                    }
                    const nextIndex = clampMathStepsIndex(matchedIndex >= 0 ? matchedIndex : state.current, state.steps.length - 1);
                    const moved = nextIndex !== state.current;
                    state.current = nextIndex;
                    state.maxReached = clampMathStepsIndex(Math.max(state.maxReached, state.current), state.steps.length - 1);
                    state.showOriginal.clear();
                    if (!data.already_expanded) {
                        promoteMathStepsSimplifyBranch(root, state, data);
                    }
                    resetButtons();
                    mathStepsStatus(
                        root,
                        isWhy
                            ? `全ステップに理由を追加しました（計${state.steps.length}ステップ）`
                            : (data.already_expanded
                                ? `すでに全ステップがやさしい説明になっています（計${state.steps.length}ステップ）`
                                : `全ステップをやさしい説明に分けました（計${state.steps.length}ステップ）`)
                    );
                    if (moved) scheduleMathStepsProgress(root);
                    if (typeof window.syncMathStepsChrome === 'function') window.syncMathStepsChrome(root);
                    const finalBody = mathStepsStepMarkdown(state, state.current);
                    if (stageInfo && !stageInfo.aborted && !state.showAll) {
                        finishMathStepsSimplifyReveal(root, stageInfo, finalBody, () => {
                            state.renderedStep = state.current;
                            state.renderedMarkdown = finalBody;
                            state.renderedShowAll = false;
                            if (typeof window.syncMathStepsChrome === 'function') window.syncMathStepsChrome(root);
                            if (typeof window.setActiveMathStepFromRoot === 'function') window.setActiveMathStepFromRoot(root);
                        });
                    } else {
                        paintMathStepsRoot(root, { direction: 'fade' });
                    }
                    return;
                }
                let rawParts = (data && Array.isArray(data.steps)) ? data.steps : [];
                // A cached older server only returns `text`; keep the button usable
                // during the deploy transition by treating it as one easier step.
                if (!rawParts.length && data && typeof data.text === 'string' && data.text.trim()) {
                    rawParts = [{ title: current.title, body: data.text, mode: isWhy ? 'why' : '' }];
                }
                if (!data || data.status !== 'ok' || !rawParts.length) {
                    throw new Error(mathStepsSimplifyErrorMessage(resStatus, data, mode));
                }
                const parts = normalizeMathStepsExpanded({ [String(current.sourceIndex)]: rawParts })[String(current.sourceIndex)];
                if (!parts || !parts.length) throw new Error(isWhy ? '理由を追加できませんでした' : 'やさしい説明を作れませんでした');
                const nextState = normalizeMathStepsMessageState(data.math_steps_state || {});
                state.simplified = Object.assign({}, nextState.simplified);
                state.expanded = Object.assign({}, state.expanded, nextState.expanded, { [String(current.sourceIndex)]: parts });
                state.steps = buildMathStepsDisplaySteps(state.originalSteps, state.expanded);
                state.current = clampMathStepsIndex(state.current, state.steps.length - 1);
                state.showOriginal.delete(state.current);
                promoteMathStepsSimplifyBranch(root, state, data);
                resetButtons();
                const focusPart = parts[prevPartIndex !== null ? prevPartIndex : 0] || parts[0];
                const returnedDepth = clampMathStepsDepth(
                    (data && data.depth) || (focusPart && focusPart.depth),
                    prevPartIndex !== null ? 2 : 1
                );
                let doneMsg;
                if (isWhy) {
                    const extra = [];
                    if (returnedDepth >= 2) extra.push(`Lv.${returnedDepth}`);
                    if (parts.length > 1) extra.push(`${parts.length}ステップ`);
                    doneMsg = extra.length ? `理由を追加しました（${extra.join('・')}）` : '理由を追加しました';
                } else {
                    doneMsg = prevPartIndex !== null
                        ? (returnedDepth >= 3
                            ? `さらにやさしく書き直しました（Lv.${returnedDepth}・${parts.length}ステップ）。気になる箇所を選んで「わからない」でも聞けます`
                            : `さらにやさしく書き直しました（Lv.${returnedDepth}・${parts.length}ステップ）`)
                        : `やさしい説明に分けました（${parts.length}ステップ）`;
                }
                mathStepsStatus(root, doneMsg);
                if (typeof window.syncMathStepsChrome === 'function') window.syncMathStepsChrome(root);
                const finalBody = mathStepsStepMarkdown(state, state.current);
                if (stageInfo && !stageInfo.aborted && !state.showAll) {
                    finishMathStepsSimplifyReveal(root, stageInfo, finalBody, () => {
                        state.renderedStep = state.current;
                        state.renderedMarkdown = finalBody;
                        state.renderedShowAll = false;
                        if (typeof window.syncMathStepsChrome === 'function') window.syncMathStepsChrome(root);
                        if (typeof window.setActiveMathStepFromRoot === 'function') window.setActiveMathStepFromRoot(root);
                    });
                } else {
                    paintMathStepsRoot(root, { direction: 'fade' });
                }
            };

            apiFetch(MATH_STEPS_SIMPLIFY_ROUTE, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'Accept': 'application/x-ndjson, application/json'
                },
                body: JSON.stringify(payload)
            }).then(async (res) => {
                const contentType = String((res && res.headers && res.headers.get && res.headers.get('content-type')) || '').toLowerCase();
                if (!res.ok) {
                    const errData = await res.json().catch(() => ({}));
                    throw new Error(mathStepsSimplifyErrorMessage(res.status, errData, mode));
                }
                if (contentType.includes('application/x-ndjson') && res.body && typeof res.body.getReader === 'function') {
                    const reader = res.body.getReader();
                    const decoder = new TextDecoder();
                    let buf = '';
                    let accStreamText = '';
                    let streamFocusIndex = prevSourceIndex;
                    let finalEvent = null;
                    let lastRenderAt = 0;
                    const processLine = (line) => {
                        const trimmed = String(line || '').trim();
                        if (!trimmed) return;
                        let ev = null;
                        try { ev = JSON.parse(trimmed); } catch (e) { return; }
                        if (!ev || typeof ev !== 'object') return;
                        if (ev.type === 'start' && allSteps && ev.focus_step_index !== undefined && ev.focus_step_index !== null) {
                            streamFocusIndex = Number(ev.focus_step_index);
                        } else if (ev.type === 'delta' && typeof ev.content === 'string') {
                            if (!allSteps || (streamFocusIndex === prevSourceIndex && (ev.step_index === undefined || Number(ev.step_index) === prevSourceIndex))) {
                                accStreamText += ev.content;
                                const now = Date.now();
                                if (stageInfo && now - lastRenderAt >= 65) {
                                    lastRenderAt = now;
                                    updateMathStepsSimplifyReveal(root, stageInfo, accStreamText);
                                }
                            }
                        } else if (ev.type === 'step_done' && allSteps) {
                            const comp = Number(ev.completed) || 0;
                            const tot = Number(ev.total) || 0;
                            const baseLabel = isWhy ? '全ステップに理由を追加しています…' : '全ステップをやさしくしています…';
                            const pillLabel = tot > 0
                                ? `${baseLabel} (${comp}/${tot})`
                                : baseLabel;
                            if (stageInfo) {
                                if (stageInfo.pillText) stageInfo.pillText.textContent = pillLabel;
                                if (accStreamText) updateMathStepsSimplifyReveal(root, stageInfo, accStreamText, { pillLabel });
                            }
                        } else if (ev.type === 'done') {
                            finalEvent = ev;
                        } else if (ev.type === 'error') {
                            throw new Error(mathStepsSimplifyErrorMessage(Number(ev.status) || 502, ev, mode));
                        }
                    };
                    while (true) {
                        const { done, value } = await reader.read();
                        if (done) break;
                        buf += decoder.decode(value, { stream: true });
                        const lines = buf.split('\n');
                        buf = lines.pop() || '';
                        for (const line of lines) processLine(line);
                    }
                    buf += decoder.decode();
                    if (buf.trim()) processLine(buf);
                    if (stageInfo && accStreamText) {
                        updateMathStepsSimplifyReveal(root, stageInfo, accStreamText);
                    }
                    if (!finalEvent) throw new Error(isWhy ? '理由を追加できませんでした' : 'やさしい説明を作れませんでした');
                    applyFinalPayload(finalEvent, 200);
                    return;
                }
                const data = await res.json().catch(() => ({}));
                applyFinalPayload(data, res.status);
            }).catch((error) => {
                if (stageInfo) stageInfo.aborted = true;
                cancelMathStepsSimplifyReveal(root);
                mathStepsStatus(root, '');
                showToast(error && error.message ? error.message : (isWhy ? '理由を追加できませんでした' : 'やさしい説明を作れませんでした'), 'error', true);
                resetButtons();
            });
        }

        function playMathStepsSimplifyTapEffect(root, options = {}) {
            try {
                if (!root) return;
                const body = root.querySelector('.math-steps-body');
                if (!body) return;
                const rect = body.getBoundingClientRect();
                const allSteps = !!(options && options.allSteps);
                const isWhy = !!(options && options.mode === 'why');
                const w = Math.max(120, rect.width || 0);
                const h = Math.max(80, rect.height || 0);
                const relX = (typeof options.clientX === 'number' && rect.width > 0)
                    ? Math.max(12, Math.min(rect.width - 12, options.clientX - rect.left))
                    : w * 0.5;
                const relY = (typeof options.clientY === 'number' && rect.height > 0)
                    ? Math.max(12, Math.min(rect.height - 12, options.clientY - rect.top))
                    : Math.min(72, h * 0.38);

                // Farthest corner distance so the fluid bloom sweeps across the entire card.
                const maxRadius = Math.hypot(Math.max(relX, w - relX), Math.max(relY, h - relY));
                const floodSize = Math.ceil(maxRadius * 2.25);

                const prevFx = body.querySelectorAll('.math-steps-tap-fx');
                prevFx.forEach((node) => { try { node.remove(); } catch (e) {} });

                const fx = document.createElement('div');
                fx.className = 'math-steps-tap-fx' + (allSteps ? ' is-all' : '') + (isWhy ? ' is-why' : '');
                fx.setAttribute('aria-hidden', 'true');
                fx.style.setProperty('--tap-x', `${relX}px`);
                fx.style.setProperty('--tap-y', `${relY}px`);
                fx.style.setProperty('--tap-size', `${floodSize}px`);

                const flood = document.createElement('span');
                flood.className = 'math-steps-tap-flood';
                fx.appendChild(flood);

                const bloom = document.createElement('span');
                bloom.className = 'math-steps-tap-bloom';
                fx.appendChild(bloom);

                const waveCount = allSteps ? 3 : 2;
                for (let i = 0; i < waveCount; i += 1) {
                    const wave = document.createElement('span');
                    wave.className = `math-steps-tap-wave is-wave-${i + 1}`;
                    fx.appendChild(wave);
                }

                const sparkCount = allSteps ? 12 : 8;
                const baseAngle = allSteps ? -0.35 : 0.15;
                for (let i = 0; i < sparkCount; i += 1) {
                    const spark = document.createElement('span');
                    spark.className = 'math-steps-tap-spark' + (i % 3 === 0 ? ' is-lg' : '');
                    const angle = baseAngle + (Math.PI * 2 * i) / sparkCount + (Math.sin(i * 2.1) * 0.22);
                    const distBase = allSteps ? Math.min(maxRadius * 0.56, 155) : Math.min(maxRadius * 0.44, 118);
                    const dist = distBase * (0.58 + 0.42 * Math.abs(Math.cos(i * 1.7 + 0.4)));
                    const dx = Math.cos(angle) * dist;
                    const dy = Math.sin(angle) * dist - (allSteps ? 8 : 4);
                    spark.style.setProperty('--sx', `${dx.toFixed(1)}px`);
                    spark.style.setProperty('--sy', `${dy.toFixed(1)}px`);
                    spark.style.setProperty('--sdelay', `${(i % 4) * 32}ms`);
                    fx.appendChild(spark);
                }

                body.appendChild(fx);
                body.classList.remove('is-tap-burst', 'is-all-burst');
                void body.offsetWidth;
                body.classList.add('is-tap-burst');
                if (allSteps) body.classList.add('is-all-burst');

                const badgeX = Math.max(76, Math.min(w - 76, relX));
                const badgeY = Math.max(38, relY - 14);
                const badge = document.createElement('span');
                badge.className = 'math-steps-tap-badge' + (allSteps ? ' is-all' : '') + (isWhy ? ' is-why' : '');
                badge.style.left = `${badgeX}px`;
                badge.style.top = `${badgeY}px`;
                const badgeIcon = isWhy ? 'fa-circle-question' : 'fa-wand-magic-sparkles';
                const badgeLabel = isWhy
                    ? (allSteps ? '全ステップに理由を追加…' : 'なぜか…')
                    : (allSteps ? '全ステップをやさしく…' : 'もっとやさしく…');
                badge.innerHTML = `<i class="fas ${badgeIcon}" aria-hidden="true"></i>${badgeLabel}`;
                body.appendChild(badge);

                const fxDuration = allSteps ? 1200 : 1000;
                setTimeout(() => { try { fx.remove(); } catch (e) {} }, fxDuration);
                setTimeout(() => { try { badge.remove(); } catch (e) {} }, 1180);
                setTimeout(() => {
                    try { body.classList.remove('is-tap-burst', 'is-all-burst'); } catch (e) {}
                }, allSteps ? 650 : 520);
            } catch (e) {}
        }
