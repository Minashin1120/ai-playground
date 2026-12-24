
        // ------------------------------------------------------------------
        // 進捗の保存（楽観更新 + デバウンス + 失敗時は静かに1回だけ再試行）
        // ------------------------------------------------------------------
        function mathStepsRootTargets(root) {
            if (!root) return null;
            const messageId = root.getAttribute('data-message-id');
            const jobId = root.getAttribute('data-job-id');
            if (messageId && /^\d+$/.test(String(messageId))) return { message_id: Number(messageId) };
            if (jobId) return { job_id: String(jobId) };
            return null;
        }

        function postMathStepsProgress(root, attempt = 0) {
            const state = getMathStepsRootState(root);
            const target = mathStepsRootTargets(root);
            if (!state || !target) return;
            if (mathStepsProgressInFlight.has(root)) {
                mathStepsProgressPending.add(root);
                return;
            }
            mathStepsProgressPending.delete(root);
            const payload = Object.assign({}, target, {
                current: state.current,
                max_reached: state.maxReached
            });
            mathStepsProgressInFlight.add(root);
            return apiFetch(MATH_STEPS_PROGRESS_ROUTE, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            }).then((res) => {
                if (res && res.ok) return;
                throw new Error(`progress ${res ? res.status : 'failed'}`);
            }).catch(() => {
                // Progress is best-effort; a lost update must not disturb the reader.
                // A streaming answer may not have a server message id yet, so retry
                // with a short backoff until the save completes.
                if (attempt < 4) {
                    window.setTimeout(() => postMathStepsProgress(root, attempt + 1), 1200 * (attempt + 1));
                }
            }).finally(() => {
                mathStepsProgressInFlight.delete(root);
                if (mathStepsProgressPending.has(root)) {
                    mathStepsProgressPending.delete(root);
                    postMathStepsProgress(root, 0);
                }
            });
        }

        // Browser-fast has no job id; once the save returns its assistant message id,
        // bind it so the current reading position can be persisted.
        function bindMathStepsMessageId(root, messageId) {
            if (!root || messageId === undefined || messageId === null) return;
            root.setAttribute('data-message-id', String(messageId));
            return postMathStepsProgress(root);
        }
        window.bindMathStepsMessageId = bindMathStepsMessageId;

        function scheduleMathStepsProgress(root) {
            if (!root) return;
            const timer = mathStepsProgressTimers.get(root);
            if (timer) window.clearTimeout(timer);
            mathStepsProgressTimers.set(root, window.setTimeout(() => {
                mathStepsProgressTimers.delete(root);
                postMathStepsProgress(root);
            }, 450));
        }

        // The reader preferred the original explanation: forget the saved replacement
        // (legacy simplified text or an expanded step) on the server as well.
        function forgetMathStepsVariants(root, stepIndex) {
            const target = mathStepsRootTargets(root);
            const state = getMathStepsRootState(root);
            if (!target || !state) return;
            apiFetch(MATH_STEPS_PROGRESS_ROUTE, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(Object.assign({}, target, {
                    current: state.current,
                    max_reached: state.maxReached,
                    remove_simplified: [stepIndex],
                    remove_expanded: [stepIndex]
                }))
            }).catch(() => {});
        }

        // ------------------------------------------------------------------
        // 「もっとやさしく」（今のステップ／長押しで全ステップを、やさしい複数ステップに分ける）
        // ------------------------------------------------------------------
        function mathStepsSimplifyErrorMessage(status, data) {
            const code = data && typeof data.error === 'string' ? data.error : '';
            if (code === 'too_many_steps') return 'これ以上ステップを増やせません';
            if (code === 'simplified_limit_reached') return 'やさしい説明の文字数上限に達しました';
            if (code === 'message_has_no_content') return '回答が保存された後に「もっとやさしく」を使えます';
            if (status === 409) return 'これ以上ステップを増やせません';
            return code || 'やさしい説明を作れませんでした';
        }

        function requestMathStepsSimplify(root, button, options = {}) {
            const state = getMathStepsRootState(root);
            const target = mathStepsRootTargets(root);
            if (!state || !target) return;
            if (!target.message_id) {
                showToast('回答が保存された後に「もっとやさしく」を使えます', 'info', false);
                return;
            }
            if (state.streaming) {
                showToast('回答の生成が終わってから使えます', 'info', false);
                return;
            }
            const allSteps = !!(options && options.allSteps);
            const current = state.steps[state.current];
            if (!allSteps && !current) return;
            const prevSourceIndex = current ? current.sourceIndex : 0;
            const prevPartIndex = (current && current.partIndex !== null && current.partIndex !== undefined)
                ? current.partIndex
                : null;
            const payload = allSteps
                ? { message_id: target.message_id, all_steps: true }
                : { message_id: target.message_id, step_index: current.sourceIndex };
            if (!allSteps && current.partIndex !== null && current.partIndex !== undefined) {
                payload.part_index = current.partIndex;
            }
            if (button) {
                button.dataset.busy = '1';
                button.disabled = true;
                button.innerHTML = `<i class="fas fa-circle-notch fa-spin" aria-hidden="true"></i>${allSteps ? '全ステップをやさしくしています…' : 'やさしくしています…'}`;
                if (options && options.fromTap) {
                    button.classList.remove('math-steps-simplify-pulse');
                    void button.offsetWidth;
                    button.classList.add('math-steps-simplify-pulse');
                }
            }
            if (root) {
                root.dataset.simplifying = allSteps ? 'all' : 'single';
            }
            if (options && options.fromTap) {
                playMathStepsSimplifyTapEffect(root, options);
            }
            mathStepsStatus(
                root,
                allSteps
                    ? '全ステップを、やさしい説明に分けています…'
                    : 'このステップを、やさしい複数のステップに分けています…'
            );
            apiFetch(MATH_STEPS_SIMPLIFY_ROUTE, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            }).then(async (res) => {
                const data = await res.json().catch(() => ({}));
                if (allSteps) {
                    const nextState = data ? normalizeMathStepsMessageState(data.math_steps_state || {}) : null;
                    const hasExpanded = nextState && nextState.expanded && Object.keys(nextState.expanded).length > 0;
                    if (!res.ok || !data || data.status !== 'ok' || !hasExpanded) {
                        throw new Error(mathStepsSimplifyErrorMessage(res.status, data));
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
                    if (root) delete root.dataset.simplifying;
                    if (button) {
                        delete button.dataset.busy;
                        button.classList.remove('math-steps-simplify-pulse');
                        button.disabled = false;
                        button.innerHTML = '<i class="fas fa-wand-magic-sparkles" aria-hidden="true"></i>もっとやさしく';
                    }
                    mathStepsStatus(
                        root,
                        data.already_expanded
                            ? `すでに全ステップがやさしい説明になっています（計${state.steps.length}ステップ）`
                            : `全ステップをやさしい説明に分けました（計${state.steps.length}ステップ）`
                    );
                    if (moved) scheduleMathStepsProgress(root);
                    paintMathStepsRoot(root, { direction: 'fade' });
                    return;
                }
                let rawParts = (data && Array.isArray(data.steps)) ? data.steps : [];
                // A cached older server only returns `text`; keep the button usable
                // during the deploy transition by treating it as one easier step.
                if (!rawParts.length && data && typeof data.text === 'string' && data.text.trim()) {
                    rawParts = [{ title: current.title, body: data.text }];
                }
                if (!res.ok || !data || data.status !== 'ok' || !rawParts.length) {
                    throw new Error(mathStepsSimplifyErrorMessage(res.status, data));
                }
                const parts = normalizeMathStepsExpanded({ [String(current.sourceIndex)]: rawParts })[String(current.sourceIndex)];
                if (!parts || !parts.length) throw new Error('やさしい説明を作れませんでした');
                const nextState = normalizeMathStepsMessageState(data.math_steps_state || {});
                state.simplified = Object.assign({}, nextState.simplified);
                state.expanded = Object.assign({}, state.expanded, nextState.expanded, { [String(current.sourceIndex)]: parts });
                state.steps = buildMathStepsDisplaySteps(state.originalSteps, state.expanded);
                state.current = clampMathStepsIndex(state.current, state.steps.length - 1);
                state.showOriginal.delete(state.current);
                if (root) delete root.dataset.simplifying;
                if (button) {
                    delete button.dataset.busy;
                    button.classList.remove('math-steps-simplify-pulse');
                    button.disabled = false;
                    button.innerHTML = '<i class="fas fa-wand-magic-sparkles" aria-hidden="true"></i>もっとやさしく';
                }
                const focusPart = parts[prevPartIndex !== null ? prevPartIndex : 0] || parts[0];
                const returnedDepth = clampMathStepsDepth(
                    (data && data.depth) || (focusPart && focusPart.depth),
                    prevPartIndex !== null ? 2 : 1
                );
                const doneMsg = prevPartIndex !== null
                    ? (returnedDepth >= 3
                        ? `さらにやさしく書き直しました（Lv.${returnedDepth}・${parts.length}ステップ）。気になる箇所を選んで「わからない」でも聞けます`
                        : `さらにやさしく書き直しました（Lv.${returnedDepth}・${parts.length}ステップ）`)
                    : `やさしい説明に分けました（${parts.length}ステップ）`;
                mathStepsStatus(root, doneMsg);
                paintMathStepsRoot(root, { direction: 'fade' });
            }).catch((error) => {
                if (root) delete root.dataset.simplifying;
                mathStepsStatus(root, '');
                showToast(error && error.message ? error.message : 'やさしい説明を作れませんでした', 'error', true);
                if (button) {
                    delete button.dataset.busy;
                    button.classList.remove('math-steps-simplify-pulse');
                    button.disabled = false;
                    button.innerHTML = '<i class="fas fa-wand-magic-sparkles" aria-hidden="true"></i>もっとやさしく';
                }
            });
        }

        function playMathStepsSimplifyTapEffect(root, options = {}) {
            try {
                if (!root) return;
                const body = root.querySelector('.math-steps-body');
                if (!body) return;
                const rect = body.getBoundingClientRect();
                const allSteps = !!(options && options.allSteps);
                const relX = (typeof options.clientX === 'number' && rect.width > 0)
                    ? Math.max(16, Math.min(rect.width - 16, options.clientX - rect.left))
                    : rect.width * 0.5;
                const relY = (typeof options.clientY === 'number' && rect.height > 0)
                    ? Math.max(16, Math.min(rect.height - 16, options.clientY - rect.top))
                    : Math.min(64, rect.height * 0.35);

                const ripple = document.createElement('span');
                ripple.className = 'math-steps-tap-ripple' + (allSteps ? ' is-all' : '');
                ripple.style.left = `${relX}px`;
                ripple.style.top = `${relY}px`;
                body.appendChild(ripple);
                setTimeout(() => { try { ripple.remove(); } catch (e) {} }, 600);

                const badge = document.createElement('span');
                badge.className = 'math-steps-tap-badge' + (allSteps ? ' is-all' : '');
                badge.style.left = `${relX}px`;
                badge.style.top = `${Math.max(24, relY - 12)}px`;
                badge.innerHTML = `<i class="fas fa-wand-magic-sparkles" aria-hidden="true"></i>${allSteps ? '全ステップをやさしく…' : 'もっとやさしく…'}`;
                body.appendChild(badge);
                setTimeout(() => { try { badge.remove(); } catch (e) {} }, 1000);
            } catch (e) {}
        }
