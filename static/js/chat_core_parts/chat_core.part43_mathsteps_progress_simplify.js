
        // ------------------------------------------------------------------
        // ストリーミング中の完成部分抽出（数学ステップUIを崩さずに徐々に描写）
        // ------------------------------------------------------------------
        function findMathStepsSafeInlinePrefix(line) {
            const text = String(line || '');
            if (!text) return '';
            // Do not render partial lines that are starting a heading, fence, display math, or table.
            const trimmed = text.trim();
            if (!trimmed) return '';
            if (/^\s{0,3}#{1,6}(?:\s|$)/.test(text) || /^\s{0,3}#+$/.test(text)) return '';
            if (/^\s{0,3}(?:`{1,}|~{1,})/.test(text)) return '';
            if (/^\$\$|^\\\[|^\$?$|^\\$/.test(trimmed)) return '';
            if (trimmed.startsWith('|')) return '';
            // Scan inline delimiters ($...$, \(...\), `...`, **...**) and cut at the last safe boundary.
            let inCode = false;
            let codeTicks = 0;
            let inMath = false;
            let inParenMath = false;
            let boldCount = 0;
            let lastSafeEnd = 0;
            let i = 0;
            const n = text.length;
            while (i < n) {
                const ch = text[i];
                if (!inCode && ch === '\\' && i + 1 < n) {
                    const nextCh = text[i + 1];
                    if (!inMath && nextCh === '(') {
                        inParenMath = true;
                        i += 2;
                        continue;
                    }
                    if (inParenMath && nextCh === ')') {
                        inParenMath = false;
                        i += 2;
                        if (!inMath && boldCount % 2 === 0) lastSafeEnd = i;
                        continue;
                    }
                    i += 2;
                    continue;
                }
                if (!inMath && !inParenMath && ch === '`') {
                    let end = i;
                    while (end < n && text[end] === '`') end += 1;
                    const len = end - i;
                    if (!inCode) {
                        inCode = true;
                        codeTicks = len;
                    } else if (len === codeTicks) {
                        inCode = false;
                        codeTicks = 0;
                        if (boldCount % 2 === 0) lastSafeEnd = end;
                    }
                    i = end;
                    continue;
                }
                if (!inCode && !inParenMath && ch === '$') {
                    if (i + 1 < n && text[i + 1] === '$') {
                        // Display math delimiter inside a line: wait for newline/completion.
                        break;
                    }
                    inMath = !inMath;
                    i += 1;
                    if (!inMath && boldCount % 2 === 0) lastSafeEnd = i;
                    continue;
                }
                if (!inCode && !inMath && !inParenMath && ch === '*' && i + 1 < n && text[i + 1] === '*') {
                    boldCount += 1;
                    i += 2;
                    if (boldCount % 2 === 0) lastSafeEnd = i;
                    continue;
                }
                if (!inCode && !inMath && !inParenMath && boldCount % 2 === 0) {
                    if ('。、！？.!?)）」』】'.includes(ch)) {
                        lastSafeEnd = i + 1;
                    }
                }
                i += 1;
            }
            if (!inCode && !inMath && !inParenMath && boldCount % 2 === 0) {
                // If everything is balanced and there is a natural boundary, use it;
                // otherwise wait for the next clause/newline so partial tokens don't flicker.
                return lastSafeEnd > 0 ? text.slice(0, lastSafeEnd) : '';
            }
            return lastSafeEnd > 0 ? text.slice(0, lastSafeEnd) : '';
        }

        function extractCompletedMathStepsStreamText(rawText) {
            const source = String(rawText || '').replace(/\r\n?/g, '\n');
            if (!source) return { completedText: '', pendingKind: '', hasPending: false };
            const endsWithNewline = source.endsWith('\n');
            const lines = source.split('\n');
            const tailLine = endsWithNewline ? '' : (lines.pop() || '');
            if (endsWithNewline && lines.length && lines[lines.length - 1] === '') {
                lines.pop();
            }
            const out = [];
            let openFence = null;
            let pendingFenceLines = [];
            let openDisplayMath = null;
            let pendingMathLines = [];
            let pendingKind = '';

            for (const line of lines) {
                if (openFence) {
                    pendingFenceLines.push(line);
                    const trimmed = line.trim();
                    if (trimmed.length >= openFence.marker.length && trimmed[0] === openFence.marker[0] && /^(`+|~+)$/.test(trimmed)) {
                        out.push(...pendingFenceLines);
                        openFence = null;
                        pendingFenceLines = [];
                    }
                    continue;
                }
                if (openDisplayMath) {
                    pendingMathLines.push(line);
                    const trimmed = line.trim();
                    if ((openDisplayMath === '$$' && (trimmed === '$$' || trimmed.endsWith('$$')))
                        || (openDisplayMath === '\\[' && (trimmed === '\\]' || trimmed.endsWith('\\]')))) {
                        out.push(...pendingMathLines);
                        openDisplayMath = null;
                        pendingMathLines = [];
                    }
                    continue;
                }
                const fenceOpen = line.match(/^\s{0,3}(`{3,}|~{3,})(.*)$/);
                if (fenceOpen && !(fenceOpen[1][0] === '`' && fenceOpen[2].includes('`'))) {
                    const lang = String(fenceOpen[2] || '').trim().split(/\s+/)[0].toLowerCase();
                    openFence = { marker: fenceOpen[1], lang };
                    pendingFenceLines = [line];
                    continue;
                }
                const trimmed = line.trim();
                if (trimmed === '$$' || (trimmed.startsWith('$$') && !trimmed.slice(2).includes('$$'))) {
                    openDisplayMath = '$$';
                    pendingMathLines = [line];
                    continue;
                }
                if (trimmed === '\\[' || (trimmed.startsWith('\\[') && !trimmed.includes('\\]'))) {
                    openDisplayMath = '\\[';
                    pendingMathLines = [line];
                    continue;
                }
                out.push(line);
            }

            if (openFence) {
                const lang = openFence.lang || '';
                if (lang === 'mathsvg') pendingKind = 'mathsvg';
                else if (lang === 'mathcalc' || lang === 'math-calc' || lang === 'math_calc') pendingKind = 'mathcalc';
                else pendingKind = 'code';
            } else if (openDisplayMath) {
                pendingKind = 'math';
            } else if (tailLine.trim()) {
                const trimmedTail = tailLine.trim();
                const isTableFollowingHeader = out.length > 0 && out[out.length - 1].trim().startsWith('|') && !out[out.length - 1].trim().match(/^\|[\s:-]+\|$/);
                const safePrefix = isTableFollowingHeader ? '' : findMathStepsSafeInlinePrefix(tailLine);
                if (safePrefix) {
                    out.push(safePrefix);
                    if (safePrefix.length < tailLine.length) pendingKind = 'text';
                } else if (/^\s{0,3}#{1,6}/.test(tailLine)) {
                    pendingKind = 'heading';
                } else if (/^\s{0,3}(?:`{1,}|~{1,})/.test(tailLine)) {
                    const lower = trimmedTail.toLowerCase();
                    if (lower.includes('mathsvg')) pendingKind = 'mathsvg';
                    else if (lower.includes('mathcalc') || lower.includes('math-calc') || lower.includes('math_calc')) pendingKind = 'mathcalc';
                    else pendingKind = 'code';
                } else if (trimmedTail.startsWith('$') || trimmedTail.startsWith('\\[')) {
                    pendingKind = 'math';
                } else if (trimmedTail.startsWith('|')) {
                    pendingKind = 'table';
                } else {
                    pendingKind = 'text';
                }
            }

            // Trim dangling empty table header (header row with no separator yet) so tables never flash broken.
            while (out.length) {
                const last = out[out.length - 1].trim();
                if (!last) { out.pop(); continue; }
                if (last.startsWith('|') && (out.length < 2 || !out[out.length - 2].trim().startsWith('|'))) {
                    out.pop();
                    if (!pendingKind) pendingKind = 'table';
                    continue;
                }
                // Trim dangling empty section subheading (### 説明 with no body yet) so empty cards don't appear.
                if (typeof MATH_STEPS_SUBHEADING_RE !== 'undefined' && MATH_STEPS_SUBHEADING_RE.test(last)
                    && typeof classifyMathStepSectionHeading === 'function') {
                    const m = last.match(MATH_STEPS_SUBHEADING_RE);
                    if (m && classifyMathStepSectionHeading(m[1])) {
                        out.pop();
                        if (!pendingKind) pendingKind = 'heading';
                        continue;
                    }
                }
                break;
            }

            const completedText = out.join('\n').trim();
            const hasPending = Boolean(pendingKind) || (completedText.length < source.trim().length);
            return { completedText, pendingKind, hasPending };
        }
        window.extractCompletedMathStepsStreamText = extractCompletedMathStepsStreamText;

        function buildMathStepsPendingPlaceholderHtml(pendingKind) {
            const labelMap = {
                mathsvg: '図を描いています…',
                mathcalc: '筆算を組み立てています…',
                math: '数式を整えています…',
                table: '表を整えています…',
                code: 'ブロックを作成しています…'
            };
            const label = labelMap[pendingKind] || '';
            if (!label) return '';
            return `<div class="math-steps-stream-pending" role="status" aria-live="polite">`
                + `<span class="math-steps-stream-pending-dot" aria-hidden="true"></span>`
                + `<span>${escapeHtml(label)}</span></div>`;
        }
        window.buildMathStepsPendingPlaceholderHtml = buildMathStepsPendingPlaceholderHtml;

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
        function mathStepsSimplifyErrorMessage(status, data, mode = 'simplify') {
            const isWhy = mode === 'why';
            const code = data && typeof data.error === 'string' ? data.error : '';
            if (code === 'too_many_steps') return 'これ以上ステップを増やせません';
            if (code === 'simplified_limit_reached') return isWhy ? '理由の追加の文字数上限に達しました' : 'やさしい説明の文字数上限に達しました';
            if (code === 'message_has_no_content') return isWhy ? '回答が保存された後に「なぜか」を使えます' : '回答が保存された後に「もっとやさしく」を使えます';
            if (code === 'message_not_found') return '対象の回答が見つかりませんでした。再読み込みしてから試してください';
            if (code === 'empty_result') return isWhy ? '元の説明と同じ内容になったため、理由を追加できませんでした' : '元の説明と同じ内容になったため、やさしい説明を作れませんでした';
            if (status === 409) return 'これ以上ステップを増やせません';
            if (isWhy) return '理由を追加できませんでした';
            return 'やさしい説明を作れませんでした';
        }

        const mathStepsSimplifyStages = new WeakMap();

        function cancelMathStepsSimplifyReveal(root) {
            if (!root) return;
            const info = mathStepsSimplifyStages.get(root);
            if (info) {
                info.aborted = true;
                if (info.finishTimer) window.clearTimeout(info.finishTimer);
                if (info.rafId) window.cancelAnimationFrame(info.rafId);
                if (info.animRafId) window.cancelAnimationFrame(info.animRafId);
                mathStepsSimplifyStages.delete(root);
            }
            const body = root.querySelector('.math-steps-body');
            if (body) {
                body.classList.remove('is-simplifying-reveal', 'is-simplify-finishing');
                const stage = body.querySelector(':scope > .math-steps-simplify-stage');
                if (stage) {
                    const oldLayer = stage.querySelector(':scope > .math-steps-simplify-old');
                    if (oldLayer) {
                        const frag = document.createDocumentFragment();
                        while (oldLayer.firstChild) {
                            const node = oldLayer.firstChild;
                            if (node.nodeType === 1 && node.dataset && node.dataset.restoreProseClass === '1') {
                                node.classList.add('math-steps-prose');
                                delete node.dataset.restoreProseClass;
                            }
                            frag.appendChild(node);
                        }
                        stage.replaceWith(frag);
                    } else {
                        stage.remove();
                    }
                }
            }
        }
        window.cancelMathStepsSimplifyReveal = cancelMathStepsSimplifyReveal;

        function computeMathStepsSimplifyFeather(stageH) {
            return Math.max(64, Math.min(128, Math.round(Math.max(76, stageH) * 0.34)));
        }

        function applyMathStepsSimplifyWaveVars(info) {
            if (!info || !info.stage || !info.stage.isConnected) return;
            const stageH = Math.max(info.oldContentH || 76, info.newContentH || 0, 76);
            const feather = computeMathStepsSimplifyFeather(stageH);
            const p = Math.max(0, Math.min(1, info.revealP));
            const waveY = -feather * 0.55 + p * (stageH + feather * 1.10);
            info.stage.style.setProperty('--feather-px', `${feather}px`);
            info.stage.style.setProperty('--wave-y', `${waveY.toFixed(1)}px`);
            info.stage.style.setProperty('--pill-y', `${Math.max(10, info.pillY).toFixed(1)}px`);
            if (info.finishing && info.newContentH > 0) {
                const fromH = Math.max(info.oldContentH || 76, info.newContentH, 76);
                const toH = Math.max(48, info.newContentH);
                if (fromH > toH + 1) {
                    const startP = info.finishStartP || 0;
                    const t = Math.max(0, Math.min(1, (p - startP) / Math.max(0.05, 1 - startP)));
                    const ease = t * t * (3 - 2 * t);
                    const curH = fromH + (toH - fromH) * ease;
                    info.stage.style.height = `${curH.toFixed(1)}px`;
                }
            }
            return { stageH, feather, waveY };
        }

        function completeMathStepsSimplifyStage(root, info) {
            if (!info || info.completed) return;
            info.completed = true;
            if (info.finishTimer) {
                window.clearTimeout(info.finishTimer);
                info.finishTimer = null;
            }
            if (info.animRafId) {
                window.cancelAnimationFrame(info.animRafId);
                info.animRafId = null;
            }
            mathStepsSimplifyStages.delete(root);
            const body = root ? root.querySelector('.math-steps-body') : null;
            if (body) {
                body.classList.remove('is-simplifying-reveal', 'is-simplify-finishing');
                // Promote live DOM nodes from newLayer directly into body so MathJax and SVG nodes are never rebuilt.
                if (info.stage && info.stage.isConnected && info.newLayer && info.newLayer.firstChild) {
                    info.newLayer.querySelectorAll('.math-steps-stream-pending').forEach((n) => {
                        try { n.remove(); } catch (e) {}
                    });
                    info.newLayer.querySelectorAll('.math-steps-stream-block-in').forEach((n) => {
                        n.classList.remove('math-steps-stream-block-in');
                        n.style.animationDelay = '';
                    });
                    const frag = document.createDocumentFragment();
                    while (info.newLayer.firstChild) {
                        frag.appendChild(info.newLayer.firstChild);
                    }
                    info.stage.replaceWith(frag);
                }
            }
            const cb = info.onFinishDone;
            info.onFinishDone = null;
            if (typeof cb === 'function') cb();
        }

        function ensureMathStepsSimplifyAnimLoop(root, info) {
            if (!info || info.aborted || info.completed || info.animRafId || !info.stage.isConnected) return;
            info.lastFrameAt = 0;
            const tick = (now) => {
                info.animRafId = null;
                if (info.aborted || info.completed || !info.stage.isConnected) return;
                const dt = info.lastFrameAt ? Math.max(0.004, Math.min(0.05, (now - info.lastFrameAt) / 1000)) : 0.016;
                info.lastFrameAt = now;

                const diff = info.targetP - info.revealP;
                if (Math.abs(diff) > 0.001) {
                    const rate = info.finishing ? 7.5 : 5.5;
                    let step = diff * (1 - Math.exp(-rate * dt));
                    if (info.finishing) {
                        const minFloor = dt * 1.45;
                        if (step < minFloor) step = Math.min(diff, minFloor);
                    }
                    info.revealP = Math.max(0, Math.min(1, info.revealP + step));
                } else {
                    info.revealP = info.targetP;
                }

                const stageH = Math.max(info.oldContentH || 76, info.newContentH || 0, 76);
                const feather = computeMathStepsSimplifyFeather(stageH);
                const waveY = -feather * 0.55 + info.revealP * (stageH + feather * 1.10);
                const remainingBelow = stageH - waveY;
                const defaultPillY = Math.max(12, Math.min(Math.round(stageH * 0.34), 92));
                if (info.targetP <= 0) {
                    info.targetPillY = defaultPillY;
                } else {
                    info.targetPillY = Math.max(12, Math.min(Math.max(12, stageH - 42), waveY + 18));
                    const shouldHidePill = info.finishing
                        || (!info.allSteps && (info.revealP > 0.70 || remainingBelow < 52));
                    if (shouldHidePill) {
                        info.stage.classList.add('is-pill-hidden');
                    }
                }
                const pillDiff = info.targetPillY - info.pillY;
                if (Math.abs(pillDiff) > 0.25) {
                    info.pillY += pillDiff * (1 - Math.exp(-8.0 * dt));
                } else {
                    info.pillY = info.targetPillY;
                }
                applyMathStepsSimplifyWaveVars(info);

                if (info.finishing && info.revealP >= 0.996) {
                    info.revealP = 1;
                    applyMathStepsSimplifyWaveVars(info);
                    completeMathStepsSimplifyStage(root, info);
                    return;
                }
                if (Math.abs(info.targetP - info.revealP) > 0.001 || Math.abs(info.targetPillY - info.pillY) > 0.3 || info.finishing) {
                    info.animRafId = window.requestAnimationFrame(tick);
                }
            };
            info.animRafId = window.requestAnimationFrame(tick);
        }

        function startMathStepsSimplifyReveal(root, allSteps, mode = 'simplify') {
            if (!root) return null;
            cancelMathStepsSimplifyReveal(root);
            const body = root.querySelector('.math-steps-body');
            if (!body) return null;
            const isWhy = mode === 'why';
            const reduced = typeof mathStepsReducedMotion === 'function' && mathStepsReducedMotion();
            const oldContentH = Math.max(76, body.offsetHeight || 0);
            const stage = document.createElement('div');
            stage.className = 'math-steps-simplify-stage' + (allSteps ? ' is-all' : '') + (isWhy ? ' is-why' : '');

            const oldLayer = document.createElement('div');
            oldLayer.className = 'math-steps-simplify-old';
            oldLayer.setAttribute('aria-hidden', 'true');
            const keepFx = [];
            while (body.firstChild) {
                const child = body.firstChild;
                if (child.nodeType === 1 && (child.classList.contains('math-steps-tap-fx')
                    || child.classList.contains('math-steps-tap-badge')
                    || child.classList.contains('math-steps-tap-ripple'))) {
                    keepFx.push(child);
                    body.removeChild(child);
                } else {
                    if (child.nodeType === 1 && child.classList.contains('math-steps-prose')) {
                        child.classList.remove('math-steps-prose');
                        child.dataset.restoreProseClass = '1';
                    }
                    oldLayer.appendChild(child);
                }
            }

            const newLayer = document.createElement('div');
            newLayer.className = 'math-steps-simplify-new';

            const statusFloat = document.createElement('div');
            statusFloat.className = 'math-steps-simplify-status-float';
            const pillIcon = isWhy ? 'fa-circle-question' : 'fa-wand-magic-sparkles';
            const pillDefaultText = isWhy
                ? (allSteps ? '全ステップに理由を追加しています…' : '理由を追加しています…')
                : (allSteps ? '全ステップをやさしくしています…' : 'やさしくしています…');
            statusFloat.innerHTML = '<div class="math-steps-simplify-pill">'
                + `<i class="fas ${pillIcon}" aria-hidden="true"></i>`
                + `<span class="math-steps-simplify-pill-text">${pillDefaultText}</span>`
                + '</div>';

            stage.appendChild(oldLayer);
            stage.appendChild(newLayer);
            stage.appendChild(statusFloat);
            body.appendChild(stage);
            keepFx.forEach((fx) => body.appendChild(fx));
            body.classList.add('is-simplifying-reveal');

            const initialPillY = Math.max(12, Math.min(Math.round(oldContentH * 0.34), 92));
            const info = {
                stage,
                oldLayer,
                newLayer,
                statusFloat,
                pillText: statusFloat.querySelector('.math-steps-simplify-pill-text'),
                allSteps: !!allSteps,
                mode: isWhy ? 'why' : 'simplify',
                reduced,
                oldContentH,
                newContentH: 0,
                revealP: 0,
                targetP: 0,
                pillY: initialPillY,
                targetPillY: initialPillY,
                lastRenderedMd: '',
                lastRenderedBody: '',
                lastPendingKind: '',
                lastBlockCount: 0,
                finishStartP: 0,
                startedAt: Date.now(),
                lastFrameAt: 0,
                finishTimer: null,
                rafId: null,
                animRafId: null,
                finishing: false,
                completed: false,
                onFinishDone: null,
                aborted: false
            };
            applyMathStepsSimplifyWaveVars(info);
            mathStepsSimplifyStages.set(root, info);
            if (!reduced) {
                // Force initial unblurred layout paint before triggering the slow blur fade-in.
                try { void stage.offsetHeight; } catch (e) {}
                info.rafId = window.requestAnimationFrame(() => {
                    info.rafId = null;
                    if (!info.aborted && stage.isConnected) stage.classList.add('is-blurred');
                });
            } else {
                stage.classList.add('is-blurred');
            }
            return info;
        }

        function extractMathStepsSimplifyPreview(rawText) {
            const extracted = extractCompletedMathStepsStreamText(rawText);
            if (!extracted.completedText) {
                return { body: '', title: '', partCount: 0, pendingKind: extracted.pendingKind };
            }
            const parsed = parseMathSteps(extracted.completedText);
            if (parsed.steps.length) {
                // Once step 2 starts streaming, step 1 is complete; don't show step 2's pending badge under step 1.
                const step1Pending = parsed.steps.length >= 2 ? '' : extracted.pendingKind;
                return {
                    body: parsed.steps[0].body || '',
                    title: parsed.steps[0].title || '',
                    partCount: parsed.steps.length,
                    pendingKind: step1Pending
                };
            }
            // Fallback when model streams easy body without leading `## ステップ 1` yet:
            const stripped = extracted.completedText.replace(/^\s{0,3}#{1,6}\s*(?:ステップ|Step)\s*\d+[^\n]*\n?/i, '').trim();
            if (!stripped || /^\s{0,3}#{1,6}\s*(?:ステップ|Step)/i.test(stripped)) {
                return { body: '', title: '', partCount: 0, pendingKind: extracted.pendingKind };
            }
            return { body: stripped, title: '', partCount: 1, pendingKind: extracted.pendingKind };
        }

        // Incrementally updates newLayer while preserving unchanged section DOM (and live MathJax/SVGs).
        function patchMathStepsSimplifyNewLayer(info, markdown, pendingKind, animateNewBlocks) {
            if (!info || !info.newLayer) return;
            const rawText = String(markdown || '').trim();
            const pending = String(pendingKind || '');
            const renderKey = `${rawText}\n__pending__:${pending}`;
            if (renderKey === info.lastRenderedMd) return;

            const normalizedText = (typeof window.normalizeMathStepSlashFractions === 'function')
                ? window.normalizeMathStepSlashFractions(rawText)
                : rawText;
            const sections = (typeof parseMathStepSections === 'function') ? parseMathStepSections(normalizedText) : null;
            const pendingHtml = pending ? buildMathStepsPendingPlaceholderHtml(pending) : '';
            const existingProse = info.newLayer.querySelector(':scope > .math-steps-prose');
            const existingSectionsWrap = existingProse ? existingProse.querySelector(':scope > .math-steps-sections') : null;

            if (sections && sections.length && existingProse && existingSectionsWrap) {
                const icons = { explain: 'fa-comment-dots', calc: 'fa-pen', answer: 'fa-check-circle' };
                const existingNodes = Array.from(existingSectionsWrap.querySelectorAll(':scope > .math-steps-sec'));
                const changedSections = [];
                sections.forEach((sec, idx) => {
                    const sig = `${sec.kind}\u0000${sec.label}\u0000${sec.body}`;
                    const prevEl = existingNodes[idx];
                    if (prevEl && prevEl.dataset.secSig === sig) {
                        return;
                    }
                    const secEl = document.createElement('section');
                    secEl.className = `math-steps-sec math-steps-sec-${sec.kind}`;
                    secEl.setAttribute('data-sec-kind', sec.kind);
                    secEl.dataset.secSig = sig;
                    const icon = icons[sec.kind] || 'fa-comment-dots';
                    secEl.innerHTML = `<div class="math-steps-sec-head"><i class="fas ${icon}" aria-hidden="true"></i>`
                        + `<span class="math-steps-sec-label">${escapeHtml(sec.label)}</span></div>`
                        + `<div class="math-steps-sec-body">${sanitizeMarkdownHtml(sec.body)}</div>`;
                    if (prevEl) {
                        const oldSvg = new Map();
                        prevEl.querySelectorAll('.mathsvg-render[data-svg-key]').forEach((el) => {
                            const k = el.getAttribute('data-svg-key');
                            if (k && !oldSvg.has(k)) oldSvg.set(k, el);
                        });
                        secEl.querySelectorAll('.mathsvg-render[data-svg-key]').forEach((fresh) => {
                            const old = oldSvg.get(fresh.getAttribute('data-svg-key'));
                            if (old) fresh.replaceWith(old);
                        });
                        prevEl.replaceWith(secEl);
                    } else {
                        if (animateNewBlocks && !info.reduced) {
                            secEl.classList.add('math-steps-stream-block-in');
                        }
                        existingSectionsWrap.appendChild(secEl);
                    }
                    changedSections.push({ el: secEl, body: sec.body });
                });
                for (let i = existingNodes.length - 1; i >= sections.length; i -= 1) {
                    try { existingNodes[i].remove(); } catch (e) {}
                }
                existingProse.querySelectorAll(':scope > .math-steps-stream-pending').forEach((n) => {
                    try { n.remove(); } catch (e) {}
                });
                if (pendingHtml) {
                    existingProse.insertAdjacentHTML('beforeend', pendingHtml);
                }
                changedSections.forEach((item) => {
                    try { queueMessageDecorations(item.el, item.body); } catch (e) {}
                });
                info.lastRenderedMd = renderKey;
                info.lastRenderedBody = rawText;
                info.lastPendingKind = pending;
                info.lastBlockCount = existingProse.querySelectorAll('.math-steps-sec, .math-steps-plain > *, .math-steps-sec-body > *').length;
                return;
            }

            // If only pending badge disappeared and body text is identical, remove the badge in place without touching prose/MathJax!
            if (existingProse && rawText === info.lastRenderedBody) {
                existingProse.querySelectorAll(':scope > .math-steps-stream-pending').forEach((n) => {
                    try { n.remove(); } catch (e) {}
                });
                if (pendingHtml) {
                    existingProse.insertAdjacentHTML('beforeend', pendingHtml);
                }
                info.lastRenderedMd = renderKey;
                info.lastPendingKind = pending;
                return;
            }

            const oldSvg = new Map();
            info.newLayer.querySelectorAll('.mathsvg-render[data-svg-key]').forEach((el) => {
                const k = el.getAttribute('data-svg-key');
                if (k && !oldSvg.has(k)) oldSvg.set(k, el);
            });
            const prevCount = info.lastBlockCount;
            info.newLayer.innerHTML = `<div class="prose prose-invert text-sm break-words math-steps-prose">${renderMathStepsBodyHtml(rawText)}${pendingHtml}</div>`;
            if (sections && sections.length) {
                const renderedSecs = info.newLayer.querySelectorAll('.math-steps-sections > .math-steps-sec');
                sections.forEach((sec, idx) => {
                    if (renderedSecs[idx]) renderedSecs[idx].dataset.secSig = `${sec.kind}\u0000${sec.label}\u0000${sec.body}`;
                });
            }
            info.newLayer.querySelectorAll('.mathsvg-render[data-svg-key]').forEach((fresh) => {
                const old = oldSvg.get(fresh.getAttribute('data-svg-key'));
                if (old) fresh.replaceWith(old);
            });
            const blocks = info.newLayer.querySelectorAll('.math-steps-sec, .math-steps-plain > *, .math-steps-sec-body > *');
            if (animateNewBlocks && !info.reduced) {
                blocks.forEach((el, idx) => {
                    if (idx >= prevCount) {
                        el.classList.add('math-steps-stream-block-in');
                    }
                });
            }
            info.lastRenderedMd = renderKey;
            info.lastRenderedBody = rawText;
            info.lastPendingKind = pending;
            info.lastBlockCount = blocks.length;
            try { queueMessageDecorations(info.newLayer, rawText); } catch (e) {}
        }

        function updateMathStepsSimplifyReveal(root, info, rawStreamText, meta = {}) {
            if (!root || !info || info.aborted || info.completed || !info.stage.isConnected) return;
            if (info.pillText && meta.pillLabel) {
                info.pillText.textContent = meta.pillLabel;
            }
            const preview = extractMathStepsSimplifyPreview(rawStreamText);
            if (!preview.body) return;
            patchMathStepsSimplifyNewLayer(info, preview.body, preview.pendingKind, true);
            // Measure actual inner content height (grid items stretch to track height).
            const innerEl = info.newLayer.firstElementChild;
            const measuredNewH = Math.max(0, (innerEl ? innerEl.offsetHeight : info.newLayer.offsetHeight) || 0);
            if (measuredNewH > info.newContentH) info.newContentH = measuredNewH;
            const stageH = Math.max(info.oldContentH || 76, info.newContentH, 76);
            const feather = computeMathStepsSimplifyFeather(stageH);
            const rawTargetP = (info.newContentH + feather * 0.55) / (stageH + feather * 1.10);
            const clampedTarget = Math.min(0.92, Math.max(0.14, rawTargetP));
            info.targetP = Math.max(info.targetP, clampedTarget);
            info.stage.classList.add('is-revealing');
            if (info.reduced) {
                info.revealP = info.targetP;
                applyMathStepsSimplifyWaveVars(info);
            } else {
                ensureMathStepsSimplifyAnimLoop(root, info);
            }
            if (preview.partCount > 1) {
                const badgeEl = root.querySelector('.math-steps-badge');
                if (badgeEl) {
                    const prefix = info.mode === 'why' ? '理由を追加' : 'やさしい説明';
                    badgeEl.textContent = `${prefix} 1/${preview.partCount}+`;
                    badgeEl.hidden = false;
                }
            }
        }

        function finishMathStepsSimplifyReveal(root, info, finalBody, onComplete) {
            if (!root || !info || info.aborted || info.completed || !info.stage.isConnected) {
                if (typeof onComplete === 'function') onComplete();
                return;
            }
            if (finalBody) {
                patchMathStepsSimplifyNewLayer(info, finalBody, '', true);
                const innerEl = info.newLayer.firstElementChild;
                const measuredFinalH = Math.max(0, (innerEl ? innerEl.offsetHeight : info.newLayer.offsetHeight) || 0);
                if (measuredFinalH > 0) info.newContentH = measuredFinalH;
            }
            const body = root.querySelector('.math-steps-body');
            if (info.reduced) {
                info.onFinishDone = onComplete;
                completeMathStepsSimplifyStage(root, info);
                return;
            }
            if (body) body.classList.add('is-simplify-finishing');
            info.finishStartP = info.revealP;
            info.stage.classList.add('is-revealing', 'is-finishing', 'is-pill-hidden');
            info.finishing = true;
            info.targetP = 1;
            info.onFinishDone = onComplete;
            ensureMathStepsSimplifyAnimLoop(root, info);
            // Safety fallback in case rAF is throttled in a background tab.
            info.finishTimer = window.setTimeout(() => {
                info.finishTimer = null;
                completeMathStepsSimplifyStage(root, info);
            }, 720);
        }

