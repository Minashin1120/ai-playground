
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
        function mathStepsSimplifyErrorMessage(status, data) {
            const code = data && typeof data.error === 'string' ? data.error : '';
            if (code === 'too_many_steps') return 'これ以上ステップを増やせません';
            if (code === 'simplified_limit_reached') return 'やさしい説明の文字数上限に達しました';
            if (code === 'message_has_no_content') return '回答が保存された後に「もっとやさしく」を使えます';
            if (status === 409) return 'これ以上ステップを増やせません';
            return code || 'やさしい説明を作れませんでした';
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
            if (body) body.classList.remove('is-simplifying-reveal', 'is-simplify-finishing');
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

        function startMathStepsSimplifyReveal(root, allSteps) {
            if (!root) return null;
            cancelMathStepsSimplifyReveal(root);
            const body = root.querySelector('.math-steps-body');
            if (!body) return null;
            const reduced = typeof mathStepsReducedMotion === 'function' && mathStepsReducedMotion();
            const oldContentH = Math.max(76, body.offsetHeight || 0);
            const stage = document.createElement('div');
            stage.className = 'math-steps-simplify-stage' + (allSteps ? ' is-all' : '');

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
            statusFloat.innerHTML = '<div class="math-steps-simplify-pill">'
                + '<i class="fas fa-wand-magic-sparkles" aria-hidden="true"></i>'
                + `<span class="math-steps-simplify-pill-text">${allSteps ? '全ステップをやさしくしています…' : 'やさしくしています…'}</span>`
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
                reduced,
                oldContentH,
                newContentH: 0,
                revealP: 0,
                targetP: 0,
                pillY: initialPillY,
                targetPillY: initialPillY,
                lastRenderedMd: '',
                lastBlockCount: 0,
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
                return {
                    body: parsed.steps[0].body || '',
                    title: parsed.steps[0].title || '',
                    partCount: parsed.steps.length,
                    pendingKind: extracted.pendingKind
                };
            }
            // Fallback when model streams easy body without leading `## ステップ 1` yet:
            const stripped = extracted.completedText.replace(/^\s{0,3}#{1,6}\s*(?:ステップ|Step)\s*\d+[^\n]*\n?/i, '').trim();
            if (!stripped || /^\s{0,3}#{1,6}\s*(?:ステップ|Step)/i.test(stripped)) {
                return { body: '', title: '', partCount: 0, pendingKind: extracted.pendingKind };
            }
            return { body: stripped, title: '', partCount: 1, pendingKind: extracted.pendingKind };
        }

        function updateMathStepsSimplifyReveal(root, info, rawStreamText, meta = {}) {
            if (!root || !info || info.aborted || info.completed || !info.stage.isConnected) return;
            if (info.pillText && meta.pillLabel) {
                info.pillText.textContent = meta.pillLabel;
            }
            const preview = extractMathStepsSimplifyPreview(rawStreamText);
            if (!preview.body) return;
            const pendingHtml = preview.pendingKind ? buildMathStepsPendingPlaceholderHtml(preview.pendingKind) : '';
            const renderKey = `${preview.body}\n__pending__:${preview.pendingKind}`;
            if (renderKey !== info.lastRenderedMd) {
                info.lastRenderedMd = renderKey;
                const prevCount = info.lastBlockCount;
                info.newLayer.innerHTML = `<div class="prose prose-invert text-sm break-words math-steps-prose">${renderMathStepsBodyHtml(preview.body)}${pendingHtml}</div>`;
                const blocks = info.newLayer.querySelectorAll('.math-steps-sec, .math-steps-plain > *, .math-steps-sec-body > *');
                if (!info.reduced) {
                    blocks.forEach((el, idx) => {
                        if (idx >= prevCount) {
                            el.classList.add('math-steps-stream-block-in');
                        }
                    });
                }
                info.lastBlockCount = blocks.length;
                try { queueMessageDecorations(info.newLayer, preview.body); } catch (e) {}
            }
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
                    badgeEl.textContent = `やさしい説明 1/${preview.partCount}+`;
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
                info.newLayer.innerHTML = `<div class="prose prose-invert text-sm break-words math-steps-prose">${renderMathStepsBodyHtml(finalBody)}</div>`;
                if (!info.reduced) {
                    const blocks = info.newLayer.querySelectorAll('.math-steps-sec, .math-steps-plain > *');
                    blocks.forEach((el, idx) => {
                        if (idx >= info.lastBlockCount) {
                            el.classList.add('math-steps-stream-block-in');
                            el.style.animationDelay = `${Math.min(idx - info.lastBlockCount, 4) * 35}ms`;
                        }
                    });
                }
                try { queueMessageDecorations(info.newLayer, finalBody); } catch (e) {}
                const innerEl = info.newLayer.firstElementChild;
                const measuredFinalH = Math.max(0, (innerEl ? innerEl.offsetHeight : info.newLayer.offsetHeight) || 0);
                if (measuredFinalH > info.newContentH) info.newContentH = measuredFinalH;
            }
            const body = root.querySelector('.math-steps-body');
            if (info.reduced) {
                info.onFinishDone = onComplete;
                completeMathStepsSimplifyStage(root, info);
                return;
            }
            if (body) body.classList.add('is-simplify-finishing');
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
                ? { message_id: target.message_id, all_steps: true, stream: true, focus_step_index: prevSourceIndex }
                : { message_id: target.message_id, step_index: current.sourceIndex, stream: true };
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
            const stageInfo = !state.showAll ? startMathStepsSimplifyReveal(root, allSteps) : null;
            if (options && options.fromTap) {
                playMathStepsSimplifyTapEffect(root, options);
            }
            mathStepsStatus(
                root,
                allSteps
                    ? '全ステップを、やさしい説明に分けています…'
                    : 'このステップを、やさしい複数のステップに分けています…'
            );

            const applyFinalPayload = (data, resStatus) => {
                if (allSteps) {
                    const nextState = data ? normalizeMathStepsMessageState(data.math_steps_state || {}) : null;
                    const hasExpanded = nextState && nextState.expanded && Object.keys(nextState.expanded).length > 0;
                    if (!data || data.status !== 'ok' || !hasExpanded) {
                        throw new Error(mathStepsSimplifyErrorMessage(resStatus, data));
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
                    const counterEl = mathStepsRootCounterEl(root);
                    if (counterEl && !state.showAll) counterEl.textContent = `ステップ ${mathStepsTotalLabel(state)}`;
                    const finalBody = mathStepsStepMarkdown(state, state.current);
                    if (stageInfo && !stageInfo.aborted && !state.showAll) {
                        finishMathStepsSimplifyReveal(root, stageInfo, finalBody, () => {
                            paintMathStepsRoot(root);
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
                    rawParts = [{ title: current.title, body: data.text }];
                }
                if (!data || data.status !== 'ok' || !rawParts.length) {
                    throw new Error(mathStepsSimplifyErrorMessage(resStatus, data));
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
                const counterEl = mathStepsRootCounterEl(root);
                if (counterEl && !state.showAll) counterEl.textContent = `ステップ ${mathStepsTotalLabel(state)}`;
                const finalBody = mathStepsStepMarkdown(state, state.current);
                if (stageInfo && !stageInfo.aborted && !state.showAll) {
                    finishMathStepsSimplifyReveal(root, stageInfo, finalBody, () => {
                        paintMathStepsRoot(root);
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
                    throw new Error(mathStepsSimplifyErrorMessage(res.status, errData));
                }
                if (contentType.includes('application/x-ndjson') && res.body && typeof res.body.getReader === 'function') {
                    const reader = res.body.getReader();
                    const decoder = new TextDecoder();
                    let buf = '';
                    let accStreamText = '';
                    let finalEvent = null;
                    let lastRenderAt = 0;
                    const processLine = (line) => {
                        const trimmed = String(line || '').trim();
                        if (!trimmed) return;
                        let ev = null;
                        try { ev = JSON.parse(trimmed); } catch (e) { return; }
                        if (!ev || typeof ev !== 'object') return;
                        if (ev.type === 'delta' && typeof ev.content === 'string') {
                            if (!allSteps || ev.step_index === undefined || Number(ev.step_index) === prevSourceIndex) {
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
                            const pillLabel = tot > 0
                                ? `全ステップをやさしくしています… (${comp}/${tot})`
                                : '全ステップをやさしくしています…';
                            if (stageInfo) updateMathStepsSimplifyReveal(root, stageInfo, accStreamText, { pillLabel });
                        } else if (ev.type === 'done') {
                            finalEvent = ev;
                        } else if (ev.type === 'error') {
                            throw new Error(mathStepsSimplifyErrorMessage(Number(ev.status) || 502, ev));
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
                    if (!finalEvent) throw new Error('やさしい説明を作れませんでした');
                    applyFinalPayload(finalEvent, 200);
                    return;
                }
                const data = await res.json().catch(() => ({}));
                applyFinalPayload(data, res.status);
            }).catch((error) => {
                if (stageInfo) stageInfo.aborted = true;
                cancelMathStepsSimplifyReveal(root);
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
                fx.className = 'math-steps-tap-fx' + (allSteps ? ' is-all' : '');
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
                badge.className = 'math-steps-tap-badge' + (allSteps ? ' is-all' : '');
                badge.style.left = `${badgeX}px`;
                badge.style.top = `${badgeY}px`;
                badge.innerHTML = `<i class="fas fa-wand-magic-sparkles" aria-hidden="true"></i>${allSteps ? '全ステップをやさしく…' : 'もっとやさしく…'}`;
                body.appendChild(badge);

                const fxDuration = allSteps ? 1200 : 1000;
                setTimeout(() => { try { fx.remove(); } catch (e) {} }, fxDuration);
                setTimeout(() => { try { badge.remove(); } catch (e) {} }, 1180);
                setTimeout(() => {
                    try { body.classList.remove('is-tap-burst', 'is-all-burst'); } catch (e) {}
                }, allSteps ? 650 : 520);
            } catch (e) {}
        }
