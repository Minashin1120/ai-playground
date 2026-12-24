        // ------------------------------------------------------------------
        // 数学ステップ解説（math steps）
        // 出力は「## ステップ N 見出し」で区切られた Markdown。1ステップずつ表示し、
        // 進捗はサーバー（/api/math_steps/progress）へ保存する。
        // ```mathsvg フェンスは画像だけを描き、コードUIは出さない。
        // ------------------------------------------------------------------
        const MATH_STEPS_HEADING_RE = /^\s{0,3}#{1,6}\s*(?:ステップ|Step)\s*(\d+)\s*(.*)$/i;
        const MATH_STEPS_SUBHEADING_RE = /^\s{0,3}#{3,6}\s+(.+?)\s*#*\s*$/;
        const MATH_STEPS_PROBLEM_LABEL_RE = /^【([^】]{1,24})】\s*(.*)$/;
        const MATH_STEPS_PROBLEM_TOKEN_RE = /(?:大問|小問|問題|問|基礎問|演習|練習|例題|類題|発展|確認|チェック|\d|[（(][0-9a-zA-ZivxIVX]+[）)])/;
        const MATH_STEPS_MAX_SIMPLIFY_DEPTH = 4;
        const MATH_STEPS_DEFAULT_CONFIG = Object.freeze({
            basics: false,
            level: 'easy',
            step_size: 'normal',
            diagrams: 'auto',
            animation: true
        });
        const MATH_STEPS_PROGRESS_ROUTE = '/api/math_steps/progress';
        const MATH_STEPS_SIMPLIFY_ROUTE = '/api/math_steps/simplify';
        const MATH_STEPS_SVG_MAX_CHARS = 300000;
        const MATH_STEPS_MAX_EXPANDED_PER_STEP = 24;
        const MATH_STEPS_MAX_DISPLAY_STEPS = 120;
        const MATH_STEPS_LONG_PRESS_MS = 550;
        const mathStepsUiState = {
            master: false,
            enabled: false,
            config: Object.assign({}, MATH_STEPS_DEFAULT_CONFIG),
            loaded: false,
            modalBusy: false
        };
        // A rendered step root keeps its parsed step text in memory; the DOM only
        // holds the current step, so a reload/re-render rebuilds from the source.
        const mathStepsRootState = new WeakMap();
        const mathStepsTextByRoot = new WeakMap();
        const mathStepsProgressTimers = new WeakMap();
        const mathStepsProgressInFlight = new WeakSet();
        const mathStepsProgressPending = new WeakSet();

        function clampMathStepsIndex(value, max) {
            const n = Math.floor(Number(value));
            if (!Number.isFinite(n) || n < 0) return 0;
            const upper = Math.max(0, Number(max) || 0);
            return Math.min(n, upper);
        }

        function normalizeMathStepsConfig(value) {
            let raw = value;
            if (typeof raw === 'string') {
                try { raw = JSON.parse(raw); } catch (e) { raw = null; }
            }
            const src = (raw && typeof raw === 'object') ? raw : {};
            const level = ['easy', 'normal', 'detailed'].includes(String(src.level || '')) ? String(src.level) : MATH_STEPS_DEFAULT_CONFIG.level;
            const stepSize = ['small', 'normal', 'large'].includes(String(src.step_size || '')) ? String(src.step_size) : MATH_STEPS_DEFAULT_CONFIG.step_size;
            const diagrams = ['auto', 'off'].includes(String(src.diagrams || '')) ? String(src.diagrams) : MATH_STEPS_DEFAULT_CONFIG.diagrams;
            return {
                basics: src.basics === true,
                level,
                step_size: stepSize,
                diagrams,
                animation: src.animation !== false
            };
        }

        function clampMathStepsDepth(value, fallback = 1) {
            const n = Math.floor(Number(value));
            if (!Number.isFinite(n) || n < 1) return fallback;
            return Math.min(n, MATH_STEPS_MAX_SIMPLIFY_DEPTH);
        }

        // 「もっとやさしく」 replaces an original step with smaller easier steps.
        // The map is keyed by the original step index; a sub-step can be split again.
        function normalizeMathStepsExpanded(value) {
            const expanded = {};
            if (!value || typeof value !== 'object' || Array.isArray(value)) return expanded;
            Object.keys(value).forEach((key) => {
                if (!/^\d{1,4}$/.test(String(key))) return;
                const list = value[key];
                if (!Array.isArray(list)) return;
                const parts = [];
                list.slice(0, MATH_STEPS_MAX_EXPANDED_PER_STEP).forEach((item) => {
                    if (!item || typeof item !== 'object') return;
                    const body = typeof item.body === 'string' ? item.body : '';
                    if (!body.trim()) return;
                    const title = typeof item.title === 'string' ? item.title : '';
                    parts.push({
                        title: title.trim(),
                        body,
                        depth: clampMathStepsDepth(item.depth, 1)
                    });
                });
                if (parts.length) expanded[String(key)] = parts;
            });
            return expanded;
        }

        function normalizeMathStepsMessageState(value) {
            let raw = value;
            if (typeof raw === 'string') {
                try { raw = JSON.parse(raw); } catch (e) { raw = null; }
            }
            const src = (raw && typeof raw === 'object' && !Array.isArray(raw)) ? raw : {};
            const simplified = {};
            if (src.simplified && typeof src.simplified === 'object' && !Array.isArray(src.simplified)) {
                Object.keys(src.simplified).forEach((key) => {
                    const text = src.simplified[key];
                    if (typeof text === 'string' && text.trim()) simplified[String(key)] = text;
                });
            }
            return {
                current: clampMathStepsIndex(src.current, MATH_STEPS_MAX_DISPLAY_STEPS),
                max_reached: clampMathStepsIndex(src.max_reached, MATH_STEPS_MAX_DISPLAY_STEPS),
                simplified,
                expanded: normalizeMathStepsExpanded(src.expanded)
            };
        }

        function splitMathStepProblemLabel(rawTitle) {
            const full = String(rawTitle || '').trim();
            const match = full.match(MATH_STEPS_PROBLEM_LABEL_RE);
            if (match && MATH_STEPS_PROBLEM_TOKEN_RE.test(match[1])) {
                return { problemLabel: match[1].trim(), title: String(match[2] || '').trim() };
            }
            return { problemLabel: '', title: full };
        }
        window.splitMathStepProblemLabel = splitMathStepProblemLabel;

        // Flattens the original steps plus any saved replacements into the list the
        // reader navigates. Display index and source index differ after a split.
        function buildMathStepsDisplaySteps(originalSteps, expanded) {
            const out = [];
            const source = Array.isArray(originalSteps) ? originalSteps : [];
            const map = (expanded && typeof expanded === 'object') ? expanded : {};
            source.forEach((step) => {
                const parentMeta = splitMathStepProblemLabel(step.title || '');
                const parts = map[String(step.index)];
                if (Array.isArray(parts) && parts.length) {
                    parts.forEach((part, partIndex) => {
                        const partMeta = splitMathStepProblemLabel(part.title || '');
                        out.push({
                            index: out.length,
                            sourceIndex: step.index,
                            partIndex,
                            partCount: parts.length,
                            depth: clampMathStepsDepth(part.depth, 1),
                            expanded: true,
                            problemLabel: partMeta.problemLabel || parentMeta.problemLabel,
                            title: partMeta.problemLabel ? partMeta.title : String(part.title || parentMeta.title || ''),
                            body: String(part.body || '')
                        });
                    });
                    return;
                }
                out.push({
                    index: out.length,
                    sourceIndex: step.index,
                    partIndex: null,
                    partCount: 0,
                    depth: 0,
                    expanded: false,
                    problemLabel: parentMeta.problemLabel,
                    title: parentMeta.title,
                    body: step.body || ''
                });
            });
            if (out.length > MATH_STEPS_MAX_DISPLAY_STEPS) out.length = MATH_STEPS_MAX_DISPLAY_STEPS;
            return out;
        }

        // Splits on step headings only outside fenced code blocks.
        function parseMathSteps(text) {
            const source = String(text || '').replace(/\r\n?/g, '\n');
            const steps = [];
            const preamble = [];
            let current = null;
            let fence = null;
            const lines = source.split('\n');
            for (const line of lines) {
                if (!fence) {
                    const open = line.match(/^\s{0,3}(`{3,}|~{3,})(.*)$/);
                    if (open && !(open[1][0] === '`' && open[2].includes('`'))) {
                        fence = open[1];
                        (current ? current.body : preamble).push(line);
                        continue;
                    }
                    const heading = line.match(MATH_STEPS_HEADING_RE);
                    if (heading) {
                        if (current) steps.push(current);
                        current = {
                            index: steps.length,
                            number: Number(heading[1]) || (steps.length + 1),
                            title: String(heading[2] || '').trim(),
                            body: []
                        };
                        continue;
                    }
                } else {
                    const trimmed = line.trim();
                    if (trimmed.length >= fence.length && trimmed[0] === fence[0] && /^(`+|~+)$/.test(trimmed)) {
                        fence = null;
                    }
                }
                (current ? current.body : preamble).push(line);
            }
            if (current) steps.push(current);
            const normalized = steps.map((step, index) => ({
                index,
                number: step.number,
                title: step.title,
                body: step.body.join('\n').replace(/^\s*\n+/, '').replace(/\n+\s*$/, '')
            }));
            const preambleText = preamble.join('\n').trim();
            if (normalized.length && preambleText) {
                // Do not lose a title/intro the model wrote before the first heading.
                normalized[0].body = `${preambleText}\n\n${normalized[0].body}`.trim();
            }
            return {
                steps: normalized,
                preamble: preambleText,
                hasSteps: normalized.length > 0
            };
        }
        window.parseMathSteps = parseMathSteps;

        function mathStepsReducedMotion() {            try {
                return !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
            } catch (e) {
                return false;
            }
        }

        function classifyMathStepSectionHeading(rawHeading) {
            const label = String(rawHeading || '').replace(/^\*+|\*+$/g, '').replace(/[：:]\s*$/, '').trim();
            if (!label) return null;
            if (/^(?:最終的な?)?(?:答え|答えの確認|解答の確認|結論)(?:$|[\s（(：:・／/])/.test(label)) {
                return { kind: 'answer', label };
            }
            if (/^(?:ノートに書く(?:式|こと|手順|計算|証明)?|計算|途中式|式変形|式|書き直す式|証明|解答)(?:$|[\s（(：:・／/])/.test(label)) {
                return { kind: 'calc', label };
            }
            if (/^(?:説明|解説|考え方|ポイント|見取り図|方針|作戦|公式|例|具体例|確認|理由|メモ|おさらい|前提)(?:$|[\s（(：:・／/])/.test(label)) {
                return { kind: 'explain', label };
            }
            return null;
        }

        // Splits one step body into labeled UI cards (説明 / ノートに書く式 / 答え)
        // outside fenced code blocks. Returns null when no section heading is present.
        function parseMathStepSections(markdown) {
            const source = String(markdown || '').replace(/\r\n?/g, '\n');
            if (!source.trim()) return null;
            const sections = [];
            const leading = [];
            let current = null;
            let fence = null;
            for (const line of source.split('\n')) {
                if (!fence) {
                    const open = line.match(/^\s{0,3}(`{3,}|~{3,})(.*)$/);
                    if (open && !(open[1][0] === '`' && open[2].includes('`'))) {
                        fence = open[1];
                        (current ? current.lines : leading).push(line);
                        continue;
                    }
                    const sub = line.match(MATH_STEPS_SUBHEADING_RE);
                    const classified = sub ? classifyMathStepSectionHeading(sub[1]) : null;
                    if (classified) {
                        if (current) sections.push(current);
                        current = { kind: classified.kind, label: classified.label, lines: [] };
                        continue;
                    }
                } else {
                    const trimmed = line.trim();
                    if (trimmed.length >= fence.length && trimmed[0] === fence[0] && /^(`+|~+)$/.test(trimmed)) {
                        fence = null;
                    }
                }
                (current ? current.lines : leading).push(line);
            }
            if (current) sections.push(current);
            if (!sections.length) return null;
            const out = [];
            const leadBody = leading.join('\n').trim();
            let mergedLead = false;
            sections.forEach((sec) => {
                let body = sec.lines.join('\n').trim();
                if (!body) return;
                if (leadBody && !mergedLead) {
                    if (sec.kind === 'explain') {
                        body = `${leadBody}\n\n${body}`;
                        mergedLead = true;
                    } else {
                        out.push({ kind: 'explain', label: '説明', body: leadBody });
                        mergedLead = true;
                    }
                }
                out.push({ kind: sec.kind, label: sec.label, body });
            });
            if (leadBody && !mergedLead) out.push({ kind: 'explain', label: '説明', body: leadBody });
            return out.length ? out : null;
        }
        window.parseMathStepSections = parseMathStepSections;

        // Only the current step is drawn; keep the parsed text on the root.
        function renderMathStepsBodyHtml(markdown) {
            const rawText = String(markdown || '').trim();
            const text = (typeof window.normalizeMathStepSlashFractions === 'function')
                ? window.normalizeMathStepSlashFractions(rawText)
                : rawText;
            if (!text) return '<div class="math-steps-empty">このステップの本文を準備しています…</div>';
            const sections = parseMathStepSections(text);
            if (!sections) return `<div class="math-steps-plain">${sanitizeMarkdownHtml(text)}</div>`;
            const icons = { explain: 'fa-comment-dots', calc: 'fa-pen', answer: 'fa-check-circle' };
            return '<div class="math-steps-sections">' + sections.map((sec) => {
                const icon = icons[sec.kind] || 'fa-comment-dots';
                return `<section class="math-steps-sec math-steps-sec-${sec.kind}" data-sec-kind="${sec.kind}">`
                    + `<div class="math-steps-sec-head"><i class="fas ${icon}" aria-hidden="true"></i>`
                    + `<span class="math-steps-sec-label">${escapeHtml(sec.label)}</span></div>`
                    + `<div class="math-steps-sec-body">${sanitizeMarkdownHtml(sec.body)}</div>`
                    + `</section>`;
            }).join('') + '</div>';
        }

        // A mathsvg fence becomes an image only: no code header, preview or download UI.
        // Scripts/foreignObject/external references are dropped, and animation is
        // stripped when the reader asked for reduced motion (or turned it off).
        function sanitizeMathSvgMarkup(code) {
            const raw = String(code || '').trim();
            if (!raw || raw.length > MATH_STEPS_SVG_MAX_CHARS) return '';
            if (!/^<svg[\s>]/i.test(raw.replace(/^(?:<\?xml[\s\S]*?\?>\s*|<!--[\s\S]*?-->\s*|<!DOCTYPE[^>]*>\s*)*/i, ''))) return '';
            let doc = null;
            try {
                doc = new DOMParser().parseFromString(raw, 'image/svg+xml');
            } catch (e) {
                return '';
            }
            if (!doc || !doc.documentElement) return '';
            if (doc.querySelector('parsererror')) return '';
            const root = doc.documentElement;
            if (String(root.nodeName || '').toLowerCase() !== 'svg') return '';
            const stripMotion = mathStepsReducedMotion() || mathStepsUiState.config.animation === false;
            const blockedTags = new Set(['script', 'foreignobject', 'iframe', 'object', 'embed', 'image', 'video', 'audio']);
            const motionTags = new Set(['animate', 'animatetransform', 'animatemotion', 'set', 'discard']);
            const walk = (node) => {
                if (!node || !node.childNodes) return;
                Array.from(node.childNodes).forEach((child) => {
                    if (child.nodeType === 1) {
                        const tag = String(child.nodeName || '').toLowerCase();
                        if (blockedTags.has(tag) || (stripMotion && motionTags.has(tag))) {
                            child.remove();
                            return;
                        }
                        if (tag === 'style') {
                            const css = child.textContent || '';
                            if (/@import|url\(\s*["']?\s*(?:https?:)?\/\//i.test(css)) {
                                child.remove();
                                return;
                            }
                            if (stripMotion && /@keyframes|animation/i.test(css)) {
                                child.remove();
                                return;
                            }
                        }
                        Array.from(child.attributes || []).forEach((attr) => {
                            const name = String(attr.name || '').toLowerCase();
                            const value = String(attr.value || '');
                            if (name.startsWith('on')) {
                                child.removeAttribute(attr.name);
                                return;
                            }
                            if ((name === 'href' || name === 'xlink:href') && !/^#/.test(value.trim())) {
                                child.removeAttribute(attr.name);
                            }
                            if (stripMotion && /animation(-name|-duration|-iteration-count)?$/.test(name)) {
                                child.removeAttribute(attr.name);
                            }
                            if (name === 'style' && /url\(\s*["']?\s*(?:https?:)?\/\//i.test(value)) {
                                child.removeAttribute(attr.name);
                            }
                        });
                        walk(child);
                    }
                });
            };
            walk(root);
            let serialized = '';
            try {
                serialized = new XMLSerializer().serializeToString(root);
            } catch (e) {
                return '';
            }
            if (!/^<svg[\s>]/i.test(serialized)) return '';
            return serialized;
        }

        function buildMathSvgRenderHtml(code) {
            const markup = sanitizeMathSvgMarkup(code);
            if (!markup) return '';
            let next = markup.replace(/<svg\b([^>]*)>/i, (tag, attrs) => {
                let a = attrs;
                if (!/\sxmlns\s*=/i.test(a)) a = ` xmlns="http://www.w3.org/2000/svg"${a}`;
                if (/\bxlink:/i.test(markup) && !/\sxmlns:xlink\s*=/i.test(a)) a = ` xmlns:xlink="http://www.w3.org/1999/xlink"${a}`;
                return `<svg${a}>`;
            });
            const src = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(next)}`;
            const key = hashString(markup);
            return `<span class="mathsvg-render" data-svg-key="${escapeHtml(key)}"><img src="${src}" alt="図" loading="lazy" decoding="async"></span>`;
        }
        window.buildMathSvgRenderHtml = buildMathSvgRenderHtml;

        function mathStepsStateAttr(state) {
            try {
                return escapeHtml(JSON.stringify(state || {}));
            } catch (e) {
                return '';
            }
        }

        function mathStepsStepMarkdown(state, index) {
            const step = state.steps[index];
            if (!step) return '';
            if (step.expanded) return step.body;
            const simplified = state.simplified ? state.simplified[String(step.sourceIndex)] : '';
            const useOriginal = state.showOriginal && state.showOriginal.has(index);
            return (simplified && !useOriginal) ? simplified : step.body;
        }

        // An expanded step or a legacy simplified step can both be restored.
        function mathStepsCanRestore(state, index) {
            const step = state.steps[index];
            if (!step) return false;
            if (step.expanded) return true;
            const simplified = state.simplified ? state.simplified[String(step.sourceIndex)] : '';
            return !!(simplified && !state.showOriginal.has(index));
        }

        function mathStepsTotalLabel(state) {
            const total = state.steps.length;
            return `${state.current + 1} / ${total}${state.streaming ? '+' : ''}`;
        }

        function mathStepsPendingNext(state) {
            return !!state.streaming && state.current >= state.steps.length - 1;
        }

        function mathStepsBadgeText(step) {
            if (!step || !step.expanded) return '';
            const lv = step.depth >= 2 ? ` Lv.${step.depth}` : '';
            const pos = step.partCount > 1 ? ` ${(step.partIndex || 0) + 1}/${step.partCount}` : '';
            return `やさしい説明${lv}${pos}`;
        }

        function buildMathStepsAllBodyHtml(state) {
            return `<div class="math-steps-all-list">` + state.steps.map((item, idx) => {
                const md = mathStepsStepMarkdown(state, idx);
                const activeClass = idx === state.current ? ' is-current' : '';
                const label = `ステップ ${idx + 1}`;
                const problemBadgeHtml = item.problemLabel ? `<span class="math-steps-problem-badge">${escapeHtml(item.problemLabel)}</span>` : '';
                const badge = mathStepsBadgeText(item);
                const badgeHtml = badge ? `<span class="math-steps-badge">${escapeHtml(badge)}</span>` : '';
                const titleHtml = item.title ? `<span class="math-steps-all-title">${escapeHtml(item.title)}</span>` : '';
                return `<div class="math-steps-all-item${activeClass}" data-step-index="${idx}">`
                    + `<button type="button" class="math-steps-all-head" data-math-steps-action="jump" data-step-index="${idx}" title="このステップを1つずつ表示で開く">`
                    + `<span class="math-steps-all-num">${label}</span>${problemBadgeHtml}${badgeHtml}${titleHtml}<span class="math-steps-all-jump">ここから</span>`
                    + `</button>`
                    + `<div class="prose prose-invert text-sm break-words math-steps-prose">${renderMathStepsBodyHtml(md)}</div>`
                    + `</div>`;
            }).join('') + `</div>`;
        }

        function buildMathStepsHtml(text, opts = {}) {
            const parsed = parseMathSteps(text);
            if (!parsed.steps.length) return '';
            const incoming = normalizeMathStepsMessageState(opts.state || {});
            const originalSteps = parsed.steps;
            const steps = buildMathStepsDisplaySteps(originalSteps, incoming.expanded);
            const state = {
                originalSteps,
                expanded: Object.assign({}, incoming.expanded),
                steps,
                current: clampMathStepsIndex(opts.current !== undefined ? opts.current : incoming.current, steps.length - 1),
                maxReached: Math.max(incoming.max_reached, incoming.current),
                simplified: Object.assign({}, incoming.simplified),
                showOriginal: new Set(),
                showAll: !!opts.showAll,
                streaming: !!opts.streaming
            };
            const step = state.steps[state.current];
            const markdown = mathStepsStepMarkdown(state, state.current);
            const simplifiedActive = mathStepsCanRestore(state, state.current);
            const pendingNext = mathStepsPendingNext(state);
            const isLast = state.current >= state.steps.length - 1;
            const nextLabel = (isLast && !pendingNext) ? '完了' : (pendingNext ? '次のステップを準備中…' : 'わかった、次へ');
            const nextDisabled = pendingNext || (isLast && !pendingNext);
            const messageId = opts.messageId !== undefined && opts.messageId !== null ? String(opts.messageId) : '';
            const jobId = opts.jobId !== undefined && opts.jobId !== null ? String(opts.jobId) : '';
            const showToggle = state.steps.length > 1;
            const counterText = state.showAll
                ? `全 ${state.steps.length}${state.streaming ? '+' : ''} ステップ`
                : `ステップ ${mathStepsTotalLabel(state)}`;
            const bodyInnerHtml = state.showAll
                ? buildMathStepsAllBodyHtml(state)
                : `<div class="prose prose-invert text-sm break-words math-steps-prose">${renderMathStepsBodyHtml(markdown)}</div>`
                    + (simplifiedActive ? '<button type="button" class="math-steps-restore" data-math-steps-action="restore">元の説明に戻す</button>' : '');
            const attrs = [
                'data-math-steps-root="1"',
                `data-current="${state.current}"`,
                `data-max-reached="${state.maxReached}"`,
                `data-total="${state.steps.length}"`,
                `data-show-all="${state.showAll ? '1' : '0'}"`,
                `data-streaming="${state.streaming ? '1' : '0'}"`,
                messageId ? `data-message-id="${escapeHtml(messageId)}"` : '',
                jobId ? `data-job-id="${escapeHtml(jobId)}"` : '',
                `data-math-steps-state="${mathStepsStateAttr({ current: incoming.current, max_reached: incoming.max_reached, simplified: incoming.simplified, expanded: incoming.expanded })}"`
            ].filter(Boolean).join(' ');
            const problemLabelText = state.showAll ? '' : (step.problemLabel || '');
            const badgeText = state.showAll ? '' : mathStepsBadgeText(step);
            const progressPct = state.showAll
                ? 100
                : Math.max(0, Math.min(100, Math.round(((state.current + 1) / Math.max(1, state.steps.length)) * 100)));
            return `<div class="math-steps content-area" role="group" aria-label="数学ステップ解説" ${attrs}>`
                + `<div class="math-steps-header"><span class="math-steps-counter">${counterText}</span>`
                + `<span class="math-steps-problem-badge"${problemLabelText ? '' : ' hidden'}>${escapeHtml(problemLabelText)}</span>`
                + `<span class="math-steps-badge"${badgeText ? '' : ' hidden'}>${escapeHtml(badgeText)}</span>`
                + `<span class="math-steps-title">${state.showAll ? '' : escapeHtml(step.title || '')}</span>`
                + (showToggle ? `<button type="button" class="math-steps-toggle-all" data-math-steps-action="toggle-all" aria-pressed="${state.showAll ? 'true' : 'false'}">${state.showAll ? '1つずつ' : 'すべて表示'}</button>` : '')
                + `</div>`
                + `<div class="math-steps-progress" aria-hidden="true"><div class="math-steps-progress-fill" style="width:${progressPct}%"></div></div>`
                + `<div class="math-steps-body" data-step-index="${state.current}" aria-live="polite">${bodyInnerHtml}</div>`
                + `<div class="math-steps-actions"${state.showAll ? ' style="display:none"' : ''}>`
                + `<button type="button" class="math-steps-next" data-math-steps-action="next"${nextDisabled ? ' disabled aria-disabled="true"' : ''}>${escapeHtml(nextLabel)}</button>`
                + `<div class="math-steps-sub-actions">`
                + `<button type="button" class="math-steps-prev" data-math-steps-action="prev"${state.current <= 0 ? ' disabled aria-disabled="true"' : ''}>前へ</button>`
                + `<button type="button" class="math-steps-restart" data-math-steps-action="restart"${state.current <= 0 ? ' disabled aria-disabled="true"' : ''}>最初から</button>`
                + `<button type="button" class="math-steps-simplify" data-math-steps-action="simplify"${state.streaming ? ' disabled aria-disabled="true"' : ''} title="タップで今のステップをやさしく／長押しで全ステップをやさしく"><i class="fas fa-wand-magic-sparkles" aria-hidden="true"></i>もっとやさしく</button>`
                + `</div></div>`
                + `<div class="math-steps-status" role="status" aria-live="polite"></div>`
                + `</div>`;
        }
        window.buildMathStepsHtml = buildMathStepsHtml;

        // Entry point used by buildAiMarkdownHtml (part21). Returns '' when the
        // answer has no step headings so the normal Markdown path is unchanged.
        function buildMathStepsBubbleHtml(text, opts = {}) {
            const parsed = parseMathSteps(text);
            if (!parsed.steps.length) return '';
            const mathSteps = opts.mathSteps || {};
            return buildMathStepsHtml(text, {
                state: mathSteps.state,
                messageId: mathSteps.messageId,
                jobId: mathSteps.jobId,
                streaming: !!mathSteps.streaming
            });
        }
        window.buildMathStepsBubbleHtml = buildMathStepsBubbleHtml;

        function mathStepsRootCounterEl(root) {
            return root ? root.querySelector('.math-steps-counter') : null;
        }

        function mathStepsStatus(root, message) {
            const el = root ? root.querySelector('.math-steps-status') : null;
            if (el) el.textContent = String(message || '');
        }

        function getMathStepsRootState(root) {
            if (!root) return null;
            let state = mathStepsRootState.get(root);
            if (state) return state;
            const bubble = root.closest ? root.closest('.message-bubble') : null;
            const messageId = root.getAttribute('data-message-id')
                || (bubble ? bubble.getAttribute('data-message-id') : '')
                || '';
            const jobId = root.getAttribute('data-job-id') || '';
            let text = mathStepsTextByRoot.get(root) || '';
            if (!text && messageId && typeof messageStore === 'object' && messageStore) {
                text = messageStore[messageId] || messageStore[String(messageId)] || '';
            }
            if (!text && typeof allMessages !== 'undefined' && Array.isArray(allMessages)) {
                const matched = allMessages.find((m) => m && (
                    (messageId && String(m.id) === String(messageId))
                    || (jobId && String(m.job_id || '') === String(jobId))
                ));
                if (matched && typeof matched.content === 'string') text = matched.content;
            }
            const parsed = parseMathSteps(text);
            if (!parsed.steps.length) return null;
            if (messageId && !root.getAttribute('data-message-id')) {
                root.setAttribute('data-message-id', String(messageId));
            }
            mathStepsTextByRoot.set(root, String(text || ''));
            const incoming = normalizeMathStepsMessageState(root.getAttribute('data-math-steps-state') || '');
            const originalSteps = parsed.steps;
            const steps = buildMathStepsDisplaySteps(originalSteps, incoming.expanded);
            state = {
                originalSteps,
                expanded: Object.assign({}, incoming.expanded),
                steps,
                current: clampMathStepsIndex(root.getAttribute('data-current'), steps.length - 1),
                maxReached: Math.max(incoming.max_reached, clampMathStepsIndex(root.getAttribute('data-max-reached'), steps.length - 1)),
                simplified: Object.assign({}, incoming.simplified),
                showOriginal: new Set(),
                showAll: root.getAttribute('data-show-all') === '1',
                streaming: root.getAttribute('data-streaming') === '1'
            };
            mathStepsRootState.set(root, state);
            return state;
        }

        // Re-renders only the current step body (or all steps when showAll is active).
        function paintMathStepsRoot(root, opts = {}) {
            const state = getMathStepsRootState(root);
            if (!root || !state || !state.steps.length) return;
            state.current = clampMathStepsIndex(state.current, state.steps.length - 1);
            if (state.steps.length <= 1) state.showAll = false;
            const step = state.steps[state.current];
            const counter = mathStepsRootCounterEl(root);
            if (counter) {
                counter.textContent = state.showAll
                    ? `全 ${state.steps.length}${state.streaming ? '+' : ''} ステップ`
                    : `ステップ ${mathStepsTotalLabel(state)}`;
            }
            const progressFill = root.querySelector('.math-steps-progress-fill');
            if (progressFill) {
                const progressPct = state.showAll
                    ? 100
                    : Math.max(0, Math.min(100, Math.round(((state.current + 1) / Math.max(1, state.steps.length)) * 100)));
                progressFill.style.width = `${progressPct}%`;
            }
            const problemBadgeEl = root.querySelector('.math-steps-problem-badge');
            if (problemBadgeEl) {
                const problemLabelText = state.showAll ? '' : (step.problemLabel || '');
                problemBadgeEl.textContent = problemLabelText;
                problemBadgeEl.hidden = !problemLabelText;
            }
            const badgeEl = root.querySelector('.math-steps-badge');
            if (badgeEl) {
                const badgeText = state.showAll ? '' : mathStepsBadgeText(step);
                badgeEl.textContent = badgeText;
                badgeEl.hidden = !badgeText;
            }
            const title = root.querySelector('.math-steps-title');
            if (title) title.textContent = state.showAll ? '' : (step.title || '');
            const header = root.querySelector('.math-steps-header');
            let toggleBtn = root.querySelector('.math-steps-toggle-all');
            if (state.steps.length > 1) {
                if (!toggleBtn && header) {
                    toggleBtn = document.createElement('button');
                    toggleBtn.type = 'button';
                    toggleBtn.className = 'math-steps-toggle-all';
                    toggleBtn.setAttribute('data-math-steps-action', 'toggle-all');
                    header.appendChild(toggleBtn);
                }
                if (toggleBtn) {
                    toggleBtn.textContent = state.showAll ? '1つずつ' : 'すべて表示';
                    toggleBtn.setAttribute('aria-pressed', state.showAll ? 'true' : 'false');
                }
            } else if (toggleBtn) {
                toggleBtn.remove();
            }
            const body = root.querySelector('.math-steps-body');
            const markdown = mathStepsStepMarkdown(state, state.current);
            const simplifiedActive = mathStepsCanRestore(state, state.current);
            const transitionSnapshot = (opts && opts.direction && typeof window.captureMathStepsOutgoingPane === 'function')
                ? window.captureMathStepsOutgoingPane(root, opts.direction, opts.releaseDx)
                : null;
            if (body) {
                const oldSvg = new Map();
                body.querySelectorAll('.mathsvg-render[data-svg-key]').forEach((el) => {
                    const key = el.getAttribute('data-svg-key');
                    if (key && !oldSvg.has(key)) oldSvg.set(key, el);
                });
                body.setAttribute('data-step-index', String(state.current));
                body.innerHTML = state.showAll
                    ? buildMathStepsAllBodyHtml(state)
                    : `<div class="prose prose-invert text-sm break-words math-steps-prose">${renderMathStepsBodyHtml(markdown)}</div>`
                        + (simplifiedActive ? '<button type="button" class="math-steps-restore" data-math-steps-action="restore">元の説明に戻す</button>' : '');
                body.querySelectorAll('.mathsvg-render[data-svg-key]').forEach((fresh) => {
                    const old = oldSvg.get(fresh.getAttribute('data-svg-key'));
                    if (old) fresh.replaceWith(old);
                });
                const decorSource = state.showAll
                    ? state.steps.map((_, idx) => mathStepsStepMarkdown(state, idx)).join('\n\n')
                    : markdown;
                try { queueMessageDecorations(body, decorSource); } catch (e) {}
            }
            const actionsWrap = root.querySelector('.math-steps-actions');
            if (actionsWrap) actionsWrap.style.display = state.showAll ? 'none' : '';
            const pendingNext = mathStepsPendingNext(state);
            const isLast = state.current >= state.steps.length - 1;
            const next = root.querySelector('.math-steps-next');
            if (next) {
                next.textContent = (isLast && !pendingNext) ? '完了' : (pendingNext ? '次のステップを準備中…' : 'わかった、次へ');
                const disabled = pendingNext || (isLast && !pendingNext);
                next.disabled = disabled;
                next.setAttribute('aria-disabled', disabled ? 'true' : 'false');
            }
            const prev = root.querySelector('.math-steps-prev');
            if (prev) {
                const disabled = state.current <= 0;
                prev.disabled = disabled;
                prev.setAttribute('aria-disabled', disabled ? 'true' : 'false');
            }
            const restart = root.querySelector('.math-steps-restart');
            if (restart) {
                const disabled = state.current <= 0;
                restart.disabled = disabled;
                restart.setAttribute('aria-disabled', disabled ? 'true' : 'false');
            }
            const simplify = root.querySelector('.math-steps-simplify');
            if (simplify && !simplify.dataset.busy) {
                simplify.disabled = !!state.streaming;
                simplify.setAttribute('aria-disabled', state.streaming ? 'true' : 'false');
            }
            root.setAttribute('data-current', String(state.current));
            root.setAttribute('data-max-reached', String(state.maxReached));
            root.setAttribute('data-total', String(state.steps.length));
            root.setAttribute('data-show-all', state.showAll ? '1' : '0');
            root.setAttribute('data-streaming', state.streaming ? '1' : '0');
            state.renderedStep = state.current;
            state.renderedMarkdown = markdown;
            state.renderedShowAll = !!state.showAll;
            if (opts && opts.direction && typeof window.animateMathStepsTransition === 'function') {
                try { window.animateMathStepsTransition(root, opts.direction, transitionSnapshot); } catch (e) {}
            }
            if (typeof window.setActiveMathStepFromRoot === 'function') {
                window.setActiveMathStepFromRoot(root);
            }
        }

        function renderMathStepsInto(container, text, opts = {}) {
            if (!container) return false;
            const parsed = parseMathSteps(text);
            if (!parsed.steps.length) return false;
            const previousRoot = container.querySelector('.math-steps');
            const previousState = previousRoot ? getMathStepsRootState(previousRoot) : null;
            const incoming = normalizeMathStepsMessageState(opts.state || {});
            const state = previousState || {
                originalSteps: parsed.steps,
                expanded: Object.assign({}, incoming.expanded),
                steps: buildMathStepsDisplaySteps(parsed.steps, incoming.expanded),
                current: incoming.current,
                maxReached: incoming.max_reached,
                simplified: Object.assign({}, incoming.simplified),
                showOriginal: new Set(),
                showAll: false,
                streaming: !!opts.streaming
            };
            state.originalSteps = parsed.steps;
            state.expanded = state.expanded || {};
            state.steps = buildMathStepsDisplaySteps(state.originalSteps, state.expanded);
            state.streaming = opts.streaming === true;
            state.current = clampMathStepsIndex(state.current, state.steps.length - 1);
            state.maxReached = Math.max(state.maxReached, state.current);
            const previousMarkdown = previousRoot && previousState && !state.showAll && !previousState.renderedShowAll && previousState.renderedStep === state.current
                ? previousState.renderedMarkdown : null;
            const markdown = mathStepsStepMarkdown(state, state.current);
            const previousBody = previousRoot ? previousRoot.querySelector('.math-steps-body') : null;
            const keepBody = !!previousBody && previousMarkdown !== null && previousMarkdown === markdown;
            const html = buildMathStepsHtml(text, {
                state: { current: state.current, max_reached: state.maxReached, simplified: state.simplified, expanded: state.expanded },
                messageId: opts.mathSteps && opts.mathSteps.messageId !== undefined ? opts.mathSteps.messageId : undefined,
                jobId: opts.mathSteps && opts.mathSteps.jobId !== undefined ? opts.mathSteps.jobId : undefined,
                showAll: !!state.showAll,
                streaming: state.streaming
            });
            if (!html) return false;
            container.innerHTML = html;
            const root = container.querySelector('.math-steps');
            if (!root) return false;
            mathStepsRootState.set(root, state);
            mathStepsTextByRoot.set(root, String(text || ''));
            state.renderedStep = state.current;
            state.renderedMarkdown = markdown;
            const body = root.querySelector('.math-steps-body');
            if (keepBody && previousBody && body) {
                const oldSvg = new Map();
                previousBody.querySelectorAll('.mathsvg-render[data-svg-key]').forEach((el) => {
                    const key = el.getAttribute('data-svg-key');
                    if (key && !oldSvg.has(key)) oldSvg.set(key, el);
                });
                body.querySelectorAll('.mathsvg-render[data-svg-key]').forEach((fresh) => {
                    const old = oldSvg.get(fresh.getAttribute('data-svg-key'));
                    if (old) fresh.replaceWith(old);
                });
                body.replaceWith(previousBody);
            } else if (body) {
                try { queueMessageDecorations(body, markdown); } catch (e) {}
            }
            if (!opts.streaming && typeof window.setActiveMathStepFromRoot === 'function') {
                window.setActiveMathStepFromRoot(root);
            }
            return true;
        }
        window.renderMathStepsInto = renderMathStepsInto;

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

        // ------------------------------------------------------------------
        // ステップ操作（イベント委譲 + スワイプ共有ナビゲーション）
        // ------------------------------------------------------------------
        function navigateMathStepsStep(root, targetOrDelta, opts = {}) {
            const state = getMathStepsRootState(root);
            if (!state || !state.steps.length) return false;
            const prevIndex = state.current;
            const desired = opts && opts.relative
                ? prevIndex + Number(targetOrDelta || 0)
                : Number(targetOrDelta || 0);
            if (desired < 0 || desired > state.steps.length - 1) return false;
            const nextIndex = clampMathStepsIndex(desired, state.steps.length - 1);
            if (nextIndex === prevIndex && !opts.force) return false;
            state.current = nextIndex;
            state.maxReached = Math.max(state.maxReached, nextIndex);
            state.showAll = false;
            if (opts && opts.clearOriginal) state.showOriginal.clear();
            else state.showOriginal.delete(nextIndex);
            const direction = (opts && opts.direction)
                || (nextIndex > prevIndex ? 'next' : (nextIndex < prevIndex ? 'prev' : 'fade'));
            const statusMsg = (opts && opts.statusMessage)
                || (nextIndex < prevIndex
                    ? `ステップ ${nextIndex + 1} に戻りました`
                    : `ステップ ${nextIndex + 1} を表示しています`);
            mathStepsStatus(root, statusMsg);
            scheduleMathStepsProgress(root);
            paintMathStepsRoot(root, { direction, releaseDx: opts && opts.releaseDx });
            if (opts && opts.scrollToBubbleTop && typeof window.scrollMathStepsBubbleTop === 'function') {
                window.requestAnimationFrame(() => {
                    try { window.scrollMathStepsBubbleTop(root); } catch (e) {}
                });
            }
            return true;
        }
        window.navigateMathStepsStep = navigateMathStepsStep;

        function handleMathStepsAction(event) {
            const target = event && event.target;
            if (!target || !target.closest) return;
            const button = target.closest('[data-math-steps-action]');
            if (!button) {
                // In all-steps view, tapping anywhere on a step card opens that step one-by-one.
                const card = target.closest('.math-steps-all-item[data-step-index]');
                if (!card) return;
                if (target.closest('button, a, summary, input, textarea, select, .mathsvg-render, .mathsvg-repair-bar')) return;
                try {
                    const sel = window.getSelection ? window.getSelection() : null;
                    if (sel && String(sel.toString() || '').trim()) return;
                } catch (e) {}
                const cardRoot = card.closest('.math-steps');
                if (!cardRoot) return;
                const cardState = getMathStepsRootState(cardRoot);
                if (!cardState || !cardState.showAll) return;
                const idx = clampMathStepsIndex(card.getAttribute('data-step-index'), cardState.steps.length - 1);
                event.preventDefault();
                navigateMathStepsStep(cardRoot, idx, {
                    relative: false,
                    force: true,
                    direction: 'fade',
                    scrollToBubbleTop: true,
                    statusMessage: `ステップ ${idx + 1} を表示しています`,
                    source: 'card_jump'
                });
                return;
            }
            const root = button.closest('.math-steps');
            if (!root) return;
            const state = getMathStepsRootState(root);
            if (!state) return;
            const action = button.getAttribute('data-math-steps-action');
            if (action === 'simplify') {
                event.preventDefault();
                if (button.dataset.longPressHandled === '1') {
                    delete button.dataset.longPressHandled;
                    return;
                }
                requestMathStepsSimplify(root, button);
                return;
            }
            event.preventDefault();
            if (action === 'restore') {
                const current = state.steps[state.current];
                if (!current) return;
                if (current.expanded) {
                    // Collapse the whole split back to the original step and stay on it.
                    const first = state.steps.findIndex((step) => step.sourceIndex === current.sourceIndex);
                    delete state.expanded[String(current.sourceIndex)];
                    delete state.simplified[String(current.sourceIndex)];
                    state.steps = buildMathStepsDisplaySteps(state.originalSteps, state.expanded);
                    state.current = clampMathStepsIndex(first >= 0 ? first : 0, state.steps.length - 1);
                    state.maxReached = clampMathStepsIndex(state.maxReached, state.steps.length - 1);
                    state.showOriginal.delete(state.current);
                } else {
                    state.showOriginal.add(state.current);
                    delete state.simplified[String(current.sourceIndex)];
                }
                forgetMathStepsVariants(root, current.sourceIndex);
                mathStepsStatus(root, '元の説明に戻しました');
                scheduleMathStepsProgress(root);
                paintMathStepsRoot(root, { direction: 'fade' });
                return;
            }
            if (action === 'next') {
                navigateMathStepsStep(root, 1, { relative: true, scrollToBubbleTop: true, source: 'next' });
                return;
            }
            if (action === 'prev') {
                navigateMathStepsStep(root, -1, { relative: true, scrollToBubbleTop: true, source: 'prev' });
                return;
            }
            if (action === 'repair-diagram') {
                event.preventDefault();
                event.stopPropagation();
                if (button.dataset.busy === '1') return;
                const svgEl = button.closest('.mathsvg-render');
                if (!svgEl) return;
                if (typeof window.requestMathStepsRepairDiagram === 'function') {
                    window.requestMathStepsRepairDiagram(root, svgEl, button);
                }
                return;
            }
            if (action === 'toggle-all') {
                if (state.steps.length <= 1) return;
                const wasShowAll = !!state.showAll;
                state.showAll = !state.showAll;
                const focusIdx = state.current;
                mathStepsStatus(root, state.showAll ? '全ステップを表示しています' : `ステップ ${state.current + 1} を表示しています`);
                paintMathStepsRoot(root, { direction: 'fade' });
                if (!wasShowAll && state.showAll && typeof window.scrollMathStepsAllItem === 'function') {
                    window.requestAnimationFrame(() => {
                        window.requestAnimationFrame(() => {
                            try { window.scrollMathStepsAllItem(root, focusIdx); } catch (e) {}
                        });
                    });
                } else if (wasShowAll && !state.showAll && typeof window.scrollMathStepsBubbleTop === 'function') {
                    window.requestAnimationFrame(() => {
                        window.requestAnimationFrame(() => {
                            try { window.scrollMathStepsBubbleTop(root); } catch (e) {}
                        });
                    });
                }
                return;
            }
            if (action === 'jump') {
                const idx = clampMathStepsIndex(button.getAttribute('data-step-index'), state.steps.length - 1);
                navigateMathStepsStep(root, idx, {
                    relative: false,
                    force: true,
                    direction: 'fade',
                    scrollToBubbleTop: true,
                    statusMessage: `ステップ ${idx + 1} を表示しています`,
                    source: 'jump'
                });
                return;
            }
            if (action === 'restart') {
                navigateMathStepsStep(root, 0, {
                    relative: false,
                    clearOriginal: true,
                    scrollToBubbleTop: true,
                    statusMessage: '最初のステップに戻りました',
                    source: 'restart'
                });
            }
        }

        // ------------------------------------------------------------------
        // 設定（マスター / チャット既定値 / 歯車モーダル）
        // ------------------------------------------------------------------
        function mathStepsChip() {
            return get('enable-math-steps');
        }

        function setMathStepsEnabled(enabled, options = {}) {
            const next = !!enabled && mathStepsUiState.master;
            mathStepsUiState.enabled = next;
            const chip = mathStepsChip();
            if (chip && chip.checked !== next) chip.checked = next;
            if (typeof window.syncMathStepContextBar === 'function') {
                window.syncMathStepContextBar();
            }
            return next;
        }
        window.setMathStepsEnabled = setMathStepsEnabled;

        function applyMathStepsMaster(enabled) {
            mathStepsUiState.master = !!enabled;
            const container = get('math-steps-container');
            if (container) container.classList.toggle('hidden', !mathStepsUiState.master);
            if (!mathStepsUiState.master) setMathStepsEnabled(false, { persist: false });
        }

        function applyMathStepsSettings(data) {
            if (!data || typeof data !== 'object') return;
            mathStepsUiState.config = normalizeMathStepsConfig(
                Object.prototype.hasOwnProperty.call(data, 'math_steps_config')
                    ? data.math_steps_config
                    : mathStepsUiState.config
            );
            if (Object.prototype.hasOwnProperty.call(data, 'math_steps_enabled')) {
                applyMathStepsMaster(data.math_steps_enabled === true);
            }
            mathStepsUiState.loaded = true;
        }
        window.applyMathStepsSettings = applyMathStepsSettings;

        function applyMathStepsChatDefaults(data, useLast) {
            if (!data || typeof data !== 'object') return;
            applyMathStepsSettings(data);
            if (!mathStepsUiState.master) {
                setMathStepsEnabled(false, { persist: false });
                return;
            }
            const lastVal = Object.prototype.hasOwnProperty.call(data, 'last_math_steps') ? data.last_math_steps : undefined;
            const defaultValue = Object.prototype.hasOwnProperty.call(data, 'default_math_steps') ? data.default_math_steps : false;
            if (useLast && lastVal !== undefined && lastVal !== null) {
                setMathStepsEnabled(lastVal === true, { persist: false });
                return;
            }
            setMathStepsEnabled(defaultValue === true, { persist: false });
        }
        window.applyMathStepsChatDefaults = applyMathStepsChatDefaults;

        function collectMathStepsSendOption() {
            return !!(mathStepsUiState.master && mathStepsUiState.enabled);
        }
        window.collectMathStepsSendOption = collectMathStepsSendOption;

        function openMathStepsModal() {
            const modal = get('math-steps-config-modal');
            if (!modal) return;
            const config = normalizeMathStepsConfig(mathStepsUiState.config);
            if (get('math-steps-cfg-basics')) get('math-steps-cfg-basics').checked = config.basics;
            if (get('math-steps-cfg-level')) get('math-steps-cfg-level').value = config.level;
            if (get('math-steps-cfg-step-size')) get('math-steps-cfg-step-size').value = config.step_size;
            if (get('math-steps-cfg-diagrams')) get('math-steps-cfg-diagrams').value = config.diagrams;
            if (get('math-steps-cfg-animation')) get('math-steps-cfg-animation').checked = config.animation;
            const status = get('math-steps-config-status');
            if (status) status.textContent = '';
            if (typeof showModal === 'function') showModal('math-steps-config-modal');
            else modal.classList.remove('hidden');
            if (location.pathname !== '/math-steps') {
                try { history.pushState({ modal: 'math-steps' }, '', '/math-steps'); } catch (e) {}
            }
        }
        window.openMathStepsModal = openMathStepsModal;

        function closeMathStepsModal(skipHistory = false) {
            const modal = get('math-steps-config-modal');
            if (modal) {
                if (typeof hideModal === 'function') hideModal('math-steps-config-modal');
                else modal.classList.add('hidden');
            }
            if (!skipHistory && location.pathname === '/math-steps') {
                try { history.back(); } catch (e) {}
            }
        }
        window.closeMathStepsModal = closeMathStepsModal;

        async function saveMathStepsConfig() {
            if (mathStepsUiState.modalBusy) return;
            const config = normalizeMathStepsConfig({
                basics: !!(get('math-steps-cfg-basics') && get('math-steps-cfg-basics').checked),
                level: get('math-steps-cfg-level') ? get('math-steps-cfg-level').value : undefined,
                step_size: get('math-steps-cfg-step-size') ? get('math-steps-cfg-step-size').value : undefined,
                diagrams: get('math-steps-cfg-diagrams') ? get('math-steps-cfg-diagrams').value : undefined,
                animation: !!(get('math-steps-cfg-animation') && get('math-steps-cfg-animation').checked)
            });
            mathStepsUiState.modalBusy = true;
            const saveBtn = get('math-steps-config-save');
            if (saveBtn) saveBtn.disabled = true;
            const status = get('math-steps-config-status');
            if (status) status.textContent = '保存しています…';
            try {
                const res = await apiFetch(CHAT_CONFIG.urls.handleSettings, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ math_steps_config: config })
                });
                if (!res.ok) throw new Error('設定を保存できませんでした');
                mathStepsUiState.config = config;
                if (typeof userSettingsSnapshot === 'object' && userSettingsSnapshot) {
                    userSettingsSnapshot.math_steps_config = config;
                }
                // Browser-fast gets its system prompt from the bootstrap response.
                try { browserFastBootstrap = null; } catch (e) {}
                if (status) status.textContent = '保存しました';
                showToast('数学ステップの設定を保存しました', 'success', false);
                closeMathStepsModal();
            } catch (error) {
                if (status) status.textContent = '';
                showToast(error && error.message ? error.message : '設定を保存できませんでした', 'error', true);
            } finally {
                mathStepsUiState.modalBusy = false;
                if (saveBtn) saveBtn.disabled = false;
            }
        }
        window.saveMathStepsConfig = saveMathStepsConfig;

        // ------------------------------------------------------------------
        // PDF / コピー
        // ------------------------------------------------------------------
        function buildMathStepsPdfHtml(text, stateValue) {
            const parsed = parseMathSteps(text);
            if (!parsed.steps.length) return '';
            const state = normalizeMathStepsMessageState(stateValue);
            const steps = buildMathStepsDisplaySteps(parsed.steps, state.expanded);
            return steps.map((step) => {
                const simplified = step.expanded ? '' : state.simplified[String(step.sourceIndex)];
                const body = step.expanded ? step.body : ((simplified && simplified.trim()) ? simplified : step.body);
                const pdfHeadingLabel = step.problemLabel ? `【${pdfEscapeAttr(step.problemLabel)}】 ` : '';
                return `<div class="math-steps-pdf-step">`
                    + `<h3 class="math-steps-pdf-heading">ステップ ${step.index + 1}${pdfHeadingLabel || step.title ? ` ${pdfHeadingLabel}${pdfEscapeAttr(step.title)}` : ''}</h3>`
                    + `<div class="math-steps-pdf-body">${renderMathStepsBodyHtml(body)}</div>`
                    + ((step.expanded || (simplified && simplified.trim())) ? '<div class="math-steps-pdf-note">（やさしい説明）</div>' : '')
                    + `</div>`;
            }).join('');
        }
        window.buildMathStepsPdfHtml = buildMathStepsPdfHtml;

        function prepareMathStepsCopyText(text) {
            const source = String(text || '');
            if (!source) return source;
            const withoutMathSvg = (value) => String(value || '')
                .replace(/(`{3,}|~{3,})mathsvg[^\n]*\n[\s\S]*?\n\1[ \t]*(?=\n|$)/gi, '［図］\n')
                .replace(/(`{3,}|~{3,})(?:mathcalc|math[_-]calc)[^\n]*\n([\s\S]*?)\n\1[ \t]*(?=\n|$)/gi, (_, _fence, body) => (
                    (window.MathCalc && typeof window.MathCalc.toPlainText === 'function'
                        ? window.MathCalc.toPlainText(body)
                        : '［筆算］') + '\n'
                ));
            const parsed = parseMathSteps(source);
            if (!parsed.steps.length) return withoutMathSvg(source);
            const lines = [];
            parsed.steps.forEach((step) => {
                const title = step.title ? ` ${step.title}` : '';
                lines.push(`## ステップ ${step.index + 1}${title}`);
                lines.push('');
                lines.push(withoutMathSvg(step.body).trim());
                lines.push('');
            });
            return lines.join('\n').replace(/\n{3,}/g, '\n\n').trim();
        }
        window.prepareMathStepsCopyText = prepareMathStepsCopyText;

        // ------------------------------------------------------------------
        // 初期化
        // ------------------------------------------------------------------
        function initMathSteps() {
            const chip = mathStepsChip();
            if (chip) {
                chip.addEventListener('change', () => {
                    const turningOn = !!chip.checked;
                    if (turningOn) {
                        const turnedOff = [];
                        if (typeof canvasModeEnabled !== 'undefined' && canvasModeEnabled) {
                            try { syncCanvasModeUi(false); } catch (e) {}
                            turnedOff.push('Canvas');
                        }
                        if (typeof codingModeEnabled !== 'undefined' && codingModeEnabled) {
                            try { syncCodingModeUi(false); } catch (e) {}
                            turnedOff.push('Coding');
                        }
                        if (turnedOff.length) showToast(`${turnedOff.join('と')}をオフにしました`, 'info', false);
                    }
                    setMathStepsEnabled(turningOn, { persist: true });
                });
            }
            ['enable-canvas-mode', 'enable-coding-mode'].forEach((id) => {
                const el = get(id);
                if (!el) return;
                el.addEventListener('change', () => {
                    if (!el.checked || !mathStepsUiState.enabled) return;
                    setMathStepsEnabled(false, { persist: false });
                    showToast('数学ステップをオフにしました', 'info', false);
                });
            });
            let activeLongPressButton = null;
            let activeLongPressTimer = null;
            const cancelMathStepsLongPress = () => {
                if (activeLongPressTimer) {
                    clearTimeout(activeLongPressTimer);
                    activeLongPressTimer = null;
                }
                activeLongPressButton = null;
            };
            document.addEventListener('pointerdown', (event) => {
                const button = event.target && event.target.closest ? event.target.closest('.math-steps-simplify') : null;
                if (!button || button.disabled || button.dataset.busy === '1') return;
                if (event.pointerType === 'mouse' && event.button !== 0) return;
                cancelMathStepsLongPress();
                delete button.dataset.longPressHandled;
                activeLongPressButton = button;
                activeLongPressTimer = setTimeout(() => {
                    activeLongPressTimer = null;
                    const targetBtn = activeLongPressButton;
                    activeLongPressButton = null;
                    if (!targetBtn || targetBtn.disabled || targetBtn.dataset.busy === '1') return;
                    const root = targetBtn.closest('.math-steps');
                    if (!root) return;
                    targetBtn.dataset.longPressHandled = '1';
                    try {
                        requestMathStepsSimplify(root, targetBtn, { allSteps: true });
                    } catch (e) { console.error(e); }
                }, MATH_STEPS_LONG_PRESS_MS);
            });
            ['pointerup', 'pointercancel', 'pointerleave'].forEach((evName) => {
                document.addEventListener(evName, (event) => {
                    if (!activeLongPressButton) return;
                    if (evName === 'pointerleave') {
                        const button = event.target && event.target.closest ? event.target.closest('.math-steps-simplify') : null;
                        if (button !== activeLongPressButton) return;
                    }
                    cancelMathStepsLongPress();
                }, true);
            });
            document.addEventListener('contextmenu', (event) => {
                const button = event.target && event.target.closest ? event.target.closest('.math-steps-simplify') : null;
                if (button) event.preventDefault();
            });
            document.addEventListener('click', (event) => {
                try { handleMathStepsAction(event); } catch (e) { console.error(e); }
            });
            ensureUserSettingsSnapshot().then((data) => {
                if (!data) return;
                applyMathStepsSettings(data);
                if (!mathStepsUiState.master) return;
                const useLast = !!data.use_last_chat_settings;
                if (useLast) {
                    const lastVal = Object.prototype.hasOwnProperty.call(data, 'last_math_steps') ? data.last_math_steps : null;
                    if (lastVal !== null && lastVal !== undefined) {
                        setMathStepsEnabled(lastVal === true, { persist: false });
                        return;
                    }
                }
                setMathStepsEnabled(data.default_math_steps === true, { persist: false });
            }).catch(() => {});
            document.addEventListener('keydown', (event) => {
                if (event.key === 'Escape' && get('math-steps-config-modal')?.classList.contains('modal-open')) {
                    closeMathStepsModal();
                }
            });
        }
        window.initMathSteps = initMathSteps;
        document.addEventListener('DOMContentLoaded', () => {
            try { initMathSteps(); } catch (e) { console.error('math steps init failed', e); }
        }, { once: true });
