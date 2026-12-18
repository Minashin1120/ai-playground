
        // region: Math Steps slash-fraction normalization
        // Convert slash fractions inside LaTeX delimiters (e.g. 3/2, (0+2)/2, f(-1/3))
        // to vertical \frac{...}{...} while leaving fenced code, inline code and prose untouched.
        const MATH_STEP_TEXT_CMD_RE = /^\\(?:text|mathrm|operatorname|mbox|textrm|textbf|textit|mathsf|mathtt)\b/;
        const MATH_STEP_DELIM_CMD_RE = /\\(?:left|right|middle|big|Big|bigg|Bigg|bigl|bigr|Bigl|Bigr|biggl|biggr|Biggl|Biggr)$/;
        const MATH_STEP_SIMPLE_ATOM_END_RE = /(?:(?:\\(?:pi|theta|alpha|beta|gamma|delta|phi|omega|sqrt\{[^{}]+\})|[0-9]+(?:\.[0-9]+)?|[A-Za-z])(?:(?:\^|_)(?:\{[^{}]+\}|[0-9A-Za-z]))*)+$/;
        const MATH_STEP_SIMPLE_ATOM_START_RE = /^(?:(?:\\(?:pi|theta|alpha|beta|gamma|delta|phi|omega|sqrt\{[^{}]+\})|[0-9]+(?:\.[0-9]+)?|[A-Za-z])(?:(?:\^|_)(?:\{[^{}]+\}|[0-9A-Za-z]))*)+/;

        function extractSlashFractionNumerator(out) {
            let end = out.length;
            while (end > 0 && out[end - 1] === ' ') end -= 1;
            if (end <= 0) return null;
            const head = out.slice(0, end);
            if (MATH_STEP_DELIM_CMD_RE.test(head)) return null;
            if (head.endsWith(')')) {
                let depth = 0;
                let openIdx = -1;
                for (let k = end - 1; k >= 0; k -= 1) {
                    if (head[k] === ')') depth += 1;
                    else if (head[k] === '(') {
                        depth -= 1;
                        if (depth === 0) {
                            openIdx = k;
                            break;
                        }
                    }
                }
                if (openIdx < 0) return null;
                let groupStart = openIdx;
                let innerEnd = end - 1;
                const beforeOpen = head.slice(0, openIdx);
                if (beforeOpen.endsWith('\\left') && head.slice(openIdx, end - 1).endsWith('\\right')) {
                    groupStart = openIdx - 5;
                    innerEnd = end - 7;
                }
                const prevChar = groupStart > 0 ? head[groupStart - 1] : '';
                if (prevChar === '/' || /[A-Za-z0-9_})]/.test(prevChar)) return null;
                const inner = head.slice(openIdx + 1, innerEnd).trim();
                if (!inner) return null;
                return { start: groupStart, value: inner };
            }
            const m = head.match(MATH_STEP_SIMPLE_ATOM_END_RE);
            if (!m) return null;
            const start = end - m[0].length;
            if (start > 0 && (head[start - 1] === '/' || head[start - 1] === '\\')) return null;
            if (start > 1 && head[start - 1] === ' ' && head.slice(0, start).trimEnd().endsWith('/')) return null;
            return { start, value: m[0] };
        }

        function extractSlashFractionDenominator(expr, fromIndex) {
            let i = fromIndex;
            const n = expr.length;
            while (i < n && expr[i] === ' ') i += 1;
            if (i >= n) return null;
            let value = '';
            let nextIdx = i;
            if (expr.startsWith('\\left(', i) || expr[i] === '(') {
                const isLeft = expr.startsWith('\\left(', i);
                const openPos = isLeft ? i + 5 : i;
                let depth = 0;
                let closePos = -1;
                for (let k = openPos; k < n; k += 1) {
                    if (expr[k] === '(') depth += 1;
                    else if (expr[k] === ')') {
                        depth -= 1;
                        if (depth === 0) {
                            closePos = k;
                            break;
                        }
                    }
                }
                if (closePos < 0) return null;
                if (isLeft && !expr.slice(openPos, closePos).endsWith('\\right')) return null;
                const innerEnd = isLeft ? closePos - 6 : closePos;
                value = expr.slice(openPos + 1, innerEnd).trim();
                if (!value) return null;
                nextIdx = closePos + 1;
            } else {
                const m = expr.slice(i).match(MATH_STEP_SIMPLE_ATOM_START_RE);
                if (!m) return null;
                value = m[0];
                nextIdx = i + value.length;
            }
            let look = nextIdx;
            while (look < n && expr[look] === ' ') look += 1;
            if (look < n && expr[look] === '/') return null;
            return { value, end: nextIdx };
        }

        function convertSlashFractionsInLatex(expr) {
            if (!expr || !expr.includes('/')) return expr;
            let out = '';
            let i = 0;
            const n = expr.length;
            while (i < n) {
                const textCmd = expr.slice(i).match(MATH_STEP_TEXT_CMD_RE);
                if (textCmd) {
                    let j = i + textCmd[0].length;
                    while (j < n && expr[j] === ' ') j += 1;
                    if (j < n && expr[j] === '{') {
                        let depth = 0;
                        let k = j;
                        while (k < n) {
                            if (expr[k] === '\\' && k + 1 < n) {
                                k += 2;
                                continue;
                            }
                            if (expr[k] === '{') depth += 1;
                            else if (expr[k] === '}') {
                                depth -= 1;
                                if (depth === 0) {
                                    k += 1;
                                    break;
                                }
                            }
                            k += 1;
                        }
                        out += expr.slice(i, k);
                        i = k;
                        continue;
                    }
                }
                if (expr[i] === '\\' && i + 1 < n) {
                    out += expr.slice(i, i + 2);
                    i += 2;
                    continue;
                }
                if (expr[i] === '/') {
                    const num = extractSlashFractionNumerator(out);
                    const den = num ? extractSlashFractionDenominator(expr, i + 1) : null;
                    if (num && den) {
                        out = out.slice(0, num.start) + `\\frac{${num.value}}{${den.value}}`;
                        i = den.end;
                        continue;
                    }
                }
                out += expr[i];
                i += 1;
            }
            return out;
        }

        function normalizeMathStepSlashFractions(markdown) {
            const source = String(markdown || '');
            if (!source.includes('/')) return source;
            const lines = source.split('\n');
            let fence = null;
            const convertLine = (line) => {
                let out = '';
                let i = 0;
                const n = line.length;
                while (i < n) {
                    if (line[i] === '`') {
                        let tickEnd = i;
                        while (tickEnd < n && line[tickEnd] === '`') tickEnd += 1;
                        const ticks = line.slice(i, tickEnd);
                        const close = line.indexOf(ticks, tickEnd);
                        if (close >= 0) {
                            out += line.slice(i, close + ticks.length);
                            i = close + ticks.length;
                            continue;
                        }
                    }
                    if (line[i] === '\\' && i + 1 < n && (line[i + 1] === '(' || line[i + 1] === '[')) {
                        const closeToken = line[i + 1] === '(' ? '\\)' : '\\]';
                        const close = line.indexOf(closeToken, i + 2);
                        if (close >= 0) {
                            out += line.slice(i, i + 2) + convertSlashFractionsInLatex(line.slice(i + 2, close)) + closeToken;
                            i = close + 2;
                            continue;
                        }
                    }
                    if (line[i] === '$' && (i === 0 || line[i - 1] !== '\\')) {
                        const isDouble = i + 1 < n && line[i + 1] === '$';
                        const delimLen = isDouble ? 2 : 1;
                        let close = -1;
                        for (let k = i + delimLen; k < n; k += 1) {
                            if (line[k] === '\\') {
                                k += 1;
                                continue;
                            }
                            if (line[k] === '$') {
                                if (isDouble) {
                                    if (k + 1 < n && line[k + 1] === '$') {
                                        close = k;
                                        break;
                                    }
                                } else if (k + 1 >= n || line[k + 1] !== '$') {
                                    close = k;
                                    break;
                                }
                            }
                        }
                        if (close > i + delimLen) {
                            const inner = line.slice(i + delimLen, close);
                            if (inner.trim()) {
                                out += line.slice(i, i + delimLen) + convertSlashFractionsInLatex(inner) + line.slice(close, close + delimLen);
                                i = close + delimLen;
                                continue;
                            }
                        }
                    }
                    out += line[i];
                    i += 1;
                }
                return out;
            };
            let inDisplayBlock = null;
            return lines.map((line) => {
                if (!fence) {
                    const open = line.match(/^\s{0,3}(`{3,}|~{3,})(.*)$/);
                    if (open && !(open[1][0] === '`' && open[2].includes('`'))) {
                        fence = open[1];
                        return line;
                    }
                } else {
                    const trimmed = line.trim();
                    if (trimmed.length >= fence.length && trimmed[0] === fence[0] && /^(`+|~+)$/.test(trimmed)) {
                        fence = null;
                    }
                    return line;
                }
                const trimmed = line.trim();
                if (!inDisplayBlock) {
                    if (trimmed === '$$' || trimmed === '\\[') {
                        inDisplayBlock = trimmed === '$$' ? '$$' : '\\]';
                        return line;
                    }
                    return convertLine(line);
                }
                if (trimmed === inDisplayBlock) {
                    inDisplayBlock = null;
                    return line;
                }
                return convertSlashFractionsInLatex(line);
            }).join('\n');
        }
        window.normalizeMathStepSlashFractions = normalizeMathStepSlashFractions;
        // endregion
