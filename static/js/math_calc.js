/* MathCalc — Declarative vertical calculation / math layout SVG renderer.
 * Renders polynomial long division (polydiv), numeric long division (longdiv),
 * arithmetic vertical layouts (add / sub / mul), synthetic division (synthetic),
 * ladder division (ladder), and cross-factoring (tasuki) from compact text specs
 * without requiring the model to emit raw SVG markup.
 */
(function (root) {
    'use strict';

    const MAX_INPUT_CHARS = 16000;
    const FONT_FAMILY = "'Noto Sans JP', system-ui, -apple-system, 'Segoe UI', sans-serif";
    const COLOR_INK = '#1e293b';
    const COLOR_ACCENT = '#0369a1';
    const COLOR_RESULT = '#047857';
    const COLOR_ERROR = '#b91c1c';
    const COLOR_MUTED = '#64748b';
    const COLOR_BG = '#ffffff';
    const COLOR_RESULT_BG = '#ecfdf5';
    const COLOR_RESULT_BORDER = '#6ee7b7';

    const SUP_MAP = {
        '⁰': '0', '¹': '1', '²': '2', '³': '3', '⁴': '4',
        '⁵': '5', '⁶': '6', '⁷': '7', '⁸': '8', '⁹': '9',
        '⁻': '-', '⁺': '+', 'ⁿ': 'n'
    };

    function escapeXml(str) {
        return String(str == null ? '' : str)
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#39;');
    }

    function normalizeUnicodeMath(str) {
        let s = String(str == null ? '' : str)
            .replace(/[\u2212\u2013\u2014\uFF0D]/g, '-')
            .replace(/[\uFF0B]/g, '+')
            .replace(/[\uFF0C\u3001]/g, ',')
            .replace(/[\uFF1A]/g, ':')
            .replace(/[\u00D7\u2715\uFF0A]/g, '*')
            .replace(/[\u00F7]/g, '/')
            .replace(/[\u3000]/g, ' ');
        // Convert runs of Unicode superscripts into ^{...}
        s = s.replace(/[⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺ⁿ]+/g, (run) => {
            let out = '';
            for (const ch of run) out += (SUP_MAP[ch] || ch);
            return out.length > 1 ? `^{${out}}` : `^${out}`;
        });
        return s;
    }

    function displaySign(str) {
        return String(str == null ? '' : str)
            .replace(/(^|\s)-(\s|$)/g, '$1\u2212$2')
            .replace(/^-([0-9A-Za-z(])/g, '\u2212$1')
            .replace(/\*/g, '\u00D7');
    }

    // -------------------------------------------------------------------------
    // Exact rational arithmetic (BigInt)
    // -------------------------------------------------------------------------
    function absBig(a) { return a < 0n ? -a : a; }
    function gcdBig(a, b) {
        let x = absBig(a);
        let y = absBig(b);
        while (y !== 0n) {
            const t = x % y;
            x = y;
            y = t;
        }
        return x === 0n ? 1n : x;
    }

    function rat(n, d) {
        let num = typeof n === 'bigint' ? n : BigInt(n);
        let den = d === undefined ? 1n : (typeof d === 'bigint' ? d : BigInt(d));
        if (den === 0n) return null;
        if (den < 0n) { num = -num; den = -den; }
        if (num === 0n) return { n: 0n, d: 1n };
        const g = gcdBig(num, den);
        return { n: num / g, d: den / g };
    }

    function ratAdd(a, b) { return rat(a.n * b.d + b.n * a.d, a.d * b.d); }
    function ratSub(a, b) { return rat(a.n * b.d - b.n * a.d, a.d * b.d); }
    function ratMul(a, b) { return rat(a.n * b.n, a.d * b.d); }
    function ratDiv(a, b) { return b.n === 0n ? null : rat(a.n * b.d, a.d * b.n); }
    function ratIsZero(a) { return a.n === 0n; }
    function ratAbs(a) { return a.n < 0n ? { n: -a.n, d: a.d } : a; }

    function parseRat(str) {
        const s = normalizeUnicodeMath(str).trim().replace(/^\((.*)\)$/, '$1').trim();
        if (!s) return null;
        const frac = s.match(/^([+-]?\s*\d+)\s*\/\s*([+-]?\s*\d+)$/);
        if (frac) {
            const n = BigInt(frac[1].replace(/\s+/g, ''));
            const d = BigInt(frac[2].replace(/\s+/g, ''));
            return rat(n, d);
        }
        const dec = s.match(/^([+-]?)\s*(\d+)(?:\.(\d+))?$/);
        if (dec) {
            const sign = dec[1] === '-' ? -1n : 1n;
            const intPart = dec[2];
            const fracPart = dec[3] || '';
            const num = BigInt(intPart + fracPart) * sign;
            const den = 10n ** BigInt(fracPart.length);
            return rat(num, den);
        }
        return null;
    }

    function formatRat(r, showSign, leading) {
        if (!r) return '';
        const neg = r.n < 0n;
        const a = absBig(r.n);
        const body = r.d === 1n ? a.toString() : `${a.toString()}/${r.d.toString()}`;
        if (showSign && !leading) {
            return neg ? `\u2212 ${body}` : `+ ${body}`;
        }
        return neg ? `\u2212${body}` : body;
    }

    // -------------------------------------------------------------------------
    // Math expression tokenizer & SVG renderer (with crisp superscripts)
    // -------------------------------------------------------------------------
    function tokenizeExpr(expr) {
        const s = displaySign(normalizeUnicodeMath(expr).trim());
        const tokens = [];
        let i = 0;
        while (i < s.length) {
            if (s[i] === '^') {
                i++;
                if (i < s.length && s[i] === '{') {
                    const end = s.indexOf('}', i + 1);
                    if (end > i) {
                        tokens.push({ sup: true, text: displaySign(s.slice(i + 1, end)) });
                        i = end + 1;
                        continue;
                    }
                }
                let j = i;
                if (j < s.length && (s[j] === '-' || s[j] === '+' || s[j] === '\u2212')) j++;
                while (j < s.length && /[0-9A-Za-z]/.test(s[j])) j++;
                if (j > i) {
                    tokens.push({ sup: true, text: displaySign(s.slice(i, j)) });
                    i = j;
                    continue;
                }
            }
            let j = i + 1;
            while (j < s.length && s[j] !== '^') j++;
            tokens.push({ sup: false, text: s.slice(i, j) });
            i = j;
        }
        return tokens;
    }

    function charAdvance(ch, fontSize) {
        if (ch === ' ') return fontSize * 0.30;
        if (ch === '.' || ch === ',' || ch === ':' || ch === ';') return fontSize * 0.30;
        if (ch === 'i' || ch === 'l' || ch === 'I' || ch === '1' || ch === '|') return fontSize * 0.48;
        if (ch === '(' || ch === ')' || ch === '[' || ch === ']') return fontSize * 0.38;
        if (ch === '+' || ch === '-' || ch === '\u2212' || ch === '=' || ch === '\u00D7') return fontSize * 0.62;
        if (ch === '/') return fontSize * 0.45;
        if (/[0-9]/.test(ch)) return fontSize * 0.59;
        if (/[A-Z]/.test(ch)) return fontSize * 0.68;
        if (/[a-z]/.test(ch)) return fontSize * 0.56;
        // Full-width / CJK
        if (ch.charCodeAt(0) > 0x2E00) return fontSize * 1.0;
        return fontSize * 0.62;
    }

    function measureText(str, fontSize) {
        let w = 0;
        for (const ch of str) w += charAdvance(ch, fontSize);
        return w;
    }

    function measureExpr(expr, fontSize) {
        const tokens = tokenizeExpr(expr);
        const supSize = fontSize * 0.66;
        let w = 0;
        for (const tok of tokens) {
            w += measureText(tok.text, tok.sup ? supSize : fontSize);
            if (tok.sup) w += fontSize * 0.04;
        }
        return w;
    }

    function renderExprSvg(expr, x, y, opts) {
        const o = opts || {};
        const fontSize = o.fontSize || 18;
        const fill = o.fill || COLOR_INK;
        const weight = o.bold ? ' font-weight="700"' : '';
        const anchor = o.anchor || 'end';
        const tokens = tokenizeExpr(expr);
        if (!tokens.length) return '';

        // Single plain token fast-path
        if (tokens.length === 1 && !tokens[0].sup) {
            return `<text x="${round1(x)}" y="${round1(y)}" font-size="${fontSize}" fill="${fill}" text-anchor="${anchor}"${weight}>${escapeXml(tokens[0].text)}</text>`;
        }

        const supSize = round1(fontSize * 0.66);
        const supY = round1(y - fontSize * 0.38);
        const totalW = measureExpr(expr, fontSize);
        let curX = anchor === 'end' ? (x - totalW) : (anchor === 'middle' ? (x - totalW / 2) : x);
        const parts = [];
        for (const tok of tokens) {
            const sz = tok.sup ? supSize : fontSize;
            const ty = tok.sup ? supY : y;
            parts.push(`<text x="${round1(curX)}" y="${round1(ty)}" font-size="${sz}" fill="${fill}" text-anchor="start"${weight}>${escapeXml(tok.text)}</text>`);
            curX += measureText(tok.text, tok.sup ? (fontSize * 0.66) : fontSize) + (tok.sup ? fontSize * 0.04 : 0);
        }
        return parts.join('');
    }

    function round1(v) {
        return Math.round(v * 10) / 10;
    }

    function wrapSvg(width, height, ariaLabel, body) {
        const w = Math.max(80, Math.ceil(width));
        const h = Math.max(50, Math.ceil(height));
        return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" role="img" aria-label="${escapeXml(ariaLabel)}">`
            + `<rect width="${w}" height="${h}" rx="10" fill="${COLOR_BG}"/>`
            + `<g font-family="${escapeXml(FONT_FAMILY)}">${body}</g>`
            + `</svg>`;
    }

    // -------------------------------------------------------------------------
    // Spec parser (compact YAML-like key: value + indented list blocks)
    // -------------------------------------------------------------------------
    function parseSpec(raw) {
        const text = String(raw == null ? '' : raw).replace(/\r\n?/g, '\n');
        if (!text.trim() || text.length > MAX_INPUT_CHARS) return null;
        const lines = text.split('\n');
        const fields = {};
        const lists = {};
        let currentListKey = null;

        for (let i = 0; i < lines.length; i++) {
            const rawLine = lines[i];
            const trimmed = rawLine.trim();
            if (!trimmed || trimmed.startsWith('#')) continue;

            const isIndented = /^[ \t]+/.test(rawLine);
            if (currentListKey && (isIndented || /^[-=]\s+/.test(trimmed) || /^(?:sub|rem)\s*:/i.test(trimmed) || trimmed.includes('|'))) {
                lists[currentListKey].push(trimmed);
                continue;
            }
            const kv = trimmed.match(/^([A-Za-z_][A-Za-z0-9_-]*)\s*[:：]\s*(.*)$/);
            if (kv) {
                const key = kv[1].toLowerCase().replace(/-/g, '_');
                const val = kv[2].trim();
                if (!val) {
                    currentListKey = key;
                    if (!lists[key]) lists[key] = [];
                } else {
                    currentListKey = null;
                    fields[key] = val;
                }
            } else if (currentListKey) {
                lists[currentListKey].push(trimmed);
            }
        }
        return { fields, lists };
    }

    function splitCsv(str) {
        return normalizeUnicodeMath(str).split(',').map((s) => s.trim());
    }

    function parseOptionalInt(val) {
        if (val == null || val === '') return null;
        const n = parseInt(String(val).trim(), 10);
        return Number.isFinite(n) ? n : null;
    }

    // -------------------------------------------------------------------------
    // 1. Polynomial Long Division (polydiv)
    // -------------------------------------------------------------------------
    function detectPolyVar(str) {
        const m = normalizeUnicodeMath(str).match(/[A-Za-z]/);
        return m ? m[0] : 'x';
    }

    function parsePolyTerm(rawTerm, varName) {
        let s = normalizeUnicodeMath(rawTerm).trim();
        if (!s) return null;
        let sign = 1n;
        if (s.startsWith('+')) { s = s.slice(1).trim(); }
        else if (s.startsWith('-')) { sign = -1n; s = s.slice(1).trim(); }
        if (!s) return null;

        const vEsc = varName.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
        const re = new RegExp(`^(.*?)${vEsc}(?:\\s*\\^\\s*(?:\\{?(\\d+)\\}?))?$`);
        const m = s.match(re);
        if (m) {
            const coeffPart = m[1].replace(/\s*\*?\s*$/, '').trim();
            const deg = m[2] !== undefined ? parseInt(m[2], 10) : 1;
            const c = coeffPart === '' ? rat(1n) : parseRat(coeffPart);
            if (!c) return null;
            return { deg, coeff: rat(c.n * sign, c.d) };
        }
        const c = parseRat(s);
        if (!c) return null;
        return { deg: 0, coeff: rat(c.n * sign, c.d) };
    }

    function parsePolynomial(expr, varName) {
        const s = normalizeUnicodeMath(expr).trim();
        if (!s) return null;
        // Split on + or - outside parentheses / braces / after ^
        const terms = [];
        let depth = 0;
        let start = 0;
        for (let i = 0; i < s.length; i++) {
            const ch = s[i];
            if (ch === '(' || ch === '{') depth++;
            else if (ch === ')' || ch === '}') depth = Math.max(0, depth - 1);
            else if (depth === 0 && (ch === '+' || ch === '-') && i > start) {
                const prev = s.slice(start, i).trim();
                if (prev && !prev.endsWith('^') && !prev.endsWith('/')) {
                    terms.push(prev);
                    start = i;
                }
            }
        }
        const last = s.slice(start).trim();
        if (last) terms.push(last);
        if (!terms.length) return null;

        const map = new Map();
        for (const t of terms) {
            const parsed = parsePolyTerm(t, varName);
            if (!parsed) return null;
            const prev = map.get(parsed.deg) || rat(0n);
            map.set(parsed.deg, ratAdd(prev, parsed.coeff));
        }
        // Remove zero terms
        for (const [k, v] of Array.from(map.entries())) {
            if (ratIsZero(v)) map.delete(k);
        }
        return map;
    }

    function polyMaxDeg(map) {
        let m = -1;
        for (const k of map.keys()) if (k > m) m = k;
        return m;
    }

    function formatPolyTermText(coeff, deg, varName, isLeading) {
        if (!coeff || ratIsZero(coeff)) return '';
        const neg = coeff.n < 0n;
        const a = ratAbs(coeff);
        const isOne = a.n === 1n && a.d === 1n;
        let mag = '';
        if (deg === 0) {
            mag = formatRat(a, false, true);
        } else {
            const cStr = isOne ? '' : (a.d === 1n ? a.n.toString() : `(${a.n.toString()}/${a.d.toString()})`);
            mag = deg === 1 ? `${cStr}${varName}` : `${cStr}${varName}^${deg}`;
        }
        if (isLeading) return neg ? `\u2212${mag}` : mag;
        return neg ? `\u2212 ${mag}` : `+ ${mag}`;
    }

    function formatPolyInline(map, varName) {
        const degs = Array.from(map.keys()).sort((a, b) => b - a);
        if (!degs.length) return '0';
        return degs.map((d, idx) => formatPolyTermText(map.get(d), d, varName, idx === 0)).join(' ');
    }

    function renderPolyDiv(spec) {
        const f = spec.fields;
        const divisorRaw = f.divisor || f.div || '';
        const dividendRaw = f.dividend || '';
        if (!divisorRaw || !dividendRaw) return null;

        const explicitList = spec.lists.steps || spec.lists.rows || [];
        const hasExplicit = explicitList.length > 0 || dividendRaw.includes('|');
        const stage = parseOptionalInt(f.stage || f.max_steps);
        const partialFlag = String(f.partial || '').toLowerCase() === 'true';

        let divisorLabel = displaySign(normalizeUnicodeMath(divisorRaw).trim());
        let colCount = 0;
        let dividendCells = [];
        let quotientCells = [];
        // Each step: { kind: 'sub'|'rem', cells: string[] }
        let rows = [];
        let isPartial = partialFlag;

        if (!hasExplicit) {
            const varName = (f.var || f.variable || '').trim() || detectPolyVar(dividendRaw + ' ' + divisorRaw);
            const divMap = parsePolynomial(divisorRaw, varName);
            const numMap = parsePolynomial(dividendRaw, varName);
            if (!divMap || !numMap) return null;
            const divDeg = polyMaxDeg(divMap);
            if (divDeg < 0) return null;
            const numDeg = Math.max(polyMaxDeg(numMap), 0);
            const maxDeg = Math.max(numDeg, 0);
            colCount = maxDeg + 1;
            const colOf = (d) => maxDeg - d;

            divisorLabel = formatPolyInline(divMap, varName);
            dividendCells = Array(colCount).fill('');
            let firstNum = true;
            for (let d = maxDeg; d >= 0; d--) {
                const c = numMap.get(d);
                if (c && !ratIsZero(c)) {
                    dividendCells[colOf(d)] = formatPolyTermText(c, d, varName, firstNum);
                    firstNum = false;
                }
            }
            if (firstNum) dividendCells[colCount - 1] = '0';

            const rem = new Map(numMap);
            const qMap = new Map();
            const divLead = divMap.get(divDeg);
            const maxStages = stage && stage > 0 ? stage : 999;
            let stageDone = 0;

            for (let d = maxDeg; d >= divDeg; d--) {
                const lead = rem.get(d);
                if (!lead || ratIsZero(lead)) continue;
                if (stageDone >= maxStages) {
                    isPartial = true;
                    break;
                }
                const qDeg = d - divDeg;
                const qCoeff = ratDiv(lead, divLead);
                if (!qCoeff) return null;
                qMap.set(qDeg, qCoeff);

                // Compute subtraction row = qTerm * divisor
                const subMap = new Map();
                for (const [dd, dc] of divMap.entries()) {
                    const prod = ratMul(qCoeff, dc);
                    if (!ratIsZero(prod)) subMap.set(qDeg + dd, prod);
                }
                // Update remainder
                for (const [sd, sc] of subMap.entries()) {
                    const prev = rem.get(sd) || rat(0n);
                    const next = ratSub(prev, sc);
                    if (ratIsZero(next)) rem.delete(sd);
                    else rem.set(sd, next);
                }

                // Format subtraction row cells
                const subCells = Array(colCount).fill('');
                const subDegs = Array.from(subMap.keys()).sort((a, b) => b - a);
                subDegs.forEach((sd, idx) => {
                    subCells[colOf(sd)] = formatPolyTermText(subMap.get(sd), sd, varName, idx === 0);
                });
                rows.push({ kind: 'sub', cells: subCells });
                stageDone++;

                // Determine brought-down slice for remainder row
                const remHigh = polyMaxDeg(rem);
                const hasMoreDiv = remHigh >= divDeg && stageDone < maxStages;
                const remCells = Array(colCount).fill('');
                if (remHigh < 0) {
                    const zeroCol = Math.min(colCount - 1, colOf(Math.max(0, qDeg)));
                    remCells[zeroCol] = '0';
                } else if (hasMoreDiv) {
                    const bringDownTo = Math.max(0, remHigh - divDeg);
                    let leadRem = true;
                    for (let rd = remHigh; rd >= bringDownTo; rd--) {
                        const rc = rem.get(rd);
                        if (rc && !ratIsZero(rc)) {
                            remCells[colOf(rd)] = formatPolyTermText(rc, rd, varName, leadRem);
                            leadRem = false;
                        }
                    }
                } else {
                    if (remHigh >= divDeg) isPartial = true;
                    let leadRem = true;
                    for (let rd = remHigh; rd >= 0; rd--) {
                        const rc = rem.get(rd);
                        if (rc && !ratIsZero(rc)) {
                            remCells[colOf(rd)] = formatPolyTermText(rc, rd, varName, leadRem);
                            leadRem = false;
                        }
                    }
                }
                rows.push({ kind: 'rem', cells: remCells });
            }

            quotientCells = Array(colCount).fill('');
            const qDegs = Array.from(qMap.keys()).sort((a, b) => b - a);
            if (!qDegs.length) {
                quotientCells[colCount - 1] = '0';
            } else {
                qDegs.forEach((qd, idx) => {
                    // Align quotient term of degree qd above dividend column qd (or standard shifted right)
                    quotientCells[colOf(qd)] = formatPolyTermText(qMap.get(qd), qd, varName, idx === 0);
                });
            }
        } else {
            // Explicit / symbolic mode using '|' columns
            const parseCells = (s) => normalizeUnicodeMath(s).split('|').map((c) => c.trim());
            dividendCells = parseCells(dividendRaw);
            quotientCells = f.quotient ? parseCells(f.quotient) : [];
            const rawRows = explicitList.map((line) => {
                let kind = 'rem';
                let body = line;
                if (/^sub\s*:/i.test(line)) { kind = 'sub'; body = line.replace(/^sub\s*:/i, '').trim(); }
                else if (/^rem\s*:/i.test(line)) { kind = 'rem'; body = line.replace(/^rem\s*:/i, '').trim(); }
                else if (/^-\s+/.test(line)) { kind = 'sub'; body = line.replace(/^-\s+/, '').trim(); }
                else if (/^=\s+/.test(line)) { kind = 'rem'; body = line.replace(/^=\s+/, '').trim(); }
                return { kind, cells: parseCells(body) };
            });
            colCount = Math.max(
                dividendCells.length,
                quotientCells.length,
                ...rawRows.map((r) => r.cells.length)
            );
            const padRight = (arr) => {
                const out = arr.slice(0, colCount);
                while (out.length < colCount) out.push('');
                return out;
            };
            dividendCells = padRight(dividendCells);
            quotientCells = padRight(quotientCells);
            rows = rawRows.map((r) => ({ kind: r.kind, cells: padRight(r.cells) }));
        }

        if (colCount <= 0) return null;

        const fontSize = 18;
        const padX = 18;
        const padY = 14;
        const colGap = 14;
        const rowH = 30;
        const barGap = 8;

        const divW = Math.max(42, measureExpr(divisorLabel, fontSize) + 12);
        const colWidths = Array(colCount).fill(36);
        const considerCells = (cells) => {
            for (let c = 0; c < colCount; c++) {
                if (cells[c]) {
                    colWidths[c] = Math.max(colWidths[c], measureExpr(cells[c], fontSize) + colGap);
                }
            }
        };
        considerCells(dividendCells);
        considerCells(quotientCells);
        rows.forEach((r) => considerCells(r.cells));

        const bracketX = padX + divW + 10;
        const colRightX = [];
        const colLeftX = [];
        let curX = bracketX + 14;
        for (let c = 0; c < colCount; c++) {
            colLeftX.push(curX);
            curX += colWidths[c];
            colRightX.push(curX - 4);
        }
        const totalW = curX + padX;
        const topLineY = padY + rowH + 6;
        const qY = topLineY - 10;
        const divY = topLineY + 24;

        let svg = '';
        // Quotient
        for (let c = 0; c < colCount; c++) {
            if (quotientCells[c]) {
                svg += renderExprSvg(quotientCells[c], colRightX[c], qY, { fontSize, fill: COLOR_ACCENT, bold: true, anchor: 'end' });
            }
        }
        // Division bracket curve + top bar
        const curveBotY = topLineY + 34;
        svg += `<path d="M ${round1(bracketX)} ${round1(topLineY)} Q ${round1(bracketX + 10)} ${round1((topLineY + curveBotY) / 2)} ${round1(bracketX)} ${round1(curveBotY)} M ${round1(bracketX)} ${round1(topLineY)} L ${round1(curX + 4)} ${round1(topLineY)}" fill="none" stroke="${COLOR_INK}" stroke-width="2" stroke-linecap="round"/>`;
        // Divisor
        svg += renderExprSvg(divisorLabel, bracketX - 8, divY, { fontSize, fill: COLOR_INK, anchor: 'end' });
        // Dividend
        for (let c = 0; c < colCount; c++) {
            if (dividendCells[c]) {
                svg += renderExprSvg(dividendCells[c], colRightX[c], divY, { fontSize, fill: COLOR_INK, anchor: 'end' });
            }
        }

        let y = divY;
        rows.forEach((row, idx) => {
            y += rowH;
            const isFinalRem = !isPartial && row.kind === 'rem' && idx === rows.length - 1;
            const fill = isFinalRem ? COLOR_RESULT : COLOR_INK;
            const bold = isFinalRem;
            let firstCol = -1;
            let lastCol = -1;
            for (let c = 0; c < colCount; c++) {
                if (row.cells[c]) {
                    if (firstCol < 0) firstCol = c;
                    lastCol = c;
                    svg += renderExprSvg(row.cells[c], colRightX[c], y, { fontSize, fill, bold, anchor: 'end' });
                }
            }
            if (row.kind === 'sub' && firstCol >= 0) {
                const lineY = y + barGap;
                const x1 = colLeftX[firstCol] - 4;
                const x2 = colRightX[lastCol] + 6;
                svg += `<line x1="${round1(x1)}" y1="${round1(lineY)}" x2="${round1(x2)}" y2="${round1(lineY)}" stroke="${COLOR_INK}" stroke-width="1.5"/>`;
                y += 6;
            }
        });

        const totalH = y + padY + 6;
        return wrapSvg(totalW, totalH, '整式の割り算の筆算', svg);
    }

    // -------------------------------------------------------------------------
    // 2. Numeric Long Division (longdiv)
    // -------------------------------------------------------------------------
    function parseNonNegDecParts(str) {
        const s = normalizeUnicodeMath(str).trim();
        const m = s.match(/^(\d+)(?:\.(\d+))?$/);
        if (!m) return null;
        return { intPart: m[1], fracPart: m[2] || '' };
    }

    function renderLongDiv(spec) {
        const f = spec.fields;
        const divisorRaw = (f.divisor || f.div || '').trim();
        const dividendRaw = (f.dividend || '').trim();
        if (!divisorRaw || !dividendRaw) return null;

        const dParts = parseNonNegDecParts(divisorRaw);
        const nParts = parseNonNegDecParts(dividendRaw);
        if (!dParts || !nParts) return null;

        const maxDec = Math.max(0, Math.min(8, parseOptionalInt(f.decimals) || 0));
        const stage = parseOptionalInt(f.stage || f.max_steps);
        const partialFlag = String(f.partial || '').toLowerCase() === 'true';

        // Shift decimal if divisor has fractional digits
        const shift = dParts.fracPart.length;
        const divisorBig = BigInt(dParts.intPart + dParts.fracPart);
        if (divisorBig === 0n) return null;
        const divisorDisp = divisorBig.toString();

        // Build shifted dividend digits and decimal position (index after which '.' sits)
        let combinedDigits = nParts.intPart + nParts.fracPart;
        let decIndex = nParts.intPart.length + shift;
        while (combinedDigits.length < decIndex) combinedDigits += '0';
        // Strip unnecessary leading zeros in integer part (keeping at least 1 digit)
        while (decIndex > 1 && combinedDigits.startsWith('0')) {
            combinedDigits = combinedDigits.slice(1);
            decIndex--;
        }
        // Pad fractional zeros if decimals requested
        const extraFrac = Math.max(0, maxDec - (combinedDigits.length - decIndex));
        if (extraFrac > 0) combinedDigits += '0'.repeat(extraFrac);

        const totalDigits = combinedDigits.length;
        const hasDecimal = decIndex < totalDigits;
        const quotientSlots = Array(totalDigits).fill('');
        const steps = []; // { subStr, subEnd, remStr, remEnd }
        const maxStages = stage && stage > 0 ? stage : 999;
        let isPartial = partialFlag;

        let cur = 0n;
        let started = false;
        let stageDone = 0;

        for (let i = 0; i < totalDigits; i++) {
            cur = cur * 10n + BigInt(combinedDigits[i]);
            const atOrPastOnes = i >= decIndex - 1;
            if (!started && cur < divisorBig && !atOrPastOnes) {
                continue;
            }
            const qd = cur / divisorBig;
            if (qd === 0n && !started && atOrPastOnes) {
                quotientSlots[i] = '0';
                started = true;
                continue;
            }
            if (qd === 0n && started) {
                quotientSlots[i] = '0';
                continue;
            }
            if (stageDone >= maxStages) {
                isPartial = true;
                break;
            }
            started = true;
            quotientSlots[i] = qd.toString();
            const prod = qd * divisorBig;
            const rem = cur - prod;

            // Determine next brought-down display
            let remStr = rem.toString();
            let remEnd = i;
            let nextIdx = i + 1;
            let tempRem = rem;
            if (nextIdx < totalDigits && stageDone + 1 < maxStages) {
                // Bring down digits until either non-zero quotient or end of dividend
                let brought = (rem === 0n) ? '' : rem.toString();
                let j = nextIdx;
                while (j < totalDigits) {
                    const ch = combinedDigits[j];
                    tempRem = tempRem * 10n + BigInt(ch);
                    brought += ch;
                    remEnd = j;
                    if (tempRem >= divisorBig) break;
                    j++;
                }
                // Strip leading zeros if brought > 1 char and all zeros? Keep at least one digit
                if (brought.replace(/^0+/, '') === '') {
                    remStr = '0';
                    remEnd = i;
                } else {
                    remStr = brought.replace(/^0+(?=\d)/, '');
                }
            } else if (nextIdx < totalDigits) {
                isPartial = true;
                // Show remaining partial remainder with 1 brought-down digit if available
                const ch = combinedDigits[nextIdx];
                remStr = (rem === 0n ? ch : (rem.toString() + ch));
                remEnd = nextIdx;
            }

            steps.push({ subStr: prod.toString(), subEnd: i, remStr, remEnd });
            cur = rem;
            stageDone++;
        }

        // Handle case where dividend < divisor and no subtraction happened (e.g. 3 ÷ 5 with decimals=0)
        if (!steps.length) {
            quotientSlots[decIndex - 1] = '0';
            steps.push({ subStr: '0', subEnd: decIndex - 1, remStr: cur.toString(), remEnd: totalDigits - 1 });
        }

        const fontSize = 19;
        const cellW = 20;
        const padX = 20;
        const padY = 14;
        const rowH = 29;
        const divW = Math.max(30, divisorDisp.length * cellW * 0.78 + 10);
        const bracketX = padX + divW + 10;
        const gridStartX = bracketX + 14;
        const colCenterX = (idx) => gridStartX + idx * cellW + cellW * 0.55;
        const totalW = gridStartX + totalDigits * cellW + padX;
        const topLineY = padY + rowH + 6;
        const qY = topLineY - 10;
        const divY = topLineY + 24;

        let svg = '';
        // Quotient digits + decimal point
        for (let i = 0; i < totalDigits; i++) {
            if (quotientSlots[i]) {
                svg += `<text x="${round1(colCenterX(i))}" y="${round1(qY)}" font-size="${fontSize}" fill="${COLOR_ACCENT}" font-weight="700" text-anchor="middle">${quotientSlots[i]}</text>`;
            }
        }
        if (hasDecimal) {
            const dotX = gridStartX + decIndex * cellW;
            svg += `<text x="${round1(dotX)}" y="${round1(qY)}" font-size="${fontSize}" fill="${COLOR_ACCENT}" font-weight="700" text-anchor="middle">.</text>`;
            svg += `<text x="${round1(dotX)}" y="${round1(divY)}" font-size="${fontSize}" fill="${COLOR_INK}" text-anchor="middle">.</text>`;
        }
        // Bracket + top bar
        const curveBotY = topLineY + 33;
        svg += `<path d="M ${round1(bracketX)} ${round1(topLineY)} Q ${round1(bracketX + 9)} ${round1((topLineY + curveBotY) / 2)} ${round1(bracketX)} ${round1(curveBotY)} M ${round1(bracketX)} ${round1(topLineY)} L ${round1(gridStartX + totalDigits * cellW + 4)} ${round1(topLineY)}" fill="none" stroke="${COLOR_INK}" stroke-width="2" stroke-linecap="round"/>`;
        // Divisor
        svg += `<text x="${round1(bracketX - 8)}" y="${round1(divY)}" font-size="${fontSize}" fill="${COLOR_INK}" text-anchor="end">${escapeXml(divisorDisp)}</text>`;
        // Dividend digits
        for (let i = 0; i < totalDigits; i++) {
            svg += `<text x="${round1(colCenterX(i))}" y="${round1(divY)}" font-size="${fontSize}" fill="${COLOR_INK}" text-anchor="middle">${combinedDigits[i]}</text>`;
        }

        let y = divY;
        const drawDigitsRightAligned = (str, endIdx, rowY, fill, bold) => {
            const wAttr = bold ? ' font-weight="700"' : '';
            const startIdx = endIdx - str.length + 1;
            for (let k = 0; k < str.length; k++) {
                svg += `<text x="${round1(colCenterX(startIdx + k))}" y="${round1(rowY)}" font-size="${fontSize}" fill="${fill}" text-anchor="middle"${wAttr}>${escapeXml(str[k])}</text>`;
            }
            return { startIdx, endIdx };
        };

        steps.forEach((st, idx) => {
            y += rowH;
            const subSpan = drawDigitsRightAligned(st.subStr, st.subEnd, y, COLOR_INK, false);
            const lineY = y + 8;
            const x1 = gridStartX + Math.max(0, subSpan.startIdx) * cellW - 2;
            const x2 = gridStartX + (Math.max(st.subEnd, st.remEnd) + 1) * cellW + 2;
            svg += `<line x1="${round1(x1)}" y1="${round1(lineY)}" x2="${round1(x2)}" y2="${round1(lineY)}" stroke="${COLOR_INK}" stroke-width="1.5"/>`;
            y += rowH + 5;
            const isFinal = !isPartial && idx === steps.length - 1;
            drawDigitsRightAligned(st.remStr, st.remEnd, y, isFinal ? COLOR_RESULT : COLOR_INK, isFinal);
        });

        let totalH = y + padY + 6;
        if (shift > 0) {
            const noteY = y + 24;
            const scale = '1' + '0'.repeat(shift);
            svg += `<text x="${round1(totalW / 2)}" y="${round1(noteY)}" font-size="12" fill="${COLOR_MUTED}" text-anchor="middle">${escapeXml(`×${scale} して整数で計算`)}</text>`;
            totalH = noteY + 12;
        }
        return wrapSvg(totalW, totalH, '数の割り算の筆算', svg);
    }

    // -------------------------------------------------------------------------
    // 3. Arithmetic Vertical Calculations (add / sub / mul)
    // -------------------------------------------------------------------------
    function parseExactDecimal(str) {
        const s = normalizeUnicodeMath(str).trim();
        const m = s.match(/^([+-]?)\s*(\d+)(?:\.(\d+))?$/);
        if (!m) return null;
        return {
            neg: m[1] === '-',
            intPart: m[2],
            fracPart: m[3] || ''
        };
    }

    function decToScaledBig(d, maxFrac) {
        const padded = d.intPart + d.fracPart + '0'.repeat(maxFrac - d.fracPart.length);
        const v = BigInt(padded);
        return d.neg ? -v : v;
    }

    function scaledBigToDecStr(val, fracLen) {
        const neg = val < 0n;
        let digits = absBig(val).toString();
        if (fracLen === 0) return (neg ? '-' : '') + digits;
        while (digits.length <= fracLen) digits = '0' + digits;
        const intP = digits.slice(0, digits.length - fracLen);
        const fracP = digits.slice(digits.length - fracLen);
        return (neg ? '-' : '') + intP + '.' + fracP;
    }

    function getOperands(spec) {
        const f = spec.fields;
        if (f.operands || f.numbers) {
            return splitCsv(f.operands || f.numbers).filter(Boolean);
        }
        if (f.a && f.b) return [f.a.trim(), f.b.trim()];
        if (spec.lists.operands && spec.lists.operands.length) {
            return spec.lists.operands.map((l) => l.replace(/^-\s+/, '').trim()).filter(Boolean);
        }
        return [];
    }

    function renderAddSub(spec, isSub) {
        const ops = getOperands(spec);
        if (ops.length < 2) return null;
        const parsed = ops.map(parseExactDecimal);
        if (parsed.some((p) => !p)) return null;

        const maxFrac = Math.max(0, ...parsed.map((p) => p.fracPart.length));
        let acc = decToScaledBig(parsed[0], maxFrac);
        for (let i = 1; i < parsed.length; i++) {
            const v = decToScaledBig(parsed[i], maxFrac);
            acc = isSub ? (acc - v) : (acc + v);
        }
        const computedStr = scaledBigToDecStr(acc, maxFrac);
        const resultStr = spec.fields.result ? normalizeUnicodeMath(spec.fields.result).trim() : computedStr;
        const resDec = parseExactDecimal(resultStr);

        const allDecs = resDec ? parsed.concat([resDec]) : parsed;
        const maxInt = Math.max(1, ...allDecs.map((p) => p.intPart.length + (p.neg ? 1 : 0)));
        const hasDot = maxFrac > 0;
        const totalCols = maxInt + maxFrac;

        const fontSize = 20;
        const cellW = 20;
        const padX = 20;
        const padY = 16;
        const rowH = 30;
        const opW = 28;
        const gridStartX = padX + opW;
        const dotX = gridStartX + maxInt * cellW;
        const totalW = gridStartX + totalCols * cellW + padX;

        const carryRaw = spec.fields.carry ? splitCsv(spec.fields.carry) : [];
        let y = padY;
        let svg = '';
        if (carryRaw.length) {
            y += 14;
            for (let i = 0; i < carryRaw.length; i++) {
                const c = carryRaw[i];
                if (!c) continue;
                const col = totalCols - carryRaw.length + i;
                if (col >= 0 && col < totalCols) {
                    svg += `<text x="${round1(gridStartX + col * cellW + cellW * 0.55)}" y="${round1(y)}" font-size="12" fill="${COLOR_MUTED}" text-anchor="middle">${escapeXml(c)}</text>`;
                }
            }
        }

        const drawDecRow = (dec, rowY, fill, bold) => {
            const wAttr = bold ? ' font-weight="700"' : '';
            const intChars = (dec.neg ? '\u2212' : '') + dec.intPart;
            for (let k = 0; k < intChars.length; k++) {
                const col = maxInt - intChars.length + k;
                svg += `<text x="${round1(gridStartX + col * cellW + cellW * 0.55)}" y="${round1(rowY)}" font-size="${fontSize}" fill="${fill}" text-anchor="middle"${wAttr}>${escapeXml(intChars[k])}</text>`;
            }
            if (dec.fracPart.length > 0) {
                svg += `<text x="${round1(dotX)}" y="${round1(rowY)}" font-size="${fontSize}" fill="${fill}" text-anchor="middle"${wAttr}>.</text>`;
                for (let k = 0; k < dec.fracPart.length; k++) {
                    const col = maxInt + k;
                    svg += `<text x="${round1(gridStartX + col * cellW + cellW * 0.55)}" y="${round1(rowY)}" font-size="${fontSize}" fill="${fill}" text-anchor="middle"${wAttr}>${escapeXml(dec.fracPart[k])}</text>`;
                }
            }
        };

        parsed.forEach((p, idx) => {
            y += rowH;
            if (idx === parsed.length - 1) {
                const opSym = isSub ? '\u2212' : '+';
                svg += `<text x="${round1(padX + opW * 0.45)}" y="${round1(y)}" font-size="${fontSize}" fill="${COLOR_ACCENT}" font-weight="700" text-anchor="middle">${opSym}</text>`;
            }
            drawDecRow(p, y, COLOR_INK, false);
        });

        const lineY = y + 9;
        svg += `<line x1="${round1(padX)}" y1="${round1(lineY)}" x2="${round1(totalW - padX + 4)}" y2="${round1(lineY)}" stroke="${COLOR_INK}" stroke-width="2"/>`;
        y += rowH + 6;
        if (resDec) {
            drawDecRow(resDec, y, COLOR_RESULT, true);
        } else {
            svg += renderExprSvg(resultStr, totalW - padX, y, { fontSize, fill: COLOR_RESULT, bold: true, anchor: 'end' });
        }

        return wrapSvg(totalW, y + padY + 6, isSub ? '引き算の筆算' : '足し算の筆算', svg);
    }

    function renderMul(spec) {
        const ops = getOperands(spec);
        if (ops.length < 2) return null;
        const a = parseExactDecimal(ops[0]);
        const b = parseExactDecimal(ops[1]);
        if (!a || !b) return null;

        const aIntStr = a.intPart + a.fracPart;
        const bIntStr = b.intPart + b.fracPart;
        const aBig = BigInt(aIntStr);
        const bBig = BigInt(bIntStr);
        const resNeg = a.neg !== b.neg && aBig !== 0n && bBig !== 0n;
        const resBig = aBig * bBig;
        const resFrac = a.fracPart.length + b.fracPart.length;
        const resStr = scaledBigToDecStr(resNeg ? -resBig : resBig, resFrac);
        const resDec = parseExactDecimal(resStr);

        const bDigits = bBig.toString();
        const partials = [];
        if (bDigits.length > 1) {
            for (let i = 0; i < bDigits.length; i++) {
                const d = BigInt(bDigits[bDigits.length - 1 - i]);
                const prod = aBig * d;
                if (prod === 0n && bDigits.length > 1) continue;
                partials.push({ str: prod.toString(), shift: i });
            }
            if (!partials.length) partials.push({ str: '0', shift: 0 });
        }

        const stage = parseOptionalInt(spec.fields.stage || spec.fields.max_steps);
        const shownPartials = (stage && stage > 0) ? partials.slice(0, stage) : partials;
        const isPartial = !!(stage && stage > 0 && stage < partials.length);

        const resDigitsLen = resDec.intPart.length + resDec.fracPart.length + (resDec.neg ? 1 : 0);
        const aDigitsLen = aIntStr.length + (a.neg ? 1 : 0);
        const bDigitsLen = bIntStr.length + (b.neg ? 1 : 0);
        const maxPartialCols = shownPartials.reduce((m, p) => Math.max(m, p.str.length + p.shift), 0);
        const totalCols = Math.max(resDigitsLen, aDigitsLen, bDigitsLen, maxPartialCols, 2);

        const fontSize = 20;
        const cellW = 20;
        const padX = 20;
        const padY = 16;
        const rowH = 30;
        const opW = 28;
        const gridStartX = padX + opW;
        const totalW = gridStartX + totalCols * cellW + padX;

        let y = padY;
        let svg = '';

        const drawDigitsWithDot = (dec, rowY, fill, bold) => {
            const wAttr = bold ? ' font-weight="700"' : '';
            const chars = (dec.neg ? '\u2212' : '') + dec.intPart + dec.fracPart;
            const startCol = totalCols - chars.length;
            for (let k = 0; k < chars.length; k++) {
                const col = startCol + k;
                svg += `<text x="${round1(gridStartX + col * cellW + cellW * 0.55)}" y="${round1(rowY)}" font-size="${fontSize}" fill="${fill}" text-anchor="middle"${wAttr}>${escapeXml(chars[k])}</text>`;
            }
            if (dec.fracPart.length > 0) {
                const dotCol = totalCols - dec.fracPart.length;
                svg += `<text x="${round1(gridStartX + dotCol * cellW)}" y="${round1(rowY)}" font-size="${fontSize}" fill="${fill}" text-anchor="middle"${wAttr}>.</text>`;
            }
        };

        y += rowH;
        drawDigitsWithDot(a, y, COLOR_INK, false);
        y += rowH;
        svg += `<text x="${round1(padX + opW * 0.45)}" y="${round1(y)}" font-size="${fontSize}" fill="${COLOR_ACCENT}" font-weight="700" text-anchor="middle">\u00D7</text>`;
        drawDigitsWithDot(b, y, COLOR_INK, false);

        const line1Y = y + 9;
        svg += `<line x1="${round1(padX)}" y1="${round1(line1Y)}" x2="${round1(totalW - padX + 4)}" y2="${round1(line1Y)}" stroke="${COLOR_INK}" stroke-width="2"/>`;
        y += 6;

        if (shownPartials.length > 0) {
            shownPartials.forEach((p) => {
                y += rowH;
                const endCol = totalCols - 1 - p.shift;
                const startCol = endCol - p.str.length + 1;
                for (let k = 0; k < p.str.length; k++) {
                    svg += `<text x="${round1(gridStartX + (startCol + k) * cellW + cellW * 0.55)}" y="${round1(y)}" font-size="${fontSize}" fill="${COLOR_INK}" text-anchor="middle">${escapeXml(p.str[k])}</text>`;
                }
            });
            if (!isPartial) {
                const line2Y = y + 9;
                svg += `<line x1="${round1(padX)}" y1="${round1(line2Y)}" x2="${round1(totalW - padX + 4)}" y2="${round1(line2Y)}" stroke="${COLOR_INK}" stroke-width="2"/>`;
                y += rowH + 6;
                drawDigitsWithDot(resDec, y, COLOR_RESULT, true);
            }
        } else {
            y += rowH;
            drawDigitsWithDot(resDec, y, COLOR_RESULT, true);
        }

        return wrapSvg(totalW, y + padY + 6, '掛け算の筆算', svg);
    }

    // -------------------------------------------------------------------------
    // 4. Synthetic Division (synthetic / kumitate)
    // -------------------------------------------------------------------------
    function renderSynthetic(spec) {
        const f = spec.fields;
        const coeffsRaw = f.coeffs || f.coefficients || '';
        const rootRaw = f.root || f.divisor || f.c || '';
        if (!coeffsRaw || !rootRaw) return null;

        const coeffTokens = splitCsv(coeffsRaw).filter((s) => s !== '');
        if (coeffTokens.length < 2) return null;

        const n = coeffTokens.length;
        const style = String(f.style || 'jp').trim().toLowerCase();
        const isLeft = style === 'left' || style === 'west';
        const stage = parseOptionalInt(f.stage || f.max_steps);
        const partialFlag = String(f.partial || '').toLowerCase() === 'true';

        let topRow = coeffTokens.map((t) => displaySign(normalizeUnicodeMath(t).trim()));
        let midRow = Array(n).fill('');
        let botRow = Array(n).fill('');
        const rootLabel = displaySign(normalizeUnicodeMath(rootRaw).trim());
        let isPartial = partialFlag;

        const explicitMul = f.mul || f.row2 || f.middle || '';
        const explicitBot = f.result || f.bottom || '';

        if (explicitMul || explicitBot) {
            if (explicitMul) {
                const parts = splitCsv(explicitMul);
                const offset = parts.length === n - 1 ? 1 : 0;
                for (let i = 0; i < parts.length && i + offset < n; i++) {
                    midRow[i + offset] = parts[i] ? displaySign(parts[i]) : '';
                }
            }
            if (explicitBot) {
                const parts = splitCsv(explicitBot);
                for (let i = 0; i < parts.length && i < n; i++) {
                    botRow[i] = parts[i] ? displaySign(parts[i]) : '';
                }
            }
            if (botRow[n - 1] === '') isPartial = true;
        } else {
            const cRats = coeffTokens.map(parseRat);
            const rRat = parseRat(rootRaw);
            if (!rRat || cRats.some((c) => !c)) return null;
            topRow = cRats.map((c) => formatRat(c, false, true));
            const maxCol = (stage && stage > 0) ? Math.min(n - 1, stage) : (n - 1);
            if (maxCol < n - 1) isPartial = true;

            const botRats = [];
            botRats[0] = cRats[0];
            botRow[0] = formatRat(botRats[0], false, true);
            for (let i = 1; i <= maxCol; i++) {
                const mVal = ratMul(botRats[i - 1], rRat);
                const bVal = ratAdd(cRats[i], mVal);
                midRow[i] = formatRat(mVal, false, true);
                botRats[i] = bVal;
                botRow[i] = formatRat(bVal, false, true);
            }
        }

        const fontSize = 18;
        const padX = 20;
        const padY = 16;
        const rowH = 32;
        const colWidths = Array(n).fill(40);
        for (let i = 0; i < n; i++) {
            colWidths[i] = Math.max(
                colWidths[i],
                measureExpr(topRow[i], fontSize) + 18,
                measureExpr(midRow[i], fontSize) + 18,
                measureExpr(botRow[i], fontSize) + 18
            );
        }
        const rootW = Math.max(38, measureExpr(rootLabel, fontSize) + 18);

        let curX = padX;
        let leftBracketX = 0;
        let rightBracketX = 0;
        const colRightX = [];
        const colLeftX = [];

        if (isLeft) {
            curX += rootW;
            leftBracketX = curX;
            curX += 12;
        }
        const coeffsStartX = curX;
        for (let i = 0; i < n; i++) {
            colLeftX.push(curX);
            curX += colWidths[i];
            colRightX.push(curX - 6);
        }
        const coeffsEndX = curX;
        if (!isLeft) {
            rightBracketX = curX + 6;
            curX = rightBracketX + rootW;
        }

        const totalW = curX + padX;
        const y0 = padY + 22;
        const y1 = y0 + rowH;
        const lineY = y1 + 10;
        const y2 = lineY + 26;
        const totalH = y2 + padY + 8;

        let svg = '';
        // Root and L-bracket
        if (isLeft) {
            svg += renderExprSvg(rootLabel, leftBracketX - 10, y0, { fontSize, fill: COLOR_ACCENT, bold: true, anchor: 'end' });
            svg += `<path d="M ${round1(leftBracketX)} ${round1(padY + 4)} L ${round1(leftBracketX)} ${round1(lineY)} L ${round1(coeffsEndX + 4)} ${round1(lineY)}" fill="none" stroke="${COLOR_INK}" stroke-width="2"/>`;
        } else {
            // Japanese style: top-right corner ⌋ around root + full horizontal bar
            svg += `<path d="M ${round1(rightBracketX)} ${round1(padY + 4)} L ${round1(rightBracketX)} ${round1(y0 + 8)} L ${round1(rightBracketX + rootW)} ${round1(y0 + 8)}" fill="none" stroke="${COLOR_INK}" stroke-width="2"/>`;
            svg += renderExprSvg(rootLabel, rightBracketX + rootW * 0.5, y0, { fontSize, fill: COLOR_ACCENT, bold: true, anchor: 'middle' });
            svg += `<line x1="${round1(coeffsStartX - 4)}" y1="${round1(lineY)}" x2="${round1(coeffsEndX + 4)}" y2="${round1(lineY)}" stroke="${COLOR_INK}" stroke-width="2"/>`;
        }

        // Top & Middle rows
        for (let i = 0; i < n; i++) {
            if (topRow[i]) svg += renderExprSvg(topRow[i], colRightX[i], y0, { fontSize, fill: COLOR_INK, anchor: 'end' });
            if (midRow[i]) svg += renderExprSvg(midRow[i], colRightX[i], y1, { fontSize, fill: COLOR_INK, anchor: 'end' });
        }

        // Remainder highlight box + vertical separator on bottom row
        const remLeft = colLeftX[n - 1] - 2;
        const remW = colWidths[n - 1] + 4;
        if (!isPartial && botRow[n - 1]) {
            svg += `<rect x="${round1(remLeft)}" y="${round1(lineY + 4)}" width="${round1(remW)}" height="28" rx="5" fill="${COLOR_RESULT_BG}" stroke="${COLOR_RESULT_BORDER}" stroke-width="1"/>`;
        }
        svg += `<line x1="${round1(remLeft - 2)}" y1="${round1(lineY + 2)}" x2="${round1(remLeft - 2)}" y2="${round1(y2 + 8)}" stroke="${COLOR_INK}" stroke-width="1.5"/>`;

        for (let i = 0; i < n; i++) {
            if (!botRow[i]) continue;
            const isRem = i === n - 1;
            const fill = isRem ? COLOR_RESULT : COLOR_ACCENT;
            svg += renderExprSvg(botRow[i], colRightX[i], y2, { fontSize, fill, bold: true, anchor: 'end' });
        }

        return wrapSvg(totalW, totalH, '組立除法', svg);
    }

    // -------------------------------------------------------------------------
    // 5. Ladder Division (ladder / sudare / gcd / lcm / factor)
    // -------------------------------------------------------------------------
    function smallestPrimeFactor(n) {
        if (n < 2n) return null;
        if (n % 2n === 0n) return 2n;
        if (n % 3n === 0n) return 3n;
        let d = 5n;
        while (d * d <= n && d <= 100000n) {
            if (n % d === 0n) return d;
            if (n % (d + 2n) === 0n) return d + 2n;
            d += 6n;
        }
        return n;
    }

    function computeAutoLadder(nums, mode) {
        const current = nums.slice();
        const rows = [];
        const maxSteps = 24;
        if (current.length === 1) {
            let v = current[0];
            while (v > 1n && rows.length < maxSteps) {
                const p = smallestPrimeFactor(v);
                if (!p || p === v) break;
                rows.push({ divisor: p.toString(), values: [v.toString()] });
                v = v / p;
            }
            rows.push({ divisor: '', values: [v.toString()] });
            return rows;
        }

        const isLcm = mode === 'lcm';
        let guard = 0;
        while (guard < maxSteps) {
            guard++;
            // Collect candidate prime factors
            let chosen = null;
            // First try common prime dividing ALL numbers
            let g = current[0];
            for (let i = 1; i < current.length; i++) g = gcdBig(g, current[i]);
            if (g > 1n) {
                chosen = smallestPrimeFactor(g);
            } else if (isLcm && current.length >= 3) {
                // In LCM mode for 3+ numbers, divide any pair sharing a prime factor
                let best = null;
                for (let i = 0; i < current.length; i++) {
                    for (let j = i + 1; j < current.length; j++) {
                        const pg = gcdBig(current[i], current[j]);
                        if (pg > 1n) {
                            const p = smallestPrimeFactor(pg);
                            if (p && (best === null || p < best)) best = p;
                        }
                    }
                }
                chosen = best;
            }
            if (!chosen) break;
            rows.push({ divisor: chosen.toString(), values: current.map((v) => v.toString()) });
            for (let i = 0; i < current.length; i++) {
                if (current[i] % chosen === 0n) current[i] = current[i] / chosen;
            }
        }
        rows.push({ divisor: '', values: current.map((v) => v.toString()) });
        return rows;
    }

    function renderLadder(spec, fallbackMode) {
        const f = spec.fields;
        let rows = []; // { divisor: string, values: string[] }

        if (spec.lists.steps && spec.lists.steps.length) {
            for (const line of spec.lists.steps) {
                const cleaned = line.replace(/^-\s+/, '').trim();
                if (!cleaned) continue;
                if (cleaned.includes('|')) {
                    const idx = cleaned.indexOf('|');
                    const div = cleaned.slice(0, idx).trim();
                    const vals = splitCsv(cleaned.slice(idx + 1)).filter(Boolean);
                    if (vals.length) rows.push({ divisor: div, values: vals });
                } else {
                    const vals = splitCsv(cleaned).filter(Boolean);
                    if (vals.length) rows.push({ divisor: '', values: vals });
                }
            }
        } else if (spec.lists.rows && spec.lists.rows.length) {
            const divs = f.divisors ? splitCsv(f.divisors) : [];
            spec.lists.rows.forEach((line, idx) => {
                const vals = splitCsv(line.replace(/^-\s+/, '').trim()).filter(Boolean);
                if (vals.length) rows.push({ divisor: (divs[idx] || '').trim(), values: vals });
            });
        } else if (f.numbers || f.operands || f.n) {
            const rawNums = splitCsv(f.numbers || f.operands || f.n).filter(Boolean);
            if (!rawNums.length) return null;
            const bigNums = [];
            for (const s of rawNums) {
                if (!/^\d+$/.test(s)) return null;
                const v = BigInt(s);
                if (v <= 0n) return null;
                bigNums.push(v);
            }
            const mode = String(f.mode || fallbackMode || (bigNums.length === 1 ? 'factor' : 'gcd')).toLowerCase();
            rows = computeAutoLadder(bigNums, mode);
        }

        if (!rows.length) return null;
        const stage = parseOptionalInt(f.stage || f.max_steps);
        const isPartial = !!(stage && stage > 0 && stage < rows.length - 1);
        if (stage && stage > 0 && stage + 1 < rows.length) {
            rows = rows.slice(0, stage + 1);
            rows[rows.length - 1] = { divisor: '', values: rows[rows.length - 1].values };
        }

        const colCount = Math.max(...rows.map((r) => r.values.length));
        if (colCount <= 0) return null;

        const fontSize = 18;
        const padX = 20;
        const padY = 14;
        const rowH = 34;

        const divW = Math.max(32, ...rows.map((r) => r.divisor ? measureExpr(r.divisor, fontSize) + 12 : 0));
        const colWidths = Array(colCount).fill(36);
        rows.forEach((r) => {
            r.values.forEach((v, c) => {
                colWidths[c] = Math.max(colWidths[c], measureExpr(v, fontSize) + 20);
            });
        });

        const bracketX = padX + divW + 6;
        const colRightX = [];
        let curX = bracketX + 12;
        for (let c = 0; c < colCount; c++) {
            curX += colWidths[c];
            colRightX.push(curX - 6);
        }
        const lineEndX = curX + 6;
        const totalW = lineEndX + padX;

        let svg = '';
        let y = padY;
        rows.forEach((row, idx) => {
            const topY = y + 4;
            y += rowH;
            const textY = y - 8;
            const isFinal = !isPartial && idx === rows.length - 1 && !row.divisor;

            if (row.divisor) {
                svg += renderExprSvg(row.divisor, bracketX - 8, textY, { fontSize, fill: COLOR_ACCENT, bold: true, anchor: 'end' });
                // Japanese L-bracket: vertical bar on left + underline beneath numbers
                svg += `<path d="M ${round1(bracketX)} ${round1(topY)} L ${round1(bracketX)} ${round1(y)} L ${round1(lineEndX)} ${round1(y)}" fill="none" stroke="${COLOR_INK}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>`;
            }
            for (let c = 0; c < row.values.length; c++) {
                svg += renderExprSvg(row.values[c], colRightX[c], textY, {
                    fontSize,
                    fill: isFinal ? COLOR_RESULT : COLOR_INK,
                    bold: isFinal,
                    anchor: 'end'
                });
            }
        });

        return wrapSvg(totalW, y + padY + 4, 'すだれ算（連除法）', svg);
    }

    // -------------------------------------------------------------------------
    // 6. Cross Factoring / Tasukigake (tasuki / cross)
    // -------------------------------------------------------------------------
    function parseLinearToken(raw) {
        const s = normalizeUnicodeMath(raw).trim();
        const r = parseRat(s);
        if (r) return { coeff: r, suffix: '' };
        const m = s.match(/^([+-]?\s*(?:\d+(?:\/\d+)?|\d+(?:\.\d+)?)?)([A-Za-z]+)$/);
        if (m) {
            const cPart = m[1].replace(/\s+/g, '');
            const c = (cPart === '' || cPart === '+') ? rat(1n) : (cPart === '-' ? rat(-1n) : parseRat(cPart));
            if (c) return { coeff: c, suffix: m[2] };
        }
        return null;
    }

    function formatLinearProduct(t1, t2) {
        const c = ratMul(t1.coeff, t2.coeff);
        const suf = t1.suffix + t2.suffix;
        if (!suf) return formatRat(c, false, true);
        if (ratIsZero(c)) return '0';
        const neg = c.n < 0n;
        const a = ratAbs(c);
        const isOne = a.n === 1n && a.d === 1n;
        const varDisp = (t1.suffix && t1.suffix === t2.suffix) ? `${t1.suffix}^2` : suf;
        const cStr = isOne ? '' : formatRat(a, false, true);
        return (neg ? '\u2212' : '') + cStr + varDisp;
    }

    function renderTasuki(spec) {
        const f = spec.fields;
        const leftParts = splitCsv(f.left || f.a || '').filter(Boolean);
        const rightParts = splitCsv(f.right || f.c || '').filter(Boolean);
        if (leftParts.length < 2 || rightParts.length < 2) return null;

        const pRaw = leftParts[0];
        const rRaw = leftParts[1];
        const qRaw = rightParts[0];
        const sRaw = rightParts[1];

        const explicitCross = f.cross ? splitCsv(f.cross) : [];
        const explicitBottom = f.bottom ? splitCsv(f.bottom) : [];

        const pTok = parseLinearToken(pRaw);
        const rTok = parseLinearToken(rRaw);
        const qTok = parseLinearToken(qRaw);
        const sTok = parseLinearToken(sRaw);

        // Top-right result = r * q (bottom-left going UP-RIGHT through top-right)
        // Bottom-right result = p * s (top-left going DOWN-RIGHT through bottom-right)
        let topCross = explicitCross[0] ? displaySign(explicitCross[0]) : '';
        let botCross = explicitCross[1] ? displaySign(explicitCross[1]) : '';
        let botLeft = explicitBottom[0] ? displaySign(explicitBottom[0]) : '';
        let botMid = explicitBottom[1] ? displaySign(explicitBottom[1]) : '';
        let botSum = explicitBottom[2] ? displaySign(explicitBottom[2]) : '';
        let numericSum = null;

        if (pTok && rTok && qTok && sTok) {
            if (!botLeft) botLeft = formatLinearProduct(pTok, rTok);
            if (!botMid) botMid = formatLinearProduct(qTok, sTok);
            if (!topCross) topCross = formatLinearProduct(rTok, qTok);
            if (!botCross) botCross = formatLinearProduct(pTok, sTok);
            const sumRat = ratAdd(ratMul(rTok.coeff, qTok.coeff), ratMul(pTok.coeff, sTok.coeff));
            numericSum = sumRat;
            if (!botSum) {
                const sameSuf = (rTok.suffix + qTok.suffix) === (pTok.suffix + sTok.suffix) ? (rTok.suffix + qTok.suffix) : '';
                if (!sameSuf) {
                    botSum = formatRat(sumRat, false, true);
                } else if (ratIsZero(sumRat)) {
                    botSum = '0';
                } else {
                    const neg = sumRat.n < 0n;
                    const a = ratAbs(sumRat);
                    const cStr = (a.n === 1n && a.d === 1n) ? '' : formatRat(a, false, true);
                    botSum = (neg ? '\u2212' : '') + cStr + sameSuf;
                }
            }
        } else {
            if (!topCross) topCross = `${displaySign(rRaw)}·${displaySign(qRaw)}`;
            if (!botCross) botCross = `${displaySign(pRaw)}·${displaySign(sRaw)}`;
            if (!botLeft) botLeft = `${displaySign(pRaw)}·${displaySign(rRaw)}`;
            if (!botMid) botMid = `${displaySign(qRaw)}·${displaySign(sRaw)}`;
            if (!botSum) botSum = `${topCross} + ${botCross}`;
        }

        let status = String(f.status || '').trim().toLowerCase();
        if (!status && f.target && numericSum) {
            const tTok = parseLinearToken(f.target);
            if (tTok) {
                status = (tTok.coeff.n === numericSum.n && tTok.coeff.d === numericSum.d) ? 'ok' : 'ng';
            }
        }
        const sumColor = status === 'ng' ? COLOR_ERROR : COLOR_RESULT;

        const fontSize = 18;
        const padX = 24;
        const padY = 18;
        const crossGap = 62;
        const arrowGap = 44;

        const wLeft = Math.max(44, measureExpr(pRaw, fontSize), measureExpr(rRaw, fontSize), measureExpr(botLeft, fontSize)) + 12;
        const wMid = Math.max(44, measureExpr(qRaw, fontSize), measureExpr(sRaw, fontSize), measureExpr(botMid, fontSize)) + 12;
        const wRight = Math.max(48, measureExpr(topCross, fontSize), measureExpr(botCross, fontSize), measureExpr(botSum, fontSize)) + 16;

        const col1Cx = padX + wLeft / 2;
        const col2Cx = padX + wLeft + crossGap + wMid / 2;
        const col3Cx = padX + wLeft + crossGap + wMid + arrowGap + wRight / 2;
        const totalW = padX + wLeft + crossGap + wMid + arrowGap + wRight + padX;

        const yTop = padY + 20;
        const yBot = yTop + 56;
        const lineY = yBot + 16;
        const yRes = lineY + 26;

        let svg = '';
        // Column 1 (left)
        svg += renderExprSvg(pRaw, col1Cx, yTop, { fontSize, fill: COLOR_ACCENT, bold: true, anchor: 'middle' });
        svg += renderExprSvg(rRaw, col1Cx, yBot, { fontSize, fill: COLOR_ACCENT, bold: true, anchor: 'middle' });
        // Column 2 (right)
        svg += renderExprSvg(qRaw, col2Cx, yTop, { fontSize, fill: COLOR_ACCENT, bold: true, anchor: 'middle' });
        svg += renderExprSvg(sRaw, col2Cx, yBot, { fontSize, fill: COLOR_ACCENT, bold: true, anchor: 'middle' });

        // Crossing diagonal lines between Column 1 and Column 2
        const x1Edge = padX + wLeft + 4;
        const x2Edge = padX + wLeft + crossGap - 4;
        const yTopMid = yTop - 6;
        const yBotMid = yBot - 6;
        svg += `<line x1="${round1(x1Edge)}" y1="${round1(yTopMid)}" x2="${round1(x2Edge)}" y2="${round1(yBotMid)}" stroke="${COLOR_MUTED}" stroke-width="1.8" stroke-linecap="round"/>`;
        svg += `<line x1="${round1(x1Edge)}" y1="${round1(yBotMid)}" x2="${round1(x2Edge)}" y2="${round1(yTopMid)}" stroke="${COLOR_MUTED}" stroke-width="1.8" stroke-linecap="round"/>`;

        // Horizontal arrows from Column 2 to Column 3
        const ax1 = padX + wLeft + crossGap + wMid + 4;
        const ax2 = ax1 + arrowGap - 10;
        [yTopMid, yBotMid].forEach((ay) => {
            svg += `<line x1="${round1(ax1)}" y1="${round1(ay)}" x2="${round1(ax2)}" y2="${round1(ay)}" stroke="${COLOR_MUTED}" stroke-width="1.6"/>`;
            svg += `<path d="M ${round1(ax2 - 6)} ${round1(ay - 4)} L ${round1(ax2 + 1)} ${round1(ay)} L ${round1(ax2 - 6)} ${round1(ay + 4)}" fill="none" stroke="${COLOR_MUTED}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>`;
        });

        // Column 3 (cross products)
        svg += renderExprSvg(topCross, col3Cx, yTop, { fontSize, fill: COLOR_INK, anchor: 'middle' });
        svg += renderExprSvg(botCross, col3Cx, yBot, { fontSize, fill: COLOR_INK, anchor: 'middle' });

        // Horizontal bars under each column
        svg += `<line x1="${round1(padX)}" y1="${round1(lineY)}" x2="${round1(padX + wLeft)}" y2="${round1(lineY)}" stroke="${COLOR_INK}" stroke-width="1.8"/>`;
        svg += `<line x1="${round1(padX + wLeft + crossGap)}" y1="${round1(lineY)}" x2="${round1(padX + wLeft + crossGap + wMid)}" y2="${round1(lineY)}" stroke="${COLOR_INK}" stroke-width="1.8"/>`;
        svg += `<line x1="${round1(padX + wLeft + crossGap + wMid + arrowGap)}" y1="${round1(lineY)}" x2="${round1(totalW - padX)}" y2="${round1(lineY)}" stroke="${COLOR_INK}" stroke-width="1.8"/>`;

        // Bottom totals
        svg += renderExprSvg(botLeft, col1Cx, yRes, { fontSize, fill: COLOR_INK, bold: true, anchor: 'middle' });
        svg += renderExprSvg(botMid, col2Cx, yRes, { fontSize, fill: COLOR_INK, bold: true, anchor: 'middle' });
        const badge = status === 'ok' ? ' ○' : (status === 'ng' ? ' ×' : '');
        svg += renderExprSvg(botSum + badge, col3Cx, yRes, { fontSize, fill: sumColor, bold: true, anchor: 'middle' });

        let totalH = yRes + padY + 6;
        if (f.caption) {
            const capY = yRes + 26;
            svg += renderExprSvg(f.caption, totalW / 2, capY, { fontSize: 13, fill: COLOR_MUTED, anchor: 'middle' });
            totalH = capY + 14;
        }
        return wrapSvg(totalW, totalH, 'たすき掛けの図', svg);
    }

    // -------------------------------------------------------------------------
    // Public API
    // -------------------------------------------------------------------------
    function renderSvg(raw) {
        try {
            const spec = parseSpec(raw);
            if (!spec) return '';
            const type = String(spec.fields.type || '').trim().toLowerCase();
            switch (type) {
                case 'polydiv':
                case 'poly_div':
                case 'polynomial_division':
                    return renderPolyDiv(spec) || '';
                case 'longdiv':
                case 'long_div':
                case 'div':
                case 'numdiv':
                    return renderLongDiv(spec) || '';
                case 'add':
                case 'addition':
                    return renderAddSub(spec, false) || '';
                case 'sub':
                case 'subtraction':
                    return renderAddSub(spec, true) || '';
                case 'mul':
                case 'multiply':
                case 'multiplication':
                    return renderMul(spec) || '';
                case 'arith': {
                    const op = String(spec.fields.op || '+').trim();
                    if (op === '-' || op === '\u2212') return renderAddSub(spec, true) || '';
                    if (op === '*' || op === 'x' || op === '×' || op === '\u00D7') return renderMul(spec) || '';
                    if (op === '/' || op === '÷' || op === '\u00F7') return renderLongDiv(spec) || '';
                    return renderAddSub(spec, false) || '';
                }
                case 'synthetic':
                case 'kumitate':
                case 'synthetic_division':
                    return renderSynthetic(spec) || '';
                case 'ladder':
                case 'sudare':
                case 'factor':
                case 'gcd':
                case 'lcm':
                    return renderLadder(spec, type === 'lcm' ? 'lcm' : (type === 'factor' ? 'factor' : 'gcd')) || '';
                case 'tasuki':
                case 'cross':
                case 'tasukigake':
                    return renderTasuki(spec) || '';
                default:
                    return '';
            }
        } catch (err) {
            return '';
        }
    }

    function hashKey(str) {
        let h = 2166136261;
        for (let i = 0; i < str.length; i++) {
            h ^= str.charCodeAt(i);
            h = Math.imul(h, 16777619);
        }
        return (h >>> 0).toString(16);
    }

    function renderHtml(raw) {
        const svg = renderSvg(raw);
        if (!svg) return '';
        const src = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
        const key = hashKey(svg);
        return `<span class="mathcalc-render" data-svg-key="${key}"><img src="${src}" alt="筆算" loading="lazy" decoding="async"></span>`;
    }

    function toPlainText(raw) {
        const spec = parseSpec(raw);
        if (!spec) return '［筆算］';
        const f = spec.fields;
        const type = String(f.type || '').trim().toLowerCase();
        if (type === 'polydiv' || type === 'poly_div' || type === 'longdiv' || type === 'div' || type === 'numdiv') {
            return `［筆算: ${f.dividend || ''} ÷ ${f.divisor || f.div || ''}］`;
        }
        if (type === 'add' || type === 'sub' || type === 'mul') {
            const sym = type === 'add' ? ' + ' : (type === 'sub' ? ' − ' : ' × ');
            return `［筆算: ${getOperands(spec).join(sym)}］`;
        }
        if (type === 'synthetic' || type === 'kumitate') {
            return `［組立除法: 係数(${f.coeffs || ''}), 値=${f.root || ''}］`;
        }
        if (type === 'ladder' || type === 'sudare' || type === 'gcd' || type === 'lcm' || type === 'factor') {
            return `［すだれ算: ${f.numbers || (spec.lists.steps && spec.lists.steps[0]) || ''}］`;
        }
        if (type === 'tasuki' || type === 'cross' || type === 'tasukigake') {
            return `［たすき掛け: (${f.left || ''}) × (${f.right || ''})］`;
        }
        return '［筆算］';
    }

    const api = {
        renderSvg,
        renderHtml,
        toPlainText,
        parseSpec
    };

    if (typeof module !== 'undefined' && module.exports) {
        module.exports = api;
    }
    if (root && typeof root === 'object') {
        root.MathCalc = api;
    }
})(typeof window !== 'undefined' ? window : (typeof globalThis !== 'undefined' ? globalThis : this));
