        function getMhtmlPreviewServerUrl(rawUrl) {
            if (!rawUrl) return '';
            try {
                const parsed = new URL(String(rawUrl), window.location.origin);
                if (parsed.origin !== window.location.origin) return '';
                if (parsed.pathname.startsWith('/files/preview/')) return parsed.pathname + parsed.search;
                if (parsed.pathname.startsWith('/files/') && !parsed.pathname.startsWith('/files/thumb/')) {
                    return '/files/preview/' + parsed.pathname.slice('/files/'.length) + parsed.search;
                }
            } catch (e) {}
            return '';
        }
        function decodeMhtmlQuotedPrintable(input) {
            const cleaned = String(input || '').replace(/=\r?\n/g, '');
            const bytes = [];
            for (let i = 0; i < cleaned.length; i++) {
                if (cleaned[i] === '=' && i + 2 < cleaned.length && /^[0-9a-fA-F]{2}$/.test(cleaned.slice(i + 1, i + 3))) {
                    bytes.push(parseInt(cleaned.slice(i + 1, i + 3), 16));
                    i += 2;
                } else {
                    bytes.push(cleaned.charCodeAt(i) & 0xff);
                }
            }
            return new Uint8Array(bytes);
        }
        function decodeMhtmlBase64(input) {
            const clean = String(input || '').replace(/\s+/g, '');
            const bin = atob(clean);
            const bytes = new Uint8Array(bin.length);
            for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
            return bytes;
        }
        function decodeMhtmlBytes(bytes, charset) {
            const label = String(charset || '').trim().toLowerCase() || 'utf-8';
            try {
                return new TextDecoder(label).decode(bytes);
            } catch (e) {
                return new TextDecoder('utf-8').decode(bytes);
            }
        }
        function splitMimePart(raw) {
            const text = String(raw || '');
            const idxCrLf = text.indexOf('\r\n\r\n');
            const idxLf = text.indexOf('\n\n');
            let splitAt = -1;
            let sepLen = 0;
            if (idxCrLf >= 0 && (idxLf < 0 || idxCrLf < idxLf)) {
                splitAt = idxCrLf;
                sepLen = 4;
            } else if (idxLf >= 0) {
                splitAt = idxLf;
                sepLen = 2;
            }
            const headerRaw = splitAt >= 0 ? text.slice(0, splitAt) : '';
            const body = splitAt >= 0 ? text.slice(splitAt + sepLen) : text;
            const headers = {};
            const lines = headerRaw.replace(/\r?\n[ \t]+/g, ' ').split(/\r?\n/);
            lines.forEach((line) => {
                const colon = line.indexOf(':');
                if (colon > 0) {
                    const key = line.slice(0, colon).trim().toLowerCase();
                    const val = line.slice(colon + 1).trim();
                    headers[key] = val;
                }
            });
            return { headers, body };
        }
        function getMimeHeaderParam(headerVal, paramName) {
            const re = new RegExp(`(?:^|;)\\s*${paramName}\\s*=\\s*(?:"([^"]*)"|([^;\\s]*))`, 'i');
            const m = String(headerVal || '').match(re);
            return m ? (m[1] !== undefined ? m[1] : m[2] || '').trim() : '';
        }
        function collectLocalMhtmlParts(headers, body, out, maxParts = 300, depth = 0) {
            if (out.length >= maxParts || depth > 8) return;
            const ctype = headers['content-type'] || '';
            const boundary = getMimeHeaderParam(ctype, 'boundary');
            if (/^multipart\//i.test(ctype) && boundary) {
                const marker = `--${boundary}`;
                const chunks = body.split(marker);
                for (let i = 1; i < chunks.length && out.length < maxParts; i++) {
                    const chunk = chunks[i];
                    if (chunk.startsWith('--')) break;
                    const trimmed = chunk.replace(/^\r?\n/, '');
                    const parsed = splitMimePart(trimmed);
                    collectLocalMhtmlParts(parsed.headers, parsed.body, out, maxParts, depth + 1);
                }
                return;
            }
            out.push({ headers, body });
        }
        function buildLocalMhtmlPreviewHtml(rawBytes) {
            const rawText = new TextDecoder('iso-8859-1').decode(rawBytes);
            const root = splitMimePart(rawText);
            const parts = [];
            collectLocalMhtmlParts(root.headers, root.body, parts);
            let mainHtml = '';
            let plainText = '';
            const resources = new Map();
            let totalBytes = 0;
            const maxTotalBytes = 15 * 1024 * 1024;
            for (const part of parts) {
                const ctypeRaw = part.headers['content-type'] || 'text/plain';
                const ctype = ctypeRaw.split(';')[0].trim().toLowerCase() || 'text/plain';
                const encoding = (part.headers['content-transfer-encoding'] || '').trim().toLowerCase();
                const charset = getMimeHeaderParam(ctypeRaw, 'charset');
                let payload;
                try {
                    if (encoding === 'base64') payload = decodeMhtmlBase64(part.body);
                    else if (encoding === 'quoted-printable') payload = decodeMhtmlQuotedPrintable(part.body);
                    else payload = new TextEncoder().encode(part.body);
                } catch (e) {
                    continue;
                }
                if (ctype === 'text/html' && !mainHtml) {
                    mainHtml = decodeMhtmlBytes(payload, charset);
                } else if (ctype === 'text/plain' && !plainText) {
                    plainText = decodeMhtmlBytes(payload, charset);
                } else if (/^(image|font|audio|video)\//.test(ctype) || ctype === 'text/css') {
                    if (payload.length > 5 * 1024 * 1024 || totalBytes + payload.length > maxTotalBytes) continue;
                    totalBytes += payload.length;
                    const entry = { ctype, payload, charset };
                    const cid = (part.headers['content-id'] || '').trim().replace(/^<|>$/g, '').toLowerCase();
                    const loc = (part.headers['content-location'] || '').trim();
                    if (cid) resources.set(`cid:${cid}`, entry);
                    if (loc) {
                        resources.set(loc, entry);
                        resources.set(loc.split('#')[0].split('?')[0], entry);
                    }
                }
            }
            const toDataUri = (entry) => {
                if (!entry) return '';
                let bin = '';
                const chunk = 0x8000;
                for (let i = 0; i < entry.payload.length; i += chunk) {
                    bin += String.fromCharCode(...entry.payload.subarray(i, i + chunk));
                }
                return `data:${entry.ctype};base64,${btoa(bin)}`;
            };
            const lookup = (ref) => {
                const key = String(ref || '').trim();
                if (!key || key.startsWith('#') || /^data:/i.test(key)) return null;
                if (/^cid:/i.test(key)) return resources.get(`cid:${key.slice(4).replace(/^<|>$/g, '').toLowerCase()}`) || null;
                return resources.get(key) || resources.get(key.split('#')[0].split('?')[0]) || null;
            };
            if (!mainHtml) {
                const safeText = escapeHtml(plainText || 'プレビュー可能な本文が見つかりませんでした。');
                return `<!doctype html><html><head><meta charset="utf-8"><meta name="referrer" content="no-referrer"><style>body{margin:0;padding:16px;font:13px/1.6 ui-monospace,monospace;background:#fff;color:#0f172a}pre{white-space:pre-wrap;word-break:break-word;margin:0}</style></head><body><pre>${safeText}</pre></body></html>`;
            }
            const parser = new DOMParser();
            const doc = parser.parseFromString(mainHtml, 'text/html');
            doc.querySelectorAll('script,iframe,frame,frameset,object,embed,applet,base,noscript').forEach((el) => el.remove());
            doc.querySelectorAll('meta[http-equiv]').forEach((el) => {
                const eq = (el.getAttribute('http-equiv') || '').trim().toLowerCase();
                if (['refresh', 'content-security-policy', 'set-cookie'].includes(eq)) el.remove();
            });
            doc.querySelectorAll('link').forEach((el) => {
                const rel = (el.getAttribute('rel') || '').toLowerCase();
                if (rel.includes('stylesheet')) {
                    const entry = lookup(el.getAttribute('href') || '');
                    if (entry && entry.ctype === 'text/css') {
                        const styleEl = doc.createElement('style');
                        styleEl.textContent = decodeMhtmlBytes(entry.payload, entry.charset);
                        el.replaceWith(styleEl);
                        return;
                    }
                }
                el.remove();
            });
            doc.querySelectorAll('*').forEach((el) => {
                Array.from(el.attributes).forEach((attr) => {
                    const name = attr.name.toLowerCase();
                    if (name.startsWith('on') || name === 'srcdoc' || name === 'formaction') {
                        el.removeAttribute(attr.name);
                        return;
                    }
                    const val = attr.value || '';
                    if (name === 'src' || name === 'poster' || name === 'background') {
                        if (/^\s*(javascript|vbscript):/i.test(val)) {
                            el.removeAttribute(attr.name);
                        } else if (!/^data:/i.test(val)) {
                            const entry = lookup(val);
                            if (entry && entry.ctype !== 'text/css') el.setAttribute(attr.name, toDataUri(entry));
                            else if (['IMG', 'SOURCE', 'AUDIO', 'VIDEO'].includes(el.tagName)) el.removeAttribute(attr.name);
                        }
                    } else if (name === 'href' && /^\s*(javascript|vbscript):/i.test(val)) {
                        el.setAttribute(attr.name, '#');
                    }
                });
            });
            if (doc.head) {
                const csp = doc.createElement('meta');
                csp.setAttribute('http-equiv', 'Content-Security-Policy');
                csp.setAttribute('content', "default-src 'none'; img-src data:; style-src 'unsafe-inline' data:; font-src data:; media-src data:; base-uri 'none'; form-action 'none';");
                doc.head.insertBefore(csp, doc.head.firstChild);
            }
            return '<!doctype html>' + (doc.documentElement ? doc.documentElement.outerHTML : '');
        }
        function buildFileViewerFallback(url) {
            const fallback = document.createElement('div');
            fallback.className = 'fallback';
            fallback.appendChild(document.createTextNode('この形式はプレビューできません。'));
            const actions = document.createElement('div');
            actions.className = 'mt-3 flex justify-center gap-2';
            const download = document.createElement('a');
            download.href = String(url);
            download.download = '';
            download.className = 'px-3 py-1 bg-gray-800 text-white rounded text-xs border border-gray-700';
            download.textContent = 'ダウンロード';
            const open = document.createElement('a');
            open.href = String(url);
            open.target = '_blank';
            open.rel = 'noopener noreferrer';
            open.className = download.className;
            open.textContent = '新しいタブで開く';
            actions.append(download, open);
            fallback.appendChild(actions);
            return fallback;
        }
