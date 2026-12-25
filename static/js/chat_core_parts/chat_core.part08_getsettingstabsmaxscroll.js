        function getSettingsTabsMaxScroll(tabs) {
            if (!tabs) return 0;
            return Math.max(0, tabs.scrollWidth - tabs.clientWidth);
        }
        function syncSettingsTabsOverflow() {
            const wrap = get('settings-tabs-wrap');
            const tabs = get('settings-tabs');
            const leftBtn = get('settings-tabs-arrow-left');
            const rightBtn = get('settings-tabs-arrow-right');
            if (!wrap || !tabs) return;
            const max = getSettingsTabsMaxScroll(tabs);
            const left = tabs.scrollLeft;
            const canLeft = max > 2 && left > 2;
            const canRight = max > 2 && left < max - 2;
            wrap.classList.toggle('can-scroll', max > 2);
            wrap.classList.toggle('can-scroll-left', canLeft);
            wrap.classList.toggle('can-scroll-right', canRight);
            if (leftBtn) {
                leftBtn.disabled = !canLeft;
                leftBtn.setAttribute('aria-hidden', canLeft ? 'false' : 'true');
            }
            if (rightBtn) {
                rightBtn.disabled = !canRight;
                rightBtn.setAttribute('aria-hidden', canRight ? 'false' : 'true');
            }
        }
        function refreshSettingsTabsScroll() {
            initSettingsTabsScroll();
            initSettingsSwipeNav();
            syncSettingsTabsOverflow();
        }
        function initSettingsTabsScroll() {
            const wrap = get('settings-tabs-wrap');
            const tabs = get('settings-tabs');
            const leftBtn = get('settings-tabs-arrow-left');
            const rightBtn = get('settings-tabs-arrow-right');
            if (!wrap || !tabs || !leftBtn || !rightBtn) return;
            if (wrap.dataset.scrollBound === '1') {
                syncSettingsTabsOverflow();
                return;
            }
            wrap.dataset.scrollBound = '1';
            const EDGE_PX = 56;
            let holdTimer = 0;
            let holdRaf = 0;
            let holdDir = 0;

            const updateEdgeHover = (clientX) => {
                const rect = wrap.getBoundingClientRect();
                if (!rect.width) return;
                const x = clientX - rect.left;
                wrap.classList.toggle('is-edge-left', x >= 0 && x <= EDGE_PX);
                wrap.classList.toggle('is-edge-right', x >= rect.width - EDGE_PX && x <= rect.width);
            };
            const clearEdgeHover = () => {
                if (holdDir) return;
                wrap.classList.remove('is-edge-left', 'is-edge-right');
            };
            const scrollTabsBy = (delta, smooth) => {
                const max = getSettingsTabsMaxScroll(tabs);
                if (max <= 0 || !delta) return;
                const next = Math.max(0, Math.min(max, tabs.scrollLeft + delta));
                if (smooth && typeof tabs.scrollTo === 'function') {
                    tabs.scrollTo({ left: next, behavior: 'smooth' });
                } else {
                    tabs.scrollLeft = next;
                }
                syncSettingsTabsOverflow();
            };
            const stopHold = () => {
                holdDir = 0;
                if (holdTimer) { clearTimeout(holdTimer); holdTimer = 0; }
                if (holdRaf) { cancelAnimationFrame(holdRaf); holdRaf = 0; }
            };
            const startHold = (dir) => {
                stopHold();
                holdDir = dir;
                wrap.classList.toggle('is-edge-left', dir < 0);
                wrap.classList.toggle('is-edge-right', dir > 0);
                scrollTabsBy(dir * Math.max(120, tabs.clientWidth * 0.55), true);
                holdTimer = setTimeout(() => {
                    const step = () => {
                        if (!holdDir) return;
                        scrollTabsBy(holdDir * 14, false);
                        holdRaf = requestAnimationFrame(step);
                    };
                    holdRaf = requestAnimationFrame(step);
                }, 280);
            };

            wrap.addEventListener('pointermove', (e) => {
                if (e.pointerType === 'touch') return;
                updateEdgeHover(e.clientX);
            });
            wrap.addEventListener('pointerenter', (e) => {
                if (e.pointerType === 'touch') return;
                updateEdgeHover(e.clientX);
            });
            wrap.addEventListener('pointerleave', (e) => {
                if (e.pointerType === 'touch') return;
                stopHold();
                clearEdgeHover();
            });
            wrap.addEventListener('wheel', (e) => {
                const max = getSettingsTabsMaxScroll(tabs);
                if (max <= 2) return;
                const primarilyVertical = Math.abs(e.deltaY) >= Math.abs(e.deltaX);
                const delta = primarilyVertical ? e.deltaY : e.deltaX;
                if (!delta) return;
                const next = Math.max(0, Math.min(max, tabs.scrollLeft + delta));
                if (next === tabs.scrollLeft) return;
                e.preventDefault();
                tabs.scrollLeft = next;
                syncSettingsTabsOverflow();
            }, { passive: false });
            leftBtn.addEventListener('pointerdown', (e) => {
                if (e.button != null && e.button !== 0) return;
                e.preventDefault();
                startHold(-1);
            });
            rightBtn.addEventListener('pointerdown', (e) => {
                if (e.button != null && e.button !== 0) return;
                e.preventDefault();
                startHold(1);
            });
            leftBtn.addEventListener('click', (e) => { e.preventDefault(); e.stopPropagation(); });
            rightBtn.addEventListener('click', (e) => { e.preventDefault(); e.stopPropagation(); });
            window.addEventListener('pointerup', stopHold);
            window.addEventListener('pointercancel', stopHold);
            window.addEventListener('blur', stopHold);
            tabs.addEventListener('scroll', syncSettingsTabsOverflow, { passive: true });
            window.addEventListener('resize', syncSettingsTabsOverflow);
            if (typeof ResizeObserver !== 'undefined') {
                try {
                    const ro = new ResizeObserver(() => syncSettingsTabsOverflow());
                    ro.observe(tabs);
                    ro.observe(wrap);
                } catch (_) {}
            }
            syncSettingsTabsOverflow();
        }
        // region: Chat auto-scroll and scroll-to-bottom
        initSettingsTabsScroll();
        const chatContainer = get('chat-container');
        const scrollToBottomBtn = get('scroll-to-bottom-btn');
        const CHAT_BOTTOM_THRESHOLD = 64;
        let chatAutoScrollFrame = 0;
        let chatTouchY = null;
        let chatScrollbarDragging = false;
        let chatManualScrollPaused = false;
        let chatManualResumeArmed = false;
        let chatManualPauseIntent = false;
        let chatPauseIntentTimer = 0;
        let chatLastScrollTop = chatContainer ? chatContainer.scrollTop : 0;

        function isChatNearBottom() {
            if (!chatContainer) return true;
            return (chatContainer.scrollHeight - chatContainer.scrollTop - chatContainer.clientHeight) <= CHAT_BOTTOM_THRESHOLD;
        }

        function syncScrollToBottomButton() {
            if (!scrollToBottomBtn) return;
            const shouldShow = !userAutoScroll && !isChatNearBottom();
            scrollToBottomBtn.classList.toggle('hidden', !shouldShow);
        }

        function clearChatAutoScrollPauseIntent() {
            chatManualPauseIntent = false;
            if (chatPauseIntentTimer) {
                clearTimeout(chatPauseIntentTimer);
                chatPauseIntentTimer = 0;
            }
        }

        function armChatAutoScrollPause() {
            if (!chatContainer || chatManualScrollPaused) return;
            chatManualPauseIntent = true;
            if (chatPauseIntentTimer) clearTimeout(chatPauseIntentTimer);
            chatPauseIntentTimer = setTimeout(() => {
                chatManualPauseIntent = false;
                chatPauseIntentTimer = 0;
            }, 500);
        }

        function pauseChatAutoScroll() {
            if (!chatContainer) return;
            if (chatAutoScrollFrame) {
                cancelAnimationFrame(chatAutoScrollFrame);
                chatAutoScrollFrame = 0;
            }
            clearChatAutoScrollPauseIntent();
            chatManualScrollPaused = true;
            chatManualResumeArmed = false;
            userAutoScroll = false;
            syncScrollToBottomButton();
        }

        function resumeChatAutoScroll(options = {}) {
            clearChatAutoScrollPauseIntent();
            chatManualScrollPaused = false;
            chatManualResumeArmed = false;
            userAutoScroll = true;
            if (chatContainer) {
                if (options.scroll !== false) chatContainer.scrollTop = chatContainer.scrollHeight;
                chatLastScrollTop = chatContainer.scrollTop;
            }
            if (options.scroll === false) syncScrollToBottomButton();
            else scrollToBottom();
        }

        function performChatAutoScroll() {
            chatAutoScrollFrame = 0;
            if (!chatContainer || !userAutoScroll) return;
            chatContainer.scrollTop = chatContainer.scrollHeight;
            syncScrollToBottomButton();
        }

        function scrollToBottom(force = false) {
            if (!chatContainer) return;
            if (force) {
                clearChatAutoScrollPauseIntent();
                chatManualScrollPaused = false;
                chatManualResumeArmed = false;
                userAutoScroll = true;
            }
            if (!userAutoScroll) {
                syncScrollToBottomButton();
                return;
            }
            if (chatAutoScrollFrame) return;
            chatAutoScrollFrame = requestAnimationFrame(performChatAutoScroll);
        }

        if (chatContainer) {
            chatContainer.addEventListener('scroll', () => {
                const currentScrollTop = chatContainer.scrollTop;
                if (chatManualPauseIntent && currentScrollTop < chatLastScrollTop - 0.5) {
                    pauseChatAutoScroll();
                } else if (chatScrollbarDragging && currentScrollTop < chatLastScrollTop - 0.5) {
                    pauseChatAutoScroll();
                } else if (chatScrollbarDragging && chatManualScrollPaused && currentScrollTop > chatLastScrollTop + 0.5) {
                    chatManualResumeArmed = true;
                }
                if (chatManualScrollPaused) {
                    if (chatManualResumeArmed && isChatNearBottom()) {
                        chatManualScrollPaused = false;
                        chatManualResumeArmed = false;
                        userAutoScroll = true;
                    } else {
                        userAutoScroll = false;
                    }
                } else if (isChatNearBottom()) {
                    userAutoScroll = true;
                }
                chatLastScrollTop = currentScrollTop;
                syncScrollToBottomButton();
            }, { passive: true });
            chatContainer.addEventListener('wheel', (event) => {
                if (event.deltaY < 0) armChatAutoScrollPause();
                else if (event.deltaY > 0 && chatManualScrollPaused) chatManualResumeArmed = true;
            }, { passive: true });
            chatContainer.addEventListener('touchstart', (event) => {
                chatTouchY = event.touches.length ? event.touches[0].clientY : null;
            }, { passive: true });
            chatContainer.addEventListener('touchmove', (event) => {
                if (!event.touches.length) return;
                const nextY = event.touches[0].clientY;
                if (chatTouchY !== null && nextY > chatTouchY + 2) armChatAutoScrollPause();
                else if (chatTouchY !== null && nextY < chatTouchY - 2 && chatManualScrollPaused) chatManualResumeArmed = true;
                chatTouchY = nextY;
            }, { passive: true });
            chatContainer.addEventListener('touchend', () => { chatTouchY = null; }, { passive: true });
            chatContainer.addEventListener('pointerdown', (event) => {
                const scrollbarEdge = chatContainer.getBoundingClientRect().right - 20;
                if (event.button === 0 && event.clientX >= scrollbarEdge) chatScrollbarDragging = true;
            }, { passive: true });
            document.addEventListener('pointerup', () => { chatScrollbarDragging = false; }, { passive: true });

            const resizedMessages = new ResizeObserver(() => scrollToBottom());
            const observeMessageSizes = () => {
                Array.from(chatContainer.children).forEach((child) => resizedMessages.observe(child));
            };
            observeMessageSizes();
            new MutationObserver((mutations) => {
                mutations.forEach((mutation) => {
                    mutation.addedNodes.forEach((node) => {
                        if (node.nodeType === Node.ELEMENT_NODE && node.parentElement === chatContainer) {
                            resizedMessages.observe(node);
                        }
                    });
                });
                scrollToBottom();
            }).observe(chatContainer, { childList: true, subtree: true, characterData: true });
        }
        if (scrollToBottomBtn) {
            scrollToBottomBtn.addEventListener('click', () => scrollToBottom(true));
        }
        document.addEventListener('keydown', (event) => {
            const target = event.target;
            const isTyping = target && (target.matches('input, textarea, select') || target.isContentEditable);
            if (!isTyping && ['ArrowUp', 'PageUp', 'Home'].includes(event.key)) armChatAutoScrollPause();
            else if (!isTyping && chatManualScrollPaused && ['ArrowDown', 'PageDown', 'End'].includes(event.key)) chatManualResumeArmed = true;
        });

        // endregion

        // region: Copy fallback
        // Robust Copy Function with Fallback
        async function copyToClipboard(text, successCallback, errorCallback) {
            try {
                if (navigator.clipboard && navigator.clipboard.writeText) {
                    await navigator.clipboard.writeText(text);
                    if(successCallback) successCallback();
                } else {
                    throw new Error("Clipboard API unavailable");
                }
            } catch (err) {
                try {
                    const textArea = document.createElement("textarea");
                    textArea.value = text;
                    textArea.style.position = "fixed";
                    textArea.style.left = "-9999px";
                    document.body.appendChild(textArea);
                    textArea.focus();
                    textArea.select();
                    const successful = document.execCommand('copy');
                    document.body.removeChild(textArea);
                    if (successful) {
                        if(successCallback) successCallback();
                    } else {
                        if(errorCallback) errorCallback(err);
                    }
                } catch (e) {
                    if(errorCallback) errorCallback(e);
                }
            }
        }

        // endregion

        // region: Quote reply
        // Quote Reply Logic
        const isQuoteMobileLayout = () => window.matchMedia('(max-width: 768px)').matches;
        const MATH_STEPS_EXPLAIN_SELECTION_PROMPT = 'この部分がわかりません。わかりやすく説明してください。';
        const MATH_STEPS_WHY_SELECTION_PROMPT = 'なぜそうなるのか、なぜそれが出てくるのか、理由を中心にわかりやすく説明してください。';
        let quotePreviewText = "";
        let quotePreviewMessageId = null;
        let quotePreviewIsMathSteps = false;
        let lastPopoverSelectionText = "";
        let lastPopoverSelectionMessageId = null;

        // The id of the message the current text selection sits in (`msg-<id>`), or
        // null when it is not a saved message. Sent so the server can say whom and
        // where the quote came from.
        function getSelectionMessageId() {
            try {
                const sel = window.getSelection();
                let node = sel && sel.anchorNode;
                if (node && node.nodeType !== 1) node = node.parentElement;
                while (node) {
                    const m = /^msg-(\d+)$/.exec(node.id || '');
                    if (m) return Number(m[1]);
                    node = node.parentElement;
                }
            } catch (e) {}
            return null;
        }

        function findMathStepsSelectionRoot(node) {
            let el = node;
            if (el && el.nodeType !== 1) el = el.parentElement;
            if (!el || typeof el.closest !== 'function') return null;
            if (el.closest('.math-steps-actions')) return null;
            return el.closest('.math-steps[data-math-steps-root="1"]');
        }

        function isSelectionInsideMathSteps(sel) {
            try {
                if (!sel || sel.rangeCount === 0) return false;
                const range = sel.getRangeAt(0);
                const startRoot = findMathStepsSelectionRoot(range.startContainer);
                const endRoot = findMathStepsSelectionRoot(range.endContainer);
                return !!(startRoot && endRoot && startRoot === endRoot);
            } catch (e) {
                return false;
            }
        }

        function hideQuotePopovers() {
            const btn = get('quote-popover');
            if (btn) {
                btn.style.display = 'none';
                btn.classList.remove('show');
            }
            const explainBtn = get('quote-math-explain-popover');
            if (explainBtn) {
                explainBtn.style.display = 'none';
                explainBtn.classList.remove('show');
            }
            const whyBtn = get('quote-math-why-popover');
            if (whyBtn) {
                whyBtn.style.display = 'none';
                whyBtn.classList.remove('show');
            }
        }

        // Render the quote bar as the formatting the selected text had: emphasis,
        // inline code, links and math are drawn instead of their Markdown/TeX source.
        // Block markers stay literal because the bar is a single-line preview.
        function renderQuoteBarContent(text) {
            const display = get('quote-text-display');
            if (!display) return;
            const source = String(text || '');
            display.innerHTML = sanitizeMarkdownHtml(source, { inline: true });
            // The preview is not a navigation target; keep the text on the bar.
            display.querySelectorAll('a').forEach((link) => link.removeAttribute('href'));
            // Attachments, code-block controls and media belong to the message body,
            // not to a one-line quote preview.
            display.querySelectorAll('img').forEach((img) => {
                img.replaceWith(document.createTextNode(img.getAttribute('alt') || ''));
            });
            display.querySelectorAll('.code-wrapper').forEach((wrapper) => {
                wrapper.replaceWith(document.createTextNode(wrapper.textContent || ''));
            });
            display.querySelectorAll('button, svg, video, audio, pre').forEach((el) => el.remove());
            if (maybeNeedsMathJax(source)) queueMathTypeset(display, source);
        }

        function showQuotePreview(text) {
            const bar = get('quote-bar');
            if (!bar) return;
            const changed = quotePreviewText !== text;
            quotePreviewText = text;
            quotePreviewMessageId = getSelectionMessageId();
            quotePreviewIsMathSteps = isSelectionInsideMathSteps(window.getSelection());
            // A new pending quote supersedes any already-applied quote so the
            // bar always reflects what the next message would quote.
            if (!bar.classList.contains('preview')) {
                currentQuote = "";
                currentQuoteMessageId = null;
                bar.classList.add('preview');
            }
            bar.classList.toggle('math-steps-quote', quotePreviewIsMathSteps);
            if (changed || !bar.classList.contains('visible')) renderQuoteBarContent(text);
            bar.classList.add('visible');
            schedulePromptTokenEstimate();
        }

        function handleQuotePopover() {
            const sel = window.getSelection();
            const btn = get('quote-popover');
            const explainBtn = get('quote-math-explain-popover');
            const whyBtn = get('quote-math-why-popover');
            if (!btn) return;
            const mobile = isQuoteMobileLayout();
            if (!sel || sel.rangeCount === 0 || document.querySelector('.modal-open, .modal-prep')) {
                hideQuotePopovers();
                return;
            }
            const text = sel.toString().trim();
            const chatContainer = get('chat-container');
            if (text.length > 0 && chatContainer && chatContainer.contains(sel.anchorNode)) {
                lastPopoverSelectionText = text;
                lastPopoverSelectionMessageId = getSelectionMessageId();
                if (mobile) {
                    // On mobile the floating button is hidden behind the native
                    // selection UI, so show a one-line quote preview in the
                    // composer bar instead. It is applied by #quote-confirm-btn.
                    showQuotePreview(text);
                    return;
                }
                const range = sel.getRangeAt(0);
                const rect = range.getBoundingClientRect();
                const inMathSteps = isSelectionInsideMathSteps(sel);
                const wasHidden = btn.style.display === 'none' || !btn.style.display || getComputedStyle(btn).display === 'none';
                const topPos = Math.max(8, rect.top - 40);
                btn.style.display = 'block';
                btn.style.top = topPos + 'px';
                btn.style.left = rect.left + 'px';
                if (wasHidden) {
                    btn.classList.remove('show');
                    void btn.offsetWidth;
                    btn.classList.add('show');
                }
                if (explainBtn) {
                    if (inMathSteps) {
                        const explainWasHidden = explainBtn.style.display === 'none' || !explainBtn.style.display || getComputedStyle(explainBtn).display === 'none';
                        explainBtn.style.display = 'inline-flex';
                        explainBtn.style.top = topPos + 'px';
                        const quoteRect = btn.getBoundingClientRect();
                        const desiredLeft = (quoteRect.width > 0 ? quoteRect.right : rect.left + 72) + 6;
                        const explainWidth = explainBtn.offsetWidth || 104;
                        const maxLeft = Math.max(8, window.innerWidth - explainWidth - 8);
                        explainBtn.style.left = Math.min(desiredLeft, maxLeft) + 'px';
                        if (explainWasHidden) {
                            explainBtn.classList.remove('show');
                            void explainBtn.offsetWidth;
                            explainBtn.classList.add('show');
                        }
                        if (whyBtn) {
                            const whyWasHidden = whyBtn.style.display === 'none' || !whyBtn.style.display || getComputedStyle(whyBtn).display === 'none';
                            whyBtn.style.display = 'inline-flex';
                            whyBtn.style.top = topPos + 'px';
                            const explainRect = explainBtn.getBoundingClientRect();
                            const whyDesiredLeft = (explainRect.width > 0 ? explainRect.right : desiredLeft + explainWidth) + 6;
                            const whyWidth = whyBtn.offsetWidth || 72;
                            const whyMaxLeft = Math.max(8, window.innerWidth - whyWidth - 8);
                            whyBtn.style.left = Math.min(whyDesiredLeft, whyMaxLeft) + 'px';
                            if (whyWasHidden) {
                                whyBtn.classList.remove('show');
                                void whyBtn.offsetWidth;
                                whyBtn.classList.add('show');
                            }
                        }
                    } else {
                        explainBtn.style.display = 'none';
                        explainBtn.classList.remove('show');
                        if (whyBtn) {
                            whyBtn.style.display = 'none';
                            whyBtn.classList.remove('show');
                        }
                    }
                }
            } else {
                hideQuotePopovers();
            }
        }
        document.addEventListener('mouseup', handleQuotePopover);
        document.addEventListener('touchend', () => setTimeout(handleQuotePopover, 0), { passive: true });
        document.addEventListener('selectionchange', () => {
            // Avoid excessive updates during selection drag
            if (window.getSelection && window.getSelection().type === 'Range') {
                handleQuotePopover();
            }
        });

        function sendMathStepsSelectionPrompt(text, messageId, promptText) {
            const selected = String(text || '').trim();
            if (!selected) return;
            if (abortController) {
                showToast("回答生成中です。完了までお待ちいただくか、停止してください。", "warning", true);
                return;
            }
            if (uploadProgressState.active > 0) {
                showToast("ファイルの送信・処理中です。しばらくお待ちください。", "warning", true);
                return;
            }
            if (editingMessageId) {
                showToast("編集中は送信できません。先に編集をキャンセルしてください。", "warning", true);
                return;
            }
            const promptInput = get('prompt-input');
            if (!promptInput) return;
            const prevDraft = promptInput.value;
            hideQuotePopovers();
            try {
                const sel = window.getSelection();
                if (sel && sel.removeAllRanges) sel.removeAllRanges();
            } catch (e) {}
            quotePreviewText = "";
            quotePreviewMessageId = null;
            quotePreviewIsMathSteps = false;
            const bar = get('quote-bar');
            if (bar) {
                bar.classList.remove('preview');
                bar.classList.remove('math-steps-quote');
            }
            currentQuote = selected;
            currentQuoteMessageId = messageId || null;
            renderQuoteBarContent(currentQuote);
            if (bar) bar.classList.add('visible');
            if (typeof window.setMathStepsEnabled === 'function') {
                window.setMathStepsEnabled(true);
            }
            promptInput.value = promptText;
            schedulePromptTokenEstimate();
            if (typeof sendMessage === 'function') {
                Promise.resolve(sendMessage()).finally(() => {
                    if (prevDraft && promptInput.value === '') {
                        promptInput.value = prevDraft;
                        schedulePromptTokenEstimate();
                    }
                });
            }
        }

        function triggerMathStepsSelectionExplain(text, messageId) {
            sendMathStepsSelectionPrompt(text, messageId, MATH_STEPS_EXPLAIN_SELECTION_PROMPT);
        }

        function triggerMathStepsSelectionWhy(text, messageId) {
            sendMathStepsSelectionPrompt(text, messageId, MATH_STEPS_WHY_SELECTION_PROMPT);
        }

        const quotePopoverEl = get('quote-popover');
        if (quotePopoverEl) {
            quotePopoverEl.addEventListener('mousedown', (e) => e.preventDefault());
            quotePopoverEl.onclick = () => {
                const liveSel = window.getSelection ? window.getSelection().toString().trim() : '';
                currentQuote = liveSel || lastPopoverSelectionText;
                currentQuoteMessageId = currentQuote ? (liveSel ? getSelectionMessageId() : lastPopoverSelectionMessageId) : null;
                if(currentQuote) {
                    const bar = get('quote-bar');
                    if (bar) {
                        bar.classList.remove('preview');
                        bar.classList.remove('math-steps-quote');
                    }
                    renderQuoteBarContent(currentQuote);
                    if (bar) bar.classList.add('visible');
                    const input = get('prompt-input');
                    if (input) input.focus();
                }
                schedulePromptTokenEstimate();
                hideQuotePopovers();
            };
        }

        const quoteMathExplainPopoverEl = get('quote-math-explain-popover');
        if (quoteMathExplainPopoverEl) {
            quoteMathExplainPopoverEl.addEventListener('mousedown', (e) => e.preventDefault());
            quoteMathExplainPopoverEl.onclick = () => {
                const liveSel = window.getSelection ? window.getSelection().toString().trim() : '';
                const text = liveSel || lastPopoverSelectionText;
                const msgId = liveSel ? getSelectionMessageId() : lastPopoverSelectionMessageId;
                triggerMathStepsSelectionExplain(text, msgId);
            };
        }
        const quoteMathWhyPopoverEl = get('quote-math-why-popover');
        if (quoteMathWhyPopoverEl) {
            quoteMathWhyPopoverEl.addEventListener('mousedown', (e) => e.preventDefault());
            quoteMathWhyPopoverEl.onclick = () => {
                const liveSel = window.getSelection ? window.getSelection().toString().trim() : '';
                const text = liveSel || lastPopoverSelectionText;
                const msgId = liveSel ? getSelectionMessageId() : lastPopoverSelectionMessageId;
                triggerMathStepsSelectionWhy(text, msgId);
            };
        }

        // Mobile: confirm the pending quote shown in the composer bar.
        get('quote-confirm-btn').onclick = () => {
            if (!quotePreviewText) return;
            currentQuote = quotePreviewText;
            currentQuoteMessageId = quotePreviewMessageId;
            quotePreviewText = "";
            quotePreviewMessageId = null;
            quotePreviewIsMathSteps = false;
            const bar = get('quote-bar');
            if (bar) {
                bar.classList.remove('preview');
                bar.classList.remove('math-steps-quote');
            }
            const input = get('prompt-input');
            if (input) input.focus();
            schedulePromptTokenEstimate();
        };

        const quoteMathExplainBarBtn = get('quote-math-explain-bar-btn');
        if (quoteMathExplainBarBtn) {
            quoteMathExplainBarBtn.onclick = () => {
                if (!quotePreviewText || !quotePreviewIsMathSteps) return;
                triggerMathStepsSelectionExplain(quotePreviewText, quotePreviewMessageId);
            };
        }
        const quoteMathWhyBarBtn = get('quote-math-why-bar-btn');
        if (quoteMathWhyBarBtn) {
            quoteMathWhyBarBtn.onclick = () => {
                if (!quotePreviewText || !quotePreviewIsMathSteps) return;
                triggerMathStepsSelectionWhy(quotePreviewText, quotePreviewMessageId);
            };
        }

        window.clearQuote = () => {
            currentQuote = "";
            currentQuoteMessageId = null;
            quotePreviewText = "";
            quotePreviewMessageId = null;
            quotePreviewIsMathSteps = false;
            const bar = get('quote-bar');
            if (bar) {
                bar.classList.remove('preview');
                bar.classList.remove('math-steps-quote');
                bar.classList.remove('visible');
            }
            const display = get('quote-text-display');
            if (display) display.innerText = "";
            schedulePromptTokenEstimate();
        };

