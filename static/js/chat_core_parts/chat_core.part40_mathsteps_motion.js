
        // region: Math Steps animations, horizontal swipe, and bubble-top scroll
        const MATH_STEPS_SWIPE_LOCK_PX = 16;
        const MATH_STEPS_SWIPE_VERT_CANCEL_PX = 22;
        const MATH_STEPS_SWIPE_RATIO = 1.5;
        const MATH_STEPS_SWIPE_MIN_THRESHOLD_PX = 64;
        const MATH_STEPS_SWIPE_MAX_THRESHOLD_PX = 108;
        const MATH_STEPS_SWIPE_WIDTH_RATIO = 0.22;
        const MATH_STEPS_SWIPE_FLICK_MIN_PX = 32;
        const MATH_STEPS_SWIPE_FLICK_VELOCITY = 0.42;
        const MATH_STEPS_SWIPE_BOUNDARY_MAX_PX = 28;
        const MATH_STEPS_TRANSITION_MS = 300;
        const MATH_STEPS_TRANSITION_GAP_PX = 16;
        const MATH_STEPS_SCROLL_TOP_MARGIN_PX = 12;
        const mathStepsActiveTransitions = new WeakMap();

        function mathStepsMotionDisabled() {
            try {
                if (typeof mathStepsReducedMotion === 'function' && mathStepsReducedMotion()) return true;
                return !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
            } catch (e) {
                return false;
            }
        }

        function finishMathStepsBodyTransition(body) {
            if (!body) return;
            const active = mathStepsActiveTransitions.get(body);
            if (active) {
                if (active.timer) window.clearTimeout(active.timer);
                mathStepsActiveTransitions.delete(body);
            }
            body.querySelectorAll(':scope > .math-steps-pane.is-outgoing').forEach((el) => el.remove());
            const incoming = body.querySelector(':scope > .math-steps-pane.is-incoming');
            if (incoming) {
                const frag = document.createDocumentFragment();
                while (incoming.firstChild) frag.appendChild(incoming.firstChild);
                incoming.replaceWith(frag);
            }
            body.classList.remove(
                'is-transitioning',
                'math-steps-anim-next',
                'math-steps-anim-prev',
                'math-steps-anim-fade'
            );
            body.style.height = '';
            body.style.transition = '';
            body.style.transform = '';
            body.style.opacity = '';
        }

        function captureMathStepsOutgoingPane(root, direction, releaseDx) {
            if (!root || !direction || mathStepsMotionDisabled()) return null;
            const body = root.querySelector('.math-steps-body');
            if (!body) return null;
            finishMathStepsBodyTransition(body);
            if (direction !== 'next' && direction !== 'prev') return null;
            if (!body.childNodes.length) return null;
            const outgoing = document.createElement('div');
            outgoing.className = 'math-steps-pane is-outgoing';
            outgoing.setAttribute('aria-hidden', 'true');
            Array.from(body.childNodes).forEach((node) => {
                outgoing.appendChild(node.cloneNode(true));
            });
            const height = body.offsetHeight;
            const width = body.clientWidth || 320;
            const startDx = Number.isFinite(Number(releaseDx)) ? Number(releaseDx) : 0;
            return { outgoing, height, width, startDx };
        }
        window.captureMathStepsOutgoingPane = captureMathStepsOutgoingPane;

        function animateMathStepsTransition(root, direction, snapshot) {
            if (!root || !direction || mathStepsMotionDisabled()) return;
            const body = root.querySelector('.math-steps-body');
            if (!body) return;
            const title = root.querySelector('.math-steps-title');
            if (title) {
                title.classList.remove('math-steps-title-anim', 'math-steps-title-next', 'math-steps-title-prev');
            }
            if ((direction === 'next' || direction === 'prev') && snapshot && snapshot.outgoing) {
                const incoming = document.createElement('div');
                incoming.className = 'math-steps-pane is-incoming';
                while (body.firstChild) incoming.appendChild(body.firstChild);
                body.appendChild(incoming);
                const newHeight = Math.max(48, incoming.offsetHeight || body.scrollHeight || snapshot.height);
                const oldHeight = Math.max(48, snapshot.height || newHeight);
                const stepSpan = Math.max(160, snapshot.width || body.clientWidth || 320) + MATH_STEPS_TRANSITION_GAP_PX;
                const dirSign = direction === 'next' ? 1 : -1;
                const startDx = Math.max(-stepSpan, Math.min(stepSpan, snapshot.startDx || 0));
                const outgoing = snapshot.outgoing;
                body.appendChild(outgoing);
                body.classList.add('is-transitioning', direction === 'next' ? 'math-steps-anim-next' : 'math-steps-anim-prev');
                body.style.height = `${oldHeight}px`;
                outgoing.style.transition = 'none';
                incoming.style.transition = 'none';
                outgoing.style.transform = `translate3d(${startDx.toFixed(1)}px, 0, 0)`;
                incoming.style.transform = `translate3d(${(dirSign * stepSpan + startDx).toFixed(1)}px, 0, 0)`;
                try { void body.offsetWidth; } catch (e) {}
                const easing = `transform ${MATH_STEPS_TRANSITION_MS}ms cubic-bezier(0.22, 1, 0.36, 1)`;
                outgoing.style.transition = easing;
                incoming.style.transition = easing;
                body.style.height = `${newHeight}px`;
                outgoing.style.transform = `translate3d(${(-dirSign * stepSpan).toFixed(1)}px, 0, 0)`;
                incoming.style.transform = 'translate3d(0, 0, 0)';
                if (title && title.textContent) {
                    try { void title.offsetWidth; } catch (e) {}
                    title.classList.add(direction === 'next' ? 'math-steps-title-next' : 'math-steps-title-prev');
                }
                const cleanup = () => {
                    finishMathStepsBodyTransition(body);
                    if (title) title.classList.remove('math-steps-title-anim', 'math-steps-title-next', 'math-steps-title-prev');
                };
                const timer = window.setTimeout(cleanup, MATH_STEPS_TRANSITION_MS + 40);
                mathStepsActiveTransitions.set(body, { timer });
                incoming.addEventListener('transitionend', (ev) => {
                    if (ev.target === incoming && ev.propertyName === 'transform') cleanup();
                }, { once: true });
                return;
            }
            finishMathStepsBodyTransition(body);
            const animClass = direction === 'next'
                ? 'math-steps-anim-next'
                : (direction === 'prev' ? 'math-steps-anim-prev' : 'math-steps-anim-fade');
            try { void body.offsetWidth; } catch (e) {}
            body.classList.add(animClass);
            if (title && title.textContent) title.classList.add('math-steps-title-anim');
            const cleanup = () => {
                body.classList.remove(animClass);
                if (title) title.classList.remove('math-steps-title-anim', 'math-steps-title-next', 'math-steps-title-prev');
            };
            body.addEventListener('animationend', cleanup, { once: true });
            window.setTimeout(cleanup, 340);
        }
        window.animateMathStepsTransition = animateMathStepsTransition;

        // Scroll #chat-container smoothly so the very top of the answer bubble sits
        // directly under the top header without ever being hidden behind it.
        function scrollMathStepsBubbleTop(root) {
            if (!root || !root.isConnected) return false;
            const container = (typeof get === 'function' ? get('chat-container') : document.getElementById('chat-container'));
            if (!container) return false;
            const bubble = root.closest('.message-bubble') || root.closest('.message-group') || root;
            if (!bubble || typeof bubble.getBoundingClientRect !== 'function') return false;
            try {
                if (typeof pauseChatAutoScroll === 'function') pauseChatAutoScroll();
            } catch (e) {}
            const containerRect = container.getBoundingClientRect();
            let topGuard = containerRect.top;
            try {
                ['.main-chrome-header', '#top-model-bar', '#total-token-bar', '#project-chat-banner'].forEach((selector) => {
                    const el = document.querySelector(selector);
                    if (!el || el.classList.contains('hidden')) return;
                    const rect = el.getBoundingClientRect();
                    if (rect.height > 0 && rect.bottom > topGuard && rect.top < containerRect.bottom) {
                        topGuard = Math.max(topGuard, rect.bottom);
                    }
                });
            } catch (e) {}
            const bubbleRect = bubble.getBoundingClientRect();
            const rawTarget = container.scrollTop + (bubbleRect.top - topGuard) - MATH_STEPS_SCROLL_TOP_MARGIN_PX;
            const maxScroll = Math.max(0, container.scrollHeight - container.clientHeight);
            const targetTop = Math.max(0, Math.min(maxScroll, Math.round(rawTarget)));
            const behavior = mathStepsMotionDisabled() ? 'auto' : 'smooth';
            try {
                if (typeof container.scrollTo === 'function') {
                    container.scrollTo({ top: targetTop, behavior });
                } else {
                    container.scrollTop = targetTop;
                }
            } catch (e) {
                container.scrollTop = targetTop;
            }
            return true;
        }
        window.scrollMathStepsBubbleTop = scrollMathStepsBubbleTop;

        // Scroll #chat-container smoothly to the previously active step item when
        // switching into 「すべて表示」 mode.
        function scrollMathStepsAllItem(root, stepIndex) {
            if (!root || !root.isConnected) return false;
            const container = (typeof get === 'function' ? get('chat-container') : document.getElementById('chat-container'));
            if (!container) return false;
            const idx = Math.max(0, Number(stepIndex) || 0);
            const target = root.querySelector(`.math-steps-all-item[data-step-index="${idx}"]`)
                || root.querySelector('.math-steps-all-item.is-current');
            if (!target || typeof target.getBoundingClientRect !== 'function') return false;
            try {
                if (typeof pauseChatAutoScroll === 'function') pauseChatAutoScroll();
            } catch (e) {}
            const containerRect = container.getBoundingClientRect();
            let topGuard = containerRect.top;
            try {
                ['.main-chrome-header', '#top-model-bar', '#total-token-bar', '#project-chat-banner'].forEach((selector) => {
                    const el = document.querySelector(selector);
                    if (!el || el.classList.contains('hidden')) return;
                    const rect = el.getBoundingClientRect();
                    if (rect.height > 0 && rect.bottom > topGuard && rect.top < containerRect.bottom) {
                        topGuard = Math.max(topGuard, rect.bottom);
                    }
                });
                const stepHeader = root.querySelector('.math-steps-header');
                if (stepHeader) {
                    const hRect = stepHeader.getBoundingClientRect();
                    if (hRect.height > 0) topGuard += Math.min(hRect.height, 84);
                }
            } catch (e) {}
            const targetRect = target.getBoundingClientRect();
            const rawTarget = container.scrollTop + (targetRect.top - topGuard) - MATH_STEPS_SCROLL_TOP_MARGIN_PX;
            const maxScroll = Math.max(0, container.scrollHeight - container.clientHeight);
            const targetTop = Math.max(0, Math.min(maxScroll, Math.round(rawTarget)));
            const behavior = mathStepsMotionDisabled() ? 'auto' : 'smooth';
            try {
                if (typeof container.scrollTo === 'function') {
                    container.scrollTo({ top: targetTop, behavior });
                } else {
                    container.scrollTop = targetTop;
                }
            } catch (e) {
                container.scrollTop = targetTop;
            }
            return true;
        }
        window.scrollMathStepsAllItem = scrollMathStepsAllItem;

        function canMathStepsAncestorScrollX(startNode, stopNode, dx) {
            let el = startNode && startNode.nodeType === 1 ? startNode : (startNode ? startNode.parentElement : null);
            while (el && el !== stopNode && el !== document.body) {
                if (el.scrollWidth > el.clientWidth + 2) {
                    let overflowX = '';
                    try { overflowX = window.getComputedStyle(el).overflowX || ''; } catch (e) {}
                    if (overflowX === 'auto' || overflowX === 'scroll') {
                        if (dx < 0 && el.scrollLeft + el.clientWidth < el.scrollWidth - 2) return true;
                        if (dx > 0 && el.scrollLeft > 2) return true;
                    }
                }
                el = el.parentElement;
            }
            return false;
        }

        function isMathStepsSwipeInteractiveTarget(target) {
            if (!target || typeof target.closest !== 'function') return false;
            return !!target.closest('button, a, input, textarea, select, [data-math-steps-action]');
        }

        function resetMathStepsSwipeTransform(body, animate) {
            if (!body) return;
            body.classList.remove('is-swiping');
            if (animate && !mathStepsMotionDisabled()) {
                body.style.transition = 'transform 220ms cubic-bezier(0.22, 1, 0.36, 1)';
                body.style.transform = 'translate3d(0, 0, 0)';
                window.setTimeout(() => {
                    body.style.transition = '';
                    body.style.transform = '';
                }, 240);
                return;
            }
            body.style.transition = '';
            body.style.transform = '';
        }

        function initMathStepsSwipeGesture() {
            if (window.__mathStepsSwipeInitialized) return;
            window.__mathStepsSwipeInitialized = true;
            let swipe = null;

            const finishSwipe = (event, cancelled) => {
                if (!swipe || (event && event.pointerId !== swipe.pointerId)) return;
                const active = swipe;
                swipe = null;
                const body = active.body;
                if (!active.locked || active.locked !== 'h') {
                    resetMathStepsSwipeTransform(body, false);
                    return;
                }
                const effectiveDx = cancelled ? 0 : active.effectiveDx;
                const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
                const elapsed = Math.max(1, now - active.lockTime);
                const avgVelocity = effectiveDx / elapsed;
                const recentElapsed = Math.max(1, now - active.prevTime);
                const instVelocity = (active.lastClientX - active.prevClientX) / recentElapsed;
                const signedVelocity = Math.abs(instVelocity) > Math.abs(avgVelocity) ? instVelocity : avgVelocity;
                const sameDirection = (signedVelocity === 0) || (signedVelocity * effectiveDx > 0);
                const width = body.clientWidth || 320;
                const distanceThreshold = Math.max(
                    MATH_STEPS_SWIPE_MIN_THRESHOLD_PX,
                    Math.min(MATH_STEPS_SWIPE_MAX_THRESHOLD_PX, Math.round(width * MATH_STEPS_SWIPE_WIDTH_RATIO))
                );
                const passesThreshold = Math.abs(effectiveDx) >= distanceThreshold
                    || (sameDirection && Math.abs(effectiveDx) >= MATH_STEPS_SWIPE_FLICK_MIN_PX && Math.abs(signedVelocity) >= MATH_STEPS_SWIPE_FLICK_VELOCITY);
                if (!cancelled && passesThreshold && typeof window.navigateMathStepsStep === 'function') {
                    const delta = effectiveDx < 0 ? 1 : -1;
                    const releaseDx = active.visualDx;
                    body.classList.remove('is-swiping');
                    body.style.transition = '';
                    body.style.transform = '';
                    const moved = window.navigateMathStepsStep(active.root, delta, {
                        relative: true,
                        releaseDx,
                        scrollToBubbleTop: true,
                        source: 'swipe'
                    });
                    if (moved) return;
                }
                resetMathStepsSwipeTransform(body, true);
            };

            document.addEventListener('pointerdown', (event) => {
                if (!event || !event.isPrimary) return;
                // Keep mouse drag free for text selection (Quote / わからない).
                if (event.pointerType === 'mouse') return;
                if (isMathStepsSwipeInteractiveTarget(event.target)) return;
                const surface = event.target && event.target.closest
                    ? event.target.closest('.math-steps-body, .math-steps-header')
                    : null;
                if (!surface) return;
                const root = surface.closest('.math-steps');
                if (!root) return;
                if (root.getAttribute('data-show-all') === '1') return;
                const total = Number(root.getAttribute('data-total') || 0);
                if (total <= 1) return;
                try {
                    const sel = window.getSelection ? window.getSelection() : null;
                    if (sel && String(sel.toString() || '').trim()) return;
                } catch (e) {}
                const body = root.querySelector('.math-steps-body');
                if (!body) return;
                const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
                swipe = {
                    pointerId: event.pointerId,
                    root,
                    body,
                    startTarget: event.target,
                    startX: event.clientX,
                    startY: event.clientY,
                    lockX: event.clientX,
                    lockTime: now,
                    prevClientX: event.clientX,
                    prevTime: now,
                    lastClientX: event.clientX,
                    effectiveDx: 0,
                    visualDx: 0,
                    locked: null
                };
            }, { passive: true });

            document.addEventListener('pointermove', (event) => {
                if (!swipe || event.pointerId !== swipe.pointerId) return;
                const dx = event.clientX - swipe.startX;
                const dy = event.clientY - swipe.startY;
                const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
                if (!swipe.locked) {
                    if (Math.abs(dy) >= MATH_STEPS_SWIPE_VERT_CANCEL_PX && Math.abs(dx) < Math.abs(dy) * MATH_STEPS_SWIPE_RATIO) {
                        swipe.locked = 'v';
                        return;
                    }
                    if (Math.abs(dx) < MATH_STEPS_SWIPE_LOCK_PX) return;
                    if (Math.abs(dx) < Math.abs(dy) * MATH_STEPS_SWIPE_RATIO) {
                        swipe.locked = 'v';
                        return;
                    }
                    if (canMathStepsAncestorScrollX(swipe.startTarget, swipe.body, dx)) {
                        swipe.locked = 'v';
                        return;
                    }
                    swipe.locked = 'h';
                    swipe.lockX = event.clientX;
                    swipe.lockTime = now;
                    swipe.prevClientX = event.clientX;
                    swipe.prevTime = now;
                    swipe.lastClientX = event.clientX;
                    finishMathStepsBodyTransition(swipe.body);
                    swipe.body.classList.add('is-swiping');
                    swipe.body.style.transition = 'none';
                    return;
                }
                if (swipe.locked !== 'h') return;
                if (now - swipe.prevTime >= 16) {
                    swipe.prevClientX = swipe.lastClientX;
                    swipe.prevTime = now;
                }
                swipe.lastClientX = event.clientX;
                const effectiveDx = event.clientX - swipe.lockX;
                swipe.effectiveDx = effectiveDx;
                const cur = Number(swipe.root.getAttribute('data-current') || 0);
                const total = Number(swipe.root.getAttribute('data-total') || 1);
                const streaming = swipe.root.getAttribute('data-streaming') === '1';
                const blockedNext = effectiveDx < 0 && (cur >= total - 1 || (streaming && cur >= total - 1));
                const blockedPrev = effectiveDx > 0 && cur <= 0;
                const blocked = blockedNext || blockedPrev;
                const maxDrag = Math.max(160, (swipe.body.clientWidth || 320) * 0.65);
                const visualDx = blocked
                    ? Math.max(-MATH_STEPS_SWIPE_BOUNDARY_MAX_PX, Math.min(MATH_STEPS_SWIPE_BOUNDARY_MAX_PX, effectiveDx * 0.22))
                    : Math.max(-maxDrag, Math.min(maxDrag, effectiveDx));
                swipe.visualDx = visualDx;
                if (!mathStepsMotionDisabled()) {
                    swipe.body.style.transform = `translate3d(${visualDx.toFixed(1)}px, 0, 0)`;
                }
            }, { passive: true });

            document.addEventListener('pointerup', (event) => finishSwipe(event, false), { passive: true });
            document.addEventListener('pointercancel', (event) => finishSwipe(event, true), { passive: true });

            document.addEventListener('keydown', (event) => {
                if (!event || (event.key !== 'ArrowRight' && event.key !== 'ArrowLeft')) return;
                if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
                const activeEl = document.activeElement;
                if (!activeEl || typeof activeEl.closest !== 'function') return;
                if (activeEl.closest('input, textarea, select, [contenteditable="true"]')) return;
                const root = activeEl.closest('.math-steps');
                if (!root || root.getAttribute('data-show-all') === '1') return;
                if (typeof window.navigateMathStepsStep !== 'function') return;
                const delta = event.key === 'ArrowRight' ? 1 : -1;
                if (window.navigateMathStepsStep(root, delta, { relative: true, scrollToBubbleTop: true, source: 'key' })) {
                    event.preventDefault();
                }
            });
        }
        window.initMathStepsSwipeGesture = initMathStepsSwipeGesture;
        document.addEventListener('DOMContentLoaded', () => {
            try { initMathStepsSwipeGesture(); } catch (e) { console.error('math steps swipe init failed', e); }
        }, { once: true });
        // endregion
