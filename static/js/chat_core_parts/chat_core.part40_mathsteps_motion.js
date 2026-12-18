
        // region: Math Steps animations, horizontal swipe, and bubble-top scroll
        const MATH_STEPS_SWIPE_SLOP_PX = 10;
        const MATH_STEPS_SWIPE_THRESHOLD_PX = 56;
        const MATH_STEPS_SWIPE_FLICK_MIN_PX = 26;
        const MATH_STEPS_SWIPE_FLICK_VELOCITY = 0.42;
        const MATH_STEPS_SWIPE_MAX_DRAG_PX = 140;
        const MATH_STEPS_SWIPE_BOUNDARY_MAX_PX = 28;
        const MATH_STEPS_SCROLL_TOP_MARGIN_PX = 12;

        function mathStepsMotionDisabled() {
            try {
                if (typeof mathStepsReducedMotion === 'function' && mathStepsReducedMotion()) return true;
                return !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
            } catch (e) {
                return false;
            }
        }

        function animateMathStepsTransition(root, direction) {
            if (!root || !direction || mathStepsMotionDisabled()) return;
            const body = root.querySelector('.math-steps-body');
            if (!body) return;
            const animClass = direction === 'next'
                ? 'math-steps-anim-next'
                : (direction === 'prev' ? 'math-steps-anim-prev' : 'math-steps-anim-fade');
            body.classList.remove('math-steps-anim-next', 'math-steps-anim-prev', 'math-steps-anim-fade');
            const title = root.querySelector('.math-steps-title');
            if (title) title.classList.remove('math-steps-title-anim');
            try { void body.offsetWidth; } catch (e) {}
            body.classList.add(animClass);
            if (title && title.textContent) title.classList.add('math-steps-title-anim');
            const cleanup = () => {
                body.classList.remove(animClass);
                if (title) title.classList.remove('math-steps-title-anim');
            };
            body.addEventListener('animationend', cleanup, { once: true });
            window.setTimeout(cleanup, 360);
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
                body.style.transition = 'transform 180ms cubic-bezier(0.22, 1, 0.36, 1), opacity 180ms ease';
                body.style.transform = 'translate3d(0, 0, 0)';
                body.style.opacity = '';
                window.setTimeout(() => {
                    body.style.transition = '';
                    body.style.transform = '';
                }, 200);
                return;
            }
            body.style.transition = '';
            body.style.transform = '';
            body.style.opacity = '';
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
                const dx = cancelled ? 0 : active.lastDx;
                const elapsed = Math.max(1, (typeof performance !== 'undefined' ? performance.now() : Date.now()) - active.startTime);
                const velocity = Math.abs(dx) / elapsed;
                const passesThreshold = Math.abs(dx) >= MATH_STEPS_SWIPE_THRESHOLD_PX
                    || (Math.abs(dx) >= MATH_STEPS_SWIPE_FLICK_MIN_PX && velocity >= MATH_STEPS_SWIPE_FLICK_VELOCITY);
                if (!cancelled && passesThreshold && typeof window.navigateMathStepsStep === 'function') {
                    const delta = dx < 0 ? 1 : -1;
                    resetMathStepsSwipeTransform(body, false);
                    const moved = window.navigateMathStepsStep(active.root, delta, {
                        relative: true,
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
                swipe = {
                    pointerId: event.pointerId,
                    root,
                    body,
                    startTarget: event.target,
                    startX: event.clientX,
                    startY: event.clientY,
                    startTime: typeof performance !== 'undefined' ? performance.now() : Date.now(),
                    lastDx: 0,
                    locked: null
                };
            }, { passive: true });

            document.addEventListener('pointermove', (event) => {
                if (!swipe || event.pointerId !== swipe.pointerId) return;
                const dx = event.clientX - swipe.startX;
                const dy = event.clientY - swipe.startY;
                if (!swipe.locked) {
                    if (Math.hypot(dx, dy) < MATH_STEPS_SWIPE_SLOP_PX) return;
                    if (Math.abs(dy) * 1.2 >= Math.abs(dx)) {
                        swipe.locked = 'v';
                        return;
                    }
                    if (canMathStepsAncestorScrollX(swipe.startTarget, swipe.body, dx)) {
                        swipe.locked = 'v';
                        return;
                    }
                    swipe.locked = 'h';
                    swipe.body.classList.add('is-swiping');
                    swipe.body.style.transition = 'none';
                }
                if (swipe.locked !== 'h') return;
                swipe.lastDx = dx;
                const cur = Number(swipe.root.getAttribute('data-current') || 0);
                const total = Number(swipe.root.getAttribute('data-total') || 1);
                const streaming = swipe.root.getAttribute('data-streaming') === '1';
                const blockedNext = dx < 0 && (cur >= total - 1 || (streaming && cur >= total - 1));
                const blockedPrev = dx > 0 && cur <= 0;
                const blocked = blockedNext || blockedPrev;
                const visualDx = blocked
                    ? Math.max(-MATH_STEPS_SWIPE_BOUNDARY_MAX_PX, Math.min(MATH_STEPS_SWIPE_BOUNDARY_MAX_PX, dx * 0.25))
                    : Math.max(-MATH_STEPS_SWIPE_MAX_DRAG_PX, Math.min(MATH_STEPS_SWIPE_MAX_DRAG_PX, dx));
                if (!mathStepsMotionDisabled()) {
                    swipe.body.style.transform = `translate3d(${visualDx.toFixed(1)}px, 0, 0)`;
                    const fade = blocked ? 0 : Math.min(0.28, Math.abs(visualDx) / 380);
                    swipe.body.style.opacity = fade > 0.01 ? String((1 - fade).toFixed(3)) : '';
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
