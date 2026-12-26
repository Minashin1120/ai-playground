        // region: PromptCache settings modal & auto-enable by total tokens
        const PROMPT_CACHE_AUTO_THRESHOLD_MIN = 1;
        const PROMPT_CACHE_AUTO_THRESHOLD_MAX = 10000000;
        const PROMPT_CACHE_CONFIG_DEFAULTS = Object.freeze({
            auto_enable_enabled: false,
            auto_enable_threshold: 10000
        });
        const promptCacheUiState = {
            config: { ...PROMPT_CACHE_CONFIG_DEFAULTS },
            loaded: false,
            modalBusy: false,
            initialTtl: '',
            totalTokens: 0,
            suppressedThreads: new Set()
        };

        function normalizePromptCacheConfig(raw) {
            const src = (raw && typeof raw === 'object' && !Array.isArray(raw)) ? raw : {};
            const enabled = src.auto_enable_enabled === true
                || (typeof src.auto_enable_enabled === 'string' && ['1', 'true', 'yes', 'on'].includes(src.auto_enable_enabled.trim().toLowerCase()));
            const parsed = Number(src.auto_enable_threshold);
            const rawThreshold = (Number.isFinite(parsed) && typeof src.auto_enable_threshold !== 'boolean')
                ? Math.trunc(parsed)
                : PROMPT_CACHE_CONFIG_DEFAULTS.auto_enable_threshold;
            const threshold = Math.max(
                PROMPT_CACHE_AUTO_THRESHOLD_MIN,
                Math.min(PROMPT_CACHE_AUTO_THRESHOLD_MAX, rawThreshold)
            );
            return {
                auto_enable_enabled: enabled,
                auto_enable_threshold: threshold
            };
        }

        function getPromptCacheThreadKey() {
            return (typeof currentThreadId !== 'undefined' && currentThreadId !== null && currentThreadId !== '')
                ? String(currentThreadId)
                : '__new__';
        }

        function isPromptCacheSupportedForCurrentModel() {
            const cacheChk = get('enable-prompt-cache');
            if (!cacheChk) return false;
            return !cacheChk.disabled;
        }

        function markPromptCacheAutoSuppressed() {
            promptCacheUiState.suppressedThreads.add(getPromptCacheThreadKey());
        }
        window.markPromptCacheAutoSuppressed = markPromptCacheAutoSuppressed;

        function clearPromptCacheAutoSuppressed() {
            promptCacheUiState.suppressedThreads.delete(getPromptCacheThreadKey());
        }
        window.clearPromptCacheAutoSuppressed = clearPromptCacheAutoSuppressed;

        function resetPromptCacheAutoStateForChat(isNewChat = false) {
            promptCacheUiState.totalTokens = 0;
            if (isNewChat) {
                promptCacheUiState.suppressedThreads.delete('__new__');
            }
        }
        window.resetPromptCacheAutoStateForChat = resetPromptCacheAutoStateForChat;

        function evaluateAutoPromptCache(overrideTotal = null) {
            if (overrideTotal !== null && overrideTotal !== undefined) {
                const n = Number(overrideTotal);
                promptCacheUiState.totalTokens = Number.isFinite(n) && n > 0 ? Math.trunc(n) : 0;
            }
            const cfg = normalizePromptCacheConfig(promptCacheUiState.config);
            if (!cfg.auto_enable_enabled) return false;
            if (promptCacheUiState.totalTokens < cfg.auto_enable_threshold) return false;
            const cacheChk = get('enable-prompt-cache');
            if (!cacheChk || cacheChk.checked || cacheChk.disabled) return false;
            if (promptCacheUiState.suppressedThreads.has(getPromptCacheThreadKey())) return false;
            cacheChk.checked = true;
            if (typeof updatePromptCacheUi === 'function') updatePromptCacheUi();
            if (typeof refreshMinimalOptionItems === 'function') refreshMinimalOptionItems();
            if (typeof showToast === 'function') {
                showToast(
                    `トータルトークンが ${cfg.auto_enable_threshold.toLocaleString('en-US')} 以上に達したため、PromptCache を自動で有効化しました。`,
                    'info',
                    true
                );
            }
            return true;
        }
        window.evaluateAutoPromptCache = evaluateAutoPromptCache;

        function onConversationTotalTokensUpdated(total) {
            evaluateAutoPromptCache(total);
        }
        window.onConversationTotalTokensUpdated = onConversationTotalTokensUpdated;

        function applyPromptCacheSettings(data) {
            if (!data || typeof data !== 'object') return;
            if (Object.prototype.hasOwnProperty.call(data, 'prompt_cache_config')) {
                promptCacheUiState.config = normalizePromptCacheConfig(data.prompt_cache_config);
            }
            promptCacheUiState.loaded = true;
            evaluateAutoPromptCache();
        }
        window.applyPromptCacheSettings = applyPromptCacheSettings;

        function syncPromptCacheModalUi() {
            const modelVal = get('model-select') ? String(get('model-select').value || '') : '';
            const modelEl = get('prompt-cache-modal-model');
            if (modelEl) modelEl.textContent = modelVal || '未選択';
            const freeTier = !!(get('enable-gemini-free-tier') && get('enable-gemini-free-tier').checked);
            const supported = isPromptCacheSupportedForCurrentModel();
            const spec = (supported && typeof getPromptCacheTtlSpec === 'function')
                ? getPromptCacheTtlSpec(modelVal, freeTier)
                : null;
            const ttlWrap = get('prompt-cache-ttl-wrap');
            const ttlUnavailable = get('prompt-cache-ttl-unavailable');
            const ttlNote = get('prompt-cache-ttl-note');
            if (typeof updatePromptCacheUi === 'function') updatePromptCacheUi();
            if (spec && Array.isArray(spec.options) && spec.options.length > 0) {
                if (ttlWrap) ttlWrap.classList.remove('hidden');
                if (ttlUnavailable) ttlUnavailable.classList.add('hidden');
                if (ttlNote) {
                    const enabled = !!(get('enable-prompt-cache') && get('enable-prompt-cache').checked);
                    ttlNote.textContent = enabled
                        ? '※ 選択した保持期間は次回の送信から適用されます。'
                        : '※ PromptCache をオンにすると、選択した保持期間が次回の送信から適用されます。';
                }
            } else {
                if (ttlWrap) ttlWrap.classList.add('hidden');
                if (ttlUnavailable) {
                    ttlUnavailable.classList.remove('hidden');
                    const m = modelVal.trim().toLowerCase();
                    const isGeminiExplicit = (m.startsWith('gemini-3') || m.startsWith('gemini-2.5'))
                        && !m.startsWith('gemini-4')
                        && !['image', 'tts', 'transcribe', 'live', 'audio', 'embedding', 'nano-banana'].some(tok => m.includes(tok));
                    if (!supported) {
                        ttlUnavailable.textContent = `現在のモデル（${modelVal || '未選択'}）は PromptCache に対応していません。`;
                    } else if (isGeminiExplicit && freeTier) {
                        ttlUnavailable.textContent = 'Gemini 無料枠では明示的な保持期間（TTL）を選択できません（有料枠にすると選択可能になります）。';
                    } else {
                        ttlUnavailable.textContent = `現在のモデル（${modelVal || '未選択'}）は保持期間の個別指定に対応していません（モデルの既定値が適用されます）。`;
                    }
                }
            }
            const autoChk = get('prompt-cache-cfg-auto-enable');
            const thresholdWrap = get('prompt-cache-cfg-auto-threshold-wrap');
            if (thresholdWrap && autoChk) {
                thresholdWrap.classList.toggle('opacity-60', !autoChk.checked);
            }
        }

        function openPromptCacheModal() {
            const modal = get('prompt-cache-modal');
            if (!modal) return;
            const cfg = normalizePromptCacheConfig(promptCacheUiState.config);
            const autoChk = get('prompt-cache-cfg-auto-enable');
            const thresholdInput = get('prompt-cache-cfg-auto-threshold');
            if (autoChk) autoChk.checked = cfg.auto_enable_enabled;
            if (thresholdInput) thresholdInput.value = String(cfg.auto_enable_threshold);
            syncPromptCacheModalUi();
            const ttlSel = get('prompt-cache-ttl');
            promptCacheUiState.initialTtl = ttlSel ? String(ttlSel.value || '') : '';
            const status = get('prompt-cache-config-status');
            if (status) status.textContent = '';
            if (typeof showModal === 'function') showModal('prompt-cache-modal');
            else modal.classList.remove('hidden');
            if (location.pathname !== '/prompt-cache') {
                try { history.pushState({ modal: 'prompt-cache' }, '', '/prompt-cache'); } catch (e) {}
            }
        }
        window.openPromptCacheModal = openPromptCacheModal;

        function closePromptCacheModal(skipHistory = false, committed = false) {
            if (!committed) {
                const ttlSel = get('prompt-cache-ttl');
                if (ttlSel && promptCacheUiState.initialTtl) {
                    const hasOpt = Array.from(ttlSel.options || []).some(o => o.value === promptCacheUiState.initialTtl);
                    if (hasOpt) ttlSel.value = promptCacheUiState.initialTtl;
                }
            }
            const modal = get('prompt-cache-modal');
            if (modal) {
                if (typeof hideModal === 'function') hideModal('prompt-cache-modal');
                else modal.classList.add('hidden');
            }
            if (!skipHistory && location.pathname === '/prompt-cache') {
                try { history.back(); } catch (e) {}
            }
        }
        window.closePromptCacheModal = closePromptCacheModal;

        async function savePromptCacheSettings() {
            if (promptCacheUiState.modalBusy) return;
            const autoChk = get('prompt-cache-cfg-auto-enable');
            const thresholdInput = get('prompt-cache-cfg-auto-threshold');
            const rawVal = thresholdInput ? String(thresholdInput.value || '').trim() : '';
            const parsedNum = Number(rawVal);
            if (autoChk && autoChk.checked && (!rawVal || !Number.isFinite(parsedNum) || parsedNum < PROMPT_CACHE_AUTO_THRESHOLD_MIN)) {
                if (typeof showToast === 'function') showToast('しきい値は 1 以上の数値で入力してください。', 'error', true);
                if (thresholdInput) thresholdInput.focus();
                return;
            }
            const nextConfig = normalizePromptCacheConfig({
                auto_enable_enabled: !!(autoChk && autoChk.checked),
                auto_enable_threshold: rawVal ? parsedNum : promptCacheUiState.config.auto_enable_threshold
            });
            const prevConfig = normalizePromptCacheConfig(promptCacheUiState.config);
            const configChanged = prevConfig.auto_enable_enabled !== nextConfig.auto_enable_enabled
                || prevConfig.auto_enable_threshold !== nextConfig.auto_enable_threshold;
            const ttlSel = get('prompt-cache-ttl');
            if (ttlSel) promptCacheUiState.initialTtl = String(ttlSel.value || '');

            if (!configChanged) {
                if (typeof updatePromptCacheUi === 'function') updatePromptCacheUi();
                closePromptCacheModal(false, true);
                if (typeof showToast === 'function') showToast('PromptCache の設定を保存しました', 'success', false);
                return;
            }

            promptCacheUiState.modalBusy = true;
            const saveBtn = get('prompt-cache-config-save');
            if (saveBtn) saveBtn.disabled = true;
            const status = get('prompt-cache-config-status');
            if (status) status.textContent = '保存しています…';
            try {
                const res = await apiFetch(CHAT_CONFIG.urls.handleSettings, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ prompt_cache_config: nextConfig })
                });
                if (!res.ok) throw new Error('設定を保存できませんでした');
                promptCacheUiState.config = nextConfig;
                if (typeof userSettingsSnapshot === 'object' && userSettingsSnapshot) {
                    userSettingsSnapshot.prompt_cache_config = nextConfig;
                }
                clearPromptCacheAutoSuppressed();
                if (typeof updatePromptCacheUi === 'function') updatePromptCacheUi();
                if (status) status.textContent = '保存しました';
                closePromptCacheModal(false, true);
                const triggered = evaluateAutoPromptCache();
                if (!triggered && typeof showToast === 'function') {
                    showToast('PromptCache の設定を保存しました', 'success', false);
                }
            } catch (error) {
                if (status) status.textContent = '';
                if (typeof showToast === 'function') {
                    showToast(error && error.message ? error.message : '設定を保存できませんでした', 'error', true);
                }
            } finally {
                promptCacheUiState.modalBusy = false;
                if (saveBtn) saveBtn.disabled = false;
            }
        }
        window.savePromptCacheSettings = savePromptCacheSettings;

        (function bindPromptCacheModalEvents() {
            const init = () => {
                const modal = get('prompt-cache-modal');
                if (!modal || modal.dataset.promptCacheBound === '1') return;
                modal.dataset.promptCacheBound = '1';
                const autoChk = get('prompt-cache-cfg-auto-enable');
                if (autoChk) {
                    autoChk.addEventListener('change', () => {
                        const wrap = get('prompt-cache-cfg-auto-threshold-wrap');
                        if (wrap) wrap.classList.toggle('opacity-60', !autoChk.checked);
                    });
                }
                modal.querySelectorAll('[data-prompt-cache-threshold]').forEach((btn) => {
                    btn.addEventListener('click', () => {
                        const input = get('prompt-cache-cfg-auto-threshold');
                        if (input) input.value = btn.getAttribute('data-prompt-cache-threshold') || '10000';
                        if (autoChk && !autoChk.checked) {
                            autoChk.checked = true;
                            autoChk.dispatchEvent(new Event('change'));
                        }
                    });
                });
                modal.addEventListener('click', (event) => {
                    if (event.target === modal) closePromptCacheModal();
                });
                document.addEventListener('keydown', (event) => {
                    if (event.key === 'Escape' && get('prompt-cache-modal')?.classList.contains('modal-open')) {
                        closePromptCacheModal();
                    }
                });
            };
            if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
            else init();
        })();
        // endregion
