
        // region: prompt presets modal
        const PROMPT_PRESET_MAX_COUNT = 24;
        const PROMPT_PRESET_NAME_MAX_LEN = 40;
        const promptPresetModalState = {
            presets: [],
            busy: false,
            editingId: null,
            editName: '',
            editOverwrite: false,
            confirmingDeleteId: null,
            eventsBound: false,
        };
        const fetchPromptPresets = async () => {
            const r = await fetch('/api/prompt-presets');
            if (!r.ok) throw new Error('プリセットを読み込めませんでした');
            const data = await r.json();
            return Array.isArray(data && data.presets) ? data.presets : [];
        };
        const savePromptPresets = async (presets) => {
            const r = await fetch('/api/prompt-presets', {method:'PUT', headers:{'Content-Type':'application/json','X-CSRF-Token':csrfToken}, body:JSON.stringify({presets})});
            if (!r.ok) throw new Error('プリセットを保存できませんでした');
            const data = await r.json().catch(() => ({}));
            const saved = Array.isArray(data && data.presets) ? data.presets : presets;
            promptPresetModalState.presets = saved;
            renderWelcomeQuickStart();
            return saved;
        };
        const applyPresetObject = (preset) => {
            if (!preset) return;
            modelChosenManually = false;
            restorePromptOptionsForEdit({model:preset.model, prompt_options:preset.options || {}});
            modelChosenManually = true;
            if (typeof showToast === 'function') {
                showToast(`プリセット「${preset.name || ''}」を適用しました`, 'success');
            }
        };
        window.applyPromptPreset = async (id) => {
            try {
                const preset = (await fetchPromptPresets()).find(p => p.id === id);
                if (!preset) return;
                applyPresetObject(preset);
            } catch (e) { showToast(e.message || 'プリセットを適用できませんでした', 'error'); }
        };
        const setPromptPresetStatus = (msg, isError = false) => {
            const el = get('prompt-preset-status');
            if (!el) return;
            el.textContent = msg || '';
            el.className = isError ? 'text-[11px] text-red-400 min-h-[1em]' : 'text-[11px] text-sky-300 min-h-[1em]';
        };
        const renderPromptPresetModal = () => {
            const listEl = get('prompt-preset-list');
            const countEl = get('prompt-preset-count');
            const currentModelEl = get('prompt-preset-current-model');
            const newNameInput = get('prompt-preset-new-name');
            const createBtn = get('prompt-preset-create-btn');
            const limitNote = get('prompt-preset-limit-note');
            if (!listEl) return;

            const presets = Array.isArray(promptPresetModalState.presets) ? promptPresetModalState.presets : [];
            const atLimit = presets.length >= PROMPT_PRESET_MAX_COUNT;
            const busy = !!promptPresetModalState.busy;

            if (countEl) countEl.textContent = `${presets.length} / ${PROMPT_PRESET_MAX_COUNT}`;
            if (currentModelEl) {
                const modelSel = get('model-select');
                const currentModelId = modelSel ? String(modelSel.value || '') : '';
                const label = currentModelId ? getModelNameById(currentModelId) : '';
                currentModelEl.textContent = label ? `現在のモデル: ${label}` : '';
            }
            if (newNameInput) newNameInput.disabled = busy || atLimit;
            if (createBtn) createBtn.disabled = busy || atLimit;
            if (limitNote) limitNote.classList.toggle('hidden', !atLimit);

            if (!presets.length) {
                listEl.innerHTML = '<div class="text-xs text-gray-400 bg-gray-900/40 border border-dashed border-gray-700 rounded-xl p-4 text-center">保存されたプリセットはまだありません。上の入力欄から現在の設定を保存できます。</div>';
                return;
            }

            listEl.innerHTML = presets.map((preset, idx) => {
                const safeId = escapeHtml(String(preset.id || ''));
                const safeName = escapeHtml(String(preset.name || ''));
                const safeModelName = escapeHtml(getModelNameById(preset.model));
                const isEditing = promptPresetModalState.editingId === preset.id;
                const isConfirmingDelete = promptPresetModalState.confirmingDeleteId === preset.id;
                const disabledAttr = busy ? 'disabled' : '';

                if (isEditing) {
                    const editVal = escapeHtml(String(promptPresetModalState.editName || ''));
                    const overwriteChecked = promptPresetModalState.editOverwrite ? 'checked' : '';
                    return `<div class="bg-gray-900/80 border border-sky-500/50 rounded-xl p-3 space-y-2.5" data-preset-row="${safeId}">
                        <input type="text" data-preset-edit-name="${safeId}" maxlength="${PROMPT_PRESET_NAME_MAX_LEN}" value="${editVal}" placeholder="プリセット名" class="w-full bg-gray-950 border border-gray-600 rounded-lg px-3 py-1.5 text-sm text-white" ${disabledAttr}>
                        <label class="flex items-center gap-2 text-xs text-gray-300 cursor-pointer select-none">
                            <input type="checkbox" data-preset-edit-overwrite="${safeId}" class="accent-sky-400 w-4 h-4" ${overwriteChecked} ${disabledAttr}>
                            <span>現在のモデル・オプションで上書きする</span>
                        </label>
                        <div class="flex items-center justify-end gap-2">
                            <button type="button" data-preset-action="cancel-edit" data-preset-id="${safeId}" data-progress-no-spinner="true" class="app-modal-btn app-modal-btn--ghost text-xs px-3 py-1.5" ${disabledAttr}>キャンセル</button>
                            <button type="button" data-preset-action="save-edit" data-preset-id="${safeId}" data-progress-no-spinner="true" class="app-modal-btn app-modal-btn--primary text-xs px-3 py-1.5" ${disabledAttr}>保存</button>
                        </div>
                    </div>`;
                }

                if (isConfirmingDelete) {
                    return `<div class="bg-red-950/30 border border-red-500/40 rounded-xl p-3 flex flex-wrap items-center justify-between gap-2" data-preset-row="${safeId}">
                        <div class="text-xs text-red-200">「${safeName}」を削除しますか？</div>
                        <div class="flex items-center gap-2">
                            <button type="button" data-preset-action="cancel-delete" data-preset-id="${safeId}" data-progress-no-spinner="true" class="app-modal-btn app-modal-btn--ghost text-xs px-3 py-1.5" ${disabledAttr}>キャンセル</button>
                            <button type="button" data-preset-action="confirm-delete" data-preset-id="${safeId}" data-progress-no-spinner="true" class="px-3 py-1.5 rounded-lg text-xs font-semibold bg-red-600 hover:bg-red-500 text-white transition" ${disabledAttr}>削除する</button>
                        </div>
                    </div>`;
                }

                const upDisabled = busy || idx === 0 ? 'disabled' : '';
                const downDisabled = busy || idx === presets.length - 1 ? 'disabled' : '';
                return `<div class="bg-gray-900/60 border border-gray-700/70 rounded-xl p-3 flex flex-wrap items-center justify-between gap-2" data-preset-row="${safeId}">
                    <div class="min-w-0 flex-1">
                        <div class="text-sm font-medium text-white truncate">⚙ ${safeName}</div>
                        <div class="text-[11px] text-gray-400 truncate mt-0.5">${safeModelName}</div>
                    </div>
                    <div class="flex items-center gap-1.5 shrink-0">
                        <button type="button" data-preset-action="apply" data-preset-id="${safeId}" data-progress-no-spinner="true" title="このプリセットを適用" class="px-2.5 py-1.5 rounded-lg text-xs font-medium bg-sky-600/20 hover:bg-sky-600/35 text-sky-200 border border-sky-500/30 transition" ${disabledAttr}><i class="fas fa-play mr-1"></i>適用</button>
                        <button type="button" data-preset-action="up" data-preset-id="${safeId}" data-progress-no-spinner="true" title="上へ移動" aria-label="上へ移動" class="w-8 h-8 rounded-lg text-xs bg-gray-800 hover:bg-gray-700 text-gray-200 border border-gray-700 disabled:opacity-40 transition flex items-center justify-center" ${upDisabled}><i class="fas fa-arrow-up"></i></button>
                        <button type="button" data-preset-action="down" data-preset-id="${safeId}" data-progress-no-spinner="true" title="下へ移動" aria-label="下へ移動" class="w-8 h-8 rounded-lg text-xs bg-gray-800 hover:bg-gray-700 text-gray-200 border border-gray-700 disabled:opacity-40 transition flex items-center justify-center" ${downDisabled}><i class="fas fa-arrow-down"></i></button>
                        <button type="button" data-preset-action="edit" data-preset-id="${safeId}" data-progress-no-spinner="true" title="編集" aria-label="編集" class="w-8 h-8 rounded-lg text-xs bg-gray-800 hover:bg-gray-700 text-gray-200 border border-gray-700 disabled:opacity-40 transition flex items-center justify-center" ${disabledAttr}><i class="fas fa-pen"></i></button>
                        <button type="button" data-preset-action="delete" data-preset-id="${safeId}" data-progress-no-spinner="true" title="削除" aria-label="削除" class="w-8 h-8 rounded-lg text-xs bg-gray-800 hover:bg-red-900/60 text-red-300 border border-gray-700 hover:border-red-500/50 disabled:opacity-40 transition flex items-center justify-center" ${disabledAttr}><i class="fas fa-trash"></i></button>
                    </div>
                </div>`;
            }).join('');
        };
        const runPromptPresetMutation = async (nextPresets, successMsg) => {
            if (promptPresetModalState.busy) return false;
            promptPresetModalState.busy = true;
            setPromptPresetStatus('保存中...');
            renderPromptPresetModal();
            try {
                await savePromptPresets(nextPresets);
                promptPresetModalState.editingId = null;
                promptPresetModalState.confirmingDeleteId = null;
                setPromptPresetStatus(successMsg || '設定プリセットを保存しました');
                if (typeof showToast === 'function') showToast(successMsg || '設定プリセットを保存しました', 'success');
                return true;
            } catch (e) {
                const msg = (e && e.message) || '操作に失敗しました';
                setPromptPresetStatus(msg, true);
                if (typeof showToast === 'function') showToast(msg, 'error');
                return false;
            } finally {
                promptPresetModalState.busy = false;
                renderPromptPresetModal();
            }
        };
        const createPromptPresetFromModal = async () => {
            const input = get('prompt-preset-new-name');
            const name = input ? String(input.value || '').trim().slice(0, PROMPT_PRESET_NAME_MAX_LEN) : '';
            if (!name) {
                setPromptPresetStatus('プリセット名を入力してください', true);
                if (input) input.focus();
                return;
            }
            if (promptPresetModalState.presets.length >= PROMPT_PRESET_MAX_COUNT) {
                setPromptPresetStatus(`プリセットは最大${PROMPT_PRESET_MAX_COUNT}件まで保存できます`, true);
                return;
            }
            const captured = capturePromptSettingsBeforeEdit();
            const next = [...promptPresetModalState.presets, {
                id: (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') ? crypto.randomUUID() : `preset-${Date.now()}`,
                name,
                model: captured.model,
                options: captured.prompt_options,
            }];
            const ok = await runPromptPresetMutation(next, '設定プリセットを保存しました');
            if (ok && input) input.value = '';
        };
        const bindPromptPresetModalEvents = () => {
            if (promptPresetModalState.eventsBound) return;
            const modal = get('prompt-preset-modal');
            const listEl = get('prompt-preset-list');
            const createBtn = get('prompt-preset-create-btn');
            const newNameInput = get('prompt-preset-new-name');
            if (!modal || !listEl) return;
            promptPresetModalState.eventsBound = true;

            modal.addEventListener('click', (e) => {
                if (e.target === modal) closePromptPresetModal();
            });
            if (createBtn) {
                createBtn.addEventListener('click', () => { createPromptPresetFromModal(); });
            }
            if (newNameInput) {
                newNameInput.addEventListener('keydown', (e) => {
                    if (e.key === 'Enter' && !e.isComposing) {
                        e.preventDefault();
                        createPromptPresetFromModal();
                    }
                });
            }
            listEl.addEventListener('input', (e) => {
                const target = e.target;
                if (target && target.dataset && target.dataset.presetEditName) {
                    promptPresetModalState.editName = String(target.value || '');
                }
            });
            listEl.addEventListener('change', (e) => {
                const target = e.target;
                if (target && target.dataset && target.dataset.presetEditOverwrite) {
                    promptPresetModalState.editOverwrite = !!target.checked;
                }
            });
            listEl.addEventListener('keydown', (e) => {
                const target = e.target;
                if (target && target.dataset && target.dataset.presetEditName && e.key === 'Enter' && !e.isComposing) {
                    e.preventDefault();
                    const id = target.dataset.presetEditName;
                    const saveBtn = Array.from(listEl.querySelectorAll('[data-preset-action="save-edit"]')).find((el) => el.dataset.presetId === id);
                    if (saveBtn) saveBtn.click();
                }
            });
            listEl.addEventListener('click', async (e) => {
                const btn = e.target && e.target.closest ? e.target.closest('[data-preset-action]') : null;
                if (!btn || promptPresetModalState.busy) return;
                const action = btn.dataset.presetAction;
                const id = btn.dataset.presetId;
                const presets = promptPresetModalState.presets;
                const idx = presets.findIndex(p => p.id === id);
                if (idx < 0) return;

                if (action === 'apply') {
                    applyPresetObject(presets[idx]);
                    closePromptPresetModal();
                } else if (action === 'up' && idx > 0) {
                    const next = [...presets];
                    [next[idx - 1], next[idx]] = [next[idx], next[idx - 1]];
                    await runPromptPresetMutation(next, '並び順を保存しました');
                } else if (action === 'down' && idx < presets.length - 1) {
                    const next = [...presets];
                    [next[idx], next[idx + 1]] = [next[idx + 1], next[idx]];
                    await runPromptPresetMutation(next, '並び順を保存しました');
                } else if (action === 'edit') {
                    promptPresetModalState.editingId = id;
                    promptPresetModalState.editName = String(presets[idx].name || '');
                    promptPresetModalState.editOverwrite = false;
                    promptPresetModalState.confirmingDeleteId = null;
                    setPromptPresetStatus('');
                    renderPromptPresetModal();
                    const editInput = Array.from(listEl.querySelectorAll('[data-preset-edit-name]')).find((el) => el.dataset.presetEditName === id);
                    if (editInput) editInput.focus();
                } else if (action === 'cancel-edit') {
                    promptPresetModalState.editingId = null;
                    setPromptPresetStatus('');
                    renderPromptPresetModal();
                } else if (action === 'save-edit') {
                    const nextName = String(promptPresetModalState.editName || '').trim().slice(0, PROMPT_PRESET_NAME_MAX_LEN);
                    if (!nextName) {
                        setPromptPresetStatus('プリセット名を入力してください', true);
                        return;
                    }
                    const next = [...presets];
                    if (promptPresetModalState.editOverwrite) {
                        const captured = capturePromptSettingsBeforeEdit();
                        next[idx] = { ...next[idx], name: nextName, model: captured.model, options: captured.prompt_options };
                    } else {
                        next[idx] = { ...next[idx], name: nextName };
                    }
                    await runPromptPresetMutation(next, '設定プリセットを更新しました');
                } else if (action === 'delete') {
                    promptPresetModalState.confirmingDeleteId = id;
                    promptPresetModalState.editingId = null;
                    setPromptPresetStatus('');
                    renderPromptPresetModal();
                } else if (action === 'cancel-delete') {
                    promptPresetModalState.confirmingDeleteId = null;
                    renderPromptPresetModal();
                } else if (action === 'confirm-delete') {
                    const next = presets.filter(p => p.id !== id);
                    await runPromptPresetMutation(next, '設定プリセットを削除しました');
                }
            });
        };
        const closePromptPresetModal = () => {
            promptPresetModalState.editingId = null;
            promptPresetModalState.confirmingDeleteId = null;
            const modal = get('prompt-preset-modal');
            if (modal) {
                if (typeof hideModal === 'function') hideModal('prompt-preset-modal');
                else modal.classList.add('hidden');
            }
        };
        window.closePromptPresetModal = closePromptPresetModal;
        const openPromptPresetModal = async () => {
            const modal = get('prompt-preset-modal');
            if (!modal) return;
            bindPromptPresetModalEvents();
            promptPresetModalState.editingId = null;
            promptPresetModalState.confirmingDeleteId = null;
            const newNameInput = get('prompt-preset-new-name');
            if (newNameInput) newNameInput.value = '';
            setPromptPresetStatus('読み込み中...');
            if (typeof showModal === 'function') showModal('prompt-preset-modal');
            else modal.classList.remove('hidden');
            try {
                promptPresetModalState.presets = await fetchPromptPresets();
                setPromptPresetStatus('');
            } catch (e) {
                promptPresetModalState.presets = [];
                setPromptPresetStatus((e && e.message) || 'プリセットを読み込めませんでした', true);
            }
            renderPromptPresetModal();
        };
        window.openPromptPresetModal = openPromptPresetModal;
        window.managePromptPresets = openPromptPresetModal;
        // endregion
