        // region: Projects Add Chat Modal (add existing chat to project)
        (function initProjectsAddChatModule() {
            const state = {
                addChatItems: [],
                addChatSelectedIds: new Set(),
                addChatSelectedTitles: new Map(),
                addChatPage: 1,
                addChatHasNext: false,
                addChatQuery: '',
                addChatSearchTimer: null,
                addChatLoading: false,
                addChatSubmitting: false,
                addChatReqSeq: 0,
            };

            function formatAddChatDateGroup(isoStr) {
                if (!isoStr) return { key: 'unknown', label: '日付不明', timeText: '' };
                const d = new Date(isoStr);
                if (Number.isNaN(d.getTime())) return { key: 'unknown', label: '日付不明', timeText: '' };
                const y = d.getFullYear(), m = d.getMonth() + 1, day = d.getDate();
                const pad = (n) => String(n).padStart(2, '0');
                const key = `${y}-${pad(m)}-${pad(day)}`;
                const timeText = `${pad(d.getHours())}:${pad(d.getMinutes())}`;
                const now = new Date();
                const today = new Date(now.getFullYear(), now.getMonth(), now.getDate());
                const diffDays = Math.round((today.getTime() - new Date(y, d.getMonth(), day).getTime()) / 86400000);
                const wd = ['日', '月', '火', '水', '木', '金', '土'][d.getDay()] || '';
                let label = `${y}年${m}月${day}日 (${wd})`;
                if (diffDays === 0) label = `今日 (${y}/${pad(m)}/${pad(day)})`;
                else if (diffDays === 1) label = `昨日 (${y}/${pad(m)}/${pad(day)})`;
                return { key, label, timeText };
            }

            function updateAddProjectChatSelectionUi() {
                const confirmBtn = get('confirm-add-project-chat-btn');
                const statusEl = get('add-project-chat-status');
                const clearBtn = get('clear-add-project-chat-selection-btn');
                const count = state.addChatSelectedIds.size;
                if (confirmBtn) {
                    confirmBtn.disabled = count === 0 || state.addChatSubmitting;
                    confirmBtn.textContent = state.addChatSubmitting
                        ? '追加中...'
                        : (count > 0 ? `${count}件を追加` : '追加');
                }
                if (clearBtn) clearBtn.classList.toggle('hidden', count === 0 || state.addChatSubmitting);
                if (statusEl) {
                    if (count === 1) {
                        const onlyId = Array.from(state.addChatSelectedIds)[0];
                        const onlyTitle = state.addChatSelectedTitles.get(onlyId) || 'New Chat';
                        statusEl.textContent = `選択中: 1件（${onlyTitle}）`;
                    } else if (count > 1) {
                        statusEl.textContent = `選択中: ${count}件`;
                    } else {
                        statusEl.textContent = state.addChatLoading && !state.addChatItems.length
                            ? 'チャットを読み込み中...'
                            : '追加するチャットを選択してください（複数選択可）';
                    }
                }
            }

            function renderAddProjectChatCandidates() {
                const listEl = get('add-project-chat-list');
                const moreBtn = get('add-project-chat-more-btn');
                if (!listEl) return;
                if (state.addChatLoading && !state.addChatItems.length) {
                    const widths = ['66%', '52%', '74%', '58%'];
                    let sk = '<div class="space-y-1.5" aria-busy="true">';
                    widths.forEach((w) => {
                        sk += `<div class="project-thread-skeleton-row"><div class="project-thread-skeleton-left"><div class="project-thread-skeleton-dot project-thread-skeleton-shimmer"></div><div class="project-thread-skeleton-title project-thread-skeleton-shimmer" style="width:${w}"></div></div><div class="project-thread-skeleton-dot project-thread-skeleton-shimmer"></div></div>`;
                    });
                    sk += '</div>';
                    listEl.innerHTML = sk;
                    if (moreBtn) moreBtn.classList.add('hidden');
                    updateAddProjectChatSelectionUi();
                    return;
                }
                if (!state.addChatItems.length) {
                    const emptyMsg = state.addChatQuery
                        ? '検索条件に一致するチャットがありません。'
                        : '追加できる既存のチャットがありません。';
                    listEl.innerHTML = `<div class="text-xs text-gray-500 py-6 text-center">${escapeHtml(emptyMsg)}</div>`;
                    if (moreBtn) moreBtn.classList.add('hidden');
                    updateAddProjectChatSelectionUi();
                    return;
                }
                const groups = new Map();
                state.addChatItems.forEach((item) => {
                    const info = formatAddChatDateGroup(item.updated_at);
                    if (!groups.has(info.key)) groups.set(info.key, { label: info.label, items: [] });
                    groups.get(info.key).items.push({ item, timeText: info.timeText });
                });
                let html = '';
                groups.forEach((group) => {
                    html += `<div class="space-y-1.5"><div class="flex items-center justify-between text-[11px] font-semibold text-gray-400 px-1 pt-1 border-b border-gray-700/70 pb-1"><span class="inline-flex items-center gap-1.5"><i class="fas fa-calendar-day text-[10px] text-blue-400/80"></i><span>${escapeHtml(group.label)}</span></span><span class="text-[10px] text-gray-500 font-normal">${group.items.length}件</span></div><div class="space-y-1">`;
                    group.items.forEach(({ item, timeText }) => {
                        const tid = String(item.id);
                        const isSelected = state.addChatSelectedIds.has(tid);
                        const starHtml = item.is_bookmarked ? '<i class="fas fa-star text-yellow-400 text-[10px] shrink-0"></i>' : '';
                        const tempHtml = item.is_temporary ? '<span class="text-[9px] text-amber-300 border border-amber-500/50 rounded px-1 shrink-0">一時</span>' : '';
                        const projHtml = item.project_name ? `<span class="text-[10px] text-amber-300/90 bg-amber-900/30 border border-amber-700/40 rounded px-1.5 py-0.5 truncate max-w-[10rem]" title="現在の所属: ${escapeHtml(item.project_name)}">${escapeHtml(item.project_name)}</span>` : '';
                        const timeHtml = timeText ? `<span class="text-[10px] text-gray-500 shrink-0 tabular-nums">${escapeHtml(timeText)}</span>` : '';
                        const cls = isSelected ? 'border-blue-500/80 bg-blue-900/25 text-white' : 'border-gray-700/70 bg-gray-900/60 hover:bg-gray-800/80 text-gray-200';
                        html += `<label class="flex items-center gap-2.5 p-2 rounded-lg border cursor-pointer transition text-xs ${cls}"><input type="checkbox" name="add-project-chat-check" value="${escapeHtml(tid)}" class="accent-blue-500 w-3.5 h-3.5 shrink-0" ${isSelected ? 'checked' : ''}><div class="flex items-center gap-1.5 min-w-0 flex-1">${starHtml}<span class="truncate">${escapeHtml(item.title || 'New Chat')}</span>${tempHtml}</div><div class="flex items-center gap-1.5 shrink-0">${projHtml}${timeHtml}</div></label>`;
                    });
                    html += '</div></div>';
                });
                listEl.innerHTML = html;
                if (moreBtn) {
                    moreBtn.classList.toggle('hidden', !state.addChatHasNext);
                    moreBtn.disabled = state.addChatLoading;
                }
                updateAddProjectChatSelectionUi();
            }

            async function loadAddProjectChatCandidates(append = false) {
                const viewingUuid = typeof window.getViewingProjectId === 'function' ? window.getViewingProjectId() : null;
                if (!viewingUuid) return;
                if (!append) {
                    state.addChatPage = 1;
                    state.addChatHasNext = false;
                    state.addChatItems = [];
                }
                const seq = ++state.addChatReqSeq;
                state.addChatLoading = true;
                renderAddProjectChatCandidates();
                const base = (window.CHAT_CONFIG && window.CHAT_CONFIG.urls && window.CHAT_CONFIG.urls.handleThreads) || '/api/threads';
                const params = new URLSearchParams({
                    page: String(state.addChatPage),
                    q: state.addChatQuery || '',
                    exclude_project_id: viewingUuid,
                    sort: 'updated_desc',
                });
                try {
                    const res = await apiFetch(`${base}?${params.toString()}`);
                    if (seq !== state.addChatReqSeq) return;
                    if (!res.ok) {
                        state.addChatLoading = false;
                        renderAddProjectChatCandidates();
                        return;
                    }
                    const data = await res.json();
                    if (seq !== state.addChatReqSeq) return;
                    const items = Array.isArray(data.threads) ? data.threads : [];
                    if (append) {
                        const seen = new Set(state.addChatItems.map((it) => String(it.id)));
                        items.forEach((it) => {
                            const key = String(it.id);
                            if (!seen.has(key)) {
                                seen.add(key);
                                state.addChatItems.push(it);
                            }
                        });
                    } else {
                        state.addChatItems = items;
                    }
                    state.addChatHasNext = !!data.has_next;
                    if (state.addChatHasNext) state.addChatPage = Number(data.next_page || (state.addChatPage + 1));
                } catch (err) {
                    console.error('Failed to load chat candidates for project:', err);
                } finally {
                    if (seq === state.addChatReqSeq) {
                        state.addChatLoading = false;
                        renderAddProjectChatCandidates();
                    }
                }
            }

            window.openAddProjectChatModal = () => {
                const viewingUuid = typeof window.getViewingProjectId === 'function' ? window.getViewingProjectId() : null;
                if (!viewingUuid) return;
                state.addChatSelectedIds.clear();
                state.addChatSelectedTitles.clear();
                state.addChatSubmitting = false;
                state.addChatQuery = '';
                state.addChatItems = [];
                state.addChatPage = 1;
                state.addChatHasNext = false;
                const searchEl = get('add-project-chat-search');
                if (searchEl) searchEl.value = '';
                const subEl = get('add-project-chat-subtitle');
                const viewingDetail = typeof window.getViewingProjectDetail === 'function' ? window.getViewingProjectDetail() : null;
                const activeName = typeof window.getActiveProjectName === 'function' ? window.getActiveProjectName() : '';
                const projName = (viewingDetail && viewingDetail.name) || activeName || '';
                if (subEl) {
                    subEl.textContent = projName
                        ? `「${projName}」へ追加するチャットを選択（複数選択可）`
                        : '追加するチャットを検索して選択（複数選択可）';
                }
                showModal('add-project-chat-modal');
                loadAddProjectChatCandidates(false);
                if (searchEl) setTimeout(() => searchEl.focus(), 50);
            };

            window.closeAddProjectChatModal = () => {
                hideModal('add-project-chat-modal');
                if (state.addChatSearchTimer) {
                    clearTimeout(state.addChatSearchTimer);
                    state.addChatSearchTimer = null;
                }
                state.addChatSelectedIds.clear();
                state.addChatSelectedTitles.clear();
                state.addChatSubmitting = false;
            };

            function bindAddProjectChatUi() {
                const addBtn = get('project-view-add-chat-btn');
                if (addBtn) addBtn.onclick = () => window.openAddProjectChatModal();
                const clearBtn = get('clear-add-project-chat-selection-btn');
                if (clearBtn) {
                    clearBtn.onclick = () => {
                        state.addChatSelectedIds.clear();
                        state.addChatSelectedTitles.clear();
                        renderAddProjectChatCandidates();
                    };
                }
                const listEl = get('add-project-chat-list');
                if (listEl) {
                    listEl.onchange = (e) => {
                        const target = e.target;
                        if (target && target.name === 'add-project-chat-check') {
                            const tid = String(target.value || '');
                            if (!tid) return;
                            if (target.checked) {
                                state.addChatSelectedIds.add(tid);
                                const found = state.addChatItems.find((it) => String(it.id) === tid);
                                state.addChatSelectedTitles.set(tid, (found && found.title) || 'New Chat');
                            } else {
                                state.addChatSelectedIds.delete(tid);
                                state.addChatSelectedTitles.delete(tid);
                            }
                            renderAddProjectChatCandidates();
                        }
                    };
                }
                const searchEl = get('add-project-chat-search');
                if (searchEl) {
                    searchEl.oninput = (e) => {
                        state.addChatQuery = (e.target && e.target.value || '').trim();
                        if (state.addChatSearchTimer) clearTimeout(state.addChatSearchTimer);
                        state.addChatSearchTimer = setTimeout(() => loadAddProjectChatCandidates(false), 250);
                    };
                }
                const moreBtn = get('add-project-chat-more-btn');
                if (moreBtn) {
                    moreBtn.onclick = () => {
                        if (state.addChatHasNext && !state.addChatLoading) loadAddProjectChatCandidates(true);
                    };
                }
                const confirmBtn = get('confirm-add-project-chat-btn');
                if (confirmBtn) {
                    confirmBtn.onclick = async () => {
                        const targetThreadIds = Array.from(state.addChatSelectedIds);
                        const targetProjUuid = typeof window.getViewingProjectId === 'function' ? window.getViewingProjectId() : null;
                        if (!targetThreadIds.length || !targetProjUuid || state.addChatSubmitting) return;
                        state.addChatSubmitting = true;
                        updateAddProjectChatSelectionUi();
                        let addedCount = 0;
                        let failedCount = 0;
                        let lastProjectName = '';
                        try {
                            for (const tid of targetThreadIds) {
                                try {
                                    const res = await apiFetch(`/api/threads/${encodeURIComponent(tid)}/settings`, {
                                        method: 'PUT',
                                        headers: { 'Content-Type': 'application/json' },
                                        body: JSON.stringify({ project_id: targetProjUuid }),
                                    });
                                    if (!res.ok) {
                                        failedCount++;
                                        continue;
                                    }
                                    addedCount++;
                                    const data = await res.json().catch(() => ({}));
                                    if (data.project_name) lastProjectName = data.project_name;
                                    if (String(currentThreadId || '') === String(tid)) {
                                        const activeName = typeof window.getActiveProjectName === 'function' ? window.getActiveProjectName() : '';
                                        window.setActiveProjectContext(data.project_id || targetProjUuid, data.project_name || activeName || '');
                                    }
                                } catch (_) {
                                    failedCount++;
                                }
                            }
                            if (addedCount > 0) {
                                window.closeAddProjectChatModal();
                                if (typeof window.loadProjects === 'function') await window.loadProjects();
                                if (typeof loadThreads === 'function') loadThreads();
                                if (typeof window.loadProjectThreads === 'function') {
                                    await window.loadProjectThreads(targetProjUuid, false);
                                }
                                if (failedCount > 0) {
                                    showToast(`${addedCount}件のチャットを追加しました（${failedCount}件失敗）`, 'warning', true);
                                } else {
                                    const msg = addedCount === 1
                                        ? 'プロジェクトにチャットを追加しました'
                                        : `${addedCount}件のチャットをプロジェクト${lastProjectName ? `「${lastProjectName}」` : ''}に追加しました`;
                                    showToast(msg, 'success');
                                }
                            } else {
                                showToast('チャットの追加に失敗しました', 'error', true);
                                state.addChatSubmitting = false;
                                updateAddProjectChatSelectionUi();
                            }
                        } catch (_) {
                            showToast('チャットの追加に失敗しました', 'error', true);
                            state.addChatSubmitting = false;
                            updateAddProjectChatSelectionUi();
                        }
                    };
                }
            }

            document.addEventListener('DOMContentLoaded', () => {
                try {
                    bindAddProjectChatUi();
                } catch (err) {
                    console.error('projects add chat init failed', err);
                }
            }, { once: true });
        })();
        // endregion
