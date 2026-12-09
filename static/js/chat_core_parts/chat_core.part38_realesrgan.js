
        // region: Real-ESRGAN local message sender
        async function sendRealEsrganLocalMessage(pendingStartedAt) {
            const rawText = get('prompt-input') ? get('prompt-input').value : '';
            const localEntries = Array.from(waifu2xLocalFiles.values()).map((entry) => ({
                blob: entry && entry.file ? entry.file : null,
                filename: (entry && entry.file && entry.file.name) || 'image.png',
                serverRef: null
            })).filter((x) => x.blob);
            const serverRefs = collectImageUrlsForSend();
            const totalCount = localEntries.length + serverRefs.length;
            if (!totalCount) {
                showToast('Real-ESRGAN で高画質化する画像を添付してください（PNG / JPEG / WebP）', 'warning', true);
                return;
            }
            if (totalCount > 4) {
                showToast('Real-ESRGAN は一度に4枚まで処理できます', 'warning', true);
                return;
            }
            let realesrgan;
            let localSync;
            try {
                realesrgan = await ensureRealEsrganLoaded();
                localSync = await ensureLocalImageSyncLoaded().catch(() => window.LocalImageSync || null);
            } catch (err) {
                showToast((err && err.message) || 'Real-ESRGAN モジュールを読み込めませんでした', 'error', true);
                return;
            }

            const opts = realesrgan.normalizeOptions(getRealEsrganOptions());
            const summaryLabel = realesrgan.formatOptionsSummary(opts);
            const displayUserText = rawText.trim() || `Real-ESRGAN (${summaryLabel})`;
            const targetThreadId = currentThreadId || null;
            const targetProjectId = (typeof activeProjectUuid !== 'undefined' && activeProjectUuid) ? activeProjectUuid : null;
            const isTempChat = !!(get('enable-temp-chat') && get('enable-temp-chat').checked);

            if (typeof window.hideProjectViewForChat === 'function') window.hideProjectViewForChat();
            playSendAnimation();
            const welcome = get('welcome-screen');
            if (welcome) welcome.classList.add('hidden');
            const followSend = userAutoScroll && isChatNearBottom();
            if (!followSend) pauseChatAutoScroll();

            const thumbClones = Array.from(get('file-preview-thumbs')?.querySelectorAll('img') || []).map((img) => img.cloneNode(true));
            const userRow = renderMessage(
                Date.now(), 'user', displayUserText,
                serverRefs.length ? JSON.stringify(serverRefs) : null,
                null, null, null, false, null, null, null, null, null, null, null, null, followSend
            );
            if (thumbClones.length && !serverRefs.length && userRow) {
                const thumbnails = document.createElement('div');
                thumbnails.className = 'flex gap-2 flex-wrap mt-1';
                thumbClones.forEach((img) => { img.removeAttribute('onclick'); thumbnails.appendChild(img); });
                const bubble = userRow.querySelector('.message-bubble');
                if (bubble) bubble.appendChild(thumbnails);
            }

            if (get('prompt-input')) {
                get('prompt-input').value = '';
                get('prompt-input').style.height = 'auto';
            }
            resetUploadState();

            const aid = `realesrgan-local-${Date.now()}`;
            get('chat-container').insertAdjacentHTML(
                'beforeend',
                `<div class="flex justify-start mb-4 ai-pending-row fade-in"><div id="${aid}" class="message-bubble ai-pending-bubble bg-gray-700 text-white p-4 rounded-2xl rounded-tl-none shadow-md relative space-y-2"><div class="text-xs font-semibold text-emerald-300 flex items-center gap-2"><i class="fas fa-magnifying-glass-plus" aria-hidden="true"></i><span>Real-ESRGAN (ローカル処理)</span></div><div class="realesrgan-live-status text-xs text-gray-200">準備中...</div><div class="h-2 w-64 max-w-full bg-gray-900 rounded-full overflow-hidden"><div class="realesrgan-live-bar h-full bg-emerald-500 transition-all duration-150" style="width: 2%"></div></div></div></div>`
            );
            const adiv = get(aid);
            activeStreamingBubbleId = aid;
            setSendBtnToStopMode();
            if (followSend) resumeChatAutoScroll();

            const updateProgressUi = (label, frac) => {
                const pct = Math.max(0, Math.min(100, Math.round((Number(frac) || 0) * 100)));
                if (adiv && adiv.isConnected) {
                    const st = adiv.querySelector('.realesrgan-live-status');
                    const bar = adiv.querySelector('.realesrgan-live-bar');
                    if (st) st.textContent = label;
                    if (bar) bar.style.width = `${pct}%`;
                }
                const inDifferentThread = Boolean(targetThreadId && currentThreadId && String(currentThreadId) !== String(targetThreadId));
                realesrgan.updateBgProgressPill('realesrgan', {
                    visible: inDifferentThread || !(adiv && adiv.isConnected),
                    label: `Real-ESRGAN: ${label}`,
                    progress: frac,
                    onClick: () => {
                        if (targetThreadId && typeof loadMessages === 'function') loadMessages(targetThreadId);
                    }
                });
            };

            const inputs = [];
            try {
                for (const item of localEntries) {
                    inputs.push(item);
                }
                for (const ref of serverRefs) {
                    const resp = await fetch(buildFileUrl(ref), { credentials: 'same-origin' });
                    if (!resp.ok) throw new Error(`添付画像を読み込めませんでした (HTTP ${resp.status})`);
                    const blob = await resp.blob();
                    inputs.push({ blob, filename: ref.split('/').pop() || 'image.png', serverRef: ref });
                }

                const outputs = [];
                const metaLines = [];
                for (let idx = 0; idx < inputs.length; idx++) {
                    const inp = inputs[idx];
                    const prefix = inputs.length > 1 ? `[${idx + 1}/${inputs.length}] ` : '';
                    const res = await realesrgan.runUpscale(inp.blob, opts, {
                        onProgress: (label, frac) => {
                            const overall = (idx + frac) / inputs.length;
                            updateProgressUi(`${prefix}${label}`, overall);
                        }
                    });
                    const outName = realesrgan.buildOutputFilename(inp.filename, opts);
                    const backendLabel = res.backend === 'webgpu' ? 'WebGPU' : 'CPU (WASM)';
                    outputs.push({
                        blob: res.blob,
                        filename: outName,
                        blobUrl: URL.createObjectURL(res.blob),
                        width: res.width,
                        height: res.height,
                        inputWidth: res.inputWidth,
                        inputHeight: res.inputHeight,
                        elapsed: res.elapsed,
                        backendLabel
                    });
                    metaLines.push(`${outName}: ${res.inputWidth}×${res.inputHeight} → ${res.width}×${res.height} (${res.elapsed.toFixed(1)}秒 • ${backendLabel})`);
                }

                const summaryMd = `**Real-ESRGAN ローカル処理完了**（${summaryLabel}）\n${metaLines.map((l) => `- ${l}`).join('\n')}`;
                if (adiv && adiv.isConnected) {
                    adiv.classList.remove('ai-pending-bubble');
                    const imgsHtml = outputs.map((o) => renderChatImageHtml(o.blobUrl, o.blobUrl, o.filename, o.filename, o.filename)).join('<br>');
                    const metaHtml = metaLines.map((l) => `<div class="text-[11px] font-mono text-gray-300">${escapeHtml(l)}</div>`).join('');
                    const dlBtns = outputs.map((o, i) => `<a href="${escapeHtml(o.blobUrl)}" download="${escapeHtml(o.filename)}" class="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-emerald-600/80 hover:bg-emerald-500 text-white text-[11px] font-medium transition"><i class="fas fa-download" aria-hidden="true"></i>PNG保存${outputs.length > 1 ? ` (${i + 1})` : ''}</a>`).join(' ');
                    adiv.innerHTML = `<div class="space-y-2">${imgsHtml}<div class="text-xs text-emerald-200 font-medium">Real-ESRGAN ローカル処理完了（${escapeHtml(summaryLabel)}）</div>${metaHtml}<div class="flex flex-wrap gap-2 pt-1">${dlBtns}</div><div class="text-[10px] text-gray-400">Real-ESRGAN (Local) • 端末内処理</div></div>`;
                    if (typeof bindChatImages === 'function') bindChatImages(adiv);
                    if (followSend) scrollToBottom();
                } else {
                    showToast(`Real-ESRGAN の高画質化が完了しました（${outputs.length}枚）`, 'success');
                }

                // Persist turn to account (online) or queue in IndexedDB for automatic sync on reconnect.
                if (localSync && typeof localSync.saveOrQueueLocalTurn === 'function') {
                    const syncResult = await localSync.saveOrQueueLocalTurn({
                        model: 'realesrgan',
                        thread_id: targetThreadId,
                        project_id: targetProjectId,
                        temporary_chat: isTempChat,
                        message: displayUserText,
                        assistant_content: summaryMd,
                        userImages: inputs.map((x) => ({ blob: x.blob, filename: x.filename, serverRef: x.serverRef })),
                        outputImages: outputs.map((o) => ({ blob: o.blob, filename: o.filename })),
                        prompt_options: {
                            realesrgan_model: opts.model,
                            realesrgan_outscale: String(opts.outscale),
                            realesrgan_denoise: String(opts.denoise)
                        }
                    });
                    if (syncResult && syncResult.saved && syncResult.saved.thread_id) {
                        if (!targetThreadId && !currentThreadId) {
                            currentThreadId = syncResult.saved.thread_id;
                            try { history.replaceState(null, '', `/c/${encodeURIComponent(currentThreadId)}`); } catch (_) {}
                        }
                        if (typeof loadThreads === 'function') loadThreads();
                    } else if (syncResult && syncResult.queued) {
                        showToast('オフラインのため端末に保存しました。オンライン復帰時に自動同期します', 'info', true);
                    }
                }
            } catch (err) {
                const cancelled = Boolean(err && err.cancelled);
                const msg = cancelled ? 'Real-ESRGAN 処理をキャンセルしました。' : ((err && err.message) || 'Real-ESRGAN 処理に失敗しました。');
                if (adiv && adiv.isConnected) {
                    adiv.classList.remove('ai-pending-bubble');
                    adiv.innerHTML = `<div class="text-xs ${cancelled ? 'text-gray-300' : 'text-red-300'}">${escapeHtml(msg)}</div>`;
                }
                showToast(msg, cancelled ? 'info' : 'error', !cancelled);
            } finally {
                realesrgan.updateBgProgressPill('realesrgan', { visible: false });
                if (activeStreamingBubbleId === aid) activeStreamingBubbleId = null;
                setSendBtnToSendMode();
                updateFilePreview();
            }
        }
        // endregion
