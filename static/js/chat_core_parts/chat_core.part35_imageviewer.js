        // region: Image viewer
        // Image Viewer Logic
        let viewerImages = [];
        let viewerIndex = 0;
        let s = null;
        let p = null;
        let z = 1;
        let vX = 0;
        let vY = 0;
        let suppressViewerCloseClick = false;
        let viewerClosing = false, viewerAnimToken = 0, viewerHiddenSourceEl = null;

        function isViewerReducedMotion() {
            return Boolean(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
        }

        function setViewerHiddenSource(el) {
            if (viewerHiddenSourceEl && viewerHiddenSourceEl !== el) {
                try { viewerHiddenSourceEl.style.visibility = ''; } catch (_) {}
                viewerHiddenSourceEl = null;
            }
            if (el && el.isConnected) {
                try { el.style.visibility = 'hidden'; viewerHiddenSourceEl = el; } catch (_) {}
            }
        }

        function getViewerSourceRect(el) {
            if (!el || !el.isConnected) return null;
            const rect = el.getBoundingClientRect();
            if (!rect || rect.width < 4 || rect.height < 4 || rect.bottom <= 0 || rect.top >= window.innerHeight || rect.right <= 0 || rect.left >= window.innerWidth) return null;
            return rect;
        }

        function getViewerTargetRect(img, sourceEl) {
            const content = document.querySelector('.viewer-content');
            const stage = content ? content.getBoundingClientRect() : { left: 0, top: 0, width: window.innerWidth, height: window.innerHeight };
            let width = img ? img.offsetWidth : 0, height = img ? img.offsetHeight : 0;
            if (!(width > 0 && height > 0)) {
                const natW = (img && img.naturalWidth) || (sourceEl && sourceEl.naturalWidth) || 0;
                const natH = (img && img.naturalHeight) || (sourceEl && sourceEl.naturalHeight) || 0;
                if (natW > 0 && natH > 0) {
                    const maxW = Math.min(stage.width || window.innerWidth, window.innerWidth * 0.96);
                    const maxH = Math.min(stage.height || window.innerHeight, window.innerHeight * 0.85);
                    const fit = Math.min(maxW / natW, maxH / natH, 1);
                    width = natW * fit; height = natH * fit;
                }
            }
            if (!(width > 0 && height > 0)) return null;
            return { left: (stage.left + stage.width / 2) - width / 2, top: (stage.top + stage.height / 2) - height / 2, width, height };
        }

        function isViewerSourceCover(sourceEl) {
            if (!sourceEl || !window.getComputedStyle) return false;
            try { return window.getComputedStyle(sourceEl).objectFit === 'cover'; } catch (_) { return false; }
        }

        function getViewerSourceCorners(sourceEl, sourceRect) {
            const corners = { tl: 0, tr: 0, br: 0, bl: 0 };
            if (!sourceEl || !sourceRect || !window.getComputedStyle) return corners;
            const readRadii = (el) => {
                try {
                    const cs = window.getComputedStyle(el);
                    return {
                        tl: parseFloat(cs.borderTopLeftRadius) || 0,
                        tr: parseFloat(cs.borderTopRightRadius) || 0,
                        br: parseFloat(cs.borderBottomRightRadius) || 0,
                        bl: parseFloat(cs.borderBottomLeftRadius) || 0,
                        overflow: cs.overflow || '',
                    };
                } catch (_) {
                    return { tl: 0, tr: 0, br: 0, bl: 0, overflow: '' };
                }
            };
            const own = readRadii(sourceEl);
            corners.tl = own.tl; corners.tr = own.tr; corners.br = own.br; corners.bl = own.bl;
            let parent = sourceEl.parentElement;
            for (let depth = 0; parent && depth < 3; depth += 1, parent = parent.parentElement) {
                const pr = parent.getBoundingClientRect ? parent.getBoundingClientRect() : null;
                if (!pr || pr.width <= 0 || pr.height <= 0) continue;
                const pRadii = readRadii(parent);
                if (!/(hidden|clip)/.test(pRadii.overflow)) continue;
                const tol = 2.5;
                const matchTop = Math.abs(sourceRect.top - pr.top) <= tol;
                const matchRight = Math.abs(sourceRect.right - pr.right) <= tol;
                const matchBottom = Math.abs(sourceRect.bottom - pr.bottom) <= tol;
                const matchLeft = Math.abs(sourceRect.left - pr.left) <= tol;
                if (matchTop && matchLeft) corners.tl = Math.max(corners.tl, pRadii.tl);
                if (matchTop && matchRight) corners.tr = Math.max(corners.tr, pRadii.tr);
                if (matchBottom && matchRight) corners.br = Math.max(corners.br, pRadii.br);
                if (matchBottom && matchLeft) corners.bl = Math.max(corners.bl, pRadii.bl);
            }
            return corners;
        }

        function computeViewerFlipForMode(sourceRect, targetRect, isCover, sourceCorners = null) {
            if (!sourceRect || !targetRect || targetRect.width <= 0 || targetRect.height <= 0) return null;
            const srcCx = sourceRect.left + sourceRect.width / 2, srcCy = sourceRect.top + sourceRect.height / 2;
            const dstCx = targetRect.left + targetRect.width / 2, dstCy = targetRect.top + targetRect.height / 2;
            const rx = sourceRect.width / targetRect.width;
            const ry = sourceRect.height / targetRect.height;
            const rawScale = isCover ? Math.max(rx, ry) : Math.min(rx, ry);
            const scale = Math.max(0.05, Math.min(2, rawScale));
            const insetX = (isCover && scale > 0) ? Math.max(0, (targetRect.width - sourceRect.width / scale) / 2) : 0;
            const insetY = (isCover && scale > 0) ? Math.max(0, (targetRect.height - sourceRect.height / scale) / 2) : 0;
            const c = sourceCorners || { tl: 0, tr: 0, br: 0, bl: 0 };
            const hasCorners = c.tl > 0.5 || c.tr > 0.5 || c.br > 0.5 || c.bl > 0.5;
            let clipPath = 'inset(0px 0px 0px 0px round 12px 12px 12px 12px)';
            if (insetX > 0.5 || insetY > 0.5 || hasCorners) {
                const tl = (c.tl / scale).toFixed(2);
                const tr = (c.tr / scale).toFixed(2);
                const br = (c.br / scale).toFixed(2);
                const bl = (c.bl / scale).toFixed(2);
                clipPath = `inset(${insetY.toFixed(2)}px ${insetX.toFixed(2)}px ${insetY.toFixed(2)}px ${insetX.toFixed(2)}px round ${tl}px ${tr}px ${br}px ${bl}px)`;
            }
            return { dx: srcCx - dstCx, dy: srcCy - dstCy, scale, clipPath };
        }

        function computeViewerFlipTransform(sourceRect, targetRect) {
            return computeViewerFlipForMode(sourceRect, targetRect, false);
        }

        function applyViewerTransform() {
            const img = get('image-viewer-img');
            if (!img) return;
            img.style.transform = `translate(${vX}px, ${vY}px) scale(${z})`;
        }

        // Keep the established swipe-regression markers in the readable bundle.
        // let viewerSwipe = null
        // viewerSwipe.dir = dx > 0 ? -1 : 1
        // viewerSwipe.resist = true
        // const effDx = viewerSwipe.resist ? dx * 0.3 : dx

        function resetViewerTransform() {
            p = null;
            z = 1;
            vX = vY = 0;
        }

        function resetViewerDragVisuals(viewer) {
            if (!viewer) return;
            viewer.classList.remove('viewer-dragging');
            viewer.style.removeProperty('--viewer-drag-bg-alpha');
            viewer.style.removeProperty('--viewer-drag-chrome-opacity');
            viewer.style.background = '';
            viewer.style.transition = '';
        }

        function computeViewerSwipeDismissMetrics(dy, stageHeight) {
            const h = Math.max(stageHeight || window.innerHeight || 600, 1);
            const progress = Math.min(Math.abs(dy) / (h * 0.45), 1);
            return {
                progress,
                scale: 1 - progress * 0.16,
                backdropAlpha: 0.96 * (1 - progress * 0.72),
                chromeOpacity: Math.max(0, 1 - progress * 2.5),
            };
        }

        function shouldViewerSwipeDismiss(dy, vy, stageHeight) {
            const h = Math.max(stageHeight || window.innerHeight || 600, 1);
            const threshold = Math.max(72, Math.min(h * 0.16, 140));
            if (Math.abs(dy) >= threshold) return true;
            return Math.abs(vy) >= 0.55 && Math.abs(dy) >= 24 && Math.sign(vy) === Math.sign(dy);
        }

        function openImageViewer(startUrl, groupSelector = '.chat-image', sourceElement = null) {
            const allImgs = Array.from(document.querySelectorAll(groupSelector));
            const items = allImgs.map(img => ({
                url: img.dataset.viewerSrc || img.currentSrc || img.src,
                filename: img.dataset.viewerFilename || img.title || (img.dataset.viewerSrc || img.currentSrc || img.src).split('/').pop(),
                element: img
            }));
            let idx = sourceElement ? items.findIndex(item => item.element === sourceElement) : -1;
            if (idx === -1) idx = items.findIndex(item => item.url === startUrl);
            if (idx === -1) return openViewerWithItems([{ url: startUrl, filename: startUrl.split('/').pop(), element: sourceElement || null }], 0);
            openViewerWithItems(items, idx);
        }

        function openViewerWithItems(items, index) {
            const viewer = get('image-viewer');
            if (!viewer) return;
            viewerAnimToken += 1;
            viewerClosing = false;
            viewer.classList.remove('closing', 'viewer-shared-open');
            resetViewerDragVisuals(viewer);
            setViewerHiddenSource(null);
            viewerImages = items;
            viewerIndex = (index >= 0 && index < items.length) ? index : 0;
            resetViewerTransform();
            clearViewerAdjacent();
            const item = viewerImages[viewerIndex], sourceEl = item && item.element ? item.element : null;
            const sourceRect = isViewerReducedMotion() ? null : getViewerSourceRect(sourceEl);
            if (sourceRect) viewer.classList.add('viewer-shared-open');
            viewer.classList.add('visible');
            sourceRect ? updateViewerState({ fade: false, sourceEl, sourceRect }) : updateViewerState();
            document.addEventListener('keydown', handleViewerKeydown);
        }

        function finalizeCloseViewer(token) {
            if (token !== viewerAnimToken) return;
            const viewer = get('image-viewer'), img = get('image-viewer-img');
            const wasClosing = Boolean(viewer && viewer.classList.contains('closing'));
            viewerClosing = false;
            if (viewer) {
                if (wasClosing) viewer.style.transition = 'none';
                viewer.classList.remove('visible', 'closing', 'viewer-shared-open', 'viewer-dragging', 'viewer-svg');
                viewer.style.removeProperty('--viewer-drag-bg-alpha');
                viewer.style.removeProperty('--viewer-drag-chrome-opacity');
                viewer.style.background = '';
                if (wasClosing) {
                    void viewer.offsetWidth;
                    viewer.style.transition = '';
                }
            }
            document.removeEventListener('keydown', handleViewerKeydown);
            clearViewerAdjacent();
            setViewerHiddenSource(null);
            if (img) {
                img.onload = img.onerror = null;
                img.style.transition = img.style.transform = img.style.opacity = img.style.clipPath = '';
            }
            viewerImages = []; viewerIndex = 0; s = null; resetViewerTransform();
        }

        function closeImageViewer(opts) {
            const viewer = get('image-viewer');
            if (!viewer || !viewer.classList.contains('visible')) return;
            const immediate = Boolean(opts && opts.immediate) || isViewerReducedMotion();
            if (viewerClosing && !immediate) return;

            const item = viewerImages[viewerIndex], sourceEl = item && item.element ? item.element : null;
            const sourceRect = immediate ? null : getViewerSourceRect(sourceEl);
            const img = get('image-viewer-img');
            const targetRect = (sourceRect && img) ? getViewerTargetRect(img, sourceEl) : null;
            const flip = (sourceRect && targetRect) ? computeViewerFlipForMode(sourceRect, targetRect, isViewerSourceCover(sourceEl), getViewerSourceCorners(sourceEl, sourceRect)) : null;

            const fromSwipeDismiss = Boolean(opts && opts.fromSwipeDismiss);
            const token = ++viewerAnimToken;
            if (!immediate && (flip || fromSwipeDismiss) && img) {
                viewerClosing = true;
                setViewerHiddenSource(sourceEl);
                clearViewerAdjacent();
                document.removeEventListener('keydown', handleViewerKeydown);
                viewer.classList.remove('viewer-shared-open');
                if (viewer.classList.contains('viewer-dragging')) {
                    const curAlpha = typeof (opts && opts.backdropAlpha) === 'number' ? opts.backdropAlpha : 0.96;
                    viewer.style.transition = 'none';
                    viewer.style.background = `rgba(2,6,16,${curAlpha.toFixed(3)})`;
                    viewer.classList.remove('viewer-dragging');
                    viewer.style.removeProperty('--viewer-drag-bg-alpha');
                    viewer.style.removeProperty('--viewer-drag-chrome-opacity');
                    void viewer.offsetWidth;
                    viewer.style.transition = '';
                }
                viewer.classList.add('closing');
                viewer.style.background = '';
                if (flip) {
                    img.style.clipPath = 'inset(0px 0px 0px 0px round 12px 12px 12px 12px)';
                    void img.offsetWidth;
                    img.style.transition = 'transform 0.26s var(--ease-out), opacity 0.24s var(--ease-out), clip-path 0.26s var(--ease-out)';
                    img.style.transform = `translate(${flip.dx}px, ${flip.dy}px) scale(${flip.scale})`;
                    img.style.clipPath = flip.clipPath;
                    img.style.opacity = '1';
                } else {
                    const content = document.querySelector('.viewer-content');
                    const stageHeight = content ? content.clientHeight : window.innerHeight;
                    const swipeDir = (opts && opts.swipeDir) >= 0 ? 1 : -1;
                    const dragX = typeof (opts && opts.dragX) === 'number' ? opts.dragX : 0;
                    void img.offsetWidth;
                    img.style.transition = 'transform 0.22s var(--ease-out), opacity 0.22s var(--ease-out)';
                    img.style.transform = `translate(${dragX.toFixed(1)}px, ${(swipeDir * stageHeight * 0.75).toFixed(1)}px) scale(0.8)`;
                    img.style.opacity = '0';
                }
                let doneCalled = false;
                const done = () => { if (!doneCalled) { doneCalled = true; finalizeCloseViewer(token); } };
                const onEnd = (e) => { if (!e || (e.target === img && e.propertyName === 'transform')) { img.removeEventListener('transitionend', onEnd); done(); } };
                img.addEventListener('transitionend', onEnd);
                setTimeout(done, flip ? 290 : 250);
                return;
            }
            finalizeCloseViewer(token);
        }

        function clearViewerAdjacent() {
            const adj = document.querySelector('.viewer-adjacent');
            if (adj) adj.remove();
        }

        function renderViewerChrome() {
            if (!viewerImages.length) return;
            const meta = get('image-viewer-meta');
            const prevBtn = document.querySelector('.viewer-nav.prev');
            const nextBtn = document.querySelector('.viewer-nav.next');
            const item = viewerImages[viewerIndex];
            const viewer = get('image-viewer');
            if (viewer) viewer.classList.toggle('viewer-svg', Boolean(item && item.isSvg));
            const repairButton = get('viewer-repair-svg');
            if (repairButton) {
                const canRepair = Boolean(item && typeof item.onRepair === 'function');
                repairButton.style.display = canRepair ? 'flex' : 'none';
                if (repairButton.dataset.busy !== '1') {
                    repairButton.disabled = false;
                    repairButton.innerHTML = '<i class="fas fa-screwdriver-wrench" aria-hidden="true"></i><span>この図を修正</span>';
                }
            }
            const copyUrlButton = get('viewer-copy-url');
            if (copyUrlButton) copyUrlButton.style.display = (item && item.isSvg) ? 'none' : 'flex';
            const reuseButton = get('viewer-reuse-image');
            if (reuseButton) reuseButton.style.display = (item && item.isSvg) ? 'none' : 'flex';
            const editButton = get('viewer-edit-image');
            if (editButton) editButton.style.display = getViewerAttachmentRow(item) ? 'flex' : 'none';
            const denoiseButton = get('viewer-denoise-image');
            if (denoiseButton) {
                const canDenoise = Boolean(item && isDenoisableStaticImageUrl(item.url, item.filename));
                denoiseButton.style.display = canDenoise ? 'flex' : 'none';
            }

            meta.innerText = `${viewerIndex + 1} / ${viewerImages.length} • ${item.filename}`;

            // Preload next image
            if (viewerIndex < viewerImages.length - 1) {
                const preload = new Image();
                preload.src = viewerImages[viewerIndex + 1].url;
            }

            prevBtn.style.display = viewerImages.length > 1 ? 'flex' : 'none';
            nextBtn.style.display = viewerImages.length > 1 ? 'flex' : 'none';
            prevBtn.style.opacity = viewerIndex > 0 ? '1' : '0.3';
            nextBtn.style.opacity = viewerIndex < viewerImages.length - 1 ? '1' : '0.3';
            prevBtn.style.pointerEvents = viewerIndex > 0 ? 'auto' : 'none';
            nextBtn.style.pointerEvents = viewerIndex < viewerImages.length - 1 ? 'auto' : 'none';
        }

        function getViewerAttachmentRow(item) {
            const row = item && item.element && item.element.uploadRow;
            return row && row.isConnected && row.querySelector('.upload-marker') ? row : null;
        }

        function editCurrentAttachmentImage() {
            const row = getViewerAttachmentRow(viewerImages[viewerIndex]);
            if (!row) return;
            closeImageViewer({ immediate: true });
            openMarkerModalForRow(row);
        }

        function repairCurrentViewerSvg() {
            if (!viewerImages.length) return;
            const item = viewerImages[viewerIndex];
            if (!item || typeof item.onRepair !== 'function') return;
            const repairButton = get('viewer-repair-svg');
            if (repairButton && repairButton.dataset.busy === '1') return;
            item.onRepair(repairButton, (ok, updatedUrl) => {
                if (repairButton) {
                    delete repairButton.dataset.busy;
                    repairButton.disabled = false;
                    repairButton.innerHTML = '<i class="fas fa-screwdriver-wrench" aria-hidden="true"></i><span>この図を修正</span>';
                }
                if (ok && updatedUrl && viewerImages[viewerIndex] === item) {
                    item.url = updatedUrl;
                    const img = get('image-viewer-img');
                    if (img) img.src = updatedUrl;
                }
            });
        }

        async function openAnimeDenoiseForRow(row) {
            if (!row || !row.isConnected) return;
            const uploadId = row.dataset.uploadId;
            const fastEntry = uploadId && typeof browserFastLocalFiles !== 'undefined' ? browserFastLocalFiles.get(uploadId) : null;
            const filepath = row.getAttribute('data-filename');
            const localUrl = row.getAttribute('data-local-url');
            const srcUrl = localUrl || (filepath ? buildFileUrl(filepath) : '');
            const filename = (typeof getRowAttachmentName === 'function' ? getRowAttachmentName(row) : '') || row.dataset.displayName || 'image.png';
            try {
                const denoise = await ensureAnimeDenoiseLoaded();
                await denoise.openForAttachmentRow({
                    row,
                    blob: fastEntry && fastEntry.file ? fastEntry.file : null,
                    url: srcUrl,
                    filename,
                    onApplyAttachment: async (blob, outName) => {
                        const file = new File([blob], outName, { type: 'image/png' });
                        const rowObj = {
                            row,
                            uploadId,
                            status: row.querySelector('.upload-status'),
                            bar: row.querySelector('.upload-progress > div')
                        };
                        if (rowObj.status) rowObj.status.textContent = 'ノイズ除去反映中...';
                        updateUploadRowFile(rowObj, file);
                        if (browserFastModeEnabled && uploadId && typeof browserFastLocalFiles !== 'undefined') {
                            browserFastLocalFiles.set(uploadId, { file, name: outName });
                            if (rowObj.status) rowObj.status.textContent = 'ノイズ除去済み';
                            updateFilePreview();
                            showToast('添付画像をノイズ除去後の画像に更新しました', 'success');
                            return;
                        }
                        const prevFilename = row.getAttribute('data-filename');
                        const prevSource = getRowAttachmentSource(row);
                        if (prevFilename && !row.dataset.originalFilename) {
                            row.dataset.originalFilename = prevFilename;
                            row.dataset.originalSource = prevSource;
                            setAttachmentSourceForPath(prevFilename, prevSource);
                        }
                        const success = await uploadFileWithProgress(file, rowObj);
                        if (success) {
                            if (prevFilename) currentImageUrls = currentImageUrls.filter(x => x !== prevFilename);
                            setRowAttachmentSource(row, 'upload');
                            setRowMarkerState(row, true);
                            showToast('添付画像をノイズ除去後の画像に更新しました', 'success');
                        } else {
                            showToast('ノイズ除去後の画像の反映に失敗しました', 'error', true);
                        }
                        updateFilePreview();
                    }
                });
            } catch (err) {
                showToast((err && err.message) || 'ノイズ除去を起動できませんでした', 'error', true);
            }
        }

        function denoiseCurrentViewerImage() {
            if (!viewerImages.length) return;
            const item = viewerImages[viewerIndex];
            if (!item || !isDenoisableStaticImageUrl(item.url, item.filename)) return;
            const row = item.element && item.element.uploadRow && item.element.uploadRow.isConnected ? item.element.uploadRow : null;
            closeImageViewer({ immediate: true });
            if (row) {
                openAnimeDenoiseForRow(row);
                return;
            }
            const imgEl = item.element && item.element.tagName === 'IMG' ? item.element : null;
            openAnimeDenoiseForMessageImage(imgEl, item.url, item.filename);
        }

        function updateViewerState(opts) {
            if (!viewerImages.length) return;
            const img = get('image-viewer-img');
            if (!img) return;
            const item = viewerImages[viewerIndex];
            const fade = !opts || opts.fade !== false;
            const sourceRect = opts && opts.sourceRect ? opts.sourceRect : null;
            const sourceEl = (opts && opts.sourceEl) || (item && item.element) || null;
            const token = viewerAnimToken;

            resetViewerTransform();

            renderViewerChrome();

            if (sourceRect) {
                const hasLoadedSource = Boolean(sourceEl && sourceEl.tagName === 'IMG' && sourceEl.complete && sourceEl.naturalWidth > 0);
                const thumbSrc = hasLoadedSource ? (sourceEl.currentSrc || sourceEl.src) : '';
                const useThumbFirst = Boolean(thumbSrc && thumbSrc !== item.url);
                img.onload = img.onerror = null;
                img.src = useThumbFirst ? thumbSrc : item.url;
                const startOpenFlip = () => {
                    if (token !== viewerAnimToken || viewerClosing) return;
                    const targetRect = getViewerTargetRect(img, sourceEl);
                    const flip = computeViewerFlipForMode(sourceRect, targetRect, isViewerSourceCover(sourceEl), getViewerSourceCorners(sourceEl, sourceRect));
                    if (!flip) {
                        img.style.transition = 'transform 0.28s var(--ease-out), opacity 0.28s var(--ease-out)';
                        img.style.opacity = '1'; img.style.transform = 'scale(1)'; img.style.clipPath = '';
                        return;
                    }
                    setViewerHiddenSource(sourceEl);
                    img.style.transition = 'none'; img.style.opacity = '1';
                    img.style.transform = `translate(${flip.dx}px, ${flip.dy}px) scale(${flip.scale})`;
                    img.style.clipPath = flip.clipPath;
                    void img.offsetWidth;
                    requestAnimationFrame(() => {
                        if (token !== viewerAnimToken || viewerClosing) return;
                        img.style.transition = 'transform 0.3s var(--ease-out), opacity 0.24s var(--ease-out), clip-path 0.3s var(--ease-out)';
                        img.style.transform = 'translate(0px, 0px) scale(1)';
                        img.style.clipPath = 'inset(0px 0px 0px 0px round 12px 12px 12px 12px)';
                        setTimeout(() => {
                            if (token !== viewerAnimToken || viewerClosing) return;
                            const v = get('image-viewer'); if (v) v.classList.remove('viewer-shared-open');
                            img.style.transition = '';
                            img.style.clipPath = '';
                        }, 320);
                    });
                };
                if ((img.complete && img.naturalWidth) || hasLoadedSource) {
                    startOpenFlip();
                } else {
                    img.style.transition = 'none'; img.style.opacity = '0';
                    img.onload = img.onerror = startOpenFlip;
                }
                if (useThumbFirst) {
                    const full = new Image();
                    full.onload = () => {
                        if (token === viewerAnimToken && !viewerClosing && viewerImages[viewerIndex] === item) img.src = item.url;
                    };
                    full.src = item.url;
                }
                return;
            }

            setViewerHiddenSource(sourceEl);

            img.style.transition = 'none';
            img.style.transform = fade ? 'scale(0.96)' : 'translate(0, 0) scale(1)';
            img.style.opacity = fade ? '0.35' : '0';

            const reveal = () => {
                if (token !== viewerAnimToken || viewerClosing) return;
                img.style.transition = fade ? 'transform 0.28s var(--ease-out), opacity 0.28s var(--ease-out)' : 'none';
                img.style.opacity = '1';
                img.style.transform = 'scale(1)';
                if (!fade) clearViewerAdjacent();
            };

            if (fade) {
                setTimeout(() => {
                    if (token !== viewerAnimToken || viewerClosing) return;
                    if (s && s.active) return;
                    img.src = item.url;
                    img.onload = reveal;
                    img.onerror = reveal;
                    if (img.complete && img.naturalWidth) reveal();
                }, 140);
            } else {
                img.src = item.url;
                img.onload = reveal;
                img.onerror = reveal;
                if (img.complete && img.naturalWidth) reveal();
            }
        }

        function navImage(dir) {
            const newIndex = viewerIndex + dir;
            if (newIndex >= 0 && newIndex < viewerImages.length) {
                clearViewerAdjacent();
                viewerIndex = newIndex;
                updateViewerState();
            }
        }

        function getViewerAdjacent(dir) {
            const content = document.querySelector('.viewer-content');
            if (!content) return null;
            const targetIndex = viewerIndex + dir;
            if (targetIndex < 0 || targetIndex >= viewerImages.length) return null;
            let adj = content.querySelector('.viewer-adjacent');
            if (!adj) {
                adj = document.createElement('img');
                adj.className = 'viewer-adjacent';
                adj.alt = '';
                content.appendChild(adj);
            }
            adj.src = viewerImages[targetIndex].url;
            adj.dataset.dir = String(dir);
            return adj;
        }

        function onViewerTouchStart(e) {
            if (!viewerImages.length || viewerClosing) return;
            if (e.touches.length >= 2) {
                if (s && s.mode === 'dismiss') resetViewerDragVisuals(get('image-viewer'));
                const first = e.touches[0];
                const second = e.touches[1];
                p = {
                    d: Math.hypot(first.clientX - second.clientX, first.clientY - second.clientY) || 1,
                    s: z,
                    mx: (first.clientX + second.clientX) / 2,
                    my: (first.clientY + second.clientY) / 2,
                    x: vX,
                    y: vY
                };
                s = null;
                e.preventDefault();
                return;
            }
            if (e.touches.length !== 1) return;
            const touch = e.touches[0];
            if (z > 1) {
                s = {
                    startX: touch.clientX,
                    startY: touch.clientY,
                    dx: vX,
                    dy: vY
                };
                return;
            }
            s = {
                startX: touch.clientX,
                startY: touch.clientY,
                lastX: touch.clientX,
                lastY: touch.clientY,
                dx: 0,
                dy: 0,
                vx: 0,
                vy: 0,
                dir: 0,
                mode: null,
                active: false,
                resist: false,
                adjacent: null,
                lastTime: Date.now()
            };
        }

        function onViewerTouchMove(e) {
            if (viewerClosing) return;
            if (e.touches.length >= 2) {
                if (!p) {
                    if (s && s.mode === 'dismiss') resetViewerDragVisuals(get('image-viewer'));
                    const first = e.touches[0];
                    const second = e.touches[1];
                    p = {
                        d: Math.hypot(first.clientX - second.clientX, first.clientY - second.clientY) || 1,
                        s: z,
                        mx: (first.clientX + second.clientX) / 2,
                        my: (first.clientY + second.clientY) / 2,
                        x: vX,
                        y: vY
                    };
                    s = null;
                }
                const first = e.touches[0];
                const second = e.touches[1];
                const distance = Math.hypot(first.clientX - second.clientX, first.clientY - second.clientY) || 1;
                const midpointX = (first.clientX + second.clientX) / 2;
                const midpointY = (first.clientY + second.clientY) / 2;
                z = Math.min(6, Math.max(1, p.s * distance / p.d));
                if (z <= 1.0001) {
                    z = 1;
                    vX = 0;
                    vY = 0;
                } else {
                    vX = p.x + midpointX - p.mx;
                    vY = p.y + midpointY - p.my;
                }
                const img = get('image-viewer-img');
                if (!img) return;
                e.preventDefault();
                img.style.transition = 'none';
                applyViewerTransform();
                return;
            }
            if (p) return;
            if (z > 1 && s && !s.active) {
                const touch = e.touches[0];
                if (!touch) return;
                e.preventDefault();
                vX = s.dx + touch.clientX - s.startX;
                vY = s.dy + touch.clientY - s.startY;
                applyViewerTransform();
                return;
            }
            if (!s) return;
            const touch = e.touches[0];
            if (!touch) return;
            const dx = touch.clientX - s.startX;
            const dy = touch.clientY - s.startY;
            const now = Date.now();
            const dt = Math.max(now - s.lastTime, 1);
            const instantVx = (touch.clientX - s.lastX) / dt;
            const instantVy = (touch.clientY - s.lastY) / dt;
            s.vx = instantVx * 0.6 + s.vx * 0.4;
            s.vy = instantVy * 0.6 + s.vy * 0.4;
            s.lastX = touch.clientX;
            s.lastY = touch.clientY;
            s.lastTime = now;
            s.dx = dx;
            s.dy = dy;

            if (!s.active) {
                if (Math.abs(dx) < 10 && Math.abs(dy) < 10) return;
                if (Math.abs(dx) < Math.abs(dy) * 1.15) {
                    s.active = true;
                    s.mode = 'dismiss';
                    clearViewerAdjacent();
                } else {
                    s.active = true;
                    s.mode = 'nav';
                    s.dir = dx > 0 ? -1 : 1;
                    s.adjacent = getViewerAdjacent(s.dir);
                    if (!s.adjacent) s.resist = true;
                }
            }

            e.preventDefault();

            const img = get('image-viewer-img');
            if (!img) return;

            const content = document.querySelector('.viewer-content');
            if (s.mode === 'dismiss') {
                const viewer = get('image-viewer');
                const stageHeight = content ? content.clientHeight : window.innerHeight;
                const metrics = computeViewerSwipeDismissMetrics(dy, stageHeight);
                const dragX = dx * 0.25;
                if (viewer) {
                    viewer.classList.add('viewer-dragging');
                    viewer.style.setProperty('--viewer-drag-bg-alpha', metrics.backdropAlpha.toFixed(3));
                    viewer.style.setProperty('--viewer-drag-chrome-opacity', metrics.chromeOpacity.toFixed(3));
                }
                img.style.transition = 'none';
                img.style.transform = `translate(${dragX.toFixed(1)}px, ${dy.toFixed(1)}px) scale(${metrics.scale.toFixed(4)})`;
                img.style.opacity = '1';
                return;
            }

            const stageWidth = content ? content.clientWidth : window.innerWidth;
            const effDx = s.resist ? dx * 0.3 : dx;

            img.style.transition = 'none';
            img.style.transform = `translateX(${effDx}px) scale(${1 - Math.min(Math.abs(effDx) / (stageWidth * 4), 0.04)})`;
            img.style.opacity = String(Math.max(1 - Math.min(Math.abs(effDx) / (stageWidth * 0.45), 0.55), 0.4));

            const adj = s.adjacent;
            if (adj) {
                const adjDir = Number(adj.dataset.dir) || 0;
                adj.style.transition = 'none';
                adj.style.transform = `translate(-50%, -50%) translateX(${adjDir * stageWidth + dx}px) scale(0.97)`;
                adj.style.opacity = String(Math.min(Math.abs(dx) / (stageWidth * 0.3), 1));
            }
        }

        function onViewerTouchEnd() {
            if (p) {
                p = null;
                s = null;
                return;
            }
            if (!s) return;
            const swipe = s;
            s = null;

            if (!swipe.active) return;

            suppressViewerCloseClick = true;
            setTimeout(() => { suppressViewerCloseClick = false; }, 120);

            const img = get('image-viewer-img');
            if (!img) return;

            const content = document.querySelector('.viewer-content');
            if (swipe.mode === 'dismiss') {
                const stageHeight = content ? content.clientHeight : window.innerHeight;
                const metrics = computeViewerSwipeDismissMetrics(swipe.dy, stageHeight);
                const dragX = swipe.dx * 0.25;
                if (shouldViewerSwipeDismiss(swipe.dy, swipe.vy, stageHeight)) {
                    closeImageViewer({
                        fromSwipeDismiss: true,
                        swipeDir: swipe.dy >= 0 ? 1 : -1,
                        dragX,
                        backdropAlpha: metrics.backdropAlpha,
                    });
                    return;
                }
                const viewer = get('image-viewer');
                const token = viewerAnimToken;
                if (viewer) {
                    viewer.style.transition = 'none';
                    viewer.style.background = `rgba(2,6,16,${metrics.backdropAlpha.toFixed(3)})`;
                    viewer.classList.remove('viewer-dragging');
                    viewer.style.removeProperty('--viewer-drag-bg-alpha');
                    viewer.style.removeProperty('--viewer-drag-chrome-opacity');
                    void viewer.offsetWidth;
                    viewer.style.transition = 'background 0.24s var(--ease-out)';
                    viewer.style.background = '';
                    setTimeout(() => {
                        if (token === viewerAnimToken && !viewerClosing) viewer.style.transition = '';
                    }, 260);
                }
                img.style.transition = 'transform 0.26s var(--ease-out), opacity 0.26s var(--ease-out)';
                img.style.transform = 'translate(0px, 0px) scale(1)';
                img.style.opacity = '1';
                setTimeout(() => {
                    if (token === viewerAnimToken && !viewerClosing && !s) img.style.transition = '';
                }, 280);
                return;
            }

            const stageWidth = content ? content.clientWidth : window.innerWidth;
            const threshold = stageWidth * 0.22;
            const dir = swipe.dir || (swipe.dx > 0 ? -1 : 1);
            const reducedMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
            const willNav = !swipe.resist && (Math.abs(swipe.dx) > threshold || (Math.abs(swipe.vx) > 0.45 && Math.sign(swipe.dx) === dir));
            const adj = swipe.adjacent;

            if (!willNav) {
                img.style.transition = 'transform 0.32s var(--ease-out), opacity 0.32s var(--ease-out)';
                img.style.transform = 'translateX(0) scale(1)';
                img.style.opacity = '1';
                if (adj) {
                    const adjRef = adj;
                    adj.style.transition = 'transform 0.32s var(--ease-out), opacity 0.32s var(--ease-out)';
                    adj.style.transform = `translate(-50%, -50%) translateX(${dir * stageWidth}px) scale(0.97)`;
                    adj.style.opacity = '0';
                    setTimeout(() => { if (adjRef.isConnected) adjRef.remove(); }, 340);
                }
                return;
            }

            if (reducedMotion) {
                finishSwipeNav(dir);
                return;
            }

            const exitX = dir * stageWidth;
            img.style.transition = 'transform 0.3s var(--ease-out), opacity 0.3s var(--ease-out)';
            img.style.transform = `translateX(${exitX}px) scale(0.96)`;
            img.style.opacity = '0.2';
            if (adj) {
                adj.style.transition = 'transform 0.3s var(--ease-out), opacity 0.3s var(--ease-out)';
                adj.style.transform = 'translate(-50%, -50%) translateX(0) scale(1)';
                adj.style.opacity = '1';
            }
            setTimeout(() => finishSwipeNav(dir), 300);
        }

        function finishSwipeNav(dir) {
            if (!viewerImages.length) return;
            if (s && s.active) return;
            const viewer = get('image-viewer');
            if (!viewer || !viewer.classList.contains('visible')) {
                clearViewerAdjacent();
                return;
            }
            const newIndex = viewerIndex + dir;
            if (newIndex < 0 || newIndex >= viewerImages.length) return;
            viewerIndex = newIndex;
            updateViewerState({ fade: false });
        }

        function handleViewerKeydown(e) {
            if (e.key === 'ArrowLeft') navImage(-1);
            if (e.key === 'ArrowRight') navImage(1);
            if (e.key === 'Escape') closeImageViewer();
        }

        function downloadCurrentImage() {
            if (!viewerImages.length) return;
            const item = viewerImages[viewerIndex];
            const a = document.createElement('a');
            a.href = item.url;
            a.download = item.filename;
            document.body.appendChild(a);
            a.click();
            document.body.removeChild(a);
        }

        function copyCurrentImageUrl() {
            if (!viewerImages.length) return;
            const url = viewerImages[viewerIndex].url;
            // Try to resolve full URL if relative
            const fullUrl = new URL(url, window.location.origin).href;
            copyToClipboard(fullUrl, () => showToast("画像URLをコピーしました", "success"), () => showToast("コピーに失敗しました"));
        }

        function reuseCurrentImage() {
            if (!viewerImages.length) return;
            const item = viewerImages[viewerIndex];
            let path = item.url;
            try {
                // Extract relative path from URL: /files/user/filename -> user/filename
                const urlObj = new URL(path, window.location.origin);
                if (urlObj.pathname.startsWith('/files/')) {
                    path = decodeURIComponent(urlObj.pathname.replace('/files/', ''));
                }
            } catch(e) {}

            if (path) {
                if (!currentImageUrls.includes(path)) {
                    currentImageUrls.push(path);
                    setAttachmentNameForPath(path, item.filename || '');
                    updateFilePreview();
                    showToast("画像を添付ファイルに追加しました", "success");
                    closeImageViewer();
                } else {
                    showToast("この画像は既に添付されています", "info");
                }
            }
        }

        // endregion
