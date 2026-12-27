        // region: Prompt cache cost saving helpers & display formatting
        function emptyCacheSaving() {
            return { low: 0, high: 0, without_cache_low: 0, without_cache_high: 0, active: false, calls: 0 };
        }

        function addCacheSavingPart(target, low, high, withoutCacheLow, withoutCacheHigh, active = false) {
            if (!target) return;
            target.low += Number(low) || 0;
            target.high += Number(high) || 0;
            target.without_cache_low += Math.max(0, Number(withoutCacheLow) || 0);
            target.without_cache_high += Math.max(0, Number(withoutCacheHigh) || 0);
            if (active) {
                target.active = true;
                target.calls = (target.calls || 0) + 1;
            }
        }

        function mergeCacheSaving(target, source) {
            if (!target || !source) return;
            target.low += Number(source.low) || 0;
            target.high += Number(source.high) || 0;
            target.without_cache_low += Math.max(0, Number(source.without_cache_low) || 0);
            target.without_cache_high += Math.max(0, Number(source.without_cache_high) || 0);
            if (source.active) {
                target.active = true;
                target.calls = (target.calls || 0) + (source.calls || 1);
            }
        }

        function diffCacheSaving(after, before) {
            const calls = Math.max(0, (after?.calls || 0) - (before?.calls || 0));
            return {
                low: (after?.low || 0) - (before?.low || 0),
                high: (after?.high || 0) - (before?.high || 0),
                without_cache_low: Math.max(0, (after?.without_cache_low || 0) - (before?.without_cache_low || 0)),
                without_cache_high: Math.max(0, (after?.without_cache_high || 0) - (before?.without_cache_high || 0)),
                active: calls > 0,
                calls
            };
        }

        function costCacheSavingBadge(cost) {
            const cs = cost?.cache_saving;
            if (!cost || !cost.priced || !cs?.active) return '';
            const eps = 1e-12;
            const lo = Number(cs.low) || 0;
            const hi = Number(cs.high) || 0;
            const baseLo = Number(cs.without_cache_low) || 0;
            const baseHi = Number(cs.without_cache_high) || 0;
            if (Math.abs(lo) <= eps && Math.abs(hi) <= eps) return '';
            if (lo > eps) {
                const p1 = baseLo > eps ? Math.round((lo / baseLo) * 100) : 0;
                const p2 = baseHi > eps ? Math.round((hi / baseHi) * 100) : 0;
                const minP = Math.min(p1, p2);
                const maxP = Math.max(p1, p2);
                if (maxP > 0) return minP !== maxP ? `（キャッシュ -${minP}〜${maxP}%）` : `（キャッシュ -${minP}%）`;
                return `（キャッシュ -${costMoneyText(lo)}）`;
            }
            if (hi < -eps) {
                const extraLo = -hi;
                const extraHi = -lo;
                const p1 = baseHi > eps ? Math.round((extraLo / baseHi) * 100) : 0;
                const p2 = baseLo > eps ? Math.round((extraHi / baseLo) * 100) : 0;
                const minP = Math.min(p1, p2);
                const maxP = Math.max(p1, p2);
                if (maxP > 0) return minP !== maxP ? `（キャッシュ +${minP}〜${maxP}%）` : `（キャッシュ +${minP}%）`;
                return `（キャッシュ +${costMoneyText(extraLo)}）`;
            }
            return '（キャッシュ差額あり）';
        }

        function costCacheSavingLabel(cost, rate = null) {
            const cs = cost?.cache_saving;
            if (!cost || !cost.priced || !cs?.active) return '';
            const eps = 1e-12;
            const lo = Number(cs.low) || 0;
            const hi = Number(cs.high) || 0;
            const baseLo = Number(cs.without_cache_low) || 0;
            const baseHi = Number(cs.without_cache_high) || 0;
            const baseText = baseHi - baseLo > eps ? `${costMoneyText(baseLo)}〜${costMoneyText(baseHi)}` : costMoneyText(baseLo);
            if (Math.abs(lo) <= eps && Math.abs(hi) <= eps) {
                return 'キャッシュ効果: 差額なし（キャッシュなし予想と同額）';
            }
            if (lo > eps) {
                const usd = hi - lo > eps ? `${costMoneyText(lo)}〜${costMoneyText(hi)}` : costMoneyText(lo);
                const jpy = rate ? (hi - lo > eps ? `約${jpyMoneyText(lo * rate.rate)}〜${jpyMoneyText(hi * rate.rate)}` : `約${jpyMoneyText(lo * rate.rate)}`) : '';
                const p1 = baseLo > eps ? (lo / baseLo) * 100 : null;
                const p2 = baseHi > eps ? (hi / baseHi) * 100 : null;
                let pct = '';
                if (p1 !== null && p2 !== null && Math.abs(p1 - p2) >= 0.1) {
                    pct = `${Math.min(p1, p2).toFixed(1)}〜${Math.max(p1, p2).toFixed(1)}%安`;
                } else if (p1 !== null || p2 !== null) {
                    pct = `${(p1 ?? p2).toFixed(1)}%安`;
                }
                const details = [jpy, pct, `キャッシュなし予想 ${baseText}`].filter(Boolean).join('・');
                return `キャッシュ効果: ${usd} 節約（${details}）`;
            }
            if (hi < -eps) {
                const extraLo = -hi;
                const extraHi = -lo;
                const usd = extraHi - extraLo > eps ? `+${costMoneyText(extraLo)}〜+${costMoneyText(extraHi)}` : `+${costMoneyText(extraLo)}`;
                const jpy = rate ? (extraHi - extraLo > eps ? `約${jpyMoneyText(extraLo * rate.rate)}〜${jpyMoneyText(extraHi * rate.rate)}増` : `約${jpyMoneyText(extraLo * rate.rate)}増`) : '';
                const p1 = baseHi > eps ? (extraLo / baseHi) * 100 : null;
                const p2 = baseLo > eps ? (extraHi / baseLo) * 100 : null;
                let pct = '';
                if (p1 !== null && p2 !== null && Math.abs(p1 - p2) >= 0.1) {
                    pct = `+${Math.min(p1, p2).toFixed(1)}〜${Math.max(p1, p2).toFixed(1)}%`;
                } else if (p1 !== null || p2 !== null) {
                    pct = `+${(p1 ?? p2).toFixed(1)}%`;
                }
                const details = [jpy, pct, '書込/保存コスト', `キャッシュなし予想 ${baseText}`].filter(Boolean).join('・');
                return `キャッシュ効果: ${usd} 増加（${details}）`;
            }
            return `キャッシュ効果: +${costMoneyText(-lo)}増〜${costMoneyText(hi)}節約（キャッシュなし予想 ${baseText}）`;
        }

        function costCacheSavingToneClass(cost) {
            const cs = cost?.cache_saving;
            if (!cs?.active) return 'text-gray-400';
            if (cs.low > 1e-12) return 'text-emerald-300';
            if (cs.high < -1e-12) return 'text-amber-300';
            return 'text-gray-300';
        }

        function fillCostCacheSaving(el, cost) {
            if (!el) return;
            const cs = cost?.cache_saving;
            if (!cost || !cost.priced || !cs?.active) {
                el.textContent = '';
                el.classList.add('hidden');
                return;
            }
            el.classList.remove('hidden', 'text-emerald-300', 'text-amber-300', 'text-gray-300', 'text-gray-400');
            el.classList.add(costCacheSavingToneClass(cost));
            el.textContent = costCacheSavingLabel(cost, costJpyRate);
            if (!costJpyRate) {
                loadJpyRate().then(rate => {
                    if (rate && el.isConnected) el.textContent = costCacheSavingLabel(cost, rate);
                });
            }
        }

        function costItemCacheSavingText(item) {
            const cs = item?.cache_saving;
            if (!item || !item.priced || !cs?.active) return '';
            const eps = 1e-12;
            const lo = Number(cs.low) || 0;
            const hi = Number(cs.high) || 0;
            const baseLo = Number(cs.without_cache_low) || 0;
            const baseHi = Number(cs.without_cache_high) || 0;
            if (Math.abs(lo) <= eps && Math.abs(hi) <= eps) return 'キャッシュ差額なし';
            if (lo > eps) {
                const usd = hi - lo > eps ? `${costMoneyText(lo)}〜${costMoneyText(hi)}` : costMoneyText(lo);
                const p1 = baseLo > eps ? (lo / baseLo) * 100 : null;
                const p2 = baseHi > eps ? (hi / baseHi) * 100 : null;
                const pct = p1 !== null && p2 !== null && Math.abs(p1 - p2) >= 0.1
                    ? `（${Math.min(p1, p2).toFixed(1)}〜${Math.max(p1, p2).toFixed(1)}%安）`
                    : (p1 !== null || p2 !== null) ? `（${(p1 ?? p2).toFixed(1)}%安）` : '';
                return `キャッシュ節約 ${usd}${pct}`;
            }
            if (hi < -eps) {
                const extraLo = -hi;
                const extraHi = -lo;
                const usd = extraHi - extraLo > eps ? `+${costMoneyText(extraLo)}〜+${costMoneyText(extraHi)}` : `+${costMoneyText(extraLo)}`;
                return `キャッシュ増 ${usd}`;
            }
            return `キャッシュ差額 +${costMoneyText(-lo)}〜-${costMoneyText(hi)}`;
        }
