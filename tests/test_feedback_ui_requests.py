"""Exercise rename and feedback status filtering with synthetic DOM objects."""
import subprocess
from pathlib import Path
from tests.app_source import read_chat_core_source

PARTS = Path(__file__).resolve().parents[1] / 'static/js/chat_core_parts'


def source(part, start, end):
    text = read_chat_core_source()
    return text[text.index(start):text.index(end, text.index(start))]


def run_js(script):
    result = subprocess.run(['node', '-e', script], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr


def test_rename_prefill_cancel_failure_retry_and_header_update():
    run_js('''
const assert = require('node:assert/strict');
const nodes = Object.fromEntries(['modal', 'form', 'input', 'save', 'cancel', 'error'].map(k =>
    ['thread-rename-' + k, {value: '', disabled: false, focus() {}}]));
nodes['thread-rename-modal'] = nodes['thread-rename-modal'];
const get = id => nodes[id];
let shown = 0, hidden = 0, calls = 0, loads = 0, header = '', fail = true;
const showModal = () => shown++, hideModal = () => hidden++;
const loadThreads = () => loads++, setCurrentChatHeaderTitle = s => header = s;
const currentThreadId = 'synthetic-id', CHAT_CONFIG = {urls: {updateTitle: '/api/threads/0/title'}};
const apiFetch = async (url, options) => {
    calls++; assert.equal(url, '/api/threads/synthetic-id/title');
    assert.deepEqual(JSON.parse(options.body), {title: 'new title'});
    return {ok: !fail, json: async () => ({title: 'normalized title'})};
};
const event = {stopPropagation() {}, currentTarget: {focus() {}, closest: () => ({dataset: {threadTitle: 'old <title>'}})}};
const submit = {preventDefault() {}};
''' + source('15', '        function renameThread', '        async function deleteThread') + '''
(async () => {
    renameThread(event, 'synthetic-id');
    assert.equal(get('thread-rename-input').value, 'old <title>');
    get('thread-rename-cancel').onclick();
    assert.equal(calls, 0); assert.equal(hidden, 1);
    renameThread(event, 'synthetic-id');
    get('thread-rename-input').value = '   ';
    await get('thread-rename-form').onsubmit(submit); assert.equal(calls, 0);
    get('thread-rename-input').value = ' new title ';
    await get('thread-rename-form').onsubmit(submit);
    assert.equal(hidden, 1); assert.ok(get('thread-rename-error').textContent);
    assert.equal(get('thread-rename-input').value, ' new title ');
    assert.equal(get('thread-rename-save').disabled, false);
    fail = false;
    await get('thread-rename-form').onsubmit(submit);
    assert.equal(hidden, 2); assert.equal(loads, 1); assert.equal(header, 'normalized title');
})().catch(e => { console.error(e); process.exitCode = 1; });
''')


def test_filter_all_unresolved_individual_empty_and_updated_status():
    run_js('''
const assert = require('node:assert/strict');
const statuses = ['new', 'in_review', 'replied', 'rejected', 'resolved', 'resolved_unreleased'];
const rows = statuses.map(status => ({dataset: {feedbackStatus: status}, hidden: false}));
let emptyHidden = true;
const filter = {value: 'all'};
const get = id => ({'fb-admin-status-filter': filter, 'fb-admin-list': {querySelectorAll: () => rows},
    'fb-admin-empty': {classList: {toggle: (name, hidden) => {emptyHidden = hidden;}}}})[id];
''' + source('09', '            function filterAdminFeedback', '            async function loadFeedback') + '''
filter.onchange(); assert.equal(rows.filter(r => !r.hidden).length, 6);
filter.value = 'unresolved'; filter.onchange();
assert.deepEqual(rows.filter(r => !r.hidden).map(r => r.dataset.feedbackStatus), statuses.slice(0, 3));
for (const status of statuses) {
    filter.value = status; filter.onchange();
    assert.deepEqual(rows.filter(r => !r.hidden).map(r => r.dataset.feedbackStatus), [status]);
}
filter.value = 'new'; rows[0].dataset.feedbackStatus = 'resolved'; filter.onchange();
assert.equal(emptyHidden, false); assert.ok(rows.every(r => r.hidden));
filter.value = 'all'; filter.onchange(); assert.equal(emptyHidden, true);
''')


def test_feedback_initial_skeleton_and_error_recovery():
    part15 = (PARTS / 'chat_core.part15_openbotadminmodal.js').read_text(encoding='utf-8')
    snippet = part15[part15.index('            let fbLoadSeq = 0;'):]
    run_js('''
const assert = require('node:assert/strict');
function makeClassList(initial = []) {
    const set = new Set(initial);
    return {
        add: (...c) => c.forEach(x => set.add(x)),
        remove: (...c) => c.forEach(x => set.delete(x)),
        toggle: (c, force) => {
            if (force === undefined) { if (set.has(c)) set.delete(c); else set.add(c); }
            else if (force) set.add(c); else set.delete(c);
        },
        contains: c => set.has(c),
    };
}
function makeEl(classes = []) {
    return {
        _html: '',
        get innerHTML() { return this._html; },
        set innerHTML(v) { this._html = String(v); this.children = []; },
        textContent: '',
        disabled: false,
        attrs: {},
        children: [],
        dataset: {},
        classList: makeClassList(classes),
        setAttribute(k, v) { this.attrs[k] = String(v); },
        querySelector() { return null; },
        querySelectorAll() { return []; },
        appendChild(child) { this.children.push(child); },
    };
}
const document = {
    createElement(tag) { return Object.assign(makeEl(), {tagName: tag}); },
};
const nodes = {
    'fb-list': makeEl(),
    'fb-empty': makeEl(['hidden']),
    'fb-summarize-btn': makeEl(),
    'fb-mine-controls': makeEl(),
    'fb-admin-panel': makeEl(['hidden']),
    'fb-admin-list': makeEl(),
    'fb-admin-empty': makeEl(['hidden']),
    'fb-admin-summarize-btn': makeEl(),
};
const get = id => nodes[id] || null;
let fbReplyPickers = [];
let fbLoadedItems = [];
let fbLoadedIsAdmin = false;
const escapeHtml = s => String(s || '');
const feedbackRepliesHtml = () => '';
const feedbackReplyFormHtml = () => '';
const bindFeedbackReply = () => {};
const deleteFeedback = () => {};
const filterUserFeedback = () => {};
const filterAdminFeedback = () => {};
const origConsoleError = console.error;
console.error = () => {};

let resolveFetch = null;
let shouldFail = false;
let isAdminResp = false;
const apiFetch = () => new Promise((resolve, reject) => {
    resolveFetch = () => {
        if (shouldFail) return reject(new Error('network error'));
        resolve({
            ok: true,
            json: async () => ({
                is_admin: isAdminResp,
                items: [{ public_id: 'abc123', title: 'Test', message: 'Body', status: 'new', created_at: '2026-12-01' }],
            }),
        });
    };
});
''' + snippet + '''
(async () => {
    // 1. Initial load shows shimmer skeleton immediately while request is in flight.
    const p1 = loadFeedback();
    assert.equal(nodes['fb-list'].attrs['aria-busy'], 'true');
    assert.ok(nodes['fb-list'].innerHTML.includes('fb-skeleton-item'));
    assert.ok(nodes['fb-list'].innerHTML.includes('fb-skeleton-shimmer'));
    assert.equal(nodes['fb-summarize-btn'].disabled, true);

    // 2. Failure clears skeleton and renders retry UI.
    shouldFail = true;
    resolveFetch();
    await p1;
    assert.equal(nodes['fb-list'].attrs['aria-busy'], 'false');
    assert.equal(nodes['fb-list'].children.length, 1);
    assert.equal(nodes['fb-list'].children[0].children[0].textContent, 'フィードバック一覧の読み込みに失敗しました。');
    assert.equal(nodes['fb-list'].children[0].children[1].textContent, '再読み込み');

    // 3. Retry shows skeleton again and populates list on success.
    shouldFail = false;
    const p2 = loadFeedback();
    assert.ok(nodes['fb-list'].innerHTML.includes('fb-skeleton-item'));
    resolveFetch();
    await p2;
    assert.equal(nodes['fb-list'].attrs['aria-busy'], 'false');
    assert.equal(nodes['fb-list'].children.length, 1);
    assert.equal(nodes['fb-list'].children[0].dataset.feedbackId, 'abc123');
    console.error = origConsoleError;
})().catch(e => { console.error = origConsoleError; console.error(e); process.exitCode = 1; });
''')


def test_feedback_skeleton_parity_across_web_and_android():
    root = Path(__file__).resolve().parents[1]
    tmpl = (root / 'templates/chat/overlay_settings.html').read_text(encoding='utf-8')
    assert 'id="fb-admin-panel" class="settings-card{% if not is_admin %} hidden{% endif %}"' in tmpl
    assert 'id="fb-mine-controls" class="mb-3 space-y-2{% if is_admin %} hidden{% endif %}"' in tmpl

    css = next((root / 'static/css').glob('chat.custom.v*.css')).read_text(encoding='utf-8')
    assert '.fb-skeleton-item' in css
    assert '.fb-skeleton-shimmer' in css
    assert 'skeleton-shimmer' in css

    chat_state = (root / 'android/app/src/main/java/com/minashin1120/aiplayground/ChatState.kt').read_text(encoding='utf-8')
    assert 'val feedbackLoading: Boolean = false' in chat_state
    assert 'val feedbackLoaded: Boolean = false' in chat_state
    assert 'val feedbackLoadFailed: Boolean = false' in chat_state

    tabs_other = (root / 'android/app/src/main/java/com/minashin1120/aiplayground/ui/SettingsTabsOther.kt').read_text(encoding='utf-8')
    assert 'private fun FeedbackSkeletonList(' in tabs_other
    assert 'showSkeleton -> FeedbackSkeletonList(admin = false)' in tabs_other
    assert 'showSkeleton -> FeedbackSkeletonList(admin = true)' in tabs_other
    assert 'private fun FeedbackLoadErrorBox(' in tabs_other

