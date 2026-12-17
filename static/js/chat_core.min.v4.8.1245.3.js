function updateSearchBox(e,t,n){return n!=="searching"&&n!=="done"||(t||(e.insertAdjacentHTML("after\
begin",SEARCH_COMPLETE_HTML),t=e.querySelector(".search-box")),t.classList.toggle("animate-pulse",n===
"searching"),t.innerHTML=n==="searching"?'<i class="fas fa-globe"></i> Searching web...':'<i class="\
fas fa-check-circle text-green-400"></i> Search complete'),t}r(updateSearchBox,"updateSearchBox");function renderMessage(e,t,n,i,a,o,l=null,c=!0,d=null,m=null,g=null,b=null,y=null,w=null,x=null,k=null,S=!0,C=null,E=null,F=null,H=null,J=null,O=null){
const j=t==="user",L=j?"bg-blue-600":"bg-gray-700",P=j?"justify-end":"justify-start";messageStore[e]=
n;const R=!j&&n?extractPythonExecutionsFromContent(n):{text:n||"",executions:[]},D=j?n:R.text;let q=m;
if(q==null){const ve=g!=null?Number(g):0,Ce=b!=null?Number(b):0;(g!=null||b!=null)&&(q=ve+Ce)}const I=costCacheUsage(
a);messageMeta[e]={tokens_in:g,tokens_out:b,tokens_total:q,tokens_content:w,tokens_thought:x,cache_read_tokens:I?
I.read:null,cache_write_tokens:I?I.write:null,cache_write_ttls:I?I.ttls:null,is_encrypted:y,role:t,model:o,
parent_id:C,quote_text:d,image_url:i,image_mask:H,skill_name:E,batch_job:F,thought_data:a,processing_time:J,
python_executions:j?[]:R.executions||[]};let G="";d&&(G=`<div class="mb-2 p-2 bg-black/20 rounded bo\
rder-l-4 border-blue-400 text-xs text-gray-300 italic truncate max-w-full"><i class="fas fa-quote-le\
ft mr-1 opacity-50"></i>${escapeHtml(d)}</div>`);const X=E?`<div class="skill-notice visible"><i cla\
ss="fas fa-wand-magic-sparkles"></i><span>Skill: <span class="font-bold">${escapeHtml(E)}</span></sp\
an></div>`:"";let U="";if(a&&!j){let ve="";try{const Ce=JSON.parse(a);ve=Ce.text||"",Ce.search_used===
!0&&(U=SEARCH_COMPLETE_HTML)}catch{ve=a}ve&&(U+=`<div class="thought-container"><div class="thought-\
header" onclick="toggleThinking(this)"><i class="fas fa-brain text-purple-400"></i> Thinking Process\
</div><div class="thought-content collapsed">${escapeHtml(ve)}</div></div>`)}let V="";const re=new Set;
if(!j){const ve=String(D||"").replace(/`{3,}[\s\S]*?`{3,}|~{3,}[\s\S]*?~{3,}|`[^`\n]*`/g,""),Ce=Array.
from(ve.matchAll(/!\[[^\]\n]*\]\(([^)\s]+)\)/g),$e=>$e[1]);Ce.push(...(R.executions||[]).flatMap($e=>$e.
images||[])),Ce.forEach($e=>{if(/^https?:\/\//i.test($e)&&!$e.startsWith(FILE_BASE_URL))try{if(new URL(
$e).origin!==window.location.origin)return}catch{return}const et=normalizeAttachmentPath($e);et&&re.
add(et)})}if(i)try{const ve=JSON.parse(i);if(ve.length){const Ce=[],$e=[],et=["mp3","wav","aac","ogg",
"flac","aiff","aif","m4a","opus","oga","weba"];if(ve.forEach(oe=>{let De=oe,tt="unknown";if(De&&typeof De==
"object"&&(tt=normalizeAttachmentSource(De.source),De=De.filepath||De.path||De.url||De.file||""),De=
normalizeAttachmentPath(De)||De,!De||!j&&re.has(De))return;setAttachmentSourceForPath(De,tt);const _t=De.
replace(/^\d+\//,""),qe=buildFileUrl(_t),ot=buildAttachmentPreviewUrl(_t),Re=De.split("/").pop(),yt=Re.
split(".").pop().toLowerCase();["jpg","jpeg","png","webp","gif"].includes(yt)?Ce.push(buildChatImageHtml(
ot,{viewerSrc:qe,alt:Re,title:Re,filename:Re})):et.includes(yt)?$e.push(`<audio controls src="${escapeHtml(
qe)}" class="w-full mt-2"></audio>`):Ce.push(`<div class="file-thumb bg-gray-800 border border-gray-\
600 rounded flex flex-col items-center justify-center cursor-pointer hover:bg-gray-700" onclick="win\
dow.open('${qe}')" title="${Re}"><i class="fas fa-file text-2xl text-gray-400 mb-1"></i><span class=\
"text-[9px] truncate w-20 text-center">${Re}</span></div>`)}),Ce.length>0){let oe="grid-multi";Ce.length===
1?oe="grid-1":Ce.length===2?oe="grid-2":Ce.length===3?oe="grid-3":Ce.length===4&&(oe="grid-4"),V=`<d\
iv class="image-grid ${oe}">${Ce.join("")}</div>`}$e.length>0&&(V+=`<div class="mt-1 space-y-1">${$e.
join("")}</div>`)}}catch{}let Q="";if(j&&H)try{const ve=normalizeAttachmentPath(H)||String(H),Ce=ve.
replace(/^\d+\//,""),$e=buildFileUrl(Ce),et=buildAttachmentPreviewUrl(Ce),oe=ve.split("/").pop();Q=`\
<div class="mt-2 max-w-xs rounded-lg border border-amber-300/40 bg-black/10 p-2"><div class="mb-1 te\
xt-[10px] font-semibold text-amber-100"><i class="fas fa-mask mr-1" aria-hidden="true"></i>\u30DE\u30B9\u30AF\u753B\u50CF\uFF08\u524A\u9664\u7BC4\
\u56F2\uFF09</div>${buildChatImageHtml(et,{viewerSrc:$e,alt:"Object Remover mask",title:"\u30DE\u30B9\u30AF\u753B\u50CF\uFF08\u524A\u9664\u7BC4\u56F2\uFF09",
filename:oe})}</div>`}catch{}const te=j?"":`<button class="ctrl-btn" onclick="regenerateMessage('${e}\
')"><i class="fas fa-rotate-right"></i></button>`,fe=`<div class="msg-controls-sticky"><div class="m\
sg-controls"><button class="ctrl-btn" onclick="window.copyMessage('${e}', this)"><i class="fas fa-co\
py"></i></button>${j?`<button class="ctrl-btn edit-btn" data-id="${e}"><i class="fas fa-pen"></i></b\
utton>`:""}${te}${/^\d+$/.test(String(e))?`<button class="ctrl-btn" title="\u65B0\u3057\u3044\u30C1\u30E3\u30C3\u30C8\u306B\u5206\u5C90" aria-label="\u65B0\
\u3057\u3044\u30C1\u30E3\u30C3\u30C8\u306B\u5206\u5C90" onclick="branchChatMessage('${e}', this)"><i\
 class="fas fa-code-branch"></i></button>`:""}<button class="ctrl-btn" onclick="deleteMessage('${e}'\
)"><i class="fas fa-trash"></i></button></div></div>`,ce=[];!j&&o&&ce.push(escapeHtml(o));const se=[];
if(g!=null&&se.push(`In ${g}`),b!=null){let ve=`Out ${b}`;x!=null&&Number(x)>0&&(ve+=` (Thought ${x}\
)`),se.push(ve)}if(se.length||m!=null){const ve=se.length?se.join(" / "):`${m} tokens`;ce.push(`<but\
ton class="underline decoration-dotted hover:text-white token-detail-btn" onclick="openTokenDetail('${e}\
')">${ve}</button>`)}if(!j&&(n||b!=null&&Number(b)>0||a)){const $e=typeof costPricing!="undefined"&&
costPricing?"\u8CBB\u7528\u4E88\u60F3: \u8A08\u7B97\u4E2D\u2026":`\u8CBB\u7528\u4E88\u60F3: ${typeof costPricingFailed!=
"undefined"&&costPricingFailed?"\u7B97\u51FA\u4E0D\u53EF":"\u6599\u91D1\u3092\u8AAD\u307F\u8FBC\u307F\u4E2D\u2026"}`;
ce.push(`<button class="underline decoration-dotted hover:text-white msg-cost-estimate-btn" data-msg\
-id="${escapeHtml(String(e))}" onclick="openTokenDetail('${e}')">${$e}</button>`)}if(y!=null){const ve=y?
"fa-lock":"fa-lock-open",Ce=isAdminUser?y?"\u6697\u53F7\u5316\u72B6\u614B\uFF08\u30BF\u30C3\u30D7\u3067\u5FA9\u53F7\u5316\uFF09":
"\u5E73\u6587\u72B6\u614B\uFF08\u30BF\u30C3\u30D7\u3067\u518D\u6697\u53F7\u5316\uFF09":y?"Encrypted":
"Plain",$e=isAdminUser?y?"text-amber-300/90 hover:text-amber-200":"text-cyan-300/90 hover:text-cyan-\
200":"text-slate-300/80 hover:text-white";ce.push(`<button class="${$e}" title="${Ce}" onclick="open\
EncryptionSettings('${e}')"><i class="fas ${ve}"></i></button>`)}if(!j&&R.executions&&R.executions.length){
const ve=R.executions.length,Ce=ve>1?`Python \xD7${ve}`:"Python";ce.push(`<button type="button" clas\
s="python-exec-btn" onclick="openPythonExecDetail('${e}')" title="Python\u5B9F\u884C\u7D50\u679C\u3092\u8868\u793A" aria-label="Python\u5B9F\
\u884C\u7D50\u679C\u3092\u8868\u793A"><i class="fas fa-terminal"></i><span>${Ce}</span></button>`)}const pe=ce.
length?`<div class="text-[10px] text-slate-300/90 mt-2 text-right font-mono message-footer-meta">${ce.
join(" \u2022 ")}</div>`:"",de=j?"":buildProcessingTimeHtml(e,J);let he;const _e=!j&&F?(()=>{const ve=String(
F.state||"").toUpperCase(),Ce=F.status_text||(ve==="JOB_STATE_SUCCEEDED"?"Batch\u51E6\u7406\u304C\u5B8C\u4E86\u3057\u307E\u3057\u305F":
ve==="JOB_STATE_FAILED"?"Batch\u51E6\u7406\u306B\u5931\u6557\u3057\u307E\u3057\u305F":"Batch API\u3067\u51E6\u7406\u4E2D\
\u3067\u3059");return`<div class="batch-status-card mb-3 rounded-lg border ${ve==="JOB_STATE_FAILED"||
ve==="JOB_STATE_CANCELLED"||ve==="JOB_STATE_EXPIRED"?"border-red-400/40 bg-red-950/30 text-red-100":
ve==="JOB_STATE_SUCCEEDED"?"border-emerald-400/40 bg-emerald-950/30 text-emerald-100":"border-violet\
-400/40 bg-violet-950/30 text-violet-100"} px-3 py-2 text-xs"><div class="font-semibold"><i class="f\
as fa-layer-group mr-1"></i>Batch</div><div class="mt-1 opacity-90">${escapeHtml(Ce)}</div></div>`})():
"";j?he=`<div class="prompt-collapsible" data-message-id="${escapeHtml(String(e))}"><div class="cont\
ent-area whitespace-pre-wrap font-sans text-sm break-words">${escapeHtml(n||"")}</div><button type="\
button" class="prompt-collapse-toggle hidden" aria-expanded="false" onclick="togglePromptBubbleColla\
pse(this)"><i class="fas fa-chevron-down" aria-hidden="true"></i><span>\u3059\u3079\u3066\u8868\u793A</span></button></div>`:
(he=_e+(D&&String(D).trim()?buildAiMarkdownHtml(D,{mathSteps:{messageId:e,state:O}}):F?'<div class="\
content-area prose prose-invert text-sm break-words text-gray-300">\u56DE\u7B54\u3092\u6E96\u5099\u3057\u3066\u3044\u307E\u3059\u2026</div>':
buildAiMarkdownHtml(D,{mathSteps:{messageId:e,state:O}})),he.includes("content-area")||(he=he.replace(
"prose ","content-area prose ")));let ke="";if(l){const ve=l.siblings[l.current-2],Ce=l.siblings[l.current];
ke=`
                    <div class="flex items-center gap-2 text-[10px] text-gray-400 mt-1 select-none">\

                        <button class="hover:text-white disabled:opacity-30" onclick="switchVersion(${ve}\
)" ${ve?"":"disabled"}><i class="fas fa-chevron-left"></i></button>
                        <span>${l.current} / ${l.total}</span>
                        <button class="hover:text-white disabled:opacity-30" onclick="switchVersion(${Ce}\
)" ${Ce?"":"disabled"}><i class="fas fa-chevron-right"></i></button>
                    </div>
                `}const We=c?"fade-in":"",Se=document.createElement("div");Se.className=`flex ${P} m\
b-4 ${We} relative message-group group`,Se.id=`msg-${e}`,Se.innerHTML=`<div class="message-bubble ${L}\
 text-white p-4 rounded-2xl shadow-md relative">${fe}${G}${X}${U}${he}${V}${Q}${ke}${pe}${de}</div>`;
const Ke=k||get("chat-container");if(Ke&&(Ke.appendChild(Se),j&&Se.isConnected&&syncPromptBubbleCollapse(
Se),S&&scrollToBottom(),!j)){const ve=Se.querySelector(".message-bubble");if(ve&&(ve.setAttribute("d\
ata-message-id",String(e)),O!=null))try{ve.setAttribute("data-math-steps-state",typeof O=="string"?O:
JSON.stringify(O))}catch{}Se.isConnected&&queueMessageDecorations(Se,D),attachGptImageDenoiseButtons(
Se,o),syncCodingTargetButtons(Se),syncCodingModeUi(codingModeEnabled,{persist:!1})}return Se}r(renderMessage,
"renderMessage");function attachGptImageDenoiseButtons(e,t){if(!e)return;e.querySelectorAll(".chat-i\
mage-frame").forEach(i=>{if(!i||i.dataset.denoiseBound==="1")return;const a=i.querySelector("img.cha\
t-image");if(!a)return;const o=a.dataset.viewerSrc||a.src||"",l=a.dataset.viewerFilename||a.title||o.
split("/").pop()||"image.png";if(!isDenoisableStaticImageUrl(o,l)||!isGptGeneratedImageContext(t,o,l))
return;i.dataset.denoiseBound="1";const c=document.createElement("span");c.className="chat-image-den\
oise-wrap",i.parentNode.insertBefore(c,i),c.appendChild(i);const d=document.createElement("span");d.
className="chat-image-denoise-bar";const m=document.createElement("button");m.type="button",m.className=
"chat-image-denoise-btn",m.setAttribute("data-progress-no-spinner","true"),m.title="\u7AEF\u672B\u5185\u3067\u4E8C\u6B21\u5143\u30A4\u30E9\u30B9\u30C8\u306E\u9B5A\u9C57\u30CE\u30A4\
\u30BA\u3092\u9664\u53BB",m.innerHTML='<i class="fas fa-wand-magic-sparkles" aria-hidden="true"></i>\
<span class="chat-image-denoise-label">\u30CE\u30A4\u30BA\u9664\u53BB</span>',m.addEventListener("cl\
ick",g=>{g.stopPropagation(),openAnimeDenoiseForMessageImage(a,a.dataset.viewerSrc||a.src,l)}),d.appendChild(
m),c.appendChild(d)})}r(attachGptImageDenoiseButtons,"attachGptImageDenoiseButtons");const PROMPT_COLLAPSE_THRESHOLD_PX=220,
promptBubbleCollapseOverrides=new Map;let promptCollapseResizeTimer=null;function resetPromptBubbleCollapseState(){
promptBubbleCollapseOverrides.clear()}r(resetPromptBubbleCollapseState,"resetPromptBubbleCollapseSta\
te");function updatePromptCollapseToggleUi(e,t){if(!e)return;e.classList.toggle("is-collapsed",t);const n=e.
querySelector(".prompt-collapse-toggle");if(!n)return;n.setAttribute("aria-expanded",t?"false":"true");
const i=n.querySelector("i");i&&(i.classList.toggle("fa-chevron-down",t),i.classList.toggle("fa-chev\
ron-up",!t));const a=n.querySelector("span");a&&(a.textContent=t?"\u3059\u3079\u3066\u8868\u793A":"\u6298\
\u308A\u305F\u305F\u3080")}r(updatePromptCollapseToggleUi,"updatePromptCollapseToggleUi");function syncPromptBubbleCollapse(e){
const t=e||get("chat-container");if(!t||typeof t.querySelectorAll!="function")return;(t.matches&&t.matches(
".prompt-collapsible")?[t]:Array.from(t.querySelectorAll(".prompt-collapsible"))).forEach(i=>{const a=i.
querySelector(".content-area"),o=i.querySelector(".prompt-collapse-toggle");if(!a||!o)return;const l=String(
i.getAttribute("data-message-id")||"");i.classList.contains("is-collapsed")&&i.classList.remove("is-\
collapsed");const m=(a.scrollHeight||0)>PROMPT_COLLAPSE_THRESHOLD_PX;if(i.classList.toggle("is-colla\
psible",m),o.classList.toggle("hidden",!m),!m){i.classList.remove("is-collapsed"),o.setAttribute("ar\
ia-expanded","true");return}const g=l&&promptBubbleCollapseOverrides.has(l)?promptBubbleCollapseOverrides.
get(l):null;updatePromptCollapseToggleUi(i,g!==null?g:!0)})}r(syncPromptBubbleCollapse,"syncPromptBu\
bbleCollapse");function togglePromptBubbleCollapse(e){var a;const t=e&&typeof e.closest=="function"?
e.closest(".prompt-collapsible"):null;if(!t)return;const n=String(t.getAttribute("data-message-id")||
""),i=!t.classList.contains("is-collapsed");n&&promptBubbleCollapseOverrides.set(n,i),updatePromptCollapseToggleUi(
t,i);try{(a=window.ActivityLog)==null||a.log("ui.interaction",{ui_element:"prompt_bubble_collapse",collapsed:i})}catch{}}
r(togglePromptBubbleCollapse,"togglePromptBubbleCollapse"),window.togglePromptBubbleCollapse=togglePromptBubbleCollapse,
typeof window!="undefined"&&typeof window.addEventListener=="function"&&window.addEventListener("res\
ize",()=>{promptCollapseResizeTimer&&clearTimeout(promptCollapseResizeTimer),promptCollapseResizeTimer=
setTimeout(()=>{syncPromptBubbleCollapse(get("chat-container"))},150)});const PROCESSING_PHASE_LABELS={
send:"\u9001\u4FE1\u301C\u53D7\u4ED8",queue:"\u5F85\u3061\u884C\u5217",provider:"\u521D\u56DE\u5FDC\u7B54\u307E\u3067",
generation:"\u751F\u6210",receive:"\u53D7\u4FE1\u30FB\u8868\u793A"};function formatProcessingDuration(e){
const t=Number(e);if(!Number.isFinite(t)||t<0)return"-";if(t<6e4)return`${(t/1e3).toFixed(2)}\u79D2`;
const n=t/1e3,i=Math.floor(n/60);return`${i}\u5206${(n-i*60).toFixed(1)}\u79D2`}r(formatProcessingDuration,
"formatProcessingDuration");function buildProcessingTimeHtml(e,t){if(!t||t.total_ms===null||t.total_ms===
void 0)return"";const n=formatProcessingDuration(t.total_ms);return`<div class="mt-1 text-right font\
-mono text-[10px] text-slate-400/80 processing-time-row"><button type="button" class="underline deco\
ration-dotted hover:text-white processing-time-btn" onclick="openProcessingTimeDetail('${e}')" title\
="\u56DE\u7B54\u51E6\u7406\u6642\u9593\u306E\u5185\u8A33" aria-label="\u56DE\u7B54\u51E6\u7406\u6642\u9593\u306E\u5185\u8A33">\u51E6\u7406\u6642\u9593 ${escapeHtml(
n)}</button></div>`}r(buildProcessingTimeHtml,"buildProcessingTimeHtml");function openProcessingTimeDetail(e){
const t=messageMeta[e],n=t&&t.processing_time;if(!n||n.total_ms===null||n.total_ms===void 0||!get("p\
rocessing-time-modal"))return;get("processing-time-total").textContent=formatProcessingDuration(n.total_ms);
const a=get("processing-time-first-row");if(a){const d=n.first_response_ms!==null&&n.first_response_ms!==
void 0;a.classList.toggle("hidden",!d),d&&get("processing-time-first")&&(get("processing-time-first").
textContent=formatProcessingDuration(n.first_response_ms))}const o=get("processing-time-phases");if(o){
o.replaceChildren();const d=Array.isArray(n.phases)?n.phases:[];for(const m of d){if(!m||m.ms===null||
m.ms===void 0)continue;const g=PROCESSING_PHASE_LABELS[m.key]||m.key,b=document.createElement("div");
b.className="flex justify-between gap-4";const y=document.createElement("span");y.textContent=g;const w=document.
createElement("span");w.className="font-mono",w.textContent=formatProcessingDuration(m.ms),b.appendChild(
y),b.appendChild(w),o.appendChild(b)}o.classList.toggle("hidden",o.childElementCount===0)}const l=get(
"processing-time-note");l&&(n.source==="client"?l.textContent="\u56DE\u7B54\u5B8C\u4E86\u6642\u306B\u7AEF\u672B\u3067\u8A18\u9332\u3057\u305F\u6642\u9593\u3067\u3059\u3002\u8A73\u7D30\u306A\u5185\u8A33\u306F\u5C65\u6B74\u306E\u518D\u8AAD\u307F\u8FBC\u307F\u5F8C\u306B\u8868\u793A\u3055\
\u308C\u307E\u3059\u3002":n.phases&&n.phases.length?l.textContent="\u8A18\u9332\u3067\u304D\u305F\u51E6\u7406\u533A\u9593\u306E\u5185\u8A33\u3067\u3059\u3002":
l.textContent="\u3053\u306E\u56DE\u7B54\u3067\u306F\u5408\u8A08\u6642\u9593\u3060\u3051\u3092\u8A18\u9332\u3057\u3066\u3044\u307E\u3059\u3002");
const c=get("processing-time-title");c&&(c.textContent=t&&t.model?`${t.model} (${t.role||"assistant"}\
)`:"\u56DE\u7B54\u51E6\u7406\u6642\u9593"),showModal("processing-time-modal")}r(openProcessingTimeDetail,
"openProcessingTimeDetail");function closeProcessingTimeDetail(){hideModal("processing-time-modal")}
r(closeProcessingTimeDetail,"closeProcessingTimeDetail");function showTokenDetailModal(e=null,t=!1){
if(location.pathname!=="/token-details"){const n={modal:"token-details"};t&&(n.promptEstimate=!0),e!==
null&&(n.messageId=e),history.pushState(n,"","/token-details")}showModal("token-detail-modal")}r(showTokenDetailModal,
"showTokenDetailModal");function openTokenDetail(e){const t=messageMeta[e];if(!t||!get("token-detail\
-modal"))return;get("token-detail-usage").classList.remove("hidden"),get("token-detail-estimate").classList.
add("hidden"),cancelPromptTokenDetail();const i=t.tokens_total!==null&&t.tokens_total!==void 0?t.tokens_total:
"-",a=t.tokens_in!==null&&t.tokens_in!==void 0?t.tokens_in:"-",o=t.tokens_out!==null&&t.tokens_out!==
void 0?t.tokens_out:"-",l=t.tokens_content!==null&&t.tokens_content!==void 0?t.tokens_content:"-",c=t.
tokens_thought!==null&&t.tokens_thought!==void 0?t.tokens_thought:"-",d=t.is_encrypted===null||t.is_encrypted===
void 0?"-":t.is_encrypted?"Encrypted":"Plain",m=t.cache_read_tokens!==null&&t.cache_read_tokens!==void 0?
t.cache_read_tokens:null,g=t.cache_write_tokens!==null&&t.cache_write_tokens!==void 0?t.cache_write_tokens:
null,b=m!==null||g!==null;get("token-detail-total").innerText=i,get("token-detail-in").innerText=a,get(
"token-detail-out").innerText=o,get("token-detail-content").innerText=l,get("token-detail-thought").
innerText=c,get("token-detail-encrypted").innerText=d;const y=get("token-detail-cache-read-row"),w=get(
"token-detail-cache-write-row"),x=get("token-detail-cache-write-ttl");if(y&&y.classList.toggle("hidd\
en",!b),w&&w.classList.toggle("hidden",!b),get("token-detail-cache-read")&&(get("token-detail-cache-\
read").innerText=m===null?"-":m),get("token-detail-cache-write")&&(get("token-detail-cache-write").innerText=
g===null?"-":g),x){const C=["5m","1h","30m","12h"].map(E=>{var H;const F=Number(((H=t.cache_write_ttls)==
null?void 0:H[E])||0);return F>0?`${E}: ${F}`:""}).filter(Boolean);x.textContent=C.length?`TTL ${C.join(
" \xB7 ")}`:"",x.classList.toggle("hidden",!b||!C.length)}const k=get("token-detail-cost");if(k){k.replaceChildren();
const C=t.cost_estimate||(t.role==="assistant"&&costPricing&&typeof estimateConversationCost=="funct\
ion"?estimateConversationCost([{id:e,role:t.role,model:t.model,thought_data:t.thought_data,tokens_in:t.
tokens_in,tokens_out:t.tokens_out,tokens_thought:t.tokens_thought,tokens_content:t.tokens_content,parent_id:t.
parent_id,image_url:t.image_url,batch_job:t.batch_job}],costPricing,costBarPath):null),E=t.role==="t\
otal"&&C||t.role==="assistant"&&C;if(k.classList.toggle("hidden",!E),E){const F=document.createElement(
"p");F.textContent=costEstimateLabel(C);const H=document.createElement("p");H.id="token-detail-cost-\
jpy",k.append(F,H),fillCostEstimateJpy(H,C);const J=Array.isArray(C==null?void 0:C.items)?C.items:[];
if(J.length){const O=document.createElement("details");O.className="pt-2 border-t border-gray-700";const j=document.
createElement("summary");j.className="cursor-pointer",j.textContent=`\u30EA\u30AF\u30A8\u30B9\u30C8\u5185\u8A33\uFF08${J.
length}\u4EF6\uFF09`,O.appendChild(j),appendCostItemList(O,J),k.appendChild(O)}for(const O of[`\u96C6\u8A08\u3057\u305FA\
PI\u547C\u3073\u51FA\u3057: ${(C==null?void 0:C.requests)||0}\u56DE`,COST_ESTIMATE_NOTE,`\u516C\u5F0F\u6599\u91D1\u78BA\u8A8D\u65E5: ${(costPricing==
null?void 0:costPricing.checked_at)||"\u53D6\u5F97\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F"}`]){
const j=document.createElement("p");j.textContent=O,k.appendChild(j)}for(const[O,j]of Object.entries(
(costPricing==null?void 0:costPricing.sources)||{})){const L=document.createElement("a");L.href=j,L.
textContent=`${O} \u516C\u5F0F\u6599\u91D1 `,L.target="_blank",L.rel="noopener noreferrer",L.className=
"underline",k.appendChild(L)}}}const S=t.model?`${t.model} (${t.role})`:`${t.role}`;get("token-detai\
l-title").innerText=S,showTokenDetailModal(e)}r(openTokenDetail,"openTokenDetail");function closeTokenDetail(e=!1){
cancelPromptTokenDetail(),get("token-detail-modal")&&(hideModal("token-detail-modal"),!e&&location.pathname===
"/token-details"&&history.back())}r(closeTokenDetail,"closeTokenDetail");function openEncryptionSettings(e){
const t=messageMeta[e];t&&openEncryptionModal(t.is_encrypted)}r(openEncryptionSettings,"openEncrypti\
onSettings");function openEncryptionModal(e){if(!get("encryption-status-modal"))return;const n=get("\
encryption-status-title"),i=get("encryption-status-body"),a=get("encryption-status-admin-actions"),o=get(
"encryption-status-admin-toggle"),l=!!e;l?(n&&(n.innerText="\u6697\u53F7\u5316\u3055\u308C\u3066\u3044\u307E\u3059"),
i&&(i.innerText=isAdminUser?"\u3053\u306E\u30E1\u30C3\u30BB\u30FC\u30B8\u306F\u4FDD\u5B58\u6642\u306B\u6697\u53F7\u5316\u3055\u308C\u3066\u3044\u307E\u3059\u3002\u7BA1\u7406\u8005\u306F\u4E0B\u306E\u30DC\u30BF\u30F3\u3067\u3053\u306E\u30C1\u30E3\u30C3\u30C8\u5168\u4F53\u3092\u5FA9\u53F7\u5316\u3067\u304D\u307E\u3059\u3002":
"\u3053\u306E\u30E1\u30C3\u30BB\u30FC\u30B8\u306F\u4FDD\u5B58\u6642\u306B\u6697\u53F7\u5316\u3055\u308C\u3066\u3044\u307E\u3059\u3002")):
(n&&(n.innerText="\u6697\u53F7\u5316\u3055\u308C\u3066\u3044\u307E\u305B\u3093"),i&&(i.innerText=isAdminUser?
"\u3053\u306E\u30E1\u30C3\u30BB\u30FC\u30B8\u306F\u6697\u53F7\u5316\u3055\u308C\u3066\u3044\u307E\u305B\u3093\u3002\u7BA1\u7406\u8005\u306F\u4E0B\u306E\u30DC\u30BF\u30F3\u3067\u3053\u306E\u30C1\u30E3\u30C3\u30C8\u5168\u4F53\u3092\u518D\u6697\u53F7\u5316\u3067\u304D\u307E\u3059\u3002":
"\u3053\u306E\u30E1\u30C3\u30BB\u30FC\u30B8\u306F\u6697\u53F7\u5316\u3055\u308C\u3066\u3044\u307E\u305B\u3093\u3002")),
a&&o&&(!!(isAdminUser&&currentThreadId)?(a.classList.remove("hidden"),o.dataset.enable=l?"0":"1",o.disabled=
!1,o.textContent=l?"\u3053\u306E\u30C1\u30E3\u30C3\u30C8\u3092\u5FA9\u53F7\u5316":"\u3053\u306E\u30C1\u30E3\u30C3\u30C8\u3092\u518D\u6697\u53F7\u5316",
o.className=l?"w-full px-3 py-2 text-xs font-bold rounded text-white bg-amber-600 hover:bg-amber-500\
 btn-hover":"w-full px-3 py-2 text-xs font-bold rounded text-white bg-cyan-700 hover:bg-cyan-600 btn\
-hover"):a.classList.add("hidden")),showEncryptionStatusModal()}r(openEncryptionModal,"openEncryptio\
nModal");function showEncryptionStatusModal(){location.pathname!=="/encryption-status"&&history.pushState(
{modal:"encryption-status"},"","/encryption-status"),showModal("encryption-status-modal")}r(showEncryptionStatusModal,
"showEncryptionStatusModal");async function toggleThreadEncryptionFromModal(){const e=get("encryptio\
n-status-admin-toggle");if(!e||!isAdminUser||!currentThreadId||e.disabled)return;const t=e.getAttribute(
"data-enable")==="1";if(!confirm(`\u3053\u306E\u30C1\u30E3\u30C3\u30C8\u3092${t?"\u518D\u6697\u53F7\u5316":
"\u5FA9\u53F7\u5316"}\u3057\u307E\u3059\u304B\uFF1F`))return;e.disabled=!0;const i=e.textContent;e.textContent=
"\u51E6\u7406\u4E2D...";try{if(typeof window.__setAdminThreadEncryption!="function"){showToast("\u6697\u53F7\u5316\u64CD\
\u4F5C\u3092\u5229\u7528\u3067\u304D\u307E\u305B\u3093","error",!0);return}await window.__setAdminThreadEncryption(
currentThreadId,t,{confirmPrompt:!1,reloadCurrent:!0})&&closeEncryptionModal()}finally{e.disabled=!1,
e.textContent=i}}r(toggleThreadEncryptionFromModal,"toggleThreadEncryptionFromModal");function closeEncryptionModal(e=!1){
hideModal("encryption-status-modal"),!e&&location.pathname==="/encryption-status"&&history.back()}r(
closeEncryptionModal,"closeEncryptionModal");function goToEncryptionSettings(){hideModal("encryption\
-status-modal"),location.pathname==="/encryption-status"&&history.replaceState({modal:"settings",from:"\
/encryption-status"},"","/settings"),typeof openSettingsModal=="function"&&(openSettingsModal(),switchTab(
"security"),setTimeout(()=>{const e=isAdminUser&&get("admin-enc-card")||get("e2ee-card");e&&e.scrollIntoView(
{behavior:"smooth",block:"center"})},150))}r(goToEncryptionSettings,"goToEncryptionSettings");function openTemporaryChatSettings(){
typeof openSettingsModal=="function"&&(openSettingsModal(),switchTab("general"),setTimeout(()=>{const e=get(
"temp-chat-settings-card");e&&(e.scrollIntoView({behavior:"smooth",block:"center"}),e.classList.add(
"ring-1","ring-amber-400/70"),setTimeout(()=>e.classList.remove("ring-1","ring-amber-400/70"),1400))},
150))}r(openTemporaryChatSettings,"openTemporaryChatSettings");const isGeminiLocalPythonMode=r((e,t,n,i)=>{
const a=(e||"").toLowerCase();return!a.includes("gemini")||a.includes("image")||a.includes("nano")||
a.includes("tts")||a.includes("native-audio")?!1:!!i&&(t||n)},"isGeminiLocalPythonMode"),confirmGeminiLocalPythonSwitch=r(
async()=>{if(!isGeminiLocalPyDialogEnabled())return!0;const e=get("gemini-local-python-modal");if(!e)
return!0;const t=get("gemini-local-python-dont-show"),n=get("gemini-local-python-continue"),i=get("g\
emini-local-python-cancel"),a=get("gemini-local-python-close");return t&&(t.checked=!1),showModal("g\
emini-local-python-modal"),await new Promise(o=>{let l=!1;function c(){n&&n.removeEventListener("cli\
ck",m),i&&i.removeEventListener("click",g),a&&a.removeEventListener("click",g),e.removeEventListener(
"click",b,!0)}r(c,"cleanup");function d(y){if(l)return;l=!0,t&&t.checked&&(setGeminiLocalPyDialogEnabled(
!1),syncGeminiLocalPyDialogSetting()),c(),hideModal("gemini-local-python-modal"),o(y)}r(d,"finalize");
function m(){d(!0)}r(m,"onOk");function g(){d(!1)}r(g,"onCancel");function b(y){y.target===e&&(y.preventDefault(),
y.stopImmediatePropagation(),g())}r(b,"onOverlay"),n&&n.addEventListener("click",m),i&&i.addEventListener(
"click",g),a&&a.addEventListener("click",g),e.addEventListener("click",b,!0)})},"confirmGeminiLocalP\
ythonSwitch");function renderPendingMessage(e=null,t=!0,n=!0,i=null,a=null){const o=t?"fade-in":"",l=i?
` id="${i}"`:"",c=buildPendingSkeletonHtml(a,"\u56DE\u7B54\u3092\u751F\u6210\u4E2D..."),d=`<div clas\
s="flex justify-start mb-4 ai-pending-row ${o}"><div${l} class="message-bubble ai-pending-bubble bg-\
gray-700 text-white p-4 rounded-2xl rounded-tl-none shadow-md relative">${c}</div></div>`,m=e||get("\
chat-container");if(m){if(typeof m.insertAdjacentHTML=="function")m.insertAdjacentHTML("beforeend",d);else{
const g=document.createElement("div");g.innerHTML=d;const b=g.firstElementChild;b&&m.appendChild(b)}
n&&scrollToBottom()}}r(renderPendingMessage,"renderPendingMessage");function beginPendingToStreamTransition(e){
if(!e||e.getAttribute("data-stream-transition")==="1")return;const t=e.querySelector(".content-area");
t&&(t.classList.remove("pending-shimmer","skeleton-pending"),t.removeAttribute("data-skeleton-kind")),
e.setAttribute("data-stream-transition","1"),e.classList.remove("ai-pending-bubble"),e.classList.add(
"ai-stream-transition"),t&&(t.classList.add("ai-stream-content-transition"),setTimeout(()=>{t&&t.classList.
remove("ai-stream-content-transition")},300)),setTimeout(()=>{e&&e.classList.remove("ai-stream-trans\
ition")},320)}r(beginPendingToStreamTransition,"beginPendingToStreamTransition");function normalizeJobIdForUi(e){
return e==null||e===""?null:String(e)}r(normalizeJobIdForUi,"normalizeJobIdForUi");function getActiveStreamingBubbleElement(){
return activeStreamingBubbleId?get(activeStreamingBubbleId):null}r(getActiveStreamingBubbleElement,"\
getActiveStreamingBubbleElement");function captureStoppedPartialBubbleSnapshot(e){if(!e)return null;
const t=Array.from(e.querySelectorAll(".prose")).some(c=>String(c.textContent||"").trim()),n=!!e.querySelector(
".python-box"),i=Array.from(e.querySelectorAll(".thought-content")).some(c=>!!String(c.textContent||
"").trim()&&c.getAttribute("data-placeholder")!=="1");if(!t&&!n&&!i)return null;const a=e.parentElement;
if(!a)return null;const o=a.cloneNode(!0);o.setAttribute("data-local-stopped-partial","1"),o.classList.
remove("fade-in");const l=o.querySelector(".message-bubble");if(l&&(l.classList.remove("ai-pending-b\
ubble","ai-stream-transition"),l.removeAttribute("data-stream-transition"),l.removeAttribute("id"),!o.
querySelector('[data-stopped-partial-note="1"]'))){const c=document.createElement("div");c.setAttribute(
"data-stopped-partial-note","1"),c.className="text-[10px] text-amber-200/90 mt-2 text-right",c.textContent=
"\u505C\u6B62\u6E08\u307F\uFF08\u9014\u4E2D\u307E\u3067\uFF09",l.appendChild(c)}return{html:o.outerHTML,
threadId:currentThreadId!=null&&currentThreadId!==""?String(currentThreadId):null}}r(captureStoppedPartialBubbleSnapshot,
"captureStoppedPartialBubbleSnapshot");function appendStoppedPartialBubbleSnapshot(e,t=null){if(!e||
!e.html)return!1;const n=currentThreadId!=null&&currentThreadId!==""?String(currentThreadId):null,i=t!=
null&&t!==""?String(t):e.threadId?String(e.threadId):null;if(i&&n&&i!==n)return!1;const a=get("chat-\
container");return a?(a.querySelectorAll('[data-local-stopped-partial="1"]').forEach(o=>o.remove()),
a.insertAdjacentHTML("beforeend",e.html),scrollToBottom(),!0):!1}r(appendStoppedPartialBubbleSnapshot,
"appendStoppedPartialBubbleSnapshot");function suppressPendingJob(e){const t=normalizeJobIdForUi(e);
t&&suppressedPendingJobIds.add(t)}r(suppressPendingJob,"suppressPendingJob");function isPendingJobSuppressed(e){
const t=normalizeJobIdForUi(e);return!!(t&&suppressedPendingJobIds.has(t))}r(isPendingJobSuppressed,
"isPendingJobSuppressed");function isManualStopAbortForThread(e=null){if(!manualStopContext)return!1;
const t=manualStopContext.threadId?String(manualStopContext.threadId):null,n=e!=null&&e!==""?String(
e):null,i=currentThreadId!=null&&currentThreadId!==""?String(currentThreadId):null;return!(t&&n&&t!==
n||t&&i&&t!==i)}r(isManualStopAbortForThread,"isManualStopAbortForThread");async function syncThreadAfterAbortedStream(e=null,t={}){
var c,d;const n=Math.max(0,Number((c=t.retries)!=null?c:1)||0),i=Math.max(0,Number((d=t.retryDelayMs)!=
null?d:180)||0),a=!!t.notifyOnFailure,o=e!=null&&e!==""?String(e):null,l=currentThreadId!=null&&currentThreadId!==
""?String(currentThreadId):null;if(!l||o&&l!==o)return!1;for(let m=0;m<=n;m++)try{return currentThreadId!=
null&&currentThreadId!==""&&String(currentThreadId)!==l?!1:(await loadMessages(l,{preserveDraft:!0,silent:!0}),
!0)}catch{m<n&&i>0&&await new Promise(b=>setTimeout(b,i))}return a&&(currentThreadId!=null&&currentThreadId!==
""?String(currentThreadId):null)===l&&showToast("\u505C\u6B62\u5F8C\u306E\u5C65\u6B74\u540C\u671F\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002\u753B\u9762\u3092\u518D\u8AAD\u307F\u8FBC\u307F\u3059\u308B\u3068\u78BA\u5B9F\u3067\u3059\u3002",
"warning",!0),!1}r(syncThreadAfterAbortedStream,"syncThreadAfterAbortedStream");function vibrateHelper(e){
try{typeof navigator!="undefined"&&navigator.vibrate&&navigator.vibrate(e)}catch(t){console.warn("Vi\
bration failed:",t)}}r(vibrateHelper,"vibrateHelper");function visibleSlashCommands(e=""){const t=String(
e||"").toLowerCase();return SLASH_COMMANDS.filter(n=>n.kind==="minimal"&&!minimalPromptMode?!1:n.label.
toLowerCase().includes(t)||n.description.toLowerCase().includes(t))}r(visibleSlashCommands,"visibleS\
lashCommands");function slashCommandSuggestionFilter(e,t){if(String(e||"").toLowerCase()!=="thinking")
return e;const i=String(t||"").trimStart().match(/^\/thinking(\s+.*)$/i);return i?`thinking${i[1]}`.
toLowerCase():e}r(slashCommandSuggestionFilter,"slashCommandSuggestionFilter");function parseSlashToggleArgument(e){
const t=String(e||"").trim().toLowerCase();if(!t||t==="toggle"||t==="\u5207\u66FF"||t==="\u5207\u308A\u66FF\u3048")
return null;if(["on","true","1","\u30AA\u30F3","\u6709\u52B9"].includes(t))return!0;if(["off","false",
"0","\u30AA\u30D5","\u7121\u52B9"].includes(t))return!1}r(parseSlashToggleArgument,"parseSlashToggle\
Argument");function executeMinimalSlashCommand(e,t=""){const n=MINIMAL_SLASH_COMMANDS.find(o=>o.id===
e);if(!n||!minimalPromptMode)return!1;if(n.action==="options")return openMinimalOptions(),!0;const i=MINIMAL_POPUP_ITEMS.
find(o=>o.key===n.itemKey);if(!i||!minimalOptionVisible(i))return showToast(`/${e} \u306F\u73FE\u5728\u306E\u30E2\u30C7\u30EB\u3067\u306F\u5229\u7528\u3067\u304D\u307E\u305B\u3093`,
"warning"),!0;if(minimalOptionDisabled(i)&&i.special!=="thinking")return showToast(`/${e} \u306F\u73FE\u5728\u5909\u66F4\u3067\u304D\u307E\u305B\u3093`,
"warning"),!0;const a=String(n.presetArgument||t||"").trim();if(i.selectId){if(!a)return showToast(`\
\u4F7F\u3044\u65B9: ${n.label} default / none`,"info"),!1;const o=get(i.selectId),l=a.toLowerCase(),
c=o?Array.from(o.options).find(d=>d.value.toLowerCase()===l||d.textContent.trim().toLowerCase()===l):
null;return!o||!c?(showToast(`${n.label}: \u6307\u5B9A\u5024\u300C${a}\u300D\u306F\u5229\u7528\u3067\u304D\u307E\u305B\u3093`,
"warning"),!1):(o.value=c.value,o.dispatchEvent(new Event("change",{bubbles:!0})),refreshMinimalOptionItems(),
showToast(`${i.label}: ${c.textContent.trim()}`,"success"),!0)}if(i.special==="thinking"&&a){const o=a.
toLowerCase(),l=activeThinkingSelect(),c=!!(l&&l.id==="reasoning-effort"),d=c?{off:"none",none:"none",
min:"low",minimal:"low",low:"low",mid:"medium",medium:"medium",high:"high",xhigh:"xhigh",max:"max"}:
{min:"minimal",minimal:"minimal",low:"low",mid:"medium",medium:"medium",high:"high"},m=parseSlashToggleArgument(
a),g=get(i.checkboxId);if(Object.prototype.hasOwnProperty.call(d,o)){const b=d[o],y=l?Array.from(l.options).
find(w=>w.value===b&&!w.disabled&&!w.classList.contains("hidden")):null;if(l&&!y)return showToast(`T\
hinking: \u300C${o}\u300D\u306F\u3053\u306E\u30E2\u30C7\u30EB\u3067\u306F\u5229\u7528\u3067\u304D\u307E\u305B\u3093`,
"warning"),!1;if(b==="none"){if(g&&g.disabled)return showToast("Thinking: \u3053\u306E\u30E2\u30C7\u30EB\u3067\u306FOFF\u306B\u3067\u304D\u307E\u305B\u3093",
"warning"),!1;g&&g.checked?(g.checked=!1,g.dispatchEvent(new Event("change",{bubbles:!0}))):l&&(l.value=
"none",l.dispatchEvent(new Event("change",{bubbles:!0})))}else g&&!g.checked&&!g.disabled&&(g.checked=
!0,g.dispatchEvent(new Event("change",{bubbles:!0}))),l&&(l.value=b,l.dispatchEvent(new Event("chang\
e",{bubbles:!0})));return refreshMinimalOptionItems(),showToast(`Thinking: ${o}`,"success"),!0}if(m===
void 0)return showToast(c?"\u4F7F\u3044\u65B9: /thinking on / off / min / low / mid / high / xhigh / max":
"\u4F7F\u3044\u65B9: /thinking on / off / min / low / mid / high","info"),!1}if(i.checkboxId&&a){const o=parseSlashToggleArgument(
a);if(o===void 0)return showToast(`\u4F7F\u3044\u65B9: ${n.label} on / off`,"info"),!1;const l=get(i.
checkboxId);if(o!==null&&l&&l.checked===o)return showToast(`${i.label}: ${o?"ON":"OFF"}`,"info"),!0}
return handleMinimalOptionClick(i),!0}r(executeMinimalSlashCommand,"executeMinimalSlashCommand");function extractSlashCommandToken(e){
const t=String(e||"").trimStart();if(!t.startsWith("/"))return null;const n=t.substring(1).split(/\s+/)[0]||
"",i=n.match(/^[a-z][\w-]*/i);return i?i[0]:n}r(extractSlashCommandToken,"extractSlashCommandToken");
function hideSlashCommandSuggestions(){const e=get("slash-command-suggestions");e&&e.classList.add("\
hidden"),slashSuggestionsVisible=!1,slashSelectedIndex=0}r(hideSlashCommandSuggestions,"hideSlashCom\
mandSuggestions");function showPendingSlashCommandIndicator(e){const t=get("slash-command-indicator"),
n=get("slash-command-name");if(!t||!n)return;const i=SLASH_COMMANDS.find(o=>o.id===e);n.textContent=
i?i.label:`/${e}`,t.classList.remove("hidden"),t.classList.add("flex");const a=get("prompt-input");a&&
i&&(a.dataset.originalPlaceholder=a.placeholder,a.placeholder=i.argumentHint||"\u8A2D\u5B9A\u5909\u66F4\u306E\u6307\u793A\u3092\u5165\u529B\uFF08\u4F8B: \u30C7\u30D5\u30A9\u30EB\u30C8\u30E2\u30C7\
\u30EB\u3092gemini-2.5-flash\u306B\u5909\u66F4\uFF09...")}r(showPendingSlashCommandIndicator,"showPe\
ndingSlashCommandIndicator");function hidePendingSlashCommandIndicator(){const e=get("slash-command-\
indicator");e&&(e.classList.remove("flex"),e.classList.add("hidden"));const t=get("prompt-input");t&&
t.dataset.originalPlaceholder&&(t.placeholder=t.dataset.originalPlaceholder,delete t.dataset.originalPlaceholder);
const n=pendingSlashCommand==="settings";pendingSlashCommand=null,n&&clearAiSettingsConversation()}r(
hidePendingSlashCommandIndicator,"hidePendingSlashCommandIndicator");function showSlashCommandSuggestions(e=""){
const t=get("slash-command-suggestions"),n=get("slash-command-list"),i=get("input-row");if(!t||!n||!i)
return;const a=visibleSlashCommands(e);if(a.length===0){hideSlashCommandSuggestions();return}slashSelectedIndex=
Math.min(slashSelectedIndex,a.length-1),n.innerHTML="",a.forEach((y,w)=>{const x=document.createElement(
"div");x.className=`px-3 py-2 flex items-center gap-3 cursor-pointer text-sm hover:bg-gray-700 ${w===
slashSelectedIndex?"bg-gray-700":""}`,x.innerHTML=`
                    <i class="fas ${y.icon||"fa-terminal"} w-4 text-blue-400"></i>
                    <div class="flex-1 min-w-0">
                        <div class="font-mono text-blue-300">${y.label}</div>
                        <div class="text-[11px] text-gray-400 truncate">${y.description}</div>
                    </div>
                `;let k=!1;x.addEventListener("pointerdown",S=>{typeof S.button=="number"&&S.button!==
0||(S.preventDefault(),k=!0,selectSlashCommand(y.id))}),x.addEventListener("click",S=>{S.preventDefault(),
k||selectSlashCommand(y.id)}),x.onmouseenter=()=>{slashSelectedIndex=w,showSlashCommandSuggestions(e)},
n.appendChild(x)});const o=i.getBoundingClientRect(),l=window.innerHeight,c=l-o.bottom,d=o.top,m=260,
g=8;if(t.style.position="fixed",t.style.left=`${Math.max(8,o.left)}px`,t.style.zIndex="80",t.style.maxHeight=
"none",c<180&&d>c){const y=Math.min(m,d-g);t.style.top="auto",t.style.bottom=`${l-o.top+4}px`,n.style.
maxHeight=`${y}px`}else{const y=Math.min(m,c-g);t.style.top=`${o.bottom+4}px`,t.style.bottom="auto",
n.style.maxHeight=`${y}px`}t.classList.remove("hidden"),slashSuggestionsVisible=!0}r(showSlashCommandSuggestions,
"showSlashCommandSuggestions");function selectSlashCommand(e){const t=get("prompt-input");if(!t)return;
const n=t.value,i=extractSlashCommandToken(n);if(i!==null){const l=String(n||"").trimStart();t.value=
l.substring(1+i.length).trimStart()}else{const l=n.lastIndexOf("/");l!==-1?t.value=n.substring(0,l).
trimEnd():t.value=""}hideSlashCommandSuggestions();const a=SLASH_COMMANDS.find(l=>l.id===e),o=t.value.
trim();if(a&&a.autocompleteArgument&&!o){t.value=`${a.label} `,slashSelectedIndex=0,lastSlashFilter=
null,t.dispatchEvent(new Event("input",{bubbles:!0})),t.focus();return}if(a&&a.kind==="minimal"&&(!a.
requiresArgument||o)){t.value="",executeMinimalSlashCommand(e,o),t.dispatchEvent(new Event("input",{
bubbles:!0})),t.focus();return}pendingSlashCommand=e,showPendingSlashCommandIndicator(e),t.focus(),t.
dispatchEvent(new Event("input",{bubbles:!0}))}r(selectSlashCommand,"selectSlashCommand");const AI_SETTING_JUMP_TARGETS={
default_model:{label:"\u65E2\u5B9A\u306E\u30E2\u30C7\u30EB",tab:"general",control:"set-default-model"},
default_vision_model:{label:"Vision Model",tab:"general",control:"set-default-vision-model"},use_last_chat_settings:{
label:"\u524D\u56DE\u306E\u8A2D\u5B9A\u3092\u7D99\u7D9A",tab:"general",control:"set-use-last-setting\
s"},branch_include_project:{label:"\u5206\u5C90\u3092\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8\u306B\u542B\u3081\u308B",
tab:"general",control:"set-branch-include-project"},default_enable_search:{label:"\u65E2\u5B9A\u306ESearch",
tab:"general",control:"set-default-search"},default_gemini_free_tier:{label:"\u65E2\u5B9A\u306E\u7121\u6599\u67A0",
tab:"general",control:"set-default-gemini-free-tier"},default_gemini_flex:{label:"\u65E2\u5B9A\u306EFlex",
tab:"general",control:"set-default-gemini-flex"},default_enable_url_context:{label:"\u65E2\u5B9A\u306EURLs",
tab:"general",control:"set-default-url-context"},default_enable_maps:{label:"\u65E2\u5B9A\u306EMaps",
tab:"general",control:"set-default-maps"},default_enable_python:{label:"\u65E2\u5B9A\u306EPython",tab:"\
general",control:"set-default-python"},default_enable_file_creation:{label:"\u65E2\u5B9A\u306EFile",
tab:"general",control:"set-default-file-creation"},default_enable_thinking:{label:"\u65E2\u5B9A\u306EThinking",
tab:"general",control:"set-default-thinking"},default_thinking_level:{label:"Thinking Level",tab:"ge\
neral",control:"set-default-thinking-level"},default_thinking_budget:{label:"Thinking Budget",tab:"g\
eneral",control:"set-default-thinking-budget"},default_reasoning_effort:{label:"Reasoning Effort",tab:"\
general",control:"set-default-reasoning-effort"},default_enable_system_prompt:{label:"\u65E2\u5B9A\u306ESysPrompt",
tab:"general",control:"set-default-sys-prompt"},default_enable_mcp:{label:"\u65E2\u5B9A\u306EMCP",tab:"\
general",control:"set-default-mcp"},default_safety_setting:{label:"\u65E2\u5B9A\u306ESafety",tab:"ge\
neral",control:"set-default-safety"},auto_search_on_links:{label:"X\u30EA\u30F3\u30AF\u306E\u81EA\u52D5\u691C\u7D22",
tab:"general",control:"set-auto-search-links"},mic_transcribe_mode:{label:"\u30DE\u30A4\u30AF\u6587\u5B57\u8D77\u3053\u3057\u65B9\u5F0F",
tab:"general",control:"set-mic-transcribe-mode"},stt_model:{label:"STT\u30E2\u30C7\u30EB",tab:"gener\
al",control:"set-stt-model"},llm_transcribe_prompt:{label:"LLM\u6587\u5B57\u8D77\u3053\u3057\u30D7\u30ED\u30F3\u30D7\u30C8",
tab:"general",control:"set-llm-transcribe-prompt"},enter_to_send:{label:"Enter\u3067\u9001\u4FE1",tab:"\
general",control:"set-enter-to-send"},compact_prompt_mode:{label:"\u30D7\u30ED\u30F3\u30D7\u30C8\u30D0\u30FC\u8868\u793A",
tab:"general",control:"set-compact-prompt-mode"},minimal_prompt_mode:{label:"\u30DF\u30CB\u30DE\u30EB\u8868\u793A",
tab:"general",control:"set-minimal-prompt-mode"},temp_chat_timeout_seconds:{label:"\u4E00\u6642\u30C1\u30E3\u30C3\u30C8\u4FDD\u6301\u6642\u9593",
tab:"general",control:"set-temp-chat-timeout-seconds"},system_prompt:{label:"\u30E6\u30FC\u30B6\u30FC\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8",
tab:"prompt",control:"sys-prompt-text"},system_prompt_enabled:{label:"\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8",
tab:"prompt",control:"set-global-sys-prompt-enabled"},apply_global_system_prompt:{label:"\u30E6\u30FC\u30B6\u30FC\u30D7\u30ED\u30F3\u30D7\u30C8\u306E\u9069\
\u7528",tab:"prompt",control:"set-apply-global-sys-prompt"},apply_auto_system_prompt_notices:{label:"\
\u81EA\u52D5\u6CE8\u5165\u30D7\u30ED\u30F3\u30D7\u30C8",tab:"prompt",control:"set-apply-auto-sys-pro\
mpt-notices"},auto_system_prompt_notices_config:{label:"\u81EA\u52D5\u6CE8\u5165\u30D7\u30ED\u30F3\u30D7\u30C8\u8A2D\u5B9A",
tab:"prompt",control:"auto-sys-prompt-settings"},theme_color:{label:"\u30C6\u30FC\u30DE\u30AB\u30E9\u30FC",
tab:"display",control:"set-theme-color"},liquid_glass_enabled:{label:"Liquid Glass",tab:"display",control:"\
set-liquid-glass"},use_sw_cache:{label:"\u9AD8\u901F\u30AD\u30E3\u30C3\u30B7\u30E5",tab:"data",control:"\
set-use-sw-cache"},enable_latency_metrics:{label:"\u30EC\u30B9\u30DD\u30F3\u30B9\u901F\u5EA6\u306E\u8A08\u6E2C",
tab:"data",control:"set-latency-metrics"},enable_client_debug_log:{label:"\u30C7\u30D0\u30C3\u30B0\u30ED\u30B0\u306E\u62E1\u5F35\u9001\u4FE1",
tab:"data",control:"set-client-debug-log"},show_header_feedback_button:{label:"\u30D8\u30C3\u30C0\u30FC\u306B\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u30DC\u30BF\u30F3\u3092\u8868\u793A",
tab:"data",control:"set-header-feedback-button"},bot_detection_enabled:{label:"Bot Detection",tab:"s\
ecurity",control:"set-bot-detect"},skip_2fa_on_google_login:{label:"Google\u30ED\u30B0\u30A4\u30F3\u6642\u306E2FA",
tab:"2fa",control:"set-skip-2fa-google"},default_2fa_method:{label:"\u65E2\u5B9A\u306E2FA\u65B9\u5F0F",
tab:"2fa",control:"set-default-2fa-method"},rich_paste_prompt_default:{label:"\u30EA\u30C3\u30C1\u8CBC\u308A\u4ED8\u3051\u30D7\u30ED\u30F3\u30D7\u30C8",
modal:"rich-paste",control:"rich-paste-prompt"},rich_paste_prompt_use_custom_default:{label:"\u30EA\u30C3\u30C1\u8CBC\u308A\u4ED8\u3051\
\u306E\u65E2\u5B9A\u5024",modal:"rich-paste",control:"rich-paste-use-default"}};function formatAiSettingValue(e){
if(e===!0)return"ON";if(e===!1)return"OFF";if(e==="(\u66F4\u65B0)")return"\u66F4\u65B0\u6E08\u307F";
if(e==null||e==="")return"\u672A\u8A2D\u5B9A";if(typeof e=="object")try{return JSON.stringify(e)}catch{
return"\u66F4\u65B0\u6E08\u307F"}return String(e)}r(formatAiSettingValue,"formatAiSettingValue");function findSettingsJumpElement(e,t){
const n=get(`tab-${e}`);let i=get(t);if(!n||!i)return null;for(;i.parentElement&&i.parentElement!==n;)
i=i.parentElement;return i.parentElement===n?i:get(t)}r(findSettingsJumpElement,"findSettingsJumpEle\
ment");function openAiSettingJumpTarget(e){const t=AI_SETTING_JUMP_TARGETS[e];if(!t){typeof window.openSettingsModal==
"function"&&window.openSettingsModal();return}if(t.modal==="rich-paste"){openRichPasteModal(),setTimeout(
()=>{const n=get(t.control);n&&(n.scrollIntoView({behavior:"smooth",block:"center"}),n.focus({preventScroll:!0}))},
260);return}typeof window.openSettingsModal=="function"&&window.openSettingsModal(),setTimeout(()=>{
const n=findSettingsJumpElement(t.tab,t.control);n?jumpToSetting(t.tab,n):switchTab(t.tab||"general")},
320)}r(openAiSettingJumpTarget,"openAiSettingJumpTarget");function removeEphemeralMessageControls(e){
e&&e.querySelectorAll(".msg-controls-sticky, .msg-controls").forEach(t=>t.remove())}r(removeEphemeralMessageControls,
"removeEphemeralMessageControls");function renderAiSettingsResultBubble(e,t,n="update"){const i=Object.
entries(e||{}),a=`settings-result-${Date.now()}`,o=n==="inspect",l=i.length?o?`\u73FE\u5728\u306E\u8A2D\u5B9A\u3092\u78BA\u8A8D\u3057\u307E\u3057\u305F\u3002

\u78BA\u8A8D\u3057\u305F\u9805\u76EE\u3092\u30BF\u30C3\u30D7\u3059\u308B\u3068\u3001\u8A2D\u5B9A\u753B\u9762\u306E\u8A72\u5F53\u7B87\u6240\u3078\u79FB\u52D5\u3067\u304D\u307E\u3059\u3002`:
`\u8A2D\u5B9A\u3092\u66F4\u65B0\u3057\u307E\u3057\u305F\u3002

\u5909\u66F4\u3057\u305F\u9805\u76EE\u3092\u30BF\u30C3\u30D7\u3059\u308B\u3068\u3001\u8A2D\u5B9A\u753B\u9762\u306E\u8A72\u5F53\u7B87\u6240\u3078\u79FB\u52D5\u3067\u304D\u307E\u3059\u3002`:
o?"\u78BA\u8A8D\u3067\u304D\u308B\u8A2D\u5B9A\u9805\u76EE\u304C\u3042\u308A\u307E\u305B\u3093\u3067\u3057\u305F\u3002":
"\u5909\u66F4\u3055\u308C\u305F\u8A2D\u5B9A\u9805\u76EE\u306F\u3042\u308A\u307E\u305B\u3093\u3067\u3057\u305F\u3002",
c=renderMessage(a,"assistant",l,null,null,t,null,!0,null,null,null,null,null,null,null,null,!0);if(!c)
return;removeEphemeralMessageControls(c);const d=c.querySelector(".message-bubble");if(!d||!i.length)
return;const m=document.createElement("div");m.className="mt-3 space-y-2 ai-settings-result-list",i.
forEach(([b,y])=>{const w=AI_SETTING_JUMP_TARGETS[b]||{label:b},x=document.createElement("button");x.
type="button",x.className="w-full flex items-center gap-3 rounded-xl border border-white/10 bg-black\
/20 px-3 py-2.5 text-left hover:bg-black/30 hover:border-blue-400/40 transition ai-settings-result-i\
tem";const k=document.createElement("span");k.className="min-w-0 flex-1";const S=document.createElement(
"span");S.className="block text-xs font-bold text-blue-200",S.textContent=w.label;const C=document.createElement(
"span");C.className="block mt-0.5 text-[11px] text-gray-300 break-words",C.textContent=formatAiSettingValue(
y);const E=document.createElement("i");E.className="fas fa-arrow-up-right-from-square text-[10px] te\
xt-blue-300 shrink-0",k.appendChild(S),k.appendChild(C),x.appendChild(k),x.appendChild(E),x.addEventListener(
"click",()=>openAiSettingJumpTarget(b)),m.appendChild(x)});const g=d.querySelector(".message-footer-\
meta");g?d.insertBefore(m,g):d.appendChild(m),scrollToBottom()}r(renderAiSettingsResultBubble,"rende\
rAiSettingsResultBubble");async function runAiSettingsCommand(e,t){pendingSlashCommand!=="settings"&&
(pendingSlashCommand="settings",showPendingSlashCommandIndicator("settings")),appendAiSettingsConversation(
"user",e);const n=Date.now(),i=renderMessage(`settings-user-${n}`,"user",`/settings ${e}`,null,null,
null,null,!0,null,null,null,null,null,null,null,null,!0);removeEphemeralMessageControls(i);const a=get(
"welcome-screen");a&&a.classList.add("hidden");const o=`settings-pending-${n}`,l=get("chat-container");
l&&(l.insertAdjacentHTML("beforeend",`<div id="${o}" class="flex justify-start mb-4 ai-pending-row f\
ade-in"><div class="message-bubble ai-pending-bubble bg-gray-700 text-white p-4 rounded-2xl rounded-\
tl-none shadow-md relative">${buildPendingSkeletonHtml(t,"\u8A2D\u5B9A\u30EA\u30AF\u30A8\u30B9\u30C8\u3092\u78BA\u8A8D\u3057\u3066\u3044\u307E\u3059...")}\
</div></div>`),scrollToBottom());try{const d=await(await apiFetch("/api/settings/apply-ai-prompt",{method:"\
POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({prompt:e,model:t,conversation:aiSettingsConversation})})).
json().catch(()=>({})),m=get(o);if(m&&m.remove(),d&&d.status==="ok"&&d.mode==="inspect"&&d.current){
appendAiSettingsConversation("assistant",summarizeAiSettingsConversationValues(d.current,"inspect")),
showToast(`\u73FE\u5728\u306E\u8A2D\u5B9A\u3092\u78BA\u8A8D\u3057\u307E\u3057\u305F\uFF08${Object.keys(
d.current).length}\u9805\u76EE\uFF09`,"success"),renderAiSettingsResultBubble(d.current,t,"inspect");
return}if(d&&d.status==="ok"&&d.applied){appendAiSettingsConversation("assistant",summarizeAiSettingsConversationValues(
d.applied,"update")),showToast(`\u8A2D\u5B9A\u3092\u66F4\u65B0\u3057\u307E\u3057\u305F\uFF08${Object.
keys(d.applied).length}\u9805\u76EE\uFF09`,"success");try{const y=await apiFetch(CHAT_CONFIG.urls.handleSettingsQuery).
then(w=>w.json());populateAiSafeFormFields(y),cacheUserSettings(y)}catch{}renderAiSettingsResultBubble(
d.applied,t);return}const g=d.message||d.error||"\u8A2D\u5B9A\u5909\u66F4\u306B\u5931\u6557\u3057\u307E\u3057\u305F";
appendAiSettingsConversation("assistant",`\u8A2D\u5B9A\u64CD\u4F5C\u306B\u5931\u6557\u3057\u307E\u3057\u305F: ${g}`);
const b=renderMessage(`settings-error-${Date.now()}`,"assistant",`\u8A2D\u5B9A\u5909\u66F4\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002

${g}`,null,null,t,null,!0,null,null,null,null,null,null,null,null,!0);removeEphemeralMessageControls(
b),showToast(g,"error",!0)}catch{appendAiSettingsConversation("assistant","\u8A2D\u5B9A\u64CD\u4F5C\u306E\u901A\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002");
const d=get(o);d&&d.remove();const m=renderMessage(`settings-error-${Date.now()}`,"assistant","\u8A2D\u5B9A\u5909\u66F4\u306E\
\u901A\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002\u6642\u9593\u3092\u304A\u3044\u3066\u518D\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044\u3002",
null,null,t,null,!0,null,null,null,null,null,null,null,null,!0);removeEphemeralMessageControls(m),showToast(
"\u8A2D\u5B9A\u5909\u66F4\u306E\u901A\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",!0)}}
r(runAiSettingsCommand,"runAiSettingsCommand");function hideSkillSuggestions(){const e=get("skill-su\
ggestions");e&&e.classList.add("hidden"),skillSuggestionsVisible=!1,skillSelectedIndex=0}r(hideSkillSuggestions,
"hideSkillSuggestions");function showSkillSuggestions(e=""){const t=get("skill-suggestions"),n=get("\
skill-suggestions-list"),i=get("input-row");if(!t||!n||!i)return;if(!loadedSkills||loadedSkills.length===
0){hideSkillSuggestions();return}const a=e.toLowerCase(),o=loadedSkills.filter(w=>w.name.toLowerCase().
includes(a)||w.description&&w.description.toLowerCase().includes(a));if(o.length===0){hideSkillSuggestions();
return}skillSelectedIndex>=o.length&&(skillSelectedIndex=0),n.innerHTML="",o.forEach((w,x)=>{const k=document.
createElement("div");k.className=`px-3 py-2 flex items-center gap-3 cursor-pointer text-sm hover:bg-\
gray-700 ${x===skillSelectedIndex?"bg-gray-700":""}`,k.innerHTML=`
                    <i class="fas fa-wand-magic-sparkles w-4 text-blue-400"></i>
                    <div class="flex-1 min-w-0">
                        <div class="text-blue-300 truncate font-medium">${escapeHtml(w.name)}</div>
                        ${w.description?`<div class="text-[11px] text-gray-400 truncate">${escapeHtml(
w.description)}</div>`:""}
                    </div>
                `,k.onclick=()=>selectSkillSuggestion(w),k.onmouseenter=()=>{skillSelectedIndex=x,showSkillSuggestions(
e)},n.appendChild(k)});const l=i.getBoundingClientRect(),c=window.innerHeight,d=c-l.bottom,m=l.top,g=260,
b=8;if(t.style.position="fixed",t.style.left=`${Math.max(8,l.left)}px`,t.style.zIndex="80",t.style.maxHeight=
"none",d<180&&m>d){const w=Math.min(g,m-b);t.style.top="auto",t.style.bottom=`${c-l.top+4}px`,n.style.
maxHeight=`${w}px`}else{const w=Math.min(g,d-b);t.style.top=`${l.bottom+4}px`,t.style.bottom="auto",
n.style.maxHeight=`${w}px`}t.classList.remove("hidden"),skillSuggestionsVisible=!0}r(showSkillSuggestions,
"showSkillSuggestions");function selectSkillSuggestion(e){const t=get("prompt-input");if(!t)return;const n=t.
value,i=n.lastIndexOf("@");i!==-1?t.value=n.substring(0,i).trimEnd():t.value="",hideSkillSuggestions(),
activateSkill(e),t.focus(),t.dispatchEvent(new Event("input",{bubbles:!0}))}r(selectSkillSuggestion,
"selectSkillSuggestion");function browserFastModeIneligibility(e){const t=String(get("model-select")?
get("model-select").value:"").toLowerCase();if(!e||!e.trim())return"\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044";
if(!t.startsWith("gemini-")||/(image|native-audio|tts|live)/.test(t))return"Gemini\u30C6\u30AD\u30B9\u30C8\u30E2\u30C7\u30EB\u5C02\u7528\u3067\u3059";
if(currentImageUrls.length)return"\u30B5\u30FC\u30D0\u30FC\u4FDD\u5B58\u6E08\u307F\u6DFB\u4ED8\u304C\u3042\u308B\u305F\u3081\u901A\u5E38\u30E2\u30FC\u30C9\u304C\u5FC5\u8981\u3067\u3059";
if(activeSkill)return"Skills\u5229\u7528\u6642\u306F\u901A\u5E38\u30E2\u30FC\u30C9\u304C\u5FC5\u8981\u3067\u3059";
if(currentQuote||editingMessageId)return"\u5F15\u7528\u30FB\u7DE8\u96C6\u6642\u306F\u901A\u5E38\u30E2\u30FC\u30C9\u304C\u5FC5\u8981\u3067\u3059";
if(codingModeEnabled)return"Coding Mode\u5229\u7528\u6642\u306F\u901A\u5E38\u30E2\u30FC\u30C9\u304C\u5FC5\u8981\u3067\u3059";
if(["enable-search","enable-url-context","enable-maps","enable-sys-prompt","enable-prompt-cache","en\
able-mcp"].some(l=>{const c=get(l);return!!(c&&c.checked)}))return"\u691C\u7D22\u30FBURL\u53C2\u7167\u30FB\u30B7\u30B9\u30C6\u30E0\u6A5F\u80FD\u5229\u7528\u6642\u306F\u901A\u5E38\u30E2\u30FC\u30C9\u304C\u5FC5\u8981\u3067\u3059";
const i=get("thread-custom-instruction");if(i&&String(i.value||"").trim())return"\u30C1\u30E3\u30C3\u30C8\u56FA\u6709\u6307\u793A\u5229\u7528\u6642\u306F\u901A\u5E38\u30E2\u30FC\u30C9\u304C\u5FC5\
\u8981\u3067\u3059";const a=Array.from(browserFastLocalFiles.values());return a.length>BROWSER_FAST_MAX_IMAGES?
"\u753B\u50CF\u306F4\u679A\u307E\u3067\u3067\u3059":a.reduce((l,c)=>l+Number(c.file&&c.file.size||0),
0)>BROWSER_FAST_MAX_BYTES?"\u753B\u50CF\u5408\u8A08\u306F12MB\u307E\u3067\u3067\u3059":a.some(l=>!l.
file||!String(l.file.type||"").startsWith("image/"))?"\u753B\u50CF\u4EE5\u5916\u306F\u5229\u7528\u3067\u304D\u307E\u305B\u3093":
""}r(browserFastModeIneligibility,"browserFastModeIneligibility");function fileToBase64Payload(e){return new Promise(
(t,n)=>{const i=new FileReader;i.onload=()=>{const a=String(i.result||""),o=a.indexOf(",");if(o<0)return n(
new Error("\u753B\u50CF\u306E\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F"));t(
a.slice(o+1))},i.onerror=()=>n(i.error||new Error("\u753B\u50CF\u306E\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F")),
i.readAsDataURL(e)})}r(fileToBase64Payload,"fileToBase64Payload");async function buildBrowserFastHistoryContents(e){
const t=[];let n=0;for(const i of Array.isArray(e)?e:[]){if(!i||!["user","model"].includes(i.role))continue;
const a=[];i.role==="model"&&Array.isArray(i.thought_signatures)&&i.thought_signatures.forEach(o=>{o&&
a.push({thoughtSignature:String(o)})}),i.text&&a.push({text:String(i.text)});for(const o of Array.isArray(
i.images)?i.images:[])try{const l=await fetch(buildFileUrl(o.path),{credentials:"same-origin",cache:"\
no-store"});if(!l.ok)throw new Error(`HTTP ${l.status}`);const c=await l.blob();a.push({inlineData:{
mimeType:o.mime_type||c.type||"application/octet-stream",data:await fileToBase64Payload(c)}})}catch{
n++}a.length&&t.push({role:i.role,parts:a})}return n&&showToast(`\u5C65\u6B74\u753B\u50CF${n}\u4EF6\u3092\u518D\u53D6\u5F97\u3067\u304D\
\u306A\u304B\u3063\u305F\u305F\u3081\u3001\u30C6\u30AD\u30B9\u30C8\u5C65\u6B74\u3060\u3051\u3067\u7D9A\u884C\u3057\u307E\u3059`,
"warning",!0),t}r(buildBrowserFastHistoryContents,"buildBrowserFastHistoryContents");async function uploadBrowserFastLocalFiles(e=browserFastLocalFiles,t=!1){
const n=Array.from(e.entries()),i=[];for(const[a,o]of n){if(!o||!o.file||!o.rowObj)throw new Error("\
\u30ED\u30FC\u30AB\u30EB\u753B\u50CF\u306E\u72B6\u614B\u304C\u5931\u308F\u308C\u307E\u3057\u305F");if(o.
rowObj.status&&(o.rowObj.status.textContent="\u56DE\u7B54\u5B8C\u4E86\u30FB\u30B5\u30FC\u30D0\u30FC\u4FDD\u5B58\u4E2D..."),
!await uploadFileWithProgress(o.file,o.rowObj))throw new Error(`${o.file.name||"\u753B\u50CF"}\u3092\u30B5\u30FC\u30D0\u30FC\u3078\
\u4FDD\u5B58\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F`);const c=o.rowObj.row.getAttribute("da\
ta-filename");c&&i.push(c),t?currentImageUrls=currentImageUrls.filter(d=>d!==c):browserFastLocalFiles.
delete(a)}return i}r(uploadBrowserFastLocalFiles,"uploadBrowserFastLocalFiles");function browserFastThinkingConfig(e){
const t=get("enable-thinking");if(!t||!t.checked)return null;const n=String(get("thinking-level")?get(
"thinking-level").value:"high").toLowerCase();if(e.includes("2.5")){const a=Number(get("thinking-bud\
get")?get("thinking-budget").value:4096);return{includeThoughts:!0,thinkingBudget:Number.isFinite(a)?
Math.max(0,Math.min(32768,Math.trunc(a))):4096}}let i=n.toUpperCase();return e.includes("3.6")&&!["M\
EDIUM","HIGH"].includes(i)&&(i="MEDIUM"),e.includes("3.5")&&!["MINIMAL","MEDIUM","HIGH"].includes(i)&&
(i="MINIMAL"),{includeThoughts:!0,thinkingLevel:i}}r(browserFastThinkingConfig,"browserFastThinkingC\
onfig");function browserFastPythonBoxHtml(e){return`<div class="code-wrapper python-box collapsed" d\
ata-py-id="${e}" data-collapsed="true" data-code-key="${e}"><div class="code-header"><span class="co\
de-lang"><i class="fas fa-terminal"></i> Python Execution</span><div class="code-actions"><button cl\
ass="code-toggle" aria-expanded="false" title="\u5C55\u958B" aria-label="\u5C55\u958B"><i class="fas fa-chevron-down"></\
i></button><button class="copy-btn" data-copy="code" data-code="" title="\u30B3\u30FC\u30C9\u3092\u30B3\u30D4\u30FC" aria-label="\u30B3\u30FC\u30C9\u3092\u30B3\u30D4\
\u30FC"><i class="fas fa-copy"></i></button><button class="copy-btn" data-copy="output" data-code="" titl\
e="\u51FA\u529B\u3092\u30B3\u30D4\u30FC" aria-label="\u51FA\u529B\u3092\u30B3\u30D4\u30FC"><i class="fas fa-align-left"></i></button></div></div><div class="cod\
e-body"><div class="python-section"><div class="python-label">Code</div><pre><code class="hljs langu\
age-python python-code"></code></pre></div><div class="python-section"><div class="python-label">Out\
put</div><pre><code class="hljs language-plaintext python-output"></code></pre></div></div></div>`}r(
browserFastPythonBoxHtml,"browserFastPythonBoxHtml");function updateBrowserFastPythonBox(e,t,n){if(e){
if(t==="code"){const i=n==null?"":String(n),a=e.querySelector(".python-code");a&&(a.textContent=i,a.
removeAttribute("data-highlighted"),queueHighlight(e,i));const o=e.querySelector('.copy-btn[data-cop\
y="code"]');o&&o.setAttribute("data-code",encodeURIComponent(i).replace(/'/g,"%27"))}else if(t==="ou\
tput"){const i=n==null?"":String(n),a=e.querySelector(".python-output");a&&(a.textContent=i);const o=e.
querySelector('.copy-btn[data-copy="output"]');o&&o.setAttribute("data-code",encodeURIComponent(i).replace(
/'/g,"%27"))}}}r(updateBrowserFastPythonBox,"updateBrowserFastPythonBox");function collectBrowserFastPromptOptions(){
const e=r((i,a)=>get(i)?!!get(i).checked:a,"checked"),t=r(i=>get(i)?get(i).value:null,"value"),n=browserFastPreviousOptions&&
browserFastPreviousOptions.checks&&Object.prototype.hasOwnProperty.call(browserFastPreviousOptions.checks,
"enable-skills")?!!browserFastPreviousOptions.checks["enable-skills"]:!0;return{canvas_mode:!!canvasModeEnabled,
enable_search:e("enable-search",!1),gemini_free_tier:e("enable-gemini-free-tier",!1),enable_url_context:e(
"enable-url-context",!1),enable_maps:e("enable-maps",!1),enable_python:e("enable-python",!1),enable_file_creation:e(
"enable-file-creation",!0),enable_mcp:typeof isMcpEnabledForSend=="function"?!!isMcpEnabledForSend():
!1,enable_skills:n,enable_thinking:e("enable-thinking",!1),thinking_level:t("thinking-level"),thinking_budget:t(
"thinking-budget"),reasoning_effort:t("reasoning-effort"),safety_setting:t("safety-setting"),enable_prompt_caching:e(
"enable-prompt-cache",!1),math_steps:typeof window.collectMathStepsSendOption=="function"?window.collectMathStepsSendOption():
!1}}r(collectBrowserFastPromptOptions,"collectBrowserFastPromptOptions");async function sendBrowserFastMessage(e,t){
var te,fe,ce;const n=String(get("model-select").value||"").trim(),i=await fetchBrowserFastBootstrap(
!1);if(!browserFastApiKey||browserFastApiKeyModel!==n)throw new Error("\u9078\u629E\u4E2D\u30E2\u30C7\u30EB\u306E\u4FDD\u5B58\u6E08\u307FGemini API\u30AD\u30FC\u3092\u53D6\u5F97\u3067\u304D\u307E\
\u305B\u3093\u3067\u3057\u305F");const a=Array.from(browserFastLocalFiles.values()),o=[];for(const se of a)
o.push({inlineData:{mimeType:se.file.type,data:await fileToBase64Payload(se.file)}});o.push({text:e});
const l={},c=browserFastThinkingConfig(n.toLowerCase());c&&(l.thinkingConfig=c);const d={contents:[...await buildBrowserFastHistoryContents(
i.history),{role:"user",parts:o}],generationConfig:l},m=[];i.project_files_notice&&m.push(String(i.project_files_notice)),
i.project_instruction&&m.push(`[Project Instructions]:
${String(i.project_instruction)}`),i.math_steps_system_prompt&&m.push(String(i.math_steps_system_prompt)),
m.length&&(d.systemInstruction={parts:[{text:m.join(`

`)}]});const g=!!(get("enable-python")&&get("enable-python").checked),b=[];g&&b.push({codeExecution:{}});
const y=i.project_uuid&&i.project_file_tool_declaration?{name:i.project_file_tool_declaration.name,description:i.
project_file_tool_declaration.description,parameters:{type:"object",properties:i.project_file_tool_declaration.
parameters&&i.project_file_tool_declaration.parameters.properties||{},required:i.project_file_tool_declaration.
parameters&&i.project_file_tool_declaration.parameters.required||["name"]}}:null;y&&b.push({functionDeclarations:[
y]}),b.length&&(d.tools=b),typeof window.hideProjectViewForChat=="function"&&window.hideProjectViewForChat(),
e.trim()&&(promptHistory.length===0||promptHistory[0]!==e)&&(promptHistory.unshift(e),promptHistory.
length>100&&promptHistory.pop()),historyIndex=-1,tempPrompt="",playSendAnimation(),get("welcome-scre\
en").classList.add("hidden");const w=userAutoScroll&&isChatNearBottom();w||pauseChatAutoScroll();const x=collectImageUrlsForSend(),
k=Array.from(((te=get("file-preview-thumbs"))==null?void 0:te.querySelectorAll("img"))||[]).map(se=>se.
cloneNode(!0)),S=renderMessage(Date.now(),"user",e,JSON.stringify(collectImageUrlsForSend()),null,null,
null,!1,currentQuote,null,null,null,null,null,null,null,w);if(k.length&&!x.length){const se=document.
createElement("div");se.className="flex gap-2 flex-wrap",k.forEach(pe=>{pe.removeAttribute("onclick"),
se.appendChild(pe)}),S.querySelector(".message-bubble").appendChild(se)}const C=takePromptForSend(),
E=animatePromptToMessage(S,C,w),F=`browser-fast-${Date.now()}`;get("chat-container").insertAdjacentHTML(
"beforeend",`<div class="flex justify-start mb-4 ai-pending-row fade-in"><div id="${F}" class="messa\
ge-bubble ai-pending-bubble bg-gray-700 text-white p-4 rounded-2xl rounded-tl-none shadow-md relativ\
e">${buildPendingSkeletonHtml(n,"Gemini\u3078\u76F4\u63A5\u9001\u4FE1\u4E2D...")}</div></div>`);const H=get(
F),J=startPendingElapsed(H,t);activeStreamingBubbleId=F,setSendBtnToStopMode(),w&&resumeChatAutoScroll(),
abortController=new AbortController;let O="",j="",L=null;const P=new Set,R=[];let D=null,q=null,I=!1;
const G={},X=[];let U=null,V="";const re=window.ProgressSpinner?window.ProgressSpinner.startFlow("br\
owserFast"):null;let Q=!1;try{let se=!1;const pe=y?8:1;for(let Se=0;Se<pe;Se++){const Ke=await fetch(
`https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(n)}:streamGenerateCont\
ent?alt=sse`,manualSpinnerRequestOptions({method:"POST",headers:{"Content-Type":"application/json","\
x-goog-api-key":browserFastApiKey},body:JSON.stringify(d),signal:abortController.signal}));if(!Ke.ok){
const qe=await Ke.json().catch(()=>({}));throw new Error(qe&&qe.error&&qe.error.message?qe.error.message:
`Gemini API HTTP ${Ke.status}`)}window.ConnectionMonitor&&!Q&&(Q=!0,window.ConnectionMonitor.operationStarted()),
re&&re.setPhase("waiting"),Se===0&&(C.accept(!1),(fe=window.ActivityLog)==null||fe.log("send.stream.\
start"));const ve=Ke.body.getReader(),Ce=new TextDecoder;let $e="";const et=[],oe=[],De=r(qe=>{var $t,
Pt;const ot=qe.split(/\r?\n/).filter(Xe=>Xe.startsWith("data:")).map(Xe=>Xe.slice(5).trim()).join("");
if(!ot||ot==="[DONE]")return;const Re=JSON.parse(ot);if(Number.isInteger(($t=Re.usageMetadata)==null?
void 0:$t.promptTokenCount)){L=L||{};for(const Xe of["promptTokenCount","candidatesTokenCount","thou\
ghtsTokenCount","cachedContentTokenCount"])Number.isInteger(Re.usageMetadata[Xe])&&Re.usageMetadata[Xe]>=
0&&(L[Xe]=Re.usageMetadata[Xe])}for(const Xe of Re.candidates||[])for(const vt of((Pt=Xe.groundingMetadata)==
null?void 0:Pt.webSearchQueries)||[])typeof vt=="string"&&vt.trim()&&P.add(vt);if(P.size&&(L=L||{},L.
grounding_queries=P.size),Re.error)throw new Error(Re.error.message||"Gemini API error");if((Array.isArray(
Re.candidates)?Re.candidates:[]).forEach(Xe=>{(Xe&&Xe.content&&Array.isArray(Xe.content.parts)?Xe.content.
parts:[]).forEach(Be=>{if(Be&&typeof Be.thoughtSignature=="string"&&!R.includes(Be.thoughtSignature)&&
R.push(Be.thoughtSignature),Be&&Be.functionCall&&Be.functionCall.name==="read_project_file"){et.push(
Be),oe.push(Be.functionCall);return}if(Be&&Be.executableCode&&typeof Be.executableCode.code=="string"){
const mt=Be.executableCode.code;O+=`
\`\`\`python
${mt}
\`\`\`
`,U=`browserFastPy_${Date.now()}_${Math.random().toString(36).slice(2,8)}`,V=mt,G[U]||(H.insertAdjacentHTML(
"afterbegin",browserFastPythonBoxHtml(U)),G[U]=H.querySelector(`[data-py-id="${U}"]`)),updateBrowserFastPythonBox(
G[U],"code",mt);return}if(Be&&Be.codeExecutionResult&&typeof Be.codeExecutionResult.output=="string"){
const mt=Be.codeExecutionResult.output;O+=`
**Output:**
\`\`\`
${mt}
\`\`\`
`;const rt=U||`browserFastPy_${Date.now()}_${Math.random().toString(36).slice(2,8)}`;X.push({code:V||
"",output:mt}),G[rt]||(H.insertAdjacentHTML("afterbegin",browserFastPythonBoxHtml(rt)),G[rt]=H.querySelector(
`[data-py-id="${rt}"]`)),updateBrowserFastPythonBox(G[rt],"output",mt);return}const wt=typeof Be.text==
"string"?Be.text:"";wt&&(Be.thought===!0?j+=wt:O+=wt)})}),!I&&(O||j)){beginPendingToStreamTransition(
H);const Xe=H.querySelector(".content-area");Xe&&Xe.remove(),I=!0}j&&(q||(H.insertAdjacentHTML("afte\
rbegin",'<div class="thought-container"><div class="thought-header" onclick="toggleThinking(this)"><\
i class="fas fa-brain text-purple-400"></i> Thinking Process</div><div class="thought-content"></div\
></div>'),q=H.querySelector(".thought-content")),q.textContent=j),O&&(D||(D=document.createElement("\
div"),D.className="content-area prose prose-invert text-sm break-words",H.appendChild(D)),renderAiMarkdownInto(
D,O,{incrementalMath:!0,streaming:!0,mathSteps:{jobId:null,streaming:!0}})),scrollToBottom()},"consu\
meEvent");for(;;){const{done:qe,value:ot}=await ve.read();if(!qe&&!se&&(se=!0,(ce=window.ActivityLog)==
null||ce.log("send.stream.first")),qe)break;window.ConnectionMonitor&&window.ConnectionMonitor.reportActivity(),
re&&re.setPhase("receiving"),$e+=Ce.decode(ot,{stream:!0});const Re=$e.split(/\r?\n\r?\n/);$e=Re.pop()||
"",Re.forEach(De)}if($e+=Ce.decode(),$e.trim()&&De($e),!oe.length||!i.project_uuid)break;d.contents.
push({role:"model",parts:et});const tt=[],_t=String(window.CHAT_CONFIG&&window.CHAT_CONFIG.urls&&window.
CHAT_CONFIG.urls.readProjectFileApi||"/api/projects/0/files/read").replace("/projects/0/","/projects\
/"+encodeURIComponent(String(i.project_uuid))+"/");for(const qe of oe){let ot="Error reading project\
 file.";try{const yt=await(await apiFetch(_t,{method:"POST",headers:{"Content-Type":"application/jso\
n"},body:JSON.stringify({name:qe.args&&qe.args.name||"",offset:qe.args&&qe.args.offset||0,limit:qe.args&&
qe.args.limit||2e4}),signal:abortController.signal})).json().catch(()=>({}));ot=yt.content||yt.error||
ot}catch(Re){ot=`Error reading project file: ${Re&&Re.message?Re.message:Re}`}tt.push({functionResponse:{
name:"read_project_file",response:{response:ot}}})}d.contents.push({role:"user",parts:tt})}if(!O.trim())
throw new Error("Gemini\u304B\u3089\u56DE\u7B54\u672C\u6587\u304C\u8FD4\u3055\u308C\u307E\u305B\u3093\u3067\u3057\u305F");
D&&renderAiMarkdownInto(D,O,{incrementalMath:!0,streaming:!1,mathSteps:{jobId:null,streaming:!1}}),q&&
q.classList.add("collapsed"),X.length&&(O+=X.map(Se=>`
\`\`\`pyexec
${JSON.stringify(Se)}
\`\`\`
`).join(""));let de=[];a.length&&(re&&re.setPhase("saving"),showToast("\u56DE\u7B54\u304C\u5B8C\u4E86\u3057\u307E\u3057\u305F\u3002\u753B\u50CF\u3068\u5C65\u6B74\u3092\u30B5\u30FC\u30D0\u30FC\u3078\u4FDD\u5B58\u3057\u3066\u3044\u307E\u3059\u3002",
"info",!1),de=await uploadBrowserFastLocalFiles(C.files,!0)),re&&re.setPhase("saving");const he=[...x,
...de],_e=await fetchChatStreamWithUnavailableRetry("/api/browser_fast_mode/save",manualSpinnerRequestOptions(
{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({client_request_id:createClientRequestId(),
message:e,assistant_content:O,pricing_usage:L,thought_content:j,model:n,image_urls:he,prompt_options:collectBrowserFastPromptOptions(),
temporary_chat:temporaryChatEnabled,thread_id:currentThreadId||null,project_id:!currentThreadId&&typeof window.
getActiveProjectId=="function"?window.getActiveProjectId():null,parent_id:i.parent_id||null,thought_signatures:R,
turnstile_token:botTurnstileTokenForRequest()}),signal:abortController.signal}),H),ke=await _e.json().
catch(()=>({}));if(!_e.ok||!ke.thread_id)throw new Error(ke.error||"DB\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
if(ke.assistant_message_id!==void 0&&ke.assistant_message_id!==null&&typeof window.bindMathStepsMessageId==
"function"){const Se=H?H.querySelector(".math-steps"):null;Se&&await window.bindMathStepsMessageId(Se,
ke.assistant_message_id)}const We=!currentThreadId;currentThreadId=String(ke.thread_id),currentParentId=
ke.assistant_message_id||null,currentLeafId=ke.assistant_message_id||null,browserFastBootstrap=null,
await loadMessages(currentThreadId,{preserveDraft:!0,silent:!0,skipHistory:!We}),applyBrowserFastModeRestrictions(),
loadThreads(!1),showToast("\u9AD8\u901F\u30E2\u30FC\u30C9\u306E\u56DE\u7B54\u3092\u5C65\u6B74\u3078\u4FDD\u5B58\u3057\u307E\u3057\u305F",
"success",!1)}catch(se){if(E(),C.restore(),se.name!=="AbortError"){showToast(`\u9AD8\u901F\u30E2\u30FC\u30C9: ${se.
message}`,"error",!0),get("prompt-input").value||(get("prompt-input").value=e);const pe=se.message||
"\u30A8\u30E9\u30FC";H&&H.insertAdjacentHTML("beforeend",buildChatErrorBubbleHtml(pe));try{let de=O||
"";X.length&&(de+=X.map(Se=>`
\`\`\`pyexec
${JSON.stringify(Se)}
\`\`\`
`).join(""));const he=buildChatErrorMarkdown(pe,de),_e=a.length?[]:x,ke=await fetchChatStreamWithUnavailableRetry(
"/api/browser_fast_mode/save",manualSpinnerRequestOptions({method:"POST",headers:{"Content-Type":"ap\
plication/json"},body:JSON.stringify({client_request_id:createClientRequestId(),message:e,assistant_content:he,
pricing_usage:L,thought_content:j||"",model:n,image_urls:_e,prompt_options:collectBrowserFastPromptOptions(),
temporary_chat:temporaryChatEnabled,thread_id:currentThreadId||null,parent_id:i&&i.parent_id?i.parent_id:
null,thought_signatures:R,turnstile_token:botTurnstileTokenForRequest()}),signal:abortController&&!abortController.
signal.aborted?abortController.signal:void 0}),H),We=await ke.json().catch(()=>({}));if(ke.ok&&We.thread_id){
const Se=!currentThreadId;currentThreadId=String(We.thread_id),currentParentId=We.assistant_message_id||
null,currentLeafId=We.assistant_message_id||null,browserFastBootstrap=null,await loadMessages(currentThreadId,
{preserveDraft:!0,silent:!0,skipHistory:!Se}),applyBrowserFastModeRestrictions(),loadThreads(!1)}}catch(de){
sendClientDebugLog("error",`Browser fast error persist failed: ${de&&de.message?de.message:de}`)}}}finally{
C.releaseFiles(),J&&J(),Q&&window.ConnectionMonitor&&window.ConnectionMonitor.operationEnded(),re&&re(),
setSendBtnToSendMode(),activeStreamingBubbleId===F&&(activeStreamingBubbleId=null),abortController=null,
updateFilePreview()}}r(sendBrowserFastMessage,"sendBrowserFastMessage");async function sendMessage(){
return window.ActivityLog?window.ActivityLog.operation("send",()=>sendMessageLogged()):sendMessageLogged()}
r(sendMessage,"sendMessage");async function sendMessageLogged(e={}){var Xt,Ot,Nt,Ht,Yt;const t=performance.
now();if(vibrateHelper(50),abortController){showToast("\u56DE\u7B54\u751F\u6210\u4E2D\u3067\u3059\u3002\u5B8C\u4E86\u307E\u3067\u304A\u5F85\u3061\u3044\u305F\u3060\u304F\u304B\u3001\u505C\u6B62\u3057\u3066\u304F\u3060\u3055\u3044\u3002",
"warning",!0);return}if(uploadProgressState.active>0){showToast("\u30D5\u30A1\u30A4\u30EB\u306E\u9001\u4FE1\u30FB\u51E6\u7406\u4E2D\u3067\u3059\u3002\u3057\u3070\u3089\u304F\u304A\u5F85\u3061\u304F\u3060\u3055\u3044\u3002",
"warning",!0);return}if(window.setPromptExpanded&&window.setPromptExpanded(!1),isWaifu2xModel()){await sendWaifu2xLocalMessage(
t);return}if(isRealEsrganModel()){await sendRealEsrganLocalMessage(t);return}if(isLyriaRealtimeModel()){
const ae=get("prompt-input")?get("prompt-input").value:"";get("prompt-input")&&(get("prompt-input").
value="",get("prompt-input").style.height="auto"),window.sendLyriaRealtimePrompt&&window.sendLyriaRealtimePrompt(
ae);return}if(isStsModel()){const ae=get("prompt-input")?get("prompt-input").value.trim():"";if(!supportsLiveTextInput()){
showToast("\u3053\u306E\u30E2\u30C7\u30EB\u306F\u97F3\u58F0\u5165\u529B\u5C02\u7528\u3067\u3059\u3002\u30DE\u30A4\u30AF\u30DC\u30BF\u30F3\u304B\u3089\u9332\u97F3\u3092\u958B\u59CB\u3057\u3066\u304F\u3060\u3055\u3044\u3002",
"warning",!0);return}if(!ae)return;get("prompt-input")&&(get("prompt-input").value="",get("prompt-in\
put").style.height="auto"),typeof rtVoiceSession!="undefined"&&await rtVoiceSession.sendTextOrStart(
ae);return}if(isBotDetectionActive()&&registerSendButtonSpam()>=8&&!await runSendSpamVerification()){
showToast("\u9001\u4FE1\u64CD\u4F5C\u304C\u901F\u3059\u304E\u308B\u305F\u3081\u3001\u78BA\u8A8D\u5F8C\u306B\u518D\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044\u3002",
"warning",!0);return}let n=null;if(isBotDetectionActive()){if(n=await getTurnstileToken(),!n&&!botDetectionVerified){
try{await runBotDetectionGate()}catch{}n=await getTurnstileToken()}if(!n&&!botDetectionVerified){showToast(
"\u5B89\u5168\u6027\u306E\u78BA\u8A8D\u3092\u5B8C\u4E86\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\u3002\u3057\u3070\u3089\u304F\u5F85\u3063\u3066\u304B\u3089\u518D\u9001\u4FE1\u3057\u3066\u304F\u3060\u3055\u3044\u3002",
"error",!0),botTelemetry.send(!0);return}n&&await verifyTurnstileOnServer(n)}const i=isIdeogramBackgroundRemoval(),
a=ideogramPromptForSend(get("prompt-input").value);if(pendingSlashCommand&&!i){const ae=pendingSlashCommand,
ye=a.trim(),Oe=get("model-select")?get("model-select").value:null;if(ae==="settings"){if(!ye){showToast(
"\u8A2D\u5B9A\u5909\u66F4\u306E\u6307\u793A\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044\uFF08\u4F8B: \u30C7\u30D5\u30A9\u30EB\u30C8\u30E2\u30C7\u30EB\u3092gemini-2.5-flash\u306B\uFF09",
"info"),get("prompt-input").focus();return}if(!Oe){showToast("\u30E2\u30C7\u30EB\u3092\u9078\u629E\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}get("prompt-input").value="",get("prompt-input").style.height="auto",await runAiSettingsCommand(
ye,Oe)}else executeMinimalSlashCommand(ae,ye)?(get("prompt-input").value="",get("prompt-input").style.
height="auto",hidePendingSlashCommandIndicator()):get("prompt-input").focus();return}const o=a.trim().
match(/^\/([a-z][\w-]*)(?:\s+(.*))?$/i);if(o&&minimalPromptMode&&MINIMAL_SLASH_COMMANDS.some(ae=>ae.
id===o[1].toLowerCase())){executeMinimalSlashCommand(o[1].toLowerCase(),o[2]||"")&&(hideSlashCommandSuggestions(),
get("prompt-input").value="",get("prompt-input").style.height="auto");return}const l=!!(get("enable-\
batch-mode")&&get("enable-batch-mode").checked);if(l&&codingModeEnabled){showToast("Batch API\u3067\u306FCodin\
g Mode\u3092\u5229\u7528\u3067\u304D\u307E\u305B\u3093\u3002Batch\u3092\u89E3\u9664\u3059\u308B\u304BCoding\u3092\u89E3\u9664\u3057\u3066\u304F\u3060\u3055\u3044\u3002",
"warning",!0);return}if(browserFastModeEnabled)if(l)setBrowserFastModeEnabled(!1);else{const ae=browserFastModeIneligibility(
a);if(!ae){try{await sendBrowserFastMessage(a,t)}catch(ye){showToast(`\u9AD8\u901F\u30E2\u30FC\u30C9: ${ye.
message||"\u958B\u59CB\u6E96\u5099\u306B\u5931\u6557\u3057\u307E\u3057\u305F"}`,"error",!0)}return}if(showToast(
`\u9AD8\u901F\u30E2\u30FC\u30C9\u6761\u4EF6\u5916: ${ae}\u3002\u901A\u5E38\u30E2\u30FC\u30C9\u3078\u5207\u308A\u66FF\u3048\u307E\u3059\u3002`,
"warning",!0),browserFastLocalFiles.size)try{await uploadBrowserFastLocalFiles()}catch(ye){showToast(
ye.message||"\u901A\u5E38\u30E2\u30FC\u30C9\u7528\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0);return}return setBrowserFastModeEnabled(!1),sendMessage()}a.trim()&&(promptHistory.length===
0||promptHistory[0]!==a)&&(promptHistory.unshift(a),promptHistory.length>100&&promptHistory.pop()),historyIndex=
-1,tempPrompt="";const c=collectAttachmentItemsForSend(),d=c.map(ae=>ae.path),m=c.filter(ae=>normalizeAttachmentSource(
ae.source)==="upload").map(ae=>ae.path),g=getModelMediaSupport(get("model-select").value),b=d.some(ae=>isAudioPath(
ae)),y=d.some(ae=>isVideoPath(ae)),w=(get("model-select").value||"").toLowerCase(),x=get("enable-pyt\
hon"),k=!!(x&&x.checked);if(b&&!g.audio||y&&!g.video){showToast("\u3053\u306E\u30E2\u30C7\u30EB\u306F\u97F3\u58F0/\u52D5\u753B\u5165\u529B\u306B\u5BFE\u5FDC\u3057\u3066\u3044\u307E\u305B\u3093",
"error",!0),purgeUnsupportedAttachments(!0);return}if(!a.trim()&&d.length===0)return;if(isMistralOcrModel(
w)){const ae=/https?:\/\/\S+/i.test(a);if(d.filter(Oe=>isAudioPath(Oe)||isVideoPath(Oe)).length){showToast(
"Mistral OCR \u306F\u97F3\u58F0\u30FB\u52D5\u753B\u306B\u5BFE\u5FDC\u3057\u3066\u3044\u307E\u305B\u3093\u3002PDF / \u753B\u50CF / DOCX / PPTX \u3092\u6DFB\u4ED8\u3057\u3066\u304F\u3060\u3055\u3044\u3002",
"error",!0);return}if(!d.length&&!ae){showToast("Mistral OCR \u306F\u6587\u66F8\u5C02\u7528\u3067\u3059\u3002PDF\u30FB\u753B\u50CF\u30FBDOCX\u30FBPPTX \u3092\u6DFB\u4ED8\u3059\u308B\u304B\u3001\u516C\u958BURL\u3092\u5165\
\u529B\u3057\u3066\u304F\u3060\u3055\u3044\u3002","error",!0);return}}const S=a.trim();if(/^\/settings(?:\s|$)/i.
test(S)&&isMistralOcrModel()){showToast("Mistral OCR \u306F\u8A2D\u5B9A\u5909\u66F4\u30B3\u30DE\u30F3\u30C9\u306B\u4F7F\u3048\u307E\u305B\u3093\u3002\u30C1\u30E3\u30C3\u30C8\u30E2\u30C7\u30EB\u3092\u9078\u3093\u3067\u304F\u3060\u3055\u3044\u3002",
"error",!0);return}if(/^\/settings(?:\s|$)/i.test(S)){const ae=S.replace(/^\/settings\s*/i,"").trim();
if(!ae){showToast("\u4F7F\u3044\u65B9: /settings \u30C7\u30D5\u30A9\u30EB\u30C8\u30E2\u30C7\u30EB\u3092 gemini-2.5-flash \u306B\u5909\u66F4\u3057\u3066 thinking \u3092\u30AA\u30F3\u306B",
"info");const Oe=get("prompt-input");Oe.value="/settings ";const He=extractSlashCommandToken(Oe.value);
lastSlashFilter=He,showSlashCommandSuggestions(He),Oe.focus();return}const ye=get("model-select")?get(
"model-select").value:null;if(!ye){showToast("\u30E2\u30C7\u30EB\u304C\u9078\u629E\u3055\u308C\u3066\u3044\u307E\u305B\u3093",
"error",!0);return}get("prompt-input").value="",get("prompt-input").style.height="auto",await runAiSettingsCommand(
ae,ye);return}if(isGeminiLocalPythonMode(w,b,y,k)&&!await confirmGeminiLocalPythonSwitch())return;let C=null,
E=[];if(codingModeEnabled){const ae=collectCodingCandidates(a),ye=ae.filter(we=>we.prompt_source),Oe=ae.
filter(we=>!we.prompt_source),He=ye.reduce((we,Fe)=>we+String(Fe.code||"").length,0);if(He>3e5){showToast(
"\u5165\u529B\u5185\u306E\u7DE8\u96C6\u5019\u88DC\u30B3\u30FC\u30C9\u5408\u8A08\u304C\u5927\u304D\u3059\u304E\u307E\u3059\uFF08\u4E0A\u9650300,000\u6587\u5B57\uFF09",
"error",!0);return}let gt=3e5-He;const Ze=[];for(let we=Oe.length-1;we>=0;we--){const Fe=String(Oe[we].
code||"").length;Fe>gt||(Ze.unshift(Oe[we]),gt-=Fe)}E=codingTargetSelection?Ze.slice(-1):[...ye,...Ze];
const ht=ye.length?ye[ye.length-1]:null;if(C=codingTargetSelection?E[0]:ht||E[E.length-1]||null,codingModeEffective=
!!(C&&String(C.code||"").trim()),codingModeEffective&&C.code.length>3e5){showToast("\u7DE8\u96C6\u5BFE\u8C61\u30B3\u30FC\u30C9\u304C\u5927\u304D\u3059\u304E\u307E\u3059\uFF08\u4E0A\
\u9650300,000\u6587\u5B57\uFF09","error",!0);return}if(codingModeEffective){const we=String(((Xt=get(
"model-select"))==null?void 0:Xt.value)||"").toLowerCase();if(/(image|video|tts|audio|native-audio)/.
test(we)){showToast("Coding Mode\u3067\u306F\u30C6\u30AD\u30B9\u30C8\u751F\u6210\u30E2\u30C7\u30EB\u3092\u9078\u629E\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}}}const F=codingModeEnabled&&codingModeEffective;sendClientDebugLog("info",`Promp\
t send start: model=${get("model-select").value} thread=${currentThreadId||"-"} text_len=${a.length}\
 attachments=${d.length} search=${get("enable-search").checked}`);const H=a,J=hasMarkerHint()?MARKER_HINT_TEXT:
null,O=isIdeogramObjectRemoval(),j=isNanoBanana3MaskEnabled();if((isGptImageModel()||j)&&currentMaskImage&&
d.length===0){showToast("Mask \u306F\u753B\u50CF\u5165\u529B\u304C\u5FC5\u8981\u3067\u3059","error",
!0);return}if(O&&!currentMaskImage){showToast("Object Remover \u306B\u306F\u30DE\u30B9\u30AF\u753B\u50CF\u304C\u5FC5\u8981\u3067\u3059",
"error",!0);return}const L=userAutoScroll&&isChatNearBottom();L||pauseChatAutoScroll();const P=editingMessageId,
R=promptSettingsBeforeEdit;promptSettingsBeforeEdit=null;const D=currentParentId,q=P!=null;P&&(editingMessageId=
null,setEditUi(!1)),playSendAnimation(),get("welcome-screen").classList.add("hidden");const I=[],G=r(
ae=>{if(ae==null)return;let ye=document.getElementById(`msg-${ae}`);for(;ye;)ye.classList&&ye.classList.
contains("message-group")&&(I.push({node:ye,prevDisplay:ye.style.display}),ye.style.display="none"),
ye=ye.nextElementSibling},"hideRenderedBranchFrom"),X=r(()=>{I.forEach(({node:ae,prevDisplay:ye})=>{
ae&&(ae.style.display=ye||"")}),I.length=0},"restoreHiddenBranch");P&&G(P);const U=Date.now(),V=isGptImageModel()||
O||j?currentMaskImage:null,re=renderMessage(U,"user",H,JSON.stringify(d),null,null,null,!1,currentQuote,
null,null,null,null,null,null,null,L,D,activeSkill?activeSkill.name:null,null,V);let Q=!1;const te=/(https?:\/\/)?(x\.com|twitter\.com)\//i,
fe=!i&&(te.test(H||"")||te.test(currentQuote||"")),ce="grok-4-fast-reasoning",se=r(()=>{get("enable-\
search").checked=!0,get("model-select").value!==ce&&selectModelById(ce)},"applyXLinkAuto");if(fe&&!isMistralOcrModel()&&
!get("enable-search").checked)if(autoSearchOnLinks)se();else{const ae=get("auto-search-banner"),ye=get(
"auto-search-on-btn"),Oe=get("auto-search-off-btn"),He=get("auto-search-remember");ae&&ye&&Oe&&(He&&
(He.checked=!1),await new Promise(gt=>{ae.classList.remove("hidden");const Ze=r(ht=>{ae.classList.add(
"hidden"),ye.onclick=null,Oe.onclick=null,gt(ht)},"cleanup");ye.onclick=()=>Ze("enable"),Oe.onclick=
()=>Ze("disable")}).then(async gt=>{gt==="enable"?(se(),He&&He.checked&&(autoSearchOnLinks=!0,await apiFetch(
CHAT_CONFIG.urls.handleSettings,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.
stringify({auto_search_on_links:!0})}))):Q=!0}))}const pe=String(get("reasoning-effort").value||"").
toLowerCase(),de=String(get("model-select").value||"").toLowerCase().includes("deepseek")&&pe==="non\
e",he={client_request_id:createClientRequestId(),client_platform:"Web",deepseek_language:(document.documentElement.
lang||navigator.language||"").toLowerCase().startsWith("ja")?"\u65E5\u672C\u8A9E":(document.documentElement.
lang||navigator.language||"").toLowerCase().startsWith("zh")?"\u4E2D\u6587":"English",thread_id:currentThreadId,
message:H,model:get("model-select").value,image_urls:d,image_items:c,uploaded_image_urls:m,temporary_chat:temporaryChatEnabled,
enable_search:get("enable-search").checked,gemini_free_tier:!!(get("enable-gemini-free-tier")&&get("\
enable-gemini-free-tier").checked),gemini_flex:!!(get("enable-gemini-flex")&&get("enable-gemini-flex").
checked),enable_url_context:get("enable-url-context")?get("enable-url-context").checked:!1,enable_maps:get(
"enable-maps")?get("enable-maps").checked:!1,enable_python:get("enable-python").checked,enable_mcp:isMcpEnabledForSend(),
enable_skills:get("enable-skills")?get("enable-skills").checked:!0,enable_file_creation:get("enable-\
file-creation")?get("enable-file-creation").checked:!0,enable_thinking:de?!1:get("enable-thinking").
checked,thinking_level:get("thinking-level").value,thinking_budget:get("thinking-budget")?get("think\
ing-budget").value:null,reasoning_effort:get("reasoning-effort").value,enable_system_prompt:get("ena\
ble-sys-prompt").checked,enable_prompt_caching:get("enable-prompt-cache")?get("enable-prompt-cache").
checked:!1,marker_system_prompt:J,safety_setting:get("safety-setting").value,tts_voice:isTtsModel()&&
get("tts-voice")?get("tts-voice").value:null,tts_voice_custom:isTtsModel()&&get("tts-voice-custom")?
get("tts-voice-custom").value:null,tts_language:isTtsModel()&&get("tts-language")?get("tts-language").
value:null,tts_style:isTtsModel()&&get("tts-style")&&get("tts-style-wrap")&&!get("tts-style-wrap").classList.
contains("hidden")?get("tts-style").value:null,tts_speed:isTtsModel()&&get("tts-speed")?get("tts-spe\
ed").value:null,image_size:isGptImageModel()&&get("gpt-image-size")?get("gpt-image-size").value:null,
image_quality:isGptImageModel()&&get("gpt-image-quality")?get("gpt-image-quality").value:null,image_complexity:isGptImageModel()&&
get("gpt-image-complexity")?get("gpt-image-complexity").value:null,image_format:isGptImageModel()&&get(
"gpt-image-format")?get("gpt-image-format").value:null,image_compression:isGptImageModel()&&get("gpt\
-image-compression")?get("gpt-image-compression").value:null,image_frame_count:isGptImageModel()&&get(
"gpt-image-frame-count")?get("gpt-image-frame-count").value:null,image_frame_duration_ms:isGptImageModel()&&
get("gpt-image-frame-duration")?get("gpt-image-frame-duration").value:null,image_mask:V,gemini_image_aspect:isGeminiImageModel()&&
get("gemini-image-aspect")?get("gemini-image-aspect").value:null,gemini_image_size:isGeminiImageModel()&&
get("gemini-image-size")?get("gemini-image-size").value:null,gemini_image_background:isNanoBanana3Model()&&
get("gemini-image-background")?get("gemini-image-background").value:null,gemini_image_format:isNanoBanana3Model()&&
get("gemini-image-format")?get("gemini-image-format").value:null,gemini_image_task:isNanoBanana3Model()&&
get("gemini-image-task")?get("gemini-image-task").value:null,gemini_image_custom_size:isNanoBanana3Model()&&
get("gemini-image-custom-size")?get("gemini-image-custom-size").value:null,gemini_image_search:isGeminiImageSearchModel()&&
get("gemini-image-search")?get("gemini-image-search").checked:!1,gemini_person_generation:isNanoBanana3Model()&&
get("gemini-image-person-generation")?get("gemini-image-person-generation").value:null,grok_image_aspect:isGrokImageModel()&&
get("grok-image-aspect")?get("grok-image-aspect").value:null,grok_image_resolution:isGrokImageModel()&&
get("grok-image-resolution")?get("grok-image-resolution").value:null,grok_image_quality:isGrokImageModel()&&
get("grok-image-quality")?get("grok-image-quality").value:null,grok_image_format:isGrokImageModel()&&
get("grok-image-format")?get("grok-image-format").value:null,grok_image_count:isGrokImageModel()&&get(
"grok-image-count")?get("grok-image-count").value:null,ideogram_operation:isIdeogramModel()&&get("id\
eogram-image-operation")?get("ideogram-image-operation").value:null,ideogram_aspect:isIdeogramModel()&&
get("ideogram-image-aspect")?get("ideogram-image-aspect").value:null,ideogram_resolution:isIdeogramModel()&&
get("ideogram-image-resolution")?get("ideogram-image-resolution").value:null,ideogram_quality:isIdeogramModel()&&
get("ideogram-image-quality")?get("ideogram-image-quality").value:null,ideogram_speed:isIdeogramModel()&&
get("ideogram-image-speed")?get("ideogram-image-speed").value:null,ideogram_magic_prompt:isIdeogramModel()&&
get("ideogram-image-magic")?get("ideogram-image-magic").value:null,ideogram_style_type:isIdeogramModel()&&
get("ideogram-image-style")?get("ideogram-image-style").value:null,ideogram_negative_prompt:isIdeogramModel()&&
get("ideogram-image-negative")?get("ideogram-image-negative").value:null,ideogram_count:isIdeogramModel()&&
get("ideogram-image-count")?get("ideogram-image-count").value:null,ideogram_seed:isIdeogramModel()&&
get("ideogram-image-seed")?get("ideogram-image-seed").value:null,...collectSarashinaPayload(),xai_temperature:get(
"xai-temperature")?get("xai-temperature").value:null,xai_top_p:get("xai-top-p")?get("xai-top-p").value:
null,xai_max_completion_tokens:get("xai-max-completion-tokens")?get("xai-max-completion-tokens").value:
null,xai_seed:get("xai-seed")?get("xai-seed").value:null,xai_presence_penalty:get("xai-presence-pena\
lty")?get("xai-presence-penalty").value:null,xai_frequency_penalty:get("xai-frequency-penalty")?get(
"xai-frequency-penalty").value:null,xai_stop:get("xai-stop")?get("xai-stop").value:null,xai_response_format:get(
"xai-response-format")?get("xai-response-format").value:null,xai_tool_choice:get("xai-tool-choice")?
get("xai-tool-choice").value:null,xai_parallel_tool_calls:get("xai-parallel-tool-calls")?get("xai-pa\
rallel-tool-calls").checked:!0,xai_logprobs:get("xai-logprobs")?get("xai-logprobs").checked:!1,xai_top_logprobs:get(
"xai-top-logprobs")?get("xai-top-logprobs").value:null,grok_video_duration:isGrokVideoModel()&&get("\
grok-video-duration")?get("grok-video-duration").value:null,grok_video_aspect:isGrokVideoModel()&&get(
"grok-video-aspect")?get("grok-video-aspect").value:null,grok_video_resolution:isGrokVideoModel()&&get(
"grok-video-resolution")?get("grok-video-resolution").value:null,gemini_video_duration:isGeminiVideoModel()&&
get("gemini-video-duration")?get("gemini-video-duration").value:null,gemini_video_aspect:isGeminiVideoModel()&&
get("gemini-video-aspect")?get("gemini-video-aspect").value:null,gemini_video_resolution:isGeminiVideoModel()&&
get("gemini-video-resolution")?get("gemini-video-resolution").value:null,music_instrumental:isGeminiMusicModel()&&
get("music-instrumental")?get("music-instrumental").checked:!1,ocr_table_format:isMistralOcrModel()&&
get("ocr-table-format")?get("ocr-table-format").value:null,ocr_extract_header:isMistralOcrModel()&&get(
"ocr-extract-header")?get("ocr-extract-header").checked:!1,ocr_extract_footer:isMistralOcrModel()&&get(
"ocr-extract-footer")?get("ocr-extract-footer").checked:!1,ocr_include_blocks:isMistralOcrModel()&&get(
"ocr-include-blocks")?get("ocr-include-blocks").checked:!1,ocr_include_image_base64:isMistralOcrModel()&&
get("ocr-include-images")?get("ocr-include-images").checked:!0,ocr_pages:isMistralOcrModel()&&get("o\
cr-pages")?get("ocr-pages").value:null,transcription_language_codes:[],transcription_custom_vocabulary:[],
transcription_mode:"verbatim",transcription_diarization:!1,transcription_word_timestamps:!1,quote_text:currentQuote,
quote_message_id:currentQuote?currentQuoteMessageId:null,parent_id:D,parent_id_explicit:q,disable_auto_search:Q,
image_vision_model:currentVisionModel||null,coding_mode:F,coding_target:F?{id:C.candidate_id,code:C.
prompt_source?null:C.code,language:C.language||"text",key:C.key||null,message_id:C.message_id||null,
source:C.prompt_source?"prompt":"history",explicit:C.explicit===!0}:null,coding_candidates:F?E.map(ae=>({
id:ae.candidate_id,source:ae.prompt_source?"prompt":"history",prompt_index:ae.prompt_source?ae.prompt_index:
null,code:ae.prompt_source?null:ae.code,language:ae.language||"text",explicit:ae.explicit===!0})):[],
batch_mode:l,canvas_mode:!!canvasModeEnabled,math_steps:typeof window.collectMathStepsSendOption=="f\
unction"?window.collectMathStepsSendOption():!1,project_id:!currentThreadId&&typeof window.getActiveProjectId==
"function"?window.getActiveProjectId():null};typeof window.hideProjectViewForChat=="function"&&window.
hideProjectViewForChat(),n&&(he.turnstile_token=n);const _e=get("thread-custom-instruction");_e&&(he.
thread_custom_instruction=_e.value||""),activeSkill?(he.system_prompt=activeSkill.instruction,he.enable_system_prompt=
!0,he.skill_uuid=activeSkill.uuid):he.skill_uuid=null;const ke=takePromptForSend(e.animate!==!1),We=animatePromptToMessage(
re,ke,L&&e.animate!==!1);setSendBtnToStopMode();const Se="ai-"+Date.now(),Ke=String(he.model||"").toLowerCase(),
ve=!!he.enable_thinking||!!pe&&pe!=="none",Ce=Ke.includes("gemini")||Ke.includes("o1")||Ke.includes(
"o3")||Ke.includes("gpt-5")||Ke.includes("reasoning")&&!Ke.includes("non-reasoning"),$e=ve&&Ce;let et=buildPendingSkeletonHtml(
he.model,"API\u306B\u9001\u4FE1\u4E2D...");get("chat-container").insertAdjacentHTML("beforeend",`<di\
v class="flex justify-start mb-4 ai-pending-row fade-in"><div id="${Se}" class="message-bubble ai-pe\
nding-bubble bg-gray-700 text-white p-4 rounded-2xl rounded-tl-none shadow-md relative">${et}</div><\
/div>`),L&&resumeChatAutoScroll();const oe=get(Se),De=l?null:startPendingElapsed(oe,t);activeStreamingBubbleId=
Se,canvasModeEnabled&&resetCanvasPreviewPanel();let tt=null;const _t=r(ae=>!$e||!oe?null:((!tt||!oe.
contains(tt))&&(tt=oe.querySelector(".thought-content")),tt||(oe.insertAdjacentHTML("afterbegin",'<d\
iv class="thought-container"><div class="thought-header thinking-shimmer" onclick="toggleThinking(th\
is)"><i class="fas fa-brain text-purple-400"></i> Thinking Process</div><div class="thought-content \
collapsed" data-placeholder="1"></div></div>'),tt=oe.querySelector(".thought-content")),tt&&(tt.setAttribute(
"data-placeholder","1"),tt.textContent=ae||"\u63A8\u8AD6\u30D7\u30ED\u30BB\u30B9\u3092\u6E96\u5099\u4E2D..."),
tt),"ensureThoughtPlaceholder");$e&&_t("\u63A8\u8AD6\u30D7\u30ED\u30BB\u30B9\u3092\u6E96\u5099\u4E2D..."),
abortController=new AbortController;const qe=currentThreadId,ot=nowPerfMs(),Re=Date.now();let yt=!1,
$t=!1,Pt=!1,Xe=null,vt=null,Be=null,wt=currentThreadId!=null&&currentThreadId!==""?String(currentThreadId):
null;const mt=r((ae,ye)=>{if(!ye||ae==="status"&&yt||ae==="thought"&&$t||ae==="content"&&Pt)return;const Oe=Math.
max(0,nowPerfMs()-ot);ae==="status"?Xe=Oe:ae==="thought"?vt=Oe:ae==="content"&&(Be=Oe),reportFirstTokenLatency(
{latency_seconds:Oe/1e3,latency_ms:Oe,thread_id:wt||currentThreadId,job_id:currentJobId,model:he.model,
first_event_type:ae,client_sent_at_ms:Re}),ae==="status"?yt=!0:ae==="thought"?$t=!0:ae==="content"&&
(Pt=!0)},"maybeReportFirstEventLatency"),rt=window.ProgressSpinner?window.ProgressSpinner.startFlow(
"chat"):null;let It=!1,Kt=!1,Dt=null,jt=null,Wt=!1;try{he.thread_id&&activeSkill&&(threadSkillMap[he.
thread_id]=activeSkill,pendingSkillForNewThread=null);const ae=await fetchChatStreamWithUnavailableRetry(
CHAT_CONFIG.urls.chatStream,manualSpinnerRequestOptions({method:"POST",headers:{"Content-Type":"appl\
ication/json"},body:JSON.stringify(he),signal:abortController.signal}),oe);if(sendClientDebugLog("in\
fo",`Prompt stream response status: ${ae.status}`),!ae.ok){const ze=await ae.json().catch(()=>({})),
Je=new Error(ze.error||`HTTP ${ae.status}`);throw Je.serverCode=ze.code||null,Je.serverModel=ze.model||
he.model,Je.acceptedJobId=ze.job_id||null,Je.acceptedThreadId=ze.thread_id||null,Je}It=!0,window.ConnectionMonitor&&
(Wt=!0,window.ConnectionMonitor.operationStarted()),rt&&rt.setPhase("waiting"),ke.accept(),codingModeEnabled&&
syncCodingModeUi(!0,{persist:!1});const ye=r(()=>{if(!oe)return;const ze=oe.querySelector(".content-\
area");if(ze&&ze.getAttribute("data-api-accepted")!=="1"&&(ze.setAttribute("data-api-accepted","1"),
!updatePendingSkeletonStatus(oe,"\u63A5\u7D9A\u3057\u307E\u3057\u305F\u3002\u5FDC\u7B54\u3092\u5F85\u3063\u3066\u3044\u307E\u3059...",
"\u5FDC\u7B54\u958B\u59CB\u307E\u3067\u306E\u72B6\u6CC1\u3092\u8868\u793A\u3057\u3066\u3044\u307E\u3059"))){
ze.outerHTML=buildPendingSkeletonHtml(he.model,"\u63A5\u7D9A\u3057\u307E\u3057\u305F\u3002\u5FDC\u7B54\u3092\u5F85\u3063\u3066\u3044\u307E\u3059...");
const Je=oe.querySelector(".content-area");Je&&Je.setAttribute("data-api-accepted","1"),updatePendingSkeletonStatus(
oe,"\u63A5\u7D9A\u3057\u307E\u3057\u305F\u3002\u5FDC\u7B54\u3092\u5F85\u3063\u3066\u3044\u307E\u3059...",
"\u5FDC\u7B54\u958B\u59CB\u307E\u3067\u306E\u72B6\u6CC1\u3092\u8868\u793A\u3057\u3066\u3044\u307E\u3059")}},
"markApiAccepted");ye(),(Ot=window.ActivityLog)==null||Ot.log("send.stream.start");let Oe=!1;const He=ae.
body.getReader(),gt=new TextDecoder;let Ze="",ht="",we="",Fe=!0,Ye=null,Ue=null,pt=null,kt=!1;const Lt={};
let Mt=0,vn=!1;for(;!vn;){const{done:ze,value:Je}=await He.read();if(!ze&&!Oe&&(Oe=!0,(Nt=window.ActivityLog)==
null||Nt.log("send.stream.first")),ze&&((Ht=window.ActivityLog)==null||Ht.log("send.stream.done")),ze)
break;window.ConnectionMonitor&&window.ConnectionMonitor.reportActivity(),rt&&rt.setPhase("receiving"),
Ze+=gt.decode(Je,{stream:!0});let xt=Ze.split(`
`);Ze=xt.pop();let Rt=!1,wn=!1;for(let Qt of xt)if(Qt.trim())try{const Ee=JSON.parse(Qt);if(Ee.type===
"thread_id"){ye();const Ne=Ee.content!==null&&Ee.content!==void 0?String(Ee.content):Ee.content;if(Ne){
if(wt=Ne,currentThreadId!==Ne){currentThreadId=Ne;const dt="/c/"+Ne;(location.pathname==="/"||location.
pathname.startsWith("/c/"))&&location.pathname!==dt&&history.pushState({},"",dt)}activeSkill&&(threadSkillMap[Ne]=
activeSkill,pendingSkillForNewThread=null),ensureTemporaryChatHeartbeat(!0)}continue}if(Ee.type==="j\
ob_id"){ye(),currentJobId=Ee.content,oe&&oe.setAttribute("data-job-id",String(currentJobId||"")),l&&
showToast("Batch\u767B\u9332","info");continue}if(Ee.type==="search_status"){pt=updateSearchBox(oe,pt,
Ee.content);continue}if(Ee.type==="mcp"){handleMcpStreamEvent(oe,Ee.content||{});continue}if(Ee.type===
"mcp_decision_request"){openMcpDecisionModal(Ee.content||{});continue}if(Ee.type==="status"){ye();const Ne=Ee.
content===null||Ee.content===void 0?"":String(Ee.content);if(mt("status",!!Ne),Fe&&oe){const dt=Ne||
"\u30E2\u30C7\u30EB\u51E6\u7406\u4E2D...";if(!updatePendingSkeletonStatus(oe,dt,"\u5FDC\u7B54\u958B\u59CB\u307E\u3067\u306E\u9032\u6357\u3092\u8868\u793A\u3057\u3066\u3044\u307E\u3059")){
const ft=oe.querySelector(".content-area");ft&&(ft.outerHTML=buildPendingSkeletonHtml(he.model,dt),updatePendingSkeletonStatus(
oe,dt,"\u5FDC\u7B54\u958B\u59CB\u307E\u3067\u306E\u9032\u6357\u3092\u8868\u793A\u3057\u3066\u3044\u307E\u3059"))}}
$e&&_t(Ne||"\u63A8\u8AD6\u30D7\u30ED\u30BB\u30B9\u3092\u6E96\u5099\u4E2D...");continue}if(Fe){beginPendingToStreamTransition(
oe);const Ne=oe.querySelector(".content-area");Ne&&(Ne.innerHTML=""),Fe=!1}if(Ee.type==="coding_diff")
appendCodingLiveDiff(oe,Ee.content||{}),mt("content",!0);else if(Ee.type==="thought"){if(Ye||(Ye=oe.
querySelector(".thought-content")),we+=Ee.content,mt("thought",!!Ee.content),!Ye){const Ne='<div cla\
ss="thought-container"><div class="thought-header" onclick="toggleThinking(this)"><i class="fas fa-b\
rain text-purple-400"></i> Thinking Process</div><div class="thought-content"></div></div>';pt?pt.insertAdjacentHTML(
"afterend",Ne):oe.insertAdjacentHTML("afterbegin",Ne),Ye=oe.querySelector(".thought-content")}if(Ye&&
Ye.getAttribute("data-placeholder")==="1"){if(Ye.textContent="",Ye.removeAttribute("data-placeholder"),
Ye){const Ne=Ye.parentElement.querySelector(".thought-header");Ne&&Ne.classList.remove("thinking-shi\
mmer")}we=Ee.content}Ye.classList.remove("collapsed"),wn=!0}else if(Ee.type==="image_analysis"){const Ne=Ee.
content===null||Ee.content===void 0?"":String(Ee.content);if(!oe)continue;let dt=oe.querySelector(".\
image-analysis-box");if(!dt){const lt='<div class="image-analysis-box mb-2 p-2 bg-blue-900/20 border\
 border-blue-500/30 rounded"><div class="text-[10px] text-blue-300 font-medium mb-1"><i class="fas f\
a-image mr-1"></i>Image Analysis</div><div class="image-analysis-text text-[11px] text-gray-300"></d\
iv></div>';pt?pt.insertAdjacentHTML("afterend",lt):oe.insertAdjacentHTML("afterbegin",lt),dt=oe.querySelector(
".image-analysis-box")}const ft=dt.querySelector(".image-analysis-text");ft&&(ft.textContent=Ne)}else if(Ee.
type==="python"){const Ne=Ee.content||{},dt=Ne.id||`py_${Date.now()}`;if(!Lt[dt]){const lt=`<div cla\
ss="code-wrapper python-box collapsed" data-py-id="${dt}" data-collapsed="true" data-code-key="${dt}\
"><div class="code-header"><span class="code-lang"><i class="fas fa-terminal"></i> Python Execution<\
/span><div class="code-actions"><button class="code-toggle" aria-expanded="false" title="\u5C55\u958B" aria-la\
bel="\u5C55\u958B"><i class="fas fa-chevron-down"></i></button><button class="copy-btn" data-copy="code" data-\
code="" title="\u30B3\u30FC\u30C9\u3092\u30B3\u30D4\u30FC" aria-label="\u30B3\u30FC\u30C9\u3092\u30B3\u30D4\u30FC"><i class="fas fa-copy"></i></button><button class="copy\
-btn" data-copy="output" data-code="" title="\u51FA\u529B\u3092\u30B3\u30D4\u30FC" aria-label="\u51FA\u529B\u3092\u30B3\u30D4\u30FC"><i class="fas fa-align-left\
"></i></button></div></div><div class="code-body"><div class="python-section"><div class="python-lab\
el">Code</div><pre><code class="hljs language-python python-code"></code></pre></div><div class="pyt\
hon-section"><div class="python-label">Output</div><pre><code class="hljs language-plaintext python-\
output"></code></pre></div></div></div>`;pt?pt.insertAdjacentHTML("afterend",lt):oe.insertAdjacentHTML(
"afterbegin",lt),Lt[dt]=oe.querySelector(`[data-py-id="${dt}"]`)}const ft=Lt[dt];if(ft){if(Ne.code!==
void 0){const lt=Ne.code==null?"":String(Ne.code),Zt=ft.querySelector(".python-code");Zt&&(Zt.textContent=
lt,Zt.removeAttribute("data-highlighted"),queueHighlight(ft,lt));const on=ft.querySelector('.copy-bt\
n[data-copy="code"]');on&&on.setAttribute("data-code",encodeURIComponent(lt).replace(/'/g,"%27"))}if(Ne.
output!==void 0){const lt=Ne.output==null?"":String(Ne.output),Zt=ft.querySelector(".python-output");
Zt&&(Zt.textContent=lt);const on=ft.querySelector('.copy-btn[data-copy="output"]');on&&on.setAttribute(
"data-code",encodeURIComponent(lt).replace(/'/g,"%27"))}}}else if(Ee.type==="content_replace")ht=Ee.
content===null||Ee.content===void 0?"":String(Ee.content),Ue||(Ue=oe.querySelector(".content-area")||
document.createElement("div"),Ue.className="prose prose-invert text-sm break-words",oe.contains(Ue)||
oe.appendChild(Ue)),Rt=!0;else if(Ee.type==="content"){const Ne=Ee.content===null||Ee.content===void 0?
"":String(Ee.content);ht+=Ne,/[`~]/.test(Ne)&&activateDeferredCodingModeFromStream(ht),Ue||(Ue=oe.querySelector(
".content-area")||document.createElement("div"),Ue.className="prose prose-invert text-sm break-words",
oe.contains(Ue)||oe.appendChild(Ue)),Rt=!0,mt("content",!!Ne)}else if(Ee.type==="error"){kt=!0,vn=!0,
oe.insertAdjacentHTML("beforeend",buildChatErrorBubbleHtml(Ee.content)),showToast(Ee.content||"Unkno\
wn error","error",!0);break}}catch{}if(wn&&Ye&&(Ye.textContent=we,userAutoScroll&&(Ye.scrollTop=Ye.scrollHeight)),
Rt&&Ue){const Qt=Date.now();if(Qt-Mt>100){const Ee=snapshotCodeCollapse(Ue);renderAiMarkdownInto(Ue,
ht,{incrementalMath:!0,streaming:!0,mathSteps:{jobId:currentJobId,streaming:!0}}),applyCodeCollapse(
Ue,Ee,!0),Mt=Qt}}scrollToBottom()}if(rt&&rt(),Ue){const ze=snapshotCodeCollapse(Ue);renderAiMarkdownInto(
Ue,ht,{incrementalMath:!0,streaming:!1,mathSteps:{jobId:currentJobId,streaming:!1}}),applyCodeCollapse(
Ue,ze,!0)}if(scrollToBottom(),vibrateHelper([100,50,100]),oe){queueHighlight(oe,ht);const ze=nowPerfMs()-
ot;enableLatencyMetrics&&reportFirstTokenLatency({is_total:!0,latency_seconds:ze/1e3,latency_ms:ze,thread_id:wt||
currentThreadId,job_id:currentJobId,model:he.model,client_sent_at_ms:Re,client_done_at_ms:Date.now()});
let Je=null;Xe!==null&&(Je=Xe),vt!==null&&(Je===null||vt<Je)&&(Je=vt),Be!==null&&(Je===null||Be<Je)&&
(Je=Be);const xt={total_ms:ze,first_response_ms:Je,phases:Je!==null?[{key:"generation",ms:Math.max(0,
ze-Je)}]:[],source:"client"};messageMeta[Se]=Object.assign(messageMeta[Se]||{},{role:"assistant",model:he.
model,processing_time:xt});const Rt=oe.querySelector(".processing-time-row");Rt&&Rt.remove(),oe.insertAdjacentHTML(
"beforeend",buildProcessingTimeHtml(Se,xt))}editingMessageId=null,setEditUi(!1),oe&&oe.querySelectorAll(
".thought-content").forEach(Je=>Je.classList.add("collapsed")),await loadMessages(currentThreadId,{preserveDraft:!0,
silent:!0,forceLatestLeaf:!!P}),!kt&&codingModeEnabled&&(codingTargetSelection=null,syncCodingModeUi(
!0,{persist:!1})),userAutoScroll&&scrollToBottom();const zt=typeof currentThreadTitle=="string"?currentThreadTitle.
trim():"";if(!zt||zt==="New Chat"||zt==="No Title"||zt==="\u65B0\u3057\u3044\u30C1\u30E3\u30C3\u30C8"){
const ze=currentThreadId,Je=get("model-select");apiFetch("/api/generate_title",{method:"POST",headers:{
"Content-Type":"application/json"},body:JSON.stringify({thread_id:ze,model_id:Je?Je.value:""})}).then(
xt=>xt.json()).then(xt=>{xt&&xt.title&&(currentThreadId===ze&&(document.title=xt.title+" - AI Chat",
setCurrentChatHeaderTitle(xt.title)),loadThreads())})}else loadThreads(!1)}catch(ae){(Yt=window.ActivityLog)==
null||Yt.log(ae.name==="AbortError"?"send.cancelled":"send.error"),We();let ye=!1;const Oe=ae.name===
"AbortError"&&isManualStopAbortForThread(qe);if(ae.name==="AbortError"&&!Oe&&(ye=await syncThreadAfterAbortedStream(
qe,{retries:2,retryDelayMs:180,notifyOnFailure:!0})),sendClientDebugLog("error",`Prompt send error: ${ae.
message}`),!It){re&&re.remove();const He=oe&&oe.closest(".fade-in");He&&He.remove(),delete messageStore[U],
delete messageMeta[U]}if(ae.serverCode==="request_already_accepted"&&ae.acceptedJobId&&ae.acceptedThreadId)
It=!0,Dt={job_id:ae.acceptedJobId,thread_id:String(ae.acceptedThreadId),model:he.model,pendingStartedAt:l?
null:t},ke.accept();else if(It&&!Oe)jt={job_id:normalizeJobIdForUi(currentJobId),thread_id:currentThreadId!=
null?String(currentThreadId):null,model:he.model,pendingStartedAt:l?null:t},window.ConnectionMonitor.
setUnavailable("offline"),showToast("\u56DE\u7B54\u3078\u306E\u63A5\u7D9A\u304C\u5207\u308C\u307E\u3057\u305F\u3002\u30D0\u30C3\u30AF\u30B0\u30E9\u30A6\u30F3\u30C9\u51E6\u7406\u3078\u81EA\u52D5\u518D\u63A5\u7D9A\u3057\u307E\u3059\u3002",
"warning",!1);else if(ae.serverCode==="turnstile_required"){const He=await getTurnstileToken();He?(await verifyTurnstileOnServer(
He,!0),showToast("\u5B89\u5168\u6027\u306E\u78BA\u8A8D\u3092\u5B8C\u4E86\u3057\u307E\u3057\u305F\u3002\u3082\u3046\u4E00\u5EA6\u9001\u4FE1\u3057\u3066\u304F\u3060\u3055\u3044\u3002",
"warning",!1)):showToast("\u5B89\u5168\u6027\u306E\u78BA\u8A8D\u3092\u5B8C\u4E86\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\u3002\u3057\u3070\u3089\u304F\u5F85\u3063\u3066\u304B\u3089\u518D\u9001\u4FE1\u3057\u3066\u304F\u3060\u3055\u3044\u3002",
"error",!0)}else if(ae.serverCode==="api_key_missing"){const He=ae.serverModel||he.model,gt=await showApiKeyRequiredModalAsync(
He);gt==="set"?Kt=!0:gt==="switch"?showModal("model-modal"):showToast(ae.message||`${getModelNameById(
He)} \u306EAPI\u30AD\u30FC\u304C\u8A2D\u5B9A\u3055\u308C\u3066\u3044\u307E\u305B\u3093`,"error",!0)}else if(ae.
name!=="AbortError"){const He="Connection Error: "+ae.message;showToast(He,"error",!0)}if(!It){const He=P&&
ke.canRetry()&&!editingMessageId;ke.restore(),He&&(editingMessageId=P,currentParentId=D,promptSettingsBeforeEdit=
R,setEditUi(!0))}P&&!ye&&X()}finally{De&&De(),Wt&&window.ConnectionMonitor&&window.ConnectionMonitor.
operationEnded(),rt&&rt(),setSendBtnToSendMode(),updateFilePreview(),activeStreamingBubbleId===Se&&(activeStreamingBubbleId=
null),abortController=null,currentJobId=null,setEditUi(!!editingMessageId)}if(Dt){const ae=currentThreadId!=
null?String(currentThreadId):null;currentThreadId=Dt.thread_id;const ye="/c/"+currentThreadId;return(ae!==
currentThreadId||location.pathname!==ye)&&(location.pathname==="/"||location.pathname.startsWith("/c\
/"))&&location.pathname!==ye&&history.pushState({},"",ye),reconnectPendingStreamUntilAvailable(Dt,currentThreadId)}
if(jt&&jt.thread_id)return reconnectPendingStreamUntilAvailable(jt,jt.thread_id);if(Kt&&ke.canRetry())
return sendMessageLogged({animate:!1})}r(sendMessageLogged,"sendMessageLogged");async function resumePendingStream(e){
var P,R,D,q;if(abortController||!e||!e.job_id||!currentThreadId||isPendingJobSuppressed(e.job_id))return;
const t=e.job_id,n=`pending-${t}`,i=e&&e.model?String(e.model):"";get(n)||renderPendingMessage(get("\
chat-container"),!0,!0,n,i);const a=get(n);if(!a)return;if(activeStreamingBubbleId=n,a.classList.add(
"ai-pending-bubble"),!a.querySelector(".content-area.skeleton-pending")){const I=a.querySelector(".c\
ontent-area");I?I.outerHTML=buildPendingSkeletonHtml(i,"\u56DE\u7B54\u3092\u751F\u6210\u4E2D..."):a.
insertAdjacentHTML("afterbegin",buildPendingSkeletonHtml(i,"\u56DE\u7B54\u3092\u751F\u6210\u4E2D..."))}
const o=startPendingElapsed(a,e.pendingStartedAt);currentJobId=t,a&&a.setAttribute("data-job-id",String(
t||"")),setSendBtnToStopMode(),resumeChatAutoScroll(),canvasModeEnabled&&resetCanvasPreviewPanel(),abortController=
new AbortController;const l=currentThreadId,c=i.toLowerCase(),d=c.includes("gemini")||c.includes("o1")||
c.includes("o3")||c.includes("gpt-5")||c.includes("reasoning")&&!c.includes("non-reasoning");let m=null;
const g=r(I=>!d||!a?null:((!m||!a.contains(m))&&(m=a.querySelector(".thought-content")),m||(a.insertAdjacentHTML(
"afterbegin",'<div class="thought-container"><div class="thought-header thinking-shimmer" onclick="t\
oggleThinking(this)"><i class="fas fa-brain text-purple-400"></i> Thinking Process</div><div class="\
thought-content collapsed" data-placeholder="1"></div></div>'),m=a.querySelector(".thought-content")),
m&&(m.setAttribute("data-placeholder","1"),m.textContent=I||"\u63A8\u8AD6\u30D7\u30ED\u30BB\u30B9\u3092\u6E96\u5099\u4E2D..."),
m),"ensureThoughtPlaceholder");d&&g("\u63A8\u8AD6\u30D7\u30ED\u30BB\u30B9\u3092\u6E96\u5099\u4E2D...");
let b="",y="",w="",x=!0,k=null,S=null,C=null,E=!1;const F={};let H=0,J=!1;const O=window.ProgressSpinner?
window.ProgressSpinner.startFlow("chatResume"):null;let j=!1,L=!1;try{const I=await apiFetch("/chat_\
stream_resume",manualSpinnerRequestOptions({method:"POST",headers:{"Content-Type":"application/json"},
body:JSON.stringify({thread_id:currentThreadId,job_id:t,turnstile_token:botTurnstileTokenForRequest()}),
signal:abortController.signal}));if(!I.ok)throw new Error(`Resume failed (${I.status})`);window.ConnectionMonitor&&
(L=!0,window.ConnectionMonitor.operationStarted()),O&&O.setPhase("waiting"),(P=window.ActivityLog)==
null||P.log("send.stream.start");let G=!1;const X=I.body.getReader(),U=new TextDecoder;for(;!J;){const{
done:V,value:re}=await X.read();if(!V&&!G&&(G=!0,(R=window.ActivityLog)==null||R.log("send.stream.fi\
rst")),V&&((D=window.ActivityLog)==null||D.log("send.stream.done")),V)break;window.ConnectionMonitor&&
window.ConnectionMonitor.reportActivity(),O&&O.setPhase("receiving"),b+=U.decode(re,{stream:!0});let Q=b.
split(`
`);b=Q.pop();let te=!1,fe=!1;for(let ce of Q)if(ce.trim())try{const se=JSON.parse(ce);if(se.type==="\
job_id"){currentJobId=se.content||t,a&&a.setAttribute("data-job-id",String(currentJobId||""));continue}
if(se.type==="search_status"){C=updateSearchBox(a,C,se.content);continue}if(se.type==="mcp"){handleMcpStreamEvent(
a,se.content||{});continue}if(se.type==="mcp_decision_request"){openMcpDecisionModal(se.content||{});
continue}if(se.type==="status"){const pe=se.content===null||se.content===void 0?"":String(se.content);
if(x&&a){const de=pe||"\u30E2\u30C7\u30EB\u51E6\u7406\u4E2D...";if(!updatePendingSkeletonStatus(a,de,
"\u5FDC\u7B54\u958B\u59CB\u307E\u3067\u306E\u9032\u6357\u3092\u8868\u793A\u3057\u3066\u3044\u307E\u3059")){
const he=a.querySelector(".content-area");he&&(he.outerHTML=buildPendingSkeletonHtml(i,de),updatePendingSkeletonStatus(
a,de,"\u5FDC\u7B54\u958B\u59CB\u307E\u3067\u306E\u9032\u6357\u3092\u8868\u793A\u3057\u3066\u3044\u307E\u3059"))}}
d&&g(pe||"\u63A8\u8AD6\u30D7\u30ED\u30BB\u30B9\u3092\u6E96\u5099\u4E2D...");continue}if(x){beginPendingToStreamTransition(
a);const pe=a.querySelector(".content-area");pe&&(pe.innerHTML=""),x=!1}if(se.type==="coding_diff")appendCodingLiveDiff(
a,se.content||{});else if(se.type==="thought"){if(k||(k=a.querySelector(".thought-content")),w+=se.content,
!k){const pe='<div class="thought-container"><div class="thought-header" onclick="toggleThinking(thi\
s)"><i class="fas fa-brain text-purple-400"></i> Thinking Process</div><div class="thought-content">\
</div></div>';C?C.insertAdjacentHTML("afterend",pe):a.insertAdjacentHTML("afterbegin",pe),k=a.querySelector(
".thought-content")}if(k&&k.getAttribute("data-placeholder")==="1"){if(k.textContent="",k.removeAttribute(
"data-placeholder"),k){const pe=k.parentElement.querySelector(".thought-header");pe&&pe.classList.remove(
"thinking-shimmer")}w=se.content}k.classList.remove("collapsed"),fe=!0}else if(se.type==="image_anal\
ysis"){const pe=se.content===null||se.content===void 0?"":String(se.content);if(!a)continue;let de=a.
querySelector(".image-analysis-box");if(!de){const _e='<div class="image-analysis-box mb-2 p-2 bg-bl\
ue-900/20 border border-blue-500/30 rounded"><div class="text-[10px] text-blue-300 font-medium mb-1"\
><i class="fas fa-image mr-1"></i>Image Analysis</div><div class="image-analysis-text text-[11px] te\
xt-gray-300"></div></div>';C?C.insertAdjacentHTML("afterend",_e):a.insertAdjacentHTML("afterbegin",_e),
de=a.querySelector(".image-analysis-box")}const he=de.querySelector(".image-analysis-text");he&&(he.
textContent=pe)}else if(se.type==="python"){const pe=se.content||{},de=pe.id||`py_${Date.now()}`;if(!F[de]){
const _e=`<div class="code-wrapper python-box collapsed" data-py-id="${de}" data-collapsed="true" da\
ta-code-key="${de}"><div class="code-header"><span class="code-lang"><i class="fas fa-terminal"></i>\
 Python Execution</span><div class="code-actions"><button class="code-toggle" aria-expanded="false" \
title="\u5C55\u958B" aria-label="\u5C55\u958B"><i class="fas fa-chevron-down"></i></button><button class="copy-btn" data\
-copy="code" data-code="" title="\u30B3\u30FC\u30C9\u3092\u30B3\u30D4\u30FC" aria-label="\u30B3\u30FC\u30C9\u3092\u30B3\u30D4\u30FC"><i class="fas fa-copy"></i></button><\
button class="copy-btn" data-copy="output" data-code="" title="\u51FA\u529B\u3092\u30B3\u30D4\u30FC" aria-label="\u51FA\u529B\u3092\u30B3\u30D4\u30FC"><i class=\
"fas fa-align-left"></i></button></div></div><div class="code-body"><div class="python-section"><div\
 class="python-label">Code</div><pre><code class="hljs language-python python-code"></code></pre></d\
iv><div class="python-section"><div class="python-label">Output</div><pre><code class="hljs language\
-plaintext python-output"></code></pre></div></div></div>`;C?C.insertAdjacentHTML("afterend",_e):a.insertAdjacentHTML(
"afterbegin",_e),F[de]=a.querySelector(`[data-py-id="${de}"]`)}const he=F[de];if(he){if(pe.code!==void 0){
const _e=pe.code==null?"":String(pe.code),ke=he.querySelector(".python-code");ke&&(ke.textContent=_e,
ke.removeAttribute("data-highlighted"),queueHighlight(he,_e));const We=he.querySelector('.copy-btn[d\
ata-copy="code"]');We&&We.setAttribute("data-code",encodeURIComponent(_e).replace(/'/g,"%27"))}if(pe.
output!==void 0){const _e=pe.output==null?"":String(pe.output),ke=he.querySelector(".python-output");
ke&&(ke.textContent=_e);const We=he.querySelector('.copy-btn[data-copy="output"]');We&&We.setAttribute(
"data-code",encodeURIComponent(_e).replace(/'/g,"%27"))}}}else if(se.type==="content"){const pe=se.content===
null||se.content===void 0?"":String(se.content);y+=pe,/[`~]/.test(pe)&&activateDeferredCodingModeFromStream(
y),S||(S=a.querySelector(".content-area")||document.createElement("div"),S.className="prose prose-in\
vert text-sm break-words",a.contains(S)||a.appendChild(S)),te=!0}else if(se.type==="error"){E=!0,J=!0,
a.insertAdjacentHTML("beforeend",buildChatErrorBubbleHtml(se.content)),showToast(se.content||"Unknow\
n error","error",!0);break}}catch{}if(fe&&k&&(k.textContent=w,userAutoScroll&&(k.scrollTop=k.scrollHeight)),
te&&S){const ce=Date.now();if(ce-H>100){const se=snapshotCodeCollapse(S);renderAiMarkdownInto(S,y,{incrementalMath:!0,
streaming:!0,mathSteps:{jobId:t,streaming:!0}}),applyCodeCollapse(S,se,!0),H=ce}}scrollToBottom()}if(O&&
O(),S){const V=snapshotCodeCollapse(S);renderAiMarkdownInto(S,y,{incrementalMath:!0,streaming:!1,mathSteps:{
jobId:currentJobId||t,streaming:!1}}),applyCodeCollapse(S,V,!0)}vibrateHelper([100,50,100]),a&&queueHighlight(
a,y),a&&a.querySelectorAll(".thought-content").forEach(re=>re.classList.add("collapsed")),await loadMessages(
currentThreadId,{preserveDraft:!0,silent:!0}),loadThreads(!1)}catch(I){(q=window.ActivityLog)==null||
q.log(I.name==="AbortError"?"send.cancelled":"send.stream.error");const G=I.name==="AbortError"&&isManualStopAbortForThread(
l);I.name==="AbortError"&&!G&&await syncThreadAfterAbortedStream(l,{retries:2,retryDelayMs:180,notifyOnFailure:!0}),
G||(j=!0,window.ConnectionMonitor.setUnavailable("offline"),showToast("\u56DE\u7B54\u3078\u306E\u518D\u63A5\u7D9A\u304C\u5207\u308C\u307E\u3057\u305F\u3002\u81EA\u52D5\u7684\u306B\u518D\u8A66\u884C\u3057\u307E\u3059\u3002",
"warning",!1))}finally{o&&o(),L&&window.ConnectionMonitor&&window.ConnectionMonitor.operationEnded(),
O&&O(),setSendBtnToSendMode(),updateFilePreview(),activeStreamingBubbleId===n&&(activeStreamingBubbleId=
null),abortController=null,currentJobId=null,currentThreadPending=null}if(j)return reconnectPendingStreamUntilAvailable(
{job_id:t,model:i,pendingStartedAt:e.pendingStartedAt},l)}r(resumePendingStream,"resumePendingStream");
function updateThreadHighlighting(){const e=get("thread-list");if(!e)return;e.querySelectorAll("[dat\
a-thread-id]").forEach(n=>{n.dataset.threadId===String(currentThreadId)?n.classList.add("bg-gray-700\
/60","border-l-2","border-blue-500"):n.classList.remove("bg-gray-700/60","border-l-2","border-blue-5\
00")})}r(updateThreadHighlighting,"updateThreadHighlighting");let pendingThreadSearchReload=!1,threadSearchRetryTimer=null,
threadSearchRetryCount=0;async function loadThreads(e=!1){if(threadLoading){pendingThreadSearchReload=
!0,snapshotSidebarHistory("loadThreads-queued append="+!!e);return}threadLoading=!0,clearTimeout(threadSearchRetryTimer),
threadSearchRetryTimer=null;const t=get("search-box"),n=t?t.value:"";snapshotSidebarHistory("loadThr\
eads-start append="+!!e);try{if(e||(threadPage=1,hasMoreThreads=!0),!e&&isSettingsModalOpen()){snapshotSidebarHistory(
"loadThreads-skipped-settings-open");return}const i=await apiFetch(`${CHAT_CONFIG.urls.handleThreads}\
?q=${encodeURIComponent(n)}&page=${threadPage}`);if(i.status===429){snapshotSidebarHistory("loadThre\
ads-search-busy"),threadSearchRetryCount++<2&&(threadSearchRetryTimer=setTimeout(()=>loadThreads(!1),
Math.max(1,parseInt(i.headers.get("Retry-After")||"2",10)||2)*1e3));return}threadSearchRetryCount=0;
const a=await i.json(),o=get("thread-list");if(!o)return;if(!e){if(isSettingsModalOpen()){snapshotSidebarHistory(
"loadThreads-skip-replace-settings-open");return}const c=a&&Array.isArray(a.threads)?a.threads.length:
-1,d=o.querySelectorAll("[data-thread-id]").length;if(c===0&&d>0&&String(n||"").trim()){snapshotSidebarHistory(
"loadThreads-keep-existing-empty-search");return}if(o.innerHTML='<div id="thread-pull-indicator" cla\
ss="ptr-pull-indicator" aria-hidden="true"><i class="fas fa-arrow-down ptr-pull-icon"></i><i class="\
fas fa-spinner fa-spin ptr-pull-spinner"></i><span class="ptr-pull-label"></span></div><div id="scro\
ll-sentinel"></div>',threadObserver){threadObserver.disconnect();const m=get("scroll-sentinel");m&&threadObserver.
observe(m)}}const l=get("scroll-sentinel");a&&Array.isArray(a.threads)?(a.threads.forEach(c=>{const d=String(
c.id),m=document.createElement("div"),g=c.is_bookmarked?"text-yellow-400":"text-gray-500",b=c.is_temporary?
'<span class="text-[9px] text-amber-300 border border-amber-500/50 rounded px-1 py-0">\u4E00\u6642</span>':
"",y=c.project_name?`<span class="text-[9px] text-amber-200 bg-amber-900/30 border border-amber-500/\
40 rounded px-1 py-0 shrink-0 max-w-[76px] truncate" title="${escapeHtml(c.project_name)}">${escapeHtml(
c.project_name)}</span>`:"",x=d===String(currentThreadId)?"bg-gray-700/60 border-l-2 border-blue-500":
"";m.className=`p-2 rounded hover:bg-gray-700 cursor-pointer text-sm text-gray-300 truncate flex jus\
tify-between items-center group ${x}`,m.dataset.threadId=d,m.dataset.threadTitle=c.title||"",m.innerHTML=
`<div class="flex items-center gap-1 truncate flex-1"><button class="${g} hover:text-yellow-400 px-1\
" onclick="toggleBookmark(event, '${d}')"><i class="fas fa-star text-[10px]"></i></button><span clas\
s="truncate">${escapeHtml(c.title||"No Title")}</span>${y}${b}</div><div class="flex items-center ga\
p-1 opacity-100 md:opacity-0 md:group-hover:opacity-100 transition" data-thread-actions="1"><button \
class="text-gray-500 hover:text-amber-300 px-1 transition" title="\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8\u3078\u79FB\u52D5" data-move-project-btn="\
1"><i class="fas fa-folder-open text-xs"></i></button><button class="text-gray-500 hover:text-white \
px-1 transition" onclick="renameThread(event, '${d}')"><i class="fas fa-pen text-xs"></i></button><b\
utton class="text-gray-500 hover:text-red-400 px-1 transition" onclick="deleteThread(event, '${d}')"\
><i class="fas fa-trash text-xs"></i></button></div>`;const k=m.querySelector("[data-move-project-bt\
n]");k&&(k.onclick=S=>{typeof window.openMoveThreadProjectModal=="function"&&window.openMoveThreadProjectModal(
S,d,c.title||"No Title",c.project_id||null)}),m.onclick=S=>{S.target.closest("button")||S.target.closest(
"[data-thread-actions]")||loadMessages(d)},l?o.insertBefore(m,l):o.appendChild(m)}),hasMoreThreads=!!a.
has_next,hasMoreThreads&&threadPage++,snapshotSidebarHistory("loadThreads-rendered count="+a.threads.
length+" append="+!!e)):snapshotSidebarHistory("loadThreads-empty-or-invalid")}catch(i){console.error(
"Failed to load threads:",i),snapshotSidebarHistory("loadThreads-error")}finally{threadLoading=!1,updateThreadHighlighting();
const i=pendingThreadSearchReload;pendingThreadSearchReload=!1,snapshotSidebarHistory("loadThreads-f\
inally");const a=get("search-box"),o=a?a.value:"";(i||o!==n)&&!isSettingsModalOpen()&&(snapshotSidebarHistory(
"loadThreads-reload-queued"),loadThreads(!1))}}r(loadThreads,"loadThreads");function initPullToRefresh(e,t){
const n=get(e);if(!n)return;const i=`${e}-pull-indicator`,a=60,o=88,l=52,c=.5,d=8;let m=0,g=!1,b=0,y=null;
const w=r(()=>get(i),"indicatorEl"),x=r(()=>{const C=w();return C?C.querySelector(".ptr-pull-label"):
null},"labelEl"),k=r(C=>{const E=w();if(!E)return;E.style.height=Math.min(C,o)+"px",E.classList.toggle(
"active",C>2),E.classList.toggle("pull-ready",C>=a);const F=x();F&&(F.textContent=C>=a?"\u96E2\u3057\u3066\u66F4\u65B0":
"\u5F15\u3063\u5F35\u3063\u3066\u66F4\u65B0")},"applyPullUI"),S=r(()=>{const C=w();C&&(C.style.height=
"0px",C.classList.remove("active","pull-ready","refreshing"),C.classList.remove("dragging"))},"reset\
PullUI");n.addEventListener("touchstart",C=>{if(y){g=!1;return}if(n.scrollTop>0){g=!1;return}const E=C.
touches[0];E&&(m=E.clientY,b=0,g=!0)},{passive:!0}),n.addEventListener("touchmove",C=>{if(!g||y)return;
if(n.scrollTop>0){g=!1;return}const E=C.touches[0];if(!E)return;const F=E.clientY-m;if(F<=0){b>0&&(b=
0,k(0)),g=!1;return}const H=w();H&&!H.classList.contains("dragging")&&H.classList.add("dragging"),b=
Math.min(F*c,o),k(b),F>=d&&C.preventDefault()},{passive:!1}),n.addEventListener("touchend",()=>{if(!g||
(g=!1,y))return;const C=w();C&&C.classList.remove("dragging");const E=b>=a;if(b=0,!E){S();return}let F;
try{F=t()}catch{F=null}const H=w();if(H){H.classList.add("refreshing"),H.style.height=l+"px";const J=H.
querySelector(".ptr-pull-label");J&&(J.textContent="\u66F4\u65B0\u4E2D...")}F&&typeof F.then=="funct\
ion"?(y=F,F.catch(()=>{}).finally(()=>{y=null,S()})):(y=Promise.resolve(),setTimeout(()=>{y=null,S()},
400))}),n.addEventListener("touchcancel",()=>{g=!1,b=0,S()})}r(initPullToRefresh,"initPullToRefresh");
const initThreadPullToRefresh=r(()=>initPullToRefresh("thread-list",()=>loadThreads(!1)),"initThread\
PullToRefresh"),initSkillPullToRefresh=r(()=>initPullToRefresh("skill-list",()=>loadSkills()),"initS\
killPullToRefresh"),initPullToRefreshAll=r(()=>{initThreadPullToRefresh(),initSkillPullToRefresh()},
"initPullToRefreshAll");let activeMcpDecision=null,mcpDecisionModalBound=!1;const mcpCardIdSelector=r(
e=>"mcp_card_"+String(e).replace(/[^A-Za-z0-9_-]/g,"_"),"mcpCardIdSelector"),mcpEscHtml=r(e=>String(
e==null?"":e).replace(/[&<>"']/g,t=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[t]),
"mcpEscHtml");function mcpCardTitle(e){return`${mcpEscHtml(e.server_name||"MCP")} / ${mcpEscHtml(e.tool_name||
e.internal_name||"")}`}r(mcpCardTitle,"mcpCardTitle");function getMcpExecutionList(e){if(!e)return null;
let t=e.querySelector(".mcp-execution-list");return t||(t=document.createElement("div"),t.className=
"mcp-execution-list mt-3",t.setAttribute("aria-label","MCP\u30C4\u30FC\u30EB\u5B9F\u884C"),e.appendChild(
t)),t}r(getMcpExecutionList,"getMcpExecutionList");function handleMcpStreamEvent(e,t){if(!e||!t||!t.
type)return;const n=["start","result","error"].includes(t.type),i=n?getMcpExecutionList(e):null;if(n&&
!i)return;const a=mcpCardIdSelector(t.id||"mcp_"+Date.now());if(t.type==="start"){if(i.querySelector(
'[data-mcp-card="'+a+'"]'))return;const o=`<div class="mcp-box mcp-running mb-2" data-mcp-card="${a}\
">
    <span class="mcp-spinner"></span>
    <span class="mcp-box-title">${mcpCardTitle(t)}</span>
    <span class="mcp-box-sub">\u5B9F\u884C\u4E2D...</span>
</div>`;i.insertAdjacentHTML("beforeend",o);return}if(t.type==="result"){let o=i.querySelector('[dat\
a-mcp-card="'+a+'"]');const l=t.summary||"";if(o)o.classList.remove("mcp-running"),o.classList.add("\
mcp-done"),o.innerHTML=`<i class="fas fa-check-circle mcp-box-ok"></i>
    <span class="mcp-box-title">${mcpCardTitle(t)}</span>
    <span class="mcp-box-sub">\u5B9F\u884C\u3057\u307E\u3057\u305F</span>`;else{const c=`<div class=\
"mcp-box mcp-done mb-2" data-mcp-card="${a}">
    <i class="fas fa-check-circle mcp-box-ok"></i>
    <span class="mcp-box-title">${mcpCardTitle(t)}</span>
    <span class="mcp-box-sub">\u5B9F\u884C\u3057\u307E\u3057\u305F</span>
</div>`;i.insertAdjacentHTML("beforeend",c),o=i.querySelector('[data-mcp-card="'+a+'"]')}if(l){const c=document.
createElement("div");c.className="mcp-box-note",c.textContent=l.split(`
`)[0].slice(0,220),o&&o.appendChild(c)}return}if(t.type==="error"){let o=i.querySelector('[data-mcp-\
card="'+a+'"]');const l=t.message||"MCP\u30C4\u30FC\u30EB\u306E\u5B9F\u884C\u306B\u5931\u6557\u3057\u307E\u3057\u305F";
if(o)o.classList.remove("mcp-running"),o.classList.add("mcp-error"),o.innerHTML=`<i class="fas fa-ti\
mes-circle mcp-box-err"></i>
    <span class="mcp-box-title">${mcpCardTitle(t)}</span>
    <span class="mcp-box-sub">\u5931\u6557</span>`;else{const d=`<div class="mcp-box mcp-error mb-2"\
 data-mcp-card="${a}">
    <i class="fas fa-times-circle mcp-box-err"></i>
    <span class="mcp-box-title">${mcpCardTitle(t)}</span>
    <span class="mcp-box-sub">\u5931\u6557</span>
</div>`;i.insertAdjacentHTML("beforeend",d),o=i.querySelector('[data-mcp-card="'+a+'"]')}const c=document.
createElement("div");c.className="mcp-box-note mcp-box-note-err",c.textContent=String(l).slice(0,300),
o&&o.appendChild(c);return}if(t.type==="decision_resolved"){if(activeMcpDecision&&activeMcpDecision.
id&&t.id&&activeMcpDecision.id===t.id){const o=get("mcp-decision-modal");if(o&&!o.classList.contains(
"hidden"))try{hideModal("mcp-decision-modal")}catch{}activeMcpDecision=null}return}}r(handleMcpStreamEvent,
"handleMcpStreamEvent");function openMcpDecisionModal(e){if(!get("mcp-decision-modal")||!e||activeMcpDecision&&
activeMcpDecision.id===e.id)return;activeMcpDecision={id:e.id||null,jobId:currentJobId||null};const n=get(
"mcp-decision-server"),i=get("mcp-decision-tool"),a=get("mcp-decision-args");if(n&&(n.textContent=e.
server_name||"\u4E0D\u660E\u306A\u30B5\u30FC\u30D0\u30FC"),i&&(i.textContent=e.tool_name||""),a){let c=e.
args_preview||"";try{const d=JSON.parse(c);c=JSON.stringify(d,null,2)}catch{}a.textContent=c}const o=get(
"mcp-decision-allow"),l=get("mcp-decision-deny");o&&(o.onclick=()=>submitMcpDecision("allow")),l&&(l.
onclick=()=>submitMcpDecision("deny"));try{showModal("mcp-decision-modal")}catch{}}r(openMcpDecisionModal,
"openMcpDecisionModal");async function submitMcpDecision(e){const t=get("mcp-decision-modal");try{t&&
hideModal("mcp-decision-modal")}catch{}const n=activeMcpDecision?activeMcpDecision.jobId:null,i=activeMcpDecision?
activeMcpDecision.id:null;if(activeMcpDecision=null,!!n)try{await apiFetch("/api/mcp/chat/"+encodeURIComponent(
n)+"/decision",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({decision:e,
id:i})})}catch{}}r(submitMcpDecision,"submitMcpDecision"),document.readyState==="loading"?document.addEventListener(
"DOMContentLoaded",initPullToRefreshAll,{once:!0}):initPullToRefreshAll();let geminiBatchStatusPollBusy=!1;
function showGeminiBatchCompletionBanner(e){const t=get("batch-notification-banner"),n=get("batch-no\
tification-text"),i=get("batch-notification-open");if(!t||!n||!e||!e.length)return;const a=e[0],o=a.
thread_id;n.textContent=e.length===1?`${a.model} \u306EBatch\u51E6\u7406\u304C\u5B8C\u4E86\u3057\u307E\u3057\u305F\u3002`:
`${e.length}\u4EF6\u306EBatch\u51E6\u7406\u304C\u5B8C\u4E86\u3057\u307E\u3057\u305F\u3002`,t.classList.
remove("hidden"),i&&(i.onclick=async()=>{t.classList.add("hidden"),o&&await loadMessages(o)});const l=get(
"batch-notification-close");l&&(l.onclick=()=>t.classList.add("hidden"))}r(showGeminiBatchCompletionBanner,
"showGeminiBatchCompletionBanner");async function refreshGeminiBatchStatus(){if(!geminiBatchStatusPollBusy){
geminiBatchStatusPollBusy=!0;try{const e=await apiFetch("/api/gemini/batch/status");if(!e.ok)return;
const t=await e.json().catch(()=>({}));(t.active||[]).some(a=>currentThreadId&&String(a.thread_id)===
String(currentThreadId))&&await loadMessages(currentThreadId,{preserveDraft:!0,silent:!0});const i=t.
completed||[];i.length&&(showGeminiBatchCompletionBanner(i),i.some(a=>String(a.thread_id)===String(currentThreadId))&&
await loadMessages(currentThreadId,{preserveDraft:!0,silent:!0}))}catch{}finally{geminiBatchStatusPollBusy=
!1}}}r(refreshGeminiBatchStatus,"refreshGeminiBatchStatus"),refreshGeminiBatchStatus(),setInterval(refreshGeminiBatchStatus,
2e3);let chatTransitionSequence=0,chatTransitionTimer=null;const CHAT_TRANSITION_DURATION_MS=460;function playChatTransition(e){
const t=get("chat-transition-veil");if(!t)return;const n=++chatTransitionSequence;if(chatTransitionTimer&&
(clearTimeout(chatTransitionTimer),chatTransitionTimer=null),window.matchMedia&&window.matchMedia("(\
prefers-reduced-motion: reduce)").matches){t.classList.remove("is-active"),t.removeAttribute("data-t\
ransition-kind");return}t.dataset.transitionKind=e||"history",t.classList.remove("is-active"),t.offsetWidth,
t.classList.add("is-active"),chatTransitionTimer=setTimeout(()=>{n===chatTransitionSequence&&(t.classList.
remove("is-active"),chatTransitionTimer=null)},CHAT_TRANSITION_DURATION_MS)}r(playChatTransition,"pl\
ayChatTransition");async function toggleBookmark(e,t){e&&e.stopPropagation(),await apiFetch(`/api/th\
reads/${t}/bookmark`,{method:"POST"}),loadThreads()}r(toggleBookmark,"toggleBookmark");async function loadMessages(e,t={}){
var w;const n=++threadLoadSequence,i=t.targetMessageId||new URLSearchParams(location.search).get("me\
ssage"),a=!!t.preserveDraft,o=!!t.silent;!o&&window.closeHistoryModal&&window.closeHistoryModal(),o||
resumeChatAutoScroll({scroll:!1});const l=o?snapshotCodeCollapseByMessage(get("chat-container")):null;
let c="",d="",m=[];if(a){const x=get("prompt-input");c=x?x.value:"",d=x?x.style.height:"",m=currentImageUrls?
currentImageUrls.slice():[],editingMessageId=null,promptSettingsBeforeEdit=null,setEditUi(!1)}else cancelEdit();
o||playChatTransition("history");const g=e!=null?String(e):e;g!==currentThreadId&&(modelChosenManually=
!1),g!==currentThreadId&&typeof resetPromptBubbleCollapseState=="function"&&resetPromptBubbleCollapseState(),
currentThreadId=g;const b="/c/"+e,y=!o||location.pathname==="/"||location.pathname.startsWith("/c/");
!t.skipHistory&&y&&location.pathname!==b&&history.pushState({},"",b),updateThreadHighlighting(),syncActiveSkillForThread(
currentThreadId),get("welcome-screen").classList.add("hidden"),o||(get("chat-container").innerHTML=buildChatLoadingSkeletonHtml());
try{const x=new URL(CHAT_CONFIG.urls.handleThreadItem.replace("0",e),window.location.origin);x.searchParams.
set("limit",String(getEffectiveThreadInitialMessageLimit()));const k=i;k&&/^\d+$/.test(String(k))&&x.
searchParams.set("before_id",String(Number(k)+1));const S=await apiFetch(x.toString());if(!S.ok)throw new Error(
`thread request failed (${S.status})`);const C=await S.json();if(!C||!Array.isArray(C.messages))throw new Error(
"invalid thread response");if(n!==threadLoadSequence)return!1;setCurrentChatHeaderTitle(C&&C.title);
const E=o&&typeof window.isProjectViewOpen=="function"&&window.isProjectViewOpen();!o&&typeof window.
hideProjectViewForChat=="function"?window.hideProjectViewForChat():E&&((w=window.ActivityLog)==null||
w.log("ui.project_view.preserved")),!E&&typeof window.setActiveProjectContext=="function"&&window.setActiveProjectContext(
C&&C.project_id?C.project_id:null,C&&C.project_name?C.project_name:""),allMessages=C.messages,renderBranchOrigin(
C.branch_origin),threadHasOlderMessages=!!C.has_older_messages,oldestLoadedMessageId=C.oldest_loaded_id||
(allMessages.length?allMessages[0].id:null);const F=(allMessages||[]).filter(O=>O.role==="user"&&O.content).
map(O=>O.content);if(promptHistory=[...new Set(F.slice().reverse())],historyIndex=-1,tempPrompt="",currentThreadPending=
C.pending_job||null,setTemporaryChatUiState(!!(C&&C.is_temporary)),applyTemporaryChatRuntimeMeta(C||
{}),ensureTemporaryChatHeartbeat(!0),get("thread-custom-instruction")&&(get("thread-custom-instructi\
on").value=C.custom_instruction||""),get("enable-prompt-cache")&&(get("enable-prompt-cache").checked=
!!C.enable_prompt_caching,updatePromptCacheUi()),C.last_model&&!modelChosenManually&&selectModelById(
C.last_model),C.last_skill_uuid&&loadedSkills.length>0){const O=loadedSkills.find(j=>j.uuid===C.last_skill_uuid);
O&&(threadSkillMap[currentThreadId]=O,applyActiveSkill(O))}const H=t.forceLatestLeaf?null:localStorage.
getItem(`fixed_branch_${currentThreadId}`),J=i;if(J&&allMessages.some(O=>String(O.id)===String(J))?currentLeafId=
Number(J):H&&allMessages.find(O=>String(O.id)===String(H))?currentLeafId=H:allMessages.length>0?currentLeafId=
allMessages[allMessages.length-1].id:currentLeafId=null,renderThreadTree(o?{silent:o,keepScroll:o}:{
silent:o,keepScroll:o,animate:!0}),a||restoreLatestPromptOptions(),o&&l?applyCodeCollapseByMessage(get(
"chat-container"),l,!0):o||applyCodeCollapseByMessage(get("chat-container"),null,!0),currentThreadPending&&
!o&&!isPendingJobSuppressed(currentThreadPending.job_id)&&resumePendingStream(currentThreadPending),
a){const O=get("prompt-input");O&&(O.value=c||"",d?O.style.height=d:O.style.height="auto"),currentImageUrls=
m,currentImageUrls&&currentImageUrls.length?(get("file-preview").classList.remove("hidden"),get("fil\
e-name").innerText=`${currentImageUrls.length} files ready`):get("file-preview").classList.add("hidd\
en"),schedulePromptTokenEstimate(!0)}if(i&&new URLSearchParams(location.search).has("message")&&history.
replaceState({},"",location.pathname),a||schedulePromptTokenEstimate(!0),window.innerWidth<768&&get(
"overlay").click(),typeof window.__refreshAdminThreadEncState=="function")try{window.__refreshAdminThreadEncState()}catch{}
return!0}catch(x){return n!==threadLoadSequence||(console.error("Failed to load chat thread:",x),o||
showChatLoadError(e),o||showToast("\u30C1\u30E3\u30C3\u30C8\u306E\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)),!1}}r(loadMessages,"loadMessages");async function loadOlderMessages(){if(loadingOlderMessages||
!currentThreadId||!threadHasOlderMessages||!oldestLoadedMessageId)return;loadingOlderMessages=!0;const e=get(
"chat-container"),t=e?e.scrollHeight:0,n=e?e.scrollTop:0;try{const i=new URL(CHAT_CONFIG.urls.handleThreadItem.
replace("0",currentThreadId),window.location.origin);i.searchParams.set("before_id",String(oldestLoadedMessageId)),
i.searchParams.set("limit",String(getEffectiveThreadOlderPageSize())),i.searchParams.set("include_me\
ta","0");const o=await(await apiFetch(i.toString())).json(),l=Array.isArray(o.messages)?o.messages:[];
if(l.length){const c=new Set(allMessages.map(m=>m.id)),d=l.filter(m=>!c.has(m.id));d.length&&(allMessages=
d.concat(allMessages))}if(threadHasOlderMessages=!!o.has_older_messages,oldestLoadedMessageId=o.oldest_loaded_id||
(allMessages.length?allMessages[0].id:null),renderThreadTree({silent:!0,keepScroll:!0}),e){const c=e.
scrollHeight;e.scrollTop=Math.max(0,n+(c-t))}}catch{showToast("\u904E\u53BB\u30E1\u30C3\u30BB\u30FC\u30B8\u306E\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}finally{loadingOlderMessages=!1;const i=get("load-older-messages-btn");i&&threadHasOlderMessages&&
(i.disabled=!1,i.innerHTML='<i class="fas fa-clock-rotate-left mr-1"></i>\u904E\u53BB\u30E1\u30C3\u30BB\u30FC\u30B8\u3092\u8AAD\u307F\u8FBC\u3080')}}
r(loadOlderMessages,"loadOlderMessages");function renderThreadTree(e={}){const t=!!e.silent,n=!!e.animate&&
!t,i=!!e.keepScroll,a=get("chat-container");if(!a)return;const o=i?Array.from(a.children):[],l=o.map(
k=>k.getBoundingClientRect().height);let c=null;if(i&&(c=a.scrollTop),allMessages.length===0){a.replaceChildren(),
currentParentId=null,updateTotalTokenBar(0);return}const d={};allMessages.forEach(k=>{d[k.id]=k,k.childrenIds=
[]}),allMessages.forEach(k=>{k.parent_id&&d[k.parent_id]&&d[k.parent_id].childrenIds.push(k.id)}),(!currentLeafId||
!d[currentLeafId])&&(currentLeafId=allMessages.length>0?allMessages[allMessages.length-1].id:null);const m=[];
let g=d[currentLeafId];for(;g;)m.unshift(g),g=d[g.parent_id];const b=buildTokenTotals(m),y=document.
createDocumentFragment();if(threadHasOlderMessages){const k=loadingOlderMessages?"\u8AAD\u307F\u8FBC\u307F\u4E2D...":
"\u904E\u53BB\u30E1\u30C3\u30BB\u30FC\u30B8\u3092\u8AAD\u307F\u8FBC\u3080",S=loadingOlderMessages?"d\
isabled":"",C=document.createElement("div");C.className="mb-3 text-center",C.innerHTML=`<button id="\
load-older-messages-btn" class="px-3 py-1.5 text-xs rounded border border-gray-600 text-gray-200 hov\
er:bg-gray-800 disabled:opacity-50 disabled:cursor-not-allowed" onclick="loadOlderMessages()" ${S}><\
i class="fas fa-clock-rotate-left mr-1"></i>${k}</button>`,y.appendChild(C)}m.forEach(k=>{const S=k.
parent_id?d[k.parent_id]:null,C=S?S.childrenIds:allMessages.filter(F=>!F.parent_id).map(F=>F.id),E=C.
length>1?{current:C.indexOf(k.id)+1,total:C.length,siblings:C}:null;renderMessage(k.id,k.role,k.content,
k.image_url,k.thought_data,k.model,E,n,k.quote_text,k.tokens,k.tokens_in,k.tokens_out,k.is_encrypted,
k.tokens_content,k.tokens_thought,y,!1,k.parent_id,k.skill_name,k.batch_job,k.prompt_options&&typeof k.
prompt_options=="object"?k.prompt_options.image_mask:null,k.processing_time,k.math_steps_state)});const w=currentThreadPending;
if(w&&!isPendingJobSuppressed(w.job_id)){const k=w.message_id,S=new Set(m.map(F=>F.id)),C=m.length?m[m.
length-1]:null;if(k&&S.has(k)&&currentLeafId===k||!k&&C&&C.role==="user"){const F=w.job_id?`pending-${w.
job_id}`:null;renderPendingMessage(y,n,!1,F,w.model||null)}}const x=[];if(i&&!lowBandwidthMode&&Array.
from(y.children).forEach((k,S)=>{const C=o.find(F=>F.id&&F.id===k.id)||(o.length===y.children.length?
o[S]:null),E=C?l[o.indexOf(C)]:0;E>0&&(k.style.minHeight=`${E}px`,x.push(k))}),a.replaceChildren(y),
typeof syncPromptBubbleCollapse=="function"&&syncPromptBubbleCollapse(a),displayMissingMessageFiles(
a,m),updateTotalTokenBar(b.tokens_total,b),currentParentId=currentLeafId,i&&c!==null?restoreThreadTreeScroll(
a,c):scrollToBottom(),lowBandwidthMode)queueMessageDecorations(a,a&&a.textContent||"");else if(queueHighlight(
a),m.length){const k=queueMathTypeset(a,m.map(S=>S.content||"").join(`
`));Promise.resolve(k).finally(()=>{if(!x.length||!x[0].isConnected)return;const S=a.scrollTop;x.forEach(
C=>{C.style.minHeight=""}),restoreThreadTreeScroll(a,S)})}}r(renderThreadTree,"renderThreadTree");function restoreThreadTreeScroll(e,t){
if(!e)return;const n=e.scrollHeight-e.clientHeight;userAutoScroll&&!chatManualPauseIntent?e.scrollTop=
e.scrollHeight:e.scrollTop=Math.max(0,Math.min(t,n)),chatLastScrollTop=e.scrollTop,syncScrollToBottomButton()}
r(restoreThreadTreeScroll,"restoreThreadTreeScroll");function switchVersion(e){currentLeafId=e;const t={};
allMessages.forEach(i=>{t[i.id]=i,i.childrenIds=[]}),allMessages.forEach(i=>{i.parent_id&&t[i.parent_id]&&
t[i.parent_id].childrenIds.push(i.id)});let n=e;if(!t[n]){currentLeafId=allMessages.length>0?allMessages[allMessages.
length-1].id:null,renderThreadTree({animate:!0}),restoreLatestPromptOptions();return}for(;t[n]&&t[n].
childrenIds.length>0;){const i=t[n].childrenIds;n=Math.max(...i)}currentLeafId=n,renderThreadTree({animate:!0}),
restoreLatestPromptOptions()}r(switchVersion,"switchVersion");async function loadSkills(){try{const t=await(await apiFetch(
CHAT_CONFIG.urls.handleSkills)).json();loadedSkills=t;const n=get("skill-list");if(!n)return;n.innerHTML=
'<div id="skill-pull-indicator" class="ptr-pull-indicator" aria-hidden="true"><i class="fas fa-arrow\
-down ptr-pull-icon"></i><i class="fas fa-spinner fa-spin ptr-pull-spinner"></i><span class="ptr-pul\
l-label"></span></div>',Array.isArray(t)&&t.forEach(i=>{const a=document.createElement("div");a.className=
"skill-item p-2 rounded hover:bg-gray-700 cursor-pointer text-sm text-gray-300 flex justify-between \
items-center group",a.innerHTML=`<div class="flex items-center gap-2 overflow-hidden"><i class="fas \
fa-wand-magic-sparkles text-blue-500"></i><span class="truncate">${escapeHtml(i.name)}</span></div><\
div class="flex items-center gap-1"><button class="text-gray-400 hover:text-blue-400 opacity-100 md:\
opacity-0 md:group-hover:opacity-100 px-2 transition" onclick="openEditSkillModal(event,'${i.uuid}')\
"><i class="fas fa-pencil-alt text-[10px]"></i></button><button class="text-gray-400 hover:text-red-\
400 opacity-100 md:opacity-0 md:group-hover:opacity-100 px-2 transition" onclick="deleteSkill(event,\
'${i.uuid}')"><i class="fas fa-trash text-[10px]"></i></button></div>`,a.onclick=o=>{o.target.closest(
"button")||activateSkill(i)},n.appendChild(a)})}catch(e){console.error("Failed to load skills:",e)}}
r(loadSkills,"loadSkills");async function openEditSkillModal(e,t){e.stopPropagation(),editingSkillUuid=
t;try{const i=await(await apiFetch(`/api/skills/${t}`)).json();get("skill-name").value=i.name,get("s\
kill-desc").value=i.description||"",get("skill-inst").value=i.instruction,get("skill-modal-title").textContent=
"Edit Skill",get("save-skill-btn").innerText="Save Changes",showModal("skill-modal"),location.pathname!==
"/skill"&&history.pushState({modal:"skill"},"","/skill")}catch{showToast("Skill\u306E\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}}r(openEditSkillModal,"openEditSkillModal");async function createSkill(e,t){await apiFetch(
CHAT_CONFIG.urls.handleSkills,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(
{name:e,instruction:t})}),loadSkills()}r(createSkill,"createSkill");function applyActiveSkill(e){activeSkill=
e||null,activeSkill?(get("active-skill-name").innerText=activeSkill.name,get("skill-active-indicator").
classList.remove("hidden")):get("skill-active-indicator").classList.add("hidden");const t=get("sys-p\
rompt-option");t&&(t.style.opacity="1")}r(applyActiveSkill,"applyActiveSkill");function syncActiveSkillForThread(e){
const t=e&&threadSkillMap[e]?threadSkillMap[e]:null;applyActiveSkill(t)}r(syncActiveSkillForThread,"\
syncActiveSkillForThread");async function saveThreadSkillUuid(e,t){try{await apiFetch(CHAT_CONFIG.urls.
handleSettings,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({last_skill_uuid:t,
thread_id:e})})}catch{}}r(saveThreadSkillUuid,"saveThreadSkillUuid");function activateSkill(e,t){currentThreadId?
(threadSkillMap[currentThreadId]=e,applyActiveSkill(e),showToast(`Skill "${e.name}" \u3092\u3053\u306E\u30C1\u30E3\u30C3\u30C8\u306B\u9069\u7528\u3057\u307E\u3057\u305F`,
"success"),t||saveThreadSkillUuid(currentThreadId,e?e.uuid:null)):(pendingSkillForNewThread=e,applyActiveSkill(
e),allMessages&&allMessages.length>0&&startNewChat({preserveSkill:!0}))}r(activateSkill,"activateSki\
ll");function clearActiveSkill(){currentThreadId&&(delete threadSkillMap[currentThreadId],saveThreadSkillUuid(
currentThreadId,null)),pendingSkillForNewThread=null,applyActiveSkill(null)}r(clearActiveSkill,"clea\
rActiveSkill");function getCurrentChatHeaderTitleText(){return typeof currentThreadTitle=="string"&&
currentThreadTitle.trim()?currentThreadTitle.trim():currentThreadId?"No Title":"AI Chat"}r(getCurrentChatHeaderTitleText,
"getCurrentChatHeaderTitleText");function getTemporaryChatTimeoutLabel(){return temporaryChatEnabled?
`${normalizeTemporaryChatTimeoutSeconds(temporaryChatTimeoutSeconds)}\u79D2`:""}r(getTemporaryChatTimeoutLabel,
"getTemporaryChatTimeoutLabel");function updateCurrentChatHeaderUi(){const e=getCurrentChatHeaderTitleText(),
t=getTemporaryChatTimeoutLabel(),n=!!temporaryChatEnabled,i=["sidebar-chat-title","mobile-chat-title"],
a=["sidebar-chat-temporary-label","mobile-chat-temporary-label"],o=["sidebar-chat-ttl","mobile-chat-\
ttl"];i.forEach(l=>{const c=get(l);c&&(c.textContent=e)}),a.forEach(l=>{const c=get(l);c&&c.classList.
toggle("hidden",!n)}),o.forEach(l=>{const c=get(l);c&&(n&&t?(c.textContent=t,c.classList.remove("hid\
den")):(c.textContent="",c.classList.add("hidden")))})}r(updateCurrentChatHeaderUi,"updateCurrentCha\
tHeaderUi");function setCurrentChatHeaderTitle(e){currentThreadTitle=typeof e=="string"?e:null,updateCurrentChatHeaderUi()}
r(setCurrentChatHeaderTitle,"setCurrentChatHeaderTitle");function resetTemporaryChatExpiresAt(){tempChatExpiresAtMs=
null,updateCurrentChatHeaderUi()}r(resetTemporaryChatExpiresAt,"resetTemporaryChatExpiresAt");function applyTemporaryChatRuntimeMeta(e){
if(!e||typeof e!="object")return;Object.prototype.hasOwnProperty.call(e,"timeout_seconds")&&applyTemporaryChatTimeoutSeconds(
e.timeout_seconds);let t=null;const n=Number(e.temp_chat_expires_at);if(Number.isFinite(n)&&n>0)t=Math.
floor(n*1e3);else{const i=Number(e.temp_chat_remaining_seconds);Number.isFinite(i)&&i>=0&&(t=Date.now()+
Math.floor(i*1e3))}t!==null?tempChatExpiresAtMs=t:(e.is_temporary===!1||!temporaryChatEnabled)&&(tempChatExpiresAtMs=
null),updateCurrentChatHeaderUi()}r(applyTemporaryChatRuntimeMeta,"applyTemporaryChatRuntimeMeta");function ensureCurrentChatHeaderTicker(){}
r(ensureCurrentChatHeaderTicker,"ensureCurrentChatHeaderTicker");function normalizeTemporaryChatTimeoutSeconds(e,t=TEMP_CHAT_DEFAULT_TIMEOUT_SECONDS){
let n=Number(e);return Number.isFinite(n)||(n=Number(t)),Number.isFinite(n)||(n=TEMP_CHAT_DEFAULT_TIMEOUT_SECONDS),
n=Math.trunc(n),n<TEMP_CHAT_TIMEOUT_MIN_SECONDS&&(n=TEMP_CHAT_TIMEOUT_MIN_SECONDS),n>TEMP_CHAT_TIMEOUT_MAX_SECONDS&&
(n=TEMP_CHAT_TIMEOUT_MAX_SECONDS),n}r(normalizeTemporaryChatTimeoutSeconds,"normalizeTemporaryChatTi\
meoutSeconds");function updateTemporaryChatDescriptionText(){const e=normalizeTemporaryChatTimeoutSeconds(
temporaryChatTimeoutSeconds),t=`\u3053\u306E\u30DA\u30FC\u30B8\u304C\u975E\u8868\u793A/\u5207\u65AD\u306E\u72B6\u614B\u3067 ${e}\
 \u79D2\u7D4C\u904E\u3059\u308B\u3068\u3001\u3053\u306E\u4E00\u6642\u30C1\u30E3\u30C3\u30C8\u3068\u3053\u306E\u30C1\u30E3\u30C3\u30C8\u3067\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u3057\u305F\u6DFB\u4ED8\u3092\u81EA\u52D5\u524A\u9664\u3057\u307E\u3059\uFF08\u30E9\u30A4\u30D6\u30E9\u30EA\u6DFB\u4ED8\u306F\u9664\u5916\uFF09\u3002`,
n=get("temporary-chat-welcome-desc");n&&(n.textContent=t);const i=get("temporary-chat-container");i&&
(i.title=`\u5207\u65AD\u5F8C ${e} \u79D2\u3067\u3001\u3053\u306E\u30C1\u30E3\u30C3\u30C8\u3068\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u6DFB\u4ED8\u3092\u81EA\u52D5\u524A\u9664`)}
r(updateTemporaryChatDescriptionText,"updateTemporaryChatDescriptionText");function applyTemporaryChatTimeoutSeconds(e){
temporaryChatTimeoutSeconds=normalizeTemporaryChatTimeoutSeconds(e,temporaryChatTimeoutSeconds);const t=get(
"set-temp-chat-timeout-seconds");t&&(t.value=String(temporaryChatTimeoutSeconds)),updateTemporaryChatDescriptionText(),
updateCurrentChatHeaderUi(),temporaryChatEnabled&&ensureTemporaryChatHeartbeat(!1)}r(applyTemporaryChatTimeoutSeconds,
"applyTemporaryChatTimeoutSeconds");function getTemporaryChatHeartbeatIntervalMs(){const e=normalizeTemporaryChatTimeoutSeconds(
temporaryChatTimeoutSeconds),t=Math.floor(e*1e3/3);return Math.max(TEMP_CHAT_HEARTBEAT_MIN_MS,Math.min(
TEMP_CHAT_HEARTBEAT_MAX_MS,t))}r(getTemporaryChatHeartbeatIntervalMs,"getTemporaryChatHeartbeatInter\
valMs");function setTemporaryChatUiState(e){temporaryChatEnabled=!!e;const t=get("enable-temporary-c\
hat");t&&t.checked!==temporaryChatEnabled&&(t.checked=temporaryChatEnabled);const n=get("welcome-def\
ault-content");n&&n.classList.toggle("hidden",temporaryChatEnabled);const i=get("welcome-temporary-c\
ontent");i&&i.classList.toggle("hidden",!temporaryChatEnabled),temporaryChatEnabled||(tempChatExpiresAtMs=
null),updateTemporaryChatDescriptionText(),updateCurrentChatHeaderUi()}r(setTemporaryChatUiState,"se\
tTemporaryChatUiState");function stopTemporaryChatHeartbeat(){tempChatHeartbeatTimer&&(clearInterval(
tempChatHeartbeatTimer),tempChatHeartbeatTimer=null),tempChatHeartbeatIntervalMs=0,tempChatHeartbeatInFlight=
!1}r(stopTemporaryChatHeartbeat,"stopTemporaryChatHeartbeat");function canHeartbeatTemporaryChat(){return!!(temporaryChatEnabled&&
currentThreadId&&document.visibilityState==="visible")}r(canHeartbeatTemporaryChat,"canHeartbeatTemp\
oraryChat");async function sendTemporaryChatHeartbeat(e=!1){if(canHeartbeatTemporaryChat()&&!(tempChatHeartbeatInFlight&&
!e)){tempChatHeartbeatInFlight=!0;try{const t=await apiFetch("/api/temporary_chat/heartbeat",{method:"\
POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({thread_id:currentThreadId,active:!0})}),
n=await t.json().catch(()=>({}));t.ok&&n&&applyTemporaryChatRuntimeMeta(n),t.ok&&n&&n.is_temporary===
!1&&(setTemporaryChatUiState(!1),stopTemporaryChatHeartbeat())}catch{}finally{tempChatHeartbeatInFlight=
!1}}}r(sendTemporaryChatHeartbeat,"sendTemporaryChatHeartbeat");function ensureTemporaryChatHeartbeat(e=!1){
if(!temporaryChatEnabled||!currentThreadId){stopTemporaryChatHeartbeat();return}const t=getTemporaryChatHeartbeatIntervalMs();
(!tempChatHeartbeatTimer||tempChatHeartbeatIntervalMs!==t)&&(tempChatHeartbeatTimer&&clearInterval(tempChatHeartbeatTimer),
tempChatHeartbeatIntervalMs=t,tempChatHeartbeatTimer=setInterval(()=>{sendTemporaryChatHeartbeat(!1)},
tempChatHeartbeatIntervalMs)),e&&sendTemporaryChatHeartbeat(!0)}r(ensureTemporaryChatHeartbeat,"ensu\
reTemporaryChatHeartbeat");async function applyTemporaryChatSetting(e){const t=!!e;if(setTemporaryChatUiState(
t),!currentThreadId)return ensureTemporaryChatHeartbeat(!0),!0;try{const n=await apiFetch(`/api/thre\
ads/${currentThreadId}/settings`,{method:"PUT",headers:{"Content-Type":"application/json"},body:JSON.
stringify({is_temporary:t})}),i=await n.json().catch(()=>({}));if(!n.ok)throw new Error(i&&i.error||
"\u8A2D\u5B9A\u66F4\u65B0\u306B\u5931\u6557\u3057\u307E\u3057\u305F");return setTemporaryChatUiState(
!!(i&&i.is_temporary)),applyTemporaryChatRuntimeMeta(i||{}),ensureTemporaryChatHeartbeat(!0),!0}catch{
return showToast("\u4E00\u6642\u30C1\u30E3\u30C3\u30C8\u8A2D\u5B9A\u306E\u66F4\u65B0\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0),!1}}r(applyTemporaryChatSetting,"applyTemporaryChatSetting");function startNewChat(e={}){
if(playChatTransition("new"),threadLoadSequence++,abortController&&abortController.abort(),cancelEdit(),
modelChosenManually=!1,restoreLatestPromptOptions(),resetUploadState(),stopTemporaryChatHeartbeat(),
setTemporaryChatUiState(!1),currentThreadTitle=null,tempChatExpiresAtMs=null,currentThreadId=null,typeof resetPromptBubbleCollapseState==
"function"&&resetPromptBubbleCollapseState(),renderBranchOrigin(null),allMessages=[],promptHistory=[],
historyIndex=-1,tempPrompt="",threadHasOlderMessages=!1,oldestLoadedMessageId=null,loadingOlderMessages=
!1,currentLeafId=null,currentParentId=null,currentThreadPending=null,updateTotalTokenBar(0),typeof window.
__refreshAdminThreadEncState=="function")try{window.__refreshAdminThreadEncState()}catch{}e.skipHistory||
history.pushState({},"","/"),get("chat-container").innerHTML="",get("welcome-screen").classList.remove(
"hidden"),updateCurrentChatHeaderUi(),get("thread-custom-instruction")&&(get("thread-custom-instruct\
ion").value=""),get("enable-skills")&&(get("enable-skills").checked=!0),get("enable-prompt-cache")&&
(get("enable-prompt-cache").checked=!1,updatePromptCacheUi()),e.preserveSkill?activeSkill&&applyActiveSkill(
activeSkill):applyActiveSkill(null),!e.preserveProject&&typeof window.closeProjectView=="function"?window.
closeProjectView({skipHistory:!0,keepWelcome:!0}):e.preserveProject&&typeof window.setActiveProjectContext==
"function"&&window.setActiveProjectContext(e.projectId||(typeof window.getActiveProjectId=="function"?
window.getActiveProjectId():null),e.projectName||""),loadThreads();const t=threadLoadSequence;fetchSettingsSnapshot().
then(n=>{if(threadLoadSequence!==t||currentThreadId||modelChosenManually||e.preserveSkill&&activeSkill)
return;const i=n.use_last_chat_settings&&n.last_model||n.default_model;i&&MODELS.some(a=>a.items.some(
o=>o.id===i))&&selectModelById(i)}).catch(n=>console.warn("Failed to load chat defaults",n)),window.
innerWidth<768&&get("overlay").click()}r(startNewChat,"startNewChat");let threadModalLoadSeq=0;window.
openThreadModal=async()=>{if(!currentThreadId)try{const i=await(await apiFetch(CHAT_CONFIG.urls.handleThreads,
{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({is_temporary:temporaryChatEnabled,
project_id:typeof window.getActiveProjectId=="function"?window.getActiveProjectId():null})})).json();
currentThreadId=i.id!==null&&i.id!==void 0?String(i.id):i.id,setTemporaryChatUiState(!!(i&&i.is_temporary)),
setCurrentChatHeaderTitle(i&&i.title),applyTemporaryChatRuntimeMeta(i||{}),ensureTemporaryChatHeartbeat(
!0),history.pushState({},"","/c/"+i.id),loadThreads()}catch{showToast("\u30C1\u30E3\u30C3\u30C8\u306E\u4F5C\u6210\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0);return}const e=++threadModalLoadSeq,t=String(currentThreadId);modalThreadId=t,showModal(
"thread-modal"),location.pathname!=="/chat-settings"&&history.pushState({modal:"thread"},"","/chat-s\
ettings");try{const[n,i]=await Promise.all([apiFetch(CHAT_CONFIG.urls.handleSettingsQuery),apiFetch(
`/api/threads/${t}/settings`)]);if(e!==threadModalLoadSeq||modalThreadId!==t)return;if(n.ok){const a=await n.
json(),o=get("thread-app-global-sys-prompt-preview");o&&(o.value=a.global_system_prompt_effective||"");
const l=get("thread-app-global-sys-prompt-preview-status");l&&(a.global_system_prompt_enabled===!1?l.
textContent="\u73FE\u5728\u306F\u7121\u52B9\u5316\u3055\u308C\u3066\u3044\u307E\u3059\u3002":a.global_system_prompt_uses_time_fallback?
l.textContent="\u7BA1\u7406\u8005\u8A2D\u5B9A\u304C\u7A7A\u6B04\u306E\u305F\u3081\u3001\u6642\u523B\u306E\u65E2\u5B9A\u30D7\u30ED\u30F3\u30D7\u30C8\u304C\u9069\u7528\u3055\u308C\u3066\u3044\u307E\u3059\u3002":
l.textContent="\u7BA1\u7406\u8005\u304C\u8A2D\u5B9A\u3057\u305F\u5168\u4F53\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\u304C\u9069\u7528\u3055\u308C\u3066\u3044\u307E\u3059\u3002"),
get("thread-global-sys-prompt")&&(get("thread-global-sys-prompt").value=a.system_prompt||""),get("th\
read-global-sys-prompt-enabled")&&(get("thread-global-sys-prompt-enabled").checked=a.system_prompt_enabled!==
!1),get("thread-apply-global-sys-prompt")&&(get("thread-apply-global-sys-prompt").checked=a.apply_global_system_prompt!==
!1),window.ensureThreadAutoSystemPromptCard(),get("thread-apply-auto-sys-prompt-notices")&&(get("thr\
ead-apply-auto-sys-prompt-notices").checked=a.apply_auto_system_prompt_notices!==!1),window.applyAutoSystemPromptConfigToForm(
"thread",a.auto_system_prompt_notices_config||{})}if(i.ok){const a=await i.json();if(e!==threadModalLoadSeq||
modalThreadId!==t)return;const o=get("thread-custom-instruction");o&&(o.value=a.custom_instruction||
"");const l=get("thread-include-global-instruction");l&&(l.checked=a.include_global_instruction!==!1),
typeof window.syncThreadProjectSettingsModal=="function"&&window.syncThreadProjectSettingsModal(a)}}catch{
showToast("\u30C1\u30E3\u30C3\u30C8\u8A2D\u5B9A\u306E\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}},window.closeThreadModal=(e=!1)=>{hideModal("thread-modal"),!e&&location.pathname==="/c\
hat-settings"&&history.back()},get("save-thread-settings-btn").onclick=async()=>{const e=modalThreadId;
if(sendClientDebugLog("info","Save clicked for thread: "+e),!e)return;const t=get("save-thread-setti\
ngs-btn"),n=t?t.textContent:"";t&&(t.disabled=!0,t.textContent="\u4FDD\u5B58\u4E2D...");const i=get(
"thread-custom-instruction"),a=i?i.value:"",o=get("thread-include-global-instruction"),l=o?o.checked:
!0,c=get("thread-include-project-instruction"),d=c?c.checked:!0,m=get("thread-project-select"),g={custom_instruction:a,
include_global_instruction:l,include_project_instruction:d};m&&(g.project_id=m.value||null);const b=get(
"thread-global-sys-prompt"),y=get("thread-global-sys-prompt-enabled");let w=null;try{w=b||y?{system_prompt:b?
b.value:"",system_prompt_enabled:y?y.checked:!0,apply_global_system_prompt:get("thread-apply-global-\
sys-prompt")?get("thread-apply-global-sys-prompt").checked:!0,apply_auto_system_prompt_notices:get("\
thread-apply-auto-sys-prompt-notices")?get("thread-apply-auto-sys-prompt-notices").checked:!0,auto_system_prompt_notices_config:window.
collectAutoSystemPromptConfigFromForm("thread")}:null}catch(x){sendClientDebugLog("error","Payload c\
onstruction failed: "+x.message),showToast("\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0),t&&(t.disabled=!1,t.textContent=n||"\u4FDD\u5B58");return}try{sendClientDebugLog("info",
"Starting PUT request for thread: "+e);const x=await apiFetch(`/api/threads/${e}/settings`,{method:"\
PUT",headers:{"Content-Type":"application/json"},body:JSON.stringify(g)});let k=null;if(x.ok)try{k=await x.
clone().json()}catch{}sendClientDebugLog("info","PUT request finished, status: "+x.status);let S=!0;
if(w){sendClientDebugLog("info","Starting POST request for user settings");const C=await apiFetch(CHAT_CONFIG.
urls.handleSettings,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(w)});
S=C.ok,C.ok&&window.applySavedUserSystemPromptSettings(w),sendClientDebugLog("info","POST request fi\
nished, status: "+C.status)}x.ok&&S?(k&&String(currentThreadId||"")===String(e)&&typeof window.setActiveProjectContext==
"function"&&window.setActiveProjectContext(k.project_id||null,k.project_name||""),typeof window.loadProjects==
"function"&&window.loadProjects(),loadThreads(),window.closeThreadModal(),showToast("\u4FDD\u5B58\u3055\u308C\u307E\u3057\u305F",
"success")):showToast("\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",!0)}catch(x){
sendClientDebugLog("error","Save failed with error: "+x.message),showToast("\u30A8\u30E9\u30FC: "+x.
message,"error",!0)}finally{t&&(t.disabled=!1,t.textContent=n||"\u4FDD\u5B58")}},window.openCompressionModal=
()=>{syncCompressionSettingsUi(),showModal("compression-modal"),location.pathname!=="/compression"&&
history.pushState({modal:"compression"},"","/compression")},window.closeCompressionModal=(e=!1)=>{hideModal(
"compression-modal"),!e&&location.pathname==="/compression"&&history.back()},get("save-compression-s\
ettings-btn").onclick=()=>{const e=get("compression-max-size").value,t=get("compression-max-dim").value,
n=get("compression-output-type").value,i=get("compression-format-only").checked;setCompressionSettings(
e,t,n,i);const a=r((l,c)=>{get(l)&&get(c)&&(get(c).value=get(l).value)},"syncBack");a("modal-gpt-ima\
ge-size","gpt-image-size"),a("modal-gpt-image-quality","gpt-image-quality"),a("modal-gpt-image-compl\
exity","gpt-image-complexity"),a("modal-gpt-image-format","gpt-image-format"),a("modal-gpt-image-com\
pression","gpt-image-compression"),a("modal-gpt-image-frame-count","gpt-image-frame-count"),a("modal\
-gpt-image-frame-duration","gpt-image-frame-duration"),a("modal-gemini-image-task","gemini-image-tas\
k"),a("modal-gemini-image-aspect","gemini-image-aspect"),a("modal-gemini-image-size","gemini-image-s\
ize"),a("modal-gemini-image-background","gemini-image-background"),a("modal-gemini-image-format","ge\
mini-image-format"),a("modal-gemini-image-custom-size","gemini-image-custom-size"),a("modal-gemini-i\
mage-person-generation","gemini-image-person-generation"),a("modal-grok-image-aspect","grok-image-as\
pect"),a("modal-grok-image-resolution","grok-image-resolution"),a("modal-grok-image-quality","grok-i\
mage-quality"),IDEOGRAM_IMAGE_FIELDS.forEach(l=>a(`modal-ideogram-image-${l}`,`ideogram-image-${l}`)),
a("modal-ocr-table-format","ocr-table-format"),a("modal-ocr-pages","ocr-pages");const o=r((l,c)=>{get(
l)&&get(c)&&(get(c).checked=get(l).checked)},"syncBackChk");o("modal-ocr-extract-header","ocr-extrac\
t-header"),o("modal-ocr-extract-footer","ocr-extract-footer"),o("modal-ocr-include-blocks","ocr-incl\
ude-blocks"),o("modal-ocr-include-images","ocr-include-images"),o("modal-gemini-image-search","gemin\
i-image-search"),typeof updateGeminiImageUi=="function"&&updateGeminiImageUi(),window.closeCompressionModal(),
showToast("\u8A2D\u5B9A\u3092\u4FDD\u5B58\u3057\u307E\u3057\u305F","success")};async function deleteSkill(e,t){
e.stopPropagation(),confirm("Delete?")&&(await apiFetch(CHAT_CONFIG.urls.handleSkillItem.replace("0",
t),{method:"DELETE"}),loadSkills())}r(deleteSkill,"deleteSkill");function renameThread(e,t){var b;e.
stopPropagation();const n=get("thread-rename-modal"),i=get("thread-rename-form"),a=get("thread-renam\
e-input"),o=get("thread-rename-save"),l=get("thread-rename-cancel"),c=get("thread-rename-error"),d=e.
currentTarget;a.value=((b=d.closest("[data-thread-id]"))==null?void 0:b.dataset.threadTitle)||"",c.textContent=
"",o.disabled=!1;let m=!1;const g=r(()=>{m||(hideModal("thread-rename-modal"),d.focus())},"close");l.
onclick=g,n.onclick=y=>{y.target===n&&g()},n.onkeydown=y=>{y.key==="Escape"&&(y.preventDefault(),y.stopPropagation(),
g()),y.key==="Tab"&&(y.shiftKey&&document.activeElement===a?(y.preventDefault(),l.focus()):!y.shiftKey&&
document.activeElement===l&&(y.preventDefault(),a.focus()))},i.onsubmit=async y=>{y.preventDefault();
const w=a.value.trim();if(m||!w){w||a.focus();return}m=!0,o.disabled=!0,l.disabled=!0;try{const x=await apiFetch(
CHAT_CONFIG.urls.updateTitle.replace("0",t),{method:"PUT",headers:{"Content-Type":"application/json"},
body:JSON.stringify({title:w})}),k=await x.json();if(!x.ok)throw new Error("rename failed");currentThreadId===
String(t)&&setCurrentChatHeaderTitle(k.title||w),m=!1,g(),loadThreads(),typeof window.refreshViewingProjectThreads==
"function"&&window.refreshViewingProjectThreads()}catch{c.textContent="\u540D\u524D\u306E\u5909\u66F4\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002\u3082\u3046\u4E00\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044\u3002"}finally{
m=!1,o.disabled=!1,l.disabled=!1}},l.disabled=!1,showModal("thread-rename-modal"),a.focus()}r(renameThread,
"renameThread");async function deleteThread(e,t){e.stopPropagation(),confirm("Delete?")&&(await apiFetch(
CHAT_CONFIG.urls.handleThreadItem.replace("0",t),{method:"DELETE"}),currentThreadId===t?startNewChat():
loadThreads())}r(deleteThread,"deleteThread");async function deleteMessage(e,t){!t&&!confirm("Delete\
 this message and subsequent history?")||(await apiFetch(CHAT_CONFIG.urls.deleteMessage.replace("0",
e),{method:"DELETE"}),loadMessages(currentThreadId))}r(deleteMessage,"deleteMessage");let activePdfPrintFrame=null;
const PDF_IMAGE_EXTS=new Set(["jpg","jpeg","png","webp","gif","bmp","avif","svg"]),PDF_PRINT_ROUTE=CHAT_CONFIG.
urls.exportThreadPdf,pdfEscapeAttr=r(e=>escapeHtml(e==null?"":String(e)),"pdfEscapeAttr"),pdfFormatTimestamp=r(
e=>{if(!e)return"";try{const t=new Date(e);return Number.isNaN(t.getTime())?String(e):new Intl.DateTimeFormat(
"ja-JP",{year:"numeric",month:"2-digit",day:"2-digit",hour:"2-digit",minute:"2-digit",second:"2-digi\
t"}).format(t)}catch{return String(e)}},"pdfFormatTimestamp"),pdfNormalizeAttachmentPath=r(e=>{if(!e)
return"";let t=String(e).trim();if(!t)return"";try{t.includes("://")&&(t=new URL(t,window.location.origin).
pathname||"")}catch{}t.includes("?")&&(t=t.split("?",1)[0]),t.includes("#")&&(t=t.split("#",1)[0]),t=
t.replace(/^\/+/,""),t.startsWith("files/")&&(t=t.slice(6));try{t=decodeURIComponent(t)}catch{}return t},
"pdfNormalizeAttachmentPath"),buildPdfAttachmentUrl=r(e=>{const t=pdfNormalizeAttachmentPath(e);return t?
`${window.location.origin}/files/${encodeURI(t)}`:""},"buildPdfAttachmentUrl"),buildPdfAttachmentPreviewUrl=r(
e=>{const t=pdfNormalizeAttachmentPath(e);return t?`${window.location.origin}/${PDF_IMAGE_EXTS.has((t.
split(".").pop()||"").toLowerCase())?"files/thumb/":"files/"}${encodeURI(t)}`:""},"buildPdfAttachmen\
tPreviewUrl"),buildPdfMessageAttachments=r(e=>(Array.isArray(e&&e.attachments)?e.attachments:[]).map(
n=>{const i=pdfNormalizeAttachmentPath(n&&n.path?n.path:n);if(!i)return null;const a=n&&n.filename?n.
filename:i.split("/").pop(),o=n&&n.source?String(n.source):"attachment",l=!!(n&&n.is_image),c=n&&n.url?
n.url:buildPdfAttachmentUrl(i),d=n&&n.preview_url?n.preview_url:buildPdfAttachmentPreviewUrl(i);return{
path:i,filename:a,source:o,isImage:l,url:c,previewUrl:d}}).filter(Boolean),"buildPdfMessageAttachmen\
ts"),buildPdfDocumentHtml=r(e=>{const t=e&&e.thread?e.thread:{},n=Array.isArray(e&&e.messages)?e.messages:
[],a=n.some(d=>maybeNeedsMathJax(d.content)||maybeNeedsMathJax(d.thought_text))?`
        <script src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js" id="MathJax-script" as\
ync data-cfasync="false"><\/script>`:"",o=t.title||"AI Chat",l=[{label:"Exported At",value:pdfFormatTimestamp(
e&&e.generated_at)},{label:"Leaf Message",value:e&&e.leaf_id?`#${e.leaf_id}`:"none"},{label:"Message\
s",value:String(n.length)},{label:"Version",value:`AI Playground ${appVersion}`}],c=n.map(d=>{const m=d.
role==="user",g=d.quote_text?`<div class="quote"><strong>Quote</strong><br>${escapeHtml(d.quote_text)}\
</div>`:"",b=d.thought_text?`<div class="thought">${escapeHtml(d.thought_text)}</div>`:"",y=!m&&typeof window.
buildMathStepsPdfHtml=="function"?window.buildMathStepsPdfHtml(d.content||"",d.math_steps_state):"",
w=m?`<div class="content" style="white-space: pre-wrap;">${escapeHtml(d.content||"")}</div>`:`<div c\
lass="content">${y||sanitizeMarkdownHtml(d.content||"")}</div>`,x=buildPdfMessageAttachments(d),k=x.
length?`<div class="attachments">${x.map(E=>E.isImage?`<div class="attachment"><img src="${pdfEscapeAttr(
E.previewUrl)}" alt="${pdfEscapeAttr(E.filename)}"><div class="file-caption">${pdfEscapeAttr(E.filename)}\
</div></div>`:`<div class="attachment"><a class="file" href="${pdfEscapeAttr(E.url)}" target="_blank\
" rel="noreferrer noopener"><span class="file-icon">\u{1F4C4}</span><span><span class="file-name">${pdfEscapeAttr(
E.filename)}</span><span class="file-source">${pdfEscapeAttr(E.source)}</span></span></a></div>`).join(
"")}</div>`:"",S=[];d.model&&!m&&S.push(d.model),d.tokens!==null&&d.tokens!==void 0&&S.push(`tokens:${d.
tokens}`),d.tokens_in!==null&&d.tokens_in!==void 0&&S.push(`in:${d.tokens_in}`),d.tokens_out!==null&&
d.tokens_out!==void 0&&S.push(`out:${d.tokens_out}`),d.tokens_thought!==null&&d.tokens_thought!==void 0&&
S.push(`thought:${d.tokens_thought}`),d.is_encrypted&&S.push("encrypted"),d.parent_id!==null&&d.parent_id!==
void 0&&S.push(`parent:#${d.parent_id}`);const C=S.length?`<div class="message-meta">${pdfEscapeAttr(
S.join(" \u2022 "))}</div>`:"";return`
                    <article class="message ${m?"user":"ai"}">
                        <div class="message-head">
                            <div class="message-role" style="color:${m?"var(--user)":"var(--ai)"}"><\
span class="dot"></span><span>${m?"User":"Assistant"}</span></div>
                            <div class="message-time">${pdfEscapeAttr(pdfFormatTimestamp(d.timestamp))}\
</div>
                        </div>
                        <div class="message-body">
                            ${g}
                            ${w}
                            ${b}
                            ${k}
                            ${C}
                        </div>
                    </article>
                `}).join("");return`
        <!DOCTYPE html>
        <html lang="ja">
        <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>${pdfEscapeAttr(o)} - PDF Export</title>
        ${a}
        <style>
        :root { --ink:#0f172a; --muted:#475569; --line:#dbe3ee; --panel:#fff; --panel-soft:#f8fafc; \
--user:#0ea5e9; --ai:#10b981; --accent:#0f766e; }
        * { box-sizing: border-box; }
        html, body { margin: 0; padding: 0; }
        body { font-family: "Noto Sans JP", system-ui, sans-serif; color: var(--ink); background: li\
near-gradient(180deg, #eef4fb 0%, #f8fbff 45%, #eef2f7 100%); }
        .page { max-width: 980px; margin: 0 auto; padding: 24px 18px 48px; }
        .cover { position: relative; overflow: hidden; border-radius: 26px; padding: 26px 24px; colo\
r: #eff6ff; background: linear-gradient(135deg, #0f172a 0%, #0b3b57 56%, #0f766e 100%); box-shadow: \
0 24px 48px rgba(15, 23, 42, 0.18); }
        .cover h1 { margin: 0 0 8px; font-size: 40px; line-height: 1.1; }
        .cover p { margin: 0; max-width: 72ch; color: rgba(226, 232, 240, 0.88); font-size: 14px; li\
ne-height: 1.8; }
        .meta-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; mar\
gin-top: 18px; }
        .meta-card { padding: 12px 14px; border-radius: 16px; background: rgba(15, 23, 42, 0.2); bor\
der: 1px solid rgba(255,255,255,0.15); }
        .meta-label { font-size: 11px; letter-spacing: 0.08em; color: rgba(226,232,240,0.68); margin\
-bottom: 6px; text-transform: uppercase; }
        .meta-value { font-size: 14px; font-weight: 700; word-break: break-word; }
        .message-list { margin-top: 20px; display: flex; flex-direction: column; gap: 16px; }
        .message { border-radius: 22px; border: 1px solid var(--line); background: var(--panel); box\
-shadow: 0 14px 30px rgba(15, 23, 42, 0.06); overflow: hidden; break-inside: avoid; page-break-insid\
e: avoid; }
        .message.user { border-left: 6px solid var(--user); }
        .message.ai { border-left: 6px solid var(--ai); }
        .message-head { display:flex; gap:10px; justify-content:space-between; align-items:flex-star\
t; padding:14px 18px 0; }
        .message-role { display:inline-flex; align-items:center; gap:8px; font-weight:900; font-size\
:13px; }
        .message-role .dot { width:10px; height:10px; border-radius:50%; background: currentColor; }\

        .message-time { color: var(--muted); font-size: 11px; white-space: nowrap; }
        .message-body { padding: 12px 18px 18px; }
        .quote { margin:0 0 12px; padding:10px 12px; border-left:4px solid rgba(14,165,233,0.7); bac\
kground: var(--panel-soft); color: var(--muted); border-radius:12px; font-size:12px; line-height:1.7\
; }
        .thought { margin: 12px 0 0; padding: 12px 14px; border-radius: 14px; background: rgba(139, \
92, 246, 0.06); border: 1px solid rgba(139, 92, 246, 0.18); color: #4c1d95; font-size: 12px; line-he\
ight: 1.8; white-space: pre-wrap; }
        .content { font-size: 14px; line-height: 1.85; word-break: break-word; }
        .content pre { overflow:auto; padding:12px 14px; border-radius:14px; background:#0b1020; col\
or:#e2e8f0; border:1px solid rgba(15,23,42,0.18); }
        .content code { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospac\
e; }
        .content blockquote { margin:12px 0; padding:8px 12px; border-left:4px solid rgba(14,165,233\
,0.65); background: rgba(14,165,233,0.06); border-radius:10px; color:#334155; }
        .content img { max-width:100%; height:auto; border-radius:14px; border:1px solid rgba(148,16\
3,184,0.28); margin:10px 0; }
        .math-steps-pdf-step { margin: 0 0 18px; }
        .math-steps-pdf-heading { margin: 0 0 8px; font-size: 15px; font-weight: 800; color: var(--a\
ccent); }
        .math-steps-pdf-note { color: var(--muted); font-size: 11px; margin-top: 4px; }
        .mathsvg-render { display:block; text-align:center; margin: 10px 0; }
        .mathsvg-render img { max-width:100%; height:auto; border-radius:12px; border:1px solid rgba\
(148,163,184,0.28); }
        .attachments { margin-top: 14px; display: grid; grid-template-columns: repeat(auto-fit, minm\
ax(180px, 1fr)); gap: 12px; }
        .attachment { border-radius: 16px; border: 1px solid var(--line); background: #f8fafc; overf\
low: hidden; break-inside: avoid; }
        .attachment img { width: 100%; height: auto; display: block; }
        .attachment .file { display:flex; gap:10px; align-items:center; padding:12px 14px; color: va\
r(--ink); text-decoration:none; }
        .file-icon { font-size: 18px; color: var(--accent); }
        .file-name { display:block; font-weight:700; font-size:13px; word-break:break-word; }
        .file-source { display:block; color: var(--muted); font-size: 11px; margin-top: 3px; }
        .file-caption { padding:10px 12px; font-size:11px; color: var(--muted); }
        .message-meta { margin-top: 14px; text-align: right; color: var(--muted); font-size: 11px; l\
ine-height: 1.7; font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }
        @media print { body { background:#fff; } .page { padding:0; max-width:none; } .cover, .messa\
ge { box-shadow:none; } .message, .attachment, .meta-card { break-inside: avoid; page-break-inside: \
avoid; } a { color: inherit; text-decoration: none; } }
        </style>
        </head>
        <body>
        <div class="page">
        <section class="cover">
        <h1>${pdfEscapeAttr(o)}</h1>
        <p>\u30B9\u30EC\u30C3\u30C9 ID: ${pdfEscapeAttr(t.public_id||"")}\u3002\u8868\u793A\u4E2D\u306E\u5C65\u6B74\u3092\u305D\u306E\u307E\u307E\u5370\u5237\u3067\u304D\u308B\u3088\u3046\u306B\u3001\u753B\u9762\u30AD\u30E3\u30D7\u30C1\
\u30E3\u3067\u306F\u306A\u304F\u5168\u30E1\u30C3\u30BB\u30FC\u30B8\u3092\u518D\u69CB\u6210\u3057\u3066\u51FA\u529B\u3057\u3066\u3044\u307E\u3059\u3002</p>
        <div class="meta-grid">
        ${l.map(d=>`<div class="meta-card"><div class="meta-label">${pdfEscapeAttr(d.label)}</div><d\
iv class="meta-value">${pdfEscapeAttr(d.value)}</div></div>`).join("")}
        </div>
        </section>
        <main id="pdf-message-list" class="message-list">${c||'<div class="meta-card" style="margin-\
top:20px;background:#fff;color:var(--muted);text-align:center;border:1px dashed rgba(148,163,184,0.5\
);padding:28px;border-radius:20px;">\u3053\u306E\u30B9\u30EC\u30C3\u30C9\u306B\u306F\u30E1\u30C3\u30BB\u30FC\u30B8\u304C\u3042\u308A\u307E\u305B\u3093\u3002</div>'}\
</main>
        </div>
        </body>
        </html>`},"buildPdfDocumentHtml");async function openThreadPdfPrintDialog(){if(!currentThreadId){
showToast("PDF\u5316\u3059\u308B\u30B9\u30EC\u30C3\u30C9\u3092\u958B\u3044\u3066\u304F\u3060\u3055\u3044",
"warning",!0);return}if(activePdfPrintFrame){showToast("PDF\u51FA\u529B\u306E\u6E96\u5099\u4E2D\u3067\u3059\u3002\u3057\u3070\u3089\u304F\u304A\u5F85\u3061\u304F\u3060\u3055\u3044\u3002",
"warning",!0);return}const e={isLock:!0};activePdfPrintFrame=e;const t=showProgressToast("PDF\u51FA\u529B\u306E\u6E96\u5099\u4E2D\u3067\
\u3059","info");t.update(5);try{const n=new URL(PDF_PRINT_ROUTE.replace("0",currentThreadId),window.
location.origin);currentLeafId!=null&&String(currentLeafId).trim()&&n.searchParams.set("leaf_id",String(
currentLeafId));const i=await apiFetch(n.toString(),{headers:{Accept:"application/json"}});if(t.update(
20),!i.ok){activePdfPrintFrame=null,t&&t.remove(),showToast("PDF\u30C7\u30FC\u30BF\u306E\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0);return}const a=await i.json().catch(()=>null);if(t.update(30),!a){activePdfPrintFrame=null,
t&&t.remove(),showToast("PDF\u30C7\u30FC\u30BF\u306E\u89E3\u6790\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0);return}const o=document.createElement("iframe");activePdfPrintFrame=o,o.setAttribute("ar\
ia-hidden","true"),o.style.position="fixed",o.style.right="0",o.style.bottom="0",o.style.width="1px",
o.style.height="1px",o.style.opacity="0",o.style.pointerEvents="none",o.style.border="0";let l=null;
const c=r(()=>{l&&(clearTimeout(l),l=null),t&&t.remove(),(activePdfPrintFrame===o||activePdfPrintFrame===
e)&&(activePdfPrintFrame=null);try{o.parentNode&&o.parentNode.removeChild(o)}catch{}},"cleanup");l=setTimeout(
()=>{activePdfPrintFrame===o&&(console.log("PDF print cleanup fallback triggered"),c())},6e4),o.onload=
async()=>{try{const g=o.contentDocument,b=o.contentWindow;if(!g||!b){c(),showToast("PDF\u5370\u5237\u30E2\u30FC\u30C0\u30EB\u306E\u6E96\u5099\u306B\u5931\u6557\u3057\
\u307E\u3057\u305F","error",!0);return}if(t.update(40),(Array.isArray(a&&a.messages)?a.messages:[]).
some(C=>maybeNeedsMathJax(C.content)||maybeNeedsMathJax(C.thought_text))&&(b.MathJax={tex:{inlineMath:[
["\\(","\\)"],["$","$"]],displayMath:[["$$","$$"],["\\[","\\]"]],processEscapes:!0},options:{ignoreHtmlClass:"\
tex2jax_ignore|mathjax_ignore",processHtmlClass:"tex2jax_process|mathjax_process"},startup:{typeset:!1}}),
t.update(50),g.fonts&&g.fonts.ready)try{await g.fonts.ready}catch{}t.update(60);const x=Array.from(g.
images||[]),k=Promise.all(x.map(C=>C.complete?Promise.resolve():new Promise(E=>{C.addEventListener("\
load",E,{once:!0}),C.addEventListener("error",E,{once:!0})})));if(await Promise.race([k,new Promise(
C=>setTimeout(C,5e3))]),t.update(80),g.getElementById("MathJax-script")){let C=0;for(;C<100&&(!b.MathJax||
typeof b.MathJax.typesetPromise!="function");)await new Promise(E=>setTimeout(E,50)),C++;if(b.MathJax&&
typeof b.MathJax.typesetPromise=="function")try{await b.MathJax.typesetPromise()}catch(E){console.error(
"PDF MathJax typeset failed",E)}}t.update(95),setTimeout(()=>{try{b.focus(),b.addEventListener("afte\
rprint",()=>{c()},{once:!0}),t.update(100),setTimeout(()=>{t&&t.remove()},1e3),b.print()}catch{c(),showToast(
"PDF\u5370\u5237\u30E2\u30FC\u30C0\u30EB\u3092\u958B\u3051\u307E\u305B\u3093\u3067\u3057\u305F","err\
or",!0)}},100)}catch{c(),showToast("PDF\u5370\u5237\u30E2\u30FC\u30C0\u30EB\u306E\u6E96\u5099\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}};const d=buildPdfDocumentHtml(a),m=new Blob([d],{type:"text/html"});o.src=URL.createObjectURL(
m),document.body.appendChild(o)}catch{t&&t.remove(),activePdfPrintFrame=null,showToast("PDF\u51FA\u529B\u4E2D\u306B\u30A8\u30E9\u30FC\u304C\u767A\
\u751F\u3057\u307E\u3057\u305F","error",!0)}}r(openThreadPdfPrintDialog,"openThreadPdfPrintDialog");
function exportCurrentThreadPdf(){openThreadPdfPrintDialog().catch(()=>{showToast("PDF\u51FA\u529B\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)})}r(exportCurrentThreadPdf,"exportCurrentThreadPdf"),window.regenerateMessage=e=>{const t=allMessages.
find(n=>n.id==e);if(!t||!t.parent_id){showToast("\u518D\u751F\u6210\u3067\u304D\u308B\u30E1\u30C3\u30BB\u30FC\u30B8\u304C\u898B\u3064\u304B\u308A\u307E\u305B\u3093",
"error",!0);return}beginEditMessage(t.parent_id,!0)};function getLibSortOrder(){const e=get("lib-sor\
t");let t=e?e.value:"";return t||(t=localStorage.getItem(LIB_SORT_KEY)||"newest"),e&&e.value!==t&&(e.
value=t),t||"newest"}r(getLibSortOrder,"getLibSortOrder");function sortLibraryFiles(e){const t=getLibSortOrder(),
n=Array.isArray(e)?e.slice():[],i=new Intl.Collator("ja",{numeric:!0,sensitivity:"base"}),a=r((d,m)=>i.
compare(d.filename||"",m.filename||""),"nameAsc"),o=r((d,m)=>i.compare(m.filename||"",d.filename||""),
"nameDesc"),l=r((d,m)=>(Number(m.ts)||0)-(Number(d.ts)||0),"tsDesc"),c=r((d,m)=>(Number(d.ts)||0)-(Number(
m.ts)||0),"tsAsc");return t==="name_asc"?n.sort((d,m)=>a(d,m)||l(d,m)):t==="name_desc"?n.sort((d,m)=>o(
d,m)||l(d,m)):t==="oldest"?n.sort((d,m)=>c(d,m)||a(d,m)):n.sort((d,m)=>l(d,m)||a(d,m)),n}r(sortLibraryFiles,
"sortLibraryFiles");function getLibSearchQuery(){const e=lib.searchQuery||(get("lib-search")?get("li\
b-search").value:"")||"";return String(e).trim().toLocaleLowerCase()}r(getLibSearchQuery,"getLibSear\
chQuery");function updateLibraryLoadMoreUi(){const e=get("lib-load-more-btn");e&&(e.hidden=!lib.hasMore||
!!lib.loading,e.disabled=!!lib.loading)}r(updateLibraryLoadMoreUi,"updateLibraryLoadMoreUi");function updateLibFavoriteFilterUi(){
const e=get("lib-favorite-filter-btn");if(!e)return;const t=!!lib.favoritesOnly;e.classList.toggle("\
is-active",t),e.setAttribute("aria-pressed",t?"true":"false");const n=e.querySelector("i");n&&(n.className=
t?"fas fa-star":"far fa-star")}r(updateLibFavoriteFilterUi,"updateLibFavoriteFilterUi");function fileNameForSearch(e){
return String(e&&e.filename||"").toLocaleLowerCase()}r(fileNameForSearch,"fileNameForSearch");function renderLibraryGrid(e=null){
const t=get("lib-grid");if(!t)return;updateLibFavoriteFilterUi(),updateLibraryLoadMoreUi();const n=Array.
isArray(e);if(n){const m=t.querySelector(".lib-empty-state");m&&m.remove()}else t.innerHTML="";if(!lib.
files||!lib.files.length){if(n)return;t.innerHTML='<div class="lib-empty-state"><div class="lib-empt\
y-icon"><i class="fas fa-folder"></i></div><p class="lib-empty-title">\u30D5\u30A1\u30A4\u30EB\u304C\u307E\u3060\u3042\u308A\u307E\u305B\u3093</p><p class="lib-\
empty-sub">\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u3057\u305F\u30D5\u30A1\u30A4\u30EB\u304C\u3053\u3053\u306B\u8868\u793A\u3055\u308C\u307E\u3059\u3002</p></div>';
const m=get("lib-total-count");m&&(m.innerText="0 files");return}const i=sortLibraryFiles(lib.files),
a=getLibSearchQuery(),o=i.filter(m=>lib.favoritesOnly&&!m.is_favorite?!1:!a||fileNameForSearch(m).includes(
a)),l=get("lib-total-count");if(l){const m=Number(lib.totalCount)||lib.files.length;lib.hasMore||a||
lib.favoritesOnly?l.innerText=`${lib.files.length} / ${m} files`:l.innerText=`${m} files`}if(!o.length){
if(n)return;const m=lib.favoritesOnly&&!a?"fa-star":"fa-search",g=lib.favoritesOnly&&!a?"\u304A\u6C17\u306B\u5165\u308A\u304C\u3042\u308A\u307E\u305B\u3093":
"\u4E00\u81F4\u3059\u308B\u30D5\u30A1\u30A4\u30EB\u304C\u3042\u308A\u307E\u305B\u3093",b=lib.favoritesOnly&&
!a?"\u30D5\u30A1\u30A4\u30EB\u306E\u661F\u30DC\u30BF\u30F3\u304B\u3089\u304A\u6C17\u306B\u5165\u308A\u306B\u8FFD\u52A0\u3067\u304D\u307E\u3059\u3002":
"\u691C\u7D22\u6761\u4EF6\u3084\u4E26\u3073\u9806\u3092\u5909\u66F4\u3057\u3066\u304F\u3060\u3055\u3044\u3002";
t.innerHTML=`<div class="lib-empty-state"><div class="lib-empty-icon"><i class="fas ${m}"></i></div>\
<p class="lib-empty-title">${g}</p><p class="lib-empty-sub">${b}</p></div>`;return}let c=0;(n?sortLibraryFiles(
e).filter(m=>lib.favoritesOnly&&!m.is_favorite?!1:!a||fileNameForSearch(m).includes(a)):o).forEach(m=>{
try{const g=renderLibraryItem(m,c++);t.appendChild(g)}catch{}})}r(renderLibraryGrid,"renderLibraryGr\
id");function openLibraryImage(e){if(!lib.files)return;const t=sortLibraryFiles(lib.files),n=getLibSearchQuery(),
a=(n?t.filter(g=>fileNameForSearch(g).includes(n)):t).filter(g=>g.type==="image"),o=lib.favoritesOnly?
a.filter(g=>g.is_favorite):a;if(!o.length)return;const l=new Map,c=get("lib-grid");c&&c.querySelectorAll(
".library-thumb-card").forEach(g=>{const b=g.dataset&&g.dataset.filepath,y=g.querySelector(".library\
-thumb-media");b&&y&&l.set(b,y)});const d=o.map(g=>({url:g.url,filename:g.filename||g.original_filename||
g.url.split("/").pop(),element:l.get(g.filepath)||null}));let m=d.findIndex(g=>g.url===e.url);m===-1&&
(m=0),openViewerWithItems(d,m)}r(openLibraryImage,"openLibraryImage");function libraryFileIcon(e){const t={
pdf:"fa-file-pdf",image:"fa-image",file:"fa-file"},n=String(e||"").toLowerCase();return n==="pdf"?t.
pdf:["png","jpg","jpeg","gif","webp","bmp","svg","heic"].includes(n)?t.image:t.file}r(libraryFileIcon,
"libraryFileIcon");function renderLibraryItem(e,t=0){const n=document.createElement("div");n.className=
"library-thumb-card",t!=null&&(n.style.animationDelay=`${Math.min(t*.035,.45)}s`);const i=e.thumbnail_url||
e.thumb_url||e.url,a=String(e.ext||(e.filename||"").split(".").pop()||"").toLowerCase(),o=e.type==="\
image"?`<img src="${escapeHtml(i)}" alt="${escapeHtml(e.filename)}" loading="lazy" decoding="async" \
class="library-thumb-media">`:`<div class="library-thumb-file"><div class="lib-file-icon"><i class="\
fas ${libraryFileIcon(a)}"></i></div><span class="lib-file-badge">${escapeHtml(a?a.toUpperCase():"FI\
LE")}</span></div>`,l=`<div class="lib-overlay"><a href="${escapeHtml(e.url)}" download="${escapeHtml(
e.filename)}" class="lib-overlay-btn" onclick="event.stopPropagation()" title="\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9"><i class="fas\
 fa-download"></i></a></div>`,c=e.is_favorite?" is-favorite":"",d=e.is_favorite?"fas fa-star":"far f\
a-star",m=e.is_favorite?"\u304A\u6C17\u306B\u5165\u308A\u304B\u3089\u5916\u3059":"\u304A\u6C17\u306B\u5165\u308A\u306B\u8FFD\u52A0",
g=`<div class="lib-thumb-actions"><button class="lib-favorite-btn lib-action-circle${c}" title="${m}\
" aria-label="${m}" aria-pressed="${e.is_favorite?"true":"false"}"><i class="${d}"></i></button><but\
ton class="lib-open-btn lib-action-circle" title="\u958B\u304F"><i class="fas fa-eye"></i></button><button cla\
ss="lib-del-btn lib-action-circle lib-del" title="\u524A\u9664"><i class="fas fa-trash"></i></button></div>`,
b=`<div class="lib-thumb-bar"><span class="lib-thumb-name" title="${escapeHtml(e.filename)}">${escapeHtml(
e.filename)}</span></div>`;n.innerHTML=`<div class="lib-thumb-media-wrap">${o}</div>${l}${g}${b}`,n.
dataset.filepath=e.filepath,n.addEventListener("mousedown",k=>{k.shiftKey&&k.preventDefault()}),n.onclick=
k=>{if(k&&k.shiftKey&&lib.anchorPath&&lib.anchorPath!==e.filepath){const S=Array.from(n.parentNode?n.
parentNode.querySelectorAll(".library-thumb-card"):[]),C=S.findIndex(F=>F.dataset.filepath===lib.anchorPath),
E=S.indexOf(n);if(C!==-1&&E!==-1){const F=Math.min(C,E),H=Math.max(C,E);for(let J=F;J<=H;J++){const O=S[J].
dataset.filepath;O&&(lib.selected.add(O),S[J].classList.add("is-selected"))}try{const J=window.getSelection&&
window.getSelection();J&&J.removeAllRanges()}catch{}window.updateLibSelectionUi();return}}lib.anchorPath=
e.filepath,lib.selected.has(e.filepath)?(lib.selected.delete(e.filepath),n.classList.remove("is-sele\
cted")):(lib.selected.add(e.filepath),n.classList.add("is-selected")),window.updateLibSelectionUi()},
lib.selected&&lib.selected.has(e.filepath)&&n.classList.add("is-selected"),n.querySelectorAll(".lib-\
open-btn").forEach(k=>{k.onclick=S=>{S.stopPropagation(),e.type==="image"?openLibraryImage(e):openFileViewer(
e.url,e.filename)}});const w=n.querySelector(".lib-del-btn");w&&(w.onclick=async k=>{k.stopPropagation(),
await deleteSingleLibraryFile(e.filepath,n)});const x=n.querySelector(".lib-favorite-btn");return x&&
(x.onclick=async k=>{k.stopPropagation(),x.disabled=!0;try{const S=await apiFetch(CHAT_CONFIG.urls.toggleFileFavorite,
{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({filepath:e.filepath})}),
C=await S.json().catch(()=>({}));if(!S.ok||typeof C.is_favorite!="boolean")throw new Error(C.error||
"favorite update failed");e.is_favorite=C.is_favorite,renderLibraryGrid(),showToast(C.is_favorite?"\u304A\
\u6C17\u306B\u5165\u308A\u306B\u8FFD\u52A0\u3057\u307E\u3057\u305F":"\u304A\u6C17\u306B\u5165\u308A\u304B\u3089\u5916\u3057\u307E\u3057\u305F",
"success")}catch{showToast("\u304A\u6C17\u306B\u5165\u308A\u306E\u66F4\u65B0\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0),x.disabled=!1}}),n}r(renderLibraryItem,"renderLibraryItem");function renderLibrarySkeleton(e){
if(e){e.innerHTML="";for(let t=0;t<12;t++){const n=document.createElement("div");n.className="lib-sk\
eleton-card",n.style.animationDelay=`${Math.min(t*.04,.5)}s`,n.innerHTML='<div class="lib-skeleton-t\
humb"></div><div class="lib-skeleton-bar"><span class="lib-skeleton-line" style="width:78%"></span><\
span class="lib-skeleton-line" style="width:45%"></span></div>',e.appendChild(n)}}}r(renderLibrarySkeleton,
"renderLibrarySkeleton");function addLibraryFileFromPath(e){if(!e||(lib.fileSet||(lib.fileSet=new Set),
lib.fileSet.has(e)))return;const t=e.split("/").pop()||e,n=(t.split(".").pop()||"").toLowerCase(),i=[
"png","jpg","jpeg","webp","gif"].includes(n)?"image":"file",a=FILE_BASE_URL+e,o=i==="image"?FILE_THUMB_BASE_URL+
e:null,l={filename:t,original_filename:t,filepath:e,url:a,thumbnail_url:o,type:i,ext:n,ts:Math.floor(
Date.now()/1e3)};setAttachmentNameForPath(e,t),lib.fileSet.add(e),lib.files||(lib.files=[]),lib.files.
unshift(l),get("lib-grid")&&lib.modal&&lib.modal.classList.contains("modal-open")&&renderLibraryGrid()}
r(addLibraryFileFromPath,"addLibraryFileFromPath");async function renameSelectedLibraryFile(){if(!lib.
selected||lib.selected.size!==1)return;const e=Array.from(lib.selected)[0],t=(lib.files||[]).find(o=>o.
filepath===e),n=t&&t.filename||e.split("/").pop()||e,i=prompt("\u65B0\u3057\u3044\u30D5\u30A1\u30A4\u30EB\u540D\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
n);if(i===null)return;const a=(i||"").trim();if(!a){showToast("\u30D5\u30A1\u30A4\u30EB\u540D\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}try{const o=await apiFetch(CHAT_CONFIG.urls.renameLibraryFile,{method:"POST",headers:{
"Content-Type":"application/json"},body:JSON.stringify({filepath:e,filename:a})}),l=await o.json().catch(
()=>({}));if(!o.ok){showToast(l.error||"\u540D\u524D\u5909\u66F4\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0);return}t&&(t.filename=l.filename||a,setAttachmentNameForPath(e,t.filename));const c=get(
"upload-list");c&&c.querySelectorAll("[data-filename]").forEach(d=>{d.getAttribute("data-filename")===
e&&setRowAttachmentName(d,t?t.filename:l.filename||a)}),renderLibraryGrid(),window.updateLibSelectionUi(),
showToast("\u30D5\u30A1\u30A4\u30EB\u540D\u3092\u5909\u66F4\u3057\u307E\u3057\u305F","success")}catch{
showToast("\u540D\u524D\u5909\u66F4\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",!0)}}r(renameSelectedLibraryFile,
"renameSelectedLibraryFile");async function deleteSingleLibraryFile(e,t){if(e&&confirm("\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F"))
try{await apiFetch(CHAT_CONFIG.urls.deleteFilesBatch,{method:"POST",headers:{"Content-Type":"applica\
tion/json"},body:JSON.stringify({filenames:[e]})}),t&&t.parentNode&&t.remove(),lib.files&&(lib.files=
lib.files.filter(n=>n.filepath!==e)),lib.fileSet&&lib.fileSet.delete(e),lib.selected.delete(e),renderLibraryGrid(),
window.updateLibSelectionUi()}catch{showToast("\u524A\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}}r(deleteSingleLibraryFile,"deleteSingleLibraryFile");function closeFileUsageModal(){hideModal(
"lib-usage-modal")}r(closeFileUsageModal,"closeFileUsageModal"),window.closeFileUsageModal=closeFileUsageModal;
async function showSelectedFileUsage(){if(!lib.selected||lib.selected.size!==1)return;const e=Array.
from(lib.selected)[0],t=(lib.files||[]).find(a=>a&&a.filepath===e),n=get("lib-usage-title"),i=get("l\
ib-usage-list");if(i){n&&(n.textContent=t&&(t.filename||t.original_filename)||e.split("/").pop()||e),
i.innerHTML='<div class="text-sm text-gray-400 text-center py-8"><i class="fas fa-spinner fa-spin mr\
-2"></i>\u8AAD\u307F\u8FBC\u307F\u4E2D\u2026</div>',showModal("lib-usage-modal");try{const a=new URL(
CHAT_CONFIG.urls.getFileUsageChats,window.location.origin);a.searchParams.set("filepath",e);const o=await apiFetch(
a.toString(),{cache:"no-store",headers:{Accept:"application/json"}}),l=await o.json().catch(()=>({}));
if(!o.ok)throw new Error(l.error||`HTTP ${o.status}`);const c=Array.isArray(l.chats)?l.chats:[];if(!c.
length){i.innerHTML='<div class="text-sm text-gray-400 text-center py-8"><i class="fas fa-comment-do\
ts text-xl mb-2 block"></i>\u3053\u306E\u30D5\u30A1\u30A4\u30EB\u3092\u4F7F\u7528\u3057\u3066\u3044\u308B\u30C1\u30E3\u30C3\u30C8\u306F\u3042\u308A\u307E\u305B\u3093\u3002</div>';
return}if(i.innerHTML="",c.forEach(d=>{const m=document.createElement("div");m.className="flex items\
-center gap-3 rounded-lg border border-gray-700 bg-gray-800/70 p-3";const g=d.updated_at?new Date(d.
updated_at).toLocaleString():"";m.innerHTML=`<div class="min-w-0 flex-1"><div class="text-sm text-gr\
ay-200 truncate" title="${escapeHtml(d.title||"")}">${escapeHtml(d.title||"\u65B0\u3057\u3044\u30C1\u30E3\u30C3\u30C8")}\
</div><div class="text-[11px] text-gray-500 mt-1">${escapeHtml(g)}</div></div><button type="button" \
class="lib-action-btn lib-btn-accent shrink-0"><i class="fas fa-folder"></i><span>\u958B\u304F</span></button>`;
const b=m.querySelector("button");b&&(b.onclick=async()=>{closeFileUsageModal(),window.closeLibModal&&
window.closeLibModal(!0),await loadMessages(String(d.id))}),i.appendChild(m)}),l.has_more){const d=document.
createElement("p");d.className="text-[11px] text-gray-500 text-center pt-2",d.textContent="\u8868\u793A\u3067\u304D\u308B\u30C1\u30E3\u30C3\u30C8\
\u306F\u6700\u5927100\u4EF6\u3067\u3059\u3002",i.appendChild(d)}}catch{i.innerHTML='<div class="text\
-sm text-red-300 text-center py-8"><i class="fas fa-exclamation-triangle mr-2"></i>\u4F7F\u7528\u30C1\u30E3\u30C3\u30C8\u306E\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002\
</div>'}}}r(showSelectedFileUsage,"showSelectedFileUsage");async function loadLibraryFiles(e=!1){const t=get(
"lib-grid"),n=get("lib-load-more-btn");if(lib.loading||e&&!lib.hasMore)return;lib.loading=!0,e||(lib.
nextOffset=0,lib.totalCount=0,lib.hasMore=!1),e||renderLibrarySkeleton(t);let i=null;const a=CHAT_CONFIG.
urls.getFilesLib;let o=null,l=!1;try{const d=getLibSortOrder(),m=getLibSearchQuery(),g=e?lib.nextOffset:
0,b=new URLSearchParams({limit:String(LIBRARY_PAGE_SIZE),offset:String(g),sort:d,q:m,favorites_only:lib.
favoritesOnly?"1":"0"}),y=await apiFetch(a+"?"+b.toString(),{cache:"no-store",headers:{Accept:"appli\
cation/json"}});if(!y.ok)throw new Error("HTTP "+y.status);o=await y.json(),l=!0}catch(d){i=d}if(!l){
console.error("Library load failed:",i),!e&&t?t.innerHTML='<div class="lib-empty-state"><div class="\
lib-empty-icon"><i class="fas fa-exclamation-triangle"></i></div><p class="lib-empty-title">\u30E9\u30A4\u30D6\u30E9\u30EA\u306E\u8AAD\u307F\
\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F</p><p class="lib-empty-sub">\u901A\u4FE1\u72B6\u6CC1\u3092\u78BA\u8A8D\u3057\u3066\u6642\u9593\u3092\u304A\u3044\u3066\u518D\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044\u3002</p></div>':
e&&showToast("\u8FFD\u52A0\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002\u3082\u3046\u4E00\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044\u3002",
"error",!0),lib.loading=!1,n&&(n.disabled=!1,n.hidden=!lib.hasMore);return}let c=Array.isArray(o)?o:
o&&Array.isArray(o.files)?o.files:[];o&&!Array.isArray(o)&&(lib.totalCount=Number(o.total)||0,lib.hasMore=
!!o.has_more,lib.nextOffset=(Number(o.offset)||0)+(Number(o.limit)||c.length));try{const d=FILE_BASE_URL,
m=FILE_THUMB_BASE_URL,g=new Set(c.map(y=>y&&y.filepath).filter(Boolean));(!e&&Array.isArray(currentImageUrls)?
currentImageUrls:[]).forEach(y=>{if(c.length>=LIBRARY_PAGE_SIZE||!y||g.has(y))return;const w=getAttachmentNameForPath(
y)||y.split("/").pop()||y,x=(w.split(".").pop()||"").toLowerCase(),k=["png","jpg","jpeg","webp","gif"].
includes(x)?"image":"file",S=k==="image"?m+y:null;c.unshift({filename:w,original_filename:w,filepath:y,
url:d+y,thumbnail_url:S,type:k,ext:x,is_favorite:!1,ts:Math.floor(Date.now()/1e3)}),g.add(y)})}catch{}
try{lib.selected||(lib.selected=new Set),e||lib.selected.clear();const d=c.filter(g=>g&&g.filepath&&
g.url);let m=[];if(e){const g=new Set(lib.files.map(b=>b.filepath));m=d.filter(b=>!g.has(b.filepath)),
lib.files.push(...m)}else lib.files=d;lib.files.forEach(g=>{g&&g.filepath&&setAttachmentNameForPath(
g.filepath,g.filename||g.original_filename||"")}),lib.fileSet=new Set(lib.files.map(g=>g.filepath)),
lib.totalCount||(lib.totalCount=lib.files.length),window.updateLibSelectionUi(),renderLibraryGrid(e?
m:null)}catch(d){i=i||d}i&&t&&(console.error("Library load failed:",i),e?showToast("\u8FFD\u52A0\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002\u3082\u3046\
\u4E00\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044\u3002","error",!0):t.innerHTML='<div class="l\
ib-empty-state"><div class="lib-empty-icon"><i class="fas fa-exclamation-triangle"></i></div><p clas\
s="lib-empty-title">\u30E9\u30A4\u30D6\u30E9\u30EA\u306E\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F</p><p class="lib-empty-sub">\u901A\u4FE1\u72B6\u6CC1\u3092\u78BA\u8A8D\u3057\u3066\u6642\u9593\u3092\u304A\u3044\u3066\u518D\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044\u3002</p></div\
>'),lib.loading=!1,n&&(n.disabled=!1,n.hidden=!lib.hasMore)}r(loadLibraryFiles,"loadLibraryFiles");async function deleteSelectedFiles(){
if(confirm("\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F"))try{await apiFetch(CHAT_CONFIG.urls.deleteFilesBatch,
{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({filenames:Array.from(
lib.selected)})}),loadLibraryFiles()}catch{alert("\u524A\u9664\u30A8\u30E9\u30FC")}}r(deleteSelectedFiles,
"deleteSelectedFiles");function attachSelectedLibraryFiles(){if(!lib.selected.size)return;const e=getModelMediaSupport(
get("model-select").value);let t=0,n=0;if(Array.from(lib.selected).forEach(a=>{const o=isAudioPath(a),
l=isVideoPath(a);if(o&&!e.audio||l&&!e.video){o&&(t+=1),l&&(n+=1);return}const c=normalizeAttachmentPath(
a);if(!c)return;const d=(lib.files||[]).find(m=>m&&m.filepath===a);d&&d.filename&&setAttachmentNameForPath(
c,d.filename),currentImageUrls.includes(c)||currentImageUrls.push(c),setAttachmentSourceForPath(c,"l\
ibrary")}),syncUploadRowsFromCurrent(),updateFilePreview(),lib.selected.clear(),window.updateLibSelectionUi(),
window.closeLibModal(),t||n){const a=[];t&&a.push(`${t}\u4EF6\u306E\u97F3\u58F0`),n&&a.push(`${n}\u4EF6\u306E\u52D5\
\u753B`),showToast(`\u3053\u306E\u30E2\u30C7\u30EB\u306F${a.join("\u30FB")}\u5165\u529B\u306B\u975E\u5BFE\u5FDC\u306E\u305F\u3081\u9664\u5916\u3057\u307E\u3057\u305F`,
"error",!0)}else showToast("\u30E9\u30A4\u30D6\u30E9\u30EA\u304B\u3089\u6DFB\u4ED8\u3057\u307E\u3057\u305F",
"success")}r(attachSelectedLibraryFiles,"attachSelectedLibraryFiles");function downloadSelectedLibraryFiles(){
if(!lib.selected||!lib.selected.size)return;const e=Array.from(lib.selected);e.forEach(t=>{const n=(lib.
files||[]).find(i=>i&&i.filepath===t);if(n&&n.url){const i=document.createElement("a");i.href=n.url,
i.download=n.filename||n.original_filename||t.split("/").pop()||"file",document.body.appendChild(i),
i.click(),document.body.removeChild(i)}}),showToast(`${e.length}\u4EF6\u306E\u30D5\u30A1\u30A4\u30EB\u3092\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9\u3057\u307E\u3057\u305F`,
"success")}r(downloadSelectedLibraryFiles,"downloadSelectedLibraryFiles"),window.showLegal=async e=>{
const t=e==="terms"?"\u5229\u7528\u898F\u7D04":"\u30D7\u30E9\u30A4\u30D0\u30B7\u30FC\u30DD\u30EA\u30B7\u30FC";
get("legal-title").innerText=t,showModal("legal-modal");const n=await apiFetch("/static/legal/"+e+".\
md?t="+Date.now());if(!n.ok)return;const i=await n.text();get("legal-content").innerHTML=sanitizeMarkdownHtml(
i)},window.showAlphaInfo=()=>{if(typeof showModal=="function"){showModal("alpha-info-modal");return}
const e=get("alpha-info-modal");e&&(e.classList.remove("hidden"),e.style.display="flex")},window.copyCode=
(e,t)=>{const n=decodeURIComponent(t),i=r(()=>{const a=e.getAttribute("data-copy")||"";e.innerHTML=a===
"output"?'<i class="fas fa-align-left"></i>':'<i class="fas fa-copy"></i>'},"restoreIcon");copyToClipboard(
n,()=>{e.innerHTML='<i class="fas fa-check"></i>',setTimeout(i,2e3)},a=>{console.error(a),e.innerHTML=
'<i class="fas fa-times"></i>',setTimeout(i,2e3)})},window.copyMessage=(e,t)=>{const n=messageStore[e]||
"",i=typeof window.prepareMathStepsCopyText=="function"?window.prepareMathStepsCopyText(n):n;copyToClipboard(
i,()=>{t.innerHTML='<i class="fas fa-check"></i>',setTimeout(()=>t.innerHTML='<i class="fas fa-copy"\
></i>',2e3)},a=>{console.error(a),t.innerHTML='<i class="fas fa-times"></i>',setTimeout(()=>t.innerHTML=
'<i class="fas fa-copy"></i>',2e3)})},window.toggleThinking=e=>{const t=e.nextElementSibling;t.classList.
contains("collapsed")?t.classList.remove("collapsed"):t.classList.add("collapsed")};let selectedBranchNodeId=null,
branchLabelNames={},threadFixedBranchId=null;function loadBranchData(){if(!currentThreadId)return;const e=localStorage.
getItem(`branch_names_${currentThreadId}`);branchLabelNames=e?JSON.parse(e):{},threadFixedBranchId=localStorage.
getItem(`fixed_branch_${currentThreadId}`)}r(loadBranchData,"loadBranchData");function saveBranchData(){
currentThreadId&&(localStorage.setItem(`branch_names_${currentThreadId}`,JSON.stringify(branchLabelNames)),
threadFixedBranchId?localStorage.setItem(`fixed_branch_${currentThreadId}`,threadFixedBranchId):localStorage.
removeItem(`fixed_branch_${currentThreadId}`))}r(saveBranchData,"saveBranchData");function getCumulativeTokensForNode(e){
let t=0,n=e;const i={};for((allMessages||[]).forEach(a=>i[a.id]=a);n&&i[n];){const a=i[n];t+=a.tokens||
Number(a.tokens_in||0)+Number(a.tokens_out||0),n=a.parent_id}return t}r(getCumulativeTokensForNode,"\
getCumulativeTokensForNode");function getPerModelTokensForPath(e){const t={};let n=e;const i={};for((allMessages||
[]).forEach(a=>i[a.id]=a);n&&i[n];){const a=i[n],o=a.model||"Unknown";t[o]||(t[o]={total:0,in:0,out:0,
thought:0});const l=a.tokens||Number(a.tokens_in||0)+Number(a.tokens_out||0);t[o].total+=l,t[o].in+=
Number(a.tokens_in||0),t[o].out+=Number(a.tokens_out||0),t[o].thought+=Number(a.tokens_thought||0),n=
a.parent_id}return t}r(getPerModelTokensForPath,"getPerModelTokensForPath"),window.showBranchModal=()=>{
if(!currentThreadId){showToast("\u30C1\u30E3\u30C3\u30C8\u3092\u9078\u629E\u3057\u3066\u304F\u3060\u3055\u3044",
"error");return}loadBranchData(),selectedBranchNodeId=null,renderBranchTreeVisualization(),updateBranchDetailPane(),
showModal("branch-modal"),location.pathname!=="/branch"&&history.pushState({modal:"branch"},"","/bra\
nch");const e=buildTokenTotals(allMessages);get("branch-total-tokens").innerText=e.tokens_total||0},
window.closeBranchModal=(e=!1)=>{hideModal("branch-modal"),!e&&location.pathname==="/branch"&&history.
back()};function renderBranchTreeVisualization(){const e=get("branch-tree-canvas");if(e.innerHTML="",
!allMessages||allMessages.length===0)return;const t={},n=[];allMessages.forEach(a=>t[a.id]={...a,children:[]}),
allMessages.forEach(a=>{a.parent_id&&t[a.parent_id]?t[a.parent_id].children.push(t[a.id]):a.parent_id||
n.push(t[a.id])});function i(a){const o=document.createElement("div");o.className="flex flex-col ite\
ms-center mt-4";const l=document.createElement("div"),c=String(a.id)===String(currentLeafId),d=a.id===
threadFixedBranchId,m=branchLabelNames[a.id]||(a.role==="user"?"User":"AI"),g=getCumulativeTokensForNode(
a.id);if(l.className=`ui-enter-scale px-3 py-2 rounded-lg border cursor-pointer transition-all text-\
[10px] min-w-[120px] max-w-[180px] text-center relative ${selectedBranchNodeId===a.id?"ring-2 ring-p\
urple-500 border-purple-400":"border-gray-700 hover:border-gray-500"} ${c?"bg-blue-900/40 border-blu\
e-500/50":"bg-gray-800"}`,l.innerHTML=`
                    <div class="font-bold truncate">${escapeHtml(m)}</div>
                    <div class="text-[9px] text-gray-500 flex justify-between mt-1 gap-2">
                        <span class="truncate">${escapeHtml(a.model||"-")}</span>
                        <span class="text-blue-400 font-mono font-bold" title="Cumulative tokens for\
 this path">${g}</span>
                    </div>
                    ${d?'<div class="absolute -top-1 -right-1 w-3 h-3 bg-amber-500 rounded-full bord\
er border-gray-900 shadow-sm" title="Fixed Branch"></div>':""}
                    ${c?'<div class="absolute -top-1 -left-1 w-3 h-3 bg-blue-500 rounded-full border\
 border-gray-900 shadow-sm" title="Current Branch"></div>':""}
                `,l.onclick=b=>{b.stopPropagation(),selectedBranchNodeId=a.id,renderBranchTreeVisualization(),
updateBranchDetailPane()},o.appendChild(l),a.children.length>0){const b=document.createElement("div");
b.className="w-px h-4 bg-gray-700",o.appendChild(b);const y=document.createElement("div");y.className=
"flex gap-4 items-start",a.children.forEach(w=>y.appendChild(i(w))),o.appendChild(y)}return o}r(i,"r\
enderNodeRecursive"),n.forEach(a=>e.appendChild(i(a)))}r(renderBranchTreeVisualization,"renderBranch\
TreeVisualization");function formatBranchCreatedAt(e){if(!e)return"-";const t=new Date(e);return isNaN(
t.getTime())?String(e):t.toLocaleString("ja-JP",{year:"numeric",month:"2-digit",day:"2-digit",hour:"\
2-digit",minute:"2-digit"})}r(formatBranchCreatedAt,"formatBranchCreatedAt");function updateBranchDetailPane(){
const e=get("branch-detail-panel"),t=get("branch-empty-panel");if(!selectedBranchNodeId||!allMessages){
e.classList.add("hidden"),t.classList.remove("hidden");return}const n=allMessages.find(d=>d.id===selectedBranchNodeId);
if(!n)return;e.classList.remove("hidden"),t.classList.add("hidden"),get("br-id").innerText=n.id,get(
"br-date").innerText=formatBranchCreatedAt(n.created_at),get("br-model").innerText=n.model||"-";const i=n.
tokens||Number(n.tokens_in||0)+Number(n.tokens_out||0),a=getCumulativeTokensForNode(n.id);get("br-to\
kens").innerHTML=`<span title="Current message tokens">${i}</span> <span class="text-gray-500">/</sp\
an> <span class="text-purple-400 font-bold" title="Path total tokens">${a} total</span>`;const o=get(
"branch-model-breakdown"),l=getPerModelTokensForPath(n.id);o.innerHTML="",Object.entries(l).sort((d,m)=>m[1].
total-d[1].total).forEach(([d,m])=>{const g=document.createElement("div");g.className="bg-gray-800/5\
0 p-2 rounded border border-gray-700/50",g.innerHTML=`
                    <div class="flex justify-between font-bold text-gray-300 mb-1">
                        <span class="truncate pr-2">${d}</span>
                        <span class="text-blue-400 shrink-0">${m.total}</span>
                    </div>
                    <div class="grid grid-cols-3 gap-1 text-[9px] text-gray-500 font-mono">
                        <div title="Input tokens">In: ${m.in}</div>
                        <div title="Output tokens">Out: ${m.out}</div>
                        <div title="Thought/Reasoning tokens">${m.thought>0?`Th: ${m.thought}`:""}</\
div>
                    </div>
                `,o.appendChild(g)}),get("br-name-input").value=branchLabelNames[n.id]||"";const c=get(
"br-fix-btn");selectedBranchNodeId===threadFixedBranchId?(c.innerText="\u56FA\u5B9A\u3092\u89E3\u9664",
c.classList.replace("bg-amber-600","bg-gray-600")):(c.innerText="\u30E1\u30A4\u30F3\u30EB\u30FC\u30C8\u306B\u56FA\u5B9A",
c.classList.replace("bg-gray-600","bg-amber-600"))}r(updateBranchDetailPane,"updateBranchDetailPane"),
get("branch-manage-btn")&&(get("branch-manage-btn").onclick=showBranchModal),get("br-save-name-btn").
onclick=()=>{if(!selectedBranchNodeId)return;const e=get("br-name-input").value.trim();e?branchLabelNames[selectedBranchNodeId]=
e:delete branchLabelNames[selectedBranchNodeId],saveBranchData(),renderBranchTreeVisualization(),showToast(
"\u540D\u524D\u3092\u4FDD\u5B58\u3057\u307E\u3057\u305F")},get("br-switch-btn").onclick=()=>{selectedBranchNodeId&&
(switchVersion(selectedBranchNodeId),window.closeBranchModal(),showToast("\u30D6\u30E9\u30F3\u30C1\u3092\u5207\u308A\u66FF\u3048\u307E\u3057\u305F"))},
get("br-fix-btn").onclick=()=>{selectedBranchNodeId&&(threadFixedBranchId===selectedBranchNodeId?(threadFixedBranchId=
null,showToast("\u56FA\u5B9A\u3092\u89E3\u9664\u3057\u307E\u3057\u305F")):(threadFixedBranchId=selectedBranchNodeId,
showToast("\u30E1\u30A4\u30F3\u30EB\u30FC\u30C8\u306B\u56FA\u5B9A\u3057\u307E\u3057\u305F")),saveBranchData(),
renderBranchTreeVisualization(),updateBranchDetailPane())},get("br-delete-btn").onclick=()=>{selectedBranchNodeId&&
confirm("\u3053\u306E\u30D6\u30E9\u30F3\u30C1\u3092\u524A\u9664\u3057\u3066\u3082\u3088\u308D\u3057\u3044\u3067\u3059\u304B\uFF1F\uFF08\u305D\u306E\u5F8C\u306E\u5168\u3066\u306E\u30E1\u30C3\u30BB\u30FC\u30B8\u3082\u524A\u9664\u3055\u308C\u307E\u3059\uFF09")&&
(deleteMessage(selectedBranchNodeId,!0),selectedBranchNodeId=null,setTimeout(()=>{renderBranchTreeVisualization(),
updateBranchDetailPane()},500))};let batchJobsCache=[],batchFilterMode="all",batchListTimer=null;function batchProviderLabel(e){
return{gemini:"Gemini",openai:"OpenAI",xai:"xAI",zai:"Z.AI"}[String(e||"").toLowerCase()]||e||"Batch"}
r(batchProviderLabel,"batchProviderLabel");function batchStateLabelShort(e){return{JOB_STATE_QUEUED:"\
\u9001\u4FE1\u5F85\u3061",JOB_STATE_VALIDATING:"\u691C\u8A3C\u4E2D",JOB_STATE_PENDING:"\u5F85\u6A5F\u4E2D",
JOB_STATE_RUNNING:"\u5B9F\u884C\u4E2D",JOB_STATE_FINALIZING:"\u7D50\u679C\u53D6\u5F97\u4E2D",JOB_STATE_SUCCEEDED:"\
\u5B8C\u4E86",JOB_STATE_FAILED:"\u5931\u6557",JOB_STATE_CANCELLING:"\u505C\u6B62\u4E2D",JOB_STATE_CANCELLED:"\
\u505C\u6B62",JOB_STATE_EXPIRED:"\u671F\u9650\u5207\u308C"}[String(e||"").toUpperCase()]||"\u78BA\u8A8D\u4E2D"}
r(batchStateLabelShort,"batchStateLabelShort");function batchStateTone(e){const t=String(e||"").toUpperCase();
return t==="JOB_STATE_SUCCEEDED"?"border-emerald-500/40 bg-emerald-900/20 text-emerald-200":t==="JOB\
_STATE_FAILED"?"border-red-500/40 bg-red-900/20 text-red-200":t==="JOB_STATE_CANCELLED"||t==="JOB_ST\
ATE_EXPIRED"?"border-gray-500/40 bg-gray-700/30 text-gray-300":t==="JOB_STATE_CANCELLING"?"border-am\
ber-500/40 bg-amber-900/20 text-amber-200":"border-violet-500/40 bg-violet-900/20 text-violet-200"}r(
batchStateTone,"batchStateTone");function batchFormatTime(e){if(!e)return"";let t=String(e);!/[zZ]$/.
test(t)&&!/[+-]\d\d:?\d\d$/.test(t)&&(t+="Z");const n=new Date(t);return isNaN(n.getTime())?String(e):
n.toLocaleString("ja-JP",{month:"2-digit",day:"2-digit",hour:"2-digit",minute:"2-digit"})}r(batchFormatTime,
"batchFormatTime");function playBatchListAnimation(){const e=get("batch-list");e&&(e.classList.remove(
"batch-list-enter"),e.offsetWidth,e.classList.add("batch-list-enter"))}r(playBatchListAnimation,"pla\
yBatchListAnimation");function renderBatchJobs(e={}){const t=get("batch-list");if(!t)return;const n=batchJobsCache.
filter(a=>batchFilterMode==="active"?!!a.is_active:batchFilterMode==="done"?!a.is_active:!0),i=get("\
batch-count");if(i&&(i.textContent=`${n.length}\u4EF6`),t.innerHTML="",!n.length){t.innerHTML='<div \
class="batch-empty"><i class="fas fa-layer-group"></i><span>Batch\u51E6\u7406\u306E\u5C65\u6B74\u306F\u3042\u308A\u307E\u305B\u3093</span></div>',
e.animate&&playBatchListAnimation();return}n.forEach(a=>{const o=document.createElement("div");o.className=
"batch-job-card";const l=escapeHtml(a.thread_title||"\u7121\u984C\u306E\u30C1\u30E3\u30C3\u30C8"),c=escapeHtml(
batchProviderLabel(a.provider)),d=escapeHtml(a.model||""),m=escapeHtml(batchFormatTime(a.created_at)),
g=escapeHtml(a.status_text||""),b=batchStateTone(a.state),y=a.thread_exists?'<button type="button" d\
ata-batch-open class="batch-action-btn batch-action-open"><i class="fas fa-comment-dots"></i>\u958B\u304F</but\
ton>':"",w=a.can_cancel?'<button type="button" data-batch-cancel class="batch-action-btn batch-actio\
n-cancel"><i class="fas fa-stop"></i>\u505C\u6B62</button>':"",x=a.is_active?"":'<button type="butto\
n" data-batch-delete class="batch-action-btn batch-action-danger"><i class="fas fa-trash"></i>\u5C65\u6B74\u304B\u3089\u524A\u9664\
</button>';o.innerHTML=`
                    <div class="flex items-start justify-between gap-3">
                        <div class="min-w-0">
                            <div class="batch-job-title text-sm font-bold truncate" title="${l}">${l}\
</div>
                            <div class="batch-job-meta mt-1 flex flex-wrap items-center gap-2 text-[\
10px]">
                                <span class="inline-flex items-center gap-1"><i class="fas fa-layer-\
group"></i>${c}</span>
                                <span class="truncate max-w-[16rem]">${d}</span>
                                <span><i class="fas fa-history mr-1"></i>${m}</span>
                            </div>
                        </div>
                        <span class="batch-state-badge shrink-0 ${b}">${escapeHtml(batchStateLabelShort(
a.state))}</span>
                    </div>
                    <div class="batch-job-status mt-2 text-[11px] break-words">${g}</div>
                    ${a.error?`<div class="batch-job-error mt-1 text-[10px] break-words">${escapeHtml(
a.error)}</div>`:""}
                    <div class="mt-3 flex flex-wrap gap-2">
                        ${y}${w}${x}
                    </div>`;const k=o.querySelector("[data-batch-open]");k&&(k.onclick=()=>{window.closeBatchModal(),
loadMessages(a.thread_id)});const S=o.querySelector("[data-batch-cancel]");S&&(S.onclick=()=>cancelBatchJob(
a));const C=o.querySelector("[data-batch-delete]");C&&(C.onclick=()=>deleteBatchJob(a)),t.appendChild(
o)}),e.animate&&playBatchListAnimation()}r(renderBatchJobs,"renderBatchJobs");async function loadBatchJobs(e={}){
try{const t=await apiFetch("/api/batch/jobs");if(!t.ok){e.silent||showToast("Batch\u51E6\u7406\u306E\u5C65\u6B74\u3092\u53D6\u5F97\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F",
"error");return}const n=await t.json().catch(()=>({}));batchJobsCache=Array.isArray(n.jobs)?n.jobs:[],
renderBatchJobs()}catch{e.silent||showToast("Batch\u51E6\u7406\u306E\u5C65\u6B74\u3092\u53D6\u5F97\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F",
"error")}}r(loadBatchJobs,"loadBatchJobs");async function cancelBatchJob(e){if(!confirm("\u3053\u306EBatch\u51E6\u7406\u3092\u505C\
\u6B62\u3057\u307E\u3059\u304B\uFF1F"))return;const t=await apiFetch(`/api/batch/jobs/${encodeURIComponent(
e.job_id)}/cancel`,{method:"POST"}),n=await t.json().catch(()=>({}));if(!t.ok){showToast(n.error||"B\
atch\u51E6\u7406\u3092\u505C\u6B62\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F","error",!0);return}
showToast("Batch\u51E6\u7406\u3092\u505C\u6B62\u3057\u307E\u3057\u305F","success"),await loadBatchJobs(
{silent:!0}),String(e.thread_id)===String(currentThreadId)&&await loadMessages(currentThreadId,{preserveDraft:!0,
silent:!0})}r(cancelBatchJob,"cancelBatchJob");async function deleteBatchJob(e){if(!confirm("\u3053\u306EBatch\
\u51E6\u7406\u306E\u5C65\u6B74\u3092\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F"))return;const t=await apiFetch(
`/api/batch/jobs/${encodeURIComponent(e.job_id)}`,{method:"DELETE"}),n=await t.json().catch(()=>({}));
if(!t.ok){showToast(n.error||"Batch\u5C65\u6B74\u3092\u524A\u9664\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F",
"error",!0);return}showToast("Batch\u5C65\u6B74\u3092\u524A\u9664\u3057\u307E\u3057\u305F","success"),
await loadBatchJobs({silent:!0})}r(deleteBatchJob,"deleteBatchJob"),window.showBatchModal=()=>{showModal(
"batch-modal"),location.pathname!=="/batch"&&history.pushState({modal:"batch"},"","/batch"),loadBatchJobs(),
batchListTimer&&clearInterval(batchListTimer),batchListTimer=setInterval(()=>{const e=get("batch-mod\
al");!e||e.classList.contains("hidden")||loadBatchJobs({silent:!0})},5e3)},window.closeBatchModal=(e=!1)=>{
hideModal("batch-modal"),batchListTimer&&(clearInterval(batchListTimer),batchListTimer=null),!e&&location.
pathname==="/batch"&&history.back()},get("batch-manage-btn")&&(get("batch-manage-btn").onclick=()=>window.
showBatchModal()),get("batch-refresh-btn")&&(get("batch-refresh-btn").onclick=()=>loadBatchJobs()),document.
querySelectorAll(".batch-filter-tab").forEach(e=>{e.onclick=()=>{batchFilterMode=e.dataset.batchFilter||
"all",document.querySelectorAll(".batch-filter-tab").forEach(t=>{t.classList.toggle("is-active",t===
e)}),renderBatchJobs({animate:!0})}});const showApiKeyRequiredModalAsync=r(e=>new Promise(t=>{const n=getModelNameById(
e),i=getModelProviderInfo(e);get("api-key-modal-model-name").textContent=`${n}\uFF08${e}\uFF09`,get(
"api-key-modal-desc").textContent=`\u3053\u306E\u30E2\u30C7\u30EB\u3092\u4F7F\u7528\u3059\u308B\u306B\u306F${i?
i.label:"API\u30AD\u30FC"}\u306E\u8A2D\u5B9A\u304C\u5FC5\u8981\u3067\u3059\u3002`,get("api-key-modal\
-key-label").textContent=i?i.label:"API Key";const a=i?get(i.inputId):null;get("api-key-modal-input").
value=a?a.value:"",get("api-key-modal-input").placeholder="API\u30AD\u30FC\u3092\u5165\u529B";const o=get(
"api-key-modal-save-btn"),l=get("api-key-modal-fallback-btn"),c=get("api-key-modal-cancel-btn"),d=r(
()=>{o.onclick=null,l.onclick=null,c.onclick=null},"cleanup"),m=r(g=>{g.key==="Enter"&&(g.preventDefault(),
o.click())},"onKeydown");get("api-key-modal-input").addEventListener("keydown",m),o.onclick=async()=>{
const g=get("api-key-modal-input").value.trim();if(!g){showToast("API\u30AD\u30FC\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"error");return}if(i){const b=get(i.inputId);b&&(b.value=g);try{if(!(await apiFetch(CHAT_CONFIG.urls.
handleSettings,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({[i.keyField]:g})})).
ok){showToast("API\u30AD\u30FC\u306E\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",
!0);return}userSettingsSnapshot&&(userSettingsSnapshot[i.keyField]=g)}catch{showToast("API\u30AD\u30FC\u306E\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\
\u3057\u305F","error",!0);return}}hideModal("api-key-required-modal"),get("api-key-modal-input").removeEventListener(
"keydown",m),d(),t("set")},l.onclick=()=>{hideModal("api-key-required-modal"),get("api-key-modal-inp\
ut").removeEventListener("keydown",m),d(),t("switch")},c.onclick=()=>{hideModal("api-key-required-mo\
dal"),get("api-key-modal-input").removeEventListener("keydown",m),d(),t("cancel")},showModal("api-ke\
y-required-modal"),setTimeout(()=>{const g=get("api-key-modal-input");g&&g.focus()},350)}),"showApiK\
eyRequiredModalAsync");(function(){const e=console.log,t=console.error,n=console.warn,i=console.info;
let a=!1;async function o(l,c){if(a||!isClientDebugLogEnabled()||c&&c[0]===ADMIN_SIDEBAR_DEBUG_PREFIX)
return;a=!0;const d=c.map(m=>{try{return m instanceof Error?m.stack||m.message:typeof m=="object"?JSON.
stringify(m):String(m)}catch{return"[Unserializable Object]"}}).join(" ");try{sendClientDebugLog(l,d)}catch{}finally{
a=!1}}r(o,"sendToServer"),console.log=function(...l){e.apply(console,l),o("log",l)},console.error=function(...l){
t.apply(console,l),o("error",l)},console.warn=function(...l){n.apply(console,l),o("warn",l)},console.
info=function(...l){i.apply(console,l),o("info",l)},window.addEventListener("error",function(l){o("e\
xception",[l.message,l.filename,l.lineno,l.colno,l.error])}),window.addEventListener("unhandledrejec\
tion",function(l){o("promise-rejection",[l.reason])}),setTimeout(()=>{console.log("Extended debug lo\
gging system active. Version: v4.8.506")},3e3)})();const BotAdminLog=(()=>{const t={telemetry:{label:"\
\u7591\u308F\u3057\u3044\u64CD\u4F5C",cls:"bg-yellow-600"},verify_ok:{label:"Turnstile \u78BA\u8A8D\u6210\u529F",
cls:"bg-green-600"},verify_fail:{label:"Turnstile \u78BA\u8A8D\u5931\u6557",cls:"bg-orange-600"},turnstile_blocked:{
label:"\u672A\u78BA\u8A8D\u306E\u305F\u3081\u62D2\u5426",cls:"bg-orange-600"},lock:{label:"\u4E00\u6642\u30ED\u30C3\u30AF",
cls:"bg-yellow-600"},lock_blocked:{label:"\u30ED\u30C3\u30AF\u4E2D\u306E\u305F\u3081\u62D2\u5426",cls:"\
bg-yellow-600"},ban:{label:"BAN",cls:"bg-red-600"},related_ban:{label:"\u95A2\u9023\u30A2\u30AB\u30A6\u30F3\u30C8\u304B\u3089\u306EBAN",
cls:"bg-red-600"},unban:{label:"BAN\u89E3\u9664",cls:"bg-green-600"},admin_action:{label:"\u7BA1\u7406\u8005\u306E\u64CD\u4F5C",
cls:"bg-blue-600"},account_deleted:{label:"\u30A2\u30AB\u30A6\u30F3\u30C8\u524A\u9664",cls:"bg-gray-\
600"}},n={web:"Web",android:"\u30A2\u30D7\u30EA",admin:"\u7BA1\u7406\u8005",server:"\u30B5\u30FC\u30D0\u30FC"},
i={endpoint:"\u901A\u4FE1\u5148",method:"\u65B9\u5F0F",path:"\u30D1\u30B9",client:"\u7AEF\u672B",lock_source:"\
\u30ED\u30C3\u30AF\u306E\u5BFE\u8C61",lock_reason:"\u30ED\u30C3\u30AF\u306E\u7406\u7531",remaining_seconds:"\
\u30ED\u30C3\u30AF\u306E\u6B8B\u308A",origin_username:"\u30ED\u30C3\u30AF\u3092\u304B\u3051\u305F\u30A2\u30AB\u30A6\u30F3\u30C8",
origin_user_id:"\u30ED\u30C3\u30AF\u3092\u304B\u3051\u305F\u30A2\u30AB\u30A6\u30F3\u30C8ID",origin_client:"\
\u30ED\u30C3\u30AF\u3092\u304B\u3051\u305F\u7AEF\u672B",lock_seconds:"\u30ED\u30C3\u30AF\u6642\u9593",
applied_to:"\u30ED\u30C3\u30AF\u306E\u7BC4\u56F2",lock_count:"\u30ED\u30C3\u30AF\u56DE\u6570\uFF081\u6642\u9593\uFF09",
ban_at_count:"BAN\u306B\u306A\u308B\u56DE\u6570",source_username:"BAN\u306E\u8D77\u70B9",source_user_id:"\
\u8D77\u70B9\u306E\u30A2\u30AB\u30A6\u30F3\u30C8ID",action:"\u64CD\u4F5C",admin:"\u7BA1\u7406\u8005",
enabled:"\u691C\u51FA",by:"\u5B9F\u884C\u3057\u305F\u4EBA",count:"\u4EF6\u6570",previous_reason:"\u89E3\u9664\u524D\
\u306EBAN\u306E\u7406\u7531",linked_from:"\u9023\u9396\u89E3\u9664\u306E\u8D77\u70B9"},a={account:"\u30A2\
\u30AB\u30A6\u30F3\u30C8",ip:"IP\u30A2\u30C9\u30EC\u30B9",cookie:"\u7AEF\u672B\uFF08Cookie\uFF09"},o={
toggle_detection:"\u691C\u51FA\u306E\u5207\u308A\u66FF\u3048",ban:"BAN",unban:"BAN\u89E3\u9664\uFF08\u5358\u72EC\uFF09",
unban_linked:"BAN\u89E3\u9664\uFF08\u9023\u9396\uFF09",unlock:"\u30ED\u30C3\u30AF\u89E3\u9664",unblock_identifiers:"\
IP\u30FB\u7AEF\u672B\u306EBAN\u89E3\u9664"},l={userId:0,username:"",exists:!1,type:"",items:[],hasMore:!1,
selected:new Set,counts:{},total:0,data:null},c={accounts:[],selected:new Set},d=r(()=>get("bot-log-\
detail"),"view"),m=r(()=>get("bot-log-list-view"),"listView"),g=r(I=>{if(!I)return"-";const G=new Date(
I);return isNaN(G.getTime())?String(I):G.toLocaleString("ja-JP")},"formatTime"),b=r(I=>{const G=Math.
max(0,Math.floor(Number(I)||0));return G>=60?`${Math.floor(G/60)}\u5206${G%60?G%60+"\u79D2":""}`:`${G}\
\u79D2`},"formatDuration"),y=r((I,G)=>G==null||G===""?"-":I==="lock_source"?a[G]||String(G):I==="cli\
ent"||I==="origin_client"?n[G]||String(G):I==="action"?o[G]||String(G):I==="by"?G==="self"?"\u672C\u4EBA":
G==="admin"?"\u7BA1\u7406\u8005":String(G):I==="enabled"?G?"ON":"OFF":I==="remaining_seconds"||I==="\
lock_seconds"?b(G):I==="applied_to"&&Array.isArray(G)?G.map(X=>a[X]||X).join("\u30FB"):typeof G=="ob\
ject"?JSON.stringify(G,null,2):String(G),"formatDetailValue"),w=r(I=>{const G=String(I||"").trim();if(!G)
return"";let X=null;if(G.startsWith("{"))try{X=JSON.parse(G)}catch{X=null}if(X&&typeof X=="object"&&
!Array.isArray(X)){const U=Object.keys(X).map(V=>{const re=y(V,X[V]),Q=i[V]||V;return re.length>120||
re.includes(`
`)?`<div class="mt-1"><div class="text-gray-500">${escapeHtml(Q)}</div><pre class="bot-log-pre">${escapeHtml(
re)}</pre></div>`:`<div><span class="text-gray-500">${escapeHtml(Q)}:</span> <span class="text-gray-\
300">${escapeHtml(re)}</span></div>`}).join("");return G.length>600?`<details class="mt-1"><summary \
class="cursor-pointer text-gray-400">\u8A73\u7D30\u3092\u8868\u793A</summary>${U}</details>`:`<div c\
lass="mt-1 space-y-1">${U}</div>`}return G.length>300?`<details class="mt-1"><summary class="cursor-\
pointer text-gray-400">\u8A73\u7D30\u3092\u8868\u793A</summary><pre class="bot-log-pre">${escapeHtml(
G)}</pre></details>`:`<div class="mt-1 text-gray-400 bot-log-wrap">${escapeHtml(G)}</div>`},"renderD\
etails"),x=r(async(I,G)=>{const X=await apiFetch(I,{method:"POST",headers:{"Content-Type":"applicati\
on/json"},body:JSON.stringify(G)}),U=await X.json().catch(()=>({}));if(!X.ok)throw new Error(U.error||
String(X.status));return U},"postJson"),k=r((I,G)=>`<span class="${G} text-white px-2 py-0.5 rounded\
">${escapeHtml(I)}</span>`,"badge"),S=r(()=>{const I=get("bot-log-account-list");if(!I)return;const G=c.
accounts,X=G.length&&G.every(V=>c.selected.has(V.user_id)),U=get("bot-log-list-toolbar");if(U&&(U.innerHTML=
`
                        <label class="flex items-center gap-1 text-gray-300"><input type="checkbox" \
class="bot-log-account-select-all" aria-label="\u8868\u793A\u4E2D\u306E\u30A2\u30AB\u30A6\u30F3\u30C8\u3092\u3059\u3079\u3066\u9078\u629E" ${X?
"checked":""}>\u8868\u793A\u4E2D\u3092\u3059\u3079\u3066\u9078\u629E</label>
                        <button class="bot-log-delete-accounts bg-red-600 hover:bg-red-500 text-whit\
e px-2 py-1 rounded" ${c.selected.size?"":"disabled"}>\u9078\u629E\u3057\u305F\u30A2\u30AB\u30A6\u30F3\u30C8\u306E\u8A18\u9332\u3092\u4E00\u62EC\u524A\u9664${c.
selected.size?`\uFF08${c.selected.size}\u4EF6\uFF09`:""}</button>`),!G.length){I.innerHTML='<div cla\
ss="text-xs text-gray-400">\u8A18\u9332\u306E\u3042\u308B\u30A2\u30AB\u30A6\u30F3\u30C8\u306F\u3042\u308A\u307E\u305B\u3093\u3002</div>';
return}I.innerHTML=G.map(V=>{const re=[];V.exists||re.push(k("\u524A\u9664\u6E08\u307F","bg-gray-600")),
V.is_bot_banned&&re.push(k("BAN\u4E2D","bg-red-600")),V.lock_remaining_seconds>0&&re.push(k(`\u30ED\u30C3\u30AF\u4E2D\uFF08\u6B8B\u308A${Math.
ceil(V.lock_remaining_seconds/60)}\u5206\uFF09`,"bg-yellow-600"));const Q=V.evidence_count?`\u8A18\u9332 ${V.
evidence_count}\u4EF6\u30FB\u6700\u7D42 ${escapeHtml(g(V.last_event_at))}`:"\u8A18\u9332\u306A\u3057";
return`
                        <div class="flex items-center gap-2 bg-gray-900 border border-gray-700 round\
ed p-2 text-xs">
                            <input type="checkbox" class="bot-log-account-select" data-user-id="${V.
user_id}" ${c.selected.has(V.user_id)?"checked":""} aria-label="${escapeHtml(V.username||"ID "+V.user_id)}\
 \u3092\u9078\u629E">
                            <div class="flex-1 min-w-0">
                                <div class="flex flex-wrap items-center gap-1"><span class="${V.exists?
"text-gray-200":"text-gray-400"} font-bold bot-log-wrap">${escapeHtml(V.username||"ID "+V.user_id)}<\
/span>${re.join("")}</div>
                                <div class="text-[10px] text-gray-500">${Q}</div>
                            </div>
                            <button class="bot-log-open-account shrink-0 whitespace-nowrap bg-gray-7\
00 hover:bg-gray-600 text-white px-2 py-1 rounded" data-user-id="${V.user_id}" data-username="${escapeHtml(
V.username||"")}">\u8A18\u9332\u3092\u898B\u308B</button>
                        </div>`}).join("")},"renderAccounts"),C=r(async()=>{const I=get("bot-log-acc\
ount-list");if(!I)return;I.innerHTML='<div class="text-xs text-gray-400 py-2"><i class="fas fa-spinn\
er fa-spin mr-1"></i>\u8AAD\u307F\u8FBC\u307F\u4E2D...</div>';const G=get("bot-log-search"),X=G?G.value.
trim():"";try{const U=await apiFetch(`/api/bot/evidence/accounts?q=${encodeURIComponent(X)}`,{cache:"\
no-store"}),V=await U.json().catch(()=>({}));if(!U.ok)throw new Error(V.error||String(U.status));c.accounts=
V.accounts||[];const re=new Set(c.accounts.map(Q=>Q.user_id));Array.from(c.selected).forEach(Q=>{re.
has(Q)||c.selected.delete(Q)}),S()}catch{I.innerHTML='<div class="text-xs text-red-400">\u30A2\u30AB\u30A6\u30F3\u30C8\u4E00\u89A7\u3092\u53D6\u5F97\u3067\u304D\
\u307E\u305B\u3093\u3067\u3057\u305F\u3002</div>',showToast("Bot\u691C\u51FA\u30ED\u30B0\u306E\u4E00\u89A7\u3092\u53D6\u5F97\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F",
"error",!0)}},"loadAccounts"),E=r(I=>{if(!I)return"";const G=I.locks||[],X=I.banned_identifiers||[],
U=[];I.exists||U.push(k("\u524A\u9664\u6E08\u307F","bg-gray-600")),I.exists&&(U.push(k(I.detection_enabled?
"\u691C\u51FAON":"\u691C\u51FAOFF",I.detection_enabled?"bg-gray-600":"bg-gray-700")),U.push(k(I.is_bot_banned?
"BAN\u4E2D":"BAN\u306A\u3057",I.is_bot_banned?"bg-red-600":"bg-gray-600"))),U.push(k(G.length?"\u30ED\u30C3\u30AF\u4E2D":
"\u30ED\u30C3\u30AF\u306A\u3057",G.length?"bg-yellow-600":"bg-gray-600")),X.length&&U.push(k(`IP\u30FB\u7AEF\u672B\u306E\
BAN ${X.length}\u4EF6`,"bg-red-600")),I.is_admin&&U.push(k("\u7BA1\u7406\u8005\uFF08\u76E3\u8996\u306E\u5BFE\u8C61\u5916\uFF09",
"bg-blue-600"));const V=!!(l.counts.ban||l.counts.related_ban),re=I.is_bot_banned?`<div class="text-\
gray-300">BAN\u306E\u7406\u7531: ${escapeHtml(I.bot_ban_reason||"-")}\uFF08${escapeHtml(g(I.bot_banned_at))}\
\uFF09</div>${V?"":'<div class="text-gray-400">\u3053\u306EBAN\u306E\u8A18\u9332\u306F\u3042\u308A\u307E\u305B\u3093\uFF08\u8A18\u9332\u3092\u59CB\u3081\u308B\u524D\u306EBAN\u304B\u3001\u8A18\u9332\u304C\u524A\u9664\u3055\u308C\u3066\u3044\u307E\u3059\uFF09\u3002</div>'}`:
"",Q=G.map(de=>{const he=a[de.source]||de.source,_e=de.identifier?` ${escapeHtml(de.identifier)}${de.
source==="cookie"?"\u2026":""}`:"",ke=de.origin?`\u30FB\u304B\u3051\u305F\u30A2\u30AB\u30A6\u30F3\u30C8: ${escapeHtml(
de.origin.username||String(de.origin.user_id||"-"))}\uFF08${escapeHtml(n[de.origin.client]||de.origin.
client||"-")}\uFF09`:"";return`<div class="text-gray-300">\u30ED\u30C3\u30AF: ${escapeHtml(he)}${_e}\
\u30FB\u6B8B\u308A${escapeHtml(b(de.remaining_seconds))}\u30FB${escapeHtml(de.reason||"")}${ke}</div\
>`}).join(""),te=X.map(de=>`<div class="text-gray-300">IP\u30FB\u7AEF\u672B\u306EBAN: ${escapeHtml(a[de.
kind]||de.kind)} ${escapeHtml(de.identifier)}${de.kind==="cookie"?"\u2026":""}\u30FB${escapeHtml(de.
reason||"-")}\uFF08${escapeHtml(g(de.created_at))}\uFF09</div>`).join(""),fe=X.length?'<div class="t\
ext-gray-400">IP\u30FB\u7AEF\u672B\u306EBAN\u304C\u3042\u308B\u3068\u3001\u540C\u3058IP\u30A2\u30C9\u30EC\u30B9\u3084\u7AEF\u672B\u304B\u3089\u306F\u65B0\u3057\u3044\u30A2\u30AB\u30A6\u30F3\u30C8\u3092\u4F5C\u308C\u307E\u305B\u3093\u3002</div>':
"",ce=I.turnstile_verified_seconds>0?`\u78BA\u8A8D\u6E08\u307F\uFF08\u6B8B\u308A${b(I.turnstile_verified_seconds)}\
\uFF09`:"\u672A\u78BA\u8A8D",se=I.appeal_count?`\u30FB\u7570\u8B70\u7533\u3057\u7ACB\u3066 ${escapeHtml(
String(I.appeal_count))}\u4EF6`:"",pe=[];return G.length&&pe.push('<button class="bot-log-unlock bg-\
yellow-600 hover:bg-yellow-500 text-white px-2 py-1 rounded">\u30ED\u30C3\u30AF\u3092\u89E3\u9664</button>'),
X.length&&pe.push('<button class="bot-log-unblock bg-red-600 hover:bg-red-500 text-white px-2 py-1 r\
ounded">IP\u30FB\u7AEF\u672B\u306EBAN\u3092\u89E3\u9664</button>'),`
                    <div class="bg-gray-900 border border-gray-700 rounded p-2 text-xs space-y-1">
                        <div class="flex flex-wrap items-center gap-1">${U.join("")}</div>
                        ${re}
                        ${Q}
                        ${te}
                        ${fe}
                        <div class="text-gray-400">\u30ED\u30C3\u30AF\u56DE\u6570\uFF081\u6642\u9593\uFF09: ${escapeHtml(
String(I.lock_count))} / ${escapeHtml(String(I.lock_count_limit))}\u30FBTurnstile: ${escapeHtml(ce)}\
\u30FB\u5931\u6557 ${escapeHtml(String(I.turnstile_fail_count))} / ${escapeHtml(String(I.turnstile_fail_limit))}\
\u30FB\u5224\u5B9A\u30B9\u30B3\u30A2 ${escapeHtml(String(Math.round((I.score||0)*10)/10))}\uFF08\u64CD\u4F5C ${escapeHtml(
String(Math.round((I.behavior_score||0)*10)/10))}\uFF09${se}</div>
                        ${pe.length?`<div class="flex flex-wrap gap-2 pt-1">${pe.join("")}</div>`:""}\

                    </div>`},"renderState"),F=r(()=>{const I=r((X,U,V)=>`<button class="bot-log-filt\
er ${l.type===X?"bg-blue-600 hover:bg-blue-500":"bg-gray-700 hover:bg-gray-600"} text-white px-2 py-\
1 rounded" data-type="${escapeHtml(X)}">${escapeHtml(U)} (${V})</button>`,"chip"),G=[I("","\u3059\u3079\u3066",
l.total)];return Object.keys(l.counts).sort((X,U)=>l.counts[U]-l.counts[X]).forEach(X=>{G.push(I(X,(t[X]||
{label:X}).label,l.counts[X]))}),G.join("")},"renderFilters"),H=r(I=>{const G=t[I.event_type]||{label:I.
event_type,cls:"bg-gray-600"},X=I.client?`<span class="bg-gray-700 text-gray-200 px-1.5 py-0.5 round\
ed">${escapeHtml(n[I.client]||I.client)}</span>`:"",U=l.selected.has(I.id)?"checked":"",V=I.score!==
null&&I.score!==void 0?`<span class="text-gray-400">\u30B9\u30B3\u30A2 ${escapeHtml(String(I.score))}${I.
behavior_score!==null&&I.behavior_score!==void 0?`\uFF08\u64CD\u4F5C ${escapeHtml(String(I.behavior_score))}\
\uFF09`:""}</span>`:"",re=I.reasons?`<div class="mt-1 text-gray-300 bot-log-wrap">\u7406\u7531: ${escapeHtml(
I.reasons)}</div>`:"",Q=I.ip_address||I.user_agent?`<div class="mt-1 text-[10px] text-gray-500 bot-l\
og-wrap">${I.ip_address?"IP "+escapeHtml(I.ip_address):""}${I.ip_address&&I.user_agent?"\u30FB":""}${escapeHtml(
I.user_agent||"")}</div>`:"";return`
                    <div class="bg-gray-900 border border-gray-700 rounded p-2 text-xs" data-log-id=\
"${I.id}">
                        <div class="flex flex-wrap items-center gap-1">
                            <input type="checkbox" class="bot-log-select" data-log-id="${I.id}" ${U}\
 aria-label="\u3053\u306E\u8A18\u9332\u3092\u9078\u629E">
                            <span class="text-gray-400">${escapeHtml(g(I.created_at))}</span>
                            <span class="${G.cls} text-white px-1.5 py-0.5 rounded">${escapeHtml(G.label)}\
</span>
                            ${X}
                            ${V}
                            <button class="bot-log-delete-one ml-auto text-gray-400 hover:text-white\
 px-1" data-log-id="${I.id}" title="\u3053\u306E\u8A18\u9332\u3092\u524A\u9664" aria-label="\u3053\u306E\u8A18\u9332\u3092\u524A\u9664"><i class="fas fa-trash"></i></butt\
on>
                        </div>
                        ${re}
                        ${w(I.details)}
                        ${Q}
                    </div>`},"renderItem"),J=r(()=>{const I=d();if(!I)return;const G=l.items.length?
l.items.map(H).join(""):'<div class="text-xs text-gray-400 py-2">\u8A18\u9332\u306F\u3042\u308A\u307E\u305B\u3093\u3002</div>',
X=l.items.length&&l.items.every(U=>l.selected.has(U.id));I.innerHTML=`
                    <div class="flex flex-wrap items-center gap-2 mb-2">
                        <button class="bot-log-back bg-gray-700 hover:bg-gray-600 text-white px-2 py\
-1 rounded text-xs"><i class="fas fa-arrow-left mr-1"></i>\u4E00\u89A7\u306B\u623B\u308B</button>
                        <div class="text-sm font-bold text-white bot-log-wrap">${escapeHtml(l.username||
"ID "+l.userId)}</div>
                        <button class="bot-log-reload ml-auto bg-gray-700 hover:bg-gray-600 text-whi\
te px-2 py-1 rounded text-xs">\u66F4\u65B0</button>
                    </div>
                    <div class="flex-1 overflow-y-auto space-y-2">
                        ${E(l.data&&l.data.state)}
                        <div class="flex flex-wrap gap-1 text-xs">${F()}</div>
                        <div class="flex flex-wrap items-center gap-2 text-xs">
                            <label class="flex items-center gap-1 text-gray-300"><input type="checkb\
ox" class="bot-log-select-all" aria-label="\u8868\u793A\u4E2D\u306E\u8A18\u9332\u3092\u3059\u3079\u3066\u9078\u629E" ${X?
"checked":""}>\u8868\u793A\u4E2D\u3092\u3059\u3079\u3066\u9078\u629E</label>
                            <button class="bot-log-delete-selected bg-red-600 hover:bg-red-500 text-\
white px-2 py-1 rounded" ${l.selected.size?"":"disabled"}>\u9078\u629E\u3057\u305F\u8A18\u9332\u3092\u524A\u9664${l.
selected.size?`\uFF08${l.selected.size}\u4EF6\uFF09`:""}</button>
                            <button class="bot-log-delete-all bg-red-800 hover:bg-red-700 text-white\
 px-2 py-1 rounded" ${l.total?"":"disabled"}>\u3059\u3079\u3066\u306E\u8A18\u9332\u3092\u524A\u9664</button>
                        </div>
                        <div class="space-y-2">${G}</div>
                        ${l.hasMore?'<button class="bot-log-more w-full bg-gray-700 hover:bg-gray-60\
0 text-white px-2 py-1.5 rounded text-xs">\u3055\u3089\u306B\u8AAD\u307F\u8FBC\u3080</button>':""}
                    </div>`},"render"),O=r(async(I=!1)=>{const G=d();if(!G||!l.userId)return;I||(G.innerHTML=
'<div class="text-xs text-gray-400 py-2"><i class="fas fa-spinner fa-spin mr-1"></i>\u8AAD\u307F\u8FBC\u307F\u4E2D...</div>');
const X=new URLSearchParams({user_id:String(l.userId),limit:String(50)});l.type&&X.set("type",l.type),
I&&l.items.length&&X.set("before_id",String(l.items[l.items.length-1].id));try{const U=await apiFetch(
`/api/bot/evidence?${X.toString()}`,{cache:"no-store"}),V=await U.json().catch(()=>({}));if(!U.ok)throw new Error(
V.error||String(U.status));l.counts=V.counts||{},l.total=V.total||0,l.hasMore=!!V.has_more,V.user&&(l.
username=V.user.username||l.username,l.exists=!!V.user.exists),I?l.items=l.items.concat(V.items||[]):
(l.items=V.items||[],l.data=V),J()}catch{I||(G.innerHTML='<div class="text-xs text-red-400">\u8A18\u9332\u306E\u53D6\u5F97\u306B\u5931\u6557\
\u3057\u307E\u3057\u305F\u3002</div>'),showToast("\u30DC\u30C3\u30C8\u691C\u51FA\u306E\u8A18\u9332\u3092\u53D6\u5F97\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F",
"error",!0)}},"load"),j=r(async(I,G)=>{if(confirm(G))try{const X=await x("/api/bot/evidence/delete",
Object.assign({user_id:l.userId},I));showToast(`${X.deleted||0}\u4EF6\u306E\u8A18\u9332\u3092\u524A\u9664\u3057\u307E\u3057\u305F`,
"success"),l.selected.clear(),await O(!1)}catch{showToast("\u8A18\u9332\u3092\u524A\u9664\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F",
"error",!0)}},"deleteLogs"),L=r(async(I,G,X)=>{if(confirm(G))try{await x(I,{user_id:l.userId}),showToast(
X,"success"),await O(!1)}catch{showToast("\u64CD\u4F5C\u306B\u5931\u6557\u3057\u307E\u3057\u305F","e\
rror",!0)}},"runAccountAction"),P=r(()=>{const I=d();I&&(I.classList.add("hidden"),I.classList.remove(
"flex"),I.innerHTML="");const G=m();G&&(G.classList.remove("hidden"),G.classList.add("flex")),l.userId=
0},"showList"),R=r(async()=>{P(),await C()},"openList"),D=r(async(I,G="")=>{const X=d();if(!X)return;
Object.assign(l,{userId:Number(I)||0,username:G,exists:!1,type:"",items:[],hasMore:!1,counts:{},total:0,
data:null}),l.selected.clear();const U=m();U&&(U.classList.add("hidden"),U.classList.remove("flex")),
X.classList.remove("hidden"),X.classList.add("flex"),await O(!1)},"open");return{open:D,openList:R,showList:P,
bind:r(()=>{const I=get("bot-log-modal");if(!I||I.dataset.bound==="1")return;I.dataset.bound="1";const G=get(
"bot-log-search");G&&G.addEventListener("keydown",X=>{X.key==="Enter"&&C()}),I.addEventListener("cha\
nge",X=>{const U=X.target;if(!(!U||!U.classList))if(U.classList.contains("bot-log-select")){const V=Number(
U.getAttribute("data-log-id"));U.checked?l.selected.add(V):l.selected.delete(V),J()}else if(U.classList.
contains("bot-log-select-all"))l.items.forEach(V=>{U.checked?l.selected.add(V.id):l.selected.delete(
V.id)}),J();else if(U.classList.contains("bot-log-account-select")){const V=Number(U.getAttribute("d\
ata-user-id"));U.checked?c.selected.add(V):c.selected.delete(V),S()}else U.classList.contains("bot-l\
og-account-select-all")&&(c.accounts.forEach(V=>{U.checked?c.selected.add(V.user_id):c.selected.delete(
V.user_id)}),S())}),I.addEventListener("click",async X=>{const U=X.target.closest("button");if(!(!U||
U.disabled))if(U.id==="bot-log-search-btn"||U.id==="bot-log-refresh-btn")U.id==="bot-log-refresh-btn"&&
G&&(G.value=""),await C();else if(U.classList.contains("bot-log-open-account")){const V=Number(U.getAttribute(
"data-user-id"));V&&await D(V,U.getAttribute("data-username")||"")}else if(U.classList.contains("bot\
-log-delete-accounts")){const V=Array.from(c.selected);if(!V.length||!confirm(`\u9078\u629E\u3057\u305F${V.
length}\u4EF6\u306E\u30A2\u30AB\u30A6\u30F3\u30C8\u306E\u8A18\u9332\u3092\u3059\u3079\u3066\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F\u3053\u306E\u64CD\u4F5C\u306F\u53D6\u308A\u6D88\u305B\u307E\u305B\u3093\u3002`))
return;try{const re=await x("/api/bot/evidence/delete",{user_ids:V});showToast(`${re.deleted||0}\u4EF6\u306E\u8A18\u9332\
\u3092\u524A\u9664\u3057\u307E\u3057\u305F`,"success"),c.selected.clear(),await C()}catch{showToast(
"\u8A18\u9332\u3092\u524A\u9664\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F","error",!0)}}else if(U.
classList.contains("bot-log-back"))await R();else if(U.classList.contains("bot-log-reload"))await O(
!1);else if(U.classList.contains("bot-log-more"))await O(!0);else if(U.classList.contains("bot-log-f\
ilter"))l.type=U.getAttribute("data-type")||"",l.selected.clear(),await O(!1);else if(U.classList.contains(
"bot-log-delete-one")){const V=Number(U.getAttribute("data-log-id"));V&&await j({ids:[V]},"\u3053\u306E\u8A18\u9332\u3092\u524A\u9664\u3057\u307E\
\u3059\u304B\uFF1F\u3053\u306E\u64CD\u4F5C\u306F\u53D6\u308A\u6D88\u305B\u307E\u305B\u3093\u3002")}else
U.classList.contains("bot-log-delete-selected")?l.selected.size&&await j({ids:Array.from(l.selected)},
`\u9078\u629E\u3057\u305F${l.selected.size}\u4EF6\u306E\u8A18\u9332\u3092\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F\u3053\u306E\u64CD\u4F5C\u306F\u53D6\u308A\u6D88\u305B\u307E\u305B\u3093\u3002`):
U.classList.contains("bot-log-delete-all")?await j({all:!0},`${l.username||"\u3053\u306E\u30A2\u30AB\u30A6\u30F3\u30C8"}\
 \u306E\u30DC\u30C3\u30C8\u691C\u51FA\u306E\u8A18\u9332\u3092\u3059\u3079\u3066\uFF08${l.total}\u4EF6\uFF09\u524A\u9664\u3057\
\u307E\u3059\u304B\uFF1F\u3053\u306E\u64CD\u4F5C\u306F\u53D6\u308A\u6D88\u305B\u307E\u305B\u3093\u3002`):
U.classList.contains("bot-log-unlock")?await L("/api/bot/account/clear-lock",`${l.username||"\u3053\u306E\u30A2\u30AB\u30A6\u30F3\u30C8"}\
 \u306E\u30ED\u30C3\u30AF\u3092\u89E3\u9664\u3057\u307E\u3059\u304B\uFF1F
\u3053\u306E\u30A2\u30AB\u30A6\u30F3\u30C8\u306EIP\u30A2\u30C9\u30EC\u30B9\u3068\u7AEF\u672B\u306B\u304B\u304B\u3063\u3066\u3044\u308B\u30ED\u30C3\u30AF\u3082\u89E3\u9664\u3057\u307E\u3059\u3002`,
"\u30ED\u30C3\u30AF\u3092\u89E3\u9664\u3057\u307E\u3057\u305F"):U.classList.contains("bot-log-unbloc\
k")&&await L("/api/bot/account/clear-identifiers",`${l.username||"\u3053\u306E\u30A2\u30AB\u30A6\u30F3\u30C8"}\
 \u304C\u8D77\u70B9\u306EIP\u30FB\u7AEF\u672B\u306EBAN\u3092\u89E3\u9664\u3057\u307E\u3059\u304B\uFF1F
\u89E3\u9664\u3059\u308B\u3068\u3001\u305D\u306EIP\u30A2\u30C9\u30EC\u30B9\u3084\u7AEF\u672B\u304B\u3089\u65B0\u3057\u3044\u30A2\u30AB\u30A6\u30F3\u30C8\u3092\u4F5C\u308C\u308B\u3088\u3046\u306B\u306A\u308A\u307E\u3059\u3002`,
"IP\u30FB\u7AEF\u672B\u306EBAN\u3092\u89E3\u9664\u3057\u307E\u3057\u305F")})},"bind")}})();window.BotAdminLog=
BotAdminLog;let branchCreating=!1;const branchRequests=new Map,BRANCH_SAVE_WARNING="\u5206\u5C90\u5148\u306F\u901A\u5E38\u306E\u30C1\u30E3\u30C3\u30C8\u3068\u3057\u3066\u4FDD\u5B58\
\u3055\u308C\u3001\u81EA\u52D5\u524A\u9664\u3055\u308C\u307E\u305B\u3093\u3002\u30B3\u30D4\u30FC\u5BFE\u8C61\u306E\u6DFB\u4ED8\u30FB\u751F\u6210\u30D5\u30A1\u30A4\u30EB\u3082\u4FDD\u5B58\u5BFE\u8C61\u306B\u306A\u308A\u307E\u3059\u3002";
function confirmBranchSave(){return new Promise(e=>{const t=document.createElement("dialog");t.className=
"rounded-xl bg-gray-800 text-gray-100 p-6 max-w-lg border border-gray-600",t.setAttribute("aria-labe\
l","\u65B0\u3057\u3044\u30C1\u30E3\u30C3\u30C8\u306B\u5206\u5C90");const n=document.createElement("p");
n.textContent=BRANCH_SAVE_WARNING,t.appendChild(n);const i=document.createElement("form");i.method="\
dialog",i.className="flex justify-end gap-3 mt-4";for(const[a,o]of[["cancel","\u30AD\u30E3\u30F3\u30BB\u30EB"],
["save","\u4FDD\u5B58\u3057\u3066\u5206\u5C90"]]){const l=document.createElement("button");l.value=a,
l.textContent=o,l.className="rounded px-3 py-2 border border-gray-600",i.appendChild(l)}t.appendChild(
i),t.addEventListener("close",()=>{const a=t.returnValue==="save";t.remove(),e(a)},{once:!0}),document.
body.appendChild(t),t.showModal()})}r(confirmBranchSave,"confirmBranchSave");async function branchChatMessage(...e){
return window.ActivityLog?window.ActivityLog.operation("branch",()=>branchChatMessageLogged.apply(this,
e)):branchChatMessageLogged.apply(this,e)}r(branchChatMessage,"branchChatMessage");async function branchChatMessageLogged(e,t){
var a;if(branchCreating||abortController||!currentThreadId||!/^\d+$/.test(String(e))||temporaryChatEnabled&&
!await confirmBranchSave())return;const n=String(currentThreadId),i=n+":"+e;branchRequests.has(i)||branchRequests.
set(i,crypto.randomUUID().replace(/-/g,"")),branchCreating=!0,t&&(t.disabled=!0);try{const o=await apiFetch(
`/api/threads/${encodeURIComponent(n)}/branch`,{method:"POST",headers:{"Content-Type":"application/j\
son"},body:JSON.stringify({message_id:Number(e),request_id:branchRequests.get(i),confirm_persist_temporary:!!temporaryChatEnabled})}),
l=await o.json();if(!o.ok)throw new Error(l.error||"\u5206\u5C90\u3092\u4F5C\u6210\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F");
branchRequests.delete(i),await loadMessages(l.id,{targetMessageId:l.leaf_id}),await loadThreads(),showToast(
"\u65B0\u3057\u3044\u30C1\u30E3\u30C3\u30C8\u306B\u5206\u5C90\u3057\u307E\u3057\u305F")}catch(o){(a=
window.ActivityLog)==null||a.log("branch.error"),showToast(o.message||"\u5206\u5C90\u3092\u4F5C\u6210\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F",
"error",!0)}finally{branchCreating=!1,t&&(t.disabled=!1)}}r(branchChatMessageLogged,"branchChatMessa\
geLogged");function renderBranchOrigin(e){let t=get("branch-origin-banner");if(!t){const n=get("chat\
-container");if(!n)return;t=document.createElement("div"),t.id="branch-origin-banner",t.className="p\
x-4 py-2 text-xs text-gray-400 border-b border-gray-700";const i=get("total-token-bar");i?i.before(t):
n.parentNode.insertBefore(t,n)}if(t.replaceChildren(),t.hidden=!e,!!e)if(e.available&&e.thread_id&&e.
message_id){const n=document.createElement("a");n.textContent="\u5206\u5C90\u5143\u306E\u30C1\u30E3\u30C3\u30C8\u3092\u958B\u304F",
n.className="text-blue-400 hover:underline",n.href="/c/"+encodeURIComponent(e.thread_id)+"?message="+
Number(e.message_id),n.onclick=i=>{i.preventDefault(),loadMessages(e.thread_id,{targetMessageId:e.message_id})},
t.appendChild(n)}else t.textContent="\u5206\u5C90\u5143\u306E\u30C1\u30E3\u30C3\u30C8\u306F\u5229\u7528\u3067\u304D\u307E\u305B\u3093"}
r(renderBranchOrigin,"renderBranchOrigin");function displayMissingMessageFiles(e,t){const n=r(i=>{try{
const a=new URL(i,location.origin);return a.origin===location.origin?decodeURIComponent(a.pathname).
replace(/^\/files\/(thumb\/)?/,""):""}catch{return String(i)}},"normalize");for(const i of t){if(!i.
missing_files||!i.missing_files.length)continue;const a=e.querySelector("#msg-"+Number(i.id));if(!a)
continue;const o=new Set(i.missing_files.flatMap(l=>{const c=String(l).replace(/^\/files\//,"");return[
c,c.replace(/^\d+\//,"")]}));a.querySelectorAll("img[src], a[href], audio[src], video[src], source[s\
rc], .file-thumb[onclick]").forEach(l=>{let c=n(l.getAttribute("src")||l.getAttribute("href")||"");if(l.
classList.contains("file-thumb")){const g=(l.getAttribute("onclick")||"").match(/window.open\('([^']+)'/);
g&&(c=n(g[1]))}if(!o.has(c))return;const d=document.createElement("span");d.className="inline-block \
rounded bg-gray-800 p-3 text-xs text-gray-400",d.textContent="\u30D5\u30A1\u30A4\u30EB\u304C\u3042\u308A\u307E\u305B\u3093",
d.title=c.split("/").pop();const m=l.closest(".chat-image-frame")||(l.tagName==="SOURCE"?l.parentNode:
l);m&&a.contains(m)&&m.replaceWith(d)})}}r(displayMissingMessageFiles,"displayMissingMessageFiles");
const SPLIT_COMPRESSION_KEY="image_split_compression",splitState={files:[],index:0,image:null,release:null,
revision:0,busy:!1,urls:[]};function splitClamp(e,t,n,i){const a=Number.parseInt(e,10);return Number.
isFinite(a)?Math.max(t,Math.min(n,a)):i}r(splitClamp,"splitClamp");function chooseSplitGrid(e,t,n){const i=splitClamp(
e,2,30,4);let a={columns:i,rows:1},o=1/0;for(let l=1;l<=i;l++){if(i%l)continue;const c=i/l,d=Math.abs(
Math.log(Math.max(1,t)/l/(Math.max(1,n)/c)));(d<o-1e-9||Math.abs(d-o)<=1e-9&&(t>=n?l>a.columns:c>a.rows))&&
(a={columns:l,rows:c},o=d)}return a}r(chooseSplitGrid,"chooseSplitGrid");function splitTiles(e,t,n,i){
const a=splitClamp(i,0,50,10)/100,o=Math.round(e/n.columns*a/2),l=Math.round(t/n.rows*a/2),c=[];for(let d=0;d<
n.rows;d++)for(let m=0;m<n.columns;m++){const g=Math.floor(m*e/n.columns),b=Math.floor((m+1)*e/n.columns),
y=Math.floor(d*t/n.rows),w=Math.floor((d+1)*t/n.rows);c.push({index:c.length,row:d,column:m,cellLeft:g,
cellTop:y,cellRight:b,cellBottom:w,left:Math.max(0,g-o),top:Math.max(0,y-l),right:Math.min(e,b+o),bottom:Math.
min(t,w+l)})}return c}r(splitTiles,"splitTiles");function splitFits(e,t,n){return Math.floor(t/e.columns)>=
16&&Math.floor(n/e.rows)>=16}r(splitFits,"splitFits");function splitTileCaption(e,t,n,i){return`Tile\
 ${e.index+1}/${t.columns*t.rows}  row ${e.row+1}/${t.rows}, col ${e.column+1}/${t.columns}  x ${e.left}\
-${e.right}, y ${e.top}-${e.bottom} of ${n}x${i}`}r(splitTileCaption,"splitTileCaption");function splitBaseName(e){
return String(e).split("/").pop().replace(/\.[^.]*$/,"").replace(/[\\/:*?"<>|\s]+/g,"_").replace(/^[_.]+|[_.]+$/g,
"").slice(0,80)||"image"}r(splitBaseName,"splitBaseName");function splitTileName(e,t,n){const i=n.columns*
n.rows;return`${e}_part${String(t.index+1).padStart(String(i).length,"0")}of${i}_r${t.row+1}c${t.column+
1}.png`}r(splitTileName,"splitTileName");function readSplitCompression(){let e;try{e=JSON.parse(localStorage.
getItem(SPLIT_COMPRESSION_KEY)||"{}")}catch{}return e=e&&typeof e=="object"?e:{},{enabled:e.enabled!==
!1,maxSizeMB:Math.max(.1,Math.min(10,Number(e.maxSizeMB)||1)),maxDimension:splitClamp(e.maxDimension,
256,8192,1920),outputType:["original","image/jpeg","image/png","image/webp"].includes(e.outputType)?
e.outputType:"original",formatOnly:e.formatOnly===!0}}r(readSplitCompression,"readSplitCompression");
function splitOptions(){return{pieces:splitClamp(get("image-split-pieces").value,2,30,4),overlap:splitClamp(
get("image-split-overlap").value,0,50,10),includeOriginal:get("image-split-original").checked,markOriginal:get(
"image-split-mark-original").checked,markPieces:get("image-split-mark-pieces").checked}}r(splitOptions,
"splitOptions");function splitCanvas(e,t){const n=document.createElement("canvas");if(n.width=e,n.height=
t,n.width!==e||n.height!==t||!n.getContext("2d"))throw new Error("\u753B\u50CF\u304C\u5927\u304D\u3059\u304E\u308B\u305F\u3081\u51E6\u7406\u3067\u304D\u307E\u305B\u3093\u3002");
return n}r(splitCanvas,"splitCanvas");async function loadSplitImage(e){const t=URL.createObjectURL(e),
n=new Image;try{return await new Promise((i,a)=>{n.onload=i,n.onerror=()=>a(new Error(`\u753B\u50CF\u3092\u8AAD\u307F\u8FBC\u3081\u307E\u305B\u3093: ${e.
name}`)),n.src=t}),{image:n,release:r(()=>{n.src="",URL.revokeObjectURL(t)},"release")}}catch(i){throw URL.
revokeObjectURL(t),i}}r(loadSplitImage,"loadSplitImage");function drawSplitOverview(e,t,n,i,a,o){const l=e.
getContext("2d"),c=e.width/n,d=e.height/i;l.drawImage(t,0,0,e.width,e.height);const m=o[0],g=m.right-
m.cellRight,b=m.bottom-m.cellBottom;l.fillStyle="rgba(250,204,21,0.18)";const y=[];for(let x=1;x<a.columns;x++){
const k=Math.floor(x*n/a.columns);l.fillRect((k-g)*c,0,2*g*c,e.height),y.push([k*c,0,k*c,e.height])}
for(let x=1;x<a.rows;x++){const k=Math.floor(x*i/a.rows);l.fillRect(0,(k-b)*d,e.width,2*b*d),y.push(
[0,k*d,e.width,k*d])}drawSplitLines(l,y,Math.max(2,Math.min(5,Math.max(e.width,e.height)/400)),!1);const w=Math.
max(14,Math.min(64,Math.min(e.width/a.columns,e.height/a.rows)*.18));l.font=`bold ${w}px monospace`,
l.textAlign="center",l.textBaseline="middle";for(const x of o){const k=(x.cellLeft+x.cellRight)/2*c,
S=(x.cellTop+x.cellBottom)/2*d;l.lineWidth=Math.max(2,w/10),l.strokeStyle="rgba(0,0,0,0.7)",l.strokeText(
String(x.index+1),k,S),l.fillStyle="#facc15",l.fillText(String(x.index+1),k,S)}}r(drawSplitOverview,
"drawSplitOverview");function drawSplitLines(e,t,n,i){e.save(),e.lineWidth=n,e.strokeStyle="rgba(250\
,204,21,0.6)",e.shadowColor="rgba(0,0,0,0.7)",e.shadowBlur=2,i&&e.setLineDash([n*4,n*3]),e.beginPath(),
t.forEach(([a,o,l,c])=>{e.moveTo(a,o),e.lineTo(l,c)}),e.stroke(),e.restore()}r(drawSplitLines,"drawS\
plitLines");async function splitCanvasFile(e,t){try{const n=await new Promise((i,a)=>e.toBlob(o=>o?i(
o):a(new Error("\u753B\u50CF\u3092\u66F8\u304D\u51FA\u305B\u307E\u305B\u3093\u3002")),"image/png"));
return new File([n],t,{type:"image/png"})}finally{e.width=0,e.height=0}}r(splitCanvasFile,"splitCanv\
asFile");async function renderSplitFiles(e,t,n){const i=await loadSplitImage(e),a=i.image;try{const o=a.
naturalWidth,l=a.naturalHeight,c=chooseSplitGrid(t.pieces,o,l);if(!splitFits(c,o,l))throw new Error(
`\u753B\u50CF\u304C\u5C0F\u3055\u3059\u304E\u308B\u305F\u3081${t.pieces}\u679A\u306B\u5206\u5272\u3067\u304D\u307E\u305B\u3093: ${e.
name}`);const d=splitTiles(o,l,c,t.overlap),m=splitBaseName(e.name),g=[],b=r(async y=>{g.push(await applyImageCompression(
y,n))},"append");if(t.includeOriginal)if(t.markOriginal){const y=splitCanvas(o,l);drawSplitOverview(
y,a,o,l,c,d),await b(await splitCanvasFile(y,`${m}_split_grid.png`))}else await b(e);for(const y of d){
const w=y.right-y.left,x=y.bottom-y.top;let k=Math.max(12,Math.min(40,Math.max(w,x)/45)),S=0;const C=splitTileCaption(
y,c,o,l);if(t.markPieces){const H=splitCanvas(1,1),J=H.getContext("2d");J.font=`bold ${k}px monospac\
e`,k=Math.max(6,k*Math.min(1,w*.96/J.measureText(C).width)),S=Math.max(12,Math.floor(k*1.8)),H.width=
0}const E=splitCanvas(w,x+S),F=E.getContext("2d");if(S&&(F.fillStyle="#111827",F.fillRect(0,0,w,S)),
F.drawImage(a,y.left,y.top,w,x,0,S,w,x),t.markPieces){F.fillStyle="#fff",F.font=`bold ${k}px monospa\
ce`,F.textBaseline="middle",F.fillText(C,w*.02,S/2);const H=[];for(const J of[y.cellLeft,y.cellRight])
J>y.left&&J<y.right&&H.push([J-y.left,S,J-y.left,S+x]);for(const J of[y.cellTop,y.cellBottom])J>y.top&&
J<y.bottom&&H.push([0,S+J-y.top,w,S+J-y.top]);drawSplitLines(F,H,Math.max(1.5,Math.min(4,Math.max(w,
x)/500)),!0)}await b(await splitCanvasFile(E,splitTileName(m,y,c)))}return g}finally{i.release()}}r(
renderSplitFiles,"renderSplitFiles");function clearSplitDownloads(){splitState.urls.forEach(e=>URL.revokeObjectURL(
e)),splitState.urls=[],get("image-split-downloads").replaceChildren()}r(clearSplitDownloads,"clearSp\
litDownloads");function closeImageSplit(){!get("image-split-modal")||splitState.busy||(splitState.revision++,
splitState.release&&splitState.release(),splitState.release=null,splitState.image=null,splitState.files=
[],clearSplitDownloads(),get("image-split-preview").width=0,hideModal("image-split-compression-modal"),
hideModal("image-split-modal"))}r(closeImageSplit,"closeImageSplit");async function openImageSplit(e){
const t=Array.from(e).filter(Boolean);t.length&&(t.length>10&&showToast("\u753B\u50CF\u306E\u5206\u5272\u306F\u4E00\u5EA6\u306B10\u679A\u307E\u3067\u3067\u3059\u3002\u5148\u982D10\u679A\u306E\u307F\u4F7F\u3044\u307E\
\u3059\u3002","warning",!0),!splitState.busy&&(closeImageSplit(),splitState.files=t.slice(0,10),splitState.
index=0,showModal("image-split-modal"),await loadSplitPreview()))}r(openImageSplit,"openImageSplit");
async function loadSplitPreview(){const e=++splitState.revision;splitState.release&&splitState.release(),
splitState.release=null,splitState.image=null,get("image-split-status").textContent="\u8AAD\u307F\u8FBC\u307F\u4E2D...";
try{const t=await loadSplitImage(splitState.files[splitState.index]);if(e!==splitState.revision){t.release();
return}splitState.image=t.image,splitState.release=t.release,get("image-split-status").textContent="",
updateSplitPreview()}catch(t){e===splitState.revision&&(get("image-split-status").textContent=t.message,
updateSplitPreview())}}r(loadSplitPreview,"loadSplitPreview");function updateSplitPreview(){const e=splitOptions(),
t=splitState.image,n=get("image-split-preview");get("image-split-mark-original").disabled=!e.includeOriginal||
splitState.busy,get("image-split-page").textContent=`${splitState.index+1} / ${splitState.files.length}\
\uFF08\u3059\u3079\u3066\u540C\u3058\u8A2D\u5B9A\u3067\u5206\u5272\u3057\u307E\u3059\uFF09`,get("ima\
ge-split-prev").disabled=splitState.busy||splitState.index===0,get("image-split-next").disabled=splitState.
busy||splitState.index>=splitState.files.length-1,get("image-split-count").textContent=`\u4F5C\u6210\u3055\u308C\u308B\u753B\u50CF: ${(e.
pieces+Number(e.includeOriginal))*splitState.files.length}\u679A`;let i=!1;if(t){const a=t.naturalWidth,
o=t.naturalHeight,l=chooseSplitGrid(e.pieces,a,o);i=splitFits(l,a,o);const c=Math.min(1,800/a,520/o);
n.width=Math.round(a*c),n.height=Math.round(o*c),i?drawSplitOverview(n,t,a,o,l,splitTiles(a,o,l,e.overlap)):
n.getContext("2d").drawImage(t,0,0,n.width,n.height),get("image-split-dimensions").textContent=i?`${l.
columns}\u5217 \xD7 ${l.rows}\u884C\u30FB1\u679A\u3042\u305F\u308A\u7D04 ${Math.floor(a/l.columns)}\xD7${Math.
floor(o/l.rows)} px\uFF08\u5143\u753B\u50CF ${a}\xD7${o} px\uFF09`:`\u3053\u306E\u753B\u50CF\u306F\u5C0F\u3055\u3059\u304E\u308B\u305F\u3081${e.
pieces}\u679A\u306B\u5206\u5272\u3067\u304D\u307E\u305B\u3093\u3002\u5206\u5272\u6570\u3092\u6E1B\u3089\u3057\u3066\u304F\u3060\u3055\u3044\u3002`}else
n.width=0,get("image-split-dimensions").textContent="";get("image-split-save").disabled=get("image-s\
plit-attach").disabled=splitState.busy||!i}r(updateSplitPreview,"updateSplitPreview");function setSplitBusy(e){
splitState.busy=e,get("image-split-modal").querySelectorAll("input,button").forEach(t=>{t.disabled=e}),
updateSplitPreview()}r(setSplitBusy,"setSplitBusy");async function runImageSplit(...e){return window.
ActivityLog?window.ActivityLog.operation("image_split",()=>runImageSplitLogged.apply(this,e)):runImageSplitLogged.
apply(this,e)}r(runImageSplit,"runImageSplit");async function runImageSplitLogged(e){var i;if(splitState.
busy)return;const t=splitOptions(),n=readSplitCompression();if(e&&browserFastModeEnabled&&browserFastLocalFiles.
size+splitState.files.length*(t.pieces+Number(t.includeOriginal))>BROWSER_FAST_MAX_IMAGES){get("imag\
e-split-status").textContent="\u9AD8\u901F\u30E2\u30FC\u30C9\u306E\u753B\u50CF\u306F4\u679A\u30FB\u5408\u8A0812MB\u307E\u3067\u3067\u3059";
return}setSplitBusy(!0),clearSplitDownloads();try{const a=[];splitState.release&&splitState.release(),
splitState.release=null,splitState.image=null;for(let o=0;o<splitState.files.length;o++)get("image-s\
plit-status").textContent=`\u51E6\u7406\u4E2D... ${o+1} / ${splitState.files.length}`,a.push(...await renderSplitFiles(
splitState.files[o],t,n));if(e){const o=Array.from(browserFastLocalFiles.values()).reduce((l,c)=>l+c.
file.size,0);if(browserFastModeEnabled&&o+a.reduce((l,c)=>l+c.size,0)>BROWSER_FAST_MAX_BYTES)throw new Error(
"\u9AD8\u901F\u30E2\u30FC\u30C9\u306E\u753B\u50CF\u306F4\u679A\u30FB\u5408\u8A0812MB\u307E\u3067\u3067\u3059");
await handleFiles(a,{skipCompression:!0}),setSplitBusy(!1),closeImageSplit()}else{for(const o of a){
const l=URL.createObjectURL(o);splitState.urls.push(l);const c=document.createElement("a");c.href=l,
c.download=o.name,c.textContent=o.name,c.className="block underline",get("image-split-downloads").append(
c),c.click()}get("image-split-status").textContent=`${a.length}\u679A\u306E\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9\u3092\u958B\u59CB\u3057\u307E\u3057\u305F\u3002\u4FDD\u5B58\u3055\u308C\u306A\u3044\u753B\u50CF\u306F\u4E0B\u306E\u30EA\u30F3\u30AF\u304B\u3089\u4FDD\u5B58\u3067\u304D\u307E\
\u3059\u3002`}}catch(a){(i=window.ActivityLog)==null||i.log("image_split.error"),get("image-split-st\
atus").textContent=a.message||"\u753B\u50CF\u3092\u5206\u5272\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\u3002"}finally{
if(setSplitBusy(!1),splitState.files.length){const a=get("image-split-status").textContent;await loadSplitPreview(),
get("image-split-status").textContent=a}}}r(runImageSplitLogged,"runImageSplitLogged");function openSplitCompression(){
const e=readSplitCompression(),t="image-split-compression";get(`${t}-enabled`).checked=e.enabled,get(
`${t}-output-type`).value=e.outputType,get(`${t}-format-only`).checked=e.formatOnly,get(`${t}-max-si\
ze`).value=e.maxSizeMB,get(`${t}-max-dim`).value=e.maxDimension,syncSplitCompressionUi(),showModal(`${t}\
-modal`)}r(openSplitCompression,"openSplitCompression");function syncSplitCompressionUi(){const e="i\
mage-split-compression";for(const t of["size","dim"]){const n=get(`${e}-format-only`).checked;get(`${e}\
-max-${t}`).disabled=n,get(`${e}-${t}-wrap`).style.opacity=n?"0.4":"1"}}r(syncSplitCompressionUi,"sy\
ncSplitCompressionUi"),window.addEventListener("popstate",()=>{splitState.busy||closeImageSplit()}),
document.addEventListener("keydown",e=>{e.key!=="Escape"||!get("image-split-modal")||(get("image-spl\
it-compression-modal").classList.contains("hidden")?get("image-split-modal").classList.contains("hid\
den")||closeImageSplit():hideModal("image-split-compression-modal"))}),document.addEventListener("DO\
MContentLoaded",()=>{if(get("image-split-modal")){get("upload-split-btn").onclick=()=>get("image-spl\
it-input").click(),get("image-split-input").onchange=e=>{openImageSplit(e.target.files),e.target.value=
""},get("upload-denoise-btn")&&get("anime-denoise-input")&&(get("upload-denoise-btn").onclick=()=>get(
"anime-denoise-input").click(),get("anime-denoise-input").onchange=async e=>{const t=e.target.files&&
e.target.files[0];if(e.target.value="",!!t){if(!isDenoisableStaticImageUrl("",t.name)){showToast("\u30A2\u30CB\
\u30E1\u30FC\u30B7\u30E7\u30F3GIF\u3084SVG\u306F\u30CE\u30A4\u30BA\u9664\u53BB\u306B\u5BFE\u5FDC\u3057\u3066\u3044\u307E\u305B\u3093",
"error",!0);return}try{await(await ensureAnimeDenoiseLoaded()).openForLocalFile(t,{onAttachNewFile:r(
async i=>{await handleFiles([i],{skipCompression:!0}),showToast("\u30CE\u30A4\u30BA\u9664\u53BB\u5F8C\u306E\u753B\u50CF\u3092\u6DFB\u4ED8\u3057\u307E\u3057\u305F",
"success")},"onAttachNewFile")})}catch(n){showToast(n&&n.message||"\u30CE\u30A4\u30BA\u9664\u53BB\u3092\u8D77\u52D5\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F",
"error",!0)}}}),get("image-split-prev").onclick=()=>{splitState.index--,loadSplitPreview()},get("ima\
ge-split-next").onclick=()=>{splitState.index++,loadSplitPreview()};for(const e of["pieces","overlap",
"original","mark-original","mark-pieces"])get(`image-split-${e}`).oninput=updateSplitPreview;get("im\
age-split-cancel").onclick=closeImageSplit,get("image-split-save").onclick=()=>runImageSplit(!1),get(
"image-split-attach").onclick=()=>runImageSplit(!0),get("image-split-settings").onclick=openSplitCompression,
get("image-split-compression-enabled").onchange=get("image-split-compression-format-only").onchange=
syncSplitCompressionUi,get("image-split-compression-close").onclick=()=>hideModal("image-split-compr\
ession-modal"),get("image-split-compression-save").onclick=()=>{const e="image-split-compression",t=get(
`${e}-max-size`),n=get(`${e}-max-dim`);if(!t.reportValidity()||!n.reportValidity())return;const i={enabled:get(
`${e}-enabled`).checked,outputType:get(`${e}-output-type`).value,formatOnly:get(`${e}-format-only`).
checked,maxSizeMB:Number(t.value),maxDimension:Number(n.value)};localStorage.setItem(SPLIT_COMPRESSION_KEY,
JSON.stringify(i)),hideModal(`${e}-modal`),showToast("\u8A2D\u5B9A\u3092\u4FDD\u5B58\u3057\u307E\u3057\u305F",
"success")}}});function takePromptForSend(e=!0){const t=get("prompt-input"),n=get("upload-list"),i=document.
querySelector(".composer-dock"),a=i==null?void 0:i.getBoundingClientRect().height,o=[t,get("file-pre\
view"),get("quote-bar")].filter(F=>F&&F.getClientRects().length&&getComputedStyle(F).display!=="none").
map(F=>F.getBoundingClientRect()),l=Math.min(...o.map(F=>F.left)),c=Math.min(...o.map(F=>F.top)),d={
left:l,top:c,width:Math.max(...o.map(F=>F.right))-l,height:Math.max(...o.map(F=>F.bottom))-c},m=window.
matchMedia("(prefers-reduced-motion: reduce)").matches,g={navigation:threadLoadSequence,text:t.value,
images:currentImageUrls,mask:currentMaskImage,quote:currentQuote,quoteId:currentQuoteMessageId,rows:n?
Array.from(n.childNodes):[],files:new Map(browserFastLocalFiles),markers:new Set(markerAppliedUploads),
progress:uploadProgressState},b=document.createElement("div");b.hidden=!0,b.className="prompt-send-h\
eld-files",b.setAttribute("aria-hidden","true"),b.append(...g.rows),document.body.appendChild(b);let y=!1,
w=!1,x=!1;const k=r(()=>{y=!0},"onInput");t.addEventListener("input",k),t.value="",["file-input","ph\
oto-input","mask-input"].forEach(F=>{const H=get(F);H&&(H.value="")}),t.style.height="auto",currentImageUrls=
[],currentMaskImage=null,browserFastLocalFiles.clear(),markerAppliedUploads.clear(),uploadProgressState=
{total:0,completed:0,active:0,perFilePct:{}},n&&n.replaceChildren(),clearQuote(),updateFilePreview(),
schedulePromptTokenEstimate(!0),updateMaskPreview();let S;i&&e&&!m&&i.animate&&(S=i.animate([{height:a+
"px"},{height:i.getBoundingClientRect().height+"px"}],{duration:350,easing:"cubic-bezier(0.22, 1, 0.\
36, 1)"}));const C=r(()=>{!w||x||(g.files.forEach(F=>{var J,O;const H=(O=(J=F==null?void 0:F.rowObj)==
null?void 0:J.row)==null?void 0:O.getAttribute("data-local-url");H&&URL.revokeObjectURL(H)}),b.remove())},
"releaseFiles"),E=r((F,H=!0)=>{w||(w=!0,F=F&&g.navigation===threadLoadSequence,x=F,t.removeEventListener(
"input",k),F?(!y&&!t.value&&(t.value=g.text,t.style.height="auto",t.style.height=Math.min(t.scrollHeight,
150)+"px"),currentImageUrls=Array.from(new Set([...g.images,...currentImageUrls])),currentMaskImage||
(currentMaskImage=g.mask),g.files.forEach((J,O)=>browserFastLocalFiles.set(O,J)),g.markers.forEach(J=>markerAppliedUploads.
add(J)),n&&n.prepend(...g.rows),b.remove(),!currentQuote&&g.quote&&(currentQuote=g.quote,currentQuoteMessageId=
g.quoteId,renderQuoteBarContent(g.quote),get("quote-bar").classList.add("visible")),uploadProgressState.
total||(uploadProgressState=g.progress),updateFilePreview(),updateMaskPreview(),schedulePromptTokenEstimate(
!0)):H&&C())},"finish");return{source:d,canRetry:r(()=>!y&&g.navigation===threadLoadSequence,"canRet\
ry"),stopDock:r(()=>S==null?void 0:S.cancel(),"stopDock"),files:g.files,releaseFiles:C,accept:r((F=!0)=>E(
!1,F),"accept"),restore:r(()=>E(!0),"restore")}}r(takePromptForSend,"takePromptForSend");function animatePromptToMessage(e,t,n){
var b;let i,a=0,o=!1;const l=[],c=get("chat-container"),d=get("prompt-input"),m=window.matchMedia("(\
prefers-reduced-motion: reduce)"),g=r(()=>{var y,w;o||(o=!0,(y=window.ActivityLog)==null||y.log("ui.\
hide"),t.stopDock(),cancelAnimationFrame(a),l.forEach(x=>x.cancel()),i==null||i.remove(),e==null||e.
classList.remove("prompt-send-hidden"),window.removeEventListener("resize",g),window.removeEventListener(
"popstate",g),window.removeEventListener("pagehide",g),document.removeEventListener("visibilitychang\
e",g),c==null||c.removeEventListener("wheel",g),c==null||c.removeEventListener("touchstart",g),d==null||
d.removeEventListener("input",g),(w=window.visualViewport)==null||w.removeEventListener("resize",g),
m.removeEventListener("change",g))},"stop");if(!n||m.matches||!e||!Element.prototype.animate)return g;
try{e.classList.remove("fade-in"),e.classList.add("prompt-send-hidden"),a=requestAnimationFrame(()=>{
var y;try{if(!e.isConnected)return g();const w=e.querySelector(".message-bubble"),x=w.getBoundingClientRect(),
k=c.getBoundingClientRect();if(!x.width||!x.height||x.bottom<=k.top||x.top>=k.bottom)return g();const S=t.
source;i=w.cloneNode(!0),i.removeAttribute("id"),i.querySelectorAll("[id]").forEach(O=>O.removeAttribute(
"id")),i.querySelectorAll(".msg-controls-sticky, .msg-controls, video, audio").forEach(O=>O.remove()),
i.classList.add("prompt-send-overlay"),i.setAttribute("aria-hidden","true"),i.inert=!0,Object.assign(
i.style,{width:x.width+"px",height:x.height+"px",left:x.left+"px",top:x.top+"px"}),document.body.appendChild(
i),(y=window.ActivityLog)==null||y.log("ui.show");const C=Math.min(S.width/x.width,Math.max(S.height,
42)/x.height,1),E=S.left+(S.width-x.width*C)/2-x.left,F=S.top+(S.height-x.height*C)/2-x.top,H=i.animate(
[{transform:`translate(${E}px, ${F}px) scale(${C})`,borderRadius:"12px",backgroundColor:getComputedStyle(
get("input-row")).backgroundColor},{transform:"translate(0, 0) scale(1)",borderRadius:getComputedStyle(
w).borderRadius,backgroundColor:getComputedStyle(w).backgroundColor}],{duration:350,easing:"cubic-be\
zier(0.22, 1, 0.36, 1)",fill:"both"});l.push(H),l.push(i.animate([{opacity:1,offset:0},{opacity:1,offset:.8},
{opacity:0}],{duration:350,fill:"both"})),e.classList.remove("prompt-send-hidden"),l.push(w.animate(
[{opacity:0,offset:0},{opacity:0,offset:.8},{opacity:1}],{duration:350,fill:"both"}));const J=r(()=>{
if(!e.isConnected||!userAutoScroll||document.hidden)return g();const O=w.getBoundingClientRect();i.style.
left=O.left+"px",i.style.top=O.top+"px",a=requestAnimationFrame(J)},"watch");a=requestAnimationFrame(
J),H.finished.then(g,g)}catch{console.warn("Prompt send animation failed"),g()}}),window.addEventListener(
"resize",g),window.addEventListener("popstate",g),window.addEventListener("pagehide",g),document.addEventListener(
"visibilitychange",g),c.addEventListener("wheel",g,{passive:!0}),c.addEventListener("touchstart",g,{
passive:!0}),d.addEventListener("input",g),(b=window.visualViewport)==null||b.addEventListener("resi\
ze",g),m.addEventListener("change",g)}catch{console.warn("Prompt send animation failed"),g()}return g}
r(animatePromptToMessage,"animatePromptToMessage");let costPricing=null,costPricingFailed=!1,costBarPath=[],
costBarReady=!1;const COST_ESTIMATE_NOTE="\u6709\u6599API\u306E\u901A\u5E38\u6599\u91D1\u306B\u3088\u308B\u6982\u7B97\uFF08USD\uFF09\u3002\u56DE\u7B54\u3054\u3068\u306E\u4FDD\u5B58\u6E08\u307F\u30E2\u30C7\u30EB\u3067\u8A08\u7B97\u3057\u307E\u3059\u3002\u5165\u529B\u4F7F\u7528\u91CF\u304C\u306A\u3044\u56DE\u7B54\u306F\u4F1A\u8A71\u5C65\u6B74\u304B\u3089\u63A8\
\u5B9A\u3057\u307E\u3059\u3002\u30E2\u30C7\u30EBAPI\u306E\u547C\u3073\u51FA\u3057\u3054\u3068\u306B\u5165\u529B\u30FB\u51FA\u529B\uFF08Thinking\u3092\u542B\u3080\uFF09\u3092\u5408\u7B97\u3057\u307E\u3059\u3002Ideogram\u306F\u30E2\u30C7\u30EB\u30FB\u54C1\u8CEA\u30FB\u901F\u5EA6\u30FB\u51E6\u7406\u5225\u306E\u5358\u4FA1\u3068\u753B\u50CF\u679A\u6570\u3067\u8A08\u7B97\u3057\u307E\u3059\u3002\u5358\u4FA1\u672A\u516C\u8868\u306E\u8A2D\u5B9A\u306F\u516C\u8868\u6700\u5B89\u5024\u3092\u4E0B\u9650\u3068\u3057\
\u3066\u300C\u4EE5\u4E0A\u30FB\u4E00\u90E8\u672A\u7B97\u5165\u300D\u3067\u8868\u793A\u3057\u307E\u3059\u3002\u4F7F\u7528\u91CF\u672A\u53D6\u5F97\u306E\u547C\u3073\u51FA\u3057\u306F\u4E00\u90E8\u672A\u7B97\u5165\u3067\u3059\u3002API\u5831\u544A\u306E\u30AD\u30E3\u30C3\u30B7\u30E5\u8AAD\u8FBC\u30FB\u66F8\u8FBC\u3068\u691C\u7D22\u306A\u3069\u306E\u8FFD\u52A0\u6599\u91D1\u3092\u542B\u307F\u307E\u3059\u3002Batch API\u306F\u4E8B\u696D\u8005\u3054\u3068\u306E\u5272\u5F15\u7387\uFF08\u5272\u5F15\u306E\u306A\u3044\u4E8B\u696D\u8005\u3092\u542B\
\u3080\uFF09\u3001Gemini Flex\u306F\u6A19\u6E96\u6599\u91D1\u306E50%\u3067\u8A08\u7B97\u3057\u3001\u5272\u5F15\u5BFE\u8C61\u5916\u306E\u30AD\u30E3\u30C3\u30B7\u30E5\u8AAD\u8FBC\u306F\u901A\u5E38\u5358\u4FA1\u306E\u307E\u307E\u3067\u3059\u3002\u4FDD\u5B58\u6642\u9593\u3084\u5B9F\u884C\u6642\u9593\u306A\u3069\u53D6\u5F97\u3067\u304D\u306A\u3044\u8AB2\u91D1\u60C5\u5831\u306F\u4E00\u90E8\u672A\u7B97\u5165\u3067\u3059\u3002\u305D\u306E\u4ED6\u306E\u753B\u50CF\u30FB\u97F3\u58F0\u30FB\u52D5\u753B\u751F\u6210\u3001\u7A0E\u3001\u7121\
\u6599\u67A0\u30FB\u500B\u5225\u5951\u7D04\u306F\u542B\u307F\u307E\u305B\u3093\u3002\u6642\u9593\u5E2F\u3084\u5165\u529B\u7A2E\u5225\u3067\u5358\u4FA1\u304C\u7570\u306A\u308B\u5834\u5408\u306F\u7BC4\u56F2\u3067\u8868\u793A\u3057\u307E\u3059\u3002\u904E\u53BB\u306E\u8ACB\u6C42\u984D\u3092\u518D\u73FE\u3059\u308B\u3082\u306E\u3067\u306F\u3042\u308A\u307E\u305B\u3093\u3002";
function costTokenNumber(e){if(e==null||e==="")return null;const t=Number(e);return Number.isFinite(
t)&&t>=0?t:null}r(costTokenNumber,"costTokenNumber");function costCacheUsage(e){let t=e;if(typeof e==
"string"){if(!e.includes("cache_"))return null;try{t=JSON.parse(e)}catch{return null}}if(!t||typeof t!=
"object"||!Array.isArray(t.pricing_calls))return null;let n=0,i=0,a=!1;const o={};for(const l of t.pricing_calls){
if(!l||typeof l!="object")continue;const c=costTokenNumber(l.cache_read_tokens),d=costTokenNumber(l.
cache_write_tokens);let m=0;for(const g of["5m","1h","30m","12h"]){const b=costTokenNumber(l[`cache_\
write_${g}_tokens`]);b!==null&&(o[g]=(o[g]||0)+b,m+=b,a=!0)}(c!==null||d!==null)&&(a=!0),n+=c||0,i+=
Math.max(d||0,m)}return a?{read:n,write:i,ttls:o}:null}r(costCacheUsage,"costCacheUsage");function costRate(e,t,n){
const i=e&&(e.aliases[t]||t),a=e&&e.models[i];if(!a)return null;const o={...a};for(const l of o.changes||
[])n>=l.from&&Object.assign(o,l);return o}r(costRate,"costRate");function addRequestCost(e,t,n,i,a=!1,o=!1){
if(e.requests++,String(t.model).startsWith("grok-")&&Number.isSafeInteger(t.cost_in_usd_ticks)&&t.cost_in_usd_ticks>=
0){e.low+=t.cost_in_usd_ticks/1e10,e.high+=t.cost_in_usd_ticks/1e10,e.priced++,t.complete===!1&&e.unpriced++;
return}const l=costRate(n,t.model,i);if(!l){e.unpriced++;return}if(l.unit&&l.unit!=="token"){requestUnitCost(
e,t,l,a,o);return}const c=costTokenNumber(t.input_tokens),d=costTokenNumber(t.output_tokens),m=l.image_per_image&&
t.images!=null||l.audio_tokens_per_second&&(t.audio_in_ms!=null||t.audio_out_ms!=null||t.duration_ms!=
null);if(c===null&&d===null&&!m){e.unpriced++;return}const g=l.threshold!=null&&(l.threshold_inclusive?
(c||0)>=l.threshold:(c||0)>l.threshold);g&&e.long++;const b=requestTokenCost(t,l,g,a,o);e.low+=b.low,
e.high+=b.high,b.lowerBound&&(e.lowerBound=!0),e.priced++,((c===null||d===null)&&!b.derived||t.complete===
!1||b.incomplete)&&e.unpriced++}r(addRequestCost,"addRequestCost");function legacyImageRequest(e,t){
let n=e.image_url;try{typeof n=="string"&&(n=JSON.parse(n))}catch{n=n?[n]:[]}const i=Array.isArray(n)?
n.length:0,a=t.get(String(e.parent_id)),o=(a==null?void 0:a.prompt_options)||{};let l=a==null?void 0:
a.image_url,c=Array.isArray(l)?l.length>0:!!l&&l!=="[]"&&l!=="null",d=a;const m=new Set;for(;!c&&(d==
null?void 0:d.parent_id)!=null&&!m.has(String(d.id));)m.add(String(d.id)),d=t.get(String(d.parent_id)),
(d==null?void 0:d.role)==="assistant"&&d.image_url&&d.image_url!=="[]"&&d.image_url!=="null"&&(c=!0);
const g=String(e.model||"");if(g.startsWith("gpt-image-"))return{model:e.model,images:i||1,operation:c?
"edit":"generate",quality:o.gpt_image_quality||"auto",size:o.gpt_image_size||"auto",complete:!!a};if(g.
startsWith("grok-imagine-image"))return{model:e.model,images:i||1,operation:c?"edit":"generate",quality:o.
grok_image_quality||"medium",resolution:o.grok_image_resolution||"1k",input_images:c?1:0,complete:!!a};
const b=e.model==="ideogram-4.6",y=["remove_object","remove_background"].includes(o.ideogram_operation)?
o.ideogram_operation:c&&(b||e.model==="ideogram-4.5")?"edit":"generate";let w=o.ideogram_quality;(![
"very_low","low","medium","high"].includes(w)||w==="very_low"&&y==="generate"&&!b)&&(w=y==="edit"||b?
"medium":"high");let x=null;if(b){const S=String(o.ideogram_resolution||"").toLowerCase();y==="gener\
ate"?x=S==="4k"&&w!=="very_low"?"4k":S==="2k"||S==="4k"?"2k":"1k":w==="very_low"&&(x="2k")}const k=a?
["turbo","default","quality"].includes(o.ideogram_speed)?o.ideogram_speed:"default":null;return{model:e.
model,images:i||null,operation:y,quality:w,speed:k,...x?{resolution:x}:{},complete:!!a}}r(legacyImageRequest,
"legacyImageRequest");
