function buildSvgCodeRenderHtml(e,t){let n=!0;const i=String(e||"").replace(/<svg\b([^>]*)>/i,(o,r)=>{
let c=r;/\sxmlns\s*=/i.test(c)||(c=` xmlns="http://www.w3.org/2000/svg"${c}`),/\bxlink:/i.test(e)&&!/\sxmlns:xlink\s*=/i.
test(c)&&(c=` xmlns:xlink="http://www.w3.org/1999/xlink"${c}`);const d=c.match(/\swidth\s*=\s*["']?\s*([\d.]+)\s*(px)?\s*(?:["'\s/]|$)/i);
return d&&Number(d[1])>0&&(n=!1),`<svg${c}>`}),a=`data:image/svg+xml;charset=utf-8,${encodeURIComponent(
i)}`;return`<div class="svg-render-box svg-code-render" data-svg-key="${escapeHtml(String(t||""))}">\
<img src="${a}" alt="SVG"${n?' class="svg-code-fill"':""} decoding="async"></div>`}l(buildSvgCodeRenderHtml,
"buildSvgCodeRenderHtml");function getCanvasModeElements(){const e=get("canvas-panel");return e?{panel:e,
stage:get("conversation-stage"),title:get("canvas-panel-title"),status:get("canvas-panel-status"),blockCount:get(
"canvas-block-count"),blockList:get("canvas-block-list"),panelTabs:get("canvas-panel-tabs"),previewLang:get(
"canvas-preview-lang"),sourceSelect:get("canvas-source-select"),frame:get("canvas-preview-frame"),empty:get(
"canvas-preview-empty"),sourceScroll:get("canvas-source-scroll"),code:get("canvas-code-text"),copyBtn:get(
"canvas-panel-copy-btn"),clearBtn:get("canvas-panel-clear-btn"),closeBtn:get("canvas-panel-close-btn")}:
null}l(getCanvasModeElements,"getCanvasModeElements");function isCanvasHtmlPreviewCandidate(e,t){const n=String(
e||"").trim().toLowerCase();if(n==="html"||n==="htm"||n==="xhtml")return!0;if(n)return!1;const i=String(
t||"");return/<!doctype\s+html/i.test(i)||/<html[\s>]/i.test(i)}l(isCanvasHtmlPreviewCandidate,"isCa\
nvasHtmlPreviewCandidate");function normalizeCanvasBlock(e,t){const n=String(e&&e.lang?e.lang:"").trim(),
i=String(e&&e.code!==void 0&&e.code!==null?e.code:""),a=!!(e&&e.open);return{...e,index:t,lang:n,code:i,
open:a,key:hashString(`${n||"TEXT"}
${i||""}`)}}l(normalizeCanvasBlock,"normalizeCanvasBlock");function parseCanvasMarkdown(e){const t=String(
e||""),n=t.split(/\r?\n/),i=[],a=[],o=/^(\s*)(`{3,}|~{3,})(.*)$/;let r=null,c="",d=[];for(const g of n){
if(!r){const v=g.match(o);if(v){r=v[2],c=String(v[3]||"").trim(),d=[],i.push({lang:c,code:"",open:!0}),
a.push('<div class="canvas-code-placeholder">Canvas\u3067\u8868\u793A\u4E2D</div>');continue}a.push(
g);continue}const b=String(g||"").trim();if(b&&b.replace(/\s+/g,"")===r){const v=i[i.length-1];v&&(v.
code=d.join(`
`),v.open=!1),r=null,c="",d=[];continue}d.push(g);const y=i[i.length-1];y&&(y.code=d.join(`
`))}if(r&&i.length){const g=i[i.length-1];g&&(g.code=d.join(`
`),g.open=!0)}const u=i.map((g,b)=>normalizeCanvasBlock(g,b)),m=selectCanvasPreviewBlock(u,t);return{
renderText:a.join(`
`),blocks:u,primaryBlock:m?m.block:null,primaryIndex:m?m.index:-1,rawText:t}}l(parseCanvasMarkdown,"\
parseCanvasMarkdown");function selectCanvasPreviewBlock(e,t="",n=-1){const i=Array.isArray(e)?e:[];if(Number.
isInteger(n)&&n>=0&&n<i.length){const o=i[n];return{block:o,index:n,previewType:isCanvasHtmlPreviewCandidate(
o.lang,o.code)?"html":"code"}}if(i.length>0){const o=i.length-1,r=i[o];return{block:r,index:o,previewType:isCanvasHtmlPreviewCandidate(
r.lang,r.code)?"html":"code"}}const a=String(t||"");return isCanvasHtmlPreviewCandidate("",a)?{block:normalizeCanvasBlock(
{lang:"html",code:a,open:!0,fallback:!0},0),index:-1,previewType:"html"}:null}l(selectCanvasPreviewBlock,
"selectCanvasPreviewBlock");function getCanvasSelectedBlock(){const e=Array.isArray(canvasPreviewState.
blocks)?canvasPreviewState.blocks:[];if(!e.length){const i=String(canvasPreviewState.rawText||"");return isCanvasHtmlPreviewCandidate(
"",i)?{block:normalizeCanvasBlock({lang:"html",code:i,open:!0,fallback:!0},0),index:-1}:null}const t=Number.
isInteger(canvasPreviewState.selectedIndex)?canvasPreviewState.selectedIndex:-1,n=selectCanvasPreviewBlock(
e,canvasPreviewState.rawText,t);return!n||!n.block?null:n}l(getCanvasSelectedBlock,"getCanvasSelecte\
dBlock");function syncCanvasPreviewButtons(e=document){if(!e||typeof e.querySelectorAll!="function")
return;const t=String(canvasPreviewState.selectedKey||"");e.querySelectorAll(".canvas-preview-btn").
forEach(n=>{const i=String(n.getAttribute("data-code-key")||""),a=!!t&&t===i;n.classList.toggle("can\
vas-active",a),n.setAttribute("aria-pressed",a?"true":"false"),n.setAttribute("data-canvas-active",a?
"1":"0"),n.innerHTML=a?'<i class="fas fa-layer-group"></i>':'<i class="fas fa-window-restore"></i>',
n.title=a?"Canvas\u3067\u8868\u793A\u4E2D":"Canvas\u3067\u30D7\u30EC\u30D3\u30E5\u30FC\u3059\u308B",
n.setAttribute("aria-label",a?"Canvas\u3067\u8868\u793A\u4E2D":"Canvas\u3067\u30D7\u30EC\u30D3\u30E5\u30FC\u3059\u308B")})}
l(syncCanvasPreviewButtons,"syncCanvasPreviewButtons");function isCanvasMobileLayout(){try{return window.
matchMedia("(max-width: 1023px)").matches}catch{return!1}}l(isCanvasMobileLayout,"isCanvasMobileLayo\
ut");function animateCanvasMobileViewEntry(e,t,n){if(!e||!isCanvasMobileLayout()||t===n)return;const i={
preview:get("canvas-preview-shell"),blocks:get("canvas-block-shell"),source:get("canvas-source-shell")},
a={preview:0,blocks:1,source:2},o=i[n];if(!o||!(t in a)||!(n in a))return;canvasPreviewState.viewAnimationToken+=
1;const r=canvasPreviewState.viewAnimationToken;canvasPreviewState.viewAnimationTimer&&(clearTimeout(
canvasPreviewState.viewAnimationTimer),canvasPreviewState.viewAnimationTimer=null),Object.values(i).
forEach(d=>{d&&d.classList.remove("canvas-view-enter-from-left","canvas-view-enter-from-right")}),o.
offsetWidth;const c=a[n]<a[t]?"canvas-view-enter-from-left":"canvas-view-enter-from-right";o.classList.
add(c),canvasPreviewState.viewAnimationTimer=setTimeout(()=>{r===canvasPreviewState.viewAnimationToken&&
(o.classList.remove(c),canvasPreviewState.viewAnimationTimer=null)},340)}l(animateCanvasMobileViewEntry,
"animateCanvasMobileViewEntry");function syncCanvasPanelViewUi(e=canvasPreviewState.mobileView,t={}){
var r,c;const n=getCanvasModeElements();if(!n||!n.panel)return;const i=["preview","blocks","source"].
includes(e)?e:"preview",a=["preview","blocks","source"].includes(t.fromView)?t.fromView:canvasPreviewState.
mobileView;canvasPreviewState.mobileView=i,n.panel.dataset.canvasMobileView=i,(n.panelTabs?Array.from(
n.panelTabs.querySelectorAll("[data-canvas-panel-view]")):[]).forEach(d=>{const u=d.getAttribute("da\
ta-canvas-panel-view")===i;d.classList.toggle("active",u),d.setAttribute("aria-pressed",u?"true":"fa\
lse")}),t.animate===!0&&animateCanvasMobileViewEntry(n,a,i),t.focus!==!1&&isCanvasMobileLayout()&&(i===
"preview"&&n.frame&&!n.frame.classList.contains("hidden")?n.frame.focus({preventScroll:!0}):i==="sou\
rce"&&n.sourceScroll?n.sourceScroll.focus({preventScroll:!0}):i==="blocks"&&n.blockList&&((c=(r=n.blockList).
focus)==null||c.call(r,{preventScroll:!0})))}l(syncCanvasPanelViewUi,"syncCanvasPanelViewUi");function renderCanvasBlockChips(){
const e=getCanvasModeElements();if(!e||!e.blockList)return;const t=Array.isArray(canvasPreviewState.
blocks)?canvasPreviewState.blocks:[];if(e.blockCount&&(e.blockCount.textContent=String(t.length)),!t.
length){e.blockList.innerHTML='<div class="px-2 py-3 text-xs text-gray-500">\u30B3\u30FC\u30C9\u30D6\u30ED\u30C3\u30AF\u3092\u5F85\u6A5F\u4E2D</div>';
return}const n=Number.isInteger(canvasPreviewState.selectedIndex)?canvasPreviewState.selectedIndex:-1;
e.blockList.innerHTML=t.map((i,a)=>{const o=String(i&&i.lang?i.lang:"text").trim()||"text",r=a===n,c=i&&
i.open?"\u751F\u6210\u4E2D":"\u8868\u793A",m=(String(i&&i.code?i.code:"").split(/\r?\n/).find(y=>y.trim())||
"\u7A7A\u306E\u30B3\u30FC\u30C9\u30D6\u30ED\u30C3\u30AF").trim().replace(/\s+/g," ").slice(0,120),g=`${r?
"\u73FE\u5728\u8868\u793A\u4E2D":"\u5207\u308A\u66FF\u3048"}: ${o}`,b=`${g}\u3001${m}`;return`<butto\
n type="button" class="canvas-block-chip${r?" active":""}" data-canvas-block-index="${a}" title="${escapeHtml(
g)}" aria-label="${escapeHtml(b)}" aria-pressed="${r?"true":"false"}"><span class="canvas-block-chip\
-index">#${a+1}</span><span class="canvas-block-chip-main"><span class="canvas-block-chip-lang">${escapeHtml(
o)}</span><span class="canvas-block-chip-preview">${escapeHtml(m)}</span></span><span class="canvas-\
block-chip-state">${r?"\u8868\u793A\u4E2D":c}</span></button>`}).join("")}l(renderCanvasBlockChips,"\
renderCanvasBlockChips");function renderCanvasSourceOptions(){const e=getCanvasModeElements();if(!e||
!e.sourceSelect)return;const t=Array.isArray(canvasPreviewState.blocks)?canvasPreviewState.blocks:[];
if(!t.length){e.sourceSelect.innerHTML='<option value="">-</option>',e.sourceSelect.disabled=!0,e.sourceSelect.
dataset.canvasOptionsSignature="";return}const n=Number.isInteger(canvasPreviewState.selectedIndex)?
canvasPreviewState.selectedIndex:t.length-1;e.sourceSelect.disabled=!1;const i=t.map((o,r)=>{const c=String(
o&&o.lang?o.lang:"text").trim()||"text";return`#${r+1} ${c}`}),a=JSON.stringify(i);e.sourceSelect.dataset.
canvasOptionsSignature!==a&&(e.sourceSelect.innerHTML=i.map((o,r)=>`<option value="${r}">${escapeHtml(
o)}</option>`).join(""),e.sourceSelect.dataset.canvasOptionsSignature=a),e.sourceSelect.value=String(
n)}l(renderCanvasSourceOptions,"renderCanvasSourceOptions");function resetCanvasScrollState(){canvasPreviewState.
sourceScrollTop=0,canvasPreviewState.sourceScrollLeft=0,canvasPreviewState.frameScrollX=0,canvasPreviewState.
frameScrollY=0;const e=getCanvasModeElements();e&&e.sourceScroll&&(e.sourceScroll.scrollTop=0,e.sourceScroll.
scrollLeft=0)}l(resetCanvasScrollState,"resetCanvasScrollState");function instrumentCanvasPreviewDocument(e,t){
const n=Math.max(0,Number(canvasPreviewState.frameScrollX)||0),i=Math.max(0,Number(canvasPreviewState.
frameScrollY)||0),a=String(e||""),o=`(function(){const token=${JSON.stringify(t)};let timer=0;functi\
on report(){parent.postMessage({type:'canvas-preview-scroll',token:token,x:window.scrollX||0,y:windo\
w.scrollY||0},'*')}addEventListener('scroll',function(){clearTimeout(timer);timer=setTimeout(report,\
40)},{passive:true});addEventListener('message',function(event){const data=event.data||{};if(data.ty\
pe==='canvas-preview-restore-scroll'&&data.token===token){requestAnimationFrame(function(){scrollTo(\
Number(data.x)||0,Number(data.y)||0);report()})}});requestAnimationFrame(function(){scrollTo(${n},${i}\
);report()})})();`;try{const r=new DOMParser().parseFromString(a,"text/html"),c=r.createElement("scr\
ipt");return c.setAttribute("data-canvas-scroll-bridge","true"),c.textContent=o,(r.body||r.documentElement).
appendChild(c),`<!DOCTYPE html>
`+r.documentElement.outerHTML}catch{return`${a}<script data-canvas-scroll-bridge>${o}<\/script>`}}l(
instrumentCanvasPreviewDocument,"instrumentCanvasPreviewDocument"),window.addEventListener("message",
e=>{const t=e&&e.data?e.data:null;if(!t||t.type!=="canvas-preview-scroll")return;const n=getCanvasModeElements();
!n||!n.frame||e.source!==n.frame.contentWindow||t.token===canvasPreviewState.frameRenderToken&&(canvasPreviewState.
frameScrollX=Math.max(0,Number(t.x)||0),canvasPreviewState.frameScrollY=Math.max(0,Number(t.y)||0))});
function showCanvasPreviewPanel(){const e=getCanvasModeElements();if(!e)return;canvasPreviewState.panelAnimationToken+=
1;const t=canvasPreviewState.panelAnimationToken;canvasPreviewState.panelHideTimer&&(clearTimeout(canvasPreviewState.
panelHideTimer),canvasPreviewState.panelHideTimer=null),e.panel.classList.remove("hidden","canvas-cl\
osing"),e.stage&&e.stage.classList.add("canvas-enabled"),requestAnimationFrame(()=>{t===canvasPreviewState.
panelAnimationToken&&e.panel.classList.add("canvas-panel-open")})}l(showCanvasPreviewPanel,"showCanv\
asPreviewPanel");function hideCanvasPreviewPanel(e=!0){const t=getCanvasModeElements();if(t){if(canvasPreviewState.
panelAnimationToken+=1,canvasPreviewState.panelHideTimer&&(clearTimeout(canvasPreviewState.panelHideTimer),
canvasPreviewState.panelHideTimer=null),!e){t.panel.classList.add("hidden"),t.panel.classList.remove(
"canvas-panel-open","canvas-closing"),t.stage&&t.stage.classList.remove("canvas-enabled");return}t.panel.
classList.remove("canvas-panel-open"),t.panel.classList.add("canvas-closing"),canvasPreviewState.panelHideTimer=
window.setTimeout(()=>{t.panel.classList.add("hidden"),t.panel.classList.remove("canvas-closing"),t.
stage&&t.stage.classList.remove("canvas-enabled"),canvasPreviewState.panelHideTimer=null},220)}}l(hideCanvasPreviewPanel,
"hideCanvasPreviewPanel");function resetCanvasPreviewPanel(e="Canvas\u3067\u8868\u793A\u4E2D"){const t=getCanvasModeElements();
t&&(canvasPreviewState.blocks=[],canvasPreviewState.rawText="",canvasPreviewState.renderText="",canvasPreviewState.
selectedIndex=-1,canvasPreviewState.selectedKey="",canvasPreviewState.selectionMode="auto",canvasPreviewState.
mobileView="preview",canvasPreviewState.lastCanvasData=null,resetCanvasScrollState(),showCanvasPreviewPanel(),
syncCanvasPanelViewUi("preview",{focus:!1}),t.title&&(t.title.textContent=e),t.status&&(t.status.textContent=
"\u30B3\u30FC\u30C9\u30D6\u30ED\u30C3\u30AF\u3092\u5F85\u6A5F\u4E2D"),t.previewLang&&(t.previewLang.
textContent="idle"),t.sourceSelect&&(t.sourceSelect.innerHTML='<option value="">-</option>',t.sourceSelect.
disabled=!0,t.sourceSelect.dataset.canvasOptionsSignature=""),t.code&&(t.code.textContent=""),t.blockCount&&
(t.blockCount.textContent="0"),t.blockList&&(t.blockList.innerHTML='<div class="px-2 py-3 text-xs te\
xt-gray-500">\u30B3\u30FC\u30C9\u30D6\u30ED\u30C3\u30AF\u3092\u5F85\u6A5F\u4E2D</div>'),t.sourceScroll&&
(t.sourceScroll.scrollTop=0),t.frame&&(t.frame.removeAttribute("srcdoc"),t.frame.classList.add("hidd\
en")),t.empty&&t.empty.classList.remove("hidden"),syncCanvasPreviewButtons())}l(resetCanvasPreviewPanel,
"resetCanvasPreviewPanel");function updateCanvasPreviewState(e=null){const t=e||canvasPreviewState.lastCanvasData;
if(!t)return null;canvasPreviewState.lastCanvasData=t,canvasPreviewState.blocks=Array.isArray(t.blocks)?
t.blocks.slice():[],canvasPreviewState.rawText=String(t.rawText||""),canvasPreviewState.renderText=String(
t.renderText||"");const n=canvasPreviewState.blocks,i=Number.isInteger(canvasPreviewState.selectedIndex)?
canvasPreviewState.selectedIndex:-1;if(!n.length){const r=selectCanvasPreviewBlock([],canvasPreviewState.
rawText);return r&&r.block?(canvasPreviewState.selectedIndex=-1,canvasPreviewState.selectedKey=r.block.
key||"",r.block):(canvasPreviewState.selectedIndex=-1,canvasPreviewState.selectedKey="",canvasPreviewState.
selectionMode="auto",i!==-1&&resetCanvasScrollState(),null)}let a=n.length-1;canvasPreviewState.selectionMode===
"manual"&&i>=0&&i<n.length?a=i:canvasPreviewState.selectionMode="auto";const o=n[a]||null;return canvasPreviewState.
selectedIndex=o?a:-1,canvasPreviewState.selectedKey=o&&o.key?o.key:"",i!==canvasPreviewState.selectedIndex&&
resetCanvasScrollState(),o}l(updateCanvasPreviewState,"updateCanvasPreviewState");function refreshCanvasPreviewPanel(){
const e=getCanvasModeElements();if(!e||!canvasModeEnabled)return;showCanvasPreviewPanel(),syncCanvasPanelViewUi(
canvasPreviewState.mobileView||"preview",{focus:!1});const t=Array.isArray(canvasPreviewState.blocks)?
canvasPreviewState.blocks:[],n=getCanvasSelectedBlock(),i=n&&n.block?n.block:null,a=n&&Number.isInteger(
n.index)?n.index:-1,o=!!i,r=String(i&&i.lang?i.lang:"").trim(),c=String(i&&i.code!==void 0&&i.code!==
null?i.code:""),d=o?isCanvasHtmlPreviewCandidate(r,c):!1,u=o?d?"HTML \u3092\u30EA\u30A2\u30EB\u30BF\u30A4\u30E0\u3067\u30D7\u30EC\u30D3\u30E5\u30FC\u3057\u3066\u3044\u307E\u3059":
i&&i.open?"\u30B3\u30FC\u30C9\u30D6\u30ED\u30C3\u30AF\u3092\u751F\u6210\u4E2D":"\u30B3\u30FC\u30C9\u30D6\u30ED\u30C3\u30AF\u3092\u30D7\u30EC\u30D3\u30E5\u30FC\u3057\u3066\u3044\u307E\u3059":
"\u30B3\u30FC\u30C9\u30D6\u30ED\u30C3\u30AF\u3092\u5F85\u6A5F\u4E2D",m=o?d?`HTML Canvas Preview${t.length>
1&&a>=0?` #${a+1}/${t.length}`:""}`:`Canvas Preview: ${r||"text"}${t.length>1&&a>=0?` #${a+1}/${t.length}`:
""}`:"Canvas\u3067\u8868\u793A\u4E2D";e.title&&(e.title.textContent=m),e.status&&(e.status.textContent=
u),e.previewLang&&(e.previewLang.textContent=o?r||"text":"idle");const g=e.sourceScroll?e.sourceScroll.
scrollTop:canvasPreviewState.sourceScrollTop,b=e.sourceScroll?e.sourceScroll.scrollLeft:canvasPreviewState.
sourceScrollLeft;if(e.code&&(e.code.textContent=c),e.sourceScroll&&(e.sourceScroll.scrollTop=g,e.sourceScroll.
scrollLeft=b,canvasPreviewState.sourceScrollTop=e.sourceScroll.scrollTop,canvasPreviewState.sourceScrollLeft=
e.sourceScroll.scrollLeft),e.blockCount&&(e.blockCount.textContent=String(t.length)),renderCanvasBlockChips(),
renderCanvasSourceOptions(),o){canvasPreviewState.frameRenderToken+=1;const y=canvasPreviewState.frameRenderToken,
v=instrumentCanvasPreviewDocument(buildCanvasPreviewDocument(i),y);e.frame&&(e.frame.srcdoc=v,e.frame.
classList.remove("hidden"),e.frame.addEventListener("load",()=>{y!==canvasPreviewState.frameRenderToken||
!e.frame.contentWindow||e.frame.contentWindow.postMessage({type:"canvas-preview-restore-scroll",token:y,
x:canvasPreviewState.frameScrollX,y:canvasPreviewState.frameScrollY},"*")},{once:!0})),e.empty&&e.empty.
classList.add("hidden")}else e.frame&&(e.frame.removeAttribute("srcdoc"),e.frame.classList.add("hidd\
en")),e.empty&&e.empty.classList.remove("hidden");syncCanvasPreviewButtons()}l(refreshCanvasPreviewPanel,
"refreshCanvasPreviewPanel");function applyCanvasSelection(e,t={}){const n=Array.isArray(canvasPreviewState.
blocks)?canvasPreviewState.blocks:[];if(!n.length)return!1;const i=Number(e);if(!Number.isInteger(i)||
i<0||i>=n.length)return!1;const a=canvasPreviewState.selectedIndex!==i;return canvasPreviewState.selectedIndex=
i,canvasPreviewState.selectedKey=n[i]&&n[i].key?n[i].key:"",canvasPreviewState.selectionMode="manual",
a&&resetCanvasScrollState(),syncCanvasPanelViewUi(t.view||"preview",{focus:!1,animate:t.animateView===
!0,fromView:t.transitionFrom}),renderCanvasBlockChips(),syncCanvasPreviewButtons(),refreshCanvasPreviewPanel(),
!0}l(applyCanvasSelection,"applyCanvasSelection");function decodeCanvasPreviewButtonCode(e){if(!e)return null;
const t=e.getAttribute("data-code")||"";if(!t)return null;let n="";try{n=decodeURIComponent(t)}catch{
n=t}const i=String(e.getAttribute("data-canvas-lang")||e.getAttribute("data-lang")||"").trim(),a=String(
e.getAttribute("data-code-key")||hashString(`${i||"TEXT"}
${n||""}`));return{code:n,lang:i,codeKey:a}}l(decodeCanvasPreviewButtonCode,"decodeCanvasPreviewButt\
onCode");function collectCanvasBlocksFromButton(e){const t=decodeCanvasPreviewButtonCode(e);if(!t)return null;
const n=e&&typeof e.closest=="function"?e.closest(".message-group"):null,i=n?Array.from(n.querySelectorAll(
".canvas-preview-btn")):[];if(!i.length){const c=normalizeCanvasBlock({lang:t.lang,code:t.code,open:!1},
0);return{blocks:[c],selectedIndex:0,selectedKey:c.key||t.codeKey||""}}const a=[];let o=-1;if(i.forEach(
(c,d)=>{const u=decodeCanvasPreviewButtonCode(c);if(!u)return;const m=normalizeCanvasBlock({lang:u.lang,
code:u.code,open:!1},d);a.push(m),o===-1&&u.codeKey===t.codeKey&&(o=a.length-1)}),!a.length)return null;
o===-1&&(o=0);const r=a[o]||a[0]||null;return{blocks:a,selectedIndex:o,selectedKey:r&&r.key?r.key:t.
codeKey||""}}l(collectCanvasBlocksFromButton,"collectCanvasBlocksFromButton");function previewCanvasCodeFromButton(e){
var o;if((o=window.ActivityLog)==null||o.log("html_preview.start"),!e)return!1;const t=collectCanvasBlocksFromButton(
e);if(!t||!t.blocks||!t.blocks.length)return!1;const n=Array.isArray(canvasPreviewState.blocks)?canvasPreviewState.
blocks:[],i=n.findIndex(r=>r&&r.key===t.selectedKey);if(i!==-1&&n.length>1)return applyCanvasSelection(
i);const a=t.blocks[t.selectedIndex]||t.blocks[0]||null;return canvasPreviewState.blocks=t.blocks,canvasPreviewState.
rawText=a&&a.code!==void 0&&a.code!==null?String(a.code):"",canvasPreviewState.renderText=canvasPreviewState.
rawText,canvasPreviewState.selectedIndex=Number.isInteger(t.selectedIndex)?t.selectedIndex:0,canvasPreviewState.
selectedKey=t.selectedKey||a&&a.key||"",canvasPreviewState.selectionMode="manual",resetCanvasScrollState(),
canvasPreviewState.lastCanvasData={renderText:canvasPreviewState.renderText,blocks:t.blocks,primaryBlock:a,
primaryIndex:canvasPreviewState.selectedIndex,rawText:canvasPreviewState.rawText},canvasPreviewState.
mobileView="preview",syncCanvasPanelViewUi("preview",{focus:!1}),refreshCanvasPreviewPanel(),!0}l(previewCanvasCodeFromButton,
"previewCanvasCodeFromButton");function buildCanvasPreviewDocument(e){const t=String(e&&e.code!==void 0&&
e.code!==null?e.code:""),n=String(e&&e.lang?e.lang:"").trim().toLowerCase();if(isCanvasHtmlPreviewCandidate(
n,t))return sanitizeHtmlForPreview(t);const a=n?`Canvas Preview: ${n}`:"Canvas Preview",o=escapeHtml(
t||"");return`<!doctype html><html lang="ja"><head><meta charset="utf-8"><meta name="viewport" conte\
nt="width=device-width, initial-scale=1"><title>${escapeHtml(a)}</title><style>
                :root { color-scheme: dark; }
                html, body { margin: 0; min-height: 100%; background: #0b1220; color: #e5e7eb; font-\
family: "Noto Sans JP", system-ui, -apple-system, "Segoe UI", sans-serif; }
                body { box-sizing: border-box; padding: 16px; }
                .frame {
                    background: linear-gradient(180deg, rgba(15, 23, 42, 0.92), rgba(2, 6, 23, 0.94)\
);
                    border: 1px solid rgba(148, 163, 184, 0.18);
                    border-radius: 14px;
                    padding: 14px;
                    box-shadow: 0 20px 48px rgba(0, 0, 0, 0.34);
                }
                .label {
                    font-size: 11px;
                    text-transform: uppercase;
                    letter-spacing: 0.14em;
                    color: #67e8f9;
                    margin-bottom: 10px;
                }
                pre {
                    margin: 0;
                    white-space: pre-wrap;
                    word-break: break-word;
                    overflow-wrap: anywhere;
                    font-family: "JetBrains Mono", "Noto Sans Mono", ui-monospace, SFMono-Regular, M\
enlo, Monaco, Consolas, monospace;
                    font-size: 13px;
                    line-height: 1.6;
                    color: #e2e8f0;
                }
                .muted { color: #94a3b8; }
            </style></head><body><div class="frame"><div class="label">${escapeHtml(a)}</div><pre>${o||
'<span class="muted">Canvas\u3067\u8868\u793A\u4E2D</span>'}</pre></div></body></html>`}l(buildCanvasPreviewDocument,
"buildCanvasPreviewDocument");function syncCanvasModeUi(e=canvasModeEnabled,t={}){const n=t.persist!==
!1;if(canvasModeEnabled=!!e,n)try{localStorage.setItem(CANVAS_MODE_STORAGE_KEY,canvasModeEnabled?"tr\
ue":"false")}catch{}const i=get("enable-canvas-mode");if(i&&i.checked!==canvasModeEnabled&&(i.checked=
canvasModeEnabled),!canvasModeEnabled){if(hideCanvasPreviewPanel(t.animate!==!1),!activeStreamingBubbleId&&
currentThreadId)try{renderThreadTree({silent:!0,keepScroll:!0})}catch{}return}if(showCanvasPreviewPanel(),
isCanvasMobileLayout()&&syncCanvasPanelViewUi("preview",{focus:!1}),syncCanvasPanelViewUi(canvasPreviewState.
mobileView||"preview",{focus:!1}),!t.skipReset){if(activeStreamingBubbleId)refreshCanvasPreviewPanel();else if(resetCanvasPreviewPanel(),
currentThreadId)try{renderThreadTree({silent:!0,keepScroll:!0})}catch{}}}l(syncCanvasModeUi,"syncCan\
vasModeUi");function normalizeMarkdownNewlines(e){return String(e||"").replace(/\r\n/g,`
`).replace(/\r/g,`
`)}l(normalizeMarkdownNewlines,"normalizeMarkdownNewlines");function stripExactFencedBlock(e,t,n){let i=normalizeMarkdownNewlines(
e);const a=normalizeMarkdownNewlines(n);if(!a&&a!=="")return i;const o=t?[String(t),""]:[""];for(const r of[
"`","~"])for(let c=3;c<=10;c++){const d=r.repeat(c);for(const u of o){const m=`${d}${u}
`,g=`
${d}`,b=m+a+g;i.includes(b)&&(i=i.split(b).join(""))}}return i}l(stripExactFencedBlock,"stripExactFe\
ncedBlock");function stripVisiblePythonOutputBlock(e,t){let n=normalizeMarkdownNewlines(e);const i=normalizeMarkdownNewlines(
t==null?"":String(t)),a=[`**Output:**
`,`**Output:** 
`,"**Output:**"];for(const o of a)for(const r of["`","~"])for(let c=3;c<=10;c++){const d=r.repeat(c);
[`${o}${d}
${i}
${d}`,`${o}
${d}
${i}
${d}`,`
${o}${d}
${i}
${d}`,`
${o}
${d}
${i}
${d}`].forEach(m=>{n.includes(m)&&(n=n.split(m).join(`
`))})}return n}l(stripVisiblePythonOutputBlock,"stripVisiblePythonOutputBlock");function buildChatErrorBubbleHtml(e){
const t=String(e==null?"":e).trim()||"Unknown error";return`<div class="text-red-400 text-xs mt-2 bo\
rder border-red-500 p-2 rounded chat-error-box" role="alert"><i class="fas fa-triangle-exclamation m\
r-1"></i>Error: ${escapeHtml(t)}</div>`}l(buildChatErrorBubbleHtml,"buildChatErrorBubbleHtml");function buildChatErrorMarkdown(e,t=""){
let n=String(e==null?"":e).trim()||"Unknown error";n=n.replace(/```/g,"'''"),n.length>5e4&&(n=n.slice(
0,5e4)+"\u2026");const i="```chat_error\n"+n+"\n```",a=String(t==null?"":t).replace(/\s+$/,"");return a?
a+`

`+i:i}l(buildChatErrorMarkdown,"buildChatErrorMarkdown");function extractPythonExecutionsFromContent(e){
const t=normalizeMarkdownNewlines(e),n=[],i=[];if(!t)return{text:"",executions:n};const a=/(?:^|\n)(`{3,}|~{3,})pyexec[ \t]*\n([\s\S]*?)\n\1[ \t]*(?=\n|$)/g;
let o=t.replace(a,(b,y,v,k)=>{i.push(k);const _=String(v||"").trim();try{const C=JSON.parse(_);n.push(
{code:C&&C.code!=null?String(C.code):"",output:C&&C.output!=null?String(C.output):"",images:C&&Array.
isArray(C.images)?C.images.filter(L=>typeof L=="string"):[]})}catch{n.push({code:_,output:""})}return`\

`});const r=/!\[Agentic View\]\(([^)]+)\)/g;if(!n.length&&/!\[Agentic View\]\(/.test(t)&&(o=t.replace(
/(?:^|\n)```python\n([\s\S]*?)\n```(?:\n+\*\*Output:\*\*\n```\n([\s\S]*?)\n```)?/g,(b,y,v,k)=>(i.push(
k),n.push({code:y,output:v||"",images:[]}),`
`))),n.length){const b=new Set(n.flatMap(y=>y.images||[]));for(const y of t.matchAll(r)){if(b.has(y[1]))
continue;let v=i.length-1;for(;v>0&&i[v]>y.index;)v--;const k=n[v];k.images=Array.from(new Set([...k.
images||[],y[1]]))}o=o.replace(r,"")}n.forEach(b=>{b.code&&(o=stripExactFencedBlock(o,"python",b.code),
o=stripExactFencedBlock(o,"py",b.code)),o=stripVisiblePythonOutputBlock(o,b.output)});const c=new Set(
n.flatMap(b=>b.images||[]));o=o.replace(/(`{3,}[\s\S]*?`{3,}|~{3,}[\s\S]*?~{3,}|`[^`\n]*`)|(?<!!)\[([^\]\n]*)\]\(([^)\s]+)\)/g,
(b,y,v,k)=>!y&&c.has(k)&&/\.(?:png|jpe?g|webp|gif|bmp)(?:[?#].*)?$/i.test(k)?`![${v}](${k})`:b);const d=n.
slice().reverse().find(b=>b.images&&b.images.length),u=o.replace(/`{3,}[\s\S]*?`{3,}|~{3,}[\s\S]*?~{3,}|`[^`\n]*`/g,
""),m=new Set(Array.from(u.matchAll(/!\[[^\]\n]*\]\(([^)\s]+)\)/g),b=>b[1])),g=(d?d.images:[]).filter(
b=>/^\/files\/[A-Za-z0-9_./%-]+$/.test(b)&&!m.has(b));return g.length&&(o+=`

**Python\u306E\u6700\u5F8C\u306E\u5B9F\u884C\u753B\u50CF**

`+g.map(b=>`![Python\u306E\u6700\u5F8C\u306E\u5B9F\u884C\u753B\u50CF](${b})`).join(`

`)),o=o.replace(/[ \t]+\n/g,`
`).replace(/\n{3,}/g,`

`).replace(/^\n+/,"").replace(/\n+$/,""),{text:o,executions:n}}l(extractPythonExecutionsFromContent,
"extractPythonExecutionsFromContent");function extractMcpExecutionNotesFromContent(e){const t=normalizeMarkdownNewlines(
e),n=[];if(!t)return{text:"",notes:n};const i=[];return t.split(`
`).forEach(o=>{/^>\s*(?:🔧|🚫)\s*\*\*MCPツール実行(?:[:：]|は|（)/.test(o)?n.push(o.trim()):
i.push(o)}),{text:i.join(`
`).replace(/[ \t]+\n/g,`
`).replace(/\n{3,}/g,`

`).replace(/^\n+/,"").replace(/\n+$/,""),notes:n}}l(extractMcpExecutionNotesFromContent,"extractMcpE\
xecutionNotesFromContent");function appendMcpExecutionNotes(e,t){const n=String(e||"").trim(),i=Array.
isArray(t)?t.filter(Boolean):[];return i.length?n?`${n}

${i.join(`
`)}`:i.join(`
`):n}l(appendMcpExecutionNotes,"appendMcpExecutionNotes");function buildPythonExecDetailBoxHtml(e,t,n){
const i=e&&e.code!=null?String(e.code):"",a=e&&e.output!=null?String(e.output):"";let o="";try{window.
hljs&&typeof window.hljs.highlight=="function"?o=window.hljs.highlight(i,{language:"python"}).value:
o=escapeHtml(i)}catch{o=escapeHtml(i)}const r=(e.images||[]).filter(k=>/^\/files\/[A-Za-z0-9_./%-]+$/.
test(k)).map(k=>`![Python output](${k})`).join(`
`),c=r?`<div class="python-section"><div class="python-label">Images</div>${sanitizeMarkdownHtml(marked.
parse(r))}</div>`:"",d=escapeHtml(a),u=encodeURIComponent(i).replace(/'/g,"%27"),m=encodeURIComponent(
a).replace(/'/g,"%27"),g=hashString(`pyexec-detail
${i}
${a}
${t}`),b=n>1?`Python Execution ${t+1}/${n}`:"Python Execution",y=`<button class="download-btn" data-\
code="${u}" data-lang="python" title="\u30B3\u30FC\u30C9\u3092\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9" aria-label="\u30B3\u30FC\u30C9\u3092\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9"><i class="fas fa-download"\
></i></button>`,v=`<button class="coding-target-btn" data-code="${u}" data-code-key="${g}" data-codi\
ng-lang="python" aria-pressed="false" title="Coding Mode\u306E\u7DE8\u96C6\u5BFE\u8C61\u306B\u6307\u5B9A" aria-label="\u7DE8\u96C6\u5BFE\u8C61\u306B\u6307\u5B9A"><i class="fas\
 fa-quote-right"></i></button>`;return`<div class="code-wrapper python-box" data-collapsed="false" d\
ata-code-key="${g}"><div class="code-header"><span class="code-lang"><i class="fas fa-terminal"></i>\
 ${escapeHtml(b)}</span><div class="code-actions">${v}${y}<button class="copy-btn" data-copy="code" \
data-code="${u}" title="\u30B3\u30FC\u30C9\u3092\u30B3\u30D4\u30FC" aria-label="\u30B3\u30FC\u30C9\u3092\u30B3\u30D4\u30FC"><i class="fas fa-copy"></i></button><button cl\
ass="copy-btn" data-copy="output" data-code="${m}" title="\u51FA\u529B\u3092\u30B3\u30D4\u30FC" aria-label="\u51FA\u529B\u3092\u30B3\u30D4\u30FC"><i class="fas \
fa-align-left"></i></button></div></div><div class="code-body"><div class="python-section"><div clas\
s="python-label">Code</div><pre><code class="hljs language-python python-code">${o}</code></pre></di\
v><div class="python-section"><div class="python-label">Output</div><pre><code class="hljs language-\
plaintext python-output">${d}</code></pre></div>${c}</div></div>`}l(buildPythonExecDetailBoxHtml,"bu\
ildPythonExecDetailBoxHtml");function showPythonExecDetailModal(e=null){if(location.pathname!=="/pyt\
hon-execution"){const t={modal:"python-execution"};e!==null&&(t.messageId=e),history.pushState(t,"",
"/python-execution")}showModal("python-exec-modal")}l(showPythonExecDetailModal,"showPythonExecDetai\
lModal");function openPythonExecDetail(e){const t=messageMeta[e],n=get("python-exec-modal"),i=get("p\
ython-exec-modal-body"),a=get("python-exec-modal-title");if(!n||!i)return;const o=t&&Array.isArray(t.
python_executions)?t.python_executions:[];if(!o.length){showToast("Python\u5B9F\u884C\u7D50\u679C\u304C\u3042\u308A\u307E\u305B\u3093",
"info",!1);return}if(a){const r=o.length>1?`\uFF08${o.length}\u4EF6\uFF09`:"";a.textContent=`Python \
\u5B9F\u884C\u7D50\u679C${r}`}i.innerHTML=o.map((r,c)=>buildPythonExecDetailBoxHtml(r,c,o.length)).join(
""),i.querySelectorAll("img").forEach(r=>{r.addEventListener("click",()=>openImageViewer(r.dataset.viewerSrc||
r.src,"#python-exec-modal-body img",r))}),codingModeEnabled&&(syncCodingTargetButtons(i),syncCodingModeUi(
!0,{persist:!1})),showPythonExecDetailModal(e)}l(openPythonExecDetail,"openPythonExecDetail"),window.
openPythonExecDetail=openPythonExecDetail;function closePythonExecDetail(e=!1){get("python-exec-moda\
l")&&(hideModal("python-exec-modal"),!e&&location.pathname==="/python-execution"&&history.back())}l(
closePythonExecDetail,"closePythonExecDetail"),window.closePythonExecDetail=closePythonExecDetail;function buildAiMarkdownHtml(e,t={}){
const n=extractMcpExecutionNotesFromContent(e),i=appendMcpExecutionNotes(n.text,n.notes);if(typeof window.
buildMathStepsBubbleHtml=="function"){const r=window.buildMathStepsBubbleHtml(i,t);if(r)return!lowBandwidthMode&&
maybeNeedsMathJax(i)&&ensureMathJaxLoaded().catch(()=>{}),r}const a=canvasModeEnabled?parseCanvasMarkdown(
i):{renderText:i,blocks:[],primaryBlock:null,rawText:i};canvasModeEnabled&&(updateCanvasPreviewState(
a),refreshCanvasPreviewPanel());const o=document.createElement("div");return o.className="prose pros\
e-invert text-sm break-words",o.innerHTML=sanitizeMarkdownHtml(a.renderText),wrapRenderedSvgBoxes(o),
lowBandwidthMode||(maybeNeedsHighlight(a.renderText,o)&&ensureHighlightLoaded().catch(()=>{}),maybeNeedsMathJax(
a.renderText)&&ensureMathJaxLoaded().catch(()=>{})),o.outerHTML}l(buildAiMarkdownHtml,"buildAiMarkdo\
wnHtml");function renderAiMarkdownInto(e,t,n={}){if(!e)return;const i=extractMcpExecutionNotesFromContent(
t),a=appendMcpExecutionNotes(i.text,i.notes);if(typeof window.renderMathStepsInto=="function"&&window.
renderMathStepsInto(e,a,n)){lowBandwidthMode||maybeNeedsMathJax(a)&&ensureMathJaxLoaded().catch(()=>{});
return}const o=canvasModeEnabled?parseCanvasMarkdown(a):{renderText:a,blocks:[],primaryBlock:null,rawText:a};
if(canvasModeEnabled&&(updateCanvasPreviewState(o),refreshCanvasPreviewPanel()),n.incrementalMath){const c=document.
createElement("template");c.innerHTML=sanitizeMarkdownHtml(o.renderText,{streamMathSegments:!0});const d=new Map;
e.querySelectorAll(".stream-math-segment[data-stream-math-key]").forEach(m=>{const g=m.getAttribute(
"data-stream-math-key");g&&d.set(g,m)});const u=[];c.content.querySelectorAll(".stream-math-segment[\
data-stream-math-key]").forEach(m=>{const g=d.get(m.getAttribute("data-stream-math-key"));g?m.replaceWith(
g):u.push(m)}),restoreSvgCodeRenders(c.content,collectSvgCodeRenders(e)),e.replaceChildren(c.content),
wrapRenderedSvgBoxes(e),typeof attachGptImageDenoiseButtons=="function"&&attachGptImageDenoiseButtons(
e,get("model-select")&&get("model-select").value||""),queueHighlight(e,o.renderText),queueIncrementalMathTypeset(
u);return}const r=collectSvgCodeRenders(e);e.innerHTML=sanitizeMarkdownHtml(o.renderText),restoreSvgCodeRenders(
e,r),wrapRenderedSvgBoxes(e),typeof attachGptImageDenoiseButtons=="function"&&attachGptImageDenoiseButtons(
e,get("model-select")&&get("model-select").value||""),queueMessageDecorations(e,o.renderText)}l(renderAiMarkdownInto,
"renderAiMarkdownInto");function collectSvgCodeRenders(e){const t=new Map;return!e||typeof e.querySelectorAll!=
"function"||e.querySelectorAll(".svg-code-render[data-svg-key]").forEach(n=>{const i=n.getAttribute(
"data-svg-key");i&&!t.has(i)&&t.set(i,n)}),t}l(collectSvgCodeRenders,"collectSvgCodeRenders");function restoreSvgCodeRenders(e,t){
!e||!t||!t.size||typeof e.querySelectorAll!="function"||e.querySelectorAll(".svg-code-render[data-sv\
g-key]").forEach(n=>{const i=n.getAttribute("data-svg-key"),a=i?t.get(i):null;a&&(t.delete(i),n.replaceWith(
a))})}l(restoreSvgCodeRenders,"restoreSvgCodeRenders");function wrapRenderedSvgBoxes(e){!e||typeof e.
querySelectorAll!="function"||e.querySelectorAll("svg").forEach(t=>{if(!t||!t.parentNode||t.closest(
".svg-render-box")||t.closest("pre, code, .code-wrapper, .thought-container"))return;const n=document.
createElement("span");n.className="svg-render-box",t.parentNode.insertBefore(n,t),n.appendChild(t)})}
l(wrapRenderedSvgBoxes,"wrapRenderedSvgBoxes");const SEARCH_COMPLETE_HTML='<div class="search-box vi\
sible mb-2"><i class="fas fa-check-circle text-green-400"></i> Search complete</div>';function updateSearchBox(e,t,n){
return n!=="searching"&&n!=="done"||(t||(e.insertAdjacentHTML("afterbegin",SEARCH_COMPLETE_HTML),t=e.
querySelector(".search-box")),t.classList.toggle("animate-pulse",n==="searching"),t.innerHTML=n==="s\
earching"?'<i class="fas fa-globe"></i> Searching web...':'<i class="fas fa-check-circle text-green-\
400"></i> Search complete'),t}l(updateSearchBox,"updateSearchBox");function renderMessage(e,t,n,i,a,o,r=null,c=!0,d=null,u=null,m=null,g=null,b=null,y=null,v=null,k=null,_=!0,C=null,L=null,F=null,B=null,N=null,P=null){
const I=t==="user",T=I?"bg-blue-600":"bg-gray-700",A=I?"justify-end":"justify-start";messageStore[e]=
n;const O=!I&&n?extractPythonExecutionsFromContent(n):{text:n||"",executions:[]},D=I?n:O.text;let H=u;
if(H==null){const re=m!=null?Number(m):0,ve=g!=null?Number(g):0;(m!=null||g!=null)&&(H=re+ve)}const R=costCacheUsage(
a);messageMeta[e]={tokens_in:m,tokens_out:g,tokens_total:H,tokens_content:y,tokens_thought:v,cache_read_tokens:R?
R.read:null,cache_write_tokens:R?R.write:null,cache_write_ttls:R?R.ttls:null,is_encrypted:b,role:t,model:o,
parent_id:C,quote_text:d,image_url:i,image_mask:B,skill_name:L,batch_job:F,thought_data:a,processing_time:N,
python_executions:I?[]:O.executions||[]};let G="";d&&(G=`<div class="mb-2 p-2 bg-black/20 rounded bo\
rder-l-4 border-blue-400 text-xs text-gray-300 italic truncate max-w-full"><i class="fas fa-quote-le\
ft mr-1 opacity-50"></i>${escapeHtml(d)}</div>`);const V=(()=>{if(!I||!P)return"";let re=P;if(typeof re==
"string")try{re=JSON.parse(re)}catch{re=null}const ve=re&&typeof re=="object"?re.attached_step:null;
if(!ve||typeof ve!="object")return"";const Oe=Math.max(0,Number(ve.step_index)||0),Ge=Math.max(Oe+1,
Number(ve.total_steps)||1),ge=String(ve.title||"").trim(),de=`\u8868\u793A\u4E2D\u30B9\u30C6\u30C3\u30D7: \u30B9\u30C6\u30C3\u30D7 ${Oe+
1}/${Ge}${ge?` ${ge}`:""}`;return`<div class="mb-2 flex items-center gap-1.5 rounded-lg border borde\
r-sky-400/35 bg-black/20 px-2.5 py-1.5 text-[11px] text-sky-100 max-w-full"><i class="fas fa-graduat\
ion-cap text-sky-400 shrink-0" aria-hidden="true"></i><span class="truncate">${escapeHtml(de)}</span\
></div>`})(),W=L?`<div class="skill-notice visible"><i class="fas fa-wand-magic-sparkles"></i><span>\
Skill: <span class="font-bold">${escapeHtml(L)}</span></span></div>`:"";let X="";if(a&&!I){let re="";
try{const ve=JSON.parse(a);re=ve.text||"",ve.search_used===!0&&(X=SEARCH_COMPLETE_HTML)}catch{re=a}re&&
(X+=`<div class="thought-container"><div class="thought-header" onclick="toggleThinking(this)"><i cl\
ass="fas fa-brain text-purple-400"></i> Thinking Process</div><div class="thought-content collapsed"\
>${escapeHtml(re)}</div></div>`)}let ae="";const Q=new Set;if(!I){const re=String(D||"").replace(/`{3,}[\s\S]*?`{3,}|~{3,}[\s\S]*?~{3,}|`[^`\n]*`/g,
""),ve=Array.from(re.matchAll(/!\[[^\]\n]*\]\(([^)\s]+)\)/g),Oe=>Oe[1]);ve.push(...(O.executions||[]).
flatMap(Oe=>Oe.images||[])),ve.forEach(Oe=>{if(/^https?:\/\//i.test(Oe)&&!Oe.startsWith(FILE_BASE_URL))
try{if(new URL(Oe).origin!==window.location.origin)return}catch{return}const Ge=normalizeAttachmentPath(
Oe);Ge&&Q.add(Ge)})}if(i)try{const re=JSON.parse(i);if(re.length){const ve=[],Oe=[],Ge=["mp3","wav",
"aac","ogg","flac","aiff","aif","m4a","opus","oga","weba"];if(re.forEach(ge=>{let de=ge,dt="unknown";
if(de&&typeof de=="object"&&(dt=normalizeAttachmentSource(de.source),de=de.filepath||de.path||de.url||
de.file||""),de=normalizeAttachmentPath(de)||de,!de||!I&&Q.has(de))return;setAttachmentSourceForPath(
de,dt);const Ye=de.replace(/^\d+\//,""),ot=buildFileUrl(Ye),kt=buildAttachmentPreviewUrl(Ye),qe=de.split(
"/").pop(),rt=qe.split(".").pop().toLowerCase();["jpg","jpeg","png","webp","gif"].includes(rt)?ve.push(
buildChatImageHtml(kt,{viewerSrc:ot,alt:qe,title:qe,filename:qe})):Ge.includes(rt)?Oe.push(`<audio c\
ontrols src="${escapeHtml(ot)}" class="w-full mt-2"></audio>`):ve.push(`<div class="file-thumb bg-gr\
ay-800 border border-gray-600 rounded flex flex-col items-center justify-center cursor-pointer hover\
:bg-gray-700" onclick="window.open('${ot}')" title="${qe}"><i class="fas fa-file text-2xl text-gray-\
400 mb-1"></i><span class="text-[9px] truncate w-20 text-center">${qe}</span></div>`)}),ve.length>0){
let ge="grid-multi";ve.length===1?ge="grid-1":ve.length===2?ge="grid-2":ve.length===3?ge="grid-3":ve.
length===4&&(ge="grid-4"),ae=`<div class="image-grid ${ge}">${ve.join("")}</div>`}Oe.length>0&&(ae+=
`<div class="mt-1 space-y-1">${Oe.join("")}</div>`)}}catch{}let se="";if(I&&B)try{const re=normalizeAttachmentPath(
B)||String(B),ve=re.replace(/^\d+\//,""),Oe=buildFileUrl(ve),Ge=buildAttachmentPreviewUrl(ve),ge=re.
split("/").pop();se=`<div class="mt-2 max-w-xs rounded-lg border border-amber-300/40 bg-black/10 p-2\
"><div class="mb-1 text-[10px] font-semibold text-amber-100"><i class="fas fa-mask mr-1" aria-hidden\
="true"></i>\u30DE\u30B9\u30AF\u753B\u50CF\uFF08\u524A\u9664\u7BC4\u56F2\uFF09</div>${buildChatImageHtml(
Ge,{viewerSrc:Oe,alt:"Object Remover mask",title:"\u30DE\u30B9\u30AF\u753B\u50CF\uFF08\u524A\u9664\u7BC4\u56F2\uFF09",
filename:ge})}</div>`}catch{}const ce=I?"":`<button class="ctrl-btn" onclick="regenerateMessage('${e}\
')"><i class="fas fa-rotate-right"></i></button>`,ke=`<div class="msg-controls-sticky"><div class="m\
sg-controls"><button class="ctrl-btn" onclick="window.copyMessage('${e}', this)"><i class="fas fa-co\
py"></i></button>${I?`<button class="ctrl-btn edit-btn" data-id="${e}"><i class="fas fa-pen"></i></b\
utton>`:""}${ce}${/^\d+$/.test(String(e))?`<button class="ctrl-btn" title="\u65B0\u3057\u3044\u30C1\u30E3\u30C3\u30C8\u306B\u5206\u5C90" aria-label="\u65B0\
\u3057\u3044\u30C1\u30E3\u30C3\u30C8\u306B\u5206\u5C90" onclick="branchChatMessage('${e}', this)"><i\
 class="fas fa-code-branch"></i></button>`:""}<button class="ctrl-btn" onclick="deleteMessage('${e}'\
)"><i class="fas fa-trash"></i></button></div></div>`,me=[];!I&&o&&me.push(escapeHtml(o));const ue=[];
if(m!=null&&ue.push(`In ${m}`),g!=null){let re=`Out ${g}`;v!=null&&Number(v)>0&&(re+=` (Thought ${v}\
)`),ue.push(re)}if(ue.length||u!=null){const re=ue.length?ue.join(" / "):`${u} tokens`;me.push(`<but\
ton class="underline decoration-dotted hover:text-white token-detail-btn" onclick="openTokenDetail('${e}\
')">${re}</button>`)}if(!I&&(n||g!=null&&Number(g)>0||a)){const Oe=typeof costPricing!="undefined"&&
costPricing?"\u8CBB\u7528\u4E88\u60F3: \u8A08\u7B97\u4E2D\u2026":`\u8CBB\u7528\u4E88\u60F3: ${typeof costPricingFailed!=
"undefined"&&costPricingFailed?"\u7B97\u51FA\u4E0D\u53EF":"\u6599\u91D1\u3092\u8AAD\u307F\u8FBC\u307F\u4E2D\u2026"}`;
me.push(`<button class="underline decoration-dotted hover:text-white msg-cost-estimate-btn" data-msg\
-id="${escapeHtml(String(e))}" onclick="openTokenDetail('${e}')">${Oe}</button>`)}if(b!=null){const re=b?
"fa-lock":"fa-lock-open",ve=isAdminUser?b?"\u6697\u53F7\u5316\u72B6\u614B\uFF08\u30BF\u30C3\u30D7\u3067\u5FA9\u53F7\u5316\uFF09":
"\u5E73\u6587\u72B6\u614B\uFF08\u30BF\u30C3\u30D7\u3067\u518D\u6697\u53F7\u5316\uFF09":b?"Encrypted":
"Plain",Oe=isAdminUser?b?"text-amber-300/90 hover:text-amber-200":"text-cyan-300/90 hover:text-cyan-\
200":"text-slate-300/80 hover:text-white";me.push(`<button class="${Oe}" title="${ve}" onclick="open\
EncryptionSettings('${e}')"><i class="fas ${re}"></i></button>`)}if(!I&&O.executions&&O.executions.length){
const re=O.executions.length,ve=re>1?`Python \xD7${re}`:"Python";me.push(`<button type="button" clas\
s="python-exec-btn" onclick="openPythonExecDetail('${e}')" title="Python\u5B9F\u884C\u7D50\u679C\u3092\u8868\u793A" aria-label="Python\u5B9F\
\u884C\u7D50\u679C\u3092\u8868\u793A"><i class="fas fa-terminal"></i><span>${ve}</span></button>`)}const le=me.
length?`<div class="text-[10px] text-slate-300/90 mt-2 text-right font-mono message-footer-meta">${me.
join(" \u2022 ")}</div>`:"",ye=I?"":buildProcessingTimeHtml(e,N);let Te;const fe=!I&&F?(()=>{const re=String(
F.state||"").toUpperCase(),ve=F.status_text||(re==="JOB_STATE_SUCCEEDED"?"Batch\u51E6\u7406\u304C\u5B8C\u4E86\u3057\u307E\u3057\u305F":
re==="JOB_STATE_FAILED"?"Batch\u51E6\u7406\u306B\u5931\u6557\u3057\u307E\u3057\u305F":"Batch API\u3067\u51E6\u7406\u4E2D\
\u3067\u3059");return`<div class="batch-status-card mb-3 rounded-lg border ${re==="JOB_STATE_FAILED"||
re==="JOB_STATE_CANCELLED"||re==="JOB_STATE_EXPIRED"?"border-red-400/40 bg-red-950/30 text-red-100":
re==="JOB_STATE_SUCCEEDED"?"border-emerald-400/40 bg-emerald-950/30 text-emerald-100":"border-violet\
-400/40 bg-violet-950/30 text-violet-100"} px-3 py-2 text-xs"><div class="font-semibold"><i class="f\
as fa-layer-group mr-1"></i>Batch</div><div class="mt-1 opacity-90">${escapeHtml(ve)}</div></div>`})():
"";I?Te=`<div class="prompt-collapsible" data-message-id="${escapeHtml(String(e))}"><div class="cont\
ent-area whitespace-pre-wrap font-sans text-sm break-words">${escapeHtml(n||"")}</div><button type="\
button" class="prompt-collapse-toggle hidden" aria-expanded="false" onclick="togglePromptBubbleColla\
pse(this)"><i class="fas fa-chevron-down" aria-hidden="true"></i><span>\u3059\u3079\u3066\u8868\u793A</span></button></div>`:
(Te=fe+(D&&String(D).trim()?buildAiMarkdownHtml(D,{mathSteps:{messageId:e,state:P}}):F?'<div class="\
content-area prose prose-invert text-sm break-words text-gray-300">\u56DE\u7B54\u3092\u6E96\u5099\u3057\u3066\u3044\u307E\u3059\u2026</div>':
buildAiMarkdownHtml(D,{mathSteps:{messageId:e,state:P}})),Te.includes("content-area")||(Te=Te.replace(
"prose ","content-area prose ")));let He="";if(r){const re=r.siblings[r.current-2],ve=r.siblings[r.current];
He=`
                    <div class="flex items-center gap-2 text-[10px] text-gray-400 mt-1 select-none" \
data-version-switcher="1">
                        <button class="hover:text-white disabled:opacity-30" onclick="switchVersion(${re}\
)" ${re?"":"disabled"}><i class="fas fa-chevron-left"></i></button>
                        <span>${r.current} / ${r.total}</span>
                        <button class="hover:text-white disabled:opacity-30" onclick="switchVersion(${ve}\
)" ${ve?"":"disabled"}><i class="fas fa-chevron-right"></i></button>
                    </div>
                `}const Be=c?"fade-in":"",Ie=document.createElement("div");Ie.className=`flex ${A} m\
b-4 ${Be} relative message-group group`,Ie.id=`msg-${e}`,Ie.innerHTML=`<div class="message-bubble ${T}\
 text-white p-4 rounded-2xl shadow-md relative">${ke}${V}${G}${W}${X}${Te}${ae}${se}${He}${le}${ye}<\
/div>`;const Ve=k||get("chat-container");if(Ve&&(Ve.appendChild(Ie),I&&Ie.isConnected&&syncPromptBubbleCollapse(
Ie),_&&scrollToBottom(),!I)){const re=Ie.querySelector(".message-bubble");if(re&&(re.setAttribute("d\
ata-message-id",String(e)),P!=null))try{re.setAttribute("data-math-steps-state",typeof P=="string"?P:
JSON.stringify(P))}catch{}Ie.isConnected&&queueMessageDecorations(Ie,D),attachGptImageDenoiseButtons(
Ie,o),attachTaskListCheckboxes(Ie,e),syncCodingTargetButtons(Ie),syncCodingModeUi(codingModeEnabled,
{persist:!1})}return Ie}l(renderMessage,"renderMessage");function attachTaskListCheckboxes(e,t){if(!e||
!t)return;const n=Number(t);if(!Number.isInteger(n)||n<=0)return;const i=e.querySelectorAll('.markdo\
wn-body li > input[type="checkbox"], .content-area li > input[type="checkbox"]');!i||!i.length||i.forEach(
(a,o)=>{a.disabled=!1,a.removeAttribute("disabled"),a.style.cursor="pointer",a.setAttribute("data-ta\
sk-index",String(o)),a.dataset.taskBound!=="1"&&(a.dataset.taskBound="1",a.addEventListener("change",
async()=>{const r=!!a.checked;a.disabled=!0;try{const c={"Content-Type":"application/json"};typeof csrfToken==
"string"&&csrfToken&&(c["X-CSRFToken"]=csrfToken),(await fetch(`/api/messages/${n}/task-check`,{method:"\
POST",headers:c,credentials:"same-origin",body:JSON.stringify({task_index:o,checked:r})})).ok||(a.checked=
!r)}catch{a.checked=!r}finally{a.disabled=!1}}))})}l(attachTaskListCheckboxes,"attachTaskListCheckbo\
xes");function attachGptImageDenoiseButtons(e,t){if(!e)return;e.querySelectorAll(".chat-image-frame").
forEach(i=>{if(!i||i.dataset.denoiseBound==="1")return;const a=i.querySelector("img.chat-image");if(!a)
return;const o=a.dataset.viewerSrc||a.src||"",r=a.dataset.viewerFilename||a.title||o.split("/").pop()||
"image.png";if(!isDenoisableStaticImageUrl(o,r)||!isGptGeneratedImageContext(t,o,r))return;i.dataset.
denoiseBound="1";const c=document.createElement("span");c.className="chat-image-denoise-wrap",i.parentNode.
insertBefore(c,i),c.appendChild(i);const d=document.createElement("span");d.className="chat-image-de\
noise-bar";const u=document.createElement("button");u.type="button",u.className="chat-image-denoise-\
btn",u.setAttribute("data-progress-no-spinner","true"),u.title="\u7AEF\u672B\u5185\u3067\u4E8C\u6B21\u5143\u30A4\u30E9\u30B9\u30C8\u306E\u9B5A\u9C57\u30CE\u30A4\u30BA\u3092\u9664\u53BB",
u.innerHTML='<i class="fas fa-wand-magic-sparkles" aria-hidden="true"></i><span class="chat-image-de\
noise-label">\u30CE\u30A4\u30BA\u9664\u53BB</span>',u.addEventListener("click",m=>{m.stopPropagation(),
openAnimeDenoiseForMessageImage(a,a.dataset.viewerSrc||a.src,r)}),d.appendChild(u),c.appendChild(d)})}
l(attachGptImageDenoiseButtons,"attachGptImageDenoiseButtons");const PROMPT_COLLAPSE_THRESHOLD_PX=220,
promptBubbleCollapseOverrides=new Map;let promptCollapseResizeTimer=null;function resetPromptBubbleCollapseState(){
promptBubbleCollapseOverrides.clear()}l(resetPromptBubbleCollapseState,"resetPromptBubbleCollapseSta\
te");function updatePromptCollapseToggleUi(e,t){if(!e)return;e.classList.toggle("is-collapsed",t);const n=e.
querySelector(".prompt-collapse-toggle");if(!n)return;n.setAttribute("aria-expanded",t?"false":"true");
const i=n.querySelector("i");i&&(i.classList.toggle("fa-chevron-down",t),i.classList.toggle("fa-chev\
ron-up",!t));const a=n.querySelector("span");a&&(a.textContent=t?"\u3059\u3079\u3066\u8868\u793A":"\u6298\
\u308A\u305F\u305F\u3080")}l(updatePromptCollapseToggleUi,"updatePromptCollapseToggleUi");function syncPromptBubbleCollapse(e){
const t=e||get("chat-container");if(!t||typeof t.querySelectorAll!="function")return;(t.matches&&t.matches(
".prompt-collapsible")?[t]:Array.from(t.querySelectorAll(".prompt-collapsible"))).forEach(i=>{const a=i.
querySelector(".content-area"),o=i.querySelector(".prompt-collapse-toggle");if(!a||!o)return;const r=String(
i.getAttribute("data-message-id")||"");i.classList.contains("is-collapsed")&&i.classList.remove("is-\
collapsed");const u=(a.scrollHeight||0)>PROMPT_COLLAPSE_THRESHOLD_PX;if(i.classList.toggle("is-colla\
psible",u),o.classList.toggle("hidden",!u),!u){i.classList.remove("is-collapsed"),o.setAttribute("ar\
ia-expanded","true");return}const m=r&&promptBubbleCollapseOverrides.has(r)?promptBubbleCollapseOverrides.
get(r):null;updatePromptCollapseToggleUi(i,m!==null?m:!0)})}l(syncPromptBubbleCollapse,"syncPromptBu\
bbleCollapse");function togglePromptBubbleCollapse(e){var a;const t=e&&typeof e.closest=="function"?
e.closest(".prompt-collapsible"):null;if(!t)return;const n=String(t.getAttribute("data-message-id")||
""),i=!t.classList.contains("is-collapsed");n&&promptBubbleCollapseOverrides.set(n,i),updatePromptCollapseToggleUi(
t,i);try{(a=window.ActivityLog)==null||a.log("ui.interaction",{ui_element:"prompt_bubble_collapse",collapsed:i})}catch{}}
l(togglePromptBubbleCollapse,"togglePromptBubbleCollapse"),window.togglePromptBubbleCollapse=togglePromptBubbleCollapse,
typeof window!="undefined"&&typeof window.addEventListener=="function"&&window.addEventListener("res\
ize",()=>{promptCollapseResizeTimer&&clearTimeout(promptCollapseResizeTimer),promptCollapseResizeTimer=
setTimeout(()=>{syncPromptBubbleCollapse(get("chat-container"))},150)});const PROCESSING_PHASE_LABELS={
send:"\u9001\u4FE1\u301C\u53D7\u4ED8",queue:"\u5F85\u3061\u884C\u5217",provider:"\u521D\u56DE\u5FDC\u7B54\u307E\u3067",
generation:"\u751F\u6210",receive:"\u53D7\u4FE1\u30FB\u8868\u793A"};function formatProcessingDuration(e){
const t=Number(e);if(!Number.isFinite(t)||t<0)return"-";if(t<6e4)return`${(t/1e3).toFixed(2)}\u79D2`;
const n=t/1e3,i=Math.floor(n/60);return`${i}\u5206${(n-i*60).toFixed(1)}\u79D2`}l(formatProcessingDuration,
"formatProcessingDuration");function buildProcessingTimeHtml(e,t){if(!t||t.total_ms===null||t.total_ms===
void 0)return"";const n=formatProcessingDuration(t.total_ms);return`<div class="mt-1 text-right font\
-mono text-[10px] text-slate-400/80 processing-time-row"><button type="button" class="underline deco\
ration-dotted hover:text-white processing-time-btn" onclick="openProcessingTimeDetail('${e}')" title\
="\u56DE\u7B54\u51E6\u7406\u6642\u9593\u306E\u5185\u8A33" aria-label="\u56DE\u7B54\u51E6\u7406\u6642\u9593\u306E\u5185\u8A33">\u51E6\u7406\u6642\u9593 ${escapeHtml(
n)}</button></div>`}l(buildProcessingTimeHtml,"buildProcessingTimeHtml");function openProcessingTimeDetail(e){
const t=messageMeta[e],n=t&&t.processing_time;if(!n||n.total_ms===null||n.total_ms===void 0||!get("p\
rocessing-time-modal"))return;get("processing-time-total").textContent=formatProcessingDuration(n.total_ms);
const a=get("processing-time-first-row");if(a){const d=n.first_response_ms!==null&&n.first_response_ms!==
void 0;a.classList.toggle("hidden",!d),d&&get("processing-time-first")&&(get("processing-time-first").
textContent=formatProcessingDuration(n.first_response_ms))}const o=get("processing-time-phases");if(o){
o.replaceChildren();const d=Array.isArray(n.phases)?n.phases:[];for(const u of d){if(!u||u.ms===null||
u.ms===void 0)continue;const m=PROCESSING_PHASE_LABELS[u.key]||u.key,g=document.createElement("div");
g.className="flex justify-between gap-4";const b=document.createElement("span");b.textContent=m;const y=document.
createElement("span");y.className="font-mono",y.textContent=formatProcessingDuration(u.ms),g.appendChild(
b),g.appendChild(y),o.appendChild(g)}o.classList.toggle("hidden",o.childElementCount===0)}const r=get(
"processing-time-note");r&&(n.source==="client"?r.textContent="\u56DE\u7B54\u5B8C\u4E86\u6642\u306B\u7AEF\u672B\u3067\u8A18\u9332\u3057\u305F\u6642\u9593\u3067\u3059\u3002\u8A73\u7D30\u306A\u5185\u8A33\u306F\u5C65\u6B74\u306E\u518D\u8AAD\u307F\u8FBC\u307F\u5F8C\u306B\u8868\u793A\u3055\
\u308C\u307E\u3059\u3002":n.phases&&n.phases.length?r.textContent="\u8A18\u9332\u3067\u304D\u305F\u51E6\u7406\u533A\u9593\u306E\u5185\u8A33\u3067\u3059\u3002":
r.textContent="\u3053\u306E\u56DE\u7B54\u3067\u306F\u5408\u8A08\u6642\u9593\u3060\u3051\u3092\u8A18\u9332\u3057\u3066\u3044\u307E\u3059\u3002");
const c=get("processing-time-title");c&&(c.textContent=t&&t.model?`${t.model} (${t.role||"assistant"}\
)`:"\u56DE\u7B54\u51E6\u7406\u6642\u9593"),showModal("processing-time-modal")}l(openProcessingTimeDetail,
"openProcessingTimeDetail");function closeProcessingTimeDetail(){hideModal("processing-time-modal")}
l(closeProcessingTimeDetail,"closeProcessingTimeDetail");function showTokenDetailModal(e=null,t=!1){
if(location.pathname!=="/token-details"){const n={modal:"token-details"};t&&(n.promptEstimate=!0),e!==
null&&(n.messageId=e),history.pushState(n,"","/token-details")}showModal("token-detail-modal")}l(showTokenDetailModal,
"showTokenDetailModal");function openTokenDetail(e){var B;const t=messageMeta[e];if(!t||!get("token-\
detail-modal"))return;get("token-detail-usage").classList.remove("hidden"),get("token-detail-estimat\
e").classList.add("hidden"),cancelPromptTokenDetail();const i=t.tokens_total!==null&&t.tokens_total!==
void 0?t.tokens_total:"-",a=t.tokens_in!==null&&t.tokens_in!==void 0?t.tokens_in:"-",o=t.tokens_out!==
null&&t.tokens_out!==void 0?t.tokens_out:"-",r=t.tokens_content!==null&&t.tokens_content!==void 0?t.
tokens_content:"-",c=t.tokens_thought!==null&&t.tokens_thought!==void 0?t.tokens_thought:"-",d=t.is_encrypted===
null||t.is_encrypted===void 0?"-":t.is_encrypted?"Encrypted":"Plain",u=t.cache_read_tokens!==null&&t.
cache_read_tokens!==void 0?t.cache_read_tokens:null,m=t.cache_write_tokens!==null&&t.cache_write_tokens!==
void 0?t.cache_write_tokens:null,g=u!==null||m!==null,b=get("token-detail-context-row"),y=get("token\
-detail-context"),v=t.tokens_context!==null&&t.tokens_context!==void 0;b&&b.classList.toggle("hidden",
!v),y&&(y.innerText=v?t.tokens_context:"-"),get("token-detail-total").innerText=i,get("token-detail-\
in").innerText=a,get("token-detail-out").innerText=o,get("token-detail-content").innerText=r,get("to\
ken-detail-thought").innerText=c,get("token-detail-encrypted").innerText=d;const k=get("token-detail\
-cache-read-row"),_=get("token-detail-cache-write-row"),C=get("token-detail-cache-write-ttl");if(k&&
k.classList.toggle("hidden",!g),_&&_.classList.toggle("hidden",!g),get("token-detail-cache-read")&&(get(
"token-detail-cache-read").innerText=u===null?"-":u),get("token-detail-cache-write")&&(get("token-de\
tail-cache-write").innerText=m===null?"-":m),C){const N=["5m","1h","30m","12h"].map(P=>{var T;const I=Number(
((T=t.cache_write_ttls)==null?void 0:T[P])||0);return I>0?`${P}: ${I}`:""}).filter(Boolean);C.textContent=
N.length?`TTL ${N.join(" \xB7 ")}`:"",C.classList.toggle("hidden",!g||!N.length)}const L=get("token-\
detail-cost");if(L){L.replaceChildren();const N=t.cost_estimate||(t.role==="assistant"&&costPricing&&
typeof estimateConversationCost=="function"?estimateConversationCost([{id:e,role:t.role,model:t.model,
thought_data:t.thought_data,tokens_in:t.tokens_in,tokens_out:t.tokens_out,tokens_thought:t.tokens_thought,
tokens_content:t.tokens_content,parent_id:t.parent_id,image_url:t.image_url,batch_job:t.batch_job}],
costPricing,costBarPath):null),P=t.role==="total"&&N||t.role==="assistant"&&N;if(L.classList.toggle(
"hidden",!P),P){const I=document.createElement("p");I.textContent=costEstimateLabel(N);const T=document.
createElement("p");if(T.id="token-detail-cost-jpy",L.append(I,T),fillCostEstimateJpy(T,N),(B=N==null?
void 0:N.cache_saving)!=null&&B.active){const O=document.createElement("p");O.id="token-detail-cost-\
cache-saving",L.appendChild(O),fillCostCacheSaving(O,N)}appendCostBreakdownSummary(L,N==null?void 0:
N.breakdown,costJpyRate);const A=Array.isArray(N==null?void 0:N.items)?N.items:[];if(A.length){const O=document.
createElement("details");O.className="pt-2 border-t border-gray-700";const D=document.createElement(
"summary");D.className="cursor-pointer",D.textContent=`\u30EA\u30AF\u30A8\u30B9\u30C8\u5185\u8A33\uFF08${A.
length}\u4EF6\uFF09`,O.appendChild(D),appendCostItemList(O,A),L.appendChild(O)}for(const O of[`\u96C6\u8A08\u3057\u305FA\
PI\u547C\u3073\u51FA\u3057: ${(N==null?void 0:N.requests)||0}\u56DE`,COST_ESTIMATE_NOTE,`\u516C\u5F0F\u6599\u91D1\u78BA\u8A8D\u65E5: ${(costPricing==
null?void 0:costPricing.checked_at)||"\u53D6\u5F97\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F"}`]){
const D=document.createElement("p");D.textContent=O,L.appendChild(D)}for(const[O,D]of Object.entries(
(costPricing==null?void 0:costPricing.sources)||{})){const H=document.createElement("a");H.href=D,H.
textContent=`${O} \u516C\u5F0F\u6599\u91D1 `,H.target="_blank",H.rel="noopener noreferrer",H.className=
"underline",L.appendChild(H)}}}const F=t.model?`${t.model} (${t.role})`:`${t.role}`;get("token-detai\
l-title").innerText=F,showTokenDetailModal(e)}l(openTokenDetail,"openTokenDetail");function closeTokenDetail(e=!1){
cancelPromptTokenDetail(),get("token-detail-modal")&&(hideModal("token-detail-modal"),!e&&location.pathname===
"/token-details"&&history.back())}l(closeTokenDetail,"closeTokenDetail");function openEncryptionSettings(e){
const t=messageMeta[e];t&&openEncryptionModal(t.is_encrypted)}l(openEncryptionSettings,"openEncrypti\
onSettings");function openEncryptionModal(e){if(!get("encryption-status-modal"))return;const n=get("\
encryption-status-title"),i=get("encryption-status-body"),a=get("encryption-status-admin-actions"),o=get(
"encryption-status-admin-toggle"),r=!!e;r?(n&&(n.innerText="\u6697\u53F7\u5316\u3055\u308C\u3066\u3044\u307E\u3059"),
i&&(i.innerText=isAdminUser?"\u3053\u306E\u30E1\u30C3\u30BB\u30FC\u30B8\u306F\u4FDD\u5B58\u6642\u306B\u6697\u53F7\u5316\u3055\u308C\u3066\u3044\u307E\u3059\u3002\u7BA1\u7406\u8005\u306F\u4E0B\u306E\u30DC\u30BF\u30F3\u3067\u3053\u306E\u30C1\u30E3\u30C3\u30C8\u5168\u4F53\u3092\u5FA9\u53F7\u5316\u3067\u304D\u307E\u3059\u3002":
"\u3053\u306E\u30E1\u30C3\u30BB\u30FC\u30B8\u306F\u4FDD\u5B58\u6642\u306B\u6697\u53F7\u5316\u3055\u308C\u3066\u3044\u307E\u3059\u3002")):
(n&&(n.innerText="\u6697\u53F7\u5316\u3055\u308C\u3066\u3044\u307E\u305B\u3093"),i&&(i.innerText=isAdminUser?
"\u3053\u306E\u30E1\u30C3\u30BB\u30FC\u30B8\u306F\u6697\u53F7\u5316\u3055\u308C\u3066\u3044\u307E\u305B\u3093\u3002\u7BA1\u7406\u8005\u306F\u4E0B\u306E\u30DC\u30BF\u30F3\u3067\u3053\u306E\u30C1\u30E3\u30C3\u30C8\u5168\u4F53\u3092\u518D\u6697\u53F7\u5316\u3067\u304D\u307E\u3059\u3002":
"\u3053\u306E\u30E1\u30C3\u30BB\u30FC\u30B8\u306F\u6697\u53F7\u5316\u3055\u308C\u3066\u3044\u307E\u305B\u3093\u3002")),
a&&o&&(!!(isAdminUser&&currentThreadId)?(a.classList.remove("hidden"),o.dataset.enable=r?"0":"1",o.disabled=
!1,o.textContent=r?"\u3053\u306E\u30C1\u30E3\u30C3\u30C8\u3092\u5FA9\u53F7\u5316":"\u3053\u306E\u30C1\u30E3\u30C3\u30C8\u3092\u518D\u6697\u53F7\u5316",
o.className=r?"w-full px-3 py-2 text-xs font-bold rounded text-white bg-amber-600 hover:bg-amber-500\
 btn-hover":"w-full px-3 py-2 text-xs font-bold rounded text-white bg-cyan-700 hover:bg-cyan-600 btn\
-hover"):a.classList.add("hidden")),showEncryptionStatusModal()}l(openEncryptionModal,"openEncryptio\
nModal");function showEncryptionStatusModal(){location.pathname!=="/encryption-status"&&history.pushState(
{modal:"encryption-status"},"","/encryption-status"),showModal("encryption-status-modal")}l(showEncryptionStatusModal,
"showEncryptionStatusModal");async function toggleThreadEncryptionFromModal(){const e=get("encryptio\
n-status-admin-toggle");if(!e||!isAdminUser||!currentThreadId||e.disabled)return;const t=e.getAttribute(
"data-enable")==="1";if(!confirm(`\u3053\u306E\u30C1\u30E3\u30C3\u30C8\u3092${t?"\u518D\u6697\u53F7\u5316":
"\u5FA9\u53F7\u5316"}\u3057\u307E\u3059\u304B\uFF1F`))return;e.disabled=!0;const i=e.textContent;e.textContent=
"\u51E6\u7406\u4E2D...";try{if(typeof window.__setAdminThreadEncryption!="function"){showToast("\u6697\u53F7\u5316\u64CD\
\u4F5C\u3092\u5229\u7528\u3067\u304D\u307E\u305B\u3093","error",!0);return}await window.__setAdminThreadEncryption(
currentThreadId,t,{confirmPrompt:!1,reloadCurrent:!0})&&closeEncryptionModal()}finally{e.disabled=!1,
e.textContent=i}}l(toggleThreadEncryptionFromModal,"toggleThreadEncryptionFromModal");function closeEncryptionModal(e=!1){
hideModal("encryption-status-modal"),!e&&location.pathname==="/encryption-status"&&history.back()}l(
closeEncryptionModal,"closeEncryptionModal");function goToEncryptionSettings(){hideModal("encryption\
-status-modal"),location.pathname==="/encryption-status"&&history.replaceState({modal:"settings",from:"\
/encryption-status"},"","/settings"),typeof openSettingsModal=="function"&&(openSettingsModal(),switchTab(
"security"),setTimeout(()=>{const e=isAdminUser&&get("admin-enc-card")||get("e2ee-card");e&&e.scrollIntoView(
{behavior:"smooth",block:"center"})},150))}l(goToEncryptionSettings,"goToEncryptionSettings");function openTemporaryChatSettings(){
typeof openSettingsModal=="function"&&(openSettingsModal(),switchTab("general"),setTimeout(()=>{const e=get(
"temp-chat-settings-card");e&&(e.scrollIntoView({behavior:"smooth",block:"center"}),e.classList.add(
"ring-1","ring-amber-400/70"),setTimeout(()=>e.classList.remove("ring-1","ring-amber-400/70"),1400))},
150))}l(openTemporaryChatSettings,"openTemporaryChatSettings");const isGeminiLocalPythonMode=l((e,t,n,i)=>{
const a=(e||"").toLowerCase();return!a.includes("gemini")||a.includes("image")||a.includes("nano")||
a.includes("tts")||a.includes("native-audio")?!1:!!i&&(t||n)},"isGeminiLocalPythonMode"),confirmGeminiLocalPythonSwitch=l(
async()=>{if(!isGeminiLocalPyDialogEnabled())return!0;const e=get("gemini-local-python-modal");if(!e)
return!0;const t=get("gemini-local-python-dont-show"),n=get("gemini-local-python-continue"),i=get("g\
emini-local-python-cancel"),a=get("gemini-local-python-close");return t&&(t.checked=!1),showModal("g\
emini-local-python-modal"),await new Promise(o=>{let r=!1;function c(){n&&n.removeEventListener("cli\
ck",u),i&&i.removeEventListener("click",m),a&&a.removeEventListener("click",m),e.removeEventListener(
"click",g,!0)}l(c,"cleanup");function d(b){if(r)return;r=!0,t&&t.checked&&(setGeminiLocalPyDialogEnabled(
!1),syncGeminiLocalPyDialogSetting()),c(),hideModal("gemini-local-python-modal"),o(b)}l(d,"finalize");
function u(){d(!0)}l(u,"onOk");function m(){d(!1)}l(m,"onCancel");function g(b){b.target===e&&(b.preventDefault(),
b.stopImmediatePropagation(),m())}l(g,"onOverlay"),n&&n.addEventListener("click",u),i&&i.addEventListener(
"click",m),a&&a.addEventListener("click",m),e.addEventListener("click",g,!0)})},"confirmGeminiLocalP\
ythonSwitch");function renderPendingMessage(e=null,t=!0,n=!0,i=null,a=null){const o=t?"fade-in":"",r=i?
` id="${i}"`:"",c=buildPendingSkeletonHtml(a,"\u56DE\u7B54\u3092\u751F\u6210\u4E2D..."),d=`<div clas\
s="flex justify-start mb-4 ai-pending-row ${o}"><div${r} class="message-bubble ai-pending-bubble bg-\
gray-700 text-white p-4 rounded-2xl rounded-tl-none shadow-md relative">${c}</div></div>`,u=e||get("\
chat-container");if(u){if(typeof u.insertAdjacentHTML=="function")u.insertAdjacentHTML("beforeend",d);else{
const m=document.createElement("div");m.innerHTML=d;const g=m.firstElementChild;g&&u.appendChild(g)}
n&&scrollToBottom()}}l(renderPendingMessage,"renderPendingMessage");function beginPendingToStreamTransition(e){
if(!e||e.getAttribute("data-stream-transition")==="1")return;const t=e.querySelector(".content-area");
t&&(t.classList.remove("pending-shimmer","skeleton-pending"),t.removeAttribute("data-skeleton-kind")),
e.setAttribute("data-stream-transition","1"),e.classList.remove("ai-pending-bubble"),e.classList.add(
"ai-stream-transition"),t&&(t.classList.add("ai-stream-content-transition"),setTimeout(()=>{t&&t.classList.
remove("ai-stream-content-transition")},300)),setTimeout(()=>{e&&e.classList.remove("ai-stream-trans\
ition")},320)}l(beginPendingToStreamTransition,"beginPendingToStreamTransition");function normalizeJobIdForUi(e){
return e==null||e===""?null:String(e)}l(normalizeJobIdForUi,"normalizeJobIdForUi");function getActiveStreamingBubbleElement(){
return activeStreamingBubbleId?get(activeStreamingBubbleId):null}l(getActiveStreamingBubbleElement,"\
getActiveStreamingBubbleElement");function captureStoppedPartialBubbleSnapshot(e){if(!e)return null;
const t=Array.from(e.querySelectorAll(".prose")).some(c=>String(c.textContent||"").trim()),n=!!e.querySelector(
".python-box"),i=Array.from(e.querySelectorAll(".thought-content")).some(c=>!!String(c.textContent||
"").trim()&&c.getAttribute("data-placeholder")!=="1");if(!t&&!n&&!i)return null;const a=e.parentElement;
if(!a)return null;const o=a.cloneNode(!0);o.setAttribute("data-local-stopped-partial","1"),o.classList.
remove("fade-in");const r=o.querySelector(".message-bubble");if(r&&(r.classList.remove("ai-pending-b\
ubble","ai-stream-transition"),r.removeAttribute("data-stream-transition"),r.removeAttribute("id"),!o.
querySelector('[data-stopped-partial-note="1"]'))){const c=document.createElement("div");c.setAttribute(
"data-stopped-partial-note","1"),c.className="text-[10px] text-amber-200/90 mt-2 text-right",c.textContent=
"\u505C\u6B62\u6E08\u307F\uFF08\u9014\u4E2D\u307E\u3067\uFF09",r.appendChild(c)}return{html:o.outerHTML,
threadId:currentThreadId!=null&&currentThreadId!==""?String(currentThreadId):null}}l(captureStoppedPartialBubbleSnapshot,
"captureStoppedPartialBubbleSnapshot");function appendStoppedPartialBubbleSnapshot(e,t=null){if(!e||
!e.html)return!1;const n=currentThreadId!=null&&currentThreadId!==""?String(currentThreadId):null,i=t!=
null&&t!==""?String(t):e.threadId?String(e.threadId):null;if(i&&n&&i!==n)return!1;const a=get("chat-\
container");return a?(a.querySelectorAll('[data-local-stopped-partial="1"]').forEach(o=>o.remove()),
a.insertAdjacentHTML("beforeend",e.html),scrollToBottom(),!0):!1}l(appendStoppedPartialBubbleSnapshot,
"appendStoppedPartialBubbleSnapshot");function suppressPendingJob(e){const t=normalizeJobIdForUi(e);
t&&suppressedPendingJobIds.add(t)}l(suppressPendingJob,"suppressPendingJob");function isPendingJobSuppressed(e){
const t=normalizeJobIdForUi(e);return!!(t&&suppressedPendingJobIds.has(t))}l(isPendingJobSuppressed,
"isPendingJobSuppressed");function isManualStopAbortForThread(e=null){if(!manualStopContext)return!1;
const t=manualStopContext.threadId?String(manualStopContext.threadId):null,n=e!=null&&e!==""?String(
e):null,i=currentThreadId!=null&&currentThreadId!==""?String(currentThreadId):null;return!(t&&n&&t!==
n||t&&i&&t!==i)}l(isManualStopAbortForThread,"isManualStopAbortForThread");async function syncThreadAfterAbortedStream(e=null,t={}){
var c,d;const n=Math.max(0,Number((c=t.retries)!=null?c:1)||0),i=Math.max(0,Number((d=t.retryDelayMs)!=
null?d:180)||0),a=!!t.notifyOnFailure,o=e!=null&&e!==""?String(e):null,r=currentThreadId!=null&&currentThreadId!==
""?String(currentThreadId):null;if(!r||o&&r!==o)return!1;for(let u=0;u<=n;u++)try{return currentThreadId!=
null&&currentThreadId!==""&&String(currentThreadId)!==r?!1:(await loadMessages(r,{preserveDraft:!0,silent:!0}),
!0)}catch{u<n&&i>0&&await new Promise(g=>setTimeout(g,i))}return a&&(currentThreadId!=null&&currentThreadId!==
""?String(currentThreadId):null)===r&&showToast("\u505C\u6B62\u5F8C\u306E\u5C65\u6B74\u540C\u671F\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002\u753B\u9762\u3092\u518D\u8AAD\u307F\u8FBC\u307F\u3059\u308B\u3068\u78BA\u5B9F\u3067\u3059\u3002",
"warning",!0),!1}l(syncThreadAfterAbortedStream,"syncThreadAfterAbortedStream");function vibrateHelper(e){
try{typeof navigator!="undefined"&&navigator.vibrate&&navigator.vibrate(e)}catch(t){console.warn("Vi\
bration failed:",t)}}l(vibrateHelper,"vibrateHelper");function visibleSlashCommands(e=""){const t=String(
e||"").toLowerCase();return SLASH_COMMANDS.filter(n=>n.kind==="minimal"&&!minimalPromptMode?!1:n.label.
toLowerCase().includes(t)||n.description.toLowerCase().includes(t))}l(visibleSlashCommands,"visibleS\
lashCommands");function slashCommandSuggestionFilter(e,t){if(String(e||"").toLowerCase()!=="thinking")
return e;const i=String(t||"").trimStart().match(/^\/thinking(\s+.*)$/i);return i?`thinking${i[1]}`.
toLowerCase():e}l(slashCommandSuggestionFilter,"slashCommandSuggestionFilter");function parseSlashToggleArgument(e){
const t=String(e||"").trim().toLowerCase();if(!t||t==="toggle"||t==="\u5207\u66FF"||t==="\u5207\u308A\u66FF\u3048")
return null;if(["on","true","1","\u30AA\u30F3","\u6709\u52B9"].includes(t))return!0;if(["off","false",
"0","\u30AA\u30D5","\u7121\u52B9"].includes(t))return!1}l(parseSlashToggleArgument,"parseSlashToggle\
Argument");function executeMinimalSlashCommand(e,t=""){const n=MINIMAL_SLASH_COMMANDS.find(o=>o.id===
e);if(!n||!minimalPromptMode)return!1;if(n.action==="options")return openMinimalOptions(),!0;const i=MINIMAL_POPUP_ITEMS.
find(o=>o.key===n.itemKey);if(!i||!minimalOptionVisible(i))return showToast(`/${e} \u306F\u73FE\u5728\u306E\u30E2\u30C7\u30EB\u3067\u306F\u5229\u7528\u3067\u304D\u307E\u305B\u3093`,
"warning"),!0;if(minimalOptionDisabled(i)&&i.special!=="thinking")return showToast(`/${e} \u306F\u73FE\u5728\u5909\u66F4\u3067\u304D\u307E\u305B\u3093`,
"warning"),!0;const a=String(n.presetArgument||t||"").trim();if(i.selectId){if(!a)return showToast(`\
\u4F7F\u3044\u65B9: ${n.label} default / none`,"info"),!1;const o=get(i.selectId),r=a.toLowerCase(),
c=o?Array.from(o.options).find(d=>d.value.toLowerCase()===r||d.textContent.trim().toLowerCase()===r):
null;return!o||!c?(showToast(`${n.label}: \u6307\u5B9A\u5024\u300C${a}\u300D\u306F\u5229\u7528\u3067\u304D\u307E\u305B\u3093`,
"warning"),!1):(o.value=c.value,o.dispatchEvent(new Event("change",{bubbles:!0})),refreshMinimalOptionItems(),
showToast(`${i.label}: ${c.textContent.trim()}`,"success"),!0)}if(i.special==="thinking"&&a){const o=a.
toLowerCase(),r=activeThinkingSelect(),c=!!(r&&r.id==="reasoning-effort"),d=c?{off:"none",none:"none",
min:"low",minimal:"low",low:"low",mid:"medium",medium:"medium",high:"high",xhigh:"xhigh",max:"max"}:
{min:"minimal",minimal:"minimal",low:"low",mid:"medium",medium:"medium",high:"high"},u=parseSlashToggleArgument(
a),m=get(i.checkboxId);if(Object.prototype.hasOwnProperty.call(d,o)){const g=d[o],b=r?Array.from(r.options).
find(y=>y.value===g&&!y.disabled&&!y.classList.contains("hidden")):null;if(r&&!b)return showToast(`T\
hinking: \u300C${o}\u300D\u306F\u3053\u306E\u30E2\u30C7\u30EB\u3067\u306F\u5229\u7528\u3067\u304D\u307E\u305B\u3093`,
"warning"),!1;if(g==="none"){if(m&&m.disabled)return showToast("Thinking: \u3053\u306E\u30E2\u30C7\u30EB\u3067\u306FOFF\u306B\u3067\u304D\u307E\u305B\u3093",
"warning"),!1;m&&m.checked?(m.checked=!1,m.dispatchEvent(new Event("change",{bubbles:!0}))):r&&(r.value=
"none",r.dispatchEvent(new Event("change",{bubbles:!0})))}else m&&!m.checked&&!m.disabled&&(m.checked=
!0,m.dispatchEvent(new Event("change",{bubbles:!0}))),r&&(r.value=g,r.dispatchEvent(new Event("chang\
e",{bubbles:!0})));return refreshMinimalOptionItems(),showToast(`Thinking: ${o}`,"success"),!0}if(u===
void 0)return showToast(c?"\u4F7F\u3044\u65B9: /thinking on / off / min / low / mid / high / xhigh / max":
"\u4F7F\u3044\u65B9: /thinking on / off / min / low / mid / high","info"),!1}if(i.checkboxId&&a){const o=parseSlashToggleArgument(
a);if(o===void 0)return showToast(`\u4F7F\u3044\u65B9: ${n.label} on / off`,"info"),!1;const r=get(i.
checkboxId);if(o!==null&&r&&r.checked===o)return showToast(`${i.label}: ${o?"ON":"OFF"}`,"info"),!0}
return handleMinimalOptionClick(i),!0}l(executeMinimalSlashCommand,"executeMinimalSlashCommand");function extractSlashCommandToken(e){
const t=String(e||"").trimStart();if(!t.startsWith("/"))return null;const n=t.substring(1).split(/\s+/)[0]||
"",i=n.match(/^[a-z][\w-]*/i);return i?i[0]:n}l(extractSlashCommandToken,"extractSlashCommandToken");
function hideSlashCommandSuggestions(){const e=get("slash-command-suggestions");e&&e.classList.add("\
hidden"),slashSuggestionsVisible=!1,slashSelectedIndex=0}l(hideSlashCommandSuggestions,"hideSlashCom\
mandSuggestions");function showPendingSlashCommandIndicator(e){const t=get("slash-command-indicator"),
n=get("slash-command-name");if(!t||!n)return;const i=SLASH_COMMANDS.find(o=>o.id===e);n.textContent=
i?i.label:`/${e}`,t.classList.remove("hidden"),t.classList.add("flex");const a=get("prompt-input");a&&
i&&(a.dataset.originalPlaceholder=a.placeholder,a.placeholder=i.argumentHint||"\u8A2D\u5B9A\u5909\u66F4\u306E\u6307\u793A\u3092\u5165\u529B\uFF08\u4F8B: \u30C7\u30D5\u30A9\u30EB\u30C8\u30E2\u30C7\
\u30EB\u3092gemini-2.5-flash\u306B\u5909\u66F4\uFF09...")}l(showPendingSlashCommandIndicator,"showPe\
ndingSlashCommandIndicator");function hidePendingSlashCommandIndicator(){const e=get("slash-command-\
indicator");e&&(e.classList.remove("flex"),e.classList.add("hidden"));const t=get("prompt-input");t&&
t.dataset.originalPlaceholder&&(t.placeholder=t.dataset.originalPlaceholder,delete t.dataset.originalPlaceholder);
const n=pendingSlashCommand==="settings";pendingSlashCommand=null,n&&clearAiSettingsConversation()}l(
hidePendingSlashCommandIndicator,"hidePendingSlashCommandIndicator");function showSlashCommandSuggestions(e=""){
const t=get("slash-command-suggestions"),n=get("slash-command-list"),i=get("input-row");if(!t||!n||!i)
return;const a=visibleSlashCommands(e);if(a.length===0){hideSlashCommandSuggestions();return}slashSelectedIndex=
Math.min(slashSelectedIndex,a.length-1),n.innerHTML="",a.forEach((d,u)=>{const m=document.createElement(
"div");m.className=`px-3 py-2 flex items-center gap-3 cursor-pointer text-sm hover:bg-gray-700 ${u===
slashSelectedIndex?"bg-gray-700":""}`,m.innerHTML=`
                    <i class="fas ${d.icon||"fa-terminal"} w-4 text-blue-400"></i>
                    <div class="flex-1 min-w-0">
                        <div class="font-mono text-blue-300">${d.label}</div>
                        <div class="text-[11px] text-gray-400 truncate">${d.description}</div>
                    </div>
                `;let g=!1;m.addEventListener("pointerdown",b=>{typeof b.button=="number"&&b.button!==
0||(b.preventDefault(),g=!0,selectSlashCommand(d.id))}),m.addEventListener("click",b=>{b.preventDefault(),
g||selectSlashCommand(d.id)}),m.onmouseenter=()=>{slashSelectedIndex=u,showSlashCommandSuggestions(e)},
n.appendChild(m)});const o=i.getBoundingClientRect();positionFloatingSuggestionPopup(t,n,o,260,8),slashSuggestionsVisible=
!0}l(showSlashCommandSuggestions,"showSlashCommandSuggestions");function positionFloatingSuggestionPopup(e,t,n,i,a){
const o=window.innerHeight,r=o-n.bottom,c=n.top;if(e.style.position="fixed",e.style.left=`${Math.max(
8,n.left)}px`,e.style.zIndex="80",e.style.maxHeight="none",r<180&&c>r){const u=Math.min(i,c-a);e.style.
top="auto",e.style.bottom=`${o-n.top+4}px`,t.style.maxHeight=`${u}px`}else{const u=Math.min(i,r-a);e.
style.top=`${n.bottom+4}px`,e.style.bottom="auto",t.style.maxHeight=`${u}px`}e.classList.remove("hid\
den")}l(positionFloatingSuggestionPopup,"positionFloatingSuggestionPopup");function selectSlashCommand(e){
const t=get("prompt-input");if(!t)return;const n=t.value,i=extractSlashCommandToken(n);if(i!==null){
const r=String(n||"").trimStart();t.value=r.substring(1+i.length).trimStart()}else{const r=n.lastIndexOf(
"/");r!==-1?t.value=n.substring(0,r).trimEnd():t.value=""}hideSlashCommandSuggestions();const a=SLASH_COMMANDS.
find(r=>r.id===e),o=t.value.trim();if(a&&a.autocompleteArgument&&!o){t.value=`${a.label} `,slashSelectedIndex=
0,lastSlashFilter=null,t.dispatchEvent(new Event("input",{bubbles:!0})),t.focus();return}if(a&&a.kind===
"minimal"&&(!a.requiresArgument||o)){t.value="",executeMinimalSlashCommand(e,o),t.dispatchEvent(new Event(
"input",{bubbles:!0})),t.focus();return}pendingSlashCommand=e,showPendingSlashCommandIndicator(e),t.
focus(),t.dispatchEvent(new Event("input",{bubbles:!0}))}l(selectSlashCommand,"selectSlashCommand");
const AI_SETTING_JUMP_TARGETS={default_model:{label:"\u65E2\u5B9A\u306E\u30E2\u30C7\u30EB",tab:"gene\
ral",control:"set-default-model"},default_vision_model:{label:"Vision Model",tab:"general",control:"\
set-default-vision-model"},use_last_chat_settings:{label:"\u524D\u56DE\u306E\u8A2D\u5B9A\u3092\u7D99\u7D9A",
tab:"general",control:"set-use-last-settings"},branch_include_project:{label:"\u5206\u5C90\u3092\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8\u306B\u542B\u3081\u308B",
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
\u306E\u65E2\u5B9A\u5024",modal:"rich-paste",control:"rich-paste-use-default"},prompt_cache_config:{
label:"PromptCache\u306E\u8A2D\u5B9A",modal:"prompt-cache",control:"prompt-cache-cfg-auto-enable"}};
function formatAiSettingValue(e){if(e===!0)return"ON";if(e===!1)return"OFF";if(e==="(\u66F4\u65B0)")
return"\u66F4\u65B0\u6E08\u307F";if(e==null||e==="")return"\u672A\u8A2D\u5B9A";if(typeof e=="object")
try{return JSON.stringify(e)}catch{return"\u66F4\u65B0\u6E08\u307F"}return String(e)}l(formatAiSettingValue,
"formatAiSettingValue");function findSettingsJumpElement(e,t){const n=get(`tab-${e}`);let i=get(t);if(!n||
!i)return null;for(;i.parentElement&&i.parentElement!==n;)i=i.parentElement;return i.parentElement===
n?i:get(t)}l(findSettingsJumpElement,"findSettingsJumpElement");function openAiSettingJumpTarget(e){
const t=AI_SETTING_JUMP_TARGETS[e];if(!t){typeof window.openSettingsModal=="function"&&window.openSettingsModal();
return}if(t.modal==="rich-paste"||t.modal==="prompt-cache"){t.modal==="rich-paste"?openRichPasteModal():
typeof window.openPromptCacheModal=="function"&&window.openPromptCacheModal(),setTimeout(()=>{const n=get(
t.control);n&&(n.scrollIntoView({behavior:"smooth",block:"center"}),n.focus({preventScroll:!0}))},260);
return}typeof window.openSettingsModal=="function"&&window.openSettingsModal(),setTimeout(()=>{const n=findSettingsJumpElement(
t.tab,t.control);n?jumpToSetting(t.tab,n):switchTab(t.tab||"general")},320)}l(openAiSettingJumpTarget,
"openAiSettingJumpTarget");function removeEphemeralMessageControls(e){e&&e.querySelectorAll(".msg-co\
ntrols-sticky, .msg-controls").forEach(t=>t.remove())}l(removeEphemeralMessageControls,"removeEpheme\
ralMessageControls");function renderAiSettingsResultBubble(e,t,n="update"){const i=Object.entries(e||
{}),a=`settings-result-${Date.now()}`,o=n==="inspect",r=i.length?o?`\u73FE\u5728\u306E\u8A2D\u5B9A\u3092\u78BA\u8A8D\u3057\u307E\u3057\u305F\u3002

\u78BA\u8A8D\u3057\u305F\u9805\u76EE\u3092\u30BF\u30C3\u30D7\u3059\u308B\u3068\u3001\u8A2D\u5B9A\u753B\u9762\u306E\u8A72\u5F53\u7B87\u6240\u3078\u79FB\u52D5\u3067\u304D\u307E\u3059\u3002`:
`\u8A2D\u5B9A\u3092\u66F4\u65B0\u3057\u307E\u3057\u305F\u3002

\u5909\u66F4\u3057\u305F\u9805\u76EE\u3092\u30BF\u30C3\u30D7\u3059\u308B\u3068\u3001\u8A2D\u5B9A\u753B\u9762\u306E\u8A72\u5F53\u7B87\u6240\u3078\u79FB\u52D5\u3067\u304D\u307E\u3059\u3002`:
o?"\u78BA\u8A8D\u3067\u304D\u308B\u8A2D\u5B9A\u9805\u76EE\u304C\u3042\u308A\u307E\u305B\u3093\u3067\u3057\u305F\u3002":
"\u5909\u66F4\u3055\u308C\u305F\u8A2D\u5B9A\u9805\u76EE\u306F\u3042\u308A\u307E\u305B\u3093\u3067\u3057\u305F\u3002",
c=renderMessage(a,"assistant",r,null,null,t,null,!0,null,null,null,null,null,null,null,null,!0);if(!c)
return;removeEphemeralMessageControls(c);const d=c.querySelector(".message-bubble");if(!d||!i.length)
return;const u=document.createElement("div");u.className="mt-3 space-y-2 ai-settings-result-list",i.
forEach(([g,b])=>{const y=AI_SETTING_JUMP_TARGETS[g]||{label:g},v=document.createElement("button");v.
type="button",v.className="w-full flex items-center gap-3 rounded-xl border border-white/10 bg-black\
/20 px-3 py-2.5 text-left hover:bg-black/30 hover:border-blue-400/40 transition ai-settings-result-i\
tem";const k=document.createElement("span");k.className="min-w-0 flex-1";const _=document.createElement(
"span");_.className="block text-xs font-bold text-blue-200",_.textContent=y.label;const C=document.createElement(
"span");C.className="block mt-0.5 text-[11px] text-gray-300 break-words",C.textContent=formatAiSettingValue(
b);const L=document.createElement("i");L.className="fas fa-arrow-up-right-from-square text-[10px] te\
xt-blue-300 shrink-0",k.appendChild(_),k.appendChild(C),v.appendChild(k),v.appendChild(L),v.addEventListener(
"click",()=>openAiSettingJumpTarget(g)),u.appendChild(v)});const m=d.querySelector(".message-footer-\
meta");m?d.insertBefore(u,m):d.appendChild(u),scrollToBottom()}l(renderAiSettingsResultBubble,"rende\
rAiSettingsResultBubble");async function runAiSettingsCommand(e,t){pendingSlashCommand!=="settings"&&
(pendingSlashCommand="settings",showPendingSlashCommandIndicator("settings")),appendAiSettingsConversation(
"user",e);const n=Date.now(),i=renderMessage(`settings-user-${n}`,"user",`/settings ${e}`,null,null,
null,null,!0,null,null,null,null,null,null,null,null,!0);removeEphemeralMessageControls(i);const a=get(
"welcome-screen");a&&a.classList.add("hidden");const o=`settings-pending-${n}`,r=get("chat-container");
r&&(r.insertAdjacentHTML("beforeend",`<div id="${o}" class="flex justify-start mb-4 ai-pending-row f\
ade-in"><div class="message-bubble ai-pending-bubble bg-gray-700 text-white p-4 rounded-2xl rounded-\
tl-none shadow-md relative">${buildPendingSkeletonHtml(t,"\u8A2D\u5B9A\u30EA\u30AF\u30A8\u30B9\u30C8\u3092\u78BA\u8A8D\u3057\u3066\u3044\u307E\u3059...")}\
</div></div>`),scrollToBottom());try{const d=await(await apiFetch("/api/settings/apply-ai-prompt",{method:"\
POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({prompt:e,model:t,conversation:aiSettingsConversation})})).
json().catch(()=>({})),u=get(o);if(u&&u.remove(),d&&d.status==="ok"&&d.mode==="inspect"&&d.current){
appendAiSettingsConversation("assistant",summarizeAiSettingsConversationValues(d.current,"inspect")),
showToast(`\u73FE\u5728\u306E\u8A2D\u5B9A\u3092\u78BA\u8A8D\u3057\u307E\u3057\u305F\uFF08${Object.keys(
d.current).length}\u9805\u76EE\uFF09`,"success"),renderAiSettingsResultBubble(d.current,t,"inspect");
return}if(d&&d.status==="ok"&&d.applied){appendAiSettingsConversation("assistant",summarizeAiSettingsConversationValues(
d.applied,"update")),showToast(`\u8A2D\u5B9A\u3092\u66F4\u65B0\u3057\u307E\u3057\u305F\uFF08${Object.
keys(d.applied).length}\u9805\u76EE\uFF09`,"success");try{const b=await apiFetch(CHAT_CONFIG.urls.handleSettingsQuery).
then(y=>y.json());populateAiSafeFormFields(b),cacheUserSettings(b)}catch{}renderAiSettingsResultBubble(
d.applied,t);return}const m=d.message||d.error||"\u8A2D\u5B9A\u5909\u66F4\u306B\u5931\u6557\u3057\u307E\u3057\u305F";
appendAiSettingsConversation("assistant",`\u8A2D\u5B9A\u64CD\u4F5C\u306B\u5931\u6557\u3057\u307E\u3057\u305F: ${m}`);
const g=renderMessage(`settings-error-${Date.now()}`,"assistant",`\u8A2D\u5B9A\u5909\u66F4\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002

${m}`,null,null,t,null,!0,null,null,null,null,null,null,null,null,!0);removeEphemeralMessageControls(
g),showToast(m,"error",!0)}catch{appendAiSettingsConversation("assistant","\u8A2D\u5B9A\u64CD\u4F5C\u306E\u901A\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002");
const d=get(o);d&&d.remove();const u=renderMessage(`settings-error-${Date.now()}`,"assistant","\u8A2D\u5B9A\u5909\u66F4\u306E\
\u901A\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002\u6642\u9593\u3092\u304A\u3044\u3066\u518D\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044\u3002",
null,null,t,null,!0,null,null,null,null,null,null,null,null,!0);removeEphemeralMessageControls(u),showToast(
"\u8A2D\u5B9A\u5909\u66F4\u306E\u901A\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",!0)}}
l(runAiSettingsCommand,"runAiSettingsCommand");function hideSkillSuggestions(){const e=get("skill-su\
ggestions");e&&e.classList.add("hidden"),skillSuggestionsVisible=!1,skillSelectedIndex=0}l(hideSkillSuggestions,
"hideSkillSuggestions");function showSkillSuggestions(e=""){const t=get("skill-suggestions"),n=get("\
skill-suggestions-list"),i=get("input-row");if(!t||!n||!i)return;if(!loadedSkills||loadedSkills.length===
0){hideSkillSuggestions();return}const a=e.toLowerCase(),o=loadedSkills.filter(u=>u.name.toLowerCase().
includes(a)||u.description&&u.description.toLowerCase().includes(a));if(o.length===0){hideSkillSuggestions();
return}skillSelectedIndex>=o.length&&(skillSelectedIndex=0),n.innerHTML="",o.forEach((u,m)=>{const g=document.
createElement("div");g.className=`px-3 py-2 flex items-center gap-3 cursor-pointer text-sm hover:bg-\
gray-700 ${m===skillSelectedIndex?"bg-gray-700":""}`,g.innerHTML=`
                    <i class="fas fa-wand-magic-sparkles w-4 text-blue-400"></i>
                    <div class="flex-1 min-w-0">
                        <div class="text-blue-300 truncate font-medium">${escapeHtml(u.name)}</div>
                        ${u.description?`<div class="text-[11px] text-gray-400 truncate">${escapeHtml(
u.description)}</div>`:""}
                    </div>
                `,g.onclick=()=>selectSkillSuggestion(u),g.onmouseenter=()=>{skillSelectedIndex=m,showSkillSuggestions(
e)},n.appendChild(g)});const r=i.getBoundingClientRect();positionFloatingSuggestionPopup(t,n,r,260,8),
skillSuggestionsVisible=!0}l(showSkillSuggestions,"showSkillSuggestions");function selectSkillSuggestion(e){
const t=get("prompt-input");if(!t)return;const n=t.value,i=n.lastIndexOf("@");i!==-1?t.value=n.substring(
0,i).trimEnd():t.value="",hideSkillSuggestions(),activateSkill(e),t.focus(),t.dispatchEvent(new Event(
"input",{bubbles:!0}))}l(selectSkillSuggestion,"selectSkillSuggestion");function browserFastModeIneligibility(e){
const t=String(get("model-select")?get("model-select").value:"").toLowerCase();if(!e||!e.trim())return"\
\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044";if(!t.startsWith(
"gemini-")||/(image|native-audio|tts|live)/.test(t))return"Gemini\u30C6\u30AD\u30B9\u30C8\u30E2\u30C7\u30EB\u5C02\u7528\u3067\u3059";
if(currentImageUrls.length)return"\u30B5\u30FC\u30D0\u30FC\u4FDD\u5B58\u6E08\u307F\u6DFB\u4ED8\u304C\u3042\u308B\u305F\u3081\u901A\u5E38\u30E2\u30FC\u30C9\u304C\u5FC5\u8981\u3067\u3059";
if(activeSkill)return"Skills\u5229\u7528\u6642\u306F\u901A\u5E38\u30E2\u30FC\u30C9\u304C\u5FC5\u8981\u3067\u3059";
if(currentQuote||editingMessageId)return"\u5F15\u7528\u30FB\u7DE8\u96C6\u6642\u306F\u901A\u5E38\u30E2\u30FC\u30C9\u304C\u5FC5\u8981\u3067\u3059";
if(codingModeEnabled)return"Coding Mode\u5229\u7528\u6642\u306F\u901A\u5E38\u30E2\u30FC\u30C9\u304C\u5FC5\u8981\u3067\u3059";
if(["enable-search","enable-url-context","enable-maps","enable-sys-prompt","enable-prompt-cache","en\
able-mcp"].some(r=>{const c=get(r);return!!(c&&c.checked)}))return"\u691C\u7D22\u30FBURL\u53C2\u7167\u30FB\u30B7\u30B9\u30C6\u30E0\u6A5F\u80FD\u5229\u7528\u6642\u306F\u901A\u5E38\u30E2\u30FC\u30C9\u304C\u5FC5\u8981\u3067\u3059";
const i=get("thread-custom-instruction");if(i&&String(i.value||"").trim())return"\u30C1\u30E3\u30C3\u30C8\u56FA\u6709\u6307\u793A\u5229\u7528\u6642\u306F\u901A\u5E38\u30E2\u30FC\u30C9\u304C\u5FC5\
\u8981\u3067\u3059";const a=Array.from(browserFastLocalFiles.values());return a.length>BROWSER_FAST_MAX_IMAGES?
"\u753B\u50CF\u306F4\u679A\u307E\u3067\u3067\u3059":a.reduce((r,c)=>r+Number(c.file&&c.file.size||0),
0)>BROWSER_FAST_MAX_BYTES?"\u753B\u50CF\u5408\u8A08\u306F12MB\u307E\u3067\u3067\u3059":a.some(r=>!r.
file||!String(r.file.type||"").startsWith("image/"))?"\u753B\u50CF\u4EE5\u5916\u306F\u5229\u7528\u3067\u304D\u307E\u305B\u3093":
""}l(browserFastModeIneligibility,"browserFastModeIneligibility");function fileToBase64Payload(e){return new Promise(
(t,n)=>{const i=new FileReader;i.onload=()=>{const a=String(i.result||""),o=a.indexOf(",");if(o<0)return n(
new Error("\u753B\u50CF\u306E\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F"));t(
a.slice(o+1))},i.onerror=()=>n(i.error||new Error("\u753B\u50CF\u306E\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F")),
i.readAsDataURL(e)})}l(fileToBase64Payload,"fileToBase64Payload");async function buildBrowserFastHistoryContents(e){
const t=[];let n=0;for(const i of Array.isArray(e)?e:[]){if(!i||!["user","model"].includes(i.role))continue;
const a=[];i.role==="model"&&Array.isArray(i.thought_signatures)&&i.thought_signatures.forEach(o=>{o&&
a.push({thoughtSignature:String(o)})}),i.text&&a.push({text:String(i.text)});for(const o of Array.isArray(
i.images)?i.images:[])try{const r=await fetch(buildFileUrl(o.path),{credentials:"same-origin",cache:"\
no-store"});if(!r.ok)throw new Error(`HTTP ${r.status}`);const c=await r.blob();a.push({inlineData:{
mimeType:o.mime_type||c.type||"application/octet-stream",data:await fileToBase64Payload(c)}})}catch{
n++}a.length&&t.push({role:i.role,parts:a})}return n&&showToast(`\u5C65\u6B74\u753B\u50CF${n}\u4EF6\u3092\u518D\u53D6\u5F97\u3067\u304D\
\u306A\u304B\u3063\u305F\u305F\u3081\u3001\u30C6\u30AD\u30B9\u30C8\u5C65\u6B74\u3060\u3051\u3067\u7D9A\u884C\u3057\u307E\u3059`,
"warning",!0),t}l(buildBrowserFastHistoryContents,"buildBrowserFastHistoryContents");async function uploadBrowserFastLocalFiles(e=browserFastLocalFiles,t=!1){
const n=Array.from(e.entries()),i=[];for(const[a,o]of n){if(!o||!o.file||!o.rowObj)throw new Error("\
\u30ED\u30FC\u30AB\u30EB\u753B\u50CF\u306E\u72B6\u614B\u304C\u5931\u308F\u308C\u307E\u3057\u305F");if(o.
rowObj.status&&(o.rowObj.status.textContent="\u56DE\u7B54\u5B8C\u4E86\u30FB\u30B5\u30FC\u30D0\u30FC\u4FDD\u5B58\u4E2D..."),
!await uploadFileWithProgress(o.file,o.rowObj))throw new Error(`${o.file.name||"\u753B\u50CF"}\u3092\u30B5\u30FC\u30D0\u30FC\u3078\
\u4FDD\u5B58\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F`);const c=o.rowObj.row.getAttribute("da\
ta-filename");c&&i.push(c),t?currentImageUrls=currentImageUrls.filter(d=>d!==c):browserFastLocalFiles.
delete(a)}return i}l(uploadBrowserFastLocalFiles,"uploadBrowserFastLocalFiles");function browserFastThinkingConfig(e){
const t=get("enable-thinking");if(!t||!t.checked)return null;const n=String(get("thinking-level")?get(
"thinking-level").value:"high").toLowerCase();if(e.includes("2.5")){const a=Number(get("thinking-bud\
get")?get("thinking-budget").value:4096);return{includeThoughts:!0,thinkingBudget:Number.isFinite(a)?
Math.max(0,Math.min(32768,Math.trunc(a))):4096}}let i=n.toUpperCase();return e.includes("3.6")&&!["M\
EDIUM","HIGH"].includes(i)&&(i="MEDIUM"),e.includes("3.5")&&!["MINIMAL","MEDIUM","HIGH"].includes(i)&&
(i="MINIMAL"),{includeThoughts:!0,thinkingLevel:i}}l(browserFastThinkingConfig,"browserFastThinkingC\
onfig");function browserFastPythonBoxHtml(e){return`<div class="code-wrapper python-box collapsed" d\
ata-py-id="${e}" data-collapsed="true" data-code-key="${e}"><div class="code-header"><span class="co\
de-lang"><i class="fas fa-terminal"></i> Python Execution</span><div class="code-actions"><button cl\
ass="code-toggle" aria-expanded="false" title="\u5C55\u958B" aria-label="\u5C55\u958B"><i class="fas fa-chevron-down"></\
i></button><button class="copy-btn" data-copy="code" data-code="" title="\u30B3\u30FC\u30C9\u3092\u30B3\u30D4\u30FC" aria-label="\u30B3\u30FC\u30C9\u3092\u30B3\u30D4\
\u30FC"><i class="fas fa-copy"></i></button><button class="copy-btn" data-copy="output" data-code="" titl\
e="\u51FA\u529B\u3092\u30B3\u30D4\u30FC" aria-label="\u51FA\u529B\u3092\u30B3\u30D4\u30FC"><i class="fas fa-align-left"></i></button></div></div><div class="cod\
e-body"><div class="python-section"><div class="python-label">Code</div><pre><code class="hljs langu\
age-python python-code"></code></pre></div><div class="python-section"><div class="python-label">Out\
put</div><pre><code class="hljs language-plaintext python-output"></code></pre></div></div></div>`}l(
browserFastPythonBoxHtml,"browserFastPythonBoxHtml");function updateBrowserFastPythonBox(e,t,n){if(e){
if(t==="code"){const i=n==null?"":String(n),a=e.querySelector(".python-code");a&&(a.textContent=i,a.
removeAttribute("data-highlighted"),queueHighlight(e,i));const o=e.querySelector('.copy-btn[data-cop\
y="code"]');o&&o.setAttribute("data-code",encodeURIComponent(i).replace(/'/g,"%27"))}else if(t==="ou\
tput"){const i=n==null?"":String(n),a=e.querySelector(".python-output");a&&(a.textContent=i);const o=e.
querySelector('.copy-btn[data-copy="output"]');o&&o.setAttribute("data-code",encodeURIComponent(i).replace(
/'/g,"%27"))}}}l(updateBrowserFastPythonBox,"updateBrowserFastPythonBox");function collectBrowserFastPromptOptions(){
const e=l((i,a)=>get(i)?!!get(i).checked:a,"checked"),t=l(i=>get(i)?get(i).value:null,"value"),n=browserFastPreviousOptions&&
browserFastPreviousOptions.checks&&Object.prototype.hasOwnProperty.call(browserFastPreviousOptions.checks,
"enable-skills")?!!browserFastPreviousOptions.checks["enable-skills"]:!0;return{canvas_mode:!!canvasModeEnabled,
enable_search:e("enable-search",!1),gemini_free_tier:e("enable-gemini-free-tier",!1),enable_url_context:e(
"enable-url-context",!1),enable_maps:e("enable-maps",!1),enable_python:e("enable-python",!1),enable_file_creation:e(
"enable-file-creation",!0),enable_mcp:typeof isMcpEnabledForSend=="function"?!!isMcpEnabledForSend():
!1,enable_skills:n,enable_thinking:e("enable-thinking",!1),thinking_level:t("thinking-level"),thinking_budget:t(
"thinking-budget"),reasoning_effort:t("reasoning-effort"),safety_setting:t("safety-setting"),enable_prompt_caching:e(
"enable-prompt-cache",!1),prompt_cache_ttl:typeof getSelectedPromptCacheTtl=="function"?getSelectedPromptCacheTtl():
"",math_steps:typeof window.collectMathStepsSendOption=="function"?window.collectMathStepsSendOption():
!1}}l(collectBrowserFastPromptOptions,"collectBrowserFastPromptOptions");async function sendBrowserFastMessage(e,t){
var me,ue,le;const n=String(get("model-select").value||"").trim(),i=await fetchBrowserFastBootstrap(
!1);if(!browserFastApiKey||browserFastApiKeyModel!==n)throw new Error("\u9078\u629E\u4E2D\u30E2\u30C7\u30EB\u306E\u4FDD\u5B58\u6E08\u307FGemini API\u30AD\u30FC\u3092\u53D6\u5F97\u3067\u304D\u307E\
\u305B\u3093\u3067\u3057\u305F");const a=Array.from(browserFastLocalFiles.values()),o=[];for(const ye of a)
o.push({inlineData:{mimeType:ye.file.type,data:await fileToBase64Payload(ye.file)}});o.push({text:e});
const r={},c=browserFastThinkingConfig(n.toLowerCase());c&&(r.thinkingConfig=c);const d={contents:[...await buildBrowserFastHistoryContents(
i.history),{role:"user",parts:o}],generationConfig:r},u=[];i.project_files_notice&&u.push(String(i.project_files_notice)),
i.project_instruction&&u.push(`[Project Instructions]:
${String(i.project_instruction)}`),i.math_steps_system_prompt&&u.push(String(i.math_steps_system_prompt)),
u.length&&(d.systemInstruction={parts:[{text:u.join(`

`)}]});const m=!!(get("enable-python")&&get("enable-python").checked),g=[];m&&g.push({codeExecution:{}});
const b=i.project_uuid&&i.project_file_tool_declaration?{name:i.project_file_tool_declaration.name,description:i.
project_file_tool_declaration.description,parameters:{type:"object",properties:i.project_file_tool_declaration.
parameters&&i.project_file_tool_declaration.parameters.properties||{},required:i.project_file_tool_declaration.
parameters&&i.project_file_tool_declaration.parameters.required||["name"]}}:null;b&&g.push({functionDeclarations:[
b]}),g.length&&(d.tools=g),typeof window.hideProjectViewForChat=="function"&&window.hideProjectViewForChat(),
e.trim()&&(promptHistory.length===0||promptHistory[0]!==e)&&(promptHistory.unshift(e),promptHistory.
length>100&&promptHistory.pop()),historyIndex=-1,tempPrompt="",playSendAnimation(),get("welcome-scre\
en").classList.add("hidden");const y=userAutoScroll&&isChatNearBottom();y||pauseChatAutoScroll();const v=collectImageUrlsForSend(),
k=Array.from(((me=get("file-preview-thumbs"))==null?void 0:me.querySelectorAll("img"))||[]).map(ye=>ye.
cloneNode(!0)),_=renderMessage(Date.now(),"user",e,JSON.stringify(collectImageUrlsForSend()),null,null,
null,!1,currentQuote,null,null,null,null,null,null,null,y);if(k.length&&!v.length){const ye=document.
createElement("div");ye.className="flex gap-2 flex-wrap",k.forEach(Te=>{Te.removeAttribute("onclick"),
ye.appendChild(Te)}),_.querySelector(".message-bubble").appendChild(ye)}const C=takePromptForSend(),
L=animatePromptToMessage(_,C,y),F=`browser-fast-${Date.now()}`;get("chat-container").insertAdjacentHTML(
"beforeend",`<div class="flex justify-start mb-4 ai-pending-row fade-in"><div id="${F}" class="messa\
ge-bubble ai-pending-bubble bg-gray-700 text-white p-4 rounded-2xl rounded-tl-none shadow-md relativ\
e">${buildPendingSkeletonHtml(n,"Gemini\u3078\u76F4\u63A5\u9001\u4FE1\u4E2D...")}</div></div>`);const B=get(
F),N=startPendingElapsed(B,t);activeStreamingBubbleId=F,setSendBtnToStopMode(),y&&resumeChatAutoScroll(),
abortController=new AbortController;let P="",I="",T=null;const A=new Set,O=[];let D=null,H=null,R="",
G="",V=!1;const W={},X=[];let ae=null,Q="";const se=l(ye=>{if(!B||!ye)return;const Te=B.querySelectorAll(
".search-box, .thought-container, .python-box, .image-analysis-box"),fe=Te.length?Te[Te.length-1]:null;
fe?fe.insertAdjacentHTML("afterend",ye):B.insertAdjacentHTML("afterbegin",ye)},"appendFastTimelineHt\
ml"),ce=window.ProgressSpinner?window.ProgressSpinner.startFlow("browserFast"):null;let ke=!1;try{let ye=!1;
const Te=b?8:1;for(let re=0;re<Te;re++){const ve=await fetch(`https://generativelanguage.googleapis.\
com/v1beta/models/${encodeURIComponent(n)}:streamGenerateContent?alt=sse`,manualSpinnerRequestOptions(
{method:"POST",headers:{"Content-Type":"application/json","x-goog-api-key":browserFastApiKey},body:JSON.
stringify(d),signal:abortController.signal}));if(!ve.ok){const qe=await ve.json().catch(()=>({}));throw new Error(
qe&&qe.error&&qe.error.message?qe.error.message:`Gemini API HTTP ${ve.status}`)}window.ConnectionMonitor&&
!ke&&(ke=!0,window.ConnectionMonitor.operationStarted()),ce&&ce.setPhase("waiting"),re===0&&(C.accept(
!1),(ue=window.ActivityLog)==null||ue.log("send.stream.start"));const Oe=ve.body.getReader(),Ge=new TextDecoder;
let ge="";const de=[],dt=[],Ye=l(qe=>{var Kt,qt;const rt=qe.split(/\r?\n/).filter(Ke=>Ke.startsWith(
"data:")).map(Ke=>Ke.slice(5).trim()).join("");if(!rt||rt==="[DONE]")return;const Qe=JSON.parse(rt);
if(Number.isInteger((Kt=Qe.usageMetadata)==null?void 0:Kt.promptTokenCount)){T=T||{};for(const Ke of[
"promptTokenCount","candidatesTokenCount","thoughtsTokenCount","cachedContentTokenCount"])Number.isInteger(
Qe.usageMetadata[Ke])&&Qe.usageMetadata[Ke]>=0&&(T[Ke]=Qe.usageMetadata[Ke])}for(const Ke of Qe.candidates||
[])for(const gt of((qt=Ke.groundingMetadata)==null?void 0:qt.webSearchQueries)||[])typeof gt=="strin\
g"&&gt.trim()&&A.add(gt);if(A.size&&(T=T||{},T.grounding_queries=A.size),Qe.error)throw new Error(Qe.
error.message||"Gemini API error");if((Array.isArray(Qe.candidates)?Qe.candidates:[]).forEach(Ke=>{(Ke&&
Ke.content&&Array.isArray(Ke.content.parts)?Ke.content.parts:[]).forEach(We=>{if(We&&typeof We.thoughtSignature==
"string"&&!O.includes(We.thoughtSignature)&&O.push(We.thoughtSignature),We&&We.functionCall&&We.functionCall.
name==="read_project_file"){de.push(We),dt.push(We.functionCall);return}if(We&&We.executableCode&&typeof We.
executableCode.code=="string"){const ut=We.executableCode.code;P+=`
\`\`\`python
${ut}
\`\`\`
`,ae=`browserFastPy_${Date.now()}_${Math.random().toString(36).slice(2,8)}`,Q=ut,W[ae]||(se(browserFastPythonBoxHtml(
ae)),W[ae]=B.querySelector(`[data-py-id="${ae}"]`),G="python"),updateBrowserFastPythonBox(W[ae],"cod\
e",ut);return}if(We&&We.codeExecutionResult&&typeof We.codeExecutionResult.output=="string"){const ut=We.
codeExecutionResult.output;P+=`
**Output:**
\`\`\`
${ut}
\`\`\`
`;const mt=ae||`browserFastPy_${Date.now()}_${Math.random().toString(36).slice(2,8)}`;X.push({code:Q||
"",output:ut}),W[mt]||(se(browserFastPythonBoxHtml(mt)),W[mt]=B.querySelector(`[data-py-id="${mt}"]`),
G="python"),updateBrowserFastPythonBox(W[mt],"output",ut);return}const St=typeof We.text=="string"?We.
text:"";if(St)if(We.thought===!0){if(I+=St,G!=="thought"||!H||!B.contains(H)){se('<div class="though\
t-container"><div class="thought-header" onclick="toggleThinking(this)"><i class="fas fa-brain text-\
purple-400"></i> Thinking Process</div><div class="thought-content"></div></div>');const ut=B.querySelectorAll(
".thought-content");H=ut.length?ut[ut.length-1]:null,R="",G="thought"}R+=St,H&&(H.textContent=R)}else
P+=St})}),!V&&(P||I)){beginPendingToStreamTransition(B);const Ke=B.querySelector(".content-area");Ke&&
Ke.remove(),V=!0}H&&R&&(H.textContent=R),P&&(D||(D=document.createElement("div"),D.className="conten\
t-area prose prose-invert text-sm break-words",B.appendChild(D)),renderAiMarkdownInto(D,P,{incrementalMath:!0,
streaming:!0,mathSteps:{jobId:null,streaming:!0,expected:!!(typeof window.collectMathStepsSendOption==
"function"&&window.collectMathStepsSendOption())}})),scrollToBottom()},"consumeEvent");for(;;){const{
done:qe,value:rt}=await Oe.read();if(!qe&&!ye&&(ye=!0,(le=window.ActivityLog)==null||le.log("send.st\
ream.first")),qe)break;window.ConnectionMonitor&&window.ConnectionMonitor.reportActivity(),ce&&ce.setPhase(
"receiving"),ge+=Ge.decode(rt,{stream:!0});const Qe=ge.split(/\r?\n\r?\n/);ge=Qe.pop()||"",Qe.forEach(
Ye)}if(ge+=Ge.decode(),ge.trim()&&Ye(ge),!dt.length||!i.project_uuid)break;d.contents.push({role:"mo\
del",parts:de});const ot=[],kt=String(window.CHAT_CONFIG&&window.CHAT_CONFIG.urls&&window.CHAT_CONFIG.
urls.readProjectFileApi||"/api/projects/0/files/read").replace("/projects/0/","/projects/"+encodeURIComponent(
String(i.project_uuid))+"/");for(const qe of dt){let rt="Error reading project file.";try{const Pt=await(await apiFetch(
kt,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({name:qe.args&&qe.
args.name||"",offset:qe.args&&qe.args.offset||0,limit:qe.args&&qe.args.limit||2e4}),signal:abortController.
signal})).json().catch(()=>({}));rt=Pt.content||Pt.error||rt}catch(Qe){rt=`Error reading project fil\
e: ${Qe&&Qe.message?Qe.message:Qe}`}ot.push({functionResponse:{name:"read_project_file",response:{response:rt}}})}
d.contents.push({role:"user",parts:ot})}if(!P.trim())throw new Error("Gemini\u304B\u3089\u56DE\u7B54\u672C\u6587\u304C\u8FD4\u3055\u308C\u307E\u305B\u3093\u3067\u3057\u305F");
D&&renderAiMarkdownInto(D,P,{incrementalMath:!0,streaming:!1,mathSteps:{jobId:null,streaming:!1}}),H&&
H.classList.add("collapsed"),X.length&&(P+=X.map(re=>`
\`\`\`pyexec
${JSON.stringify(re)}
\`\`\`
`).join(""));let fe=[];a.length&&(ce&&ce.setPhase("saving"),showToast("\u56DE\u7B54\u304C\u5B8C\u4E86\u3057\u307E\u3057\u305F\u3002\u753B\u50CF\u3068\u5C65\u6B74\u3092\u30B5\u30FC\u30D0\u30FC\u3078\u4FDD\u5B58\u3057\u3066\u3044\u307E\u3059\u3002",
"info",!1),fe=await uploadBrowserFastLocalFiles(C.files,!0)),ce&&ce.setPhase("saving");const He=[...v,
...fe],Be=await fetchChatStreamWithUnavailableRetry("/api/browser_fast_mode/save",manualSpinnerRequestOptions(
{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({client_request_id:createClientRequestId(),
message:e,assistant_content:P,pricing_usage:T,thought_content:I,model:n,image_urls:He,prompt_options:collectBrowserFastPromptOptions(),
temporary_chat:temporaryChatEnabled,thread_id:currentThreadId||null,project_id:!currentThreadId&&typeof window.
getActiveProjectId=="function"?window.getActiveProjectId():null,parent_id:i.parent_id||null,thought_signatures:O,
turnstile_token:botTurnstileTokenForRequest()}),signal:abortController.signal}),B),Ie=await Be.json().
catch(()=>({}));if(!Be.ok||!Ie.thread_id)throw new Error(Ie.error||"DB\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
if(Ie.assistant_message_id!==void 0&&Ie.assistant_message_id!==null&&typeof window.bindMathStepsMessageId==
"function"){const re=B?B.querySelector(".math-steps"):null;re&&await window.bindMathStepsMessageId(re,
Ie.assistant_message_id)}const Ve=!currentThreadId;currentThreadId=String(Ie.thread_id),currentParentId=
Ie.assistant_message_id||null,currentLeafId=Ie.assistant_message_id||null,browserFastBootstrap=null,
await loadMessages(currentThreadId,{preserveDraft:!0,silent:!0,skipHistory:!Ve}),applyBrowserFastModeRestrictions(),
loadThreads(!1),showToast("\u9AD8\u901F\u30E2\u30FC\u30C9\u306E\u56DE\u7B54\u3092\u5C65\u6B74\u3078\u4FDD\u5B58\u3057\u307E\u3057\u305F",
"success",!1)}catch(ye){if(L(),C.restore(),ye.name!=="AbortError"){showToast(`\u9AD8\u901F\u30E2\u30FC\u30C9: ${ye.
message}`,"error",!0),get("prompt-input").value||(get("prompt-input").value=e);const Te=ye.message||
"\u30A8\u30E9\u30FC";B&&B.insertAdjacentHTML("beforeend",buildChatErrorBubbleHtml(Te));try{let fe=P||
"";X.length&&(fe+=X.map(re=>`
\`\`\`pyexec
${JSON.stringify(re)}
\`\`\`
`).join(""));const He=buildChatErrorMarkdown(Te,fe),Be=a.length?[]:v,Ie=await fetchChatStreamWithUnavailableRetry(
"/api/browser_fast_mode/save",manualSpinnerRequestOptions({method:"POST",headers:{"Content-Type":"ap\
plication/json"},body:JSON.stringify({client_request_id:createClientRequestId(),message:e,assistant_content:He,
pricing_usage:T,thought_content:I||"",model:n,image_urls:Be,prompt_options:collectBrowserFastPromptOptions(),
temporary_chat:temporaryChatEnabled,thread_id:currentThreadId||null,parent_id:i&&i.parent_id?i.parent_id:
null,thought_signatures:O,turnstile_token:botTurnstileTokenForRequest()}),signal:abortController&&!abortController.
signal.aborted?abortController.signal:void 0}),B),Ve=await Ie.json().catch(()=>({}));if(Ie.ok&&Ve.thread_id){
const re=!currentThreadId;currentThreadId=String(Ve.thread_id),currentParentId=Ve.assistant_message_id||
null,currentLeafId=Ve.assistant_message_id||null,browserFastBootstrap=null,await loadMessages(currentThreadId,
{preserveDraft:!0,silent:!0,skipHistory:!re}),applyBrowserFastModeRestrictions(),loadThreads(!1)}}catch(fe){
sendClientDebugLog("error",`Browser fast error persist failed: ${fe&&fe.message?fe.message:fe}`)}}}finally{
C.releaseFiles(),N&&N(),ke&&window.ConnectionMonitor&&window.ConnectionMonitor.operationEnded(),ce&&
ce(),setSendBtnToSendMode(),activeStreamingBubbleId===F&&(activeStreamingBubbleId=null),abortController=
null,updateFilePreview()}}l(sendBrowserFastMessage,"sendBrowserFastMessage");async function sendMessage(){
return window.ActivityLog?window.ActivityLog.operation("send",()=>sendMessageLogged()):sendMessageLogged()}
l(sendMessage,"sendMessage");async function sendMessageLogged(e={}){var Rt,Ut,an,Jt,Mt;const t=performance.
now();if(vibrateHelper(50),abortController){showToast("\u56DE\u7B54\u751F\u6210\u4E2D\u3067\u3059\u3002\u5B8C\u4E86\u307E\u3067\u304A\u5F85\u3061\u3044\u305F\u3060\u304F\u304B\u3001\u505C\u6B62\u3057\u3066\u304F\u3060\u3055\u3044\u3002",
"warning",!0);return}if(uploadProgressState.active>0){showToast("\u30D5\u30A1\u30A4\u30EB\u306E\u9001\u4FE1\u30FB\u51E6\u7406\u4E2D\u3067\u3059\u3002\u3057\u3070\u3089\u304F\u304A\u5F85\u3061\u304F\u3060\u3055\u3044\u3002",
"warning",!0);return}if(window.setPromptExpanded&&window.setPromptExpanded(!1),isWaifu2xModel()){await sendWaifu2xLocalMessage(
t);return}if(isRealEsrganModel()){await sendRealEsrganLocalMessage(t);return}if(isLyriaRealtimeModel()){
const ie=get("prompt-input")?get("prompt-input").value:"";get("prompt-input")&&(get("prompt-input").
value="",get("prompt-input").style.height="auto"),window.sendLyriaRealtimePrompt&&window.sendLyriaRealtimePrompt(
ie);return}if(isStsModel()){const ie=get("prompt-input")?get("prompt-input").value.trim():"";if(!supportsLiveTextInput()){
showToast("\u3053\u306E\u30E2\u30C7\u30EB\u306F\u97F3\u58F0\u5165\u529B\u5C02\u7528\u3067\u3059\u3002\u30DE\u30A4\u30AF\u30DC\u30BF\u30F3\u304B\u3089\u9332\u97F3\u3092\u958B\u59CB\u3057\u3066\u304F\u3060\u3055\u3044\u3002",
"warning",!0);return}if(!ie)return;get("prompt-input")&&(get("prompt-input").value="",get("prompt-in\
put").style.height="auto"),typeof rtVoiceSession!="undefined"&&await rtVoiceSession.sendTextOrStart(
ie);return}if(isBotDetectionActive()&&registerSendButtonSpam()>=8&&!await runSendSpamVerification()){
showToast("\u9001\u4FE1\u64CD\u4F5C\u304C\u901F\u3059\u304E\u308B\u305F\u3081\u3001\u78BA\u8A8D\u5F8C\u306B\u518D\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044\u3002",
"warning",!0);return}let n=null;if(isBotDetectionActive()){if(n=await getTurnstileToken(),!n&&!botDetectionVerified){
try{await runBotDetectionGate()}catch{}n=await getTurnstileToken()}if(!n&&!botDetectionVerified){showToast(
"\u5B89\u5168\u6027\u306E\u78BA\u8A8D\u3092\u5B8C\u4E86\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\u3002\u3057\u3070\u3089\u304F\u5F85\u3063\u3066\u304B\u3089\u518D\u9001\u4FE1\u3057\u3066\u304F\u3060\u3055\u3044\u3002",
"error",!0),botTelemetry.send(!0);return}n&&await verifyTurnstileOnServer(n)}const i=isIdeogramBackgroundRemoval(),
a=ideogramPromptForSend(get("prompt-input").value);if(pendingSlashCommand&&!i){const ie=pendingSlashCommand,
Me=a.trim(),Fe=get("model-select")?get("model-select").value:null;if(ie==="settings"){if(!Me){showToast(
"\u8A2D\u5B9A\u5909\u66F4\u306E\u6307\u793A\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044\uFF08\u4F8B: \u30C7\u30D5\u30A9\u30EB\u30C8\u30E2\u30C7\u30EB\u3092gemini-2.5-flash\u306B\uFF09",
"info"),get("prompt-input").focus();return}if(!Fe){showToast("\u30E2\u30C7\u30EB\u3092\u9078\u629E\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}get("prompt-input").value="",get("prompt-input").style.height="auto",await runAiSettingsCommand(
Me,Fe)}else executeMinimalSlashCommand(ie,Me)?(get("prompt-input").value="",get("prompt-input").style.
height="auto",hidePendingSlashCommandIndicator()):get("prompt-input").focus();return}const o=a.trim().
match(/^\/([a-z][\w-]*)(?:\s+(.*))?$/i);if(o&&minimalPromptMode&&MINIMAL_SLASH_COMMANDS.some(ie=>ie.
id===o[1].toLowerCase())){executeMinimalSlashCommand(o[1].toLowerCase(),o[2]||"")&&(hideSlashCommandSuggestions(),
get("prompt-input").value="",get("prompt-input").style.height="auto");return}const r=!!(get("enable-\
batch-mode")&&get("enable-batch-mode").checked);if(r&&codingModeEnabled){showToast("Batch API\u3067\u306FCodin\
g Mode\u3092\u5229\u7528\u3067\u304D\u307E\u305B\u3093\u3002Batch\u3092\u89E3\u9664\u3059\u308B\u304BCoding\u3092\u89E3\u9664\u3057\u3066\u304F\u3060\u3055\u3044\u3002",
"warning",!0);return}if(browserFastModeEnabled)if(r)setBrowserFastModeEnabled(!1);else{const ie=browserFastModeIneligibility(
a);if(!ie){try{await sendBrowserFastMessage(a,t)}catch(Me){showToast(`\u9AD8\u901F\u30E2\u30FC\u30C9: ${Me.
message||"\u958B\u59CB\u6E96\u5099\u306B\u5931\u6557\u3057\u307E\u3057\u305F"}`,"error",!0)}return}if(showToast(
`\u9AD8\u901F\u30E2\u30FC\u30C9\u6761\u4EF6\u5916: ${ie}\u3002\u901A\u5E38\u30E2\u30FC\u30C9\u3078\u5207\u308A\u66FF\u3048\u307E\u3059\u3002`,
"warning",!0),browserFastLocalFiles.size)try{await uploadBrowserFastLocalFiles()}catch(Me){showToast(
Me.message||"\u901A\u5E38\u30E2\u30FC\u30C9\u7528\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0);return}return setBrowserFastModeEnabled(!1),sendMessage()}a.trim()&&(promptHistory.length===
0||promptHistory[0]!==a)&&(promptHistory.unshift(a),promptHistory.length>100&&promptHistory.pop()),historyIndex=
-1,tempPrompt="";const c=collectAttachmentItemsForSend(),d=c.map(ie=>ie.path),u=c.filter(ie=>normalizeAttachmentSource(
ie.source)==="upload").map(ie=>ie.path),m=getModelMediaSupport(get("model-select").value),g=d.some(ie=>isAudioPath(
ie)),b=d.some(ie=>isVideoPath(ie)),y=(get("model-select").value||"").toLowerCase(),v=get("enable-pyt\
hon"),k=!!(v&&v.checked);if(g&&!m.audio||b&&!m.video){showToast("\u3053\u306E\u30E2\u30C7\u30EB\u306F\u97F3\u58F0/\u52D5\u753B\u5165\u529B\u306B\u5BFE\u5FDC\u3057\u3066\u3044\u307E\u305B\u3093",
"error",!0),purgeUnsupportedAttachments(!0);return}if(!a.trim()&&d.length===0)return;if(isMistralOcrModel(
y)){const ie=/https?:\/\/\S+/i.test(a);if(d.filter(Fe=>isAudioPath(Fe)||isVideoPath(Fe)).length){showToast(
"Mistral OCR \u306F\u97F3\u58F0\u30FB\u52D5\u753B\u306B\u5BFE\u5FDC\u3057\u3066\u3044\u307E\u305B\u3093\u3002PDF / \u753B\u50CF / DOCX / PPTX \u3092\u6DFB\u4ED8\u3057\u3066\u304F\u3060\u3055\u3044\u3002",
"error",!0);return}if(!d.length&&!ie){showToast("Mistral OCR \u306F\u6587\u66F8\u5C02\u7528\u3067\u3059\u3002PDF\u30FB\u753B\u50CF\u30FBDOCX\u30FBPPTX \u3092\u6DFB\u4ED8\u3059\u308B\u304B\u3001\u516C\u958BURL\u3092\u5165\
\u529B\u3057\u3066\u304F\u3060\u3055\u3044\u3002","error",!0);return}}const _=a.trim();if(/^\/settings(?:\s|$)/i.
test(_)&&isMistralOcrModel()){showToast("Mistral OCR \u306F\u8A2D\u5B9A\u5909\u66F4\u30B3\u30DE\u30F3\u30C9\u306B\u4F7F\u3048\u307E\u305B\u3093\u3002\u30C1\u30E3\u30C3\u30C8\u30E2\u30C7\u30EB\u3092\u9078\u3093\u3067\u304F\u3060\u3055\u3044\u3002",
"error",!0);return}if(/^\/settings(?:\s|$)/i.test(_)){const ie=_.replace(/^\/settings\s*/i,"").trim();
if(!ie){showToast("\u4F7F\u3044\u65B9: /settings \u30C7\u30D5\u30A9\u30EB\u30C8\u30E2\u30C7\u30EB\u3092 gemini-2.5-flash \u306B\u5909\u66F4\u3057\u3066 thinking \u3092\u30AA\u30F3\u306B",
"info");const Fe=get("prompt-input");Fe.value="/settings ";const Ne=extractSlashCommandToken(Fe.value);
lastSlashFilter=Ne,showSlashCommandSuggestions(Ne),Fe.focus();return}const Me=get("model-select")?get(
"model-select").value:null;if(!Me){showToast("\u30E2\u30C7\u30EB\u304C\u9078\u629E\u3055\u308C\u3066\u3044\u307E\u305B\u3093",
"error",!0);return}get("prompt-input").value="",get("prompt-input").style.height="auto",await runAiSettingsCommand(
ie,Me);return}if(isGeminiLocalPythonMode(y,g,b,k)&&!await confirmGeminiLocalPythonSwitch())return;let C=null,
L=[];if(codingModeEnabled){const ie=collectCodingCandidates(a),Me=ie.filter(lt=>lt.prompt_source),Fe=ie.
filter(lt=>!lt.prompt_source),Ne=Me.reduce((lt,Tt)=>lt+String(Tt.code||"").length,0);if(Ne>3e5){showToast(
"\u5165\u529B\u5185\u306E\u7DE8\u96C6\u5019\u88DC\u30B3\u30FC\u30C9\u5408\u8A08\u304C\u5927\u304D\u3059\u304E\u307E\u3059\uFF08\u4E0A\u9650300,000\u6587\u5B57\uFF09",
"error",!0);return}let bt=3e5-Ne;const vt=[];for(let lt=Fe.length-1;lt>=0;lt--){const Tt=String(Fe[lt].
code||"").length;Tt>bt||(vt.unshift(Fe[lt]),bt-=Tt)}L=codingTargetSelection?vt.slice(-1):[...Me,...vt];
const Ct=Me.length?Me[Me.length-1]:null;if(C=codingTargetSelection?L[0]:Ct||L[L.length-1]||null,codingModeEffective=
!!(C&&String(C.code||"").trim()),codingModeEffective&&C.code.length>3e5){showToast("\u7DE8\u96C6\u5BFE\u8C61\u30B3\u30FC\u30C9\u304C\u5927\u304D\u3059\u304E\u307E\u3059\uFF08\u4E0A\
\u9650300,000\u6587\u5B57\uFF09","error",!0);return}if(codingModeEffective){const lt=String(((Rt=get(
"model-select"))==null?void 0:Rt.value)||"").toLowerCase();if(/(image|video|tts|audio|native-audio)/.
test(lt)){showToast("Coding Mode\u3067\u306F\u30C6\u30AD\u30B9\u30C8\u751F\u6210\u30E2\u30C7\u30EB\u3092\u9078\u629E\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}}}const F=codingModeEnabled&&codingModeEffective;sendClientDebugLog("info",`Promp\
t send start: model=${get("model-select").value} thread=${currentThreadId||"-"} text_len=${a.length}\
 attachments=${d.length} search=${get("enable-search").checked}`);const B=a,N=hasMarkerHint()?MARKER_HINT_TEXT:
null,P=isIdeogramObjectRemoval(),I=isNanoBanana3MaskEnabled();if((isGptImageModel()||I)&&currentMaskImage&&
d.length===0){showToast("Mask \u306F\u753B\u50CF\u5165\u529B\u304C\u5FC5\u8981\u3067\u3059","error",
!0);return}if(P&&!currentMaskImage){showToast("Object Remover \u306B\u306F\u30DE\u30B9\u30AF\u753B\u50CF\u304C\u5FC5\u8981\u3067\u3059",
"error",!0);return}const T=userAutoScroll&&isChatNearBottom();T||pauseChatAutoScroll();const A=editingMessageId,
O=promptSettingsBeforeEdit;promptSettingsBeforeEdit=null;const D=currentParentId,H=A!=null;A&&(editingMessageId=
null,setEditUi(!1)),playSendAnimation(),get("welcome-screen").classList.add("hidden");const R=[],G=l(
ie=>{if(ie==null)return;let Me=document.getElementById(`msg-${ie}`);for(;Me;)Me.classList&&Me.classList.
contains("message-group")&&(R.push({node:Me,prevDisplay:Me.style.display}),Me.style.display="none"),
Me=Me.nextElementSibling},"hideRenderedBranchFrom"),V=l(()=>{R.forEach(({node:ie,prevDisplay:Me})=>{
ie&&(ie.style.display=Me||"")}),R.length=0},"restoreHiddenBranch");A&&G(A);const W=Date.now(),X=isGptImageModel()||
P||I?currentMaskImage:null,ae=typeof window.collectMathStepsCurrentStepContext=="function"?window.collectMathStepsCurrentStepContext():
null,Q=ae?{attached_step:{message_id:ae.message_id,step_index:ae.step_index,total_steps:ae.total_steps,
title:ae.title||""}}:null,se=renderMessage(W,"user",B,JSON.stringify(d),null,null,null,!1,currentQuote,
null,null,null,null,null,null,null,T,D,activeSkill?activeSkill.name:null,null,X,null,Q);let ce=!1;const ke=/(https?:\/\/)?(x\.com|twitter\.com)\//i,
me=!i&&(ke.test(B||"")||ke.test(currentQuote||"")),ue="grok-4-fast-reasoning",le=l(()=>{get("enable-\
search").checked=!0,get("model-select").value!==ue&&selectModelById(ue)},"applyXLinkAuto");if(me&&!isMistralOcrModel()&&
!get("enable-search").checked)if(autoSearchOnLinks)le();else{const ie=get("auto-search-banner"),Me=get(
"auto-search-on-btn"),Fe=get("auto-search-off-btn"),Ne=get("auto-search-remember");ie&&Me&&Fe&&(Ne&&
(Ne.checked=!1),await new Promise(bt=>{ie.classList.remove("hidden");const vt=l(Ct=>{ie.classList.add(
"hidden"),Me.onclick=null,Fe.onclick=null,bt(Ct)},"cleanup");Me.onclick=()=>vt("enable"),Fe.onclick=
()=>vt("disable")}).then(async bt=>{bt==="enable"?(le(),Ne&&Ne.checked&&(autoSearchOnLinks=!0,await apiFetch(
CHAT_CONFIG.urls.handleSettings,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.
stringify({auto_search_on_links:!0})}))):ce=!0}))}const ye=String(get("reasoning-effort").value||"").
toLowerCase(),Te=String(get("model-select").value||"").toLowerCase().includes("deepseek")&&ye==="non\
e",fe={client_request_id:createClientRequestId(),client_platform:"Web",deepseek_language:(document.documentElement.
lang||navigator.language||"").toLowerCase().startsWith("ja")?"\u65E5\u672C\u8A9E":(document.documentElement.
lang||navigator.language||"").toLowerCase().startsWith("zh")?"\u4E2D\u6587":"English",thread_id:currentThreadId,
message:B,model:get("model-select").value,image_urls:d,image_items:c,uploaded_image_urls:u,temporary_chat:temporaryChatEnabled,
enable_search:get("enable-search").checked,gemini_free_tier:!!(get("enable-gemini-free-tier")&&get("\
enable-gemini-free-tier").checked),gemini_flex:!!(get("enable-gemini-flex")&&get("enable-gemini-flex").
checked),enable_url_context:get("enable-url-context")?get("enable-url-context").checked:!1,enable_maps:get(
"enable-maps")?get("enable-maps").checked:!1,enable_python:get("enable-python").checked,enable_mcp:isMcpEnabledForSend(),
enable_skills:get("enable-skills")?get("enable-skills").checked:!0,enable_file_creation:get("enable-\
file-creation")?get("enable-file-creation").checked:!0,enable_thinking:Te?!1:get("enable-thinking").
checked,thinking_level:get("thinking-level").value,thinking_budget:get("thinking-budget")?get("think\
ing-budget").value:null,reasoning_effort:get("reasoning-effort").value,enable_system_prompt:get("ena\
ble-sys-prompt").checked,enable_prompt_caching:get("enable-prompt-cache")?get("enable-prompt-cache").
checked:!1,prompt_cache_ttl:typeof getSelectedPromptCacheTtl=="function"?getSelectedPromptCacheTtl():
"",marker_system_prompt:N,safety_setting:get("safety-setting").value,tts_voice:isTtsModel()&&get("tt\
s-voice")?get("tts-voice").value:null,tts_voice_custom:isTtsModel()&&get("tts-voice-custom")?get("tt\
s-voice-custom").value:null,tts_language:isTtsModel()&&get("tts-language")?get("tts-language").value:
null,tts_style:isTtsModel()&&get("tts-style")&&get("tts-style-wrap")&&!get("tts-style-wrap").classList.
contains("hidden")?get("tts-style").value:null,tts_speed:isTtsModel()&&get("tts-speed")?get("tts-spe\
ed").value:null,image_size:isGptImageModel()&&get("gpt-image-size")?get("gpt-image-size").value:null,
image_quality:isGptImageModel()&&get("gpt-image-quality")?get("gpt-image-quality").value:null,image_complexity:isGptImageModel()&&
get("gpt-image-complexity")?get("gpt-image-complexity").value:null,image_format:isGptImageModel()&&get(
"gpt-image-format")?get("gpt-image-format").value:null,image_compression:isGptImageModel()&&get("gpt\
-image-compression")?get("gpt-image-compression").value:null,image_frame_count:isGptImageModel()&&get(
"gpt-image-frame-count")?get("gpt-image-frame-count").value:null,image_frame_duration_ms:isGptImageModel()&&
get("gpt-image-frame-duration")?get("gpt-image-frame-duration").value:null,image_mask:X,gemini_image_aspect:isGeminiImageModel()&&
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
quote_message_id:currentQuote?currentQuoteMessageId:null,parent_id:D,parent_id_explicit:H,disable_auto_search:ce,
image_vision_model:currentVisionModel||null,coding_mode:F,coding_target:F?{id:C.candidate_id,code:C.
prompt_source?null:C.code,language:C.language||"text",key:C.key||null,message_id:C.message_id||null,
source:C.prompt_source?"prompt":"history",explicit:C.explicit===!0}:null,coding_candidates:F?L.map(ie=>({
id:ie.candidate_id,source:ie.prompt_source?"prompt":"history",prompt_index:ie.prompt_source?ie.prompt_index:
null,code:ie.prompt_source?null:ie.code,language:ie.language||"text",explicit:ie.explicit===!0})):[],
batch_mode:r,canvas_mode:!!canvasModeEnabled,math_steps:typeof window.collectMathStepsSendOption=="f\
unction"?window.collectMathStepsSendOption():!1,math_steps_current_step:ae,project_id:!currentThreadId&&
typeof window.getActiveProjectId=="function"?window.getActiveProjectId():null};typeof window.hideProjectViewForChat==
"function"&&window.hideProjectViewForChat(),n&&(fe.turnstile_token=n);const He=get("thread-custom-in\
struction");He&&(fe.thread_custom_instruction=He.value||""),activeSkill?(fe.system_prompt=activeSkill.
instruction,fe.enable_system_prompt=!0,fe.skill_uuid=activeSkill.uuid):fe.skill_uuid=null;const Be=takePromptForSend(
e.animate!==!1),Ie=animatePromptToMessage(se,Be,T&&e.animate!==!1);setSendBtnToStopMode();const Ve="\
ai-"+Date.now(),re=String(fe.model||"").toLowerCase(),ve=!!fe.enable_thinking||!!ye&&ye!=="none",Oe=re.
includes("gemini")||re.includes("o1")||re.includes("o3")||re.includes("gpt-5")||re.includes("reasoni\
ng")&&!re.includes("non-reasoning"),Ge=ve&&Oe;let ge=buildPendingSkeletonHtml(fe.model,"API\u306B\u9001\u4FE1\u4E2D...");
get("chat-container").insertAdjacentHTML("beforeend",`<div class="flex justify-start mb-4 ai-pending\
-row fade-in"><div id="${Ve}" class="message-bubble ai-pending-bubble bg-gray-700 text-white p-4 rou\
nded-2xl rounded-tl-none shadow-md relative">${ge}</div></div>`),T&&resumeChatAutoScroll();const de=get(
Ve),dt=r?null:startPendingElapsed(de,t);activeStreamingBubbleId=Ve,canvasModeEnabled&&resetCanvasPreviewPanel();
let Ye=null;const ot=l(ie=>{if(!de||!ie)return;const Me=de.querySelectorAll(".search-box, .thought-c\
ontainer, .python-box, .image-analysis-box"),Fe=Me.length?Me[Me.length-1]:null;Fe?Fe.insertAdjacentHTML(
"afterend",ie):de.insertAdjacentHTML("afterbegin",ie)},"appendLiveTimelineHtml"),kt=l(ie=>!Ge||!de?null:
((!Ye||!de.contains(Ye))&&(Ye=de.querySelector(".thought-content")),Ye||(de.insertAdjacentHTML("afte\
rbegin",'<div class="thought-container"><div class="thought-header thinking-shimmer" onclick="toggle\
Thinking(this)"><i class="fas fa-brain text-purple-400"></i> Thinking Process</div><div class="thoug\
ht-content collapsed" data-placeholder="1"></div></div>'),Ye=de.querySelector(".thought-content")),Ye&&
(Ye.setAttribute("data-placeholder","1"),Ye.textContent=ie||"\u63A8\u8AD6\u30D7\u30ED\u30BB\u30B9\u3092\u6E96\u5099\u4E2D..."),
Ye),"ensureThoughtPlaceholder");Ge&&kt("\u63A8\u8AD6\u30D7\u30ED\u30BB\u30B9\u3092\u6E96\u5099\u4E2D..."),
abortController=new AbortController;const qe=currentThreadId,rt=nowPerfMs(),Qe=Date.now();let Pt=!1,
Kt=!1,qt=!1,Ke=null,gt=null,We=null,St=currentThreadId!=null&&currentThreadId!==""?String(currentThreadId):
null;const ut=l((ie,Me)=>{if(!Me||ie==="status"&&Pt||ie==="thought"&&Kt||ie==="content"&&qt)return;const Fe=Math.
max(0,nowPerfMs()-rt);ie==="status"?Ke=Fe:ie==="thought"?gt=Fe:ie==="content"&&(We=Fe),reportFirstTokenLatency(
{latency_seconds:Fe/1e3,latency_ms:Fe,thread_id:St||currentThreadId,job_id:currentJobId,model:fe.model,
first_event_type:ie,client_sent_at_ms:Qe}),ie==="status"?Pt=!0:ie==="thought"?Kt=!0:ie==="content"&&
(qt=!0)},"maybeReportFirstEventLatency"),mt=window.ProgressSpinner?window.ProgressSpinner.startFlow(
"chat"):null;let It=!1,sn=!1,jt=null,Ot=null,Nt=!1;try{fe.thread_id&&activeSkill&&(threadSkillMap[fe.
thread_id]=activeSkill,pendingSkillForNewThread=null);const ie=await fetchChatStreamWithUnavailableRetry(
CHAT_CONFIG.urls.chatStream,manualSpinnerRequestOptions({method:"POST",headers:{"Content-Type":"appl\
ication/json"},body:JSON.stringify(fe),signal:abortController.signal}),de);if(sendClientDebugLog("in\
fo",`Prompt stream response status: ${ie.status}`),!ie.ok){const Ue=await ie.json().catch(()=>({})),
ze=new Error(Ue.error||`HTTP ${ie.status}`);throw ze.serverCode=Ue.code||null,ze.serverModel=Ue.model||
fe.model,ze.acceptedJobId=Ue.job_id||null,ze.acceptedThreadId=Ue.thread_id||null,ze}It=!0,window.ConnectionMonitor&&
(Nt=!0,window.ConnectionMonitor.operationStarted()),mt&&mt.setPhase("waiting"),Be.accept(),codingModeEnabled&&
syncCodingModeUi(!0,{persist:!1});const Me=l(()=>{if(!de)return;const Ue=de.querySelector(".content-\
area");if(Ue&&Ue.getAttribute("data-api-accepted")!=="1"&&(Ue.setAttribute("data-api-accepted","1"),
!updatePendingSkeletonStatus(de,"\u63A5\u7D9A\u3057\u307E\u3057\u305F\u3002\u5FDC\u7B54\u3092\u5F85\u3063\u3066\u3044\u307E\u3059...",
"\u5FDC\u7B54\u958B\u59CB\u307E\u3067\u306E\u72B6\u6CC1\u3092\u8868\u793A\u3057\u3066\u3044\u307E\u3059"))){
Ue.outerHTML=buildPendingSkeletonHtml(fe.model,"\u63A5\u7D9A\u3057\u307E\u3057\u305F\u3002\u5FDC\u7B54\u3092\u5F85\u3063\u3066\u3044\u307E\u3059...");
const ze=de.querySelector(".content-area");ze&&ze.setAttribute("data-api-accepted","1"),updatePendingSkeletonStatus(
de,"\u63A5\u7D9A\u3057\u307E\u3057\u305F\u3002\u5FDC\u7B54\u3092\u5F85\u3063\u3066\u3044\u307E\u3059...",
"\u5FDC\u7B54\u958B\u59CB\u307E\u3067\u306E\u72B6\u6CC1\u3092\u8868\u793A\u3057\u3066\u3044\u307E\u3059")}},
"markApiAccepted");Me(),(Ut=window.ActivityLog)==null||Ut.log("send.stream.start");let Fe=!1;const Ne=ie.
body.getReader(),bt=new TextDecoder;let vt="",Ct="",lt="",Tt=!0,ht=null,et=null,Gt=null,pn=!1,Bt="";
const Ft={};let on=0,Xt=!1;for(;!Xt;){const{done:Ue,value:ze}=await Ne.read();if(!Ue&&!Fe&&(Fe=!0,(an=
window.ActivityLog)==null||an.log("send.stream.first")),Ue&&((Jt=window.ActivityLog)==null||Jt.log("\
send.stream.done")),Ue)break;window.ConnectionMonitor&&window.ConnectionMonitor.reportActivity(),mt&&
mt.setPhase("receiving"),vt+=bt.decode(ze,{stream:!0});let yt=vt.split(`
`);vt=yt.pop();let Dt=!1,mn=!1;for(let Se of yt)if(Se.trim())try{const he=JSON.parse(Se);if(he.type===
"thread_id"){Me();const Ce=he.content!==null&&he.content!==void 0?String(he.content):he.content;if(Ce){
if(St=Ce,currentThreadId!==Ce){currentThreadId=Ce;const De="/c/"+Ce;(location.pathname==="/"||location.
pathname.startsWith("/c/"))&&location.pathname!==De&&history.pushState({},"",De)}activeSkill&&(threadSkillMap[Ce]=
activeSkill,pendingSkillForNewThread=null),ensureTemporaryChatHeartbeat(!0)}continue}if(he.type==="j\
ob_id"){Me(),currentJobId=he.content,de&&de.setAttribute("data-job-id",String(currentJobId||"")),r&&
showToast("Batch\u767B\u9332","info");continue}if(he.type==="search_status"){Gt=updateSearchBox(de,Gt,
he.content);continue}if(he.type==="mcp"){handleMcpStreamEvent(de,he.content||{});continue}if(he.type===
"mcp_decision_request"){openMcpDecisionModal(he.content||{});continue}if(he.type==="status"){Me();const Ce=he.
content===null||he.content===void 0?"":String(he.content);if(ut("status",!!Ce),Tt&&de){const De=Ce||
"\u30E2\u30C7\u30EB\u51E6\u7406\u4E2D...";if(!updatePendingSkeletonStatus(de,De,"\u5FDC\u7B54\u958B\u59CB\u307E\u3067\u306E\u9032\u6357\u3092\u8868\u793A\u3057\u3066\u3044\u307E\u3059")){
const tt=de.querySelector(".content-area");tt&&(tt.outerHTML=buildPendingSkeletonHtml(fe.model,De),updatePendingSkeletonStatus(
de,De,"\u5FDC\u7B54\u958B\u59CB\u307E\u3067\u306E\u9032\u6357\u3092\u8868\u793A\u3057\u3066\u3044\u307E\u3059"))}}
Ge&&kt(Ce||"\u63A8\u8AD6\u30D7\u30ED\u30BB\u30B9\u3092\u6E96\u5099\u4E2D...");continue}if(Tt){beginPendingToStreamTransition(
de);const Ce=de.querySelector(".content-area");Ce&&(Ce.innerHTML=""),Tt=!1}if(he.type==="coding_diff")
appendCodingLiveDiff(de,he.content||{}),ut("content",!0);else if(he.type==="thought"){if(ut("thought",
!!he.content),Ye&&de.contains(Ye)&&Ye.getAttribute("data-placeholder")==="1"){const Ce=Ye.closest(".\
thought-container");if(Bt===""){ht=Ye,ht.textContent="",ht.removeAttribute("data-placeholder");const De=ht.
parentElement&&ht.parentElement.querySelector(".thought-header");De&&De.classList.remove("thinking-s\
himmer"),lt="",Bt="thought"}else Ce&&Ce.remove();Ye=null}if(Bt!=="thought"||!ht||!de.contains(ht)){ot(
'<div class="thought-container"><div class="thought-header" onclick="toggleThinking(this)"><i class=\
"fas fa-brain text-purple-400"></i> Thinking Process</div><div class="thought-content"></div></div>');
const De=de.querySelectorAll(".thought-content");ht=De.length?De[De.length-1]:null,lt=""}lt+=he.content,
ht&&ht.classList.remove("collapsed"),Bt="thought",mn=!0}else if(he.type==="image_analysis"){const Ce=he.
content===null||he.content===void 0?"":String(he.content);if(!de)continue;let De=de.querySelector(".\
image-analysis-box");if(!De){const it='<div class="image-analysis-box mb-2 p-2 bg-blue-900/20 border\
 border-blue-500/30 rounded"><div class="text-[10px] text-blue-300 font-medium mb-1"><i class="fas f\
a-image mr-1"></i>Image Analysis</div><div class="image-analysis-text text-[11px] text-gray-300"></d\
iv></div>';Gt?Gt.insertAdjacentHTML("afterend",it):de.insertAdjacentHTML("afterbegin",it),De=de.querySelector(
".image-analysis-box")}const tt=De.querySelector(".image-analysis-text");tt&&(tt.textContent=Ce)}else if(he.
type==="python"){const Ce=he.content||{},De=Ce.id||`py_${Date.now()}`;if(!Ft[De]){const it=`<div cla\
ss="code-wrapper python-box collapsed" data-py-id="${De}" data-collapsed="true" data-code-key="${De}\
"><div class="code-header"><span class="code-lang"><i class="fas fa-terminal"></i> Python Execution<\
/span><div class="code-actions"><button class="code-toggle" aria-expanded="false" title="\u5C55\u958B" aria-la\
bel="\u5C55\u958B"><i class="fas fa-chevron-down"></i></button><button class="copy-btn" data-copy="code" data-\
code="" title="\u30B3\u30FC\u30C9\u3092\u30B3\u30D4\u30FC" aria-label="\u30B3\u30FC\u30C9\u3092\u30B3\u30D4\u30FC"><i class="fas fa-copy"></i></button><button class="copy\
-btn" data-copy="output" data-code="" title="\u51FA\u529B\u3092\u30B3\u30D4\u30FC" aria-label="\u51FA\u529B\u3092\u30B3\u30D4\u30FC"><i class="fas fa-align-left\
"></i></button></div></div><div class="code-body"><div class="python-section"><div class="python-lab\
el">Code</div><pre><code class="hljs language-python python-code"></code></pre></div><div class="pyt\
hon-section"><div class="python-label">Output</div><pre><code class="hljs language-plaintext python-\
output"></code></pre></div></div></div>`;ot(it),Ft[De]=de.querySelector(`[data-py-id="${De}"]`),Bt="\
python"}const tt=Ft[De];if(tt){if(Ce.code!==void 0){const it=Ce.code==null?"":String(Ce.code),ct=tt.
querySelector(".python-code");ct&&(ct.textContent=it,ct.removeAttribute("data-highlighted"),queueHighlight(
tt,it));const ft=tt.querySelector('.copy-btn[data-copy="code"]');ft&&ft.setAttribute("data-code",encodeURIComponent(
it).replace(/'/g,"%27"))}if(Ce.output!==void 0){const it=Ce.output==null?"":String(Ce.output),ct=tt.
querySelector(".python-output");ct&&(ct.textContent=it);const ft=tt.querySelector('.copy-btn[data-co\
py="output"]');ft&&ft.setAttribute("data-code",encodeURIComponent(it).replace(/'/g,"%27"))}}}else if(he.
type==="content_replace")Ct=he.content===null||he.content===void 0?"":String(he.content),et||(et=de.
querySelector(".content-area")||document.createElement("div"),et.className="prose prose-invert text-\
sm break-words",de.contains(et)||de.appendChild(et)),Dt=!0;else if(he.type==="content"){const Ce=he.
content===null||he.content===void 0?"":String(he.content);Ct+=Ce,/[`~]/.test(Ce)&&activateDeferredCodingModeFromStream(
Ct),et||(et=de.querySelector(".content-area")||document.createElement("div"),et.className="prose pro\
se-invert text-sm break-words",de.contains(et)||de.appendChild(et)),Dt=!0,ut("content",!!Ce)}else if(he.
type==="error"){pn=!0,Xt=!0,de.insertAdjacentHTML("beforeend",buildChatErrorBubbleHtml(he.content)),
showToast(he.content||"Unknown error","error",!0);break}}catch{}if(mn&&ht&&(ht.textContent=lt,userAutoScroll&&
(ht.scrollTop=ht.scrollHeight)),Dt&&et){const Se=Date.now();if(Se-on>100){const he=snapshotCodeCollapse(
et);renderAiMarkdownInto(et,Ct,{incrementalMath:!0,streaming:!0,mathSteps:{jobId:currentJobId,streaming:!0,
expected:!!(typeof window.collectMathStepsSendOption=="function"&&window.collectMathStepsSendOption())}}),
applyCodeCollapse(et,he,!0),on=Se}}scrollToBottom()}if(mt&&mt(),et){const Ue=snapshotCodeCollapse(et);
renderAiMarkdownInto(et,Ct,{incrementalMath:!0,streaming:!1,mathSteps:{jobId:currentJobId,streaming:!1}}),
applyCodeCollapse(et,Ue,!0)}if(scrollToBottom(),vibrateHelper([100,50,100]),de){queueHighlight(de,Ct);
const Ue=nowPerfMs()-rt;enableLatencyMetrics&&reportFirstTokenLatency({is_total:!0,latency_seconds:Ue/
1e3,latency_ms:Ue,thread_id:St||currentThreadId,job_id:currentJobId,model:fe.model,client_sent_at_ms:Qe,
client_done_at_ms:Date.now()});let ze=null;Ke!==null&&(ze=Ke),gt!==null&&(ze===null||gt<ze)&&(ze=gt),
We!==null&&(ze===null||We<ze)&&(ze=We);const yt={total_ms:Ue,first_response_ms:ze,phases:ze!==null?[
{key:"generation",ms:Math.max(0,Ue-ze)}]:[],source:"client"};messageMeta[Ve]=Object.assign(messageMeta[Ve]||
{},{role:"assistant",model:fe.model,processing_time:yt});const Dt=de.querySelector(".processing-time\
-row");Dt&&Dt.remove(),de.insertAdjacentHTML("beforeend",buildProcessingTimeHtml(Ve,yt))}editingMessageId=
null,setEditUi(!1),de&&de.querySelectorAll(".thought-content").forEach(ze=>ze.classList.add("collaps\
ed")),await loadMessages(currentThreadId,{preserveDraft:!0,silent:!0,forceLatestLeaf:!!A}),!pn&&codingModeEnabled&&
(codingTargetSelection=null,syncCodingModeUi(!0,{persist:!1})),userAutoScroll&&scrollToBottom();const Yt=typeof currentThreadTitle==
"string"?currentThreadTitle.trim():"";if(!Yt||Yt==="New Chat"||Yt==="No Title"||Yt==="\u65B0\u3057\u3044\u30C1\u30E3\u30C3\u30C8"){
const Ue=currentThreadId,ze=get("model-select");apiFetch("/api/generate_title",{method:"POST",headers:{
"Content-Type":"application/json"},body:JSON.stringify({thread_id:Ue,model_id:ze?ze.value:""})}).then(
yt=>yt.json()).then(yt=>{yt&&yt.title&&(currentThreadId===Ue&&(document.title=yt.title+" - AI Chat",
setCurrentChatHeaderTitle(yt.title)),loadThreads())})}else loadThreads(!1)}catch(ie){(Mt=window.ActivityLog)==
null||Mt.log(ie.name==="AbortError"?"send.cancelled":"send.error"),Ie();let Me=!1;const Fe=ie.name===
"AbortError"&&isManualStopAbortForThread(qe);if(ie.name==="AbortError"&&!Fe&&(Me=await syncThreadAfterAbortedStream(
qe,{retries:2,retryDelayMs:180,notifyOnFailure:!0})),sendClientDebugLog("error",`Prompt send error: ${ie.
message}`),!It){se&&se.remove();const Ne=de&&de.closest(".fade-in");Ne&&Ne.remove(),delete messageStore[W],
delete messageMeta[W]}if(ie.serverCode==="request_already_accepted"&&ie.acceptedJobId&&ie.acceptedThreadId)
It=!0,jt={job_id:ie.acceptedJobId,thread_id:String(ie.acceptedThreadId),model:fe.model,pendingStartedAt:r?
null:t},Be.accept();else if(It&&!Fe)Ot={job_id:normalizeJobIdForUi(currentJobId),thread_id:currentThreadId!=
null?String(currentThreadId):null,model:fe.model,pendingStartedAt:r?null:t},window.ConnectionMonitor.
setUnavailable("offline"),showToast("\u56DE\u7B54\u3078\u306E\u63A5\u7D9A\u304C\u5207\u308C\u307E\u3057\u305F\u3002\u30D0\u30C3\u30AF\u30B0\u30E9\u30A6\u30F3\u30C9\u51E6\u7406\u3078\u81EA\u52D5\u518D\u63A5\u7D9A\u3057\u307E\u3059\u3002",
"warning",!1);else if(ie.serverCode==="turnstile_required"){const Ne=await getTurnstileToken();Ne?(await verifyTurnstileOnServer(
Ne,!0),showToast("\u5B89\u5168\u6027\u306E\u78BA\u8A8D\u3092\u5B8C\u4E86\u3057\u307E\u3057\u305F\u3002\u3082\u3046\u4E00\u5EA6\u9001\u4FE1\u3057\u3066\u304F\u3060\u3055\u3044\u3002",
"warning",!1)):showToast("\u5B89\u5168\u6027\u306E\u78BA\u8A8D\u3092\u5B8C\u4E86\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\u3002\u3057\u3070\u3089\u304F\u5F85\u3063\u3066\u304B\u3089\u518D\u9001\u4FE1\u3057\u3066\u304F\u3060\u3055\u3044\u3002",
"error",!0)}else if(ie.serverCode==="api_key_missing"){const Ne=ie.serverModel||fe.model,bt=await showApiKeyRequiredModalAsync(
Ne);bt==="set"?sn=!0:bt==="switch"?showModal("model-modal"):showToast(ie.message||`${getModelNameById(
Ne)} \u306EAPI\u30AD\u30FC\u304C\u8A2D\u5B9A\u3055\u308C\u3066\u3044\u307E\u305B\u3093`,"error",!0)}else if(ie.
name!=="AbortError"){const Ne="Connection Error: "+ie.message;showToast(Ne,"error",!0)}if(!It){const Ne=A&&
Be.canRetry()&&!editingMessageId;Be.restore(),Ne&&(editingMessageId=A,currentParentId=D,promptSettingsBeforeEdit=
O,setEditUi(!0))}A&&!Me&&V()}finally{dt&&dt(),Nt&&window.ConnectionMonitor&&window.ConnectionMonitor.
operationEnded(),mt&&mt(),setSendBtnToSendMode(),updateFilePreview(),activeStreamingBubbleId===Ve&&(activeStreamingBubbleId=
null),abortController=null,currentJobId=null,setEditUi(!!editingMessageId)}if(jt){const ie=currentThreadId!=
null?String(currentThreadId):null;currentThreadId=jt.thread_id;const Me="/c/"+currentThreadId;return(ie!==
currentThreadId||location.pathname!==Me)&&(location.pathname==="/"||location.pathname.startsWith("/c\
/"))&&location.pathname!==Me&&history.pushState({},"",Me),reconnectPendingStreamUntilAvailable(jt,currentThreadId)}
if(Ot&&Ot.thread_id)return reconnectPendingStreamUntilAvailable(Ot,Ot.thread_id);if(sn&&Be.canRetry())
return sendMessageLogged({animate:!1})}l(sendMessageLogged,"sendMessageLogged");async function resumePendingStream(e){
var O,D,H,R;if(abortController||!e||!e.job_id||!currentThreadId||isPendingJobSuppressed(e.job_id))return;
const t=e.job_id,n=`pending-${t}`,i=e&&e.model?String(e.model):"";get(n)||renderPendingMessage(get("\
chat-container"),!0,!0,n,i);const a=get(n);if(!a)return;if(activeStreamingBubbleId=n,a.classList.add(
"ai-pending-bubble"),!a.querySelector(".content-area.skeleton-pending")){const G=a.querySelector(".c\
ontent-area");G?G.outerHTML=buildPendingSkeletonHtml(i,"\u56DE\u7B54\u3092\u751F\u6210\u4E2D..."):a.
insertAdjacentHTML("afterbegin",buildPendingSkeletonHtml(i,"\u56DE\u7B54\u3092\u751F\u6210\u4E2D..."))}
const o=startPendingElapsed(a,e.pendingStartedAt);currentJobId=t,a&&a.setAttribute("data-job-id",String(
t||"")),setSendBtnToStopMode(),resumeChatAutoScroll(),canvasModeEnabled&&resetCanvasPreviewPanel(),abortController=
new AbortController;const r=currentThreadId,c=i.toLowerCase(),d=c.includes("gemini")||c.includes("o1")||
c.includes("o3")||c.includes("gpt-5")||c.includes("reasoning")&&!c.includes("non-reasoning");let u=null;
const m=l(G=>!d||!a?null:((!u||!a.contains(u))&&(u=a.querySelector(".thought-content")),u||(a.insertAdjacentHTML(
"afterbegin",'<div class="thought-container"><div class="thought-header thinking-shimmer" onclick="t\
oggleThinking(this)"><i class="fas fa-brain text-purple-400"></i> Thinking Process</div><div class="\
thought-content collapsed" data-placeholder="1"></div></div>'),u=a.querySelector(".thought-content")),
u&&(u.setAttribute("data-placeholder","1"),u.textContent=G||"\u63A8\u8AD6\u30D7\u30ED\u30BB\u30B9\u3092\u6E96\u5099\u4E2D..."),
u),"ensureThoughtPlaceholder");d&&m("\u63A8\u8AD6\u30D7\u30ED\u30BB\u30B9\u3092\u6E96\u5099\u4E2D...");
let g="",b="",y="",v=!0,k=null,_=null,C=null,L=!1,F="";const B={};let N=0,P=!1;const I=window.ProgressSpinner?
window.ProgressSpinner.startFlow("chatResume"):null;let T=!1,A=!1;try{const G=await apiFetch("/chat_\
stream_resume",manualSpinnerRequestOptions({method:"POST",headers:{"Content-Type":"application/json"},
body:JSON.stringify({thread_id:currentThreadId,job_id:t,turnstile_token:botTurnstileTokenForRequest()}),
signal:abortController.signal}));if(!G.ok)throw new Error(`Resume failed (${G.status})`);window.ConnectionMonitor&&
(A=!0,window.ConnectionMonitor.operationStarted()),I&&I.setPhase("waiting"),(O=window.ActivityLog)==
null||O.log("send.stream.start");let V=!1;const W=G.body.getReader(),X=new TextDecoder;for(;!P;){const{
done:ae,value:Q}=await W.read();if(!ae&&!V&&(V=!0,(D=window.ActivityLog)==null||D.log("send.stream.f\
irst")),ae&&((H=window.ActivityLog)==null||H.log("send.stream.done")),ae)break;window.ConnectionMonitor&&
window.ConnectionMonitor.reportActivity(),I&&I.setPhase("receiving"),g+=X.decode(Q,{stream:!0});let se=g.
split(`
`);g=se.pop();let ce=!1,ke=!1;for(let me of se)if(me.trim())try{const ue=JSON.parse(me);if(ue.type===
"job_id"){currentJobId=ue.content||t,a&&a.setAttribute("data-job-id",String(currentJobId||""));continue}
if(ue.type==="search_status"){C=updateSearchBox(a,C,ue.content);continue}if(ue.type==="mcp"){handleMcpStreamEvent(
a,ue.content||{});continue}if(ue.type==="mcp_decision_request"){openMcpDecisionModal(ue.content||{});
continue}if(ue.type==="status"){const le=ue.content===null||ue.content===void 0?"":String(ue.content);
if(v&&a){const ye=le||"\u30E2\u30C7\u30EB\u51E6\u7406\u4E2D...";if(!updatePendingSkeletonStatus(a,ye,
"\u5FDC\u7B54\u958B\u59CB\u307E\u3067\u306E\u9032\u6357\u3092\u8868\u793A\u3057\u3066\u3044\u307E\u3059")){
const Te=a.querySelector(".content-area");Te&&(Te.outerHTML=buildPendingSkeletonHtml(i,ye),updatePendingSkeletonStatus(
a,ye,"\u5FDC\u7B54\u958B\u59CB\u307E\u3067\u306E\u9032\u6357\u3092\u8868\u793A\u3057\u3066\u3044\u307E\u3059"))}}
d&&m(le||"\u63A8\u8AD6\u30D7\u30ED\u30BB\u30B9\u3092\u6E96\u5099\u4E2D...");continue}if(v){beginPendingToStreamTransition(
a);const le=a.querySelector(".content-area");le&&(le.innerHTML=""),v=!1}if(ue.type==="coding_diff")appendCodingLiveDiff(
a,ue.content||{});else if(ue.type==="thought"){if(u&&a.contains(u)&&u.getAttribute("data-placeholder")===
"1"){const le=u.closest(".thought-container");if(F===""){k=u,k.textContent="",k.removeAttribute("dat\
a-placeholder");const ye=k.parentElement&&k.parentElement.querySelector(".thought-header");ye&&ye.classList.
remove("thinking-shimmer"),y="",F="thought"}else le&&le.remove();u=null}if(F!=="thought"||!k||!a.contains(
k)){const le='<div class="thought-container"><div class="thought-header" onclick="toggleThinking(thi\
s)"><i class="fas fa-brain text-purple-400"></i> Thinking Process</div><div class="thought-content">\
</div></div>',ye=a.querySelectorAll(".search-box, .thought-container, .python-box, .image-analysis-b\
ox"),Te=ye.length?ye[ye.length-1]:null;Te?Te.insertAdjacentHTML("afterend",le):a.insertAdjacentHTML(
"afterbegin",le);const fe=a.querySelectorAll(".thought-content");k=fe.length?fe[fe.length-1]:null,y=
""}y+=ue.content,k&&k.classList.remove("collapsed"),F="thought",ke=!0}else if(ue.type==="image_analy\
sis"){const le=ue.content===null||ue.content===void 0?"":String(ue.content);if(!a)continue;let ye=a.
querySelector(".image-analysis-box");if(!ye){const fe='<div class="image-analysis-box mb-2 p-2 bg-bl\
ue-900/20 border border-blue-500/30 rounded"><div class="text-[10px] text-blue-300 font-medium mb-1"\
><i class="fas fa-image mr-1"></i>Image Analysis</div><div class="image-analysis-text text-[11px] te\
xt-gray-300"></div></div>';C?C.insertAdjacentHTML("afterend",fe):a.insertAdjacentHTML("afterbegin",fe),
ye=a.querySelector(".image-analysis-box")}const Te=ye.querySelector(".image-analysis-text");Te&&(Te.
textContent=le)}else if(ue.type==="python"){const le=ue.content||{},ye=le.id||`py_${Date.now()}`;if(!B[ye]){
const fe=`<div class="code-wrapper python-box collapsed" data-py-id="${ye}" data-collapsed="true" da\
ta-code-key="${ye}"><div class="code-header"><span class="code-lang"><i class="fas fa-terminal"></i>\
 Python Execution</span><div class="code-actions"><button class="code-toggle" aria-expanded="false" \
title="\u5C55\u958B" aria-label="\u5C55\u958B"><i class="fas fa-chevron-down"></i></button><button class="copy-btn" data\
-copy="code" data-code="" title="\u30B3\u30FC\u30C9\u3092\u30B3\u30D4\u30FC" aria-label="\u30B3\u30FC\u30C9\u3092\u30B3\u30D4\u30FC"><i class="fas fa-copy"></i></button><\
button class="copy-btn" data-copy="output" data-code="" title="\u51FA\u529B\u3092\u30B3\u30D4\u30FC" aria-label="\u51FA\u529B\u3092\u30B3\u30D4\u30FC"><i class=\
"fas fa-align-left"></i></button></div></div><div class="code-body"><div class="python-section"><div\
 class="python-label">Code</div><pre><code class="hljs language-python python-code"></code></pre></d\
iv><div class="python-section"><div class="python-label">Output</div><pre><code class="hljs language\
-plaintext python-output"></code></pre></div></div></div>`,He=a.querySelectorAll(".search-box, .thou\
ght-container, .python-box, .image-analysis-box"),Be=He.length?He[He.length-1]:null;Be?Be.insertAdjacentHTML(
"afterend",fe):a.insertAdjacentHTML("afterbegin",fe),B[ye]=a.querySelector(`[data-py-id="${ye}"]`),F=
"python"}const Te=B[ye];if(Te){if(le.code!==void 0){const fe=le.code==null?"":String(le.code),He=Te.
querySelector(".python-code");He&&(He.textContent=fe,He.removeAttribute("data-highlighted"),queueHighlight(
Te,fe));const Be=Te.querySelector('.copy-btn[data-copy="code"]');Be&&Be.setAttribute("data-code",encodeURIComponent(
fe).replace(/'/g,"%27"))}if(le.output!==void 0){const fe=le.output==null?"":String(le.output),He=Te.
querySelector(".python-output");He&&(He.textContent=fe);const Be=Te.querySelector('.copy-btn[data-co\
py="output"]');Be&&Be.setAttribute("data-code",encodeURIComponent(fe).replace(/'/g,"%27"))}}}else if(ue.
type==="content"){const le=ue.content===null||ue.content===void 0?"":String(ue.content);b+=le,/[`~]/.
test(le)&&activateDeferredCodingModeFromStream(b),_||(_=a.querySelector(".content-area")||document.createElement(
"div"),_.className="prose prose-invert text-sm break-words",a.contains(_)||a.appendChild(_)),ce=!0}else if(ue.
type==="error"){L=!0,P=!0,a.insertAdjacentHTML("beforeend",buildChatErrorBubbleHtml(ue.content)),showToast(
ue.content||"Unknown error","error",!0);break}}catch{}if(ke&&k&&(k.textContent=y,userAutoScroll&&(k.
scrollTop=k.scrollHeight)),ce&&_){const me=Date.now();if(me-N>100){const ue=snapshotCodeCollapse(_);
renderAiMarkdownInto(_,b,{incrementalMath:!0,streaming:!0,mathSteps:{jobId:t,streaming:!0}}),applyCodeCollapse(
_,ue,!0),N=me}}scrollToBottom()}if(I&&I(),_){const ae=snapshotCodeCollapse(_);renderAiMarkdownInto(_,
b,{incrementalMath:!0,streaming:!1,mathSteps:{jobId:currentJobId||t,streaming:!1}}),applyCodeCollapse(
_,ae,!0)}vibrateHelper([100,50,100]),a&&queueHighlight(a,b),a&&a.querySelectorAll(".thought-content").
forEach(Q=>Q.classList.add("collapsed")),await loadMessages(currentThreadId,{preserveDraft:!0,silent:!0}),
loadThreads(!1)}catch(G){(R=window.ActivityLog)==null||R.log(G.name==="AbortError"?"send.cancelled":
"send.stream.error");const V=G.name==="AbortError"&&isManualStopAbortForThread(r);G.name==="AbortErr\
or"&&!V&&await syncThreadAfterAbortedStream(r,{retries:2,retryDelayMs:180,notifyOnFailure:!0}),V||(T=
!0,window.ConnectionMonitor.setUnavailable("offline"),showToast("\u56DE\u7B54\u3078\u306E\u518D\u63A5\u7D9A\u304C\u5207\u308C\u307E\u3057\u305F\u3002\u81EA\u52D5\u7684\u306B\u518D\u8A66\u884C\u3057\u307E\u3059\u3002",
"warning",!1))}finally{o&&o(),A&&window.ConnectionMonitor&&window.ConnectionMonitor.operationEnded(),
I&&I(),setSendBtnToSendMode(),updateFilePreview(),activeStreamingBubbleId===n&&(activeStreamingBubbleId=
null),abortController=null,currentJobId=null,currentThreadPending=null}if(T)return reconnectPendingStreamUntilAvailable(
{job_id:t,model:i,pendingStartedAt:e.pendingStartedAt},r)}l(resumePendingStream,"resumePendingStream");
function updateThreadHighlighting(){const e=get("thread-list");if(!e)return;e.querySelectorAll("[dat\
a-thread-id]").forEach(n=>{n.dataset.threadId===String(currentThreadId)?n.classList.add("bg-gray-700\
/60","border-l-2","border-blue-500"):n.classList.remove("bg-gray-700/60","border-l-2","border-blue-5\
00")})}l(updateThreadHighlighting,"updateThreadHighlighting");let pendingThreadSearchReload=!1,threadSearchRetryTimer=null,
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
ll-sentinel"></div>',threadObserver){threadObserver.disconnect();const u=get("scroll-sentinel");u&&threadObserver.
observe(u)}}const r=get("scroll-sentinel");a&&Array.isArray(a.threads)?(a.threads.forEach(c=>{const d=String(
c.id),u=document.createElement("div"),m=c.is_bookmarked?"text-yellow-400":"text-gray-500",g=c.is_temporary?
'<span class="text-[9px] text-amber-300 border border-amber-500/50 rounded px-1 py-0">\u4E00\u6642</span>':
"",b=c.project_name?`<span class="text-[9px] text-amber-200 bg-amber-900/30 border border-amber-500/\
40 rounded px-1 py-0 shrink-0 max-w-[76px] truncate" title="${escapeHtml(c.project_name)}">${escapeHtml(
c.project_name)}</span>`:"",v=d===String(currentThreadId)?"bg-gray-700/60 border-l-2 border-blue-500":
"";u.className=`p-2 rounded hover:bg-gray-700 cursor-pointer text-sm text-gray-300 truncate flex jus\
tify-between items-center group ${v}`,u.dataset.threadId=d,u.dataset.threadTitle=c.title||"",u.innerHTML=
`<div class="flex items-center gap-1 truncate flex-1"><button class="${m} hover:text-yellow-400 px-1\
" onclick="toggleBookmark(event, '${d}')"><i class="fas fa-star text-[10px]"></i></button><span clas\
s="truncate">${escapeHtml(c.title||"No Title")}</span>${b}${g}</div><div class="flex items-center ga\
p-1 opacity-100 md:opacity-0 md:group-hover:opacity-100 transition" data-thread-actions="1"><button \
class="text-gray-500 hover:text-amber-300 px-1 transition" title="\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8\u3078\u79FB\u52D5" data-move-project-btn="\
1"><i class="fas fa-folder-open text-xs"></i></button><button class="text-gray-500 hover:text-white \
px-1 transition" onclick="renameThread(event, '${d}')"><i class="fas fa-pen text-xs"></i></button><b\
utton class="text-gray-500 hover:text-red-400 px-1 transition" onclick="deleteThread(event, '${d}')"\
><i class="fas fa-trash text-xs"></i></button></div>`;const k=u.querySelector("[data-move-project-bt\
n]");k&&(k.onclick=_=>{typeof window.openMoveThreadProjectModal=="function"&&window.openMoveThreadProjectModal(
_,d,c.title||"No Title",c.project_id||null)}),u.onclick=_=>{_.target.closest("button")||_.target.closest(
"[data-thread-actions]")||loadMessages(d)},r?o.insertBefore(u,r):o.appendChild(u)}),hasMoreThreads=!!a.
has_next,hasMoreThreads&&threadPage++,snapshotSidebarHistory("loadThreads-rendered count="+a.threads.
length+" append="+!!e)):snapshotSidebarHistory("loadThreads-empty-or-invalid")}catch(i){console.error(
"Failed to load threads:",i),snapshotSidebarHistory("loadThreads-error")}finally{threadLoading=!1,updateThreadHighlighting();
const i=pendingThreadSearchReload;pendingThreadSearchReload=!1,snapshotSidebarHistory("loadThreads-f\
inally");const a=get("search-box"),o=a?a.value:"";(i||o!==n)&&!isSettingsModalOpen()&&(snapshotSidebarHistory(
"loadThreads-reload-queued"),loadThreads(!1))}}l(loadThreads,"loadThreads");function initPullToRefresh(e,t){
const n=get(e);if(!n)return;const i=`${e}-pull-indicator`,a=60,o=88,r=52,c=.5,d=8;let u=0,m=!1,g=0,b=null;
const y=l(()=>get(i),"indicatorEl"),v=l(()=>{const C=y();return C?C.querySelector(".ptr-pull-label"):
null},"labelEl"),k=l(C=>{const L=y();if(!L)return;L.style.height=Math.min(C,o)+"px",L.classList.toggle(
"active",C>2),L.classList.toggle("pull-ready",C>=a);const F=v();F&&(F.textContent=C>=a?"\u96E2\u3057\u3066\u66F4\u65B0":
"\u5F15\u3063\u5F35\u3063\u3066\u66F4\u65B0")},"applyPullUI"),_=l(()=>{const C=y();C&&(C.style.height=
"0px",C.classList.remove("active","pull-ready","refreshing"),C.classList.remove("dragging"))},"reset\
PullUI");n.addEventListener("touchstart",C=>{if(b){m=!1;return}if(n.scrollTop>0){m=!1;return}const L=C.
touches[0];L&&(u=L.clientY,g=0,m=!0)},{passive:!0}),n.addEventListener("touchmove",C=>{if(!m||b)return;
if(n.scrollTop>0){m=!1;return}const L=C.touches[0];if(!L)return;const F=L.clientY-u;if(F<=0){g>0&&(g=
0,k(0)),m=!1;return}const B=y();B&&!B.classList.contains("dragging")&&B.classList.add("dragging"),g=
Math.min(F*c,o),k(g),F>=d&&C.preventDefault()},{passive:!1}),n.addEventListener("touchend",()=>{if(!m||
(m=!1,b))return;const C=y();C&&C.classList.remove("dragging");const L=g>=a;if(g=0,!L){_();return}let F;
try{F=t()}catch{F=null}const B=y();if(B){B.classList.add("refreshing"),B.style.height=r+"px";const N=B.
querySelector(".ptr-pull-label");N&&(N.textContent="\u66F4\u65B0\u4E2D...")}F&&typeof F.then=="funct\
ion"?(b=F,F.catch(()=>{}).finally(()=>{b=null,_()})):(b=Promise.resolve(),setTimeout(()=>{b=null,_()},
400))}),n.addEventListener("touchcancel",()=>{m=!1,g=0,_()})}l(initPullToRefresh,"initPullToRefresh");
const initThreadPullToRefresh=l(()=>initPullToRefresh("thread-list",()=>loadThreads(!1)),"initThread\
PullToRefresh"),initSkillPullToRefresh=l(()=>initPullToRefresh("skill-list",()=>loadSkills()),"initS\
killPullToRefresh"),initPullToRefreshAll=l(()=>{initThreadPullToRefresh(),initSkillPullToRefresh()},
"initPullToRefreshAll");let activeMcpDecision=null;const mcpCardIdSelector=l(e=>"mcp_card_"+String(e).
replace(/[^A-Za-z0-9_-]/g,"_"),"mcpCardIdSelector"),mcpEscHtml=l(e=>String(e==null?"":e).replace(/[&<>"']/g,
t=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[t]),"mcpEscHtml");function mcpCardTitle(e){
return`${mcpEscHtml(e.server_name||"MCP")} / ${mcpEscHtml(e.tool_name||e.internal_name||"")}`}l(mcpCardTitle,
"mcpCardTitle");function getMcpExecutionList(e){if(!e)return null;let t=e.querySelector(".mcp-execut\
ion-list");return t||(t=document.createElement("div"),t.className="mcp-execution-list mt-3",t.setAttribute(
"aria-label","MCP\u30C4\u30FC\u30EB\u5B9F\u884C"),e.appendChild(t)),t}l(getMcpExecutionList,"getMcpE\
xecutionList");function handleMcpStreamEvent(e,t){if(!e||!t||!t.type)return;const n=["start","result",
"error"].includes(t.type),i=n?getMcpExecutionList(e):null;if(n&&!i)return;const a=mcpCardIdSelector(
t.id||"mcp_"+Date.now());if(t.type==="start"){if(i.querySelector('[data-mcp-card="'+a+'"]'))return;const o=`\
<div class="mcp-box mcp-running mb-2" data-mcp-card="${a}">
    <span class="mcp-spinner"></span>
    <span class="mcp-box-title">${mcpCardTitle(t)}</span>
    <span class="mcp-box-sub">\u5B9F\u884C\u4E2D...</span>
</div>`;i.insertAdjacentHTML("beforeend",o);return}if(t.type==="result"){let o=i.querySelector('[dat\
a-mcp-card="'+a+'"]');const r=t.summary||"";if(o)o.classList.remove("mcp-running"),o.classList.add("\
mcp-done"),o.innerHTML=`<i class="fas fa-check-circle mcp-box-ok"></i>
    <span class="mcp-box-title">${mcpCardTitle(t)}</span>
    <span class="mcp-box-sub">\u5B9F\u884C\u3057\u307E\u3057\u305F</span>`;else{const c=`<div class=\
"mcp-box mcp-done mb-2" data-mcp-card="${a}">
    <i class="fas fa-check-circle mcp-box-ok"></i>
    <span class="mcp-box-title">${mcpCardTitle(t)}</span>
    <span class="mcp-box-sub">\u5B9F\u884C\u3057\u307E\u3057\u305F</span>
</div>`;i.insertAdjacentHTML("beforeend",c),o=i.querySelector('[data-mcp-card="'+a+'"]')}if(r){const c=document.
createElement("div");c.className="mcp-box-note",c.textContent=r.split(`
`)[0].slice(0,220),o&&o.appendChild(c)}return}if(t.type==="error"){let o=i.querySelector('[data-mcp-\
card="'+a+'"]');const r=t.message||"MCP\u30C4\u30FC\u30EB\u306E\u5B9F\u884C\u306B\u5931\u6557\u3057\u307E\u3057\u305F";
if(o)o.classList.remove("mcp-running"),o.classList.add("mcp-error"),o.innerHTML=`<i class="fas fa-ti\
mes-circle mcp-box-err"></i>
    <span class="mcp-box-title">${mcpCardTitle(t)}</span>
    <span class="mcp-box-sub">\u5931\u6557</span>`;else{const d=`<div class="mcp-box mcp-error mb-2"\
 data-mcp-card="${a}">
    <i class="fas fa-times-circle mcp-box-err"></i>
    <span class="mcp-box-title">${mcpCardTitle(t)}</span>
    <span class="mcp-box-sub">\u5931\u6557</span>
</div>`;i.insertAdjacentHTML("beforeend",d),o=i.querySelector('[data-mcp-card="'+a+'"]')}const c=document.
createElement("div");c.className="mcp-box-note mcp-box-note-err",c.textContent=String(r).slice(0,300),
o&&o.appendChild(c);return}if(t.type==="decision_resolved"){if(activeMcpDecision&&activeMcpDecision.
id&&t.id&&activeMcpDecision.id===t.id){const o=get("mcp-decision-modal");if(o&&!o.classList.contains(
"hidden"))try{hideModal("mcp-decision-modal")}catch{}activeMcpDecision=null}return}}l(handleMcpStreamEvent,
"handleMcpStreamEvent");function openMcpDecisionModal(e){if(!get("mcp-decision-modal")||!e||activeMcpDecision&&
activeMcpDecision.id===e.id)return;activeMcpDecision={id:e.id||null,jobId:currentJobId||null};const n=get(
"mcp-decision-server"),i=get("mcp-decision-tool"),a=get("mcp-decision-args");if(n&&(n.textContent=e.
server_name||"\u4E0D\u660E\u306A\u30B5\u30FC\u30D0\u30FC"),i&&(i.textContent=e.tool_name||""),a){let c=e.
args_preview||"";try{const d=JSON.parse(c);c=JSON.stringify(d,null,2)}catch{}a.textContent=c}const o=get(
"mcp-decision-allow"),r=get("mcp-decision-deny");o&&(o.onclick=()=>submitMcpDecision("allow")),r&&(r.
onclick=()=>submitMcpDecision("deny"));try{showModal("mcp-decision-modal")}catch{}}l(openMcpDecisionModal,
"openMcpDecisionModal");async function submitMcpDecision(e){const t=get("mcp-decision-modal");try{t&&
hideModal("mcp-decision-modal")}catch{}const n=activeMcpDecision?activeMcpDecision.jobId:null,i=activeMcpDecision?
activeMcpDecision.id:null;if(activeMcpDecision=null,!!n)try{await apiFetch("/api/mcp/chat/"+encodeURIComponent(
n)+"/decision",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({decision:e,
id:i})})}catch{}}l(submitMcpDecision,"submitMcpDecision"),document.readyState==="loading"?document.addEventListener(
"DOMContentLoaded",initPullToRefreshAll,{once:!0}):initPullToRefreshAll();let geminiBatchStatusPollBusy=!1;
function showGeminiBatchCompletionBanner(e){const t=get("batch-notification-banner"),n=get("batch-no\
tification-text"),i=get("batch-notification-open");if(!t||!n||!e||!e.length)return;const a=e[0],o=a.
thread_id;n.textContent=e.length===1?`${a.model} \u306EBatch\u51E6\u7406\u304C\u5B8C\u4E86\u3057\u307E\u3057\u305F\u3002`:
`${e.length}\u4EF6\u306EBatch\u51E6\u7406\u304C\u5B8C\u4E86\u3057\u307E\u3057\u305F\u3002`,t.classList.
remove("hidden"),i&&(i.onclick=async()=>{t.classList.add("hidden"),o&&await loadMessages(o)});const r=get(
"batch-notification-close");r&&(r.onclick=()=>t.classList.add("hidden"))}l(showGeminiBatchCompletionBanner,
"showGeminiBatchCompletionBanner");async function refreshGeminiBatchStatus(){if(!geminiBatchStatusPollBusy){
geminiBatchStatusPollBusy=!0;try{const e=await apiFetch("/api/gemini/batch/status");if(!e.ok)return;
const t=await e.json().catch(()=>({}));(t.active||[]).some(a=>currentThreadId&&String(a.thread_id)===
String(currentThreadId))&&await loadMessages(currentThreadId,{preserveDraft:!0,silent:!0});const i=t.
completed||[];i.length&&(showGeminiBatchCompletionBanner(i),i.some(a=>String(a.thread_id)===String(currentThreadId))&&
await loadMessages(currentThreadId,{preserveDraft:!0,silent:!0}))}catch{}finally{geminiBatchStatusPollBusy=
!1}}}l(refreshGeminiBatchStatus,"refreshGeminiBatchStatus"),refreshGeminiBatchStatus(),setInterval(refreshGeminiBatchStatus,
2e3);let chatTransitionSequence=0,chatTransitionTimer=null;const CHAT_TRANSITION_DURATION_MS=460;function playChatTransition(e){
const t=get("chat-transition-veil");if(!t)return;const n=++chatTransitionSequence;if(chatTransitionTimer&&
(clearTimeout(chatTransitionTimer),chatTransitionTimer=null),window.matchMedia&&window.matchMedia("(\
prefers-reduced-motion: reduce)").matches){t.classList.remove("is-active"),t.removeAttribute("data-t\
ransition-kind");return}t.dataset.transitionKind=e||"history",t.classList.remove("is-active"),t.offsetWidth,
t.classList.add("is-active"),chatTransitionTimer=setTimeout(()=>{n===chatTransitionSequence&&(t.classList.
remove("is-active"),chatTransitionTimer=null)},CHAT_TRANSITION_DURATION_MS)}l(playChatTransition,"pl\
ayChatTransition");async function toggleBookmark(e,t){e&&e.stopPropagation(),await apiFetch(`/api/th\
reads/${t}/bookmark`,{method:"POST"}),loadThreads()}l(toggleBookmark,"toggleBookmark");async function loadMessages(e,t={}){
var y;const n=++threadLoadSequence,i=t.targetMessageId||new URLSearchParams(location.search).get("me\
ssage"),a=!!t.preserveDraft,o=!!t.silent;!o&&window.closeHistoryModal&&window.closeHistoryModal(),o||
resumeChatAutoScroll({scroll:!1});const r=o?snapshotCodeCollapseByMessage(get("chat-container")):null;
let c="",d="",u=[];if(a){const v=get("prompt-input");c=v?v.value:"",d=v?v.style.height:"",u=currentImageUrls?
currentImageUrls.slice():[],editingMessageId=null,promptSettingsBeforeEdit=null,setEditUi(!1)}else cancelEdit();
o||playChatTransition("history");const m=e!=null?String(e):e;m!==currentThreadId&&(modelChosenManually=
!1,typeof window.resetPromptCacheAutoStateForChat=="function"&&window.resetPromptCacheAutoStateForChat(
!1)),m!==currentThreadId&&typeof resetPromptBubbleCollapseState=="function"&&resetPromptBubbleCollapseState(),
currentThreadId=m;const g="/c/"+e,b=!o||location.pathname==="/"||location.pathname.startsWith("/c/");
!t.skipHistory&&b&&location.pathname!==g&&history.pushState({},"",g),updateThreadHighlighting(),syncActiveSkillForThread(
currentThreadId),get("welcome-screen").classList.add("hidden"),o||(get("chat-container").innerHTML=buildChatLoadingSkeletonHtml());
try{const v=new URL(CHAT_CONFIG.urls.handleThreadItem.replace("0",e),window.location.origin);v.searchParams.
set("limit",String(getEffectiveThreadInitialMessageLimit()));const k=i;k&&/^\d+$/.test(String(k))&&v.
searchParams.set("before_id",String(Number(k)+1));const _=await apiFetch(v.toString());if(!_.ok)throw new Error(
`thread request failed (${_.status})`);const C=await _.json();if(!C||!Array.isArray(C.messages))throw new Error(
"invalid thread response");if(n!==threadLoadSequence)return!1;setCurrentChatHeaderTitle(C&&C.title);
const L=o&&typeof window.isProjectViewOpen=="function"&&window.isProjectViewOpen();!o&&typeof window.
hideProjectViewForChat=="function"?window.hideProjectViewForChat():L&&((y=window.ActivityLog)==null||
y.log("ui.project_view.preserved")),!L&&typeof window.setActiveProjectContext=="function"&&window.setActiveProjectContext(
C&&C.project_id?C.project_id:null,C&&C.project_name?C.project_name:""),allMessages=C.messages,renderBranchOrigin(
C.branch_origin),threadHasOlderMessages=!!C.has_older_messages,oldestLoadedMessageId=C.oldest_loaded_id||
(allMessages.length?allMessages[0].id:null);const F=(allMessages||[]).filter(P=>P.role==="user"&&P.content).
map(P=>P.content);if(promptHistory=[...new Set(F.slice().reverse())],historyIndex=-1,tempPrompt="",currentThreadPending=
C.pending_job||null,setTemporaryChatUiState(!!(C&&C.is_temporary)),applyTemporaryChatRuntimeMeta(C||
{}),ensureTemporaryChatHeartbeat(!0),get("thread-custom-instruction")&&(get("thread-custom-instructi\
on").value=C.custom_instruction||""),get("enable-prompt-cache")&&(get("enable-prompt-cache").checked=
!!C.enable_prompt_caching,updatePromptCacheUi()),C.last_model&&!modelChosenManually&&selectModelById(
C.last_model),C.last_skill_uuid&&loadedSkills.length>0){const P=loadedSkills.find(I=>I.uuid===C.last_skill_uuid);
P&&(threadSkillMap[currentThreadId]=P,applyActiveSkill(P))}const B=t.forceLatestLeaf?null:localStorage.
getItem(`fixed_branch_${currentThreadId}`),N=i;if(N&&allMessages.some(P=>String(P.id)===String(N))?currentLeafId=
Number(N):B&&allMessages.find(P=>String(P.id)===String(B))?currentLeafId=B:allMessages.length>0?currentLeafId=
allMessages[allMessages.length-1].id:currentLeafId=null,renderThreadTree(o?{silent:o,keepScroll:o}:{
silent:o,keepScroll:o,animate:!0}),a||restoreLatestPromptOptions(),o&&r?applyCodeCollapseByMessage(get(
"chat-container"),r,!0):o||applyCodeCollapseByMessage(get("chat-container"),null,!0),currentThreadPending&&
!o&&!isPendingJobSuppressed(currentThreadPending.job_id)&&resumePendingStream(currentThreadPending),
a){const P=get("prompt-input");P&&(P.value=c||"",d?P.style.height=d:P.style.height="auto"),currentImageUrls=
u,currentImageUrls&&currentImageUrls.length?(get("file-preview").classList.remove("hidden"),get("fil\
e-name").innerText=`${currentImageUrls.length} files ready`):get("file-preview").classList.add("hidd\
en"),schedulePromptTokenEstimate(!0)}if(i&&new URLSearchParams(location.search).has("message")&&history.
replaceState({},"",location.pathname),a||schedulePromptTokenEstimate(!0),window.innerWidth<768&&get(
"overlay").click(),typeof window.__refreshAdminThreadEncState=="function")try{window.__refreshAdminThreadEncState()}catch{}
return!0}catch(v){return n!==threadLoadSequence||(console.error("Failed to load chat thread:",v),o||
showChatLoadError(e),o||showToast("\u30C1\u30E3\u30C3\u30C8\u306E\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)),!1}}l(loadMessages,"loadMessages");async function loadOlderMessages(){if(loadingOlderMessages||
!currentThreadId||!threadHasOlderMessages||!oldestLoadedMessageId)return;loadingOlderMessages=!0;const e=get(
"chat-container"),t=e?e.scrollHeight:0,n=e?e.scrollTop:0;try{const i=new URL(CHAT_CONFIG.urls.handleThreadItem.
replace("0",currentThreadId),window.location.origin);i.searchParams.set("before_id",String(oldestLoadedMessageId)),
i.searchParams.set("limit",String(getEffectiveThreadOlderPageSize())),i.searchParams.set("include_me\
ta","0");const o=await(await apiFetch(i.toString())).json(),r=Array.isArray(o.messages)?o.messages:[];
if(r.length){const c=new Set(allMessages.map(u=>u.id)),d=r.filter(u=>!c.has(u.id));d.length&&(allMessages=
d.concat(allMessages))}if(threadHasOlderMessages=!!o.has_older_messages,oldestLoadedMessageId=o.oldest_loaded_id||
(allMessages.length?allMessages[0].id:null),renderThreadTree({silent:!0,keepScroll:!0}),e){const c=e.
scrollHeight;e.scrollTop=Math.max(0,n+(c-t))}}catch{showToast("\u904E\u53BB\u30E1\u30C3\u30BB\u30FC\u30B8\u306E\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}finally{loadingOlderMessages=!1;const i=get("load-older-messages-btn");i&&threadHasOlderMessages&&
(i.disabled=!1,i.innerHTML='<i class="fas fa-clock-rotate-left mr-1"></i>\u904E\u53BB\u30E1\u30C3\u30BB\u30FC\u30B8\u3092\u8AAD\u307F\u8FBC\u3080')}}
l(loadOlderMessages,"loadOlderMessages");function renderThreadTree(e={}){const t=!!e.silent,n=!!e.animate&&
!t,i=!!e.keepScroll,a=get("chat-container");if(!a)return;const o=i?Array.from(a.children):[],r=o.map(
k=>k.getBoundingClientRect().height);let c=null;if(i&&(c=a.scrollTop),allMessages.length===0){a.replaceChildren(),
currentParentId=null,updateTotalTokenBar(0);return}const d={};allMessages.forEach(k=>{d[k.id]=k,k.childrenIds=
[]}),allMessages.forEach(k=>{k.parent_id&&d[k.parent_id]&&d[k.parent_id].childrenIds.push(k.id)}),(!currentLeafId||
!d[currentLeafId])&&(currentLeafId=allMessages.length>0?allMessages[allMessages.length-1].id:null);const u=[];
let m=d[currentLeafId];for(;m;)u.unshift(m),m=d[m.parent_id];const g=buildTokenTotals(u),b=document.
createDocumentFragment();if(threadHasOlderMessages){const k=loadingOlderMessages?"\u8AAD\u307F\u8FBC\u307F\u4E2D...":
"\u904E\u53BB\u30E1\u30C3\u30BB\u30FC\u30B8\u3092\u8AAD\u307F\u8FBC\u3080",_=loadingOlderMessages?"d\
isabled":"",C=document.createElement("div");C.className="mb-3 text-center",C.innerHTML=`<button id="\
load-older-messages-btn" class="px-3 py-1.5 text-xs rounded border border-gray-600 text-gray-200 hov\
er:bg-gray-800 disabled:opacity-50 disabled:cursor-not-allowed" onclick="loadOlderMessages()" ${_}><\
i class="fas fa-clock-rotate-left mr-1"></i>${k}</button>`,b.appendChild(C)}u.forEach(k=>{const _=k.
parent_id?d[k.parent_id]:null,C=_?_.childrenIds:allMessages.filter(F=>!F.parent_id).map(F=>F.id),L=C.
length>1?{current:C.indexOf(k.id)+1,total:C.length,siblings:C}:null;renderMessage(k.id,k.role,k.content,
k.image_url,k.thought_data,k.model,L,n,k.quote_text,k.tokens,k.tokens_in,k.tokens_out,k.is_encrypted,
k.tokens_content,k.tokens_thought,b,!1,k.parent_id,k.skill_name,k.batch_job,k.prompt_options&&typeof k.
prompt_options=="object"?k.prompt_options.image_mask:null,k.processing_time,k.math_steps_state)});const y=currentThreadPending;
if(y&&!isPendingJobSuppressed(y.job_id)){const k=y.message_id,_=new Set(u.map(F=>F.id)),C=u.length?u[u.
length-1]:null;if(k&&_.has(k)&&currentLeafId===k||!k&&C&&C.role==="user"){const F=y.job_id?`pending-${y.
job_id}`:null;renderPendingMessage(b,n,!1,F,y.model||null)}}const v=[];if(i&&!lowBandwidthMode&&Array.
from(b.children).forEach((k,_)=>{const C=o.find(F=>F.id&&F.id===k.id)||(o.length===b.children.length?
o[_]:null),L=C?r[o.indexOf(C)]:0;L>0&&(k.style.minHeight=`${L}px`,v.push(k))}),a.replaceChildren(b),
typeof syncPromptBubbleCollapse=="function"&&syncPromptBubbleCollapse(a),displayMissingMessageFiles(
a,u),updateTotalTokenBar(g.tokens_context,g),currentParentId=currentLeafId,i&&c!==null?restoreThreadTreeScroll(
a,c):scrollToBottom(),lowBandwidthMode)queueMessageDecorations(a,a&&a.textContent||"");else if(queueHighlight(
a),u.length){const k=queueMathTypeset(a,u.map(_=>_.content||"").join(`
`));Promise.resolve(k).finally(()=>{if(!v.length||!v[0].isConnected)return;const _=a.scrollTop;v.forEach(
C=>{C.style.minHeight=""}),restoreThreadTreeScroll(a,_)})}}l(renderThreadTree,"renderThreadTree");function restoreThreadTreeScroll(e,t){
if(!e)return;const n=e.scrollHeight-e.clientHeight;userAutoScroll&&!chatManualPauseIntent?e.scrollTop=
e.scrollHeight:e.scrollTop=Math.max(0,Math.min(t,n)),chatLastScrollTop=e.scrollTop,syncScrollToBottomButton()}
l(restoreThreadTreeScroll,"restoreThreadTreeScroll");function switchVersion(e){currentLeafId=e;const t={};
allMessages.forEach(i=>{t[i.id]=i,i.childrenIds=[]}),allMessages.forEach(i=>{i.parent_id&&t[i.parent_id]&&
t[i.parent_id].childrenIds.push(i.id)});let n=e;if(!t[n]){currentLeafId=allMessages.length>0?allMessages[allMessages.
length-1].id:null,renderThreadTree({animate:!0}),restoreLatestPromptOptions();return}for(;t[n]&&t[n].
childrenIds.length>0;){const i=t[n].childrenIds;n=Math.max(...i)}currentLeafId=n,renderThreadTree({animate:!0}),
restoreLatestPromptOptions()}l(switchVersion,"switchVersion");async function loadSkills(){try{const t=await(await apiFetch(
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
l(loadSkills,"loadSkills");async function openEditSkillModal(e,t){e.stopPropagation(),editingSkillUuid=
t;try{const i=await(await apiFetch(`/api/skills/${t}`)).json();get("skill-name").value=i.name,get("s\
kill-desc").value=i.description||"",get("skill-inst").value=i.instruction,get("skill-modal-title").textContent=
"Edit Skill",get("save-skill-btn").innerText="Save Changes",showModal("skill-modal"),location.pathname!==
"/skill"&&history.pushState({modal:"skill"},"","/skill")}catch{showToast("Skill\u306E\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}}l(openEditSkillModal,"openEditSkillModal");function applyActiveSkill(e){activeSkill=e||
null,activeSkill?(get("active-skill-name").innerText=activeSkill.name,get("skill-active-indicator").
classList.remove("hidden")):get("skill-active-indicator").classList.add("hidden");const t=get("sys-p\
rompt-option");t&&(t.style.opacity="1")}l(applyActiveSkill,"applyActiveSkill");function syncActiveSkillForThread(e){
const t=e&&threadSkillMap[e]?threadSkillMap[e]:null;applyActiveSkill(t)}l(syncActiveSkillForThread,"\
syncActiveSkillForThread");async function saveThreadSkillUuid(e,t){try{await apiFetch(CHAT_CONFIG.urls.
handleSettings,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({last_skill_uuid:t,
thread_id:e})})}catch{}}l(saveThreadSkillUuid,"saveThreadSkillUuid");function activateSkill(e,t){currentThreadId?
(threadSkillMap[currentThreadId]=e,applyActiveSkill(e),showToast(`Skill "${e.name}" \u3092\u3053\u306E\u30C1\u30E3\u30C3\u30C8\u306B\u9069\u7528\u3057\u307E\u3057\u305F`,
"success"),t||saveThreadSkillUuid(currentThreadId,e?e.uuid:null)):(pendingSkillForNewThread=e,applyActiveSkill(
e),allMessages&&allMessages.length>0&&startNewChat({preserveSkill:!0}))}l(activateSkill,"activateSki\
ll");function clearActiveSkill(){currentThreadId&&(delete threadSkillMap[currentThreadId],saveThreadSkillUuid(
currentThreadId,null)),pendingSkillForNewThread=null,applyActiveSkill(null)}l(clearActiveSkill,"clea\
rActiveSkill");function getCurrentChatHeaderTitleText(){return typeof currentThreadTitle=="string"&&
currentThreadTitle.trim()?currentThreadTitle.trim():currentThreadId?"No Title":"AI Chat"}l(getCurrentChatHeaderTitleText,
"getCurrentChatHeaderTitleText");function getTemporaryChatTimeoutLabel(){return temporaryChatEnabled?
`${normalizeTemporaryChatTimeoutSeconds(temporaryChatTimeoutSeconds)}\u79D2`:""}l(getTemporaryChatTimeoutLabel,
"getTemporaryChatTimeoutLabel");function updateCurrentChatHeaderUi(){const e=getCurrentChatHeaderTitleText(),
t=getTemporaryChatTimeoutLabel(),n=!!temporaryChatEnabled,i=["sidebar-chat-title","mobile-chat-title"],
a=["sidebar-chat-temporary-label","mobile-chat-temporary-label"],o=["sidebar-chat-ttl","mobile-chat-\
ttl"];i.forEach(r=>{const c=get(r);c&&(c.textContent=e)}),a.forEach(r=>{const c=get(r);c&&c.classList.
toggle("hidden",!n)}),o.forEach(r=>{const c=get(r);c&&(n&&t?(c.textContent=t,c.classList.remove("hid\
den")):(c.textContent="",c.classList.add("hidden")))})}l(updateCurrentChatHeaderUi,"updateCurrentCha\
tHeaderUi");function setCurrentChatHeaderTitle(e){currentThreadTitle=typeof e=="string"?e:null,updateCurrentChatHeaderUi()}
l(setCurrentChatHeaderTitle,"setCurrentChatHeaderTitle");function applyTemporaryChatRuntimeMeta(e){if(!e||
typeof e!="object")return;Object.prototype.hasOwnProperty.call(e,"timeout_seconds")&&applyTemporaryChatTimeoutSeconds(
e.timeout_seconds);let t=null;const n=Number(e.temp_chat_expires_at);if(Number.isFinite(n)&&n>0)t=Math.
floor(n*1e3);else{const i=Number(e.temp_chat_remaining_seconds);Number.isFinite(i)&&i>=0&&(t=Date.now()+
Math.floor(i*1e3))}t!==null?tempChatExpiresAtMs=t:(e.is_temporary===!1||!temporaryChatEnabled)&&(tempChatExpiresAtMs=
null),updateCurrentChatHeaderUi()}l(applyTemporaryChatRuntimeMeta,"applyTemporaryChatRuntimeMeta");function ensureCurrentChatHeaderTicker(){}
l(ensureCurrentChatHeaderTicker,"ensureCurrentChatHeaderTicker");function normalizeTemporaryChatTimeoutSeconds(e,t=TEMP_CHAT_DEFAULT_TIMEOUT_SECONDS){
let n=Number(e);return Number.isFinite(n)||(n=Number(t)),Number.isFinite(n)||(n=TEMP_CHAT_DEFAULT_TIMEOUT_SECONDS),
n=Math.trunc(n),n<TEMP_CHAT_TIMEOUT_MIN_SECONDS&&(n=TEMP_CHAT_TIMEOUT_MIN_SECONDS),n>TEMP_CHAT_TIMEOUT_MAX_SECONDS&&
(n=TEMP_CHAT_TIMEOUT_MAX_SECONDS),n}l(normalizeTemporaryChatTimeoutSeconds,"normalizeTemporaryChatTi\
meoutSeconds");function updateTemporaryChatDescriptionText(){const e=normalizeTemporaryChatTimeoutSeconds(
temporaryChatTimeoutSeconds),t=`\u3053\u306E\u30DA\u30FC\u30B8\u304C\u975E\u8868\u793A/\u5207\u65AD\u306E\u72B6\u614B\u3067 ${e}\
 \u79D2\u7D4C\u904E\u3059\u308B\u3068\u3001\u3053\u306E\u4E00\u6642\u30C1\u30E3\u30C3\u30C8\u3068\u3053\u306E\u30C1\u30E3\u30C3\u30C8\u3067\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u3057\u305F\u6DFB\u4ED8\u3092\u81EA\u52D5\u524A\u9664\u3057\u307E\u3059\uFF08\u30E9\u30A4\u30D6\u30E9\u30EA\u6DFB\u4ED8\u306F\u9664\u5916\uFF09\u3002`,
n=get("temporary-chat-welcome-desc");n&&(n.textContent=t);const i=get("temporary-chat-container");i&&
(i.title=`\u5207\u65AD\u5F8C ${e} \u79D2\u3067\u3001\u3053\u306E\u30C1\u30E3\u30C3\u30C8\u3068\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u6DFB\u4ED8\u3092\u81EA\u52D5\u524A\u9664`)}
l(updateTemporaryChatDescriptionText,"updateTemporaryChatDescriptionText");function applyTemporaryChatTimeoutSeconds(e){
temporaryChatTimeoutSeconds=normalizeTemporaryChatTimeoutSeconds(e,temporaryChatTimeoutSeconds);const t=get(
"set-temp-chat-timeout-seconds");t&&(t.value=String(temporaryChatTimeoutSeconds)),updateTemporaryChatDescriptionText(),
updateCurrentChatHeaderUi(),temporaryChatEnabled&&ensureTemporaryChatHeartbeat(!1)}l(applyTemporaryChatTimeoutSeconds,
"applyTemporaryChatTimeoutSeconds");function getTemporaryChatHeartbeatIntervalMs(){const e=normalizeTemporaryChatTimeoutSeconds(
temporaryChatTimeoutSeconds),t=Math.floor(e*1e3/3);return Math.max(TEMP_CHAT_HEARTBEAT_MIN_MS,Math.min(
TEMP_CHAT_HEARTBEAT_MAX_MS,t))}l(getTemporaryChatHeartbeatIntervalMs,"getTemporaryChatHeartbeatInter\
valMs");function setTemporaryChatUiState(e){temporaryChatEnabled=!!e;const t=get("enable-temporary-c\
hat");t&&t.checked!==temporaryChatEnabled&&(t.checked=temporaryChatEnabled);const n=get("welcome-def\
ault-content");n&&n.classList.toggle("hidden",temporaryChatEnabled);const i=get("welcome-temporary-c\
ontent");i&&i.classList.toggle("hidden",!temporaryChatEnabled),temporaryChatEnabled||(tempChatExpiresAtMs=
null),updateTemporaryChatDescriptionText(),updateCurrentChatHeaderUi()}l(setTemporaryChatUiState,"se\
tTemporaryChatUiState");function stopTemporaryChatHeartbeat(){tempChatHeartbeatTimer&&(clearInterval(
tempChatHeartbeatTimer),tempChatHeartbeatTimer=null),tempChatHeartbeatIntervalMs=0,tempChatHeartbeatInFlight=
!1}l(stopTemporaryChatHeartbeat,"stopTemporaryChatHeartbeat");function canHeartbeatTemporaryChat(){return!!(temporaryChatEnabled&&
currentThreadId&&document.visibilityState==="visible")}l(canHeartbeatTemporaryChat,"canHeartbeatTemp\
oraryChat");async function sendTemporaryChatHeartbeat(e=!1){if(canHeartbeatTemporaryChat()&&!(tempChatHeartbeatInFlight&&
!e)){tempChatHeartbeatInFlight=!0;try{const t=await apiFetch("/api/temporary_chat/heartbeat",{method:"\
POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({thread_id:currentThreadId,active:!0})}),
n=await t.json().catch(()=>({}));t.ok&&n&&applyTemporaryChatRuntimeMeta(n),t.ok&&n&&n.is_temporary===
!1&&(setTemporaryChatUiState(!1),stopTemporaryChatHeartbeat())}catch{}finally{tempChatHeartbeatInFlight=
!1}}}l(sendTemporaryChatHeartbeat,"sendTemporaryChatHeartbeat");function ensureTemporaryChatHeartbeat(e=!1){
if(!temporaryChatEnabled||!currentThreadId){stopTemporaryChatHeartbeat();return}const t=getTemporaryChatHeartbeatIntervalMs();
(!tempChatHeartbeatTimer||tempChatHeartbeatIntervalMs!==t)&&(tempChatHeartbeatTimer&&clearInterval(tempChatHeartbeatTimer),
tempChatHeartbeatIntervalMs=t,tempChatHeartbeatTimer=setInterval(()=>{sendTemporaryChatHeartbeat(!1)},
tempChatHeartbeatIntervalMs)),e&&sendTemporaryChatHeartbeat(!0)}l(ensureTemporaryChatHeartbeat,"ensu\
reTemporaryChatHeartbeat");async function applyTemporaryChatSetting(e){const t=!!e;if(setTemporaryChatUiState(
t),!currentThreadId)return ensureTemporaryChatHeartbeat(!0),!0;try{const n=await apiFetch(`/api/thre\
ads/${currentThreadId}/settings`,{method:"PUT",headers:{"Content-Type":"application/json"},body:JSON.
stringify({is_temporary:t})}),i=await n.json().catch(()=>({}));if(!n.ok)throw new Error(i&&i.error||
"\u8A2D\u5B9A\u66F4\u65B0\u306B\u5931\u6557\u3057\u307E\u3057\u305F");return setTemporaryChatUiState(
!!(i&&i.is_temporary)),applyTemporaryChatRuntimeMeta(i||{}),ensureTemporaryChatHeartbeat(!0),!0}catch{
return showToast("\u4E00\u6642\u30C1\u30E3\u30C3\u30C8\u8A2D\u5B9A\u306E\u66F4\u65B0\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0),!1}}l(applyTemporaryChatSetting,"applyTemporaryChatSetting");function startNewChat(e={}){
if(playChatTransition("new"),threadLoadSequence++,abortController&&abortController.abort(),cancelEdit(),
modelChosenManually=!1,restoreLatestPromptOptions(),resetUploadState(),stopTemporaryChatHeartbeat(),
setTemporaryChatUiState(!1),currentThreadTitle=null,tempChatExpiresAtMs=null,currentThreadId=null,typeof resetPromptBubbleCollapseState==
"function"&&resetPromptBubbleCollapseState(),renderBranchOrigin(null),allMessages=[],promptHistory=[],
historyIndex=-1,tempPrompt="",threadHasOlderMessages=!1,oldestLoadedMessageId=null,loadingOlderMessages=
!1,currentLeafId=null,currentParentId=null,currentThreadPending=null,typeof window.resetPromptCacheAutoStateForChat==
"function"&&window.resetPromptCacheAutoStateForChat(!0),updateTotalTokenBar(0),typeof window.__refreshAdminThreadEncState==
"function")try{window.__refreshAdminThreadEncState()}catch{}e.skipHistory||history.pushState({},"","\
/"),get("chat-container").innerHTML="",get("welcome-screen").classList.remove("hidden"),updateCurrentChatHeaderUi(),
get("thread-custom-instruction")&&(get("thread-custom-instruction").value=""),get("enable-skills")&&
(get("enable-skills").checked=!0),get("enable-prompt-cache")&&(get("enable-prompt-cache").checked=!1,
updatePromptCacheUi()),e.preserveSkill?activeSkill&&applyActiveSkill(activeSkill):applyActiveSkill(null),
!e.preserveProject&&typeof window.closeProjectView=="function"?window.closeProjectView({skipHistory:!0,
keepWelcome:!0}):e.preserveProject&&typeof window.setActiveProjectContext=="function"&&window.setActiveProjectContext(
e.projectId||(typeof window.getActiveProjectId=="function"?window.getActiveProjectId():null),e.projectName||
""),loadThreads();const t=threadLoadSequence;fetchSettingsSnapshot().then(n=>{if(threadLoadSequence!==
t||currentThreadId||modelChosenManually||e.preserveSkill&&activeSkill)return;const i=n.use_last_chat_settings&&
n.last_model||n.default_model;i&&MODELS.some(a=>a.items.some(o=>o.id===i))&&selectModelById(i)}).catch(
n=>console.warn("Failed to load chat defaults",n)),window.innerWidth<768&&get("overlay").click()}l(startNewChat,
"startNewChat");let threadModalLoadSeq=0;window.openThreadModal=async()=>{if(!currentThreadId)try{const i=await(await apiFetch(
CHAT_CONFIG.urls.handleThreads,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.
stringify({is_temporary:temporaryChatEnabled,project_id:typeof window.getActiveProjectId=="function"?
window.getActiveProjectId():null})})).json();currentThreadId=i.id!==null&&i.id!==void 0?String(i.id):
i.id,setTemporaryChatUiState(!!(i&&i.is_temporary)),setCurrentChatHeaderTitle(i&&i.title),applyTemporaryChatRuntimeMeta(
i||{}),ensureTemporaryChatHeartbeat(!0),history.pushState({},"","/c/"+i.id),loadThreads()}catch{showToast(
"\u30C1\u30E3\u30C3\u30C8\u306E\u4F5C\u6210\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",!0);return}
const e=++threadModalLoadSeq,t=String(currentThreadId);modalThreadId=t,showModal("thread-modal"),location.
pathname!=="/chat-settings"&&history.pushState({modal:"thread"},"","/chat-settings");try{const[n,i]=await Promise.
all([apiFetch(CHAT_CONFIG.urls.handleSettingsQuery),apiFetch(`/api/threads/${t}/settings`)]);if(e!==
threadModalLoadSeq||modalThreadId!==t)return;if(n.ok){const a=await n.json(),o=get("thread-app-globa\
l-sys-prompt-preview");o&&(o.value=a.global_system_prompt_effective||"");const r=get("thread-app-glo\
bal-sys-prompt-preview-status");r&&(a.global_system_prompt_enabled===!1?r.textContent="\u73FE\u5728\u306F\u7121\u52B9\u5316\u3055\u308C\u3066\u3044\u307E\u3059\u3002":
a.global_system_prompt_uses_time_fallback?r.textContent="\u7BA1\u7406\u8005\u8A2D\u5B9A\u304C\u7A7A\u6B04\u306E\u305F\u3081\u3001\u6642\u523B\u306E\u65E2\u5B9A\u30D7\u30ED\u30F3\u30D7\u30C8\u304C\u9069\u7528\u3055\u308C\u3066\u3044\u307E\u3059\u3002":
r.textContent="\u7BA1\u7406\u8005\u304C\u8A2D\u5B9A\u3057\u305F\u5168\u4F53\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\u304C\u9069\u7528\u3055\u308C\u3066\u3044\u307E\u3059\u3002"),
get("thread-global-sys-prompt")&&(get("thread-global-sys-prompt").value=a.system_prompt||""),get("th\
read-global-sys-prompt-enabled")&&(get("thread-global-sys-prompt-enabled").checked=a.system_prompt_enabled!==
!1),get("thread-apply-global-sys-prompt")&&(get("thread-apply-global-sys-prompt").checked=a.apply_global_system_prompt!==
!1),window.ensureThreadAutoSystemPromptCard(),get("thread-apply-auto-sys-prompt-notices")&&(get("thr\
ead-apply-auto-sys-prompt-notices").checked=a.apply_auto_system_prompt_notices!==!1),window.applyAutoSystemPromptConfigToForm(
"thread",a.auto_system_prompt_notices_config||{})}if(i.ok){const a=await i.json();if(e!==threadModalLoadSeq||
modalThreadId!==t)return;const o=get("thread-custom-instruction");o&&(o.value=a.custom_instruction||
"");const r=get("thread-include-global-instruction");r&&(r.checked=a.include_global_instruction!==!1),
typeof window.syncThreadProjectSettingsModal=="function"&&window.syncThreadProjectSettingsModal(a)}}catch{
showToast("\u30C1\u30E3\u30C3\u30C8\u8A2D\u5B9A\u306E\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}},window.closeThreadModal=(e=!1)=>{hideModal("thread-modal"),!e&&location.pathname==="/c\
hat-settings"&&history.back()},get("save-thread-settings-btn").onclick=async()=>{const e=modalThreadId;
if(sendClientDebugLog("info","Save clicked for thread: "+e),!e)return;const t=get("save-thread-setti\
ngs-btn"),n=t?t.textContent:"";t&&(t.disabled=!0,t.textContent="\u4FDD\u5B58\u4E2D...");const i=get(
"thread-custom-instruction"),a=i?i.value:"",o=get("thread-include-global-instruction"),r=o?o.checked:
!0,c=get("thread-include-project-instruction"),d=c?c.checked:!0,u=get("thread-project-select"),m={custom_instruction:a,
include_global_instruction:r,include_project_instruction:d};u&&(m.project_id=u.value||null);const g=get(
"thread-global-sys-prompt"),b=get("thread-global-sys-prompt-enabled");let y=null;try{y=g||b?{system_prompt:g?
g.value:"",system_prompt_enabled:b?b.checked:!0,apply_global_system_prompt:get("thread-apply-global-\
sys-prompt")?get("thread-apply-global-sys-prompt").checked:!0,apply_auto_system_prompt_notices:get("\
thread-apply-auto-sys-prompt-notices")?get("thread-apply-auto-sys-prompt-notices").checked:!0,auto_system_prompt_notices_config:window.
collectAutoSystemPromptConfigFromForm("thread")}:null}catch(v){sendClientDebugLog("error","Payload c\
onstruction failed: "+v.message),showToast("\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0),t&&(t.disabled=!1,t.textContent=n||"\u4FDD\u5B58");return}try{sendClientDebugLog("info",
"Starting PUT request for thread: "+e);const v=await apiFetch(`/api/threads/${e}/settings`,{method:"\
PUT",headers:{"Content-Type":"application/json"},body:JSON.stringify(m)});let k=null;if(v.ok)try{k=await v.
clone().json()}catch{}sendClientDebugLog("info","PUT request finished, status: "+v.status);let _=!0;
if(y){sendClientDebugLog("info","Starting POST request for user settings");const C=await apiFetch(CHAT_CONFIG.
urls.handleSettings,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(y)});
_=C.ok,C.ok&&window.applySavedUserSystemPromptSettings(y),sendClientDebugLog("info","POST request fi\
nished, status: "+C.status)}v.ok&&_?(k&&String(currentThreadId||"")===String(e)&&typeof window.setActiveProjectContext==
"function"&&window.setActiveProjectContext(k.project_id||null,k.project_name||""),typeof window.loadProjects==
"function"&&window.loadProjects(),loadThreads(),window.closeThreadModal(),showToast("\u4FDD\u5B58\u3055\u308C\u307E\u3057\u305F",
"success")):showToast("\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",!0)}catch(v){
sendClientDebugLog("error","Save failed with error: "+v.message),showToast("\u30A8\u30E9\u30FC: "+v.
message,"error",!0)}finally{t&&(t.disabled=!1,t.textContent=n||"\u4FDD\u5B58")}},window.openCompressionModal=
()=>{syncCompressionSettingsUi(),showModal("compression-modal"),location.pathname!=="/compression"&&
history.pushState({modal:"compression"},"","/compression")},window.closeCompressionModal=(e=!1)=>{hideModal(
"compression-modal"),!e&&location.pathname==="/compression"&&history.back()},get("save-compression-s\
ettings-btn").onclick=()=>{const e=get("compression-max-size").value,t=get("compression-max-dim").value,
n=get("compression-output-type").value,i=get("compression-format-only").checked;setCompressionSettings(
e,t,n,i);const a=l((r,c)=>{get(r)&&get(c)&&(get(c).value=get(r).value)},"syncBack");a("modal-gpt-ima\
ge-size","gpt-image-size"),a("modal-gpt-image-quality","gpt-image-quality"),a("modal-gpt-image-compl\
exity","gpt-image-complexity"),a("modal-gpt-image-format","gpt-image-format"),a("modal-gpt-image-com\
pression","gpt-image-compression"),a("modal-gpt-image-frame-count","gpt-image-frame-count"),a("modal\
-gpt-image-frame-duration","gpt-image-frame-duration"),a("modal-gemini-image-task","gemini-image-tas\
k"),a("modal-gemini-image-aspect","gemini-image-aspect"),a("modal-gemini-image-size","gemini-image-s\
ize"),a("modal-gemini-image-background","gemini-image-background"),a("modal-gemini-image-format","ge\
mini-image-format"),a("modal-gemini-image-custom-size","gemini-image-custom-size"),a("modal-gemini-i\
mage-person-generation","gemini-image-person-generation"),a("modal-grok-image-aspect","grok-image-as\
pect"),a("modal-grok-image-resolution","grok-image-resolution"),a("modal-grok-image-quality","grok-i\
mage-quality"),IDEOGRAM_IMAGE_FIELDS.forEach(r=>a(`modal-ideogram-image-${r}`,`ideogram-image-${r}`)),
a("modal-ocr-table-format","ocr-table-format"),a("modal-ocr-pages","ocr-pages");const o=l((r,c)=>{get(
r)&&get(c)&&(get(c).checked=get(r).checked)},"syncBackChk");o("modal-ocr-extract-header","ocr-extrac\
t-header"),o("modal-ocr-extract-footer","ocr-extract-footer"),o("modal-ocr-include-blocks","ocr-incl\
ude-blocks"),o("modal-ocr-include-images","ocr-include-images"),o("modal-gemini-image-search","gemin\
i-image-search"),typeof updateGeminiImageUi=="function"&&updateGeminiImageUi(),window.closeCompressionModal(),
showToast("\u8A2D\u5B9A\u3092\u4FDD\u5B58\u3057\u307E\u3057\u305F","success")};async function deleteSkill(e,t){
e.stopPropagation(),confirm("Delete?")&&(await apiFetch(CHAT_CONFIG.urls.handleSkillItem.replace("0",
t),{method:"DELETE"}),loadSkills())}l(deleteSkill,"deleteSkill");function renameThread(e,t){var g;e.
stopPropagation();const n=get("thread-rename-modal"),i=get("thread-rename-form"),a=get("thread-renam\
e-input"),o=get("thread-rename-save"),r=get("thread-rename-cancel"),c=get("thread-rename-error"),d=e.
currentTarget;a.value=((g=d.closest("[data-thread-id]"))==null?void 0:g.dataset.threadTitle)||"",c.textContent=
"",o.disabled=!1;let u=!1;const m=l(()=>{u||(hideModal("thread-rename-modal"),d.focus())},"close");r.
onclick=m,n.onclick=b=>{b.target===n&&m()},n.onkeydown=b=>{b.key==="Escape"&&(b.preventDefault(),b.stopPropagation(),
m()),b.key==="Tab"&&(b.shiftKey&&document.activeElement===a?(b.preventDefault(),r.focus()):!b.shiftKey&&
document.activeElement===r&&(b.preventDefault(),a.focus()))},i.onsubmit=async b=>{b.preventDefault();
const y=a.value.trim();if(u||!y){y||a.focus();return}u=!0,o.disabled=!0,r.disabled=!0;try{const v=await apiFetch(
CHAT_CONFIG.urls.updateTitle.replace("0",t),{method:"PUT",headers:{"Content-Type":"application/json"},
body:JSON.stringify({title:y})}),k=await v.json();if(!v.ok)throw new Error("rename failed");currentThreadId===
String(t)&&setCurrentChatHeaderTitle(k.title||y),u=!1,m(),loadThreads(),typeof window.refreshViewingProjectThreads==
"function"&&window.refreshViewingProjectThreads()}catch{c.textContent="\u540D\u524D\u306E\u5909\u66F4\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002\u3082\u3046\u4E00\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044\u3002"}finally{
u=!1,o.disabled=!1,r.disabled=!1}},r.disabled=!1,showModal("thread-rename-modal"),a.focus()}l(renameThread,
"renameThread");async function deleteThread(e,t){e.stopPropagation(),confirm("Delete?")&&(await apiFetch(
CHAT_CONFIG.urls.handleThreadItem.replace("0",t),{method:"DELETE"}),currentThreadId===t?startNewChat():
loadThreads())}l(deleteThread,"deleteThread");async function deleteMessage(e,t,n={}){const i=n&&n.scope===
"following"?"following":"single";if(!t&&!confirm(i==="following"?"\u3053\u306E\u30E1\u30C3\u30BB\u30FC\u30B8\u3068\u4EE5\u964D\u306E\u5C65\u6B74\u3092\u3059\u3079\u3066\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F":
"\u3053\u306E\u30E1\u30C3\u30BB\u30FC\u30B8\u3092\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F"))return;
const o=CHAT_CONFIG.urls.deleteMessage.replace("0",e)+`?scope=${encodeURIComponent(i)}`;await apiFetch(
o,{method:"DELETE"}),loadMessages(currentThreadId)}l(deleteMessage,"deleteMessage");let activePdfPrintFrame=null;
const PDF_IMAGE_EXTS=new Set(["jpg","jpeg","png","webp","gif","bmp","avif","svg"]),PDF_PRINT_ROUTE=CHAT_CONFIG.
urls.exportThreadPdf,pdfEscapeAttr=l(e=>escapeHtml(e==null?"":String(e)),"pdfEscapeAttr"),pdfFormatTimestamp=l(
e=>{if(!e)return"";try{const t=new Date(e);return Number.isNaN(t.getTime())?String(e):new Intl.DateTimeFormat(
"ja-JP",{year:"numeric",month:"2-digit",day:"2-digit",hour:"2-digit",minute:"2-digit",second:"2-digi\
t"}).format(t)}catch{return String(e)}},"pdfFormatTimestamp"),pdfNormalizeAttachmentPath=l(e=>{if(!e)
return"";let t=String(e).trim();if(!t)return"";try{t.includes("://")&&(t=new URL(t,window.location.origin).
pathname||"")}catch{}t.includes("?")&&(t=t.split("?",1)[0]),t.includes("#")&&(t=t.split("#",1)[0]),t=
t.replace(/^\/+/,""),t.startsWith("files/")&&(t=t.slice(6));try{t=decodeURIComponent(t)}catch{}return t},
"pdfNormalizeAttachmentPath"),buildPdfAttachmentUrl=l(e=>{const t=pdfNormalizeAttachmentPath(e);return t?
`${window.location.origin}/files/${encodeURI(t)}`:""},"buildPdfAttachmentUrl"),buildPdfAttachmentPreviewUrl=l(
e=>{const t=pdfNormalizeAttachmentPath(e);return t?`${window.location.origin}/${PDF_IMAGE_EXTS.has((t.
split(".").pop()||"").toLowerCase())?"files/thumb/":"files/"}${encodeURI(t)}`:""},"buildPdfAttachmen\
tPreviewUrl"),buildPdfMessageAttachments=l(e=>(Array.isArray(e&&e.attachments)?e.attachments:[]).map(
n=>{const i=pdfNormalizeAttachmentPath(n&&n.path?n.path:n);if(!i)return null;const a=n&&n.filename?n.
filename:i.split("/").pop(),o=n&&n.source?String(n.source):"attachment",r=!!(n&&n.is_image),c=n&&n.url?
n.url:buildPdfAttachmentUrl(i),d=n&&n.preview_url?n.preview_url:buildPdfAttachmentPreviewUrl(i);return{
path:i,filename:a,source:o,isImage:r,url:c,previewUrl:d}}).filter(Boolean),"buildPdfMessageAttachmen\
ts"),buildPdfDocumentHtml=l(e=>{const t=e&&e.thread?e.thread:{},n=Array.isArray(e&&e.messages)?e.messages:
[],a=n.some(d=>maybeNeedsMathJax(d.content)||maybeNeedsMathJax(d.thought_text))?`
        <script src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js" id="MathJax-script" as\
ync data-cfasync="false"><\/script>`:"",o=t.title||"AI Chat",r=[{label:"Exported At",value:pdfFormatTimestamp(
e&&e.generated_at)},{label:"Leaf Message",value:e&&e.leaf_id?`#${e.leaf_id}`:"none"},{label:"Message\
s",value:String(n.length)},{label:"Version",value:`AI Playground ${appVersion}`}],c=n.map(d=>{const u=d.
role==="user",m=d.quote_text?`<div class="quote"><strong>Quote</strong><br>${escapeHtml(d.quote_text)}\
</div>`:"",g=d.thought_text?`<div class="thought">${escapeHtml(d.thought_text)}</div>`:"",b=!u&&typeof window.
buildMathStepsPdfHtml=="function"?window.buildMathStepsPdfHtml(d.content||"",d.math_steps_state):"",
y=u?`<div class="content" style="white-space: pre-wrap;">${escapeHtml(d.content||"")}</div>`:`<div c\
lass="content">${b||sanitizeMarkdownHtml(d.content||"")}</div>`,v=buildPdfMessageAttachments(d),k=v.
length?`<div class="attachments">${v.map(L=>L.isImage?`<div class="attachment"><img src="${pdfEscapeAttr(
L.previewUrl)}" alt="${pdfEscapeAttr(L.filename)}"><div class="file-caption">${pdfEscapeAttr(L.filename)}\
</div></div>`:`<div class="attachment"><a class="file" href="${pdfEscapeAttr(L.url)}" target="_blank\
" rel="noreferrer noopener"><span class="file-icon">\u{1F4C4}</span><span><span class="file-name">${pdfEscapeAttr(
L.filename)}</span><span class="file-source">${pdfEscapeAttr(L.source)}</span></span></a></div>`).join(
"")}</div>`:"",_=[];d.model&&!u&&_.push(d.model),d.tokens!==null&&d.tokens!==void 0&&_.push(`tokens:${d.
tokens}`),d.tokens_in!==null&&d.tokens_in!==void 0&&_.push(`in:${d.tokens_in}`),d.tokens_out!==null&&
d.tokens_out!==void 0&&_.push(`out:${d.tokens_out}`),d.tokens_thought!==null&&d.tokens_thought!==void 0&&
_.push(`thought:${d.tokens_thought}`),d.is_encrypted&&_.push("encrypted"),d.parent_id!==null&&d.parent_id!==
void 0&&_.push(`parent:#${d.parent_id}`);const C=_.length?`<div class="message-meta">${pdfEscapeAttr(
_.join(" \u2022 "))}</div>`:"";return`
                    <article class="message ${u?"user":"ai"}">
                        <div class="message-head">
                            <div class="message-role" style="color:${u?"var(--user)":"var(--ai)"}"><\
span class="dot"></span><span>${u?"User":"Assistant"}</span></div>
                            <div class="message-time">${pdfEscapeAttr(pdfFormatTimestamp(d.timestamp))}\
</div>
                        </div>
                        <div class="message-body">
                            ${m}
                            ${y}
                            ${g}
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
        .math-steps-sections { display: flex; flex-direction: column; gap: 8px; }
        .math-steps-sec { padding: 8px 11px; border-radius: 10px; border: 1px solid rgba(148,163,184\
,0.3); border-left-width: 3px; background: #f8fafc; }
        .math-steps-sec-calc { border-color: rgba(13,148,136,0.35); border-left-color: #0f766e; back\
ground: rgba(13,148,136,0.06); }
        .math-steps-sec-answer { border-color: rgba(16,185,129,0.4); border-left-color: #059669; bac\
kground: rgba(16,185,129,0.07); }
        .math-steps-sec-head { font-size: 11px; font-weight: 800; margin-bottom: 4px; color: #475569\
; }
        .math-steps-sec-calc .math-steps-sec-head { color: #0f766e; }
        .math-steps-sec-answer .math-steps-sec-head { color: #047857; }
        .math-steps-sec-body > :first-child { margin-top: 0; }
        .math-steps-sec-body > :last-child { margin-bottom: 0; }
        .mathsvg-render, .mathcalc-render { display:block; text-align:center; margin: 10px 0; }
        .mathsvg-render img, .mathcalc-render img { max-width:100%; height:auto; border-radius:12px;\
 border:1px solid rgba(148,163,184,0.28); }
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
        ${r.map(d=>`<div class="meta-card"><div class="meta-label">${pdfEscapeAttr(d.label)}</div><d\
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
o.style.height="1px",o.style.opacity="0",o.style.pointerEvents="none",o.style.border="0";let r=null;
const c=l(()=>{r&&(clearTimeout(r),r=null),t&&t.remove(),(activePdfPrintFrame===o||activePdfPrintFrame===
e)&&(activePdfPrintFrame=null);try{o.parentNode&&o.parentNode.removeChild(o)}catch{}},"cleanup");r=setTimeout(
()=>{activePdfPrintFrame===o&&(console.log("PDF print cleanup fallback triggered"),c())},6e4),o.onload=
async()=>{try{const m=o.contentDocument,g=o.contentWindow;if(!m||!g){c(),showToast("PDF\u5370\u5237\u30E2\u30FC\u30C0\u30EB\u306E\u6E96\u5099\u306B\u5931\u6557\u3057\
\u307E\u3057\u305F","error",!0);return}if(t.update(40),(Array.isArray(a&&a.messages)?a.messages:[]).
some(C=>maybeNeedsMathJax(C.content)||maybeNeedsMathJax(C.thought_text))&&(g.MathJax={tex:{inlineMath:[
["\\(","\\)"],["$","$"]],displayMath:[["$$","$$"],["\\[","\\]"]],processEscapes:!0},options:{ignoreHtmlClass:"\
tex2jax_ignore|mathjax_ignore",processHtmlClass:"tex2jax_process|mathjax_process"},startup:{typeset:!1}}),
t.update(50),m.fonts&&m.fonts.ready)try{await m.fonts.ready}catch{}t.update(60);const v=Array.from(m.
images||[]),k=Promise.all(v.map(C=>C.complete?Promise.resolve():new Promise(L=>{C.addEventListener("\
load",L,{once:!0}),C.addEventListener("error",L,{once:!0})})));if(await Promise.race([k,new Promise(
C=>setTimeout(C,5e3))]),t.update(80),m.getElementById("MathJax-script")){let C=0;for(;C<100&&(!g.MathJax||
typeof g.MathJax.typesetPromise!="function");)await new Promise(L=>setTimeout(L,50)),C++;if(g.MathJax&&
typeof g.MathJax.typesetPromise=="function")try{await g.MathJax.typesetPromise()}catch(L){console.error(
"PDF MathJax typeset failed",L)}}t.update(95),setTimeout(()=>{try{g.focus(),g.addEventListener("afte\
rprint",()=>{c()},{once:!0}),t.update(100),setTimeout(()=>{t&&t.remove()},1e3),g.print()}catch{c(),showToast(
"PDF\u5370\u5237\u30E2\u30FC\u30C0\u30EB\u3092\u958B\u3051\u307E\u305B\u3093\u3067\u3057\u305F","err\
or",!0)}},100)}catch{c(),showToast("PDF\u5370\u5237\u30E2\u30FC\u30C0\u30EB\u306E\u6E96\u5099\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}};const d=buildPdfDocumentHtml(a),u=new Blob([d],{type:"text/html"});o.src=URL.createObjectURL(
u),document.body.appendChild(o)}catch{t&&t.remove(),activePdfPrintFrame=null,showToast("PDF\u51FA\u529B\u4E2D\u306B\u30A8\u30E9\u30FC\u304C\u767A\
\u751F\u3057\u307E\u3057\u305F","error",!0)}}l(openThreadPdfPrintDialog,"openThreadPdfPrintDialog");
function exportCurrentThreadPdf(){openThreadPdfPrintDialog().catch(()=>{showToast("PDF\u51FA\u529B\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)})}l(exportCurrentThreadPdf,"exportCurrentThreadPdf"),window.regenerateMessage=e=>{const t=allMessages.
find(n=>n.id==e);if(!t||!t.parent_id){showToast("\u518D\u751F\u6210\u3067\u304D\u308B\u30E1\u30C3\u30BB\u30FC\u30B8\u304C\u898B\u3064\u304B\u308A\u307E\u305B\u3093",
"error",!0);return}beginEditMessage(t.parent_id,!0)};function getLibSortOrder(){const e=get("lib-sor\
t");let t=e?e.value:"";return t||(t=localStorage.getItem(LIB_SORT_KEY)||"newest"),e&&e.value!==t&&(e.
value=t),t||"newest"}l(getLibSortOrder,"getLibSortOrder");function sortLibraryFiles(e){const t=getLibSortOrder(),
n=Array.isArray(e)?e.slice():[],i=new Intl.Collator("ja",{numeric:!0,sensitivity:"base"}),a=l((d,u)=>i.
compare(d.filename||"",u.filename||""),"nameAsc"),o=l((d,u)=>i.compare(u.filename||"",d.filename||""),
"nameDesc"),r=l((d,u)=>(Number(u.ts)||0)-(Number(d.ts)||0),"tsDesc"),c=l((d,u)=>(Number(d.ts)||0)-(Number(
u.ts)||0),"tsAsc");return t==="name_asc"?n.sort((d,u)=>a(d,u)||r(d,u)):t==="name_desc"?n.sort((d,u)=>o(
d,u)||r(d,u)):t==="oldest"?n.sort((d,u)=>c(d,u)||a(d,u)):n.sort((d,u)=>r(d,u)||a(d,u)),n}l(sortLibraryFiles,
"sortLibraryFiles");function getLibSearchQuery(){const e=lib.searchQuery||(get("lib-search")?get("li\
b-search").value:"")||"";return String(e).trim().toLocaleLowerCase()}l(getLibSearchQuery,"getLibSear\
chQuery");function updateLibraryLoadMoreUi(){const e=get("lib-load-more-btn");e&&(e.hidden=!lib.hasMore||
!!lib.loading,e.disabled=!!lib.loading)}l(updateLibraryLoadMoreUi,"updateLibraryLoadMoreUi");function updateLibFavoriteFilterUi(){
const e=get("lib-favorite-filter-btn");if(!e)return;const t=!!lib.favoritesOnly;e.classList.toggle("\
is-active",t),e.setAttribute("aria-pressed",t?"true":"false");const n=e.querySelector("i");n&&(n.className=
t?"fas fa-star":"far fa-star")}l(updateLibFavoriteFilterUi,"updateLibFavoriteFilterUi");function fileNameForSearch(e){
return String(e&&e.filename||"").toLocaleLowerCase()}l(fileNameForSearch,"fileNameForSearch");function renderLibraryGrid(e=null){
const t=get("lib-grid");if(!t)return;updateLibFavoriteFilterUi(),updateLibraryLoadMoreUi();const n=Array.
isArray(e);if(n){const u=t.querySelector(".lib-empty-state");u&&u.remove()}else t.innerHTML="";if(!lib.
files||!lib.files.length){if(n)return;t.innerHTML='<div class="lib-empty-state"><div class="lib-empt\
y-icon"><i class="fas fa-folder"></i></div><p class="lib-empty-title">\u30D5\u30A1\u30A4\u30EB\u304C\u307E\u3060\u3042\u308A\u307E\u305B\u3093</p><p class="lib-\
empty-sub">\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u3057\u305F\u30D5\u30A1\u30A4\u30EB\u304C\u3053\u3053\u306B\u8868\u793A\u3055\u308C\u307E\u3059\u3002</p></div>';
const u=get("lib-total-count");u&&(u.innerText="0 files");return}const i=sortLibraryFiles(lib.files),
a=getLibSearchQuery(),o=i.filter(u=>lib.favoritesOnly&&!u.is_favorite?!1:!a||fileNameForSearch(u).includes(
a)),r=get("lib-total-count");if(r){const u=Number(lib.totalCount)||lib.files.length;lib.hasMore||a||
lib.favoritesOnly?r.innerText=`${lib.files.length} / ${u} files`:r.innerText=`${u} files`}if(!o.length){
if(n)return;const u=lib.favoritesOnly&&!a?"fa-star":"fa-search",m=lib.favoritesOnly&&!a?"\u304A\u6C17\u306B\u5165\u308A\u304C\u3042\u308A\u307E\u305B\u3093":
"\u4E00\u81F4\u3059\u308B\u30D5\u30A1\u30A4\u30EB\u304C\u3042\u308A\u307E\u305B\u3093",g=lib.favoritesOnly&&
!a?"\u30D5\u30A1\u30A4\u30EB\u306E\u661F\u30DC\u30BF\u30F3\u304B\u3089\u304A\u6C17\u306B\u5165\u308A\u306B\u8FFD\u52A0\u3067\u304D\u307E\u3059\u3002":
"\u691C\u7D22\u6761\u4EF6\u3084\u4E26\u3073\u9806\u3092\u5909\u66F4\u3057\u3066\u304F\u3060\u3055\u3044\u3002";
t.innerHTML=`<div class="lib-empty-state"><div class="lib-empty-icon"><i class="fas ${u}"></i></div>\
<p class="lib-empty-title">${m}</p><p class="lib-empty-sub">${g}</p></div>`;return}let c=0;(n?sortLibraryFiles(
e).filter(u=>lib.favoritesOnly&&!u.is_favorite?!1:!a||fileNameForSearch(u).includes(a)):o).forEach(u=>{
try{const m=renderLibraryItem(u,c++);t.appendChild(m)}catch{}})}l(renderLibraryGrid,"renderLibraryGr\
id");function openLibraryImage(e){if(!lib.files)return;const t=sortLibraryFiles(lib.files),n=getLibSearchQuery(),
a=(n?t.filter(m=>fileNameForSearch(m).includes(n)):t).filter(m=>m.type==="image"),o=lib.favoritesOnly?
a.filter(m=>m.is_favorite):a;if(!o.length)return;const r=new Map,c=get("lib-grid");c&&c.querySelectorAll(
".library-thumb-card").forEach(m=>{const g=m.dataset&&m.dataset.filepath,b=m.querySelector(".library\
-thumb-media");g&&b&&r.set(g,b)});const d=o.map(m=>({url:m.url,filename:m.filename||m.original_filename||
m.url.split("/").pop(),element:r.get(m.filepath)||null}));let u=d.findIndex(m=>m.url===e.url);u===-1&&
(u=0),openViewerWithItems(d,u)}l(openLibraryImage,"openLibraryImage");function libraryFileIcon(e){const t={
pdf:"fa-file-pdf",image:"fa-image",file:"fa-file"},n=String(e||"").toLowerCase();return n==="pdf"?t.
pdf:["png","jpg","jpeg","gif","webp","bmp","svg","heic"].includes(n)?t.image:t.file}l(libraryFileIcon,
"libraryFileIcon");function renderLibraryItem(e,t=0){const n=document.createElement("div");n.className=
"library-thumb-card",t!=null&&(n.style.animationDelay=`${Math.min(t*.035,.45)}s`);const i=e.thumbnail_url||
e.thumb_url||e.url,a=String(e.ext||(e.filename||"").split(".").pop()||"").toLowerCase(),o=e.type==="\
image"?`<img src="${escapeHtml(i)}" alt="${escapeHtml(e.filename)}" loading="lazy" decoding="async" \
class="library-thumb-media">`:`<div class="library-thumb-file"><div class="lib-file-icon"><i class="\
fas ${libraryFileIcon(a)}"></i></div><span class="lib-file-badge">${escapeHtml(a?a.toUpperCase():"FI\
LE")}</span></div>`,r=`<div class="lib-overlay"><a href="${escapeHtml(e.url)}" download="${escapeHtml(
e.filename)}" class="lib-overlay-btn" onclick="event.stopPropagation()" title="\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9"><i class="fas\
 fa-download"></i></a></div>`,c=e.is_favorite?" is-favorite":"",d=e.is_favorite?"fas fa-star":"far f\
a-star",u=e.is_favorite?"\u304A\u6C17\u306B\u5165\u308A\u304B\u3089\u5916\u3059":"\u304A\u6C17\u306B\u5165\u308A\u306B\u8FFD\u52A0",
m=`<div class="lib-thumb-actions"><button class="lib-favorite-btn lib-action-circle${c}" title="${u}\
" aria-label="${u}" aria-pressed="${e.is_favorite?"true":"false"}"><i class="${d}"></i></button><but\
ton class="lib-open-btn lib-action-circle" title="\u958B\u304F"><i class="fas fa-eye"></i></button><button cla\
ss="lib-del-btn lib-action-circle lib-del" title="\u524A\u9664"><i class="fas fa-trash"></i></button></div>`,
g=`<div class="lib-thumb-bar"><span class="lib-thumb-name" title="${escapeHtml(e.filename)}">${escapeHtml(
e.filename)}</span></div>`;n.innerHTML=`<div class="lib-thumb-media-wrap">${o}</div>${r}${m}${g}`,n.
dataset.filepath=e.filepath,n.addEventListener("mousedown",k=>{k.shiftKey&&k.preventDefault()}),n.onclick=
k=>{if(k&&k.shiftKey&&lib.anchorPath&&lib.anchorPath!==e.filepath){const _=Array.from(n.parentNode?n.
parentNode.querySelectorAll(".library-thumb-card"):[]),C=_.findIndex(F=>F.dataset.filepath===lib.anchorPath),
L=_.indexOf(n);if(C!==-1&&L!==-1){const F=Math.min(C,L),B=Math.max(C,L);for(let N=F;N<=B;N++){const P=_[N].
dataset.filepath;P&&(lib.selected.add(P),_[N].classList.add("is-selected"))}try{const N=window.getSelection&&
window.getSelection();N&&N.removeAllRanges()}catch{}window.updateLibSelectionUi();return}}lib.anchorPath=
e.filepath,lib.selected.has(e.filepath)?(lib.selected.delete(e.filepath),n.classList.remove("is-sele\
cted")):(lib.selected.add(e.filepath),n.classList.add("is-selected")),window.updateLibSelectionUi()},
lib.selected&&lib.selected.has(e.filepath)&&n.classList.add("is-selected"),n.querySelectorAll(".lib-\
open-btn").forEach(k=>{k.onclick=_=>{_.stopPropagation(),e.type==="image"?openLibraryImage(e):openFileViewer(
e.url,e.filename)}});const y=n.querySelector(".lib-del-btn");y&&(y.onclick=async k=>{k.stopPropagation(),
await deleteSingleLibraryFile(e.filepath,n)});const v=n.querySelector(".lib-favorite-btn");return v&&
(v.onclick=async k=>{k.stopPropagation(),v.disabled=!0;try{const _=await apiFetch(CHAT_CONFIG.urls.toggleFileFavorite,
{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({filepath:e.filepath})}),
C=await _.json().catch(()=>({}));if(!_.ok||typeof C.is_favorite!="boolean")throw new Error(C.error||
"favorite update failed");e.is_favorite=C.is_favorite,renderLibraryGrid(),showToast(C.is_favorite?"\u304A\
\u6C17\u306B\u5165\u308A\u306B\u8FFD\u52A0\u3057\u307E\u3057\u305F":"\u304A\u6C17\u306B\u5165\u308A\u304B\u3089\u5916\u3057\u307E\u3057\u305F",
"success")}catch{showToast("\u304A\u6C17\u306B\u5165\u308A\u306E\u66F4\u65B0\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0),v.disabled=!1}}),n}l(renderLibraryItem,"renderLibraryItem");function renderLibrarySkeleton(e){
if(e){e.innerHTML="";for(let t=0;t<12;t++){const n=document.createElement("div");n.className="lib-sk\
eleton-card",n.style.animationDelay=`${Math.min(t*.04,.5)}s`,n.innerHTML='<div class="lib-skeleton-t\
humb"></div><div class="lib-skeleton-bar"><span class="lib-skeleton-line" style="width:78%"></span><\
span class="lib-skeleton-line" style="width:45%"></span></div>',e.appendChild(n)}}}l(renderLibrarySkeleton,
"renderLibrarySkeleton");function addLibraryFileFromPath(e){if(!e||(lib.fileSet||(lib.fileSet=new Set),
lib.fileSet.has(e)))return;const t=e.split("/").pop()||e,n=(t.split(".").pop()||"").toLowerCase(),i=[
"png","jpg","jpeg","webp","gif"].includes(n)?"image":"file",a=FILE_BASE_URL+e,o=i==="image"?FILE_THUMB_BASE_URL+
e:null,r={filename:t,original_filename:t,filepath:e,url:a,thumbnail_url:o,type:i,ext:n,ts:Math.floor(
Date.now()/1e3)};setAttachmentNameForPath(e,t),lib.fileSet.add(e),lib.files||(lib.files=[]),lib.files.
unshift(r),get("lib-grid")&&lib.modal&&lib.modal.classList.contains("modal-open")&&renderLibraryGrid()}
l(addLibraryFileFromPath,"addLibraryFileFromPath");async function renameSelectedLibraryFile(){if(!lib.
selected||lib.selected.size!==1)return;const e=Array.from(lib.selected)[0],t=(lib.files||[]).find(o=>o.
filepath===e),n=t&&t.filename||e.split("/").pop()||e,i=prompt("\u65B0\u3057\u3044\u30D5\u30A1\u30A4\u30EB\u540D\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
n);if(i===null)return;const a=(i||"").trim();if(!a){showToast("\u30D5\u30A1\u30A4\u30EB\u540D\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}try{const o=await apiFetch(CHAT_CONFIG.urls.renameLibraryFile,{method:"POST",headers:{
"Content-Type":"application/json"},body:JSON.stringify({filepath:e,filename:a})}),r=await o.json().catch(
()=>({}));if(!o.ok){showToast(r.error||"\u540D\u524D\u5909\u66F4\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0);return}t&&(t.filename=r.filename||a,setAttachmentNameForPath(e,t.filename));const c=get(
"upload-list");c&&c.querySelectorAll("[data-filename]").forEach(d=>{d.getAttribute("data-filename")===
e&&setRowAttachmentName(d,t?t.filename:r.filename||a)}),renderLibraryGrid(),window.updateLibSelectionUi(),
showToast("\u30D5\u30A1\u30A4\u30EB\u540D\u3092\u5909\u66F4\u3057\u307E\u3057\u305F","success")}catch{
showToast("\u540D\u524D\u5909\u66F4\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",!0)}}l(renameSelectedLibraryFile,
"renameSelectedLibraryFile");async function deleteSingleLibraryFile(e,t){if(e&&confirm("\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F"))
try{await apiFetch(CHAT_CONFIG.urls.deleteFilesBatch,{method:"POST",headers:{"Content-Type":"applica\
tion/json"},body:JSON.stringify({filenames:[e]})}),t&&t.parentNode&&t.remove(),lib.files&&(lib.files=
lib.files.filter(n=>n.filepath!==e)),lib.fileSet&&lib.fileSet.delete(e),lib.selected.delete(e),renderLibraryGrid(),
window.updateLibSelectionUi()}catch{showToast("\u524A\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}}l(deleteSingleLibraryFile,"deleteSingleLibraryFile");function closeFileUsageModal(){hideModal(
"lib-usage-modal")}l(closeFileUsageModal,"closeFileUsageModal"),window.closeFileUsageModal=closeFileUsageModal;
async function showSelectedFileUsage(){if(!lib.selected||lib.selected.size!==1)return;const e=Array.
from(lib.selected)[0],t=(lib.files||[]).find(a=>a&&a.filepath===e),n=get("lib-usage-title"),i=get("l\
ib-usage-list");if(i){n&&(n.textContent=t&&(t.filename||t.original_filename)||e.split("/").pop()||e),
i.innerHTML='<div class="text-sm text-gray-400 text-center py-8"><i class="fas fa-spinner fa-spin mr\
-2"></i>\u8AAD\u307F\u8FBC\u307F\u4E2D\u2026</div>',showModal("lib-usage-modal");try{const a=new URL(
CHAT_CONFIG.urls.getFileUsageChats,window.location.origin);a.searchParams.set("filepath",e);const o=await apiFetch(
a.toString(),{cache:"no-store",headers:{Accept:"application/json"}}),r=await o.json().catch(()=>({}));
if(!o.ok)throw new Error(r.error||`HTTP ${o.status}`);const c=Array.isArray(r.chats)?r.chats:[];if(!c.
length){i.innerHTML='<div class="text-sm text-gray-400 text-center py-8"><i class="fas fa-comment-do\
ts text-xl mb-2 block"></i>\u3053\u306E\u30D5\u30A1\u30A4\u30EB\u3092\u4F7F\u7528\u3057\u3066\u3044\u308B\u30C1\u30E3\u30C3\u30C8\u306F\u3042\u308A\u307E\u305B\u3093\u3002</div>';
return}if(i.innerHTML="",c.forEach(d=>{const u=document.createElement("div");u.className="flex items\
-center gap-3 rounded-lg border border-gray-700 bg-gray-800/70 p-3";const m=d.updated_at?new Date(d.
updated_at).toLocaleString():"";u.innerHTML=`<div class="min-w-0 flex-1"><div class="text-sm text-gr\
ay-200 truncate" title="${escapeHtml(d.title||"")}">${escapeHtml(d.title||"\u65B0\u3057\u3044\u30C1\u30E3\u30C3\u30C8")}\
</div><div class="text-[11px] text-gray-500 mt-1">${escapeHtml(m)}</div></div><button type="button" \
class="lib-action-btn lib-btn-accent shrink-0"><i class="fas fa-folder"></i><span>\u958B\u304F</span></button>`;
const g=u.querySelector("button");g&&(g.onclick=async()=>{closeFileUsageModal(),window.closeLibModal&&
window.closeLibModal(!0),await loadMessages(String(d.id))}),i.appendChild(u)}),r.has_more){const d=document.
createElement("p");d.className="text-[11px] text-gray-500 text-center pt-2",d.textContent="\u8868\u793A\u3067\u304D\u308B\u30C1\u30E3\u30C3\u30C8\
\u306F\u6700\u5927100\u4EF6\u3067\u3059\u3002",i.appendChild(d)}}catch{i.innerHTML='<div class="text\
-sm text-red-300 text-center py-8"><i class="fas fa-exclamation-triangle mr-2"></i>\u4F7F\u7528\u30C1\u30E3\u30C3\u30C8\u306E\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002\
</div>'}}}l(showSelectedFileUsage,"showSelectedFileUsage");async function loadLibraryFiles(e=!1){const t=get(
"lib-grid"),n=get("lib-load-more-btn");if(lib.loading||e&&!lib.hasMore)return;lib.loading=!0,e||(lib.
nextOffset=0,lib.totalCount=0,lib.hasMore=!1),e||renderLibrarySkeleton(t);let i=null;const a=CHAT_CONFIG.
urls.getFilesLib;let o=null,r=!1;try{const d=getLibSortOrder(),u=getLibSearchQuery(),m=e?lib.nextOffset:
0,g=new URLSearchParams({limit:String(LIBRARY_PAGE_SIZE),offset:String(m),sort:d,q:u,favorites_only:lib.
favoritesOnly?"1":"0"}),b=await apiFetch(a+"?"+g.toString(),{cache:"no-store",headers:{Accept:"appli\
cation/json"}});if(!b.ok)throw new Error("HTTP "+b.status);o=await b.json(),r=!0}catch(d){i=d}if(!r){
console.error("Library load failed:",i),!e&&t?t.innerHTML='<div class="lib-empty-state"><div class="\
lib-empty-icon"><i class="fas fa-exclamation-triangle"></i></div><p class="lib-empty-title">\u30E9\u30A4\u30D6\u30E9\u30EA\u306E\u8AAD\u307F\
\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F</p><p class="lib-empty-sub">\u901A\u4FE1\u72B6\u6CC1\u3092\u78BA\u8A8D\u3057\u3066\u6642\u9593\u3092\u304A\u3044\u3066\u518D\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044\u3002</p></div>':
e&&showToast("\u8FFD\u52A0\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002\u3082\u3046\u4E00\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044\u3002",
"error",!0),lib.loading=!1,n&&(n.disabled=!1,n.hidden=!lib.hasMore);return}let c=Array.isArray(o)?o:
o&&Array.isArray(o.files)?o.files:[];o&&!Array.isArray(o)&&(lib.totalCount=Number(o.total)||0,lib.hasMore=
!!o.has_more,lib.nextOffset=(Number(o.offset)||0)+(Number(o.limit)||c.length));try{const d=FILE_BASE_URL,
u=FILE_THUMB_BASE_URL,m=new Set(c.map(b=>b&&b.filepath).filter(Boolean));(!e&&Array.isArray(currentImageUrls)?
currentImageUrls:[]).forEach(b=>{if(c.length>=LIBRARY_PAGE_SIZE||!b||m.has(b))return;const y=getAttachmentNameForPath(
b)||b.split("/").pop()||b,v=(y.split(".").pop()||"").toLowerCase(),k=["png","jpg","jpeg","webp","gif"].
includes(v)?"image":"file",_=k==="image"?u+b:null;c.unshift({filename:y,original_filename:y,filepath:b,
url:d+b,thumbnail_url:_,type:k,ext:v,is_favorite:!1,ts:Math.floor(Date.now()/1e3)}),m.add(b)})}catch{}
try{lib.selected||(lib.selected=new Set),e||lib.selected.clear();const d=c.filter(m=>m&&m.filepath&&
m.url);let u=[];if(e){const m=new Set(lib.files.map(g=>g.filepath));u=d.filter(g=>!m.has(g.filepath)),
lib.files.push(...u)}else lib.files=d;lib.files.forEach(m=>{m&&m.filepath&&setAttachmentNameForPath(
m.filepath,m.filename||m.original_filename||"")}),lib.fileSet=new Set(lib.files.map(m=>m.filepath)),
lib.totalCount||(lib.totalCount=lib.files.length),window.updateLibSelectionUi(),renderLibraryGrid(e?
u:null)}catch(d){i=i||d}i&&t&&(console.error("Library load failed:",i),e?showToast("\u8FFD\u52A0\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002\u3082\u3046\
\u4E00\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044\u3002","error",!0):t.innerHTML='<div class="l\
ib-empty-state"><div class="lib-empty-icon"><i class="fas fa-exclamation-triangle"></i></div><p clas\
s="lib-empty-title">\u30E9\u30A4\u30D6\u30E9\u30EA\u306E\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F</p><p class="lib-empty-sub">\u901A\u4FE1\u72B6\u6CC1\u3092\u78BA\u8A8D\u3057\u3066\u6642\u9593\u3092\u304A\u3044\u3066\u518D\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044\u3002</p></div\
>'),lib.loading=!1,n&&(n.disabled=!1,n.hidden=!lib.hasMore)}l(loadLibraryFiles,"loadLibraryFiles");async function deleteSelectedFiles(){
if(confirm("\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F"))try{await apiFetch(CHAT_CONFIG.urls.deleteFilesBatch,
{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({filenames:Array.from(
lib.selected)})}),loadLibraryFiles()}catch{alert("\u524A\u9664\u30A8\u30E9\u30FC")}}l(deleteSelectedFiles,
"deleteSelectedFiles");function attachSelectedLibraryFiles(){if(!lib.selected.size)return;const e=getModelMediaSupport(
get("model-select").value);let t=0,n=0;if(Array.from(lib.selected).forEach(a=>{const o=isAudioPath(a),
r=isVideoPath(a);if(o&&!e.audio||r&&!e.video){o&&(t+=1),r&&(n+=1);return}const c=normalizeAttachmentPath(
a);if(!c)return;const d=(lib.files||[]).find(u=>u&&u.filepath===a);d&&d.filename&&setAttachmentNameForPath(
c,d.filename),currentImageUrls.includes(c)||currentImageUrls.push(c),setAttachmentSourceForPath(c,"l\
ibrary")}),syncUploadRowsFromCurrent(),updateFilePreview(),lib.selected.clear(),window.updateLibSelectionUi(),
window.closeLibModal(),t||n){const a=[];t&&a.push(`${t}\u4EF6\u306E\u97F3\u58F0`),n&&a.push(`${n}\u4EF6\u306E\u52D5\
\u753B`),showToast(`\u3053\u306E\u30E2\u30C7\u30EB\u306F${a.join("\u30FB")}\u5165\u529B\u306B\u975E\u5BFE\u5FDC\u306E\u305F\u3081\u9664\u5916\u3057\u307E\u3057\u305F`,
"error",!0)}else showToast("\u30E9\u30A4\u30D6\u30E9\u30EA\u304B\u3089\u6DFB\u4ED8\u3057\u307E\u3057\u305F",
"success")}l(attachSelectedLibraryFiles,"attachSelectedLibraryFiles");function downloadSelectedLibraryFiles(){
if(!lib.selected||!lib.selected.size)return;const e=Array.from(lib.selected);e.forEach(t=>{const n=(lib.
files||[]).find(i=>i&&i.filepath===t);if(n&&n.url){const i=document.createElement("a");i.href=n.url,
i.download=n.filename||n.original_filename||t.split("/").pop()||"file",document.body.appendChild(i),
i.click(),document.body.removeChild(i)}}),showToast(`${e.length}\u4EF6\u306E\u30D5\u30A1\u30A4\u30EB\u3092\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9\u3057\u307E\u3057\u305F`,
"success")}l(downloadSelectedLibraryFiles,"downloadSelectedLibraryFiles"),window.showLegal=async e=>{
const t=e==="terms"?"\u5229\u7528\u898F\u7D04":"\u30D7\u30E9\u30A4\u30D0\u30B7\u30FC\u30DD\u30EA\u30B7\u30FC";
get("legal-title").innerText=t,showModal("legal-modal");const n=await apiFetch("/static/legal/"+e+".\
md?t="+Date.now());if(!n.ok)return;const i=await n.text();get("legal-content").innerHTML=sanitizeMarkdownHtml(
i)},window.showAlphaInfo=()=>{if(typeof showModal=="function"){showModal("alpha-info-modal");return}
const e=get("alpha-info-modal");e&&(e.classList.remove("hidden"),e.style.display="flex")},window.copyCode=
(e,t)=>{const n=decodeURIComponent(t),i=l(()=>{const a=e.getAttribute("data-copy")||"";e.innerHTML=a===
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
getItem(`fixed_branch_${currentThreadId}`)}l(loadBranchData,"loadBranchData");function saveBranchData(){
currentThreadId&&(localStorage.setItem(`branch_names_${currentThreadId}`,JSON.stringify(branchLabelNames)),
threadFixedBranchId?localStorage.setItem(`fixed_branch_${currentThreadId}`,threadFixedBranchId):localStorage.
removeItem(`fixed_branch_${currentThreadId}`))}l(saveBranchData,"saveBranchData");function getContextTokensForNode(e){
const t=[];let n=e;const i={};for((allMessages||[]).forEach(a=>{a&&(i[a.id]=a)});n&&i[n];)t.unshift(
i[n]),n=i[n].parent_id;return typeof estimateContextTokens=="function"?estimateContextTokens(t):0}l(
getContextTokensForNode,"getContextTokensForNode");function getCumulativeTokensForNode(e){let t=0,n=e;
const i={};for((allMessages||[]).forEach(a=>i[a.id]=a);n&&i[n];){const a=i[n];t+=a.tokens||Number(a.
tokens_in||0)+Number(a.tokens_out||0),n=a.parent_id}return t}l(getCumulativeTokensForNode,"getCumula\
tiveTokensForNode");function getPerModelTokensForPath(e){const t={};let n=e;const i={};for((allMessages||
[]).forEach(a=>i[a.id]=a);n&&i[n];){const a=i[n],o=a.model||"Unknown";t[o]||(t[o]={total:0,in:0,out:0,
thought:0});const r=a.tokens||Number(a.tokens_in||0)+Number(a.tokens_out||0);t[o].total+=r,t[o].in+=
Number(a.tokens_in||0),t[o].out+=Number(a.tokens_out||0),t[o].thought+=Number(a.tokens_thought||0),n=
a.parent_id}return t}l(getPerModelTokensForPath,"getPerModelTokensForPath"),window.showBranchModal=()=>{
if(!currentThreadId){showToast("\u30C1\u30E3\u30C3\u30C8\u3092\u9078\u629E\u3057\u3066\u304F\u3060\u3055\u3044",
"error");return}loadBranchData(),selectedBranchNodeId=null,renderBranchTreeVisualization(),updateBranchDetailPane(),
showModal("branch-modal"),location.pathname!=="/branch"&&history.pushState({modal:"branch"},"","/bra\
nch");const e=buildTokenTotals(allMessages);get("branch-total-tokens").innerText=e.tokens_total||0},
window.closeBranchModal=(e=!1)=>{hideModal("branch-modal"),!e&&location.pathname==="/branch"&&history.
back()};function renderBranchTreeVisualization(){const e=get("branch-tree-canvas");if(e.innerHTML="",
!allMessages||allMessages.length===0)return;const t={},n=[];allMessages.forEach(a=>t[a.id]={...a,children:[]}),
allMessages.forEach(a=>{a.parent_id&&t[a.parent_id]?t[a.parent_id].children.push(t[a.id]):a.parent_id||
n.push(t[a.id])});function i(a){const o=document.createElement("div");o.className="flex flex-col ite\
ms-center mt-4";const r=document.createElement("div"),c=String(a.id)===String(currentLeafId),d=a.id===
threadFixedBranchId,u=branchLabelNames[a.id]||(a.role==="user"?"User":"AI"),m=getCumulativeTokensForNode(
a.id);if(r.className=`ui-enter-scale px-3 py-2 rounded-lg border cursor-pointer transition-all text-\
[10px] min-w-[120px] max-w-[180px] text-center relative ${selectedBranchNodeId===a.id?"ring-2 ring-p\
urple-500 border-purple-400":"border-gray-700 hover:border-gray-500"} ${c?"bg-blue-900/40 border-blu\
e-500/50":"bg-gray-800"}`,r.innerHTML=`
                    <div class="font-bold truncate">${escapeHtml(u)}</div>
                    <div class="text-[9px] text-gray-500 flex justify-between mt-1 gap-2">
                        <span class="truncate">${escapeHtml(a.model||"-")}</span>
                        <span class="text-blue-400 font-mono font-bold" title="Cumulative tokens for\
 this path">${m}</span>
                    </div>
                    ${d?'<div class="absolute -top-1 -right-1 w-3 h-3 bg-amber-500 rounded-full bord\
er border-gray-900 shadow-sm" title="Fixed Branch"></div>':""}
                    ${c?'<div class="absolute -top-1 -left-1 w-3 h-3 bg-blue-500 rounded-full border\
 border-gray-900 shadow-sm" title="Current Branch"></div>':""}
                `,r.onclick=g=>{g.stopPropagation(),selectedBranchNodeId=a.id,renderBranchTreeVisualization(),
updateBranchDetailPane()},o.appendChild(r),a.children.length>0){const g=document.createElement("div");
g.className="w-px h-4 bg-gray-700",o.appendChild(g);const b=document.createElement("div");b.className=
"flex gap-4 items-start",a.children.forEach(y=>b.appendChild(i(y))),o.appendChild(b)}return o}l(i,"r\
enderNodeRecursive"),n.forEach(a=>e.appendChild(i(a)))}l(renderBranchTreeVisualization,"renderBranch\
TreeVisualization");function formatBranchCreatedAt(e){if(!e)return"-";const t=new Date(e);return isNaN(
t.getTime())?String(e):t.toLocaleString("ja-JP",{year:"numeric",month:"2-digit",day:"2-digit",hour:"\
2-digit",minute:"2-digit"})}l(formatBranchCreatedAt,"formatBranchCreatedAt");function updateBranchDetailPane(){
const e=get("branch-detail-panel"),t=get("branch-empty-panel");if(!selectedBranchNodeId||!allMessages){
e.classList.add("hidden"),t.classList.remove("hidden");return}const n=allMessages.find(u=>u.id===selectedBranchNodeId);
if(!n)return;e.classList.remove("hidden"),t.classList.add("hidden"),get("br-id").innerText=n.id,get(
"br-date").innerText=formatBranchCreatedAt(n.created_at),get("br-model").innerText=n.model||"-";const i=n.
tokens||Number(n.tokens_in||0)+Number(n.tokens_out||0),a=getContextTokensForNode(n.id),o=getCumulativeTokensForNode(
n.id);get("br-tokens").innerHTML=`<span title="Current message tokens">${i}</span> <span class="text\
-gray-500">/</span> <span class="text-cyan-300 font-bold" title="Path context tokens">${a} ctx</span\
> <span class="text-gray-500">/</span> <span class="text-purple-400 font-bold" title="Path total tok\
ens">${o} total</span>`;const r=get("branch-model-breakdown"),c=getPerModelTokensForPath(n.id);r.innerHTML=
"",Object.entries(c).sort((u,m)=>m[1].total-u[1].total).forEach(([u,m])=>{const g=document.createElement(
"div");g.className="bg-gray-800/50 p-2 rounded border border-gray-700/50",g.innerHTML=`
                    <div class="flex justify-between font-bold text-gray-300 mb-1">
                        <span class="truncate pr-2">${u}</span>
                        <span class="text-blue-400 shrink-0">${m.total}</span>
                    </div>
                    <div class="grid grid-cols-3 gap-1 text-[9px] text-gray-500 font-mono">
                        <div title="Input tokens">In: ${m.in}</div>
                        <div title="Output tokens">Out: ${m.out}</div>
                        <div title="Thought/Reasoning tokens">${m.thought>0?`Th: ${m.thought}`:""}</\
div>
                    </div>
                `,r.appendChild(g)}),get("br-name-input").value=branchLabelNames[n.id]||"";const d=get(
"br-fix-btn");selectedBranchNodeId===threadFixedBranchId?(d.innerText="\u56FA\u5B9A\u3092\u89E3\u9664",
d.classList.replace("bg-amber-600","bg-gray-600")):(d.innerText="\u30E1\u30A4\u30F3\u30EB\u30FC\u30C8\u306B\u56FA\u5B9A",
d.classList.replace("bg-gray-600","bg-amber-600"))}l(updateBranchDetailPane,"updateBranchDetailPane"),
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
(deleteMessage(selectedBranchNodeId,!0,{scope:"following"}),selectedBranchNodeId=null,setTimeout(()=>{
renderBranchTreeVisualization(),updateBranchDetailPane()},500))};let batchJobsCache=[],batchFilterMode="\
all",batchListTimer=null;function batchProviderLabel(e){return{gemini:"Gemini",openai:"OpenAI",xai:"\
xAI",zai:"Z.AI"}[String(e||"").toLowerCase()]||e||"Batch"}l(batchProviderLabel,"batchProviderLabel");
function batchStateLabelShort(e){return{JOB_STATE_QUEUED:"\u9001\u4FE1\u5F85\u3061",JOB_STATE_VALIDATING:"\
\u691C\u8A3C\u4E2D",JOB_STATE_PENDING:"\u5F85\u6A5F\u4E2D",JOB_STATE_RUNNING:"\u5B9F\u884C\u4E2D",JOB_STATE_FINALIZING:"\
\u7D50\u679C\u53D6\u5F97\u4E2D",JOB_STATE_SUCCEEDED:"\u5B8C\u4E86",JOB_STATE_FAILED:"\u5931\u6557",JOB_STATE_CANCELLING:"\
\u505C\u6B62\u4E2D",JOB_STATE_CANCELLED:"\u505C\u6B62",JOB_STATE_EXPIRED:"\u671F\u9650\u5207\u308C"}[String(
e||"").toUpperCase()]||"\u78BA\u8A8D\u4E2D"}l(batchStateLabelShort,"batchStateLabelShort");function batchStateTone(e){
const t=String(e||"").toUpperCase();return t==="JOB_STATE_SUCCEEDED"?"border-emerald-500/40 bg-emera\
ld-900/20 text-emerald-200":t==="JOB_STATE_FAILED"?"border-red-500/40 bg-red-900/20 text-red-200":t===
"JOB_STATE_CANCELLED"||t==="JOB_STATE_EXPIRED"?"border-gray-500/40 bg-gray-700/30 text-gray-300":t===
"JOB_STATE_CANCELLING"?"border-amber-500/40 bg-amber-900/20 text-amber-200":"border-violet-500/40 bg\
-violet-900/20 text-violet-200"}l(batchStateTone,"batchStateTone");function batchFormatTime(e){if(!e)
return"";let t=String(e);!/[zZ]$/.test(t)&&!/[+-]\d\d:?\d\d$/.test(t)&&(t+="Z");const n=new Date(t);
return isNaN(n.getTime())?String(e):n.toLocaleString("ja-JP",{month:"2-digit",day:"2-digit",hour:"2-\
digit",minute:"2-digit"})}l(batchFormatTime,"batchFormatTime");function playBatchListAnimation(){const e=get(
"batch-list");e&&(e.classList.remove("batch-list-enter"),e.offsetWidth,e.classList.add("batch-list-e\
nter"))}l(playBatchListAnimation,"playBatchListAnimation");function renderBatchJobs(e={}){const t=get(
"batch-list");if(!t)return;const n=batchJobsCache.filter(a=>batchFilterMode==="active"?!!a.is_active:
batchFilterMode==="done"?!a.is_active:!0),i=get("batch-count");if(i&&(i.textContent=`${n.length}\u4EF6`),
t.innerHTML="",!n.length){t.innerHTML='<div class="batch-empty"><i class="fas fa-layer-group"></i><s\
pan>Batch\u51E6\u7406\u306E\u5C65\u6B74\u306F\u3042\u308A\u307E\u305B\u3093</span></div>',e.animate&&
playBatchListAnimation();return}n.forEach(a=>{const o=document.createElement("div");o.className="bat\
ch-job-card";const r=escapeHtml(a.thread_title||"\u7121\u984C\u306E\u30C1\u30E3\u30C3\u30C8"),c=escapeHtml(
batchProviderLabel(a.provider)),d=escapeHtml(a.model||""),u=escapeHtml(batchFormatTime(a.created_at)),
m=escapeHtml(a.status_text||""),g=batchStateTone(a.state),b=a.thread_exists?'<button type="button" d\
ata-batch-open class="batch-action-btn batch-action-open"><i class="fas fa-comment-dots"></i>\u958B\u304F</but\
ton>':"",y=a.can_cancel?'<button type="button" data-batch-cancel class="batch-action-btn batch-actio\
n-cancel"><i class="fas fa-stop"></i>\u505C\u6B62</button>':"",v=a.is_active?"":'<button type="butto\
n" data-batch-delete class="batch-action-btn batch-action-danger"><i class="fas fa-trash"></i>\u5C65\u6B74\u304B\u3089\u524A\u9664\
</button>';o.innerHTML=`
                    <div class="flex items-start justify-between gap-3">
                        <div class="min-w-0">
                            <div class="batch-job-title text-sm font-bold truncate" title="${r}">${r}\
</div>
                            <div class="batch-job-meta mt-1 flex flex-wrap items-center gap-2 text-[\
10px]">
                                <span class="inline-flex items-center gap-1"><i class="fas fa-layer-\
group"></i>${c}</span>
                                <span class="truncate max-w-[16rem]">${d}</span>
                                <span><i class="fas fa-history mr-1"></i>${u}</span>
                            </div>
                        </div>
                        <span class="batch-state-badge shrink-0 ${g}">${escapeHtml(batchStateLabelShort(
a.state))}</span>
                    </div>
                    <div class="batch-job-status mt-2 text-[11px] break-words">${m}</div>
                    ${a.error?`<div class="batch-job-error mt-1 text-[10px] break-words">${escapeHtml(
a.error)}</div>`:""}
                    <div class="mt-3 flex flex-wrap gap-2">
                        ${b}${y}${v}
                    </div>`;const k=o.querySelector("[data-batch-open]");k&&(k.onclick=()=>{window.closeBatchModal(),
loadMessages(a.thread_id)});const _=o.querySelector("[data-batch-cancel]");_&&(_.onclick=()=>cancelBatchJob(
a));const C=o.querySelector("[data-batch-delete]");C&&(C.onclick=()=>deleteBatchJob(a)),t.appendChild(
o)}),e.animate&&playBatchListAnimation()}l(renderBatchJobs,"renderBatchJobs");async function loadBatchJobs(e={}){
try{const t=await apiFetch("/api/batch/jobs");if(!t.ok){e.silent||showToast("Batch\u51E6\u7406\u306E\u5C65\u6B74\u3092\u53D6\u5F97\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F",
"error");return}const n=await t.json().catch(()=>({}));batchJobsCache=Array.isArray(n.jobs)?n.jobs:[],
renderBatchJobs()}catch{e.silent||showToast("Batch\u51E6\u7406\u306E\u5C65\u6B74\u3092\u53D6\u5F97\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F",
"error")}}l(loadBatchJobs,"loadBatchJobs");async function cancelBatchJob(e){if(!confirm("\u3053\u306EBatch\u51E6\u7406\u3092\u505C\
\u6B62\u3057\u307E\u3059\u304B\uFF1F"))return;const t=await apiFetch(`/api/batch/jobs/${encodeURIComponent(
e.job_id)}/cancel`,{method:"POST"}),n=await t.json().catch(()=>({}));if(!t.ok){showToast(n.error||"B\
atch\u51E6\u7406\u3092\u505C\u6B62\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F","error",!0);return}
showToast("Batch\u51E6\u7406\u3092\u505C\u6B62\u3057\u307E\u3057\u305F","success"),await loadBatchJobs(
{silent:!0}),String(e.thread_id)===String(currentThreadId)&&await loadMessages(currentThreadId,{preserveDraft:!0,
silent:!0})}l(cancelBatchJob,"cancelBatchJob");async function deleteBatchJob(e){if(!confirm("\u3053\u306EBatch\
\u51E6\u7406\u306E\u5C65\u6B74\u3092\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F"))return;const t=await apiFetch(
`/api/batch/jobs/${encodeURIComponent(e.job_id)}`,{method:"DELETE"}),n=await t.json().catch(()=>({}));
if(!t.ok){showToast(n.error||"Batch\u5C65\u6B74\u3092\u524A\u9664\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F",
"error",!0);return}showToast("Batch\u5C65\u6B74\u3092\u524A\u9664\u3057\u307E\u3057\u305F","success"),
await loadBatchJobs({silent:!0})}l(deleteBatchJob,"deleteBatchJob"),window.showBatchModal=()=>{showModal(
"batch-modal"),location.pathname!=="/batch"&&history.pushState({modal:"batch"},"","/batch"),loadBatchJobs(),
batchListTimer&&clearInterval(batchListTimer),batchListTimer=setInterval(()=>{const e=get("batch-mod\
al");!e||e.classList.contains("hidden")||loadBatchJobs({silent:!0})},5e3)},window.closeBatchModal=(e=!1)=>{
hideModal("batch-modal"),batchListTimer&&(clearInterval(batchListTimer),batchListTimer=null),!e&&location.
pathname==="/batch"&&history.back()},get("batch-manage-btn")&&(get("batch-manage-btn").onclick=()=>window.
showBatchModal()),get("batch-refresh-btn")&&(get("batch-refresh-btn").onclick=()=>loadBatchJobs()),document.
querySelectorAll(".batch-filter-tab").forEach(e=>{e.onclick=()=>{batchFilterMode=e.dataset.batchFilter||
"all",document.querySelectorAll(".batch-filter-tab").forEach(t=>{t.classList.toggle("is-active",t===
e)}),renderBatchJobs({animate:!0})}});const showApiKeyRequiredModalAsync=l(e=>new Promise(t=>{const n=getModelNameById(
e),i=getModelProviderInfo(e);get("api-key-modal-model-name").textContent=`${n}\uFF08${e}\uFF09`,get(
"api-key-modal-desc").textContent=`\u3053\u306E\u30E2\u30C7\u30EB\u3092\u4F7F\u7528\u3059\u308B\u306B\u306F${i?
i.label:"API\u30AD\u30FC"}\u306E\u8A2D\u5B9A\u304C\u5FC5\u8981\u3067\u3059\u3002`,get("api-key-modal\
-key-label").textContent=i?i.label:"API Key";const a=i?get(i.inputId):null;get("api-key-modal-input").
value=a?a.value:"",get("api-key-modal-input").placeholder="API\u30AD\u30FC\u3092\u5165\u529B";const o=get(
"api-key-modal-save-btn"),r=get("api-key-modal-fallback-btn"),c=get("api-key-modal-cancel-btn"),d=l(
()=>{o.onclick=null,r.onclick=null,c.onclick=null},"cleanup"),u=l(m=>{m.key==="Enter"&&(m.preventDefault(),
o.click())},"onKeydown");get("api-key-modal-input").addEventListener("keydown",u),o.onclick=async()=>{
const m=get("api-key-modal-input").value.trim();if(!m){showToast("API\u30AD\u30FC\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"error");return}if(i){const g=get(i.inputId);g&&(g.value=m);try{if(!(await apiFetch(CHAT_CONFIG.urls.
handleSettings,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({[i.keyField]:m})})).
ok){showToast("API\u30AD\u30FC\u306E\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",
!0);return}userSettingsSnapshot&&(userSettingsSnapshot[i.keyField]=m)}catch{showToast("API\u30AD\u30FC\u306E\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\
\u3057\u305F","error",!0);return}}hideModal("api-key-required-modal"),get("api-key-modal-input").removeEventListener(
"keydown",u),d(),t("set")},r.onclick=()=>{hideModal("api-key-required-modal"),get("api-key-modal-inp\
ut").removeEventListener("keydown",u),d(),t("switch")},c.onclick=()=>{hideModal("api-key-required-mo\
dal"),get("api-key-modal-input").removeEventListener("keydown",u),d(),t("cancel")},showModal("api-ke\
y-required-modal"),setTimeout(()=>{const m=get("api-key-modal-input");m&&m.focus()},350)}),"showApiK\
eyRequiredModalAsync");(function(){const e=console.log,t=console.error,n=console.warn,i=console.info;
let a=!1;async function o(r,c){if(a||!isClientDebugLogEnabled()||c&&c[0]===ADMIN_SIDEBAR_DEBUG_PREFIX)
return;a=!0;const d=c.map(u=>{try{return u instanceof Error?u.stack||u.message:typeof u=="object"?JSON.
stringify(u):String(u)}catch{return"[Unserializable Object]"}}).join(" ");try{sendClientDebugLog(r,d)}catch{}finally{
a=!1}}l(o,"sendToServer"),console.log=function(...r){e.apply(console,r),o("log",r)},console.error=function(...r){
t.apply(console,r),o("error",r)},console.warn=function(...r){n.apply(console,r),o("warn",r)},console.
info=function(...r){i.apply(console,r),o("info",r)},window.addEventListener("error",function(r){o("e\
xception",[r.message,r.filename,r.lineno,r.colno,r.error])}),window.addEventListener("unhandledrejec\
tion",function(r){o("promise-rejection",[r.reason])}),setTimeout(()=>{console.log("Extended debug lo\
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
IP\u30FB\u7AEF\u672B\u306EBAN\u89E3\u9664"},r={userId:0,username:"",exists:!1,type:"",items:[],hasMore:!1,
selected:new Set,counts:{},total:0,data:null},c={accounts:[],selected:new Set},d=l(()=>get("bot-log-\
detail"),"view"),u=l(()=>get("bot-log-list-view"),"listView"),m=l(R=>{if(!R)return"-";const G=new Date(
R);return isNaN(G.getTime())?String(R):G.toLocaleString("ja-JP")},"formatTime"),g=l(R=>{const G=Math.
max(0,Math.floor(Number(R)||0));return G>=60?`${Math.floor(G/60)}\u5206${G%60?G%60+"\u79D2":""}`:`${G}\
\u79D2`},"formatDuration"),b=l((R,G)=>G==null||G===""?"-":R==="lock_source"?a[G]||String(G):R==="cli\
ent"||R==="origin_client"?n[G]||String(G):R==="action"?o[G]||String(G):R==="by"?G==="self"?"\u672C\u4EBA":
G==="admin"?"\u7BA1\u7406\u8005":String(G):R==="enabled"?G?"ON":"OFF":R==="remaining_seconds"||R==="\
lock_seconds"?g(G):R==="applied_to"&&Array.isArray(G)?G.map(V=>a[V]||V).join("\u30FB"):typeof G=="ob\
ject"?JSON.stringify(G,null,2):String(G),"formatDetailValue"),y=l(R=>{const G=String(R||"").trim();if(!G)
return"";let V=null;if(G.startsWith("{"))try{V=JSON.parse(G)}catch{V=null}if(V&&typeof V=="object"&&
!Array.isArray(V)){const W=Object.keys(V).map(X=>{const ae=b(X,V[X]),Q=i[X]||X;return ae.length>120||
ae.includes(`
`)?`<div class="mt-1"><div class="text-gray-500">${escapeHtml(Q)}</div><pre class="bot-log-pre">${escapeHtml(
ae)}</pre></div>`:`<div><span class="text-gray-500">${escapeHtml(Q)}:</span> <span class="text-gray-\
300">${escapeHtml(ae)}</span></div>`}).join("");return G.length>600?`<details class="mt-1"><summary \
class="cursor-pointer text-gray-400">\u8A73\u7D30\u3092\u8868\u793A</summary>${W}</details>`:`<div c\
lass="mt-1 space-y-1">${W}</div>`}return G.length>300?`<details class="mt-1"><summary class="cursor-\
pointer text-gray-400">\u8A73\u7D30\u3092\u8868\u793A</summary><pre class="bot-log-pre">${escapeHtml(
G)}</pre></details>`:`<div class="mt-1 text-gray-400 bot-log-wrap">${escapeHtml(G)}</div>`},"renderD\
etails"),v=l(async(R,G)=>{const V=await apiFetch(R,{method:"POST",headers:{"Content-Type":"applicati\
on/json"},body:JSON.stringify(G)}),W=await V.json().catch(()=>({}));if(!V.ok)throw new Error(W.error||
String(V.status));return W},"postJson"),k=l((R,G)=>`<span class="${G} text-white px-2 py-0.5 rounded\
">${escapeHtml(R)}</span>`,"badge"),_=l(()=>{const R=get("bot-log-account-list");if(!R)return;const G=c.
accounts,V=G.length&&G.every(X=>c.selected.has(X.user_id)),W=get("bot-log-list-toolbar");if(W&&(W.innerHTML=
`
                        <label class="flex items-center gap-1 text-gray-300"><input type="checkbox" \
class="bot-log-account-select-all" aria-label="\u8868\u793A\u4E2D\u306E\u30A2\u30AB\u30A6\u30F3\u30C8\u3092\u3059\u3079\u3066\u9078\u629E" ${V?
"checked":""}>\u8868\u793A\u4E2D\u3092\u3059\u3079\u3066\u9078\u629E</label>
                        <button class="bot-log-delete-accounts bg-red-600 hover:bg-red-500 text-whit\
e px-2 py-1 rounded" ${c.selected.size?"":"disabled"}>\u9078\u629E\u3057\u305F\u30A2\u30AB\u30A6\u30F3\u30C8\u306E\u8A18\u9332\u3092\u4E00\u62EC\u524A\u9664${c.
selected.size?`\uFF08${c.selected.size}\u4EF6\uFF09`:""}</button>`),!G.length){R.innerHTML='<div cla\
ss="text-xs text-gray-400">\u8A18\u9332\u306E\u3042\u308B\u30A2\u30AB\u30A6\u30F3\u30C8\u306F\u3042\u308A\u307E\u305B\u3093\u3002</div>';
return}R.innerHTML=G.map(X=>{const ae=[];X.exists||ae.push(k("\u524A\u9664\u6E08\u307F","bg-gray-600")),
X.is_bot_banned&&ae.push(k("BAN\u4E2D","bg-red-600")),X.lock_remaining_seconds>0&&ae.push(k(`\u30ED\u30C3\u30AF\u4E2D\uFF08\u6B8B\u308A${Math.
ceil(X.lock_remaining_seconds/60)}\u5206\uFF09`,"bg-yellow-600"));const Q=X.evidence_count?`\u8A18\u9332 ${X.
evidence_count}\u4EF6\u30FB\u6700\u7D42 ${escapeHtml(m(X.last_event_at))}`:"\u8A18\u9332\u306A\u3057";
return`
                        <div class="flex items-center gap-2 bg-gray-900 border border-gray-700 round\
ed p-2 text-xs">
                            <input type="checkbox" class="bot-log-account-select" data-user-id="${X.
user_id}" ${c.selected.has(X.user_id)?"checked":""} aria-label="${escapeHtml(X.username||"ID "+X.user_id)}\
 \u3092\u9078\u629E">
                            <div class="flex-1 min-w-0">
                                <div class="flex flex-wrap items-center gap-1"><span class="${X.exists?
"text-gray-200":"text-gray-400"} font-bold bot-log-wrap">${escapeHtml(X.username||"ID "+X.user_id)}<\
/span>${ae.join("")}</div>
                                <div class="text-[10px] text-gray-500">${Q}</div>
                            </div>
                            <button class="bot-log-open-account shrink-0 whitespace-nowrap bg-gray-7\
00 hover:bg-gray-600 text-white px-2 py-1 rounded" data-user-id="${X.user_id}" data-username="${escapeHtml(
X.username||"")}">\u8A18\u9332\u3092\u898B\u308B</button>
                        </div>`}).join("")},"renderAccounts"),C=l(async()=>{const R=get("bot-log-acc\
ount-list");if(!R)return;R.innerHTML='<div class="text-xs text-gray-400 py-2"><i class="fas fa-spinn\
er fa-spin mr-1"></i>\u8AAD\u307F\u8FBC\u307F\u4E2D...</div>';const G=get("bot-log-search"),V=G?G.value.
trim():"";try{const W=await apiFetch(`/api/bot/evidence/accounts?q=${encodeURIComponent(V)}`,{cache:"\
no-store"}),X=await W.json().catch(()=>({}));if(!W.ok)throw new Error(X.error||String(W.status));c.accounts=
X.accounts||[];const ae=new Set(c.accounts.map(Q=>Q.user_id));Array.from(c.selected).forEach(Q=>{ae.
has(Q)||c.selected.delete(Q)}),_()}catch{R.innerHTML='<div class="text-xs text-red-400">\u30A2\u30AB\u30A6\u30F3\u30C8\u4E00\u89A7\u3092\u53D6\u5F97\u3067\u304D\
\u307E\u305B\u3093\u3067\u3057\u305F\u3002</div>',showToast("Bot\u691C\u51FA\u30ED\u30B0\u306E\u4E00\u89A7\u3092\u53D6\u5F97\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F",
"error",!0)}},"loadAccounts"),L=l(R=>{if(!R)return"";const G=R.locks||[],V=R.banned_identifiers||[],
W=[];R.exists||W.push(k("\u524A\u9664\u6E08\u307F","bg-gray-600")),R.exists&&(W.push(k(R.detection_enabled?
"\u691C\u51FAON":"\u691C\u51FAOFF",R.detection_enabled?"bg-gray-600":"bg-gray-700")),W.push(k(R.is_bot_banned?
"BAN\u4E2D":"BAN\u306A\u3057",R.is_bot_banned?"bg-red-600":"bg-gray-600"))),W.push(k(G.length?"\u30ED\u30C3\u30AF\u4E2D":
"\u30ED\u30C3\u30AF\u306A\u3057",G.length?"bg-yellow-600":"bg-gray-600")),V.length&&W.push(k(`IP\u30FB\u7AEF\u672B\u306E\
BAN ${V.length}\u4EF6`,"bg-red-600")),R.is_admin&&W.push(k("\u7BA1\u7406\u8005\uFF08\u76E3\u8996\u306E\u5BFE\u8C61\u5916\uFF09",
"bg-blue-600"));const X=!!(r.counts.ban||r.counts.related_ban),ae=R.is_bot_banned?`<div class="text-\
gray-300">BAN\u306E\u7406\u7531: ${escapeHtml(R.bot_ban_reason||"-")}\uFF08${escapeHtml(m(R.bot_banned_at))}\
\uFF09</div>${X?"":'<div class="text-gray-400">\u3053\u306EBAN\u306E\u8A18\u9332\u306F\u3042\u308A\u307E\u305B\u3093\uFF08\u8A18\u9332\u3092\u59CB\u3081\u308B\u524D\u306EBAN\u304B\u3001\u8A18\u9332\u304C\u524A\u9664\u3055\u308C\u3066\u3044\u307E\u3059\uFF09\u3002</div>'}`:
"",Q=G.map(le=>{const ye=a[le.source]||le.source,Te=le.identifier?` ${escapeHtml(le.identifier)}${le.
source==="cookie"?"\u2026":""}`:"",fe=le.origin?`\u30FB\u304B\u3051\u305F\u30A2\u30AB\u30A6\u30F3\u30C8: ${escapeHtml(
le.origin.username||String(le.origin.user_id||"-"))}\uFF08${escapeHtml(n[le.origin.client]||le.origin.
client||"-")}\uFF09`:"";return`<div class="text-gray-300">\u30ED\u30C3\u30AF: ${escapeHtml(ye)}${Te}\
\u30FB\u6B8B\u308A${escapeHtml(g(le.remaining_seconds))}\u30FB${escapeHtml(le.reason||"")}${fe}</div\
>`}).join(""),se=V.map(le=>`<div class="text-gray-300">IP\u30FB\u7AEF\u672B\u306EBAN: ${escapeHtml(a[le.
kind]||le.kind)} ${escapeHtml(le.identifier)}${le.kind==="cookie"?"\u2026":""}\u30FB${escapeHtml(le.
reason||"-")}\uFF08${escapeHtml(m(le.created_at))}\uFF09</div>`).join(""),ce=V.length?'<div class="t\
ext-gray-400">IP\u30FB\u7AEF\u672B\u306EBAN\u304C\u3042\u308B\u3068\u3001\u540C\u3058IP\u30A2\u30C9\u30EC\u30B9\u3084\u7AEF\u672B\u304B\u3089\u306F\u65B0\u3057\u3044\u30A2\u30AB\u30A6\u30F3\u30C8\u3092\u4F5C\u308C\u307E\u305B\u3093\u3002</div>':
"",ke=R.turnstile_verified_seconds>0?`\u78BA\u8A8D\u6E08\u307F\uFF08\u6B8B\u308A${g(R.turnstile_verified_seconds)}\
\uFF09`:"\u672A\u78BA\u8A8D",me=R.appeal_count?`\u30FB\u7570\u8B70\u7533\u3057\u7ACB\u3066 ${escapeHtml(
String(R.appeal_count))}\u4EF6`:"",ue=[];return G.length&&ue.push('<button class="bot-log-unlock bg-\
yellow-600 hover:bg-yellow-500 text-white px-2 py-1 rounded">\u30ED\u30C3\u30AF\u3092\u89E3\u9664</button>'),
V.length&&ue.push('<button class="bot-log-unblock bg-red-600 hover:bg-red-500 text-white px-2 py-1 r\
ounded">IP\u30FB\u7AEF\u672B\u306EBAN\u3092\u89E3\u9664</button>'),`
                    <div class="bg-gray-900 border border-gray-700 rounded p-2 text-xs space-y-1">
                        <div class="flex flex-wrap items-center gap-1">${W.join("")}</div>
                        ${ae}
                        ${Q}
                        ${se}
                        ${ce}
                        <div class="text-gray-400">\u30ED\u30C3\u30AF\u56DE\u6570\uFF081\u6642\u9593\uFF09: ${escapeHtml(
String(R.lock_count))} / ${escapeHtml(String(R.lock_count_limit))}\u30FBTurnstile: ${escapeHtml(ke)}\
\u30FB\u5931\u6557 ${escapeHtml(String(R.turnstile_fail_count))} / ${escapeHtml(String(R.turnstile_fail_limit))}\
\u30FB\u5224\u5B9A\u30B9\u30B3\u30A2 ${escapeHtml(String(Math.round((R.score||0)*10)/10))}\uFF08\u64CD\u4F5C ${escapeHtml(
String(Math.round((R.behavior_score||0)*10)/10))}\uFF09${me}</div>
                        ${ue.length?`<div class="flex flex-wrap gap-2 pt-1">${ue.join("")}</div>`:""}\

                    </div>`},"renderState"),F=l(()=>{const R=l((V,W,X)=>`<button class="bot-log-filt\
er ${r.type===V?"bg-blue-600 hover:bg-blue-500":"bg-gray-700 hover:bg-gray-600"} text-white px-2 py-\
1 rounded" data-type="${escapeHtml(V)}">${escapeHtml(W)} (${X})</button>`,"chip"),G=[R("","\u3059\u3079\u3066",
r.total)];return Object.keys(r.counts).sort((V,W)=>r.counts[W]-r.counts[V]).forEach(V=>{G.push(R(V,(t[V]||
{label:V}).label,r.counts[V]))}),G.join("")},"renderFilters"),B=l(R=>{const G=t[R.event_type]||{label:R.
event_type,cls:"bg-gray-600"},V=R.client?`<span class="bg-gray-700 text-gray-200 px-1.5 py-0.5 round\
ed">${escapeHtml(n[R.client]||R.client)}</span>`:"",W=r.selected.has(R.id)?"checked":"",X=R.score!==
null&&R.score!==void 0?`<span class="text-gray-400">\u30B9\u30B3\u30A2 ${escapeHtml(String(R.score))}${R.
behavior_score!==null&&R.behavior_score!==void 0?`\uFF08\u64CD\u4F5C ${escapeHtml(String(R.behavior_score))}\
\uFF09`:""}</span>`:"",ae=R.reasons?`<div class="mt-1 text-gray-300 bot-log-wrap">\u7406\u7531: ${escapeHtml(
R.reasons)}</div>`:"",Q=R.ip_address||R.user_agent?`<div class="mt-1 text-[10px] text-gray-500 bot-l\
og-wrap">${R.ip_address?"IP "+escapeHtml(R.ip_address):""}${R.ip_address&&R.user_agent?"\u30FB":""}${escapeHtml(
R.user_agent||"")}</div>`:"";return`
                    <div class="bg-gray-900 border border-gray-700 rounded p-2 text-xs" data-log-id=\
"${R.id}">
                        <div class="flex flex-wrap items-center gap-1">
                            <input type="checkbox" class="bot-log-select" data-log-id="${R.id}" ${W}\
 aria-label="\u3053\u306E\u8A18\u9332\u3092\u9078\u629E">
                            <span class="text-gray-400">${escapeHtml(m(R.created_at))}</span>
                            <span class="${G.cls} text-white px-1.5 py-0.5 rounded">${escapeHtml(G.label)}\
</span>
                            ${V}
                            ${X}
                            <button class="bot-log-delete-one ml-auto text-gray-400 hover:text-white\
 px-1" data-log-id="${R.id}" title="\u3053\u306E\u8A18\u9332\u3092\u524A\u9664" aria-label="\u3053\u306E\u8A18\u9332\u3092\u524A\u9664"><i class="fas fa-trash"></i></butt\
on>
                        </div>
                        ${ae}
                        ${y(R.details)}
                        ${Q}
                    </div>`},"renderItem"),N=l(()=>{const R=d();if(!R)return;const G=r.items.length?
r.items.map(B).join(""):'<div class="text-xs text-gray-400 py-2">\u8A18\u9332\u306F\u3042\u308A\u307E\u305B\u3093\u3002</div>',
V=r.items.length&&r.items.every(W=>r.selected.has(W.id));R.innerHTML=`
                    <div class="flex flex-wrap items-center gap-2 mb-2">
                        <button class="bot-log-back bg-gray-700 hover:bg-gray-600 text-white px-2 py\
-1 rounded text-xs"><i class="fas fa-arrow-left mr-1"></i>\u4E00\u89A7\u306B\u623B\u308B</button>
                        <div class="text-sm font-bold text-white bot-log-wrap">${escapeHtml(r.username||
"ID "+r.userId)}</div>
                        <button class="bot-log-reload ml-auto bg-gray-700 hover:bg-gray-600 text-whi\
te px-2 py-1 rounded text-xs">\u66F4\u65B0</button>
                    </div>
                    <div class="flex-1 overflow-y-auto space-y-2">
                        ${L(r.data&&r.data.state)}
                        <div class="flex flex-wrap gap-1 text-xs">${F()}</div>
                        <div class="flex flex-wrap items-center gap-2 text-xs">
                            <label class="flex items-center gap-1 text-gray-300"><input type="checkb\
ox" class="bot-log-select-all" aria-label="\u8868\u793A\u4E2D\u306E\u8A18\u9332\u3092\u3059\u3079\u3066\u9078\u629E" ${V?
"checked":""}>\u8868\u793A\u4E2D\u3092\u3059\u3079\u3066\u9078\u629E</label>
                            <button class="bot-log-delete-selected bg-red-600 hover:bg-red-500 text-\
white px-2 py-1 rounded" ${r.selected.size?"":"disabled"}>\u9078\u629E\u3057\u305F\u8A18\u9332\u3092\u524A\u9664${r.
selected.size?`\uFF08${r.selected.size}\u4EF6\uFF09`:""}</button>
                            <button class="bot-log-delete-all bg-red-800 hover:bg-red-700 text-white\
 px-2 py-1 rounded" ${r.total?"":"disabled"}>\u3059\u3079\u3066\u306E\u8A18\u9332\u3092\u524A\u9664</button>
                        </div>
                        <div class="space-y-2">${G}</div>
                        ${r.hasMore?'<button class="bot-log-more w-full bg-gray-700 hover:bg-gray-60\
0 text-white px-2 py-1.5 rounded text-xs">\u3055\u3089\u306B\u8AAD\u307F\u8FBC\u3080</button>':""}
                    </div>`},"render"),P=l(async(R=!1)=>{const G=d();if(!G||!r.userId)return;R||(G.innerHTML=
'<div class="text-xs text-gray-400 py-2"><i class="fas fa-spinner fa-spin mr-1"></i>\u8AAD\u307F\u8FBC\u307F\u4E2D...</div>');
const V=new URLSearchParams({user_id:String(r.userId),limit:String(50)});r.type&&V.set("type",r.type),
R&&r.items.length&&V.set("before_id",String(r.items[r.items.length-1].id));try{const W=await apiFetch(
`/api/bot/evidence?${V.toString()}`,{cache:"no-store"}),X=await W.json().catch(()=>({}));if(!W.ok)throw new Error(
X.error||String(W.status));r.counts=X.counts||{},r.total=X.total||0,r.hasMore=!!X.has_more,X.user&&(r.
username=X.user.username||r.username,r.exists=!!X.user.exists),R?r.items=r.items.concat(X.items||[]):
(r.items=X.items||[],r.data=X),N()}catch{R||(G.innerHTML='<div class="text-xs text-red-400">\u8A18\u9332\u306E\u53D6\u5F97\u306B\u5931\u6557\
\u3057\u307E\u3057\u305F\u3002</div>'),showToast("\u30DC\u30C3\u30C8\u691C\u51FA\u306E\u8A18\u9332\u3092\u53D6\u5F97\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F",
"error",!0)}},"load"),I=l(async(R,G)=>{if(confirm(G))try{const V=await v("/api/bot/evidence/delete",
Object.assign({user_id:r.userId},R));showToast(`${V.deleted||0}\u4EF6\u306E\u8A18\u9332\u3092\u524A\u9664\u3057\u307E\u3057\u305F`,
"success"),r.selected.clear(),await P(!1)}catch{showToast("\u8A18\u9332\u3092\u524A\u9664\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F",
"error",!0)}},"deleteLogs"),T=l(async(R,G,V)=>{if(confirm(G))try{await v(R,{user_id:r.userId}),showToast(
V,"success"),await P(!1)}catch{showToast("\u64CD\u4F5C\u306B\u5931\u6557\u3057\u307E\u3057\u305F","e\
rror",!0)}},"runAccountAction"),A=l(()=>{const R=d();R&&(R.classList.add("hidden"),R.classList.remove(
"flex"),R.innerHTML="");const G=u();G&&(G.classList.remove("hidden"),G.classList.add("flex")),r.userId=
0},"showList"),O=l(async()=>{A(),await C()},"openList"),D=l(async(R,G="")=>{const V=d();if(!V)return;
Object.assign(r,{userId:Number(R)||0,username:G,exists:!1,type:"",items:[],hasMore:!1,counts:{},total:0,
data:null}),r.selected.clear();const W=u();W&&(W.classList.add("hidden"),W.classList.remove("flex")),
V.classList.remove("hidden"),V.classList.add("flex"),await P(!1)},"open");return{open:D,openList:O,showList:A,
bind:l(()=>{const R=get("bot-log-modal");if(!R||R.dataset.bound==="1")return;R.dataset.bound="1";const G=get(
"bot-log-search");G&&G.addEventListener("keydown",V=>{V.key==="Enter"&&C()}),R.addEventListener("cha\
nge",V=>{const W=V.target;if(!(!W||!W.classList))if(W.classList.contains("bot-log-select")){const X=Number(
W.getAttribute("data-log-id"));W.checked?r.selected.add(X):r.selected.delete(X),N()}else if(W.classList.
contains("bot-log-select-all"))r.items.forEach(X=>{W.checked?r.selected.add(X.id):r.selected.delete(
X.id)}),N();else if(W.classList.contains("bot-log-account-select")){const X=Number(W.getAttribute("d\
ata-user-id"));W.checked?c.selected.add(X):c.selected.delete(X),_()}else W.classList.contains("bot-l\
og-account-select-all")&&(c.accounts.forEach(X=>{W.checked?c.selected.add(X.user_id):c.selected.delete(
X.user_id)}),_())}),R.addEventListener("click",async V=>{const W=V.target.closest("button");if(!(!W||
W.disabled))if(W.id==="bot-log-search-btn"||W.id==="bot-log-refresh-btn")W.id==="bot-log-refresh-btn"&&
G&&(G.value=""),await C();else if(W.classList.contains("bot-log-open-account")){const X=Number(W.getAttribute(
"data-user-id"));X&&await D(X,W.getAttribute("data-username")||"")}else if(W.classList.contains("bot\
-log-delete-accounts")){const X=Array.from(c.selected);if(!X.length||!confirm(`\u9078\u629E\u3057\u305F${X.
length}\u4EF6\u306E\u30A2\u30AB\u30A6\u30F3\u30C8\u306E\u8A18\u9332\u3092\u3059\u3079\u3066\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F\u3053\u306E\u64CD\u4F5C\u306F\u53D6\u308A\u6D88\u305B\u307E\u305B\u3093\u3002`))
return;try{const ae=await v("/api/bot/evidence/delete",{user_ids:X});showToast(`${ae.deleted||0}\u4EF6\u306E\u8A18\u9332\
\u3092\u524A\u9664\u3057\u307E\u3057\u305F`,"success"),c.selected.clear(),await C()}catch{showToast(
"\u8A18\u9332\u3092\u524A\u9664\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F","error",!0)}}else if(W.
classList.contains("bot-log-back"))await O();else if(W.classList.contains("bot-log-reload"))await P(
!1);else if(W.classList.contains("bot-log-more"))await P(!0);else if(W.classList.contains("bot-log-f\
ilter"))r.type=W.getAttribute("data-type")||"",r.selected.clear(),await P(!1);else if(W.classList.contains(
"bot-log-delete-one")){const X=Number(W.getAttribute("data-log-id"));X&&await I({ids:[X]},"\u3053\u306E\u8A18\u9332\u3092\u524A\u9664\u3057\u307E\
\u3059\u304B\uFF1F\u3053\u306E\u64CD\u4F5C\u306F\u53D6\u308A\u6D88\u305B\u307E\u305B\u3093\u3002")}else
W.classList.contains("bot-log-delete-selected")?r.selected.size&&await I({ids:Array.from(r.selected)},
`\u9078\u629E\u3057\u305F${r.selected.size}\u4EF6\u306E\u8A18\u9332\u3092\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F\u3053\u306E\u64CD\u4F5C\u306F\u53D6\u308A\u6D88\u305B\u307E\u305B\u3093\u3002`):
W.classList.contains("bot-log-delete-all")?await I({all:!0},`${r.username||"\u3053\u306E\u30A2\u30AB\u30A6\u30F3\u30C8"}\
 \u306E\u30DC\u30C3\u30C8\u691C\u51FA\u306E\u8A18\u9332\u3092\u3059\u3079\u3066\uFF08${r.total}\u4EF6\uFF09\u524A\u9664\u3057\
\u307E\u3059\u304B\uFF1F\u3053\u306E\u64CD\u4F5C\u306F\u53D6\u308A\u6D88\u305B\u307E\u305B\u3093\u3002`):
W.classList.contains("bot-log-unlock")?await T("/api/bot/account/clear-lock",`${r.username||"\u3053\u306E\u30A2\u30AB\u30A6\u30F3\u30C8"}\
 \u306E\u30ED\u30C3\u30AF\u3092\u89E3\u9664\u3057\u307E\u3059\u304B\uFF1F
\u3053\u306E\u30A2\u30AB\u30A6\u30F3\u30C8\u306EIP\u30A2\u30C9\u30EC\u30B9\u3068\u7AEF\u672B\u306B\u304B\u304B\u3063\u3066\u3044\u308B\u30ED\u30C3\u30AF\u3082\u89E3\u9664\u3057\u307E\u3059\u3002`,
"\u30ED\u30C3\u30AF\u3092\u89E3\u9664\u3057\u307E\u3057\u305F"):W.classList.contains("bot-log-unbloc\
k")&&await T("/api/bot/account/clear-identifiers",`${r.username||"\u3053\u306E\u30A2\u30AB\u30A6\u30F3\u30C8"}\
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
["save","\u4FDD\u5B58\u3057\u3066\u5206\u5C90"]]){const r=document.createElement("button");r.value=a,
r.textContent=o,r.className="rounded px-3 py-2 border border-gray-600",i.appendChild(r)}t.appendChild(
i),t.addEventListener("close",()=>{const a=t.returnValue==="save";t.remove(),e(a)},{once:!0}),document.
body.appendChild(t),t.showModal()})}l(confirmBranchSave,"confirmBranchSave");async function branchChatMessage(...e){
return window.ActivityLog?window.ActivityLog.operation("branch",()=>branchChatMessageLogged.apply(this,
e)):branchChatMessageLogged.apply(this,e)}l(branchChatMessage,"branchChatMessage");async function branchChatMessageLogged(e,t){
var a;if(branchCreating||abortController||!currentThreadId||!/^\d+$/.test(String(e))||temporaryChatEnabled&&
!await confirmBranchSave())return;const n=String(currentThreadId),i=n+":"+e;branchRequests.has(i)||branchRequests.
set(i,crypto.randomUUID().replace(/-/g,"")),branchCreating=!0,t&&(t.disabled=!0);try{const o=await apiFetch(
`/api/threads/${encodeURIComponent(n)}/branch`,{method:"POST",headers:{"Content-Type":"application/j\
son"},body:JSON.stringify({message_id:Number(e),request_id:branchRequests.get(i),confirm_persist_temporary:!!temporaryChatEnabled})}),
r=await o.json();if(!o.ok)throw new Error(r.error||"\u5206\u5C90\u3092\u4F5C\u6210\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F");
branchRequests.delete(i),await loadMessages(r.id,{targetMessageId:r.leaf_id}),await loadThreads(),showToast(
"\u65B0\u3057\u3044\u30C1\u30E3\u30C3\u30C8\u306B\u5206\u5C90\u3057\u307E\u3057\u305F")}catch(o){(a=
window.ActivityLog)==null||a.log("branch.error"),showToast(o.message||"\u5206\u5C90\u3092\u4F5C\u6210\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F",
"error",!0)}finally{branchCreating=!1,t&&(t.disabled=!1)}}l(branchChatMessageLogged,"branchChatMessa\
geLogged");function renderBranchOrigin(e){let t=get("branch-origin-banner");if(!t){const n=get("chat\
-container");if(!n)return;t=document.createElement("div"),t.id="branch-origin-banner",t.className="p\
x-4 py-2 text-xs text-gray-400 border-b border-gray-700";const i=get("total-token-bar");i?i.before(t):
n.parentNode.insertBefore(t,n)}if(t.replaceChildren(),t.hidden=!e,!!e)if(e.available&&e.thread_id&&e.
message_id){const n=document.createElement("a");n.textContent="\u5206\u5C90\u5143\u306E\u30C1\u30E3\u30C3\u30C8\u3092\u958B\u304F",
n.className="text-blue-400 hover:underline",n.href="/c/"+encodeURIComponent(e.thread_id)+"?message="+
Number(e.message_id),n.onclick=i=>{i.preventDefault(),loadMessages(e.thread_id,{targetMessageId:e.message_id})},
t.appendChild(n)}else t.textContent="\u5206\u5C90\u5143\u306E\u30C1\u30E3\u30C3\u30C8\u306F\u5229\u7528\u3067\u304D\u307E\u305B\u3093"}
l(renderBranchOrigin,"renderBranchOrigin");function displayMissingMessageFiles(e,t){const n=l(i=>{try{
const a=new URL(i,location.origin);return a.origin===location.origin?decodeURIComponent(a.pathname).
replace(/^\/files\/(thumb\/)?/,""):""}catch{return String(i)}},"normalize");for(const i of t){if(!i.
missing_files||!i.missing_files.length)continue;const a=e.querySelector("#msg-"+Number(i.id));if(!a)
continue;const o=new Set(i.missing_files.flatMap(r=>{const c=String(r).replace(/^\/files\//,"");return[
c,c.replace(/^\d+\//,"")]}));a.querySelectorAll("img[src], a[href], audio[src], video[src], source[s\
rc], .file-thumb[onclick]").forEach(r=>{let c=n(r.getAttribute("src")||r.getAttribute("href")||"");if(r.
classList.contains("file-thumb")){const m=(r.getAttribute("onclick")||"").match(/window.open\('([^']+)'/);
m&&(c=n(m[1]))}if(!o.has(c))return;const d=document.createElement("span");d.className="inline-block \
rounded bg-gray-800 p-3 text-xs text-gray-400",d.textContent="\u30D5\u30A1\u30A4\u30EB\u304C\u3042\u308A\u307E\u305B\u3093",
d.title=c.split("/").pop();const u=r.closest(".chat-image-frame")||(r.tagName==="SOURCE"?r.parentNode:
r);u&&a.contains(u)&&u.replaceWith(d)})}}l(displayMissingMessageFiles,"displayMissingMessageFiles");
const SPLIT_COMPRESSION_KEY="image_split_compression",splitState={files:[],index:0,image:null,release:null,
revision:0,busy:!1,urls:[]};function splitClamp(e,t,n,i){const a=Number.parseInt(e,10);return Number.
isFinite(a)?Math.max(t,Math.min(n,a)):i}l(splitClamp,"splitClamp");function chooseSplitGrid(e,t,n){const i=splitClamp(
e,2,30,4);let a={columns:i,rows:1},o=1/0;for(let r=1;r<=i;r++){if(i%r)continue;const c=i/r,d=Math.abs(
Math.log(Math.max(1,t)/r/(Math.max(1,n)/c)));(d<o-1e-9||Math.abs(d-o)<=1e-9&&(t>=n?r>a.columns:c>a.rows))&&
(a={columns:r,rows:c},o=d)}return a}l(chooseSplitGrid,"chooseSplitGrid");function splitTiles(e,t,n,i){
const a=splitClamp(i,0,50,10)/100,o=Math.round(e/n.columns*a/2),r=Math.round(t/n.rows*a/2),c=[];for(let d=0;d<
n.rows;d++)for(let u=0;u<n.columns;u++){const m=Math.floor(u*e/n.columns),g=Math.floor((u+1)*e/n.columns),
b=Math.floor(d*t/n.rows),y=Math.floor((d+1)*t/n.rows);c.push({index:c.length,row:d,column:u,cellLeft:m,
cellTop:b,cellRight:g,cellBottom:y,left:Math.max(0,m-o),top:Math.max(0,b-r),right:Math.min(e,g+o),bottom:Math.
min(t,y+r)})}return c}l(splitTiles,"splitTiles");function splitFits(e,t,n){return Math.floor(t/e.columns)>=
16&&Math.floor(n/e.rows)>=16}l(splitFits,"splitFits");function splitTileCaption(e,t,n,i){return`Tile\
 ${e.index+1}/${t.columns*t.rows}  row ${e.row+1}/${t.rows}, col ${e.column+1}/${t.columns}  x ${e.left}\
-${e.right}, y ${e.top}-${e.bottom} of ${n}x${i}`}l(splitTileCaption,"splitTileCaption");function splitBaseName(e){
return String(e).split("/").pop().replace(/\.[^.]*$/,"").replace(/[\\/:*?"<>|\s]+/g,"_").replace(/^[_.]+|[_.]+$/g,
"").slice(0,80)||"image"}l(splitBaseName,"splitBaseName");function splitTileName(e,t,n){const i=n.columns*
n.rows;return`${e}_part${String(t.index+1).padStart(String(i).length,"0")}of${i}_r${t.row+1}c${t.column+
1}.png`}l(splitTileName,"splitTileName");function readSplitCompression(){let e;try{e=JSON.parse(localStorage.
getItem(SPLIT_COMPRESSION_KEY)||"{}")}catch{}return e=e&&typeof e=="object"?e:{},{enabled:e.enabled!==
!1,maxSizeMB:Math.max(.1,Math.min(10,Number(e.maxSizeMB)||1)),maxDimension:splitClamp(e.maxDimension,
256,8192,1920),outputType:["original","image/jpeg","image/png","image/webp"].includes(e.outputType)?
e.outputType:"original",formatOnly:e.formatOnly===!0}}l(readSplitCompression,"readSplitCompression");
function splitOptions(){return{pieces:splitClamp(get("image-split-pieces").value,2,30,4),overlap:splitClamp(
get("image-split-overlap").value,0,50,10),includeOriginal:get("image-split-original").checked,markOriginal:get(
"image-split-mark-original").checked,markPieces:get("image-split-mark-pieces").checked}}l(splitOptions,
"splitOptions");function splitCanvas(e,t){const n=document.createElement("canvas");if(n.width=e,n.height=
t,n.width!==e||n.height!==t||!n.getContext("2d"))throw new Error("\u753B\u50CF\u304C\u5927\u304D\u3059\u304E\u308B\u305F\u3081\u51E6\u7406\u3067\u304D\u307E\u305B\u3093\u3002");
return n}l(splitCanvas,"splitCanvas");async function loadSplitImage(e){const t=URL.createObjectURL(e),
n=new Image;try{return await new Promise((i,a)=>{n.onload=i,n.onerror=()=>a(new Error(`\u753B\u50CF\u3092\u8AAD\u307F\u8FBC\u3081\u307E\u305B\u3093: ${e.
name}`)),n.src=t}),{image:n,release:l(()=>{n.src="",URL.revokeObjectURL(t)},"release")}}catch(i){throw URL.
revokeObjectURL(t),i}}l(loadSplitImage,"loadSplitImage");function drawSplitOverview(e,t,n,i,a,o){const r=e.
getContext("2d"),c=e.width/n,d=e.height/i;r.drawImage(t,0,0,e.width,e.height);const u=o[0],m=u.right-
u.cellRight,g=u.bottom-u.cellBottom;r.fillStyle="rgba(250,204,21,0.18)";const b=[];for(let v=1;v<a.columns;v++){
const k=Math.floor(v*n/a.columns);r.fillRect((k-m)*c,0,2*m*c,e.height),b.push([k*c,0,k*c,e.height])}
for(let v=1;v<a.rows;v++){const k=Math.floor(v*i/a.rows);r.fillRect(0,(k-g)*d,e.width,2*g*d),b.push(
[0,k*d,e.width,k*d])}drawSplitLines(r,b,Math.max(2,Math.min(5,Math.max(e.width,e.height)/400)),!1);const y=Math.
max(14,Math.min(64,Math.min(e.width/a.columns,e.height/a.rows)*.18));r.font=`bold ${y}px monospace`,
r.textAlign="center",r.textBaseline="middle";for(const v of o){const k=(v.cellLeft+v.cellRight)/2*c,
_=(v.cellTop+v.cellBottom)/2*d;r.lineWidth=Math.max(2,y/10),r.strokeStyle="rgba(0,0,0,0.7)",r.strokeText(
String(v.index+1),k,_),r.fillStyle="#facc15",r.fillText(String(v.index+1),k,_)}}l(drawSplitOverview,
"drawSplitOverview");function drawSplitLines(e,t,n,i){e.save(),e.lineWidth=n,e.strokeStyle="rgba(250\
,204,21,0.6)",e.shadowColor="rgba(0,0,0,0.7)",e.shadowBlur=2,i&&e.setLineDash([n*4,n*3]),e.beginPath(),
t.forEach(([a,o,r,c])=>{e.moveTo(a,o),e.lineTo(r,c)}),e.stroke(),e.restore()}l(drawSplitLines,"drawS\
plitLines");async function splitCanvasFile(e,t){try{const n=await new Promise((i,a)=>e.toBlob(o=>o?i(
o):a(new Error("\u753B\u50CF\u3092\u66F8\u304D\u51FA\u305B\u307E\u305B\u3093\u3002")),"image/png"));
return new File([n],t,{type:"image/png"})}finally{e.width=0,e.height=0}}l(splitCanvasFile,"splitCanv\
asFile");async function renderSplitFiles(e,t,n){const i=await loadSplitImage(e),a=i.image;try{const o=a.
naturalWidth,r=a.naturalHeight,c=chooseSplitGrid(t.pieces,o,r);if(!splitFits(c,o,r))throw new Error(
`\u753B\u50CF\u304C\u5C0F\u3055\u3059\u304E\u308B\u305F\u3081${t.pieces}\u679A\u306B\u5206\u5272\u3067\u304D\u307E\u305B\u3093: ${e.
name}`);const d=splitTiles(o,r,c,t.overlap),u=splitBaseName(e.name),m=[],g=l(async b=>{m.push(await applyImageCompression(
b,n))},"append");if(t.includeOriginal)if(t.markOriginal){const b=splitCanvas(o,r);drawSplitOverview(
b,a,o,r,c,d),await g(await splitCanvasFile(b,`${u}_split_grid.png`))}else await g(e);for(const b of d){
const y=b.right-b.left,v=b.bottom-b.top;let k=Math.max(12,Math.min(40,Math.max(y,v)/45)),_=0;const C=splitTileCaption(
b,c,o,r);if(t.markPieces){const B=splitCanvas(1,1),N=B.getContext("2d");N.font=`bold ${k}px monospac\
e`,k=Math.max(6,k*Math.min(1,y*.96/N.measureText(C).width)),_=Math.max(12,Math.floor(k*1.8)),B.width=
0}const L=splitCanvas(y,v+_),F=L.getContext("2d");if(_&&(F.fillStyle="#111827",F.fillRect(0,0,y,_)),
F.drawImage(a,b.left,b.top,y,v,0,_,y,v),t.markPieces){F.fillStyle="#fff",F.font=`bold ${k}px monospa\
ce`,F.textBaseline="middle",F.fillText(C,y*.02,_/2);const B=[];for(const N of[b.cellLeft,b.cellRight])
N>b.left&&N<b.right&&B.push([N-b.left,_,N-b.left,_+v]);for(const N of[b.cellTop,b.cellBottom])N>b.top&&
N<b.bottom&&B.push([0,_+N-b.top,y,_+N-b.top]);drawSplitLines(F,B,Math.max(1.5,Math.min(4,Math.max(y,
v)/500)),!0)}await g(await splitCanvasFile(L,splitTileName(u,b,c)))}return m}finally{i.release()}}l(
renderSplitFiles,"renderSplitFiles");function clearSplitDownloads(){splitState.urls.forEach(e=>URL.revokeObjectURL(
e)),splitState.urls=[],get("image-split-downloads").replaceChildren()}l(clearSplitDownloads,"clearSp\
litDownloads");function closeImageSplit(){!get("image-split-modal")||splitState.busy||(splitState.revision++,
splitState.release&&splitState.release(),splitState.release=null,splitState.image=null,splitState.files=
[],clearSplitDownloads(),get("image-split-preview").width=0,hideModal("image-split-compression-modal"),
hideModal("image-split-modal"))}l(closeImageSplit,"closeImageSplit");async function openImageSplit(e){
const t=Array.from(e).filter(Boolean);t.length&&(t.length>10&&showToast("\u753B\u50CF\u306E\u5206\u5272\u306F\u4E00\u5EA6\u306B10\u679A\u307E\u3067\u3067\u3059\u3002\u5148\u982D10\u679A\u306E\u307F\u4F7F\u3044\u307E\
\u3059\u3002","warning",!0),!splitState.busy&&(closeImageSplit(),splitState.files=t.slice(0,10),splitState.
index=0,showModal("image-split-modal"),await loadSplitPreview()))}l(openImageSplit,"openImageSplit");
async function loadSplitPreview(){const e=++splitState.revision;splitState.release&&splitState.release(),
splitState.release=null,splitState.image=null,get("image-split-status").textContent="\u8AAD\u307F\u8FBC\u307F\u4E2D...";
try{const t=await loadSplitImage(splitState.files[splitState.index]);if(e!==splitState.revision){t.release();
return}splitState.image=t.image,splitState.release=t.release,get("image-split-status").textContent="",
updateSplitPreview()}catch(t){e===splitState.revision&&(get("image-split-status").textContent=t.message,
updateSplitPreview())}}l(loadSplitPreview,"loadSplitPreview");function updateSplitPreview(){const e=splitOptions(),
t=splitState.image,n=get("image-split-preview");get("image-split-mark-original").disabled=!e.includeOriginal||
splitState.busy,get("image-split-page").textContent=`${splitState.index+1} / ${splitState.files.length}\
\uFF08\u3059\u3079\u3066\u540C\u3058\u8A2D\u5B9A\u3067\u5206\u5272\u3057\u307E\u3059\uFF09`,get("ima\
ge-split-prev").disabled=splitState.busy||splitState.index===0,get("image-split-next").disabled=splitState.
busy||splitState.index>=splitState.files.length-1,get("image-split-count").textContent=`\u4F5C\u6210\u3055\u308C\u308B\u753B\u50CF: ${(e.
pieces+Number(e.includeOriginal))*splitState.files.length}\u679A`;let i=!1;if(t){const a=t.naturalWidth,
o=t.naturalHeight,r=chooseSplitGrid(e.pieces,a,o);i=splitFits(r,a,o);const c=Math.min(1,800/a,520/o);
n.width=Math.round(a*c),n.height=Math.round(o*c),i?drawSplitOverview(n,t,a,o,r,splitTiles(a,o,r,e.overlap)):
n.getContext("2d").drawImage(t,0,0,n.width,n.height),get("image-split-dimensions").textContent=i?`${r.
columns}\u5217 \xD7 ${r.rows}\u884C\u30FB1\u679A\u3042\u305F\u308A\u7D04 ${Math.floor(a/r.columns)}\xD7${Math.
floor(o/r.rows)} px\uFF08\u5143\u753B\u50CF ${a}\xD7${o} px\uFF09`:`\u3053\u306E\u753B\u50CF\u306F\u5C0F\u3055\u3059\u304E\u308B\u305F\u3081${e.
pieces}\u679A\u306B\u5206\u5272\u3067\u304D\u307E\u305B\u3093\u3002\u5206\u5272\u6570\u3092\u6E1B\u3089\u3057\u3066\u304F\u3060\u3055\u3044\u3002`}else
n.width=0,get("image-split-dimensions").textContent="";get("image-split-save").disabled=get("image-s\
plit-attach").disabled=splitState.busy||!i}l(updateSplitPreview,"updateSplitPreview");function setSplitBusy(e){
splitState.busy=e,get("image-split-modal").querySelectorAll("input,button").forEach(t=>{t.disabled=e}),
updateSplitPreview()}l(setSplitBusy,"setSplitBusy");async function runImageSplit(...e){return window.
ActivityLog?window.ActivityLog.operation("image_split",()=>runImageSplitLogged.apply(this,e)):runImageSplitLogged.
apply(this,e)}l(runImageSplit,"runImageSplit");async function runImageSplitLogged(e){var i;if(splitState.
busy)return;const t=splitOptions(),n=readSplitCompression();if(e&&browserFastModeEnabled&&browserFastLocalFiles.
size+splitState.files.length*(t.pieces+Number(t.includeOriginal))>BROWSER_FAST_MAX_IMAGES){get("imag\
e-split-status").textContent="\u9AD8\u901F\u30E2\u30FC\u30C9\u306E\u753B\u50CF\u306F4\u679A\u30FB\u5408\u8A0812MB\u307E\u3067\u3067\u3059";
return}setSplitBusy(!0),clearSplitDownloads();try{const a=[];splitState.release&&splitState.release(),
splitState.release=null,splitState.image=null;for(let o=0;o<splitState.files.length;o++)get("image-s\
plit-status").textContent=`\u51E6\u7406\u4E2D... ${o+1} / ${splitState.files.length}`,a.push(...await renderSplitFiles(
splitState.files[o],t,n));if(e){const o=Array.from(browserFastLocalFiles.values()).reduce((r,c)=>r+c.
file.size,0);if(browserFastModeEnabled&&o+a.reduce((r,c)=>r+c.size,0)>BROWSER_FAST_MAX_BYTES)throw new Error(
"\u9AD8\u901F\u30E2\u30FC\u30C9\u306E\u753B\u50CF\u306F4\u679A\u30FB\u5408\u8A0812MB\u307E\u3067\u3067\u3059");
await handleFiles(a,{skipCompression:!0}),setSplitBusy(!1),closeImageSplit()}else{for(const o of a){
const r=URL.createObjectURL(o);splitState.urls.push(r);const c=document.createElement("a");c.href=r,
c.download=o.name,c.textContent=o.name,c.className="block underline",get("image-split-downloads").append(
c),c.click()}get("image-split-status").textContent=`${a.length}\u679A\u306E\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9\u3092\u958B\u59CB\u3057\u307E\u3057\u305F\u3002\u4FDD\u5B58\u3055\u308C\u306A\u3044\u753B\u50CF\u306F\u4E0B\u306E\u30EA\u30F3\u30AF\u304B\u3089\u4FDD\u5B58\u3067\u304D\u307E\
\u3059\u3002`}}catch(a){(i=window.ActivityLog)==null||i.log("image_split.error"),get("image-split-st\
atus").textContent=a.message||"\u753B\u50CF\u3092\u5206\u5272\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\u3002"}finally{
if(setSplitBusy(!1),splitState.files.length){const a=get("image-split-status").textContent;await loadSplitPreview(),
get("image-split-status").textContent=a}}}l(runImageSplitLogged,"runImageSplitLogged");function openSplitCompression(){
const e=readSplitCompression(),t="image-split-compression";get(`${t}-enabled`).checked=e.enabled,get(
`${t}-output-type`).value=e.outputType,get(`${t}-format-only`).checked=e.formatOnly,get(`${t}-max-si\
ze`).value=e.maxSizeMB,get(`${t}-max-dim`).value=e.maxDimension,syncSplitCompressionUi(),showModal(`${t}\
-modal`)}l(openSplitCompression,"openSplitCompression");function syncSplitCompressionUi(){const e="i\
mage-split-compression";for(const t of["size","dim"]){const n=get(`${e}-format-only`).checked;get(`${e}\
-max-${t}`).disabled=n,get(`${e}-${t}-wrap`).style.opacity=n?"0.4":"1"}}l(syncSplitCompressionUi,"sy\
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
"error",!0);return}try{await(await ensureAnimeDenoiseLoaded()).openForLocalFile(t,{onAttachNewFile:l(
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
map(F=>F.getBoundingClientRect()),r=Math.min(...o.map(F=>F.left)),c=Math.min(...o.map(F=>F.top)),d={
left:r,top:c,width:Math.max(...o.map(F=>F.right))-r,height:Math.max(...o.map(F=>F.bottom))-c},u=window.
matchMedia("(prefers-reduced-motion: reduce)").matches,m={navigation:threadLoadSequence,text:t.value,
images:currentImageUrls,mask:currentMaskImage,quote:currentQuote,quoteId:currentQuoteMessageId,rows:n?
Array.from(n.childNodes):[],files:new Map(browserFastLocalFiles),markers:new Set(markerAppliedUploads),
progress:uploadProgressState},g=document.createElement("div");g.hidden=!0,g.className="prompt-send-h\
eld-files",g.setAttribute("aria-hidden","true"),g.append(...m.rows),document.body.appendChild(g);let b=!1,
y=!1,v=!1;const k=l(()=>{b=!0},"onInput");t.addEventListener("input",k),t.value="",["file-input","ph\
oto-input","mask-input"].forEach(F=>{const B=get(F);B&&(B.value="")}),t.style.height="auto",currentImageUrls=
[],currentMaskImage=null,browserFastLocalFiles.clear(),markerAppliedUploads.clear(),uploadProgressState=
{total:0,completed:0,active:0,perFilePct:{}},n&&n.replaceChildren(),clearQuote(),typeof window.resetMathStepEditContext==
"function"&&window.resetMathStepEditContext(),updateFilePreview(),schedulePromptTokenEstimate(!0),updateMaskPreview();
let _;i&&e&&!u&&i.animate&&(_=i.animate([{height:a+"px"},{height:i.getBoundingClientRect().height+"p\
x"}],{duration:350,easing:"cubic-bezier(0.22, 1, 0.36, 1)"}));const C=l(()=>{!y||v||(m.files.forEach(
F=>{var N,P;const B=(P=(N=F==null?void 0:F.rowObj)==null?void 0:N.row)==null?void 0:P.getAttribute("\
data-local-url");B&&URL.revokeObjectURL(B)}),g.remove())},"releaseFiles"),L=l((F,B=!0)=>{y||(y=!0,F=
F&&m.navigation===threadLoadSequence,v=F,t.removeEventListener("input",k),F?(!b&&!t.value&&(t.value=
m.text,t.style.height="auto",t.style.height=Math.min(t.scrollHeight,150)+"px"),currentImageUrls=Array.
from(new Set([...m.images,...currentImageUrls])),currentMaskImage||(currentMaskImage=m.mask),m.files.
forEach((N,P)=>browserFastLocalFiles.set(P,N)),m.markers.forEach(N=>markerAppliedUploads.add(N)),n&&
n.prepend(...m.rows),g.remove(),!currentQuote&&m.quote&&(currentQuote=m.quote,currentQuoteMessageId=
m.quoteId,renderQuoteBarContent(m.quote),get("quote-bar").classList.add("visible")),uploadProgressState.
total||(uploadProgressState=m.progress),updateFilePreview(),updateMaskPreview(),schedulePromptTokenEstimate(
!0)):B&&C())},"finish");return{source:d,canRetry:l(()=>!b&&m.navigation===threadLoadSequence,"canRet\
ry"),stopDock:l(()=>_==null?void 0:_.cancel(),"stopDock"),files:m.files,releaseFiles:C,accept:l((F=!0)=>L(
!1,F),"accept"),restore:l(()=>L(!0),"restore")}}l(takePromptForSend,"takePromptForSend");function animatePromptToMessage(e,t,n){
var g;let i,a=0,o=!1;const r=[],c=get("chat-container"),d=get("prompt-input"),u=window.matchMedia("(\
prefers-reduced-motion: reduce)"),m=l(()=>{var b,y;o||(o=!0,(b=window.ActivityLog)==null||b.log("ui.\
hide"),t.stopDock(),cancelAnimationFrame(a),r.forEach(v=>v.cancel()),i==null||i.remove(),e==null||e.
classList.remove("prompt-send-hidden"),window.removeEventListener("resize",m),window.removeEventListener(
"popstate",m),window.removeEventListener("pagehide",m),document.removeEventListener("visibilitychang\
e",m),c==null||c.removeEventListener("wheel",m),c==null||c.removeEventListener("touchstart",m),d==null||
d.removeEventListener("input",m),(y=window.visualViewport)==null||y.removeEventListener("resize",m),
u.removeEventListener("change",m))},"stop");if(!n||u.matches||!e||!Element.prototype.animate)return m;
try{e.classList.remove("fade-in"),e.classList.add("prompt-send-hidden"),a=requestAnimationFrame(()=>{
var b;try{if(!e.isConnected)return m();const y=e.querySelector(".message-bubble"),v=y.getBoundingClientRect(),
k=c.getBoundingClientRect();if(!v.width||!v.height||v.bottom<=k.top||v.top>=k.bottom)return m();const _=t.
source;i=y.cloneNode(!0),i.removeAttribute("id"),i.querySelectorAll("[id]").forEach(P=>P.removeAttribute(
"id")),i.querySelectorAll(".msg-controls-sticky, .msg-controls, video, audio").forEach(P=>P.remove()),
i.classList.add("prompt-send-overlay"),i.setAttribute("aria-hidden","true"),i.inert=!0,Object.assign(
i.style,{width:v.width+"px",height:v.height+"px",left:v.left+"px",top:v.top+"px"}),document.body.appendChild(
i),(b=window.ActivityLog)==null||b.log("ui.show");const C=Math.min(_.width/v.width,Math.max(_.height,
42)/v.height,1),L=_.left+(_.width-v.width*C)/2-v.left,F=_.top+(_.height-v.height*C)/2-v.top,B=i.animate(
[{transform:`translate(${L}px, ${F}px) scale(${C})`,borderRadius:"12px",backgroundColor:getComputedStyle(
get("input-row")).backgroundColor},{transform:"translate(0, 0) scale(1)",borderRadius:getComputedStyle(
y).borderRadius,backgroundColor:getComputedStyle(y).backgroundColor}],{duration:350,easing:"cubic-be\
zier(0.22, 1, 0.36, 1)",fill:"both"});r.push(B),r.push(i.animate([{opacity:1,offset:0},{opacity:1,offset:.8},
{opacity:0}],{duration:350,fill:"both"})),e.classList.remove("prompt-send-hidden"),r.push(y.animate(
[{opacity:0,offset:0},{opacity:0,offset:.8},{opacity:1}],{duration:350,fill:"both"}));const N=l(()=>{
if(!e.isConnected||!userAutoScroll||document.hidden)return m();const P=y.getBoundingClientRect();i.style.
left=P.left+"px",i.style.top=P.top+"px",a=requestAnimationFrame(N)},"watch");a=requestAnimationFrame(
N),B.finished.then(m,m)}catch{console.warn("Prompt send animation failed"),m()}}),window.addEventListener(
"resize",m),window.addEventListener("popstate",m),window.addEventListener("pagehide",m),document.addEventListener(
"visibilitychange",m),c.addEventListener("wheel",m,{passive:!0}),c.addEventListener("touchstart",m,{
passive:!0}),d.addEventListener("input",m),(g=window.visualViewport)==null||g.addEventListener("resi\
ze",m),u.addEventListener("change",m)}catch{console.warn("Prompt send animation failed"),m()}return m}
l(animatePromptToMessage,"animatePromptToMessage");let costPricing=null,costPricingFailed=!1,costBarPath=[],
costBarReady=!1;const COST_ESTIMATE_NOTE="\u6709\u6599API\u306E\u901A\u5E38\u6599\u91D1\u306B\u3088\u308B\u6982\u7B97\uFF08USD\uFF09\u3002\u56DE\u7B54\u3054\u3068\u306E\u4FDD\u5B58\u6E08\u307F\u30E2\u30C7\u30EB\u3067\u8A08\u7B97\u3057\u307E\u3059\u3002\u5165\u529B\u4F7F\u7528\u91CF\u304C\u306A\u3044\u56DE\u7B54\u306F\u4F1A\u8A71\u5C65\u6B74\u304B\u3089\u63A8\
\u5B9A\u3057\u307E\u3059\u3002\u30E2\u30C7\u30EBAPI\u306E\u547C\u3073\u51FA\u3057\u3054\u3068\u306B\u5165\u529B\u30FB\u51FA\u529B\uFF08Thinking\u3092\u542B\u3080\uFF09\u3092\u5408\u7B97\u3057\u307E\u3059\u3002Ideogram\u306F\u30E2\u30C7\u30EB\u30FB\u54C1\u8CEA\u30FB\u901F\u5EA6\u30FB\u51E6\u7406\u5225\u306E\u5358\u4FA1\u3068\u753B\u50CF\u679A\u6570\u3067\u8A08\u7B97\u3057\u307E\u3059\u3002\u5358\u4FA1\u672A\u516C\u8868\u306E\u8A2D\u5B9A\u306F\u516C\u8868\u6700\u5B89\u5024\u3092\u4E0B\u9650\u3068\u3057\
\u3066\u300C\u4EE5\u4E0A\u30FB\u4E00\u90E8\u672A\u7B97\u5165\u300D\u3067\u8868\u793A\u3057\u307E\u3059\u3002\u4F7F\u7528\u91CF\u672A\u53D6\u5F97\u306E\u547C\u3073\u51FA\u3057\u306F\u4E00\u90E8\u672A\u7B97\u5165\u3067\u3059\u3002API\u5831\u544A\u306E\u30AD\u30E3\u30C3\u30B7\u30E5\u8AAD\u8FBC\u30FB\u66F8\u8FBC\u3068\u691C\u7D22\u306A\u3069\u306E\u8FFD\u52A0\u6599\u91D1\u3092\u542B\u307F\u307E\u3059\u3002Batch API\u306F\u4E8B\u696D\u8005\u3054\u3068\u306E\u5272\u5F15\u7387\uFF08\u5272\u5F15\u306E\u306A\u3044\u4E8B\u696D\u8005\u3092\u542B\
\u3080\uFF09\u3001Gemini Flex\u306F\u6A19\u6E96\u6599\u91D1\u306E50%\u3067\u8A08\u7B97\u3057\u3001\u5272\u5F15\u5BFE\u8C61\u5916\u306E\u30AD\u30E3\u30C3\u30B7\u30E5\u8AAD\u8FBC\u306F\u901A\u5E38\u5358\u4FA1\u306E\u307E\u307E\u3067\u3059\u3002\u4FDD\u5B58\u6642\u9593\u3084\u5B9F\u884C\u6642\u9593\u306A\u3069\u53D6\u5F97\u3067\u304D\u306A\u3044\u8AB2\u91D1\u60C5\u5831\u306F\u4E00\u90E8\u672A\u7B97\u5165\u3067\u3059\u3002\u305D\u306E\u4ED6\u306E\u753B\u50CF\u30FB\u97F3\u58F0\u30FB\u52D5\u753B\u751F\u6210\u3001\u7A0E\u3001\u7121\
\u6599\u67A0\u30FB\u500B\u5225\u5951\u7D04\u306F\u542B\u307F\u307E\u305B\u3093\u3002\u6642\u9593\u5E2F\u3084\u5165\u529B\u7A2E\u5225\u3067\u5358\u4FA1\u304C\u7570\u306A\u308B\u5834\u5408\u306F\u7BC4\u56F2\u3067\u8868\u793A\u3057\u307E\u3059\u3002\u904E\u53BB\u306E\u8ACB\u6C42\u984D\u3092\u518D\u73FE\u3059\u308B\u3082\u306E\u3067\u306F\u3042\u308A\u307E\u305B\u3093\u3002";
function costTokenNumber(e){if(e==null||e==="")return null;const t=Number(e);return Number.isFinite(
t)&&t>=0?t:null}l(costTokenNumber,"costTokenNumber");function costCacheUsage(e){let t=e;if(typeof e==
"string"){if(!e.includes("cache_"))return null;try{t=JSON.parse(e)}catch{return null}}if(!t||typeof t!=
"object"||!Array.isArray(t.pricing_calls))return null;let n=0,i=0,a=!1;const o={};for(const r of t.pricing_calls){
if(!r||typeof r!="object")continue;const c=costTokenNumber(r.cache_read_tokens),d=costTokenNumber(r.
cache_write_tokens);let u=0;for(const m of["5m","1h","30m","12h"]){const g=costTokenNumber(r[`cache_\
write_${m}_tokens`]);g!==null&&(o[m]=(o[m]||0)+g,u+=g,a=!0)}(c!==null||d!==null)&&(a=!0),n+=c||0,i+=
Math.max(d||0,u)}return a?{read:n,write:i,ttls:o}:null}l(costCacheUsage,"costCacheUsage");function costRate(e,t,n){
const i=e&&(e.aliases[t]||t),a=e&&e.models[i];if(!a)return null;const o={...a};for(const r of o.changes||
[])n>=r.from&&Object.assign(o,r);return o}l(costRate,"costRate");function addRequestCost(e,t,n,i,a=!1,o=!1,r=!1){
if(e.requests++,String(t.model).startsWith("grok-")&&Number.isSafeInteger(t.cost_in_usd_ticks)&&t.cost_in_usd_ticks>=
0){const _=t.cost_in_usd_ticks/1e10;e.low+=_,e.high+=_,e.breakdown&&addBreakdownPart(e.breakdown,"ot\
her",_,_),e.cache_saving&&addCacheSavingPart(e.cache_saving,0,0,_,_,!1),e.priced++,t.complete===!1&&
e.unpriced++;return}const c=costRate(n,t.model,i);if(!c){e.unpriced++;return}if((r||t.api_key_source===
"gemini_free")&&c.provider==="google"&&c.free_tier_supported){e.priced++,t.complete===!1&&e.unpriced++;
return}if(c.unit&&c.unit!=="token"){requestUnitCost(e,t,c,a,o);return}const d=costTokenNumber(t.input_tokens),
u=costTokenNumber(t.output_tokens),m=costTokenNumber(t.cache_storage_tokens),g=costTokenNumber(t.cache_storage_ttl_seconds);
if(d===null&&u===null&&m!==null&&g!==null){if(c.cache_storage_per_hour!=null){const _=m*c.cache_storage_per_hour*
(g/3600)/1e6;e.low+=_,e.high+=_,e.breakdown&&addBreakdownPart(e.breakdown,"cache_storage",_,_),e.cache_saving&&
addCacheSavingPart(e.cache_saving,-_,-_,0,0,!0),e.priced++,t.complete===!1&&e.unpriced++}else e.unpriced++;
return}const b=c.image_per_image&&t.images!=null||c.audio_tokens_per_second&&(t.audio_in_ms!=null||t.
audio_out_ms!=null||t.duration_ms!=null);if(d===null&&u===null&&!b){e.unpriced++;return}const y=c.threshold!=
null&&(c.threshold_inclusive?(d||0)>=c.threshold:(d||0)>c.threshold);y&&e.long++;const v=requestTokenCost(
t,c,y,a,o);e.low+=v.low,e.high+=v.high,e.breakdown&&v.breakdown&&mergeCostBreakdown(e.breakdown,v.breakdown),
e.cache_saving&&v.cache_saving&&mergeCacheSaving(e.cache_saving,v.cache_saving),v.lowerBound&&(e.lowerBound=
!0),e.priced++,((d===null||u===null)&&!v.derived||t.complete===!1||v.incomplete)&&e.unpriced++}l(addRequestCost,
"addRequestCost");function legacyImageRequest(e,t){let n=e.image_url;try{typeof n=="string"&&(n=JSON.
parse(n))}catch{n=n?[n]:[]}const i=Array.isArray(n)?n.length:0,a=t.get(String(e.parent_id)),o=(a==null?
void 0:a.prompt_options)||{};let r=a==null?void 0:a.image_url,c=Array.isArray(r)?r.length>0:!!r&&r!==
"[]"&&r!=="null",d=a;const u=new Set;for(;!c&&(d==null?void 0:d.parent_id)!=null&&!u.has(String(d.id));)
u.add(String(d.id)),d=t.get(String(d.parent_id)),(d==null?void 0:d.role)==="assistant"&&d.image_url&&
d.image_url!=="[]"&&d.image_url!=="null"&&(c=!0);const m=String(e.model||"");if(m.startsWith("gpt-im\
age-"))return{model:e.model,images:i||1,operation:c?"edit":"generate",quality:o.gpt_image_quality||"\
auto",size:o.gpt_image_size||"auto",complete:!!a};if(m.startsWith("grok-imagine-image"))return{model:e.
model,images:i||1,operation:c?"edit":"generate",quality:o.grok_image_quality||"medium",resolution:o.
grok_image_resolution||"1k",input_images:c?1:0,complete:!!a};const g=e.model==="ideogram-4.6",b=["re\
move_object","remove_background"].includes(o.ideogram_operation)?o.ideogram_operation:c&&(g||e.model===
"ideogram-4.5")?"edit":"generate";let y=o.ideogram_quality;(!["very_low","low","medium","high"].includes(
y)||y==="very_low"&&b==="generate"&&!g)&&(y=b==="edit"||g?"medium":"high");let v=null;if(g){const _=String(
o.ideogram_resolution||"").toLowerCase();b==="generate"?v=_==="4k"&&y!=="very_low"?"4k":_==="2k"||_===
"4k"?"2k":"1k":y==="very_low"&&(v="2k")}const k=a?["turbo","default","quality"].includes(o.ideogram_speed)?
o.ideogram_speed:"default":null;return{model:e.model,images:i||null,operation:b,quality:y,speed:k,...v?
{resolution:v}:{},complete:!!a}}l(legacyImageRequest,"legacyImageRequest");
