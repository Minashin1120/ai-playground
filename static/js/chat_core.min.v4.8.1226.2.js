function isGeminiFlexModel(e){return GEMINI_FLEX_MODELS.has(String(e||"").trim().toLowerCase())}r(isGeminiFlexModel,
"isGeminiFlexModel");function updateGeminiFlexUi(e){const t=get("gemini-flex-container"),n=get("enab\
le-gemini-flex");if(!t||!n)return;const i=isGeminiFlexModel(e),a=get("enable-batch-mode"),o=get("ena\
ble-gemini-free-tier"),l=browserFastModeEnabled||!!(a&&a.checked)||!!(o&&o.checked);t.classList.toggle(
"hidden",!i),n.disabled=!i||l,(!i||l)&&(n.checked=!1),t.classList.toggle("ring-1",i&&n.checked),t.classList.
toggle("ring-lime-300",i&&n.checked)}r(updateGeminiFlexUi,"updateGeminiFlexUi");function setBrowserFastModeEnabled(e,t={}){
browserFastModeEnabled=!!e;const n=get("enable-browser-fast-mode");n&&(n.checked=browserFastModeEnabled);
const i=get("browser-fast-mode-container");i&&(i.classList.toggle("ring-1",browserFastModeEnabled),i.
classList.toggle("ring-amber-300",browserFastModeEnabled)),!browserFastModeEnabled&&t.clearKey!==!1&&
(browserFastApiKey="",browserFastApiKeyModel="",browserFastBootstrap=null),browserFastModeEnabled?applyBrowserFastModeRestrictions():
t.restoreOptions!==!1&&restoreBrowserFastModeOptions(),updateBatchUi(get("model-select")?get("model-\
select").value:"")}r(setBrowserFastModeEnabled,"setBrowserFastModeEnabled");function openBrowserFastModeModal(e=!0){
const t=get("browser-fast-mode-warning"),n=get("browser-fast-mode-ignore-row");t&&t.classList.toggle(
"hidden",!e),n&&n.classList.toggle("hidden",!e);const i=get("browser-fast-mode-key-description"),a=String(
get("model-select")?get("model-select").value:"Gemini");i&&(i.textContent=`${a} \u306E\u30E2\u30C7\u30EB\u5225\u30AD\u30FC \u2192 \u5171\u901AGemini\u30AD\u30FC\
\u306E\u9806\u306B\u3001\u30B5\u30FC\u30D0\u30FC\u304B\u3089\u81EA\u52D5\u53D6\u5F97\u3057\u307E\u3059\u3002`),
showModal("browser-fast-mode-modal")}r(openBrowserFastModeModal,"openBrowserFastModeModal");function browserFastBootstrapMatches(e,t,n,i){
if(!e||e.model!==t||String(e.thread_id||"")!==String(n||""))return!1;const a=typeof geminiFreeTierChecked==
"function"&&geminiFreeTierChecked();if(!!e.gemini_free_tier!==a)return!1;const o=typeof window.collectMathStepsSendOption==
"function"?window.collectMathStepsSendOption():!1;return!!e.math_steps!==o?!1:String(e.parent_id||"")===
String(i||"")}r(browserFastBootstrapMatches,"browserFastBootstrapMatches");async function fetchBrowserFastBootstrap(e=!1){
const t=String(get("model-select")?get("model-select").value:"").trim(),n=currentThreadId||null,i=n&&
currentParentId||null;if(!e&&browserFastBootstrapMatches(browserFastBootstrap,t,n,i)&&browserFastApiKey)
return browserFastBootstrap;const a=await apiFetch("/api/browser_fast_mode/bootstrap",{method:"POST",
headers:{"Content-Type":"application/json"},body:JSON.stringify({model:t,thread_id:n,parent_id:i,project_id:!n&&
typeof window.getActiveProjectId=="function"?window.getActiveProjectId():null,gemini_free_tier:typeof geminiFreeTierChecked==
"function"&&geminiFreeTierChecked(),math_steps:typeof window.collectMathStepsSendOption=="function"?
window.collectMathStepsSendOption():!1})}),o=await a.json().catch(()=>({}));if(!a.ok||!o.api_key)throw new Error(
o.error||"\u30B5\u30FC\u30D0\u30FC\u4FDD\u5B58\u6E08\u307F\u306EGemini API\u30AD\u30FC\u3092\u53D6\u5F97\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F");
return browserFastApiKey=String(o.api_key),browserFastApiKeyModel=t,browserFastBootstrap=Object.assign(
{},o,{gemini_free_tier:typeof geminiFreeTierChecked=="function"&&geminiFreeTierChecked()}),o}r(fetchBrowserFastBootstrap,
"fetchBrowserFastBootstrap");async function requestBrowserFastModeEnable(){const e=String(get("model\
-select")?get("model-select").value:"").toLowerCase();if(!e.startsWith("gemini-")||/(image|native-audio|tts|live)/.
test(e)){showToast("\u9AD8\u901F\u30E2\u30FC\u30C9\u306FGemini\u30C6\u30AD\u30B9\u30C8\u30E2\u30C7\u30EB\u5C02\u7528\u3067\u3059",
"warning",!0),setBrowserFastModeEnabled(!1);return}if(currentImageUrls.length||uploadProgressState.active>
0||browserFastLocalFiles.size){showToast("\u9AD8\u901F\u30E2\u30FC\u30C9\u3078\u5207\u308A\u66FF\u3048\u308B\u524D\u306B\u6DFB\u4ED8\u30D5\u30A1\u30A4\u30EB\u3092\u30AF\u30EA\u30A2\u3057\u3066\u304F\u3060\u3055\u3044",
"warning",!0),setBrowserFastModeEnabled(!1);return}const t=(()=>{try{return localStorage.getItem(BROWSER_FAST_IGNORE_WARNING_STORAGE)===
"1"}catch{return!1}})();if(t){try{await fetchBrowserFastBootstrap(!0),setBrowserFastModeEnabled(!0,{
clearKey:!1}),showToast("\u9AD8\u901F\u30E2\u30FC\u30C9\u3092\u6709\u52B9\u306B\u3057\u307E\u3057\u305F",
"warning",!1)}catch(n){setBrowserFastModeEnabled(!1),showToast(n.message||"\u9AD8\u901F\u30E2\u30FC\u30C9\u3092\u6709\u52B9\u5316\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F",
"error",!0)}return}openBrowserFastModeModal(!t)}r(requestBrowserFastModeEnable,"requestBrowserFastMo\
deEnable"),document.addEventListener("DOMContentLoaded",()=>{get("menu-btn")&&(get("menu-btn").onclick=
()=>{get("sidebar").classList.toggle("open"),get("overlay").classList.toggle("active")}),get("overla\
y")&&(get("overlay").onclick=()=>{get("sidebar").classList.remove("open"),get("overlay").classList.remove(
"active")})}),document.addEventListener("DOMContentLoaded",()=>{var Ri,Bi;initThemeFromServer(),applyLiquidGlassMode(
INITIAL_LIQUID_GLASS_ENABLED),updateCurrentChatHeaderUi();try{sessionStorage.removeItem("browser_fas\
t_mode_gemini_key")}catch{}const e=get("enable-browser-fast-mode");e&&(e.checked=!1,e.onchange=()=>{
if(e.checked){const u=get("enable-batch-mode");u&&u.checked&&(u.checked=!1),requestBrowserFastModeEnable()}else
setBrowserFastModeEnabled(!1)});const t=get("enable-gemini-free-tier");t&&t.addEventListener("change",
()=>{if(browserFastApiKey="",browserFastApiKeyModel="",browserFastBootstrap=null,t.checked){const u=get(
"enable-gemini-flex");u&&u.checked&&(u.checked=!1)}typeof updateGeminiFlexUi=="function"&&updateGeminiFlexUi(
get("model-select")?get("model-select").value:""),typeof schedulePromptTokenEstimate=="function"&&schedulePromptTokenEstimate(
!0)});const n=get("enable-gemini-flex");n&&n.addEventListener("change",()=>{const u=get("gemini-flex\
-container");if(u&&(u.classList.toggle("ring-1",n.checked),u.classList.toggle("ring-lime-300",n.checked)),
n.checked){const m=get("enable-gemini-free-tier");m&&m.checked&&(m.checked=!1,showToast("Flex\u306F\u6709\u6599\u67A0\u306E\u307F\u306E\
\u305F\u3081\u3001\u7121\u6599\u67A0\u3092\u89E3\u9664\u3057\u307E\u3057\u305F","info",!1));const h=get(
"enable-batch-mode");h&&h.checked&&(h.checked=!1),typeof updateBatchUi=="function"&&updateBatchUi(get(
"model-select")?get("model-select").value:"")}});const i=get("enable-batch-mode");i&&(i.onchange=()=>{
if(i.checked){browserFastModeEnabled&&setBrowserFastModeEnabled(!1);const u=get("enable-coding-mode");
u&&u.checked&&(u.checked=!1,typeof syncCodingModeUi=="function"&&syncCodingModeUi(!1),showToast("Bat\
ch API\u3067\u306FCoding Mode\u3092\u5229\u7528\u3067\u304D\u306A\u3044\u305F\u3081\u89E3\u9664\u3057\u307E\u3057\u305F",
"warning",!0))}updateBatchUi(get("model-select")?get("model-select").value:"")});const a=get("model-\
select");a&&a.addEventListener("change",()=>{setTimeout(()=>{if(!browserFastModeEnabled)return;const u=String(
a.value||"").toLowerCase();browserFastApiKey="",browserFastApiKeyModel="",browserFastBootstrap=null,
!u.startsWith("gemini-")||/(image|native-audio|tts|live|flash-cyber)/.test(u)?(setBrowserFastModeEnabled(
!1),a.dispatchEvent(new Event("change")),showToast("\u5BFE\u8C61\u5916\u30E2\u30C7\u30EB\u3092\u9078\u629E\u3057\u305F\u305F\u3081\u9AD8\u901F\u30E2\u30FC\u30C9\u3092\u89E3\u9664\u3057\u307E\u3057\u305F",
"warning",!0)):applyBrowserFastModeRestrictions()},0)});const o=get("browser-fast-mode-enable-btn");
o&&(o.onclick=async()=>{const u=o.innerHTML;o.disabled=!0,o.innerHTML='<i class="fas fa-spinner fa-s\
pin mr-1"></i>\u4FDD\u5B58\u6E08\u307F\u30AD\u30FC\u3092\u53D6\u5F97\u4E2D...';try{await fetchBrowserFastBootstrap(
!0);const m=get("browser-fast-mode-ignore-warning");if(m&&m.checked)try{localStorage.setItem(BROWSER_FAST_IGNORE_WARNING_STORAGE,
"1")}catch{}hideModal("browser-fast-mode-modal"),setBrowserFastModeEnabled(!0,{clearKey:!1}),showToast(
"\u9AD8\u901F\u30E2\u30FC\u30C9\u3092\u6709\u52B9\u306B\u3057\u307E\u3057\u305F\u3002\u751F\u6210\u4E2D\u306F\u518D\u8AAD\u307F\u8FBC\u307F\u3057\u306A\u3044\u3067\u304F\u3060\u3055\u3044\u3002",
"warning",!0)}catch(m){showToast(m.message||"\u4FDD\u5B58\u6E08\u307FGemini API\u30AD\u30FC\u3092\u53D6\u5F97\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F",
"error",!0)}finally{o.disabled=!1,o.innerHTML=u}});const l=get("browser-fast-mode-cancel-btn");l&&(l.
onclick=()=>{hideModal("browser-fast-mode-modal"),setBrowserFastModeEnabled(!1)});const c=document.getElementById(
"alpha-bar");setTimeout(()=>{if(c){const u=document.getElementById("version-display");if(u){const m=c.
getBoundingClientRect(),h=u.getBoundingClientRect(),v=h.left+h.width/2-(m.left+m.width/2),_=h.top+h.
height/2-(m.top+m.height/2);c.style.transform=`translate(${v}px, ${_}px) scale(0.1)`,c.style.opacity=
"0",setTimeout(()=>{u.classList.add("pulse-target"),setTimeout(()=>u.classList.remove("pulse-target"),
2e3),c.remove()},800)}else c.style.opacity="0",setTimeout(()=>c.remove(),1e3)}},3e3);function d(){const u=get(
"gpt-image-options");if(!u)return;isGptImageModel()?u.classList.remove("hidden"):u.classList.add("hi\
dden");const h=(get("model-select").value||"").toLowerCase().includes("gpt-image-2.6"),v=get("gpt-im\
age-format");get("gpt-image-complexity-wrap")&&get("gpt-image-complexity-wrap").classList.toggle("hi\
dden",!h),v&&(Array.from(v.options).forEach(A=>{A.hasAttribute("data-gpt-image-26")&&(A.hidden=!h)}),
!h&&v.value==="gif"&&(v.value="jpeg"));const _=h&&v&&v.value==="gif",M=get("gpt-image-compression-wr\
ap");v&&M&&(v.value==="png"||v.value==="gif"?M.classList.add("hidden"):M.classList.remove("hidden")),
get("gpt-image-gif-wrap")&&get("gpt-image-gif-wrap").classList.toggle("hidden",!_)}r(d,"updateGptIma\
geUi");function f(){const u=get("gemini-image-options");if(!u)return;isGeminiImageModel()?u.classList.
remove("hidden"):u.classList.add("hidden");const h=(get("model-select").value||"").toLowerCase().includes(
"gemini-3.1-flash-lite-image");[get("gemini-image-size"),get("modal-gemini-image-size")].forEach(v=>{
v&&(Array.from(v.options).forEach(_=>{_.value!=="1K"&&(_.disabled=h)}),h&&v.value!=="1K"&&(v.value="\
1K"))})}r(f,"updateGeminiImageUi");function g(){const u=get("grok-image-options");if(!u)return;const m=(get(
"model-select").value||"").toLowerCase(),h=isGrokImageModel(),v=m==="grok-imagine-image-quality"||m===
"grok-imagine-image-2.0",_=m==="grok-imagine-image-2.0";if(h){u.classList.remove("hidden");const A=get(
"grok-image-resolution")?get("grok-image-resolution").parentElement:null;A&&A.classList.toggle("hidd\
en",!v);const L=get("grok-image-quality")?get("grok-image-quality").parentElement:null;L&&L.classList.
toggle("hidden",!_)}else u.classList.add("hidden");if(get("modal-grok-image-options")){const A=get("\
modal-grok-image-resolution")?get("modal-grok-image-resolution").parentElement:null;A&&A.classList.toggle(
"hidden",!v);const L=get("modal-grok-image-quality")?get("modal-grok-image-quality").parentElement:null;
L&&L.classList.toggle("hidden",!_)}}r(g,"updateGrokImageUi");function b(){const u=get("waifu2x-optio\
ns"),m=isWaifu2xModel();u&&u.classList.toggle("hidden",!m);const h=get("enable-compress"),v=h?h.closest(
"label"):null;h&&v&&(v.classList.toggle("opacity-50",m),v.classList.toggle("pointer-events-none",m));
const _=get("prompt-input");if(_&&m&&!_.disabled&&(_.placeholder="\u753B\u50CF\u3092\u6DFB\u4ED8\u3057\u3066\u9001\u4FE1\uFF08\u30E1\u30E2\u306F\u4EFB\u610F\u30FB\u7AEF\u672B\u5185\u3067\u30ED\u30FC\u30AB\u30EB\u51E6\u7406\uFF09"),
!m)return;const M=get("waifu2x-arch"),A=get("waifu2x-style"),L=get("waifu2x-scale"),E=get("waifu2x-n\
oise"),N=M&&M.value==="cunet";A&&(Array.from(A.options||[]).forEach(X=>{X.disabled=N&&X.value!=="art"}),
N&&A.value!=="art"&&(A.value="art")),L&&(Array.from(L.options||[]).forEach(X=>{X.disabled=N&&X.value===
"4"}),N&&L.value==="4"&&(L.value="2"));const D=L&&L.value==="1";E&&(Array.from(E.options||[]).forEach(
X=>{X.disabled=D&&X.value==="-1"}),D&&E.value==="-1"&&(E.value="1")),[M,A,L,E].forEach(X=>{X&&X.dataset.
waifu2xBound!=="1"&&(X.dataset.waifu2xBound="1",X.addEventListener("change",b))});const Y=get("waifu\
2x-clear-cache-btn");Y&&Y.dataset.waifu2xBound!=="1"&&(Y.dataset.waifu2xBound="1",Y.addEventListener(
"click",async()=>{try{await(await ensureWaifu2xLoaded()).clearModelCache(),showToast("Waifu2x \u30E2\u30C7\u30EB\u30AD\u30E3\u30C3\
\u30B7\u30E5\u3092\u524A\u9664\u3057\u307E\u3057\u305F","success")}catch(X){showToast(X&&X.message||
"\u30AD\u30E3\u30C3\u30B7\u30E5\u524A\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",!0)}}))}
r(b,"updateWaifu2xUi");function y(){var Y,X,ce;const u=get("ideogram-image-options"),m=get("modal-id\
eogram-image-options"),h=get("model-select")&&get("model-select").value||"",v=isIdeogramModel(h),_=ideogramModelTraits(
h),M={resolution:_.resolution,quality:_.quality,speed:_.speed,style:_.style,negative:_.negative};if(u&&
u.classList.toggle("hidden",!v),m&&m.classList.toggle("hidden",!v),updateIdeogramPromptInputUi(),!v)
return;const A=((Y=get("ideogram-image-operation"))==null?void 0:Y.value)==="remove_background",L=((X=
get("ideogram-image-operation"))==null?void 0:X.value)==="remove_object";IDEOGRAM_IMAGE_FIELDS.forEach(
se=>{const ge=se==="operation"||L&&se==="seed"||!(A||L)&&M[se]!==!1;["ideogram-image-","modal-ideogr\
am-image-"].forEach(Z=>{const ve=get(Z+se);!ve||!ve.parentElement||ve.parentElement.classList.toggle(
"hidden",!ge)})}),["ideogram-image-style","modal-ideogram-image-style"].forEach(se=>{const ge=get(se);
if(!ge)return;const Z=_.styleOptions.join("|");if(ge.dataset.options!==Z){const ve=ge.value;ge.innerHTML=
_.styleOptions.map(le=>`<option value="${le}">${le==="auto"?"Auto":le}</option>`).join(""),ge.dataset.
options=Z,ge.value=_.styleOptions.includes(ve)?ve:"auto"}});const E=String(((ce=get("ideogram-image-\
quality"))==null?void 0:ce.value)||"").toLowerCase(),N=!!_.resolution4k&&E!=="very_low";["ideogram-i\
mage-resolution","modal-ideogram-image-resolution"].forEach(se=>{const ge=get(se);if(!ge)return;const Z=Array.
from(ge.options||[]).find(ve=>ve.value==="4k");Z&&(Z.disabled=!N),!N&&ge.value==="4k"&&(ge.value="2k")});
const D=get("ideogram-image-note");D&&(D.textContent=A?"\u203B \u80CC\u666F\u3092\u524A\u9664: \u753B\u50CF1\u679A / 25MB\u307E\u3067 / PNG\u30FBJPEG\u30FBWEBP\u3002\u6DFB\u4ED8\u304C\u306A\u3044\
\u5834\u5408\u306F\u8868\u793A\u4E2D\u306E\u30D6\u30E9\u30F3\u30C1\u306E\u6700\u5F8C\u306E\u753B\u50CF\u3002\u9001\u4FE1\u30DC\u30BF\u30F3\u3060\u3051\u3067\u5B9F\u884C\u3057\u3001\u900F\u904EPNG\u3067\u51FA\u529B":
L?"\u203B Object Remover: \u753B\u50CF1\u679A + \u540C\u3058\u30B5\u30A4\u30BA\u306E\u767D\u9ED2\u30DE\u30B9\u30AF\u753B\u50CF\u304C\u5FC5\u8981\u3067\u3059\u3002\u30DE\u30B9\u30AF\u306E\u767D\u3044\u90E8\u5206\u3092\u524A\u9664\u3057\u307E\u3059":
h.toLowerCase()==="ideogram-4.6"?"\u203B Ideogram 4.6: 4K\u51FA\u529B\u5BFE\u5FDC\uFF08Very low\u306F2K\u307E\u3067\uFF09\u3002\u753B\u50CF\u3092\u6DFB\u4ED8\uFF08\u307E\u305F\u306F\u76F4\u524D\u306E\u753B\u50CF\u304C\u3042\u308B\u5834\u5408\uFF09\u306F Precis\
e Edit\uFF08\u5143\u753B\u50CF\u3068\u540C\u30B5\u30A4\u30BA\uFF09":_.edit?"\u203B Ideogram 4.5: \u753B\u50CF\u3092\u6DFB\u4ED8\uFF08\u307E\u305F\
\u306F\u76F4\u524D\u306E\u753B\u50CF\u304C\u3042\u308B\u5834\u5408\uFF09\u306F Precise Edit\u3002\u51FA\u529B\u306F\u5143\u753B\u50CF\u3068\u540C\u30B5\u30A4\u30BA":
"\u203B Ideogram: \u30C6\u30AD\u30B9\u30C8\u304B\u3089\u306E\u751F\u6210\u306E\u307F\uFF08\u753B\u50CF\u7DE8\u96C6\u306F Ideogram 4.6 / 4.5 \u306E\u307F\uFF09")}
r(y,"updateIdeogramImageUi"),["ideogram-image-operation","modal-ideogram-image-operation","ideogram-\
image-quality","modal-ideogram-image-quality"].forEach(u=>{var m;(m=get(u))==null||m.addEventListener(
"change",()=>{const h=u.startsWith("modal-")?u.slice(6):`modal-${u}`,v=get(h);v&&(v.value=get(u).value),
y(),u.endsWith("operation")&&O()})});function w(){var v;const u=get("grok-video-options");if(!u)return;
const m=String(((v=get("model-select"))==null?void 0:v.value)||"").toLowerCase();isGrokVideoModel()?
u.classList.remove("hidden"):u.classList.add("hidden");const h=get("grok-video-resolution");if(h){const _=Array.
from(h.options).find(A=>A.value==="1080p"),M=["grok-imagine-video-1.5","grok-imagine-video-1.5-lite"].
includes(m);_&&(_.disabled=!M),!M&&h.value==="1080p"&&(h.value="720p")}}r(w,"updateGrokVideoUi");function x(){
var _;const u=get("gemini-video-options");if(!u)return;const m=String(((_=get("model-select"))==null?
void 0:_.value)||"").toLowerCase();isGeminiVideoModel()?u.classList.remove("hidden"):u.classList.add(
"hidden");const h=get("gemini-video-resolution");if(h){const M=Array.from(h.options).find(L=>L.value===
"4K"),A=m==="veo-3.1-lite-generate-preview"||m==="veo-3.1-fast-generate-preview"||m==="gemini-omni-f\
lash";M&&(M.disabled=A),A&&h.value==="4K"&&(h.value="1080p")}const v=get("gemini-video-duration-wrap");
v&&v.classList.toggle("hidden",m==="gemini-omni-1.1-flash")}r(x,"updateGeminiVideoUi");function k(){
window.AudioSettingsPopover&&window.AudioSettingsPopover.updateSummary()}r(k,"updateGeminiMusicUi");
function S(){var A;const u=get("xai-chat-options");if(!u)return;const m=String(((A=get("model-select"))==
null?void 0:A.value)||"").toLowerCase(),h=m.startsWith("grok-")&&!isGrokImageModel(m)&&!isGrokVideoModel(
m)&&!m.includes("voice");u.classList.toggle("hidden",!h);const v=get("xai-logprobs"),_=get("xai-top-\
logprobs"),M=m.includes("grok-4.20");v&&(v.disabled=M,M&&(v.checked=!1)),_&&(_.disabled=M,M&&(_.value=
""))}r(S,"updateXaiChatUi");function C(){const u=isMistralOcrModel(),m=get("mistral-ocr-options");m&&
m.classList.toggle("hidden",!u);const h=get("modal-mistral-ocr-options");h&&h.classList.toggle("hidd\
en",!u),["canvas-mode-container","coding-mode-container","browser-fast-mode-container"].forEach(v=>{
const _=get(v);_&&(_.classList.toggle("opacity-50",u),_.classList.toggle("pointer-events-none",u))}),
u&&(canvasModeEnabled&&syncCanvasModeUi(!1,{persist:!1}),codingModeEnabled&&syncCodingModeUi(!1,{persist:!1}),
typeof browserFastModeEnabled!="undefined"&&browserFastModeEnabled&&setBrowserFastModeEnabled(!1))}r(
C,"updateMistralOcrUi");function $(){const u=get("image-input-limits");if(!u)return;const m=(get("mo\
del-select").value||"").toLowerCase();let h="",v=!1;if(m.includes("gpt-image"))v=!0,h=['<div class="\
font-bold text-gray-300 mb-1">GPT-Image \u5165\u529B\u5236\u9650</div>',"<div>\u6700\u5927 16 \u679A / \u753B\u50CF1\u679A\u3042\u305F\u308A 50MB\
 \u672A\u6E80 / PNG\u30FBJPG\u30FBWEBP</div>","<div>\u30DE\u30B9\u30AF\u4F7F\u7528\u6642: PNG\u306E\u307F\u30014MB\u672A\u6E80\u3001\u5143\u753B\u50CF\u3068\u540C\u30B5\u30A4\u30BA</div>"].
join("");else if(m==="deepseek-v4.1-flash"||m==="deepseek-v4-flash-vision-exp")v=!0,h=['<div class="\
font-bold text-gray-300 mb-1">DeepSeek V4.1 Flash \u5165\u529B\u5236\u9650</div>',"<div>JPEG\u30FBPNG\u30FBGIF\
\u30FBWebP / \u753B\u50CF1\u679A\u3042\u305F\u308A\u6700\u592732MB / \u30EA\u30AF\u30A8\u30B9\u30C8\u5408\u8A0848MB</div>",
"<div>\u753B\u50CF\u306F\u7D04800\xD7800\u76F8\u5F53\u3078\u81EA\u52D5\u30EA\u30B5\u30A4\u30BA\uFF081\u679A\u3042\u305F\u308A\u6700\u5927384\u30C8\u30FC\u30AF\u30F3\uFF09</div>"].
join("");else if(!m.includes("deepseek"))if(isGeminiImageModelKey(m))v=!0,m.includes("gemini-3.1-fla\
sh-lite-image")?h=['<div class="font-bold text-gray-300 mb-1">Nano Banana 2 Lite \u5165\u529B\u76EE\u5B89</div>',
"<div>\u753B\u50CF\u751F\u6210\u30FB\u7DE8\u96C6 / 1K\u51FA\u529B / \u6700\u592714\u679A\u306E\u53C2\u7167\u753B\u50CF\u306B\u5BFE\u5FDC</div>",
"<div>\u8907\u6570\u53C2\u7167\u3084\u9023\u7D9A\u7DE8\u96C6\u3088\u308A\u3001\u4F4E\u9045\u5EF6\u30FB\u5927\u91CF\u751F\u6210\u5411\u3051\u3067\u3059</div>"].
join(""):m==="gemini-nano-banana-2.1"?h=['<div class="font-bold text-gray-300 mb-1">Nano Banana 2.1 \
\u5165\u529B\u76EE\u5B89</div>',"<div>\u753B\u50CF\u751F\u6210\u30FB\u7DE8\u96C6 / 1K\u30FB2K\u30FB4K\u51FA\u529B / \u6700\u592714\u679A\u306E\u53C2\u7167\u753B\u50CF\u306B\u5BFE\u5FDC</div>",
"<div>\u52D5\u753B\u3092\u53C2\u8003\u306B\u3057\u305F\u753B\u50CF\u751F\u6210\u306B\u3082\u5BFE\u5FDC\u3057\u307E\u3059</div>"].
join(""):m.includes("gemini-3.1-flash-image")?h=['<div class="font-bold text-gray-300 mb-1">Nano Ban\
ana 2 \u5165\u529B\u76EE\u5B89</div>',"<div>\u753B\u50CF\u5165\u529B\u306F\u6700\u59273\u679A\u7A0B\u5EA6\u3092\u63A8\u5968\uFF08Gemini 3.1 Flash Image\uFF09</div>"].
join(""):m.includes("gemini-2.5")&&m.includes("image")?h=['<div class="font-bold text-gray-300 mb-1"\
>Nano Banana \u5165\u529B\u76EE\u5B89</div>',"<div>\u753B\u50CF\u5165\u529B\u306F\u6700\u59273\u679A\u307E\u3067\u304C\u63A8\u5968</div>"].
join(""):h=['<div class="font-bold text-gray-300 mb-1">Nano Banana Pro \u5165\u529B\u76EE\u5B89</div>',
"<div>\u9AD8\u7CBE\u5EA6\u306F\u6700\u59275\u679A / \u5408\u8A0814\u679A\u307E\u3067\u5BFE\u5FDC</div>"].
join("");else if(isMistralOcrModel(m))v=!0,h=['<div class="font-bold text-gray-300 mb-1">Mistral OCR\
 4 \u5165\u529B</div>',"<div>PDF / PNG / JPEG / TIFF / BMP / GIF / WEBP / DOCX / PPTX\u3001\u307E\u305F\u306F\u516C\u958BURL</div>",
"<div>\u6700\u5927 512MB / \u4F1A\u8A71\u5C65\u6B74\u306F\u9001\u4FE1\u3057\u307E\u305B\u3093 / \u30C1\u30E3\u30C3\u30C8\u88DC\u5B8C\u30FBSearch\u30FBPython\u30FBCanvas \u975E\u5BFE\u5FDC</div>"].
join("");else if(m.includes("grok"))v=!0,h=['<div class="font-bold text-gray-300 mb-1">Grok \u753B\u50CF\u5165\u529B\u5236\u9650</\
div>',"<div>\u6700\u5927 20MiB / PNG\u30FBJPG \u306E\u307F / \u679A\u6570\u5236\u9650\u306A\u3057</div>"].
join("");else if(isIdeogramModel(m)){v=!0;const _=m.toLowerCase()==="ideogram-4.6"?"Ideogram 4.6 \u5165\u529B\u5236\
\u9650":"Ideogram 4.5 \u5165\u529B\u5236\u9650";h=ideogramModelTraits(m).edit?[`<div class="font-bol\
d text-gray-300 mb-1">${_}</div>`,"<div>\u7DE8\u96C6\u3059\u308B\u753B\u50CF1\u679A + \u53C2\u8003\u753B\u50CF\u306F\u6700\u59274\u679A / 1\u679A\u3042\u305F\u308A25MB\u307E\u3067 / PNG\u30FBJPEG\u30FBWEBP</div>",
"<div>\u753B\u50CF\u304C\u306A\u3044\u5834\u5408\u306F\u76F4\u524D\u306E\u753B\u50CF\u3092\u7DE8\u96C6\u3057\u307E\u3059\u3002\u80CC\u666F\u524A\u9664\u3068 Object Remover \u3082\u5229\u7528\u3067\u304D\u307E\u3059</div>"].
join(""):['<div class="font-bold text-gray-300 mb-1">Ideogram \u5165\u529B</div>',"<div>\u751F\u6210\u30FB\u7DE8\u96C6\u3067\u306F\u753B\u50CF\u5165\u529B\u306F\
 Ideogram 4.6 / 4.5 \u306E\u307F\u3002\u80CC\u666F\u524A\u9664\u3068 Object Remover \u306F\u5168\u30E2\u30C7\u30EB\u3067\u5229\u7528\u3067\u304D\u307E\u3059</div>"].
join("")}else m.includes("grok")&&m.includes("video")&&(v=!0,h=['<div class="font-bold text-gray-300\
 mb-1">Grok \u52D5\u753B\u751F\u6210\u5236\u9650</div>',"<div>Duration: 1-15s / Resolution: 720p, 48\
0p</div>","<div>\u753B\u50CF\u304B\u3089\u306E\u52D5\u753B\u751F\u6210\u306B\u5BFE\u5FDC (PNG\u30FBJPG)</div>"].
join(""));v?(u.innerHTML=h,u.classList.remove("hidden")):(u.classList.add("hidden"),u.innerHTML="")}
r($,"updateImageInputLimits");function O(){const u=get("enable-sys-prompt"),m=!!(u&&u.disabled),h=!!(u&&
u.checked);K(),u&&(u.disabled?!m&&h?u.dataset.restoreChecked="1":m||delete u.dataset.restoreChecked:
(m&&u.dataset.restoreChecked==="1"&&(u.checked=!0),delete u.dataset.restoreChecked))}r(O,"toggleOpti\
ons"),window.toggleOptions=O;function q(u){const m=get("thinking-options"),h=get("thinking-level"),v=get(
"reasoning-effort"),_=get("enable-thinking"),M=get("thinking-budget-label"),A=get("thinking-budget"),
L=u==="effort";if(m&&(m.dataset.thinkingMode=L?"effort":"thinking"),h&&h.classList.toggle("hidden",L),
v&&v.classList.toggle("hidden",!L),M&&M.classList.toggle("hidden",L),A&&A.classList.toggle("hidden",
L),!!_)if(L){_.dataset.thinkingChecked===void 0&&(_.dataset.thinkingChecked=_.checked?"1":"0");const E=v?
Array.from(v.options).find(D=>D.value==="none"):null,N=!!(E&&!E.disabled&&!E.classList.contains("hid\
den"));_.checked=N?!!(v&&String(v.value||"").toLowerCase()!=="none"):!0,_.disabled=!N}else _.dataset.
thinkingChecked!==void 0&&(_.checked=_.dataset.thinkingChecked==="1",delete _.dataset.thinkingChecked)}
r(q,"setComposerThinkingMode");function K(){const u=get("model-select");if(!u)return;const m=u.value,
h=String(m||"").toLowerCase(),v=h.includes("deepseek"),_=h.startsWith("glm-"),M=get("thinking-option\
s"),A=get("reasoning-effort-container"),L=get("enable-thinking"),E=get("thinking-level"),N=get("thin\
king-budget"),D=get("enable-search"),Y=get("search-container"),X=get("url-context-container"),ce=get(
"enable-maps"),se=get("maps-grounding-container"),ge=get("enable-sys-prompt"),Z=get("sys-prompt-opti\
on"),ve=get("enable-python"),le=get("python-container"),fe=get("prompt-cache-container"),ye=get("ena\
ble-prompt-cache"),De=m==="gpt-5-search-api",Ke=m.includes("tts"),gt=isMistralOcrModel(m),ht=h.includes(
"gemini-3.1-flash-lite-image"),en=h==="gemini-nano-banana-2.1",Ut=h.includes("gemini-3.1-flash-image")&&
!ht||en,ln=isClaudeModelKey(m),tn=h==="gemini-3.8-flash-cyber",Pe=isLlmModel()&&!v&&!Ke&&!h.includes(
"realtime")&&!h.includes("native-audio")&&!h.includes("live");fe&&(Pe?(fe.classList.remove("hidden",
"opacity-50","pointer-events-none"),ye&&(ye.disabled=!1)):(ye&&(ye.checked=!1,ye.disabled=!0),fe.classList.
add("opacity-50","pointer-events-none"))),updatePromptCacheUi(),M&&M.classList.add("hidden"),A&&A.classList.
add("hidden"),q("thinking");const Le=get("vision-model-info");if(Le&&Le.classList.add("hidden"),A){const ke=get(
"reasoning-effort");if(ke){Array.from(ke.options).forEach(Ue=>{const Ze=h==="gpt-5.6"||h.startsWith(
"gpt-5.6-"),bn=h.startsWith("gpt-6"),yn=h==="gpt-6-sol"||h==="gpt-6-luna"||h==="gpt-6.1-terra",Un=h===
"deepseek-v4.1-flash"||h==="deepseek-v4-flash-0731"||h==="deepseek-v4-flash"||h==="deepseek-v4-flash\
-vision-exp",Pn=h==="deepseek-v4-pro",ne=h.includes("grok-4.5"),de=h.includes("grok-4.6");Ue.value===
"max"?Ue.classList.toggle("hidden",!Ze&&!bn&&!Un&&!Pn):Ue.value==="xhigh"?Ue.classList.toggle("hidde\
n",!de&&!h.includes("multi-agent")&&!Ze&&!bn):Ue.value==="medium"?Ue.classList.toggle("hidden",!(isSarashinaThinkingModel(
m)||h.includes("grok-4.3")||ne||de||h.includes("grok-4.20-0309-reasoning")||h.includes("grok-build")||
h.includes("multi-agent")||h.includes("gpt-5")||bn||h.includes("o1")||h.includes("o3"))):Ue.value===
"none"?Ue.classList.toggle("hidden",!h.includes("grok-4.3")&&!h.includes("grok-build")&&!h.includes(
"gpt-5")&&!yn&&!Un&&!Pn):Ue.value==="low"&&Ue.classList.toggle("hidden",Pn)});const je=ke.selectedOptions&&
ke.selectedOptions[0];je&&je.classList.contains("hidden")&&(ke.value=v?"high":"medium")}}X&&X.classList.
add("hidden"),se&&se.classList.add("hidden"),L&&(L.disabled=!1),N&&(N.disabled=!0,N.classList.add("o\
pacity-50"));const Xe=isGeminiImageModelKey(m);if(Ke||gt)Y&&(get("enable-search").checked=!1,Y.classList.
add("opacity-50","pointer-events-none")),X&&(get("enable-url-context").checked=!1,X.classList.add("o\
pacity-50","pointer-events-none")),se&&ce&&(ce.checked=!1,se.classList.add("opacity-50","pointer-eve\
nts-none")),le&&(ve.checked=!1,le.classList.add("opacity-50","pointer-events-none")),ge&&Z&&(ge.checked=
!1,ge.disabled=!0,Z.classList.add("opacity-50"));else if(Ut||ht)se&&ce&&(ce.checked=!1,se.classList.
add("hidden","opacity-50","pointer-events-none")),M.classList.remove("hidden"),en?(Array.from(E.options).
forEach(ke=>{ke.disabled=ke.value==="low"}),["minimal","medium","high"].includes(E.value)||(E.value=
"medium")):(Array.from(E.options).forEach(ke=>{["low","medium"].includes(ke.value)&&(ke.disabled=!0),
["minimal","high"].includes(ke.value)&&(ke.disabled=!1)}),["minimal","high"].includes(E.value)||(E.value=
ht?"minimal":"high")),L&&(L.disabled=!1),ht&&(D&&(D.checked=!1,D.disabled=!0),Y&&Y.classList.add("op\
acity-50","pointer-events-none"));else if(Xe)se&&ce&&(ce.checked=!1,se.classList.add("hidden","opaci\
ty-50","pointer-events-none"));else if(ln)M.classList.remove("hidden"),N&&(N.disabled=!1,N.classList.
remove("opacity-50")),Array.from(E.options).forEach(ke=>{ke.disabled=!0}),le&&(ve.checked=!1,le.classList.
add("opacity-50","pointer-events-none"));else if(tn){M&&M.classList.remove("hidden"),L&&(L.checked=!0,
L.disabled=!0),Array.from(E.options).forEach(je=>{je.disabled=!["low","medium","high"].includes(je.value)}),
["low","medium","high"].includes(E.value)||(E.value="medium"),[Y,X,se,le].forEach(je=>{je&&je.classList.
add("opacity-50","pointer-events-none")}),[D,ce,ve].forEach(je=>{je&&(je.checked=!1,je.disabled=!0)});
const ke=get("enable-url-context");ke&&(ke.checked=!1,ke.disabled=!0),ge&&Z&&(ge.disabled=!1,Z.classList.
remove("opacity-50"))}else if(m.includes("gemini")&&!Xe){M.classList.remove("hidden"),X&&X.classList.
remove("hidden","opacity-50","pointer-events-none");const ke=m.includes("gemini-3")||m.includes("gem\
ini-4");se&&(ke?se.classList.remove("hidden","opacity-50","pointer-events-none"):(ce&&(ce.checked=!1),
se.classList.add("hidden","opacity-50","pointer-events-none")));const je=m.includes("flash"),Ue=m===
"gemini-4-hydrogen";Array.from(E.options).forEach(Ze=>{Ue?Ze.disabled=!["low","medium","high","xhigh"].
includes(Ze.value):m==="gemini-4-carbon"||m==="gemini-4-argon"||m==="gemini-3.8-flash"||m==="gemini-\
3.7-flash"?Ze.disabled=!["low","medium","high"].includes(Ze.value):m==="gemini-3.6-flash"?Ze.disabled=
!["medium","high"].includes(Ze.value):m==="gemini-3.5-flash-lite"?Ze.disabled=!["minimal","medium","\
high"].includes(Ze.value):Ze.value==="xhigh"?Ze.disabled=!0:["minimal","medium"].includes(Ze.value)?
Ze.disabled=!je:Ze.disabled=!1}),Ue&&!["low","medium","high","xhigh"].includes(E.value)?E.value="hig\
h":(m==="gemini-4-carbon"||m==="gemini-4-argon"||m==="gemini-3.8-flash"||m==="gemini-3.7-flash")&&![
"low","medium","high"].includes(E.value)||m==="gemini-3.6-flash"&&!["medium","high"].includes(E.value)?
E.value="medium":m==="gemini-3.5-flash-lite"&&!["minimal","medium","high"].includes(E.value)?E.value=
"minimal":!je&&["minimal","medium"].includes(E.value)&&(E.value="high"),ke?L&&(L.checked=!0,L.disabled=
!0):L&&(L.disabled=!1),N&&m.includes("gemini-2.5")&&(N.disabled=!1,N.classList.remove("opacity-50")),
N&&!m.includes("gemini-2.5")&&(N.disabled=!0,N.classList.add("opacity-50"))}if(isLlmModel()&&(h.includes(
"gpt-5")||h.includes("o1")||h.includes("o3")||h.includes("grok-4.3")||h.includes("grok-4.5")||h.includes(
"grok-4.6")||h.includes("grok-4.20-0309-reasoning")||h.includes("grok-build")||h.includes("multi-age\
nt")||h.includes("gpt")&&!h.includes("tts")))M&&M.classList.remove("hidden"),q("effort"),Y&&Y.classList.
remove("opacity-50","pointer-events-none");else if(v){M&&M.classList.remove("hidden"),q("effort");const ke=get(
"vision-model-info");if(ke&&ke.classList.toggle("hidden",h==="deepseek-v4.1-flash"||h==="deepseek-v4\
-flash-vision-exp"),D&&(D.disabled=!1),Y&&Y.classList.remove("opacity-50","pointer-events-none"),X){
const je=get("enable-url-context");je&&(je.checked=!1),X.classList.add("opacity-50","pointer-events-\
none")}se&&ce&&(ce.checked=!1,se.classList.add("opacity-50","pointer-events-none"))}else gt||(Y&&Y.classList.
remove("opacity-50","pointer-events-none"),se&&ce&&(ce.checked=!1,se.classList.add("hidden","opacity\
-50","pointer-events-none")));if(Ke?le&&le.classList.add("opacity-50","pointer-events-none"):(le&&le.
classList.remove("opacity-50","pointer-events-none"),(!Xe||Ut)&&!m.includes("gpt-image")&&(ge.disabled=
!1,Z.classList.remove("opacity-50"))),(Xe&&!Ut||m.includes("gpt-image")||isGrokImageModel()||isIdeogramModel(
m)||isWaifu2xModel(m)||isGrokVideoModel()||gt)&&ge&&Z&&(ge.checked=!1,ge.disabled=!0,Z.classList.add(
"opacity-50")),isWaifu2xModel(m)){[D,ce,ve].forEach(je=>{je&&(je.checked=!1,je.disabled=!0)});const ke=get(
"enable-url-context");ke&&(ke.checked=!1,ke.disabled=!0),[Y,X,se,le].forEach(je=>{je&&je.classList.add(
"opacity-50","pointer-events-none")})}if(le&&(isLlmModel()?(le.classList.remove("hidden"),ve.disabled=
!1):(ve.checked=!1,ve.disabled=!0,le.classList.add("hidden"))),De?(D&&(D.checked=!0,D.disabled=!0),Y&&
Y.classList.add("opacity-50","pointer-events-none"),le&&(ve.checked=!1,ve.disabled=!0,le.classList.add(
"opacity-50","pointer-events-none"))):D&&!m.includes("tts")&&!gt&&!ht&&(D.disabled=!1),tn){[D,ce,ve].
forEach(je=>{je&&(je.checked=!1,je.disabled=!0)});const ke=get("enable-url-context");ke&&(ke.checked=
!1,ke.disabled=!0),[Y,X,se,le].forEach(je=>{je&&je.classList.add("opacity-50","pointer-events-none")})}
_&&(Le&&Le.classList.toggle("hidden",["glm-5.3-flash","glm-5.3-flashx","glm-4.6v","glm-4.6v-flashx",
"glm-4.6v-flash","glm-4.5v"].includes(h)),[D,ve].forEach(ke=>{ke&&(ke.checked=!1,ke.disabled=!0)}),[
Y,le].forEach(ke=>{ke&&ke.classList.add("opacity-50","pointer-events-none")})),applySarashinaToggleOptions(
m,h,{searchChk:D,pyChk:ve,searchCont:Y,pyCont:le,thinkOpts:M,thinkChk:L,reasonOpts:A,sysChk:ge,sysLbl:Z,
vmi:Le,setMode:q}),updateSarashinaTaskUi(m);const wt=get("mask-btn");wt&&(isGptImageModel()||isIdeogramObjectRemoval()?
wt.classList.remove("hidden"):(wt.classList.add("hidden"),currentMaskImage=null,updateMaskPreview())),
updateTtsUi(),updateStsUi(),updateStsOptions(),d(),f(),g(),y(),b(),w(),x(),k(),updateBatchUi(m);const Gt=get(
"gemini-free-tier-container");if(Gt){const ke=typeof isGeminiApiModel=="function"&&isGeminiApiModel(
m)&&(typeof currentGeminiBackend!="function"||currentGeminiBackend()!=="vertex_ai");Gt.classList.toggle(
"hidden",!ke)}S(),C(),$(),purgeUnsupportedAttachments(!0),refreshMinimalOptionsIfOpen(),applyMcpPromptChipUi()}
r(K,"toggleOptionsForModel"),get("model-select")&&(get("model-select").addEventListener("change",O),
get("model-select").addEventListener("change",()=>schedulePromptTokenEstimate(!0))),bindPromptCacheControls(),
O(),minimalPromptMode?setMinimalPromptMode(!0):setCompactPromptMode(compactPromptMode,!0),renderWelcomeQuickStart();
const R=get("enable-canvas-mode");R&&(R.checked=canvasModeEnabled,R.addEventListener("change",()=>syncCanvasModeUi(
R.checked))),syncCanvasModeUi(canvasModeEnabled,{persist:!1,skipReset:!1});const j=get("enable-codin\
g-mode");j&&(j.checked=codingModeEnabled,j.addEventListener("change",()=>syncCodingModeUi(j.checked))),
get("clear-coding-target-btn")&&get("clear-coding-target-btn").addEventListener("click",()=>{codingTargetSelection=
null,syncCodingModeUi(codingModeEnabled,{persist:!1}),showToast("\u6700\u65B0\u306E\u30B3\u30FC\u30C9\u30D6\u30ED\u30C3\u30AF\u3092\u81EA\u52D5\u9078\u629E\u3057\u307E\u3059",
"info",!1)}),syncCodingModeUi(codingModeEnabled,{persist:!1}),get("canvas-panel-close-btn")&&get("ca\
nvas-panel-close-btn").addEventListener("click",()=>syncCanvasModeUi(!1)),get("canvas-panel-clear-bt\
n")&&get("canvas-panel-clear-btn").addEventListener("click",()=>{canvasModeEnabled&&(resetCanvasPreviewPanel(),
showToast("Canvas\u30D7\u30EC\u30D3\u30E5\u30FC\u3092\u30AF\u30EA\u30A2\u3057\u307E\u3057\u305F","in\
fo",!1))}),get("canvas-block-list")&&get("canvas-block-list").addEventListener("click",u=>{const m=u.
target.closest("[data-canvas-block-index]");if(!m)return;const h=Number(m.getAttribute("data-canvas-\
block-index"));applyCanvasSelection(h,{view:"preview",animateView:!0,transitionFrom:"blocks"})}),get(
"canvas-source-select")&&get("canvas-source-select").addEventListener("change",u=>{if(u.target.value===
"")return;const m=Number(u.target.value);Number.isInteger(m)&&applyCanvasSelection(m,{view:"source"})}),
get("canvas-panel-tabs")&&get("canvas-panel-tabs").addEventListener("click",u=>{const m=u.target.closest(
"[data-canvas-panel-view]");if(!m)return;const h=m.getAttribute("data-canvas-panel-view");syncCanvasPanelViewUi(
h,{focus:!1})}),get("canvas-panel-copy-btn")&&get("canvas-panel-copy-btn").addEventListener("click",
()=>{const u=getCanvasModeElements(),m=u&&u.code&&u.code.textContent||"";if(!m.trim()){showToast("\u30B3\u30D4\
\u30FC\u3059\u308B\u30B3\u30FC\u30C9\u304C\u3042\u308A\u307E\u305B\u3093","info",!1);return}copyToClipboard(
m,()=>showToast("Canvas\u30B3\u30FC\u30C9\u3092\u30B3\u30D4\u30FC\u3057\u307E\u3057\u305F","success"),
()=>showToast("\u30B3\u30D4\u30FC\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",!0))});const T=get(
"prompt-controls-toggle-btn");T&&(T.onclick=()=>togglePromptControlDetails()),get("tts-voice")&&get(
"tts-voice").addEventListener("change",updateTtsUi),get("sarashina-rerank-task-type")&&get("sarashin\
a-rerank-task-type").addEventListener("change",()=>{const u=get("sarashina-rerank-inst-wrap");u&&u.classList.
toggle("hidden",get("sarashina-rerank-task-type").value!=="CUSTOMIZE")}),get("gpt-image-format")&&get(
"gpt-image-format").addEventListener("change",()=>d()),get("gemini-image-size")&&get("gemini-image-s\
ize").addEventListener("change",()=>f()),get("tts-speed")&&get("tts-speed-label")&&get("tts-speed").
addEventListener("input",()=>{get("tts-speed-label").textContent=`${Number(get("tts-speed").value||1).
toFixed(2)}x`}),get("sts-speed")&&get("sts-speed-label")&&get("sts-speed").addEventListener("input",
()=>{get("sts-speed-label").textContent=`${Number(get("sts-speed").value||1).toFixed(2)}x`}),window.
marked&&typeof window.marked.use=="function"&&window.marked.use({renderer:{code(u,m,h){const v=(m||"").
match(/\S*/)[0];if(v==="pyexec")return"";if(v==="chat_error")return buildChatErrorBubbleHtml(u||"");
const _=u||"",M=(v||"").toLowerCase();if(M==="mathsvg"){const Z=getRenderableSvgCode("mathsvg",_);return Z&&
typeof window.buildMathSvgRenderHtml=="function"?window.buildMathSvgRenderHtml(Z):""}let A="";try{const Z=hljs.
getLanguage(v)?v:"plaintext";activeStreamingBubbleId&&_.length>2e4?A=escapeHtml(_):A=hljs.highlight(
_,{language:Z}).value}catch{A=escapeHtml(_)}const L=encodeURIComponent(_).replace(/'/g,"%27"),E=detectBlockedScriptsInCode(
_),N=hashString(`${v||"TEXT"}
${_||""}`);let D="";if(canvasModeEnabled){const Z=String(canvasPreviewState.selectedKey||"")===N,ve=Z?
"Canvas\u3067\u8868\u793A\u4E2D":"Canvas\u3067\u30D7\u30EC\u30D3\u30E5\u30FC\u3059\u308B";D=`<button\
 class="canvas-preview-btn${Z?" canvas-active":""}" data-code="${L}" data-code-key="${N}" data-canva\
s-lang="${escapeHtml(v||"txt")}" title="${ve}" aria-label="${ve}" aria-pressed="${Z?"true":"false"}"\
><i class="fas ${Z?"fa-layer-group":"fa-window-restore"}"></i></button>`}else if(isHtmlPreviewCandidate(
M,_)){const Z=E?"\u30BB\u30FC\u30D5\u30D7\u30EC\u30D3\u30E5\u30FC":"\u30D7\u30EC\u30D3\u30E5\u30FC";
D=`<button class="html-preview-btn" data-code="${L}" ${E?'data-suspicious="1"':""} title="${Z}" aria\
-label="${Z}"><i class="fas ${E?"fa-shield-halved":"fa-up-right-from-square"}"></i></button>`}const Y=`\
<button class="download-btn" data-code="${L}" data-lang="${v||"txt"}" title="\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9" aria-label="\u30C0\u30A6\u30F3\
\u30ED\u30FC\u30C9"><i class="fas fa-download"></i></button>`,X=M==="diff"?"":`<button class="coding\
-target-btn" data-code="${L}" data-code-key="${N}" data-coding-lang="${escapeHtml(v||"text")}" aria-\
pressed="false" title="Coding Mode\u306E\u7DE8\u96C6\u5BFE\u8C61\u306B\u6307\u5B9A" aria-label="\u7DE8\u96C6\u5BFE\u8C61\u306B\u6307\u5B9A"><i class="fas fa-quote-right"></i><\
/button>`,ce=(v||"TEXT")+(E?' <span class="suspicious-badge" title="polyfill.io \u306A\u3069\u306E\u5371\u967A\u30B9\u30AF\u30EA\u30D7\u30C8URL\u3092\u691C\u51FA\u3057\u307E\u3057\u305F\
">\u26A0</span>':""),se=getRenderableSvgCode(M,_);return`${se?buildSvgCodeRenderHtml(se,N):""}<div c\
lass="code-wrapper collapsed" data-collapsed="true" data-code-key="${N}"><div class="code-header"><s\
pan class="code-lang">${ce}</span><div class="code-actions"><button class="code-toggle" aria-expande\
d="false" title="\u5C55\u958B" aria-label="\u5C55\u958B"><i class="fas fa-chevron-down"></i></button>${X}${D}${Y}\
<button class="copy-btn" data-code="${L}" title="\u30B3\u30D4\u30FC" aria-label="\u30B3\u30D4\u30FC"><i class="fas fa-copy"></i></\
button></div></div><div class="code-body"><pre><code class="hljs language-${v}">${A}</code></pre></d\
iv></div>`},link(u,m,h){return`<a href="${u}" title="${m||""}" target="_blank">${h}</a>`},image(u,m,h){
return buildChatImageHtml(u,{alt:h,title:m})}},breaks:!0,gfm:!0}),threadObserver=new IntersectionObserver(
u=>{u[0].isIntersecting&&hasMoreThreads&&loadThreads(!0)},{root:get("thread-list"),threshold:.1}),threadObserver.
observe(get("scroll-sentinel")),initLowBandwidthMode(),checkVersion(),(Ri=get("version-update-dismis\
s"))==null||Ri.addEventListener("click",()=>{const u=localStorage.getItem("app_version")||"";u&&localStorage.
setItem("version_notified",u),hideModal("version-update-modal")});const I=get("version-update-clear-\
cache");if(I&&(I.checked=!!(window.CHAT_CONFIG&&window.CHAT_CONFIG.clearCacheOnVersionUpdate),I.addEventListener(
"change",()=>{versionUpdateCachePreferenceSavePromise=saveVersionUpdateCachePreference(I.checked)})),
(Bi=get("version-update-reload"))==null||Bi.addEventListener("click",async()=>{var m;await versionUpdateCachePreferenceSavePromise.
catch(()=>{}),!!((m=get("version-update-clear-cache"))!=null&&m.checked)?await clearSiteCacheAndReload(
get("version-update-reload"),{scanFirst:!0}):location.reload()}),window.ConnectionMonitor&&(window.ConnectionMonitor.
setVersionChangeHandler(u=>{u&&u!==appVersion&&(localStorage.getItem("version_notified")||"")!==u&&(localStorage.
setItem("app_version",u),purgeCaches().then(()=>checkAndNotifyVersion(u)))}),window.ConnectionMonitor.
start(),window.addEventListener("online",()=>window.ConnectionMonitor.probeNow()),window.addEventListener(
"offline",()=>{window.ConnectionMonitor.cancelProbe(),window.ConnectionMonitor.setUnavailable("offli\
ne")}),window.addEventListener("focus",()=>window.ConnectionMonitor.probeNow()),document.addEventListener(
"visibilitychange",()=>{document.hidden||window.ConnectionMonitor.probeNow()}),window.addEventListener(
"pagehide",()=>window.ConnectionMonitor.stop())),applyCacheMode(useSwCache),botConfig&&botConfig.lock&&
botConfig.lock.active&&!isAdminUser&&showBotLockOverlay(botConfig.lock.message,botConfig.lock.remaining_seconds),
window.__turnstileApiLoaded&&window.initTurnstileWidget&&window.initTurnstileWidget(),botConfig&&botConfig.
globalEnabled&&botConfig.accountEnabled&&!isAdminUser){botConfig.turnstileVerified&&(botDetectionVerified=
!0);try{botTelemetry.start()}catch(u){console.error(u)}try{runBotDetectionGate()}catch(u){console.error(
u)}}else{const u=get("turnstile-container");u&&u.classList.add("hidden")}const B=r(u=>{if(!u)return"\
\u4E0D\u660E";const m=new Date(u);return Number.isNaN(m.getTime())?u:m.toLocaleString()},"formatSess\
ionTime"),F=r(u=>{const m=Array.isArray(u)?u:[],h=get("passkey-list"),v=get("passkey-count");if(v&&(v.
innerText=String(m.length)),!!h){if(!m.length){h.innerHTML='<div class="text-[11px] text-gray-500">\u767B\
\u9332\u6E08\u307F\u306E\u30D1\u30B9\u30AD\u30FC\u306F\u3042\u308A\u307E\u305B\u3093\u3002</div>';return}
h.innerHTML="",m.forEach((_,M)=>{const A=_&&_.id?String(_.id):"",L=document.createElement("div");L.className=
"bg-gray-800/60 border border-gray-700 rounded p-2 flex items-center justify-between gap-2";const E=document.
createElement("div");E.className="min-w-0";const N=document.createElement("div");N.className="text-x\
s text-gray-200 truncate",N.innerText=_&&_.name?String(_.name):`Security Key ${M+1}`;const D=document.
createElement("div");D.className="text-[10px] text-gray-500 mt-1",D.innerText=_&&_.created_at?`\u767B\u9332\u65E5\u6642:\
 ${B(_.created_at)}`:"\u767B\u9332\u65E5\u6642: \u4E0D\u660E",E.appendChild(N),E.appendChild(D),L.appendChild(
E);const Y=document.createElement("button");Y.type="button",Y.className="bg-red-700 hover:bg-red-600\
 text-white px-2 py-1 rounded text-[10px] font-bold btn-hover shrink-0",Y.innerText="\u524A\u9664",Y.
disabled=!A,A&&(Y.onclick=()=>window.removeWebAuthnCredential(A)),L.appendChild(Y),h.appendChild(L)})}},
"renderPasskeyList"),G=r(u=>{const m=get("session-list");if(m){if(!u||!u.length){m.innerHTML='<div c\
lass="text-xs text-gray-500">\u30A2\u30AF\u30C6\u30A3\u30D6\u306A\u30BB\u30C3\u30B7\u30E7\u30F3\u306F\u3042\u308A\u307E\u305B\u3093\u3002</div>';
return}m.innerHTML=u.map(h=>{const v=h.is_current?'<span class="text-[10px] bg-blue-600 text-white p\
x-1.5 py-0.5 rounded">\u73FE\u5728</span>':"",_=h.is_revoked?'<span class="text-[10px] bg-gray-700 t\
ext-gray-300 px-1.5 py-0.5 rounded">\u5931\u52B9</span>':"",M=!h.is_current&&!h.is_revoked?`<button \
data-session-id="${escapeHtml(h.id)}" class="session-revoke-btn bg-gray-700 hover:bg-gray-600 text-w\
hite px-3 py-1 rounded text-[11px] font-bold btn-hover">\u30ED\u30B0\u30A2\u30A6\u30C8</button>`:"",
A=(h.user_agent||"Unknown").slice(0,120),L=h.ip_address||"Unknown";return`<div class="ui-enter-item \
bg-gray-800/60 border border-gray-700 rounded p-3 flex items-center justify-between gap-3"><div clas\
s="min-w-0"><div class="flex items-center gap-2 mb-1">${v}${_}<div class="text-xs text-gray-200">${escapeHtml(
L)}</div></div><div class="text-[11px] text-gray-400 truncate">${escapeHtml(A)}</div><div class="tex\
t-[10px] text-gray-500 mt-1">\u6700\u7D42\u30A2\u30AF\u30BB\u30B9: ${escapeHtml(B(h.last_seen_at))} \
/ \u4F5C\u6210: ${escapeHtml(B(h.created_at))}</div></div>${M}</div>`}).join(""),m.querySelectorAll(
".session-revoke-btn").forEach(h=>{h.onclick=async()=>{const v=h.getAttribute("data-session-id");if(!v||
!confirm("\u3053\u306E\u30BB\u30C3\u30B7\u30E7\u30F3\u3092\u30ED\u30B0\u30A2\u30A6\u30C8\u3057\u307E\u3059\u304B\uFF1F"))
return;const _=await apiFetch("/api/sessions/revoke",{method:"POST",headers:{"Content-Type":"applica\
tion/json"},body:JSON.stringify({id:v})});let M={};try{M=await _.json()}catch{}if(_.ok){if(M.logged_out){
location.href="/login";return}await P()}else showToast(M&&M.error||"\u30ED\u30B0\u30A2\u30A6\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}})}},"renderSessions"),P=r(async()=>{const u=get("session-list");u&&(u.innerHTML='<div c\
lass="text-xs text-gray-500">\u8AAD\u307F\u8FBC\u307F\u4E2D...</div>');const m=await apiFetch("/api/\
sessions");let h={};try{h=await m.json()}catch{}if(!m.ok){if(h&&h.error==="session_revoked"){location.
href="/login";return}u&&(u.innerHTML='<div class="text-xs text-red-400">\u30BB\u30C3\u30B7\u30E7\u30F3\u306E\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002</div>');
return}const v=(h.sessions||[]).filter(_=>!_.is_revoked);G(v)},"loadSessions"),U=r(()=>{const u=get(
"session-refresh-btn");u&&(u.onclick=()=>P());const m=get("session-revoke-others-btn");m&&(m.onclick=
async()=>{if(!confirm("\u73FE\u5728\u306E\u7AEF\u672B\u4EE5\u5916\u3092\u30ED\u30B0\u30A2\u30A6\u30C8\u3057\u307E\u3059\u304B\uFF1F"))
return;(await apiFetch("/api/sessions/revoke_others",{method:"POST"})).ok?await P():showToast("\u64CD\u4F5C\u306B\u5931\u6557\
\u3057\u307E\u3057\u305F","error",!0)});const h=get("session-revoke-all-btn");h&&(h.onclick=async()=>{
if(!confirm("\u5168\u30BB\u30C3\u30B7\u30E7\u30F3\u3092\u5F37\u5236\u30ED\u30B0\u30A2\u30A6\u30C8\u3057\u307E\u3059\u3002\u3088\u308D\u3057\u3044\u3067\u3059\u304B\uFF1F"))
return;(await apiFetch("/api/sessions/revoke_all",{method:"POST"})).ok?location.href="/login":showToast(
"\u64CD\u4F5C\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",!0)})},"bindSessionButtons");if(ensureUserSettingsSnapshot().
then(u=>{u&&(currentVisionModel=u.default_vision_model||"gemini-3-flash-preview"),applyChatDefaults(
u);try{loadMcpServers()}catch{}u&&u.theme_color&&applyThemeColor(u.theme_color,!0),u&&Object.prototype.
hasOwnProperty.call(u,"minimal_prompt_mode")&&u.minimal_prompt_mode?setMinimalPromptMode(!0):u&&Object.
prototype.hasOwnProperty.call(u,"compact_prompt_mode")&&setCompactPromptMode(!!u.compact_prompt_mode),
get("set-server-diagnostic-log-retention-hours")&&(get("set-server-diagnostic-log-retention-hours").
value=u.server_diagnostic_log_retention_hours||1),get("set-server-diagnostic-log")&&(get("set-server\
-diagnostic-log").checked=u.enable_server_diagnostic_log===!0),get("set-client-debug-log")&&syncClientDebugLogToggle(
u.enable_client_debug_log===!0,"settings sync"),u&&Object.prototype.hasOwnProperty.call(u,"show_head\
er_feedback_button")&&(get("set-header-feedback-button")&&(get("set-header-feedback-button").checked=
u.show_header_feedback_button===!0),typeof syncHeaderFeedbackButtonVisibility=="function"&&syncHeaderFeedbackButtonVisibility(
u.show_header_feedback_button===!0));const m=get("enable-sys-prompt");m&&u&&u.system_prompt&&String(
u.system_prompt).trim()&&(!m.disabled&&!u.default_enable_system_prompt&&!u.use_last_chat_settings&&(m.
checked=!0),O())}).catch(()=>{}),installAdminSidebarDebugObserver(),isAdminSidebarDebugEnabled())try{
nativeConsoleInfo(ADMIN_SIDEBAR_DEBUG_PREFIX,"enabled. Open the browser DevTools Console (F12). Afte\
r reproducing, run copyAdminSidebarDebug() and paste the result.")}catch{}snapshotSidebarHistory("pa\
ge-init"),loadThreads(),loadSkills(),typeof window.loadProjects=="function"&&window.loadProjects(),get(
"send-btn").onclick=()=>{isStopMode?stopGeneration():sendMessage()},get("new-chat-btn").onclick=()=>startNewChat(),
bindUploadButton(),bindThinkingEffortSync(),bindMinimalOptionsEvents();const J=get("vision-model-cha\
nge-btn");J&&(J.onclick=()=>_openVisionModelSelector());const H=get("compression-format-only");H&&(H.
onchange=()=>{const u=H.checked,m=get("compression-max-size"),h=get("compression-max-dim");m&&(m.disabled=
u),h&&(h.disabled=u);const v=get("compression-size-wrap"),_=get("compression-dim-wrap");v&&(v.style.
opacity=u?"0.4":"1"),_&&(_.style.opacity=u?"0.4":"1")});const V=r(()=>{const u=get("enable-temporary\
-chat");!u||u.dataset.bound==="1"||(u.dataset.bound="1",u.checked=!!temporaryChatEnabled,u.onchange=
async()=>{const m=temporaryChatEnabled;await applyTemporaryChatSetting(u.checked)||(setTemporaryChatUiState(
m),ensureTemporaryChatHeartbeat(!1))})},"bindTemporaryChatToggle");V(),document.addEventListener("vi\
sibilitychange",()=>{document.visibilityState==="visible"&&ensureTemporaryChatHeartbeat(!0)}),window.
addEventListener("focus",()=>{ensureTemporaryChatHeartbeat(!0)}),window.addEventListener("beforeunlo\
ad",()=>{stopTemporaryChatHeartbeat(),stopCameraCaptureStream()});const oe=get("storage-usage-refres\
h");oe&&(oe.onclick=()=>loadStorageUsage());let W=null;const ae=r(()=>{const u=new Uint8Array(16);return window.
crypto.getRandomValues(u),Array.from(u,m=>m.toString(16).padStart(2,"0")).join("")},"createAccountTr\
ansferId"),re=r((u={})=>{const m=get("account-transfer-progress"),h=get("account-transfer-progress-b\
ar"),v=get("account-transfer-progress-percent"),_=get("account-transfer-progress-text"),M=get("accou\
nt-transfer-progress-detail"),A=Math.max(0,Math.min(100,Number(u.progress)||0));if(m&&m.classList.remove(
"hidden"),h&&(h.style.width=`${A}%`),v&&(v.textContent=`${Math.round(A)}%`),_&&(_.textContent=u.message||
"\u51E6\u7406\u72B6\u6CC1\u3092\u78BA\u8A8D\u3057\u3066\u3044\u307E\u3059"),M){const E={queued:"\u9806\u756A\u5F85\u3061",
preparing:"\u30C7\u30FC\u30BF\u3092\u6E96\u5099\u4E2D",exporting_files:"\u30D5\u30A1\u30A4\u30EB\u3092\u66F8\u304D\u51FA\u3057\u4E2D",
finalizing:"\u6700\u7D42\u51E6\u7406\u4E2D",ready:"\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9\u6E96\u5099\u5B8C\u4E86",
downloading:"\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9\u4E2D",uploading:"ZIP\u3092\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u4E2D",
validating:"ZIP\u3092\u691C\u8A3C\u4E2D",validating_files:"\u30D5\u30A1\u30A4\u30EB\u60C5\u5831\u3092\u691C\u8A3C\u4E2D",
reading_files:"\u30D5\u30A1\u30A4\u30EB\u3092\u8AAD\u307F\u8FBC\u307F\u4E2D",importing_settings:"\u8A2D\u5B9A\u3092\
\u53CD\u6620\u4E2D",importing_credentials:"\u8A8D\u8A3C\u60C5\u5831\u3092\u53CD\u6620\u4E2D",importing_skills:"\
Skill\u3092\u8FFD\u52A0\u4E2D",saving_files:"\u30D5\u30A1\u30A4\u30EB\u3092\u4FDD\u5B58\u4E2D",importing_chats:"\
\u30C1\u30E3\u30C3\u30C8\u5C65\u6B74\u3092\u8FFD\u52A0\u4E2D",importing_feedback:"\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u3092\u8FFD\u52A0\u4E2D",
importing_diagnostics:"\u8A3A\u65AD\u30C7\u30FC\u30BF\u3092\u8FFD\u52A0\u4E2D",cancelling:"\u30AD\u30E3\u30F3\u30BB\u30EB\u51E6\u7406\u4E2D",
cancelled:"\u30AD\u30E3\u30F3\u30BB\u30EB\u6E08\u307F",expired:"\u4FDD\u5B58\u671F\u9650\u5207\u308C",
completed:"\u5B8C\u4E86",failed:"\u5931\u6557"};M.textContent=E[u.phase]||"\u51E6\u7406\u72B6\u6CC1\u3092\u78BA\u8A8D\u3057\u3066\u3044\u307E\u3059\u3002"}
const L=get("account-transfer-cancel-btn");L&&L.classList.toggle("hidden",["ready","completed","fail\
ed","cancelled","expired"].includes(u.phase))},"renderAccountTransferProgress"),ue=r(u=>{Ie&&(Ie.disabled=
!!u);const m=get("account-import-btn");m&&(m.disabled=!!u);const h=get("account-transfer-cancel-btn");
h&&(h.disabled=!u)},"setAccountTransferControls"),te=r((u={})=>{const m=get("account-export-ready"),
h=get("account-export-ready-text"),v=get("account-export-expiry"),_=get("account-export-download-btn"),
M=!!(u.available&&u.download_url);if(m&&m.classList.toggle("hidden",!M),!M){_&&_.removeAttribute("hr\
ef");return}const A=Math.max(0,Number(u.size_bytes)||0),L=A>=1024*1024*1024?`${(A/(1024*1024*1024)).
toFixed(2)} GB`:`${(A/(1024*1024)).toFixed(1)} MB`;if(h){const E=Number(u.unreadable_count)>0?`\uFF08\u8AAD\u53D6\u4E0D\u80FD\
 ${Number(u.unreadable_count)}\u4EF6\u3092\u5FA9\u65E7\u7528\u3068\u3057\u3066\u53CE\u9332\uFF09`:"";
h.textContent=`\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8ZIP\u3092\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9\u3067\u304D\u307E\u3059\uFF1A${L}${E}`}
if(v){const E=u.expires_at?new Date(u.expires_at):null;v.textContent=E&&!Number.isNaN(E.getTime())?`\
\u4FDD\u5B58\u671F\u9650\uFF1A${E.toLocaleString()}\uFF08\u671F\u9650\u5F8C\u306B\u81EA\u52D5\u524A\u9664\uFF09`:
"\u5B8C\u6210\u304B\u30891\u6642\u9593\u5F8C\u306B\u81EA\u52D5\u524A\u9664\u3055\u308C\u307E\u3059\u3002"}
_&&(_.href=u.download_url)},"renderAccountExportAvailability"),pe=r(async u=>{for(;W===u&&!u.stopped;){
try{const m=await apiFetch(`/api/account/transfer/${u.id}`,manualSpinnerRequestOptions({cache:"no-st\
ore"})),h=await m.json().catch(()=>({}));if(m.ok&&(h.state!=="pending"&&re(h),["ready","completed","\
failed","cancelled","expired"].includes(h.state)))return h}catch{}await new Promise(m=>setTimeout(m,
700))}return null},"pollAccountTransfer"),Q=r((u,m,h=!0)=>{m&&(re(m),te(m),h&&m.state==="ready"?showToast(
m.message||"\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8ZIP\u306E\u6E96\u5099\u304C\u5B8C\u4E86\u3057\u307E\u3057\u305F",
Number(m.unreadable_count)>0?"warning":"success",Number(m.unreadable_count)>0):h&&m.state==="failed"&&
showToast(m.message||"\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0),we(u))},"handleFinishedAccountExport"),Te=r(async()=>{try{const u=await apiFetch("/api/a\
ccount/export/latest",manualSpinnerRequestOptions({cache:"no-store"})),m=await u.json().catch(()=>({}));
if(!u.ok)return;if(te(m),m.state==="ready"){re(m);return}if(["failed","cancelled","expired"].includes(
m.state)){re(m);return}if(!["queued","running","cancelling"].includes(m.state)||!m.job_id||W&&W.id===
m.job_id||W)return;const h={id:m.job_id,type:"export",stopped:!1,restored:!0};W=h,ue(!0),re(m);const v=await pe(
h);v&&Q(h,v,!0)}catch{}},"refreshLatestAccountExport"),we=r(u=>{W===u&&(W=null),u.stopped=!0,ue(!1)},
"finishAccountTransfer"),Se=get("account-transfer-cancel-btn");Se&&(Se.onclick=async()=>{const u=W;if(!(!u||
u.stopped)){u.cancelRequested=!0,Se.disabled=!0,re({progress:0,phase:"cancelling",message:"\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u3066\u3044\u307E\
\u3059"});try{await apiFetch(`/api/account/transfer/${u.id}/cancel`,manualSpinnerRequestOptions({method:"\
POST"}))}catch{}u.controller&&u.controller.abort(),re({progress:0,phase:"cancelled",message:"\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\
\u3057\u305F"}),u.type==="export"&&te({available:!1}),we(u),showToast("\u51E6\u7406\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F",
"info")}});const Ie=get("account-export-btn");Ie&&(Ie.onclick=async()=>{if(W)return;const u={id:ae(),
type:"export",stopped:!1};W=u,ue(!0),te({available:!1}),re({progress:0,phase:"queued",message:"\u30A8\u30AF\u30B9\u30DD\u30FC\
\u30C8\u3092\u53D7\u3051\u4ED8\u3051\u3066\u3044\u307E\u3059"});try{const m=await apiFetch("/api/acc\
ount/export",manualSpinnerRequestOptions({method:"POST",headers:{"Content-Type":"application/json"},
body:JSON.stringify({job_id:u.id}),keepalive:!0})),h=await m.json().catch(()=>({}));if(m.status===409&&
h.error==="export_in_progress"&&h.job_id)u.id=h.job_id;else if(!m.ok)throw new Error(h.error==="rate\
_limit"?"\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8\u56DE\u6570\u306E\u4E0A\u9650\u306B\u9054\u3057\u307E\u3057\u305F":
h.error||"\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8\u3092\u958B\u59CB\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F");
re({progress:0,phase:"queued",message:"\u30D0\u30C3\u30AF\u30B0\u30E9\u30A6\u30F3\u30C9\u3067\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8\u3057\u3066\u3044\u307E\u3059"});
const v=await pe(u);!u.cancelRequested&&v&&Q(u,v,!0)}catch(m){const h=m&&m.message?m.message:"\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8\
\u3092\u958B\u59CB\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F";re({progress:0,phase:"failed",message:h}),
showToast(h,"error",!0),we(u)}});const xe=get("account-export-download-btn");xe&&xe.addEventListener(
"click",async u=>{const m=xe.getAttribute("href");if(!(!m||m==="#")){u.preventDefault();try{const h=await apiFetch(
"/api/account/export/latest",manualSpinnerRequestOptions({cache:"no-store"})),v=await h.json().catch(
()=>({}));h.ok&&v.available&&v.download_url?(xe.href=v.download_url,window.location.assign(v.download_url)):
(te(v),re(v),showToast("\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8ZIP\u3092\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9\u3067\u304D\u307E\u305B\u3093\u3002\u6700\u65B0\u306E\u72B6\u614B\u3092\u78BA\u8A8D\u3057\u3066\u304F\u3060\u3055\u3044\u3002",
"warning",!0),Te())}catch{window.location.assign(m)}}}),ue(!1),Te();const it=get("import-files-grid"),
he=get("import-files-info"),be=get("import-files-summary"),Ce=r(u=>{const m=Math.max(0,Number(u)||0);
return m>=1024*1024*1024?`${(m/(1024*1024*1024)).toFixed(2)} GB`:m>=1024*1024?`${(m/(1024*1024)).toFixed(
1)} MB`:m>=1024?`${Math.round(m/1024)} KB`:`${m} B`},"importFormatBytes");let ee=null;const Je=r(()=>{
if(!ee)return;const u=ee.files,m=ee.selection;let h=0;u.forEach(M=>{m.has(M.archive_path)&&(h+=Number(
M.size_bytes)||0)});const v=Number(ee.available_bytes)||0,_=h>v;be&&(be.textContent=`\u9078\u629E\u4E2D: ${Ce(
h)} / \u5229\u7528\u53EF\u80FD: ${Ce(v)}${_?" \uFF08\u5BB9\u91CF\u8D85\u904E\uFF09":""}`,be.classList.
toggle("text-red-300",_)),he&&(he.textContent=`${u.length} files`)},"updateImportFileSelectionUi"),Qe=r(
()=>{if(!it||!ee)return;it.innerHTML="";const u=ee.files;if(!u.length){it.innerHTML='<div class="tex\
t-xs text-gray-500">\u30A4\u30F3\u30DD\u30FC\u30C8\u53EF\u80FD\u306A\u30D5\u30A1\u30A4\u30EB\u304C\u3042\u308A\u307E\u305B\u3093\u3002</div>',
Je();return}u.forEach(m=>{const h=document.createElement("label"),v=ee.selection.has(m.archive_path);
h.className=`relative bg-gray-800 border rounded flex items-center gap-2 p-2 cursor-pointer transiti\
on hover:border-blue-500 ${v?"border-blue-500":"border-gray-600"}`,h.innerHTML=`<input type="checkbo\
x" class="import-file-check accent-blue-500 w-4 h-4 shrink-0"${v?" checked":""}><div class="min-w-0 \
flex-1"><div class="text-xs text-gray-200 truncate" title="${escapeHtml(m.display_name)}">${escapeHtml(
m.display_name)}</div><div class="text-[10px] text-gray-500">${Ce(m.size_bytes)}</div></div>`;const _=h.
querySelector(".import-file-check");_.addEventListener("change",()=>{_.checked?ee.selection.add(m.archive_path):
ee.selection.delete(m.archive_path),h.classList.toggle("border-blue-500",_.checked),h.classList.toggle(
"border-gray-600",!_.checked),Je()}),it.appendChild(h)}),Je()},"renderImportFileItems"),xt=r(u=>new Promise(
m=>{if(ee={files:u.files||[],selection:new Set((u.files||[]).map(h=>h.archive_path)),available_bytes:u.
available_bytes,resolve:m},Qe(),!get("import-files-modal")){m(null);return}showModal("import-files-m\
odal")}),"showImportFileSelection"),_t=r(u=>{if(hideModal("import-files-modal"),ee){const m=ee.resolve;
ee=null,m(u)}},"closeImportFileSelection"),Be=get("import-files-close");Be&&(Be.onclick=()=>_t(null));
const st=get("import-files-cancel");st&&(st.onclick=()=>_t(null));const Ve=get("import-files-confirm");
Ve&&(Ve.onclick=()=>{if(!ee)return;const u=Array.from(ee.selection);_t(u.length?u.join(","):"__none_\
_")});const Mt=get("import-files-select-all");Mt&&(Mt.onclick=()=>{ee&&(ee.files.forEach(u=>ee.selection.
add(u.archive_path)),Qe())});const At=get("import-files-none");At&&(At.onclick=()=>{ee&&(ee.selection.
clear(),Qe())});const Et={system_prompt:"\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8",system_prompt_enabled:"\
\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u4F7F\u7528",apply_global_system_prompt:"\
\u5168\u4F53\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u9069\u7528",apply_auto_system_prompt_notices:"\
\u81EA\u52D5\u6CE8\u5165\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u9069\u7528",auto_system_prompt_notices_config:"\
\u81EA\u52D5\u6CE8\u5165\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\u306E\u7A2E\u985E\u5225\u8A2D\u5B9A",
gemini_backend:"Gemini \u30D0\u30C3\u30AF\u30A8\u30F3\u30C9",gemini_vertex_location:"Vertex AI \u30ED\u30B1\u30FC\u30B7\u30E7\
\u30F3",mic_transcribe_mode:"\u30DE\u30A4\u30AF\u6587\u5B57\u8D77\u3053\u3057\u65B9\u5F0F",stt_model:"\
STT\u30E2\u30C7\u30EB",llm_transcribe_prompt:"LLM\u6587\u5B57\u8D77\u3053\u3057\u30D7\u30ED\u30F3\u30D7\u30C8",
enter_to_send:"Enter\u30AD\u30FC\u3067\u9001\u4FE1",use_sw_cache:"Service Worker\u30AD\u30E3\u30C3\u30B7\u30E5",
clear_cache_on_version_update:"\u30D0\u30FC\u30B8\u30E7\u30F3\u66F4\u65B0\u6642\u30AD\u30E3\u30C3\u30B7\u30E5\u524A\u9664",
theme_color:"\u30C6\u30FC\u30DE\u30AB\u30E9\u30FC",liquid_glass_enabled:"Liquid Glass",light_mode_enabled:"\
\u30E9\u30A4\u30C8\u30E2\u30FC\u30C9",auto_search_on_links:"\u30EA\u30F3\u30AF\u3067\u81EA\u52D5\u691C\u7D22",
compact_prompt_mode:"\u30D7\u30ED\u30F3\u30D7\u30C8\u30D0\u30FC\u8868\u793A\uFF08\u30B3\u30F3\u30D1\u30AF\u30C8\uFF09",
minimal_prompt_mode:"\u30D7\u30ED\u30F3\u30D7\u30C8\u30D0\u30FC\u8868\u793A\uFF08\u30DF\u30CB\u30DE\u30EB\uFF09",
use_last_chat_settings:"\u76F4\u524D\u306E\u30C1\u30E3\u30C3\u30C8\u8A2D\u5B9A\u3092\u4F7F\u7528",branch_include_project:"\
\u5206\u5C90\u30C1\u30E3\u30C3\u30C8\u3092\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8\u306B\u542B\u3081\u308B",
voice_studio_ui:"\u97F3\u58F0\u30B9\u30BF\u30B8\u30AAUI",math_steps_enabled:"\u6570\u5B66\u30B9\u30C6\u30C3\u30D7\u89E3\u8AAC",
math_steps_config:"\u6570\u5B66\u30B9\u30C6\u30C3\u30D7\u306E\u8A2D\u5B9A",default_math_steps:"\u65E2\u5B9A: \u6570\
\u5B66\u30B9\u30C6\u30C3\u30D7",temp_chat_timeout_seconds:"\u4E00\u6642\u30C1\u30E3\u30C3\u30C8\u306E\u6709\u52B9\u6642\u9593\uFF08\u79D2\uFF09",
default_model:"\u65E2\u5B9A\u306E\u30E2\u30C7\u30EB",default_enable_search:"\u65E2\u5B9A: Search",default_gemini_free_tier:"\
\u65E2\u5B9A: Gemini\u7121\u6599\u67A0",default_gemini_flex:"\u65E2\u5B9A: Gemini Flex",default_enable_url_context:"\
\u65E2\u5B9A: URL\u30B3\u30F3\u30C6\u30AD\u30B9\u30C8",default_enable_maps:"\u65E2\u5B9A: Maps",default_enable_python:"\
\u65E2\u5B9A: Python",default_enable_file_creation:"\u65E2\u5B9A: File",default_enable_thinking:"\u65E2\u5B9A:\
 Thinking",default_thinking_level:"\u65E2\u5B9A: Thinking\u30EC\u30D9\u30EB",default_thinking_budget:"\
\u65E2\u5B9A: Thinking budget",default_reasoning_effort:"\u65E2\u5B9A: Reasoning effort",default_enable_system_prompt:"\
\u65E2\u5B9A: \u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8",default_enable_mcp:"\u65E2\u5B9A: MCP",
default_safety_setting:"\u65E2\u5B9A: \u5B89\u5168\u8A2D\u5B9A",default_vision_model:"Vision Model",
rich_paste_prompt_default:"\u30EA\u30C3\u30C1\u8CBC\u308A\u4ED8\u3051\u30D7\u30ED\u30F3\u30D7\u30C8",
rich_paste_prompt_use_custom_default:"\u30EA\u30C3\u30C1\u8CBC\u308A\u4ED8\u3051\u30AB\u30B9\u30BF\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\u65E2\u5B9A",
last_model:"\u76F4\u524D\u306E\u30E2\u30C7\u30EB",last_enable_search:"\u76F4\u524D: Search",last_gemini_free_tier:"\
\u76F4\u524D: Gemini\u7121\u6599\u67A0",last_gemini_flex:"\u76F4\u524D: Gemini Flex",last_enable_url_context:"\
\u76F4\u524D: URL\u30B3\u30F3\u30C6\u30AD\u30B9\u30C8",last_enable_maps:"\u76F4\u524D: Maps",last_enable_python:"\
\u76F4\u524D: Python",last_enable_file_creation:"\u76F4\u524D: File",last_enable_thinking:"\u76F4\u524D: Think\
ing",last_thinking_level:"\u76F4\u524D: Thinking\u30EC\u30D9\u30EB",last_thinking_budget:"\u76F4\u524D: Thinki\
ng budget",last_reasoning_effort:"\u76F4\u524D: Reasoning effort",last_enable_system_prompt:"\u76F4\u524D: \u30B7\u30B9\u30C6\
\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8",last_enable_mcp:"\u76F4\u524D: MCP",last_safety_setting:"\u76F4\u524D: \u5B89\
\u5168\u8A2D\u5B9A",last_math_steps:"\u76F4\u524D: \u6570\u5B66\u30B9\u30C6\u30C3\u30D7",enable_latency_metrics:"\
\u30EC\u30B9\u30DD\u30F3\u30B9\u901F\u5EA6\u306E\u8A08\u6E2C",enable_client_debug_log:"\u30C7\u30D0\u30C3\u30B0\u30ED\u30B0\u306E\u62E1\u5F35\u9001\u4FE1",
show_header_feedback_button:"\u30D8\u30C3\u30C0\u30FC\u306B\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u30DC\u30BF\u30F3\u3092\u8868\u793A"},
Ge=r(u=>{if(u===!0)return"ON";if(u===!1)return"OFF";if(u==null||u==="")return"\u672A\u8A2D\u5B9A";const m=String(
u);return m.length>60?m.slice(0,60)+"\u2026":m},"formatAccountSettingValue");let ut=null;const Fe=r(
u=>{if(ut){const m=ut;ut=null,hideModal("settings-confirmation-modal"),m(u)}},"resolveSettingsImport\
Confirmation"),kt=r(u=>new Promise(m=>{if(!get("settings-confirmation-modal")){m(!0);return}ut=m;const v=Array.
isArray(u&&u.settings_changes)?u.settings_changes:[],_=get("settings-confirmation-list");_&&(v.length?
_.innerHTML=v.map(A=>{const L=Et[A.field]||A.field,E=Ge(A.current),N=Ge(A.incoming);return`<div clas\
s="rounded border border-gray-700 bg-gray-800/60 p-2">
                                <div class="text-xs font-bold text-gray-100">${escapeHtml(L)}</div>
                                <div class="text-[11px] text-gray-400 mt-1">\u73FE\u5728: ${escapeHtml(
E)}</div>
                                <div class="text-[11px] text-emerald-300">\u2192 ${escapeHtml(N)}</d\
iv>
                            </div>`}).join(""):_.innerHTML='<div class="text-xs text-gray-400">\u5909\u66F4\u3055\u308C\u308B\
\u8A2D\u5B9A\u306F\u3042\u308A\u307E\u305B\u3093\u3067\u3057\u305F\u3002</div>');const M=get("settin\
gs-confirmation-count");M&&(M.textContent=`${v.length}\u4EF6\u306E\u8A2D\u5B9A\u304C\u5909\u66F4\u3055\u308C\u307E\u3059`),
showModal("settings-confirmation-modal")}),"showSettingsImportConfirmation"),tt=get("settings-confir\
mation-modal");tt&&tt.addEventListener("click",u=>{u.target===tt&&Fe(!1)});const pt=get("settings-co\
nfirmation-close");pt&&(pt.onclick=()=>Fe(!1));const zt=get("settings-confirmation-cancel");zt&&(zt.
onclick=()=>Fe(!1));const Ot=get("settings-confirmation-confirm");Ot&&(Ot.onclick=()=>Fe(!0));const $t=get(
"account-import-btn"),Dt=get("account-import-inplace"),Vt=get("account-import-inplace-warning");if(Dt&&
Vt){const u=r(()=>Vt.classList.toggle("hidden",!Dt.checked),"syncInplaceWarn");Dt.addEventListener("\
change",u),u()}$t&&($t.onclick=async()=>{const u=get("account-import-file"),m=u&&u.files?u.files[0]:
null,h=get("account-import-categories"),v=h?Array.from(h.querySelectorAll('input[type="checkbox"]:ch\
ecked')).map(ce=>ce.value):[],_=get("account-import-inplace"),M=!!(_&&_.checked),A=get("account-impo\
rt-settings-bypass"),L=!!(A&&A.checked);let E=!1;if(!m){showToast("\u30A4\u30F3\u30DD\u30FC\u30C8\u3059\u308BZIP\u30D5\u30A1\u30A4\u30EB\u3092\u9078\u629E\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}if(!v.length){showToast("\u30A4\u30F3\u30DD\u30FC\u30C8\u3059\u308B\u30C7\u30FC\u30BF\u30921\u3064\u4EE5\u4E0A\u9078\u629E\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}const N=h?Array.from(h.querySelectorAll('input[type="checkbox"]:checked')).map(ce=>(ce.
closest("label")&&ce.closest("label").textContent||ce.value).trim()):v;if(!confirm(`\u6B21\u306E\u30C7\u30FC\u30BF\u3092\u30A4\u30F3\u30DD\u30FC\u30C8\u3057\u307E\u3059\u3002\u65E2\
\u5B58\u30C7\u30FC\u30BF\u306F\u524A\u9664\u3055\u308C\u307E\u305B\u3093\u3002\u3059\u3067\u306B\u540C\u3058\u5185\u5BB9\u306E\u30C7\u30FC\u30BF\u304C\u3042\u308B\u5834\u5408\u306F\u30B9\u30AD\u30C3\u30D7\u3055\u308C\u307E\u3059\u3002

${N.join("\u3001")}${M?`
\u203B\u300C\u5143\u306E\u5834\u6240\u3078\u5FA9\u5143\u300D: \u3053\u306E\u30A2\u30AB\u30A6\u30F3\u30C8\u306E\u540C\u540D\u30D5\u30A1\u30A4\u30EB\u3092\u4E0A\u66F8\u304D\u3057\u307E\u3059`:
""}

\u7D9A\u884C\u3057\u307E\u3059\u304B\uFF1F`))return;const D={id:ae(),type:"import",stopped:!1,controller:new AbortController};
W=D,ue(!0),re({progress:0,phase:"uploading",message:"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u3092\u6E96\u5099\u3057\u3066\u3044\u307E\u3059"});
const Y=get("account-import-result");let X=Promise.resolve(null);try{const se=Math.max(1,Math.ceil(m.
size/10485760)),ge=await apiFetch("/api/account/import/upload/start",manualSpinnerRequestOptions({method:"\
POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({size:m.size}),signal:D.controller.
signal})),Z=await ge.json().catch(()=>({}));if(!ge.ok)throw new Error(Z.error||"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u3092\u958B\u59CB\u3067\u304D\u307E\u305B\u3093");
D.uploadId=Z.upload_id;const ve=Z.chunk_size||10485760;let le=0,fe=0;const ye=r(async()=>{for(;;){const Pe=fe++;
if(Pe>=se)return;const Le=m.slice(Pe*ve,Math.min(m.size,(Pe+1)*ve)),Xe=new FormData;Xe.append("chunk",
Le,m.name),Xe.append("index",String(Pe));const dt=await apiFetch(`/api/account/import/upload/${encodeURIComponent(
D.uploadId)}/chunk`,manualSpinnerRequestOptions({method:"POST",body:Xe,signal:D.controller.signal})),
wt=await dt.json().catch(()=>({}));if(!dt.ok)throw new Error(wt.error||"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
le++,re({progress:Math.min(35,Math.round(le/se*35)),phase:"uploading",message:`ZIP\u3092\u4E26\u5217\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u3057\u3066\u3044\u307E\u3059\uFF08${le}\
/${se}\uFF09`}),window.ConnectionMonitor&&window.ConnectionMonitor.reportActivity()}},"uploadWorker");
let De=!1;window.ConnectionMonitor&&(window.ConnectionMonitor.operationStarted(),De=!0);try{await Promise.
all([ye(),ye(),ye()]);const Pe=await apiFetch(`/api/account/import/upload/${encodeURIComponent(D.uploadId)}\
/complete`,manualSpinnerRequestOptions({method:"POST",signal:D.controller.signal})),Le=await Pe.json().
catch(()=>({}));if(!Pe.ok)throw new Error(Le.error||"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u3092\u5B8C\u4E86\u3067\u304D\u307E\u305B\u3093");
re({progress:35,phase:"validating",message:"ZIP\u3092\u691C\u8A3C\u3057\u3066\u3044\u307E\u3059"})}finally{
De&&window.ConnectionMonitor&&window.ConnectionMonitor.operationEnded()}let Ke="",gt=!1,ht=0;const en=r(
async()=>{let Pe=!1;const Le=r(()=>{Pe||(Pe=!0,setTimeout(()=>{location.reload()},1100))},"scheduleR\
eload");try{const Xe=await apiFetch(CHAT_CONFIG.urls.handleSettingsQuery,{cache:"no-store"}),dt=await Xe.
json().catch(()=>null);if(!Xe.ok||!dt){Le();return}cacheUserSettings(dt);const wt=get("settings-moda\
l");if(wt&&wt.classList.contains("modal-open"))try{rt(dt)}catch{}dt.theme_color&&applyThemeColor(dt.
theme_color,!0),Object.prototype.hasOwnProperty.call(dt,"minimal_prompt_mode")&&dt.minimal_prompt_mode?
setMinimalPromptMode(!0):Object.prototype.hasOwnProperty.call(dt,"compact_prompt_mode")&&setCompactPromptMode(
!!dt.compact_prompt_mode)}catch{}Le()},"refreshSettingsFormAfterImport"),Ut=r(Pe=>{const Le=Pe&&Pe.message||
"\u30A4\u30F3\u30DD\u30FC\u30C8\u304C\u5B8C\u4E86\u3057\u307E\u3057\u305F";Y&&(Y.textContent=`\u5B8C\u4E86: ${Le}`,
Y.classList.remove("hidden","text-red-300"),Y.classList.add("text-emerald-300")),re({progress:100,phase:"\
completed",message:Le}),showToast("\u9078\u629E\u3057\u305F\u30A2\u30AB\u30A6\u30F3\u30C8\u30C7\u30FC\u30BF\u3092\u30A4\u30F3\u30DD\u30FC\u30C8\u3057\u307E\u3057\u305F",
"success"),v.includes("chats")&&loadThreads(),v.includes("skills")&&loadSkills(),v.includes("project\
s")&&typeof window.loadProjects=="function"&&window.loadProjects(),v.includes("files")&&loadStorageUsage(),
(v.includes("settings")||v.includes("api_credentials"))&&en()},"finishImportSuccess"),ln=r(async()=>{
try{const Le=await(await apiFetch(`/api/account/transfer/${D.id}`,manualSpinnerRequestOptions({cache:"\
no-store"}))).json().catch(()=>null);return Le&&Le.state?Le:null}catch{return null}},"fetchImportSta\
tus"),tn=r(async()=>{const Pe=await ln();if(!Pe)return{status:"unknown"};if(Pe.state==="completed")return Ut(
Pe),{status:"done"};if(["failed","cancelled","expired"].includes(Pe.state))throw new Error(Pe.message||
"\u30A4\u30F3\u30DD\u30FC\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F");if(Pe.state==="needs_sel\
ection"&&Array.isArray(Pe.files)){const Le=await xt({files:Pe.files,available_bytes:Pe.available_bytes});
return Le===null?(re({progress:0,phase:"cancelled",message:"\u30D5\u30A1\u30A4\u30EB\u9078\u629E\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F"}),
D.uploadId&&apiFetch(`/api/account/import/upload/${encodeURIComponent(D.uploadId)}`,manualSpinnerRequestOptions(
{method:"DELETE"})).catch(()=>null),{status:"cancelled"}):(Ke=Le,{status:"reselect"})}if(Pe.state===
"needs_settings_confirmation"&&Array.isArray(Pe.settings_changes))return await kt({settings_changes:Pe.
settings_changes})?(E=!0,{status:"reselect"}):(re({progress:0,phase:"cancelled",message:"\u8A2D\u5B9A\u306E\u30A4\u30F3\u30DD\u30FC\u30C8\u3092\u30AD\u30E3\
\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F"}),D.uploadId&&apiFetch(`/api/account/import/upload/${encodeURIComponent(
D.uploadId)}`,manualSpinnerRequestOptions({method:"DELETE"})).catch(()=>null),{status:"cancelled"});
if(Pe.state==="running"){const Le=await Promise.race([X.catch(()=>null),new Promise(Xe=>setTimeout(()=>Xe(
null),6e4))]);if(Le&&Le.state==="completed")return Ut(Le),{status:"done"};throw Le&&["failed","cance\
lled","expired"].includes(Le.state)?new Error(Le.message||"\u30A4\u30F3\u30DD\u30FC\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F"):
new Error("\u30A4\u30F3\u30DD\u30FC\u30C8\u51E6\u7406\u304C\u30B5\u30FC\u30D0\u30FC\u5074\u3067\u7D99\u7D9A\u4E2D\u3067\u3059\u3002\u3057\u3070\u3089\u304F\u3057\u3066\u304B\u3089\u30DA\u30FC\u30B8\u3092\u518D\u8AAD\u307F\u8FBC\u307F\u3057\u3066\u78BA\u8A8D\u3057\u3066\u304F\u3060\u3055\u3044")}
return{status:"unknown"}},"settleUnreadableImport");for(;!gt;){D.stopped=!0,await X.catch(()=>null),
D.stopped=!1,X=pe(D);let Pe;try{Pe=await apiFetch("/api/account/import",manualSpinnerRequestOptions(
{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({upload_id:D.uploadId,
categories:v.join(","),job_id:D.id,selected_files:Ke,restore_inplace:M,confirm_settings:E||L}),signal:D.
controller.signal}))}catch(Ue){if(D.cancelRequested||Ue&&Ue.name==="AbortError")throw Ue;const Ze=await tn();
if(Ze.status==="done"){gt=!0;break}if(Ze.status==="cancelled")return;if(Ze.status==="reselect")continue;
if(ht<2){ht++;continue}throw new Error("\u30A4\u30F3\u30DD\u30FC\u30C8\u5FDC\u7B54\u3092\u53D6\u5F97\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\u3002\u901A\u4FE1\u74B0\u5883\u3092\u3054\u78BA\u8A8D\u306E\u3046\u3048\u3001\u3082\u3046\u4E00\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044")}
let Le=null;try{Le=await Pe.json()}catch{Le=null}if(Le===null){const Ue=await tn();if(Ue.status==="d\
one"){gt=!0;break}if(Ue.status==="cancelled")return;if(Ue.status==="reselect")continue;if(Pe.ok)throw new Error(
"\u30A4\u30F3\u30DD\u30FC\u30C8\u7D50\u679C\u3092\u78BA\u8A8D\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\u3002\u30DA\u30FC\u30B8\u3092\u518D\u8AAD\u307F\u8FBC\u307F\u3057\u3066\u78BA\u8A8D\u3057\u3066\u304F\u3060\u3055\u3044");
if(ht<2){ht++;continue}throw new Error("\u30A4\u30F3\u30DD\u30FC\u30C8\u5FDC\u7B54\u3092\u53D6\u5F97\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\u3002\u901A\u4FE1\u74B0\u5883\u3092\u3054\u78BA\u8A8D\u306E\u3046\u3048\u3001\u3082\u3046\u4E00\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044")}
if(!Pe.ok&&Le.error==="storage_limit_files"&&Le.files){const Ue=await xt(Le);if(Ue===null){re({progress:0,
phase:"cancelled",message:"\u30D5\u30A1\u30A4\u30EB\u9078\u629E\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F"}),
D.uploadId&&apiFetch(`/api/account/import/upload/${encodeURIComponent(D.uploadId)}`,manualSpinnerRequestOptions(
{method:"DELETE"})).catch(()=>null);return}Ke=Ue;continue}if(Le&&Le.status==="settings_confirmation"&&
Array.isArray(Le.settings_changes)){if(!await kt(Le)){re({progress:0,phase:"cancelled",message:"\u8A2D\u5B9A\u306E\u30A4\
\u30F3\u30DD\u30FC\u30C8\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F"}),D.uploadId&&
apiFetch(`/api/account/import/upload/${encodeURIComponent(D.uploadId)}`,manualSpinnerRequestOptions(
{method:"DELETE"})).catch(()=>null);return}E=!0;continue}if(!Pe.ok)throw new Error(Le.error||"\u30A4\u30F3\u30DD\u30FC\u30C8\u306B\
\u5931\u6557\u3057\u307E\u3057\u305F");const Xe=Le.imported||{},dt=[`\u8A2D\u5B9A ${Xe.settings||0}\u4EF6`,
`API\u8A8D\u8A3C ${Xe.api_credentials||0}\u4EF6`,`\u30C1\u30E3\u30C3\u30C8 ${Xe.chats||0}\u4EF6`,`Sk\
ill ${Xe.skills||0}\u4EF6`,`\u30D5\u30A1\u30A4\u30EB ${Xe.files||0}\u4EF6`,`\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF ${Xe.
feedback||0}\u4EF6`,`\u8A3A\u65AD\u30C7\u30FC\u30BF ${Xe.diagnostics||0}\u4EF6`].join(" / "),wt=Le.duplicates||
{},Gt={chats:"\u30C1\u30E3\u30C3\u30C8",skills:"Skill",files:"\u30D5\u30A1\u30A4\u30EB",feedback:"\u30D5\u30A3\
\u30FC\u30C9\u30D0\u30C3\u30AF",diagnostics:"\u8A3A\u65AD\u30C7\u30FC\u30BF"},ke=[];for(const Ue of Object.
keys(Gt)){const Ze=Number(wt[Ue])||0;Ze>0&&ke.push(`${Gt[Ue]} ${Ze}\u4EF6`)}const je=ke.length?`\uFF08\u91CD\u8907\u3092\
\u30B9\u30AD\u30C3\u30D7: ${ke.join("\u3001")}\uFF09`:"";Y&&(Y.textContent=`\u5B8C\u4E86: ${dt}${je}`,
Y.classList.remove("hidden","text-red-300"),Y.classList.add("text-emerald-300")),re({progress:100,phase:"\
completed",message:"\u30A4\u30F3\u30DD\u30FC\u30C8\u304C\u5B8C\u4E86\u3057\u307E\u3057\u305F"}),showToast(
"\u9078\u629E\u3057\u305F\u30A2\u30AB\u30A6\u30F3\u30C8\u30C7\u30FC\u30BF\u3092\u30A4\u30F3\u30DD\u30FC\u30C8\u3057\u307E\u3057\u305F",
"success"),v.includes("chats")&&loadThreads(),v.includes("skills")&&loadSkills(),v.includes("project\
s")&&typeof window.loadProjects=="function"&&window.loadProjects(),v.includes("files")&&loadStorageUsage(),
(v.includes("settings")||v.includes("api_credentials"))&&en(),gt=!0}}catch(ce){if(D.uploadId&&apiFetch(
`/api/account/import/upload/${encodeURIComponent(D.uploadId)}`,manualSpinnerRequestOptions({method:"\
DELETE"})).catch(()=>null),D.cancelRequested||ce&&ce.name==="AbortError")return;const se=ce&&ce.message?
ce.message:"",ge=se==="storage_limit_exceeded"?"\u30B9\u30C8\u30EC\u30FC\u30B8\u4E0A\u9650\u3092\u8D85\u3048\u308B\u305F\u3081\u30A4\u30F3\u30DD\u30FC\u30C8\u3067\u304D\u307E\u305B\u3093":
se||"\u30A4\u30F3\u30DD\u30FC\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F";re({progress:0,phase:"\
failed",message:ge}),Y&&(Y.textContent=ge,Y.classList.remove("hidden","text-emerald-300"),Y.classList.
add("text-red-300")),showToast(ge,"error",!0)}finally{D.stopped=!0,await X.catch(()=>null),we(D)}});
const Pt=get("account-dedupe-btn"),It=get("account-dedupe-result"),Nt=r((u,m=!1)=>{It&&(It.textContent=
u,It.classList.remove("hidden"),It.classList.toggle("text-red-300",!!m),It.classList.toggle("text-em\
erald-300",!m))},"showDedupeResult");Pt&&(Pt.onclick=async()=>{const u=r(async()=>{const m=await apiFetch(
"/api/account/dedupe/preview",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(
{})}),h=await m.json().catch(()=>null);if(!m.ok||!h)throw new Error(h&&h.error||"\u91CD\u8907\u30C7\u30FC\u30BF\u3092\u78BA\u8A8D\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F");
if(!h.has_duplicates){Nt("\u91CD\u8907\u30C7\u30FC\u30BF\u306F\u898B\u3064\u304B\u308A\u307E\u305B\u3093\u3067\u3057\u305F");
return}const v=[],_={chats:"\u30C1\u30E3\u30C3\u30C8",skills:"Skill",files:"\u30D5\u30A1\u30A4\u30EB",
feedback:"\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF",diagnostics:"\u8A3A\u65AD\u30C7\u30FC\u30BF"};
for(const D of["chats","skills","files","feedback","diagnostics"]){const Y=Number(h.duplicates&&h.duplicates[D])||
0;Y>0&&v.push(`${_[D]} ${Y}\u4EF6`)}const M=Number(h.kept_referenced_files)>0?`
\u203B\u30C1\u30E3\u30C3\u30C8\u304B\u3089\u53C2\u7167\u3055\u308C\u3066\u3044\u308B\u305F\u3081\u3001\u30D5\u30A1\u30A4\u30EB ${h.
kept_referenced_files}\u4EF6\u306F\u524A\u9664\u305B\u305A\u6B8B\u3057\u307E\u3059\u3002`:"";if(!confirm(
`\u91CD\u8907\u30C7\u30FC\u30BF\u304C ${h.total}\u4EF6 \u898B\u3064\u304B\u308A\u307E\u3057\u305F\u3002

${v.join("\u3001")}${M}

\u540C\u3058\u5185\u5BB9\u306E\u30C7\u30FC\u30BF\u306F\u6700\u3082\u53E4\u30441\u4EF6\u3092\u6B8B\u3057\u3066\u524A\u9664\u3057\u307E\u3059\u3002\u7D9A\u884C\u3057\u307E\u3059\u304B\uFF1F`))
return;const A=await apiFetch("/api/account/dedupe/execute",{method:"POST",headers:{"Content-Type":"\
application/json"},body:JSON.stringify({})}),L=await A.json().catch(()=>null);if(!A.ok||!L)throw new Error(
L&&L.error||"\u91CD\u8907\u30C7\u30FC\u30BF\u306E\u4FEE\u5FA9\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
const E=[];for(const D of["chats","skills","files","feedback","diagnostics"]){const Y=Number(L.removed&&
L.removed[D])||0;Y>0&&E.push(`${_[D]} ${Y}\u4EF6`)}const N=Number(L.kept_referenced_files)>0?`\uFF08\u53C2\u7167\u306E\u305F\u3081\
\u6B8B\u3057\u305F\u30D5\u30A1\u30A4\u30EB ${L.kept_referenced_files}\u4EF6\uFF09`:"";Nt(`\u91CD\u8907\u30C7\u30FC\u30BF\u3092\u4FEE\u5FA9\u3057\u307E\
\u3057\u305F: ${E.join("\u3001")||"0\u4EF6"}${N}`),loadThreads(),loadSkills(),loadStorageUsage()},"r\
un");if(!Pt.disabled){Pt.disabled=!0,Nt("\u91CD\u8907\u30C7\u30FC\u30BF\u3092\u78BA\u8A8D\u3057\u3066\u3044\u307E\u3059...");
try{await u()}catch(m){Nt(m&&m.message||"\u91CD\u8907\u30C7\u30FC\u30BF\u306E\u4FEE\u5FA9\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
!0)}finally{Pt.disabled=!1}}});const Jt=get("site-cache-usage-refresh");Jt&&(Jt.onclick=()=>loadSiteCacheUsage());
const ie=get("clear-site-cache-btn");ie&&(ie.onclick=async()=>{confirm(`\u30B5\u30A4\u30C8\u30AD\u30E3\u30C3\u30B7\u30E5\u3092\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F
Cookie \u306F\u524A\u9664\u3055\u308C\u307E\u305B\u3093\u3002`)&&await clearSiteCacheAndReload(ie)});
const me=get("enc-scan-result"),Ne=r(async(u=null)=>{me&&(me.textContent="\u30B9\u30AD\u30E3\u30F3\u4E2D...");
let m="/api/encryption_scan";u&&(m+=`?thread_id=${encodeURIComponent(u)}`);try{const h=await apiFetch(
m,{cache:"no-store"}),v=await h.json();if(!h.ok){me&&(me.textContent=v.error||"\u5931\u6557\u3057\u307E\u3057\u305F");
return}const _=v.total||0,M=v.encrypted||0,A=v.unencrypted||0;let L=`Total: ${_} / Encrypted: ${M} /\
 Plain: ${A}`;if(v.samples&&v.samples.length){const E=v.samples.slice(0,8).map(N=>{const D=N.timestamp?
new Date(N.timestamp).toLocaleString():"";return`#${N.id} (${N.role||""}) ${D}`}).join(" / ");L+=`<d\
iv class="text-[10px] text-gray-400 mt-1">\u4F8B: ${E}</div>`}me&&(me.innerHTML=L)}catch{me&&(me.textContent=
"\u5931\u6557\u3057\u307E\u3057\u305F")}},"runEncScan"),He=get("enc-scan-all");He&&(He.onclick=()=>Ne(
null));const ft=get("enc-scan-thread");ft&&(ft.onclick=()=>currentThreadId?Ne(currentThreadId):showToast(
"\u30B9\u30EC\u30C3\u30C9\u304C\u3042\u308A\u307E\u305B\u3093","error",!0));const et=get("admin-enc-\
list");let mt=null,nt=!1;const Ae=r(u=>!u||!u.length?null:u.some(m=>!!m.is_encrypted),"computeThread\
EncryptedFromMessages"),$e=r(()=>{mt=Ae(allMessages)},"refreshCurrentThreadEncStateFromMessages"),qe=r(
async(u,m,{confirmPrompt:h=!0,reloadCurrent:v=!0}={})=>{if(!u)return showToast("\u30C1\u30E3\u30C3\u30C8\u304C\u3042\u308A\u307E\u305B\u3093",
"error",!0),!1;const _=m?"\u518D\u6697\u53F7\u5316":"\u5FA9\u53F7\u5316";if(h&&!confirm(`\u3053\u306E\u30C1\u30E3\u30C3\u30C8\u3092${_}\
\u3057\u307E\u3059\u304B\uFF1F`))return!1;nt=!0;try{const M=await apiFetch(`/api/admin/threads/${encodeURIComponent(
u)}/encryption`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({enable:m})}),
A=await M.json().catch(()=>({}));return M.ok?(showToast(`${_}\u3057\u307E\u3057\u305F\uFF08${A.changed||
0}\u4EF6\u3092\u5909\u63DB\uFF09`,"success"),mt=!!m,v&&currentThreadId&&String(currentThreadId)===String(
u)&&await loadMessages(currentThreadId,{preserveDraft:!0,silent:!0,skipHistory:!0}),et&&await yt(),!0):
(showToast(A.error||`${_}\u306B\u5931\u6557\u3057\u307E\u3057\u305F`,"error",!0),!1)}catch{return showToast(
`${_}\u306B\u5931\u6557\u3057\u307E\u3057\u305F`,"error",!0),!1}finally{nt=!1}},"setAdminThreadEncry\
ption"),lt=r(u=>{if(!et)return;const m=u.threads||[];if(!m.length){et.innerHTML='<div class="text-[1\
1px] text-gray-400">\u30C1\u30E3\u30C3\u30C8\u304C\u3042\u308A\u307E\u305B\u3093\u3002</div>';return}
et.innerHTML=m.map(h=>{const v=h.encrypted_count>0?"enc":"plain",_=v==="enc"?"\u5FA9\u53F7\u5316":"\u518D\
\u6697\u53F7\u5316",M=v==="enc"?"bg-amber-600 hover:bg-amber-500":"bg-cyan-700 hover:bg-cyan-600",A=h.
updated_at?new Date(h.updated_at).toLocaleString():"",L=escapeHtml(String(h.thread_id)),E=currentThreadId&&
String(currentThreadId)===String(h.thread_id);return`<div class="flex items-center gap-2 bg-gray-800\
/60 border border-gray-700 rounded p-2">
                        <div class="flex-1 min-w-0">
                            <div class="font-bold text-gray-200 truncate" title="${escapeHtml(h.title||
"")}">${escapeHtml(h.title||"(\u7121\u984C)")}${E?' <span class="text-[10px] text-cyan-300 font-norm\
al">\uFF08\u8868\u793A\u4E2D\uFF09</span>':""}</div>
                            <div class="text-[10px] text-gray-500">${A} / \u30E1\u30C3\u30BB\u30FC\u30B8: ${h.
message_count} / \u6697\u53F7\u5316: ${h.encrypted_count}</div>
                        </div>
                        <button type="button" class="admin-enc-open bg-gray-700 hover:bg-gray-600 te\
xt-white px-2 py-1 rounded shrink-0" data-id="${L}" title="\u3053\u306E\u30C1\u30E3\u30C3\u30C8\u3092\u958B\u304F"><i class="fas fa-external-link\
-alt mr-1"></i>\u958B\u304F</button>
                        <button type="button" class="admin-enc-toggle ${M} text-white px-2 py-1 roun\
ded shrink-0" data-id="${L}" data-enable="${v==="enc"?"0":"1"}" data-progress-expected-slow="true">${_}\
</button>
                    </div>`}).join("")},"renderAdminEncThreads"),yt=r(async()=>{if(et){et.innerHTML=
'<div class="text-[11px] text-gray-400"><i class="fas fa-spinner fa-spin mr-1"></i>\u8AAD\u307F\u8FBC\u307F\u4E2D...</div>';
try{const u=await apiFetch("/api/admin/threads",{cache:"no-store"}),m=await u.json().catch(()=>({}));
if(!u.ok){et.innerHTML=`<div class="text-[11px] text-red-400">${escapeHtml(m.error||"\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F")}\
</div>`;return}if(lt(m),currentThreadId&&Array.isArray(m.threads)){const h=m.threads.find(v=>String(
v.thread_id)===String(currentThreadId));h&&(mt=!!h.encrypted)}}catch{et.innerHTML='<div class="text-\
[11px] text-red-400">\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F</div>'}}},"l\
oadAdminEncThreads");get("admin-enc-load")&&(get("admin-enc-load").onclick=()=>yt()),window.__loadAdminEncThreads=
yt,window.__refreshAdminThreadEncState=$e,window.__setAdminThreadEncryption=qe;const St=get("encrypt\
ion-status-admin-toggle");St&&St.addEventListener("click",u=>{u.preventDefault(),typeof toggleThreadEncryptionFromModal==
"function"&&toggleThreadEncryptionFromModal()}),et&&(et.onclick=async u=>{const m=u.target.closest("\
.admin-enc-open");if(m){u.preventDefault();const L=m.getAttribute("data-id");if(!L)return;typeof at==
"function"?at():typeof hideModal=="function"&&hideModal("settings-modal");try{await loadMessages(L)}catch{
showToast("\u30C1\u30E3\u30C3\u30C8\u3092\u958B\u3051\u307E\u305B\u3093\u3067\u3057\u305F","error",!0)}
return}const h=u.target.closest(".admin-enc-toggle");if(!h||nt)return;const v=h.getAttribute("data-i\
d"),_=h.getAttribute("data-enable")==="1";if(!confirm(`\u3053\u306E\u30C1\u30E3\u30C3\u30C8\u3092${_?
"\u518D\u6697\u53F7\u5316":"\u5FA9\u53F7\u5316"}\u3057\u307E\u3059\u304B\uFF1F`))return;h.disabled=!0;
const A=h.textContent;h.textContent="\u51E6\u7406\u4E2D...";try{await qe(v,_,{confirmPrompt:!1,reloadCurrent:!0})}finally{
h.disabled=!1,h.textContent=A,await yt()}}),get("file-input").onchange=u=>{const m=Array.from(u.target.
files||[]);u.target.value="",m.length&&handleFiles(m)},get("photo-input")&&(get("photo-input").onchange=
u=>{const m=Array.from(u.target.files||[]);u.target.value="",m.length&&handleFiles(m)});const Rt=r(u=>{
const m=get("ban-appeal-list");if(m){if(!u||!u.length){m.innerHTML='<div class="text-[11px] text-gra\
y-500">\u73FE\u5728\u3001\u7533\u3057\u7ACB\u3066\u306F\u3042\u308A\u307E\u305B\u3093\u3002</div>';return}
m.innerHTML=u.map(h=>{const v=h.status||"new",_=h.admin_read_at?'<span class="text-[10px] text-gray-\
500 ml-2">\u65E2\u8AAD</span>':'<span class="text-[10px] text-yellow-300 ml-2">\u672A\u8AAD</span>',
M=h.created_at?new Date(h.created_at).toLocaleString():"",A=h.replied_at?new Date(h.replied_at).toLocaleString():
"",L=h.admin_reply||"";return`
                        <div class="border border-gray-700/70 rounded p-2 bg-gray-900/60" data-appea\
l-id="${h.id}">
                            <div class="flex items-center justify-between">
                                <div class="text-xs text-blue-200 font-bold">${escapeHtml(h.username||
"")}${_}</div>
                                <div class="text-[10px] text-gray-500">${escapeHtml(M)}</div>
                            </div>
                            <div class="text-[11px] text-gray-400 mt-1">Status: ${escapeHtml(v)}</di\
v>
                            <div class="text-xs text-gray-200 mt-2 whitespace-pre-wrap">${escapeHtml(
h.message||"")}</div>
                            <div class="text-[10px] text-gray-500 mt-2">BAN\u7406\u7531: ${escapeHtml(
h.ban_reason||"N/A")}</div>
                            ${h.evidence?`<details class="mt-2"><summary class="text-[10px] text-cya\
n-300 cursor-pointer">\u4E0D\u5BE9\u306A\u5C65\u6B74\uFF08\u8A18\u9332\uFF09\u3092\u8868\u793A</summary><pre class="mt-1 text-[10px] text-gray-300 whitespace-pr\
e-wrap bg-gray-950/70 border border-gray-700 rounded p-2 max-h-60 overflow-auto">${escapeHtml(h.evidence)}\
</pre></details>`:""}
                            <div class="mt-3">
                                <label class="text-[10px] text-gray-400">\u7BA1\u7406\u8005\u8FD4\u4FE1</label>
                                <textarea class="ban-appeal-reply w-full mt-1 bg-gray-800 border bor\
der-gray-700 rounded px-2 py-1 text-[11px] text-gray-100" rows="3" placeholder="\u8FD4\u4FE1\u5185\u5BB9">${escapeHtml(
L)}</textarea>
                                ${L?`<div class="text-[10px] text-gray-500 mt-1">\u8FD4\u4FE1\u65E5\u6642: ${escapeHtml(
A)}</div>`:""}
                            </div>
                            <div class="mt-2 flex flex-wrap gap-2">
                                <button class="ban-appeal-mark text-[10px] px-2 py-1 bg-gray-700 hov\
er:bg-gray-600 rounded" data-id="${h.id}">\u65E2\u8AAD</button>
                                <button class="ban-appeal-status text-[10px] px-2 py-1 bg-blue-700 h\
over:bg-blue-600 rounded" data-id="${h.id}" data-status="in_review">\u5BFE\u5FDC\u4E2D</button>
                                <button class="ban-appeal-status text-[10px] px-2 py-1 bg-green-700 \
hover:bg-green-600 rounded" data-id="${h.id}" data-status="resolved">\u5B8C\u4E86</button>
                                <button class="ban-appeal-status text-[10px] px-2 py-1 bg-red-700 ho\
ver:bg-red-600 rounded" data-id="${h.id}" data-status="rejected">\u5374\u4E0B</button>
                                <button class="ban-appeal-reply-send text-[10px] px-2 py-1 bg-sky-70\
0 hover:bg-sky-600 rounded" data-id="${h.id}">\u8FD4\u4FE1\u9001\u4FE1</button>
                                <button class="ban-appeal-block text-[10px] px-2 py-1 bg-rose-700 ho\
ver:bg-rose-600 rounded" data-id="${h.id}">\u7533\u3057\u7ACB\u3066\u30D6\u30ED\u30C3\u30AF</button>
                            </div>
                        </div>
                    `}).join("")}},"renderBanAppeals"),Ct=r(async(u=!1)=>{if(!isAdminUser)return;const m=get(
"ban-appeal-count");if(m)try{const h=await apiFetch("/api/ban/appeals/summary",{cache:"no-store"});if(!h.
ok)return;const _=(await h.json()).unread_count||0;m.textContent=String(_),u&&_>0&&showToast(`BAN\u7570\u8B70\u7533\
\u3057\u7ACB\u3066\u304C${_}\u4EF6\u3042\u308A\u307E\u3059\u3002`,"success")}catch{}},"refreshBanApp\
ealSummary"),Ht=r(async()=>{if(!isAdminUser)return;const u=get("ban-appeal-list");if(u){u.innerHTML=
'<div class="text-[11px] text-gray-500">\u8AAD\u307F\u8FBC\u307F\u4E2D...</div>';try{const m=await apiFetch(
"/api/ban/appeals?limit=80",{cache:"no-store"});if(!m.ok)return;const h=await m.json();Rt(h.items||[]),
await Ct(!1)}catch{}}},"loadBanAppeals"),Gn=r(async(u=null)=>{if(!isAdminUser)return;const m=u?{ids:u}:
{all:!0};try{(await apiFetch("/api/ban/appeals/mark_read",{method:"POST",headers:{"Content-Type":"ap\
plication/json"},body:JSON.stringify(m)})).ok&&await Ht()}catch{}},"markBanAppealsRead"),We=r(async u=>{
if(isAdminUser)try{(await apiFetch("/api/ban/appeals/update",{method:"POST",headers:{"Content-Type":"\
application/json"},body:JSON.stringify(u)})).ok&&await Ht()}catch{}},"updateBanAppealStatus"),ze=r(()=>{
const u=get("tab-general");if(!u||get("temp-chat-settings-card"))return;const m=document.createElement(
"div");m.id="temp-chat-settings-card",m.className="settings-card",m.innerHTML=`
                    <h3 class="settings-card-title">\u4E00\u6642\u30C1\u30E3\u30C3\u30C8</h3>
                    <div class="space-y-3 text-xs text-gray-300">
                        <label class="text-xs text-gray-500 block">\u5207\u65AD\u30BF\u30A4\u30E0\u30A2\u30A6\u30C8\uFF08\u79D2\uFF09</label>
                        <input id="set-temp-chat-timeout-seconds" type="number" min="${TEMP_CHAT_TIMEOUT_MIN_SECONDS}\
" max="${TEMP_CHAT_TIMEOUT_MAX_SECONDS}" step="1" class="w-28 bg-gray-800 border border-gray-600 rou\
nded px-2 py-1 text-xs text-white">
                        <div class="text-[10px] text-gray-500">\u4E00\u6642\u30C1\u30E3\u30C3\u30C8\u3067\u30DA\u30FC\u30B8\u306E\u8868\u793A/\u63A5\u7D9A\u304C\u9014\u5207\u308C\u305F\u72B6\u614B\u304C\u3053\u306E\u79D2\u6570\u3092\u8D85\u3048\u308B\u3068\u3001\u81EA\u52D5\u524A\
\u9664\u3055\u308C\u307E\u3059\u3002</div>
                    </div>
                `,u.appendChild(m)},"ensureTemporaryChatSettingsCard"),vt=r(()=>{const u=get("set-st\
t-model");if(!u||get("set-llm-transcribe-prompt"))return;const m=u.closest(".space-y-2");if(!m)return;
const h=document.createElement("div");h.className="pt-2 border-t border-gray-700/60",h.innerHTML=`
                    <label class="text-xs text-gray-500 block">LLM\u6587\u5B57\u8D77\u3053\u3057\u30D7\u30ED\u30F3\u30D7\u30C8\uFF08LLM\u65B9\u5F0F\uFF09</label>
                    <textarea id="set-llm-transcribe-prompt" class="w-full h-24 bg-gray-800 border b\
order-gray-600 rounded px-2 py-2 text-xs text-white mt-1" placeholder=""></textarea>
                    <div class="flex items-center gap-2 mt-2">
                        <button type="button" id="reset-llm-transcribe-prompt" class="bg-gray-700 ho\
ver:bg-gray-600 text-white px-2 py-1 rounded text-[10px] font-bold btn-hover">\u65E2\u5B9A\u306B\u623B\u3059</button>
                        <div class="text-[10px] text-gray-500">LLM\u65B9\u5F0F\u306E\u30DE\u30A4\u30AF\u6587\u5B57\u8D77\u3053\u3057\u6642\u306E\u307F\u4F7F\u7528\u3002\u7A7A\u6B04\u3067\u4FDD\u5B58\u3059\u308B\u3068\u65E2\u5B9A\u6587\u9762\u3092\u4F7F\u3044\u307E\u3059\
\uFF08\u7121\u97F3\u6642\u306E\u5B89\u5168\u30AC\u30FC\u30C9\u306F\u5225\u9014\u81EA\u52D5\u4ED8\u4E0E\uFF09\u3002</div>
                    </div>
                `,m.appendChild(h);const v=get("reset-llm-transcribe-prompt");v&&(v.onclick=()=>{const _=get(
"set-llm-transcribe-prompt");_&&(_.value=""),showToast("LLM\u6587\u5B57\u8D77\u3053\u3057\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u65E2\u5B9A\u5024\u306B\u623B\u3057\u307E\u3057\u305F\uFF08\u4FDD\u5B58\u3057\u3066\u304F\u3060\u3055\u3044\uFF09",
"success")})},"ensureLlmTranscribePromptSettingsUi"),jt=[{key:"python",label:"Python \u5B9F\u884C\u6848\u5185"},
{key:"deepseek_python",label:"DeepSeek Python\uFF08\u30C4\u30FC\u30EB\u5B9F\u884C\uFF09"},{key:"gemi\
ni_code_execution",label:"Gemini \u30B3\u30FC\u30C9\u5B9F\u884C\uFF08\u30B5\u30F3\u30C9\u30DC\u30C3\u30AF\u30B9\u306E\u5B9F\u884C\u6642\u9593\u5236\u9650\uFF09"},
{key:"python_file_creation",label:"Python + \u30D5\u30A1\u30A4\u30EB\u4F5C\u6210\uFF08Gemini \u30B3\u30FC\u30C9\u5B9F\u884C\u6642\uFF09"},
{key:"gemini_local_python",label:"Gemini \u97F3\u58F0/\u52D5\u753B/PDF/DOCX + Python\uFF08\u30ED\u30FC\u30AB\u30EB\u5B9F\u884C\uFF09"},
{key:"grok_search",label:"Search\u88DC\u52A9\uFF08Grok\uFF09"},{key:"openai_search",label:"Search\u88DC\u52A9\uFF08\
OpenAI/xAI Responses\uFF09"},{key:"marker",label:"Marker\u7DE8\u96C6\u6642"},{key:"attachment_names",
label:"\u6DFB\u4ED8\u30D5\u30A1\u30A4\u30EB\u540D\uFF08LLM\u5165\u529B\u6642\uFF09",hint:"\u5229\u7528\u53EF\u80FD\u5909\u6570: {{\
attachment_names}} / {{attachment_count}}"},{key:"quote_source",label:"\u5F15\u7528\u5143\uFF08\u5F15\u7528\u3057\u3066\u9001\u4FE1\u6642\uFF09",
hint:"\u5229\u7528\u53EF\u80FD\u5909\u6570: {{quote_source}}\uFF08\u5F15\u7528\u5143\u306E\u767A\u8A00\u8005\u3068\u4F1A\u8A71\u5185\u306E\u756A\u53F7\u304C\u5165\u308A\u307E\u3059\uFF09"},
{key:"mathjax",label:"MathJax\uFF08LaTeX\u6570\u5F0F\uFF09"},{key:"image_analysis",label:"\u753B\u50CF\u89E3\u6790\uFF08Visio\
n Model\u6307\u793A\u6587\uFF09"},{key:"mcp",label:"MCP\uFF08\u5916\u90E8\u30C4\u30FC\u30EB\u63A5\u7D9A\uFF09",
hint:"\u5229\u7528\u53EF\u80FD\u5909\u6570: {{mcp_tools}}\uFF08\u63A5\u7D9A\u4E2D\u306EMCP\u30C4\u30FC\u30EB\u4E00\u89A7\u304C\u5165\u308A\u307E\u3059\uFF09",
barLocked:!0,barLabel:"MCP"},{key:"skills",label:"Skills\uFF08\u4FDD\u5B58\u3057\u305F\u6307\u793A\u306E\u5229\u7528\uFF09",
hint:"\u5229\u7528\u53EF\u80FD\u5909\u6570: {{skills}} / {{skill_count}}",barLocked:!0,barLabel:"Ski\
lls"},{key:"project_files",label:"\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8\u5171\u6709\u30D5\u30A1\u30A4\u30EB\uFF08\u53C2\u7167\u6848\u5185\uFF09",
hint:"\u5229\u7528\u53EF\u80FD\u5909\u6570: {{project_name}} / {{project_files}} / {{project_file_count}}"}];
window.buildAutoSystemPromptRows=(u,m=!1)=>{const h=m?"w-full h-14 bg-gray-950 border border-gray-70\
0 rounded p-2 text-[11px] text-gray-200":"w-full h-20 bg-gray-950 border border-gray-700 rounded p-2\
 text-xs text-gray-200";return jt.map(v=>{const _=v.barLocked===!0,M=v.barLabel||"MCP",A=_?`<div cla\
ss="text-[10px] text-cyan-300/70 mt-1">\u3053\u306E\u9805\u76EE\u306E\u30AA\u30F3\u30FB\u30AA\u30D5\u306F\u30D7\u30ED\u30F3\u30D7\u30C8\u30D0\u30FC\u306E${M}\
\u30B9\u30A4\u30C3\u30C1\u306B\u9023\u52D5\u3057\u307E\u3059\uFF08\u30AA\u30D5\u6642\u306F\u6848\u5185\u6587\u306E\u6CE8\u5165\u3068\u30C4\u30FC\u30EB\u4ED8\u4E0E\u81EA\u4F53\u304C\u7121\u52B9\uFF09\u3002\u6587\u9762\u306F\u7DE8\u96C6\u3067\u304D\u307E\u3059\u3002</div>`:
"",L=_?`<input type="checkbox" id="${u}-auto-sys-${v.key}-enabled" class="accent-yellow-500 w-3 h-3"\
 disabled>`:`<input type="checkbox" id="${u}-auto-sys-${v.key}-enabled" class="accent-yellow-500 w-3\
 h-3">`;return`
                    <div class="rounded border border-gray-700 p-2 bg-gray-950/40">
                        <div class="flex items-center justify-between mb-1">
                            <div class="text-[11px] text-gray-300">${v.label}</div>
                            <label class="flex items-center gap-1 text-[10px] text-gray-500" ${_?`ti\
tle="\u30D7\u30ED\u30F3\u30D7\u30C8\u30D0\u30FC\u306E${M}\u30B9\u30A4\u30C3\u30C1\u306B\u9023\u52D5\u3057\u307E\u3059"`:
""}>
                                ${L}
                                <span>\u9069\u7528</span>
                            </label>
                        </div>
                        <textarea id="${u}-auto-sys-${v.key}-text" class="${h}" placeholder="\u81EA\u52D5\u6CE8\u5165\u6587\u8A00"\
></textarea>
                        ${v.hint?`<div class="text-[10px] text-gray-500 mt-1">${v.hint}</div>`:""}
                        ${A}
                    </div>
                `}).join("")},window.applyAutoSystemPromptConfigToForm=(u,m={})=>{jt.forEach(h=>{const v=m&&
typeof m=="object"?m[h.key]||{}:{},_=get(`${u}-auto-sys-${h.key}-enabled`),M=get(`${u}-auto-sys-${h.
key}-text`);_&&(h.barLocked===!0?_.disabled=!0:_.checked=v.enabled!==!1),M&&(M.value=v.text||"",M.placeholder=
v.default_text||"\u81EA\u52D5\u6CE8\u5165\u6587\u8A00")}),typeof syncMcpAutoSysRows=="function"&&syncMcpAutoSysRows()};
const vn=r((u,m=null)=>{if(m){const h=get(m);h&&(h.checked=!0)}jt.forEach(h=>{const v=get(`${u}-auto\
-sys-${h.key}-enabled`),_=get(`${u}-auto-sys-${h.key}-text`);if(v&&(h.barLocked!==!0?v.checked=!0:v.
disabled=!0),_){const M=_.placeholder||"";_.value=M}}),typeof syncMcpAutoSysRows=="function"&&syncMcpAutoSysRows()},
"resetAutoSystemPromptConfigToCodeDefaults"),Kt=r(u=>{const m={};return jt.forEach(h=>{const v=get(`${u}\
-auto-sys-${h.key}-enabled`),_=get(`${u}-auto-sys-${h.key}-text`);m[h.key]={enabled:h.barLocked===!0?
!0:v?v.checked:!0,text:_?_.value:""}}),m},"collectAutoSystemPromptConfigFromForm");window.collectAutoSystemPromptConfigFromForm=
Kt,window.ensureAutoSystemPromptSettingsCard=()=>{const u=get("set-global-sys-prompt-enabled"),m=u?u.
closest(".space-y-4"):null;if(!m||get("auto-sys-prompt-settings"))return;const h=document.createElement(
"div");h.id="auto-sys-prompt-settings",h.className="border-t border-gray-700 pt-3",h.innerHTML=`
                    <div class="flex items-center justify-between mb-2">
                        <label class="text-xs text-gray-500 block">\u81EA\u52D5\u6CE8\u5165\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\uFF08\u30E6\u30FC\u30B6\u30FC\u5358\u4F4D\uFF09</label>
                        <div class="flex items-center gap-2">
                            <button type="button" id="reset-set-auto-sys-prompt-defaults" class="bg-\
gray-700 hover:bg-gray-600 text-white px-2 py-1 rounded text-[10px] font-bold btn-hover">\u65E2\u5B9A\u306B\u623B\u3059</butt\
on>
                            <label class="flex items-center gap-1 text-[10px] text-gray-400">
                                <input type="checkbox" id="set-apply-auto-sys-prompt-notices" class=\
"accent-yellow-500 w-3 h-3">
                                <span>\u5168\u4F53\u9069\u7528</span>
                            </label>
                        </div>
                    </div>
                    <div id="set-auto-sys-prompt-items" class="space-y-2">${window.buildAutoSystemPromptRows(
"set",!1)}</div>
                    <div class="text-[10px] text-gray-500 mt-2">\u5404\u6587\u9762\u306F\u30E6\u30FC\u30B6\u30FC\u5358\u4F4D\u3067\u7DE8\u96C6\u3055\u308C\u307E\u3059\u3002\u7A7A\u6B04\u3067\u4FDD\u5B58\u3059\u308B\u3068\u65E2\u5B9A\u6587\u9762\u306B\u623B\u308A\u307E\u3059\u3002\
</div>
                `,m.appendChild(h)},window.ensureThreadAutoSystemPromptCard=()=>{const u=get("thread\
-global-sys-prompt"),m=u?u.closest(".space-y-3"):null;if(!m||get("thread-auto-sys-prompt-settings"))
return;const h=document.createElement("div");h.id="thread-auto-sys-prompt-settings",h.className="bor\
der-t border-gray-700 pt-3",h.innerHTML=`
                    <div class="flex items-center justify-between mb-2">
                        <div class="text-xs text-gray-400">\u81EA\u52D5\u6CE8\u5165\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\uFF08\u30E6\u30FC\u30B6\u30FC\u5358\u4F4D\uFF09</div>
                        <div class="flex items-center gap-2">
                            <button type="button" id="reset-thread-auto-sys-prompt-defaults" class="\
bg-gray-700 hover:bg-gray-600 text-white px-2 py-1 rounded text-[10px] font-bold btn-hover">\u65E2\u5B9A\u306B\u623B\u3059</b\
utton>
                            <label class="flex items-center gap-1 text-[10px] text-gray-500">
                                <input type="checkbox" id="thread-apply-auto-sys-prompt-notices" cla\
ss="accent-yellow-500 w-3 h-3">
                                <span>\u5168\u4F53\u9069\u7528</span>
                            </label>
                        </div>
                    </div>
                    <div id="thread-auto-sys-prompt-items" class="space-y-2">${window.buildAutoSystemPromptRows(
"thread",!0)}</div>
                `,m.appendChild(h)},ze(),vt(),V();const Me=r(()=>{const u=get("set-default-model");if(!u)
return;const m=u.value;u.innerHTML="",MODELS.forEach(v=>{const _=document.createElement("optgroup");
_.label=v.category,(v.items||[]).forEach(M=>{const A=document.createElement("option");A.value=M.id,A.
textContent=M.name,_.appendChild(A)}),u.appendChild(_)});const h=userSettingsSnapshot&&userSettingsSnapshot.
default_model||m||"gemini-3.6-flash";h&&Array.from(u.options).some(v=>v.value===h)&&(u.value=h),syncSettingsModelPickerLabels()},
"populateDefaultModelOptions"),Re=r(()=>{const u=get("set-default-vision-model");if(!u)return;const m=u.
value;u.innerHTML="",MODELS.forEach(v=>{const _=(v.items||[]).filter(A=>{const L=(A.id||"").toLowerCase();
return L.startsWith("gemini-")||L.startsWith("gpt-4o")||L.startsWith("claude-")||L.startsWith("grok-\
3")||["glm-5.3-flash","glm-5.3-flashx","glm-4.6v","glm-4.6v-flashx","glm-4.6v-flash","glm-4.5v"].includes(
L)});if(_.length===0)return;const M=document.createElement("optgroup");M.label=v.category,_.forEach(
A=>{const L=document.createElement("option");L.value=A.id,L.textContent=A.name+" \u2605",M.appendChild(
L)}),u.appendChild(M)});const h=userSettingsSnapshot&&userSettingsSnapshot.default_vision_model||m||
"gemini-3-flash-preview";h&&Array.from(u.options).some(v=>v.value===h)&&(u.value=h),syncSettingsModelPickerLabels()},
"populateDefaultVisionModelOptions"),rt=r(u=>{if(!u)return;cacheUserSettings(u);const m=get("app-glo\
bal-sys-prompt-preview");m&&(m.value=u.global_system_prompt_effective||"");const h=get("app-global-s\
ys-prompt-preview-status");h&&(u.global_system_prompt_enabled===!1?h.textContent="\u73FE\u5728\u306F\u7121\u52B9\u5316\u3055\u308C\u3066\u3044\u307E\u3059\u3002":
u.global_system_prompt_uses_time_fallback?h.textContent="\u7BA1\u7406\u8005\u8A2D\u5B9A\u304C\u7A7A\u6B04\u306E\u305F\u3081\u3001\u6642\u523B\u306E\u65E2\u5B9A\u30D7\u30ED\u30F3\u30D7\u30C8\u304C\u9069\u7528\u3055\u308C\u3066\u3044\u307E\u3059\u3002":
h.textContent="\u7BA1\u7406\u8005\u304C\u8A2D\u5B9A\u3057\u305F\u5168\u4F53\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\u304C\u9069\u7528\u3055\u308C\u3066\u3044\u307E\u3059\u3002"),
get("sys-prompt-text")&&(get("sys-prompt-text").value=u.system_prompt||""),get("set-global-sys-promp\
t-enabled")&&(get("set-global-sys-prompt-enabled").checked=u.system_prompt_enabled!==!1),window.ensureAutoSystemPromptSettingsCard(),
get("set-apply-global-sys-prompt")&&(get("set-apply-global-sys-prompt").checked=u.apply_global_system_prompt!==
!1),get("set-apply-auto-sys-prompt-notices")&&(get("set-apply-auto-sys-prompt-notices").checked=u.apply_auto_system_prompt_notices!==
!1),window.applyAutoSystemPromptConfigToForm("set",u.auto_system_prompt_notices_config||{}),get("set\
-latency-metrics")&&(get("set-latency-metrics").checked=u.enable_latency_metrics===!0),get("set-clie\
nt-debug-log")&&syncClientDebugLogToggle(u.enable_client_debug_log===!0,"settings modal sync"),get("\
set-header-feedback-button")&&(get("set-header-feedback-button").checked=u.show_header_feedback_button===
!0),syncHeaderFeedbackButtonVisibility(u.show_header_feedback_button===!0),get("set-openai")&&(get("\
set-openai").value=u.openai_key||""),get("set-gemini")&&(get("set-gemini").value=u.gemini_key||""),get(
"set-gemini-free")&&(get("set-gemini-free").value=u.gemini_free_key||""),get("set-deepseek")&&(get("\
set-deepseek").value=u.deepseek_key||""),get("set-zai")&&(get("set-zai").value=u.zai_key||""),get("s\
et-kimi")&&(get("set-kimi").value=u.kimi_key||""),get("set-mistral")&&(get("set-mistral").value=u.mistral_key||
""),get("set-ideogram")&&(get("set-ideogram").value=u.ideogram_key||""),get("set-sarashina")&&(get("\
set-sarashina").value=u.sarashina_key||""),get("set-anthropic")&&(get("set-anthropic").value=u.anthropic_key||
""),get("set-gemini-backend")&&(get("set-gemini-backend").value=normalizeGeminiBackend(u.gemini_backend||
"gemini_api")),get("set-gemini-vertex-project")&&(get("set-gemini-vertex-project").value=u.gemini_vertex_project||
""),get("set-gemini-vertex-location")&&(get("set-gemini-vertex-location").value=u.gemini_vertex_location||
"global"),ensureGeminiVertexCredentialsField(),get("set-gemini-vertex-credentials-json")&&(get("set-\
gemini-vertex-credentials-json").value=u.gemini_vertex_credentials_json||""),syncGeminiBackendUi(),typeof window.
toggleOptions=="function"&&window.toggleOptions(),get("set-admin-api-key-mode")&&(get("set-admin-api\
-key-mode").value=normalizeAdminApiKeyMode(u.admin_api_key_mode||"env_fallback")),syncAdminApiKeyModeUi(),
get("set-xai")&&(get("set-xai").value=u.xai_key||""),get("set-google-key")&&(get("set-google-key").value=
u.google_key||""),get("set-google-project")&&(get("set-google-project").value=u.google_project||""),
modelApiKeyMap=normalizeModelApiKeyMap(u.model_api_keys||{}),syncModelApiKeyModelOptions(),renderModelApiKeyList(),
setModelApiKeyPanelOpen(!1),get("set-mic-transcribe-mode")&&(get("set-mic-transcribe-mode").value=u.
mic_transcribe_mode||"stt_api"),get("set-stt-model")&&(get("set-stt-model").value=u.stt_model||"gpt-\
4o-mini-transcribe"),get("set-llm-transcribe-prompt")&&(get("set-llm-transcribe-prompt").value=u.llm_transcribe_prompt||
"",get("set-llm-transcribe-prompt").placeholder=u.llm_transcribe_prompt_default||""),syncRichPastePromptPreferencesUi(
u),updateGoogleLinkUI(u),updateMinashinLinkUI(u),get("set-enter-to-send")&&(get("set-enter-to-send").
checked=!!u.enter_to_send),typeof window.applyMathStepsSettings=="function"&&window.applyMathStepsSettings(
u),get("set-math-steps-enabled")&&(get("set-math-steps-enabled").checked=u.math_steps_enabled===!0),
get("set-default-math-steps")&&(get("set-default-math-steps").checked=u.default_math_steps===!0),writePromptBarModeToForm(
!!u.compact_prompt_mode,!!u.minimal_prompt_mode),get("set-use-sw-cache")&&(get("set-use-sw-cache").checked=
!!u.use_sw_cache),get("set-clear-cache-on-version-update")&&(get("set-clear-cache-on-version-update").
checked=!!u.clear_cache_on_version_update),get("set-liquid-glass")&&(get("set-liquid-glass").checked=
!!u.liquid_glass_enabled),get("set-light-mode")&&(get("set-light-mode").checked=!!u.light_mode_enabled),
get("set-auto-search-links")&&(get("set-auto-search-links").checked=u.auto_search_on_links!==!1),get(
"set-use-last-settings")&&(get("set-use-last-settings").checked=!!u.use_last_chat_settings),get("set\
-branch-include-project")&&(get("set-branch-include-project").checked=!!u.branch_include_project),get(
"set-default-model")&&(get("set-default-model").value=u.default_model||"gemini-3.6-flash"),get("set-\
default-vision-model")&&(get("set-default-vision-model").value=u.default_vision_model||"gemini-3-fla\
sh-preview"),syncSettingsModelPickerLabels(),applyTemporaryChatTimeoutSeconds(u.temp_chat_timeout_seconds),
get("set-default-search")&&(get("set-default-search").checked=!!u.default_enable_search),get("set-de\
fault-gemini-free-tier")&&(get("set-default-gemini-free-tier").checked=!!u.default_gemini_free_tier),
get("set-default-gemini-flex")&&(get("set-default-gemini-flex").checked=!!u.default_gemini_flex),get(
"set-default-url-context")&&(get("set-default-url-context").checked=!!u.default_enable_url_context),
get("set-default-maps")&&(get("set-default-maps").checked=!!u.default_enable_maps),get("set-default-\
python")&&(get("set-default-python").checked=!!u.default_enable_python),get("set-default-file-creati\
on")&&(get("set-default-file-creation").checked=!!u.default_enable_file_creation),get("set-default-t\
hinking")&&(get("set-default-thinking").checked=!!u.default_enable_thinking),get("set-default-sys-pr\
ompt")&&(get("set-default-sys-prompt").checked=!!u.default_enable_system_prompt),get("set-default-mc\
p")&&(get("set-default-mcp").checked=u.default_enable_mcp!==!1),get("set-default-thinking-level")&&(get(
"set-default-thinking-level").value=u.default_thinking_level||"high"),get("set-default-thinking-budg\
et")&&(get("set-default-thinking-budget").value=u.default_thinking_budget||4096),get("set-default-re\
asoning-effort")&&(get("set-default-reasoning-effort").value=u.default_reasoning_effort||"medium"),get(
"set-default-safety")&&(get("set-default-safety").value=u.default_safety_setting||"default"),get("se\
t-e2ee").checked=u.enable_e2ee,get("set-bot-detect")&&(get("set-bot-detect").checked=u.bot_detection_enabled!==
!1),get("set-bot-detect-global")&&(get("set-bot-detect-global").checked=u.bot_detection_global_enabled!==
!1);const v=get("bot-status");v&&(u.is_bot_banned?(v.textContent=`BAN\u4E2D: ${u.bot_ban_reason||"Bo\
t detection"}`,v.classList.remove("hidden"),v.classList.add("text-red-400")):v.classList.add("hidden")),
u&&u.theme_color?(applyThemeColor(u.theme_color,!0),syncThemeInputs(u.theme_color)):syncThemeInputs(
localStorage.getItem(THEME_STORAGE_KEY)||INITIAL_THEME_COLOR||THEME_DEFAULT),snapshotSidebarHistory(
"settings-theme-synced"),syncGeminiLocalPyDialogSetting(),syncCompressionSettingsUi(),get("set-usern\
ame")&&(get("set-username").value=u.username);const _=get("2fa-badge"),M=get("disable-2fa-btn");u.is_2fa_enabled?
(_.innerText="ENABLED",_.classList.replace("bg-gray-700","bg-green-600"),_.classList.replace("text-g\
ray-400","text-white"),M.classList.remove("hidden")):(_.innerText="DISABLED",_.classList.replace("bg\
-green-600","bg-gray-700"),_.classList.replace("text-white","text-gray-400"),M.classList.add("hidden")),
get("set-skip-2fa-google")&&(get("set-skip-2fa-google").checked=!!u.skip_2fa_on_google_login),get("s\
et-default-2fa-method")&&(get("set-default-2fa-method").value=u.default_2fa_method||"totp");const A=get(
"set-passkey-only-login"),L=get("passkey-only-note"),E=Array.isArray(u.passkey_credentials)?u.passkey_credentials:
[];if(F(E),A){A.checked=!!u.passkey_only_login;const ce=E.length>0||!!u.has_webauthn;A.disabled=!ce,
ce||(A.checked=!1),L&&(ce?L.classList.add("hidden"):L.classList.remove("hidden"))}const N=get("mig-s\
tatus-box"),D=get("mig-progress-text"),Y=get("mig-progress-bar");if((u.migration_status||"idle")==="\
processing"){N.classList.remove("hidden");const ce=(u.migration_progress||"").split("/");if(ce.length===
2){const se=parseInt(ce[0]||"0",10),ge=parseInt(ce[1]||"0",10);D&&(D.innerText=`${se} / ${ge}`),Y&&ge>
0&&(Y.style.width=`${Math.min(100,Math.floor(se/ge*100))}%`)}}else N.classList.add("hidden"),Y&&(Y.style.
width="0%"),D&&(D.innerText="");settingsModalLoaded=!0,setSettingsSaveEnabled(!0)},"populateSettings\
FormFromData");let ct=null;window.openSettingsModal=async(u={})=>{var A;const m=!!(u&&u.feedbackOnly);
m&&!((A=get("settings-modal"))!=null&&A.classList.contains("is-feedback-only"))?ct=activeSettingsTab||
"general":m||(ct=null),settingsModalLoaded=!1,setSettingsSaveEnabled(!1),setSettingsModalFeedbackOnly(
m),m&&activateSettingsTabImmediate("feedback"),snapshotSidebarHistory("settings-open-before");const h=await ensureUserSettingsSnapshot();
h&&rt(h);const v=get("search-box"),_=v?v.value:"";clearTimeout(searchTimeout);const M=get("settings-\
search");if(M&&(M.value=""),filterSettings(),m&&activateSettingsTabImmediate("feedback"),Me(),Re(),showModal(
"settings-modal"),refreshSettingsTabsScroll(),requestAnimationFrame(()=>refreshSettingsTabsScroll()),
restoreThreadSearchValue(_,"restored-search-box-open"),revealPersistentSidebarLists(),snapshotSidebarHistory(
"settings-open-after"),[50,200,400,800].forEach(L=>{setTimeout(()=>{restoreThreadSearchValue(_,"rest\
ored-search-box-"+L+"ms"),snapshotSidebarHistory("settings-open-later-"+L+"ms")},L)}),syncAdaptiveBlurSettingsUi(),
loadStorageUsage(),loadSiteCacheUsage(),Te(),vt(),typeof window.__loadAdminEncThreads=="function")try{
window.__loadAdminEncThreads()}catch{}location.pathname!=="/settings"&&history.pushState({modal:"set\
tings",from:location.pathname},"","/settings"),Ct(!0),Ht(),h||(settingsModalLoaded=!1,setSettingsSaveEnabled(
!1),showToast("\u8A2D\u5B9A\u306E\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002\u9589\u3058\u3066\u518D\u5EA6\u958B\u3044\u3066\u304F\u3060\u3055\u3044",
"error",!0)),fn(),U(),P();try{loadMcpServers()}catch{}},window.openFeedbackOnlyModal=async()=>window.
openSettingsModal({feedbackOnly:!0});const at=r((u=!1)=>{if(settingsModelPickerTarget&&window.closeModelModal(
!0),snapshotSidebarHistory("settings-close-before"),hideModal("settings-modal"),revealPersistentSidebarLists(),
setSettingsModalFeedbackOnly(!1),ct){const m=ct;ct=null,activateSettingsTabImmediate(m)}snapshotSidebarHistory(
"settings-close-after"),setTimeout(()=>snapshotSidebarHistory("settings-close-later-300ms"),300),!u&&
location.pathname==="/settings"&&history.back()},"closeSettingsModal"),Xt=r(()=>{const u=get("set-th\
eme-color"),m=get("set-theme-color-text"),h=get("theme-reset-btn"),v=document.querySelectorAll("#the\
me-presets .theme-swatch"),_=r((M,A=!0)=>{const L=normalizeHex(M);L&&(applyThemeColor(L,A),syncThemeInputs(
L))},"applyFromValue");u&&u.addEventListener("input",()=>_(u.value,!0)),m&&(m.addEventListener("chan\
ge",()=>{const M=normalizeHex(m.value);if(!M){syncThemeInputs(localStorage.getItem(THEME_STORAGE_KEY)||
THEME_DEFAULT);return}_(M,!0)}),m.addEventListener("keydown",M=>{M.key==="Enter"&&(M.preventDefault(),
m.blur())})),h&&(h.onclick=()=>_(THEME_DEFAULT,!0)),v.forEach(M=>{M.addEventListener("click",()=>_(M.
getAttribute("data-color"),!0))})},"bindThemeControls"),nn=r(()=>{const u=get("reset-global-sys-prom\
pt");u&&(u.onclick=()=>{get("sys-prompt-text")&&(get("sys-prompt-text").value=""),get("set-global-sy\
s-prompt-enabled")&&(get("set-global-sys-prompt-enabled").checked=!1),showToast("\u30E6\u30FC\u30B6\u30FC\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u30EA\u30BB\u30C3\u30C8\u3057\
\u307E\u3057\u305F\uFF08\u4FDD\u5B58\u3057\u3066\u304F\u3060\u3055\u3044\uFF09","success")});const m=get(
"reset-thread-sys-prompt");m&&(m.onclick=()=>{get("thread-global-sys-prompt")&&(get("thread-global-s\
ys-prompt").value=""),get("thread-global-sys-prompt-enabled")&&(get("thread-global-sys-prompt-enable\
d").checked=!1),showToast("\u30E6\u30FC\u30B6\u30FC\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u30EA\u30BB\u30C3\u30C8\u3057\u307E\u3057\u305F\uFF08\u4FDD\u5B58\u3057\u3066\u304F\u3060\u3055\u3044\uFF09",
"success")});const h=get("reset-set-auto-sys-prompt-defaults");h&&(h.onclick=()=>{vn("set","set-appl\
y-auto-sys-prompt-notices"),showToast("\u81EA\u52D5\u6CE8\u5165\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u65E2\u5B9A\u5024\u306B\u623B\u3057\u307E\u3057\u305F\uFF08\u4FDD\u5B58\u3057\u3066\u304F\u3060\u3055\u3044\uFF09",
"success")});const v=get("reset-thread-auto-sys-prompt-defaults");v&&(v.onclick=()=>{vn("thread","th\
read-apply-auto-sys-prompt-notices"),showToast("\u81EA\u52D5\u6CE8\u5165\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u65E2\u5B9A\u5024\u306B\u623B\u3057\u307E\u3057\u305F\uFF08\u4FDD\u5B58\u3057\u3066\u304F\u3060\u3055\u3044\uFF09",
"success")})},"bindSystemPromptControls");get("settings-btn").onclick=()=>{openSettingsModal()},get(
"close-settings-btn").onclick=()=>at();const ri=get("settings-header-close");ri&&(ri.onclick=()=>at());
const dn=get("settings-search");dn&&(dn.addEventListener("input",filterSettings),dn.addEventListener(
"keydown",u=>{if(u.key==="Enter"){const m=get("tab-"+activeSettingsTab);if(!m)return;const h=m.querySelector(
":scope > .settings-match");h&&h.scrollIntoView({behavior:"smooth",block:"start"})}}));const li=get(
"settings-search-clear");li&&li.addEventListener("click",()=>{dn&&(dn.value="",filterSettings(),dn.focus())}),
Xt(),nn(),bindModelApiKeySettingsControls(),syncGeminiLocalPyDialogSetting(),syncCompressionSettingsUi();
const Wn=get("set-gemini-local-python-dialog");Wn&&(Wn.onchange=()=>setGeminiLocalPyDialogEnabled(Wn.
checked));const ci=get("set-gemini-backend");ci&&(ci.onchange=()=>{syncGeminiBackendUi(),typeof window.
toggleOptions=="function"&&window.toggleOptions()});const di=get("set-admin-api-key-mode");di&&(di.onchange=
()=>syncAdminApiKeyModeUi());const zn=get("set-temp-chat-timeout-seconds");zn&&(zn.onchange=()=>{applyTemporaryChatTimeoutSeconds(
zn.value)});const ui=get("slash-command-cancel-btn");ui&&(ui.onclick=()=>{hidePendingSlashCommandIndicator();
const u=get("prompt-input");u&&u.focus()}),syncGeminiBackendUi(),syncAdminApiKeyModeUi(),get("save-s\
ettings-btn").onclick=async()=>{var L;if(!settingsModalLoaded){showToast("\u8A2D\u5B9A\u3092\u8AAD\u307F\u8FBC\u307F\u4E2D\u3067\u3059\u3002\u5B8C\u4E86\u3059\u308B\u307E\u3067\u304A\u5F85\u3061\u304F\u3060\u3055\u3044",
"error",!0);return}const u=get("set-username"),m=get("set-password"),h=readPromptBarModeFromForm(),v={
system_prompt:get("sys-prompt-text")?get("sys-prompt-text").value:"",system_prompt_enabled:get("set-\
global-sys-prompt-enabled")?get("set-global-sys-prompt-enabled").checked:!0,apply_global_system_prompt:get(
"set-apply-global-sys-prompt")?get("set-apply-global-sys-prompt").checked:!0,apply_auto_system_prompt_notices:get(
"set-apply-auto-sys-prompt-notices")?get("set-apply-auto-sys-prompt-notices").checked:!0,auto_system_prompt_notices_config:Kt(
"set"),theme_color:normalizeHex(get("set-theme-color-text")?get("set-theme-color-text").value:"")||THEME_DEFAULT,
light_mode_enabled:get("set-light-mode")?get("set-light-mode").checked:!1,mic_transcribe_mode:get("s\
et-mic-transcribe-mode")?get("set-mic-transcribe-mode").value:"stt_api",stt_model:get("set-stt-model")?
get("set-stt-model").value:null,llm_transcribe_prompt:get("set-llm-transcribe-prompt")?get("set-llm-\
transcribe-prompt").value:"",enter_to_send:get("set-enter-to-send")?get("set-enter-to-send").checked:
!1,math_steps_enabled:get("set-math-steps-enabled")?get("set-math-steps-enabled").checked:!1,default_math_steps:get(
"set-default-math-steps")?get("set-default-math-steps").checked:!1,compact_prompt_mode:h.compact_prompt_mode,
minimal_prompt_mode:h.minimal_prompt_mode,use_sw_cache:get("set-use-sw-cache")?get("set-use-sw-cache").
checked:!1,clear_cache_on_version_update:get("set-clear-cache-on-version-update")?get("set-clear-cac\
he-on-version-update").checked:!1,liquid_glass_enabled:get("set-liquid-glass")?get("set-liquid-glass").
checked:!1,auto_search_on_links:get("set-auto-search-links")?get("set-auto-search-links").checked:!0,
use_last_chat_settings:get("set-use-last-settings")?get("set-use-last-settings").checked:!1,branch_include_project:get(
"set-branch-include-project")?get("set-branch-include-project").checked:!1,voice_studio_ui:get("set-\
voice-studio-ui")?get("set-voice-studio-ui").checked:!0,default_model:get("set-default-model")?get("\
set-default-model").value:null,default_vision_model:get("set-default-vision-model")?get("set-default\
-vision-model").value:null,temp_chat_timeout_seconds:normalizeTemporaryChatTimeoutSeconds(get("set-t\
emp-chat-timeout-seconds")?get("set-temp-chat-timeout-seconds").value:temporaryChatTimeoutSeconds),default_enable_search:get(
"set-default-search")?get("set-default-search").checked:!1,default_gemini_free_tier:get("set-default\
-gemini-free-tier")?get("set-default-gemini-free-tier").checked:!1,default_gemini_flex:get("set-defa\
ult-gemini-flex")?get("set-default-gemini-flex").checked:!1,default_enable_url_context:get("set-defa\
ult-url-context")?get("set-default-url-context").checked:!1,default_enable_maps:get("set-default-map\
s")?get("set-default-maps").checked:!1,default_enable_python:get("set-default-python")?get("set-defa\
ult-python").checked:!1,default_enable_file_creation:get("set-default-file-creation")?get("set-defau\
lt-file-creation").checked:!1,default_enable_thinking:get("set-default-thinking")?get("set-default-t\
hinking").checked:!1,default_enable_mcp:get("set-default-mcp")?get("set-default-mcp").checked:!0,default_thinking_level:get(
"set-default-thinking-level")?get("set-default-thinking-level").value:null,default_thinking_budget:get(
"set-default-thinking-budget")?get("set-default-thinking-budget").value:null,default_reasoning_effort:get(
"set-default-reasoning-effort")?get("set-default-reasoning-effort").value:null,default_enable_system_prompt:get(
"set-default-sys-prompt")?get("set-default-sys-prompt").checked:!1,default_safety_setting:get("set-d\
efault-safety")?get("set-default-safety").value:null,enable_latency_metrics:get("set-latency-metrics")?
get("set-latency-metrics").checked:!1,server_diagnostic_log_retention_hours:Number(((L=get("set-serv\
er-diagnostic-log-retention-hours"))==null?void 0:L.value)||1),enable_server_diagnostic_log:get("set\
-server-diagnostic-log")?get("set-server-diagnostic-log").checked:!1,enable_client_debug_log:get("se\
t-client-debug-log")?get("set-client-debug-log").checked:!1,show_header_feedback_button:get("set-hea\
der-feedback-button")?get("set-header-feedback-button").checked:!1,passkey_only_login:get("set-passk\
ey-only-login")?get("set-passkey-only-login").checked:!1,skip_2fa_on_google_login:get("set-skip-2fa-\
google")?get("set-skip-2fa-google").checked:!1,default_2fa_method:get("set-default-2fa-method")?get(
"set-default-2fa-method").value:"totp",new_username:u?u.value:null,new_password:m?m.value:null},_=get(
"set-e2ee")?get("set-e2ee").checked:!1,M=userSettingsSnapshot&&Object.prototype.hasOwnProperty.call(
userSettingsSnapshot,"enable_e2ee")?!!userSettingsSnapshot.enable_e2ee:!!(window.CHAT_CONFIG&&window.
CHAT_CONFIG.enableE2EE);_!==M&&(v.enable_e2ee=_),get("set-openai")&&(v.openai_key=get("set-openai").
value),get("set-gemini")&&(v.gemini_key=get("set-gemini").value),get("set-gemini-free")&&(v.gemini_free_key=
get("set-gemini-free").value),get("set-deepseek")&&(v.deepseek_key=get("set-deepseek").value),get("s\
et-zai")&&(v.zai_key=get("set-zai").value),get("set-kimi")&&(v.kimi_key=get("set-kimi").value),get("\
set-mistral")&&(v.mistral_key=get("set-mistral").value),get("set-ideogram")&&(v.ideogram_key=get("se\
t-ideogram").value),get("set-sarashina")&&(v.sarashina_key=get("set-sarashina").value),get("set-anth\
ropic")&&(v.anthropic_key=get("set-anthropic").value),v.model_api_keys=normalizeModelApiKeyMap(modelApiKeyMap),
get("set-gemini-backend")&&(v.gemini_backend=normalizeGeminiBackend(get("set-gemini-backend").value)),
get("set-gemini-vertex-project")&&(v.gemini_vertex_project=get("set-gemini-vertex-project").value),get(
"set-gemini-vertex-location")&&(v.gemini_vertex_location=get("set-gemini-vertex-location").value),get(
"set-gemini-vertex-credentials-json")&&(v.gemini_vertex_credentials_json=get("set-gemini-vertex-cred\
entials-json").value),get("set-xai")&&(v.xai_key=get("set-xai").value),get("set-google-key")&&(v.google_key=
get("set-google-key").value),get("set-google-project")&&(v.google_project=get("set-google-project").
value),get("set-admin-api-key-mode")&&(v.admin_api_key_mode=normalizeAdminApiKeyMode(get("set-admin-\
api-key-mode").value)),get("set-bot-detect")&&(v.bot_detection_enabled=get("set-bot-detect").checked),
get("set-bot-detect-global")&&(v.bot_detection_global_enabled=get("set-bot-detect-global").checked);
const A=await apiFetch(CHAT_CONFIG.urls.handleSettings,{method:"POST",headers:{"Content-Type":"appli\
cation/json"},body:JSON.stringify(v)});if(A.ok){let E="\u8A2D\u5B9A\u3092\u4FDD\u5B58\u3057\u307E\u3057\u305F";
try{const X=await A.json();X&&X.message&&(E=X.message)}catch{}cacheUserSettings(Object.assign({},userSettingsSnapshot||
{},{light_mode_enabled:!!v.light_mode_enabled,liquid_glass_enabled:!!v.liquid_glass_enabled,math_steps_enabled:!!v.
math_steps_enabled,default_math_steps:!!v.default_math_steps})),typeof window.applyMathStepsSettings==
"function"&&(window.applyMathStepsSettings({math_steps_enabled:!!v.math_steps_enabled}),v.math_steps_enabled||
setMathStepsEnabled(!1,{persist:!1})),window.applySavedUserSystemPromptSettings({system_prompt:v.system_prompt,
system_prompt_enabled:v.system_prompt_enabled,apply_global_system_prompt:v.apply_global_system_prompt,
apply_auto_system_prompt_notices:v.apply_auto_system_prompt_notices,auto_system_prompt_notices_config:v.
auto_system_prompt_notices_config}),at();const N=currentUsername,D=CHAT_CONFIG.enableE2EE;enterToSend=
v.enter_to_send,autoSearchOnLinks=v.auto_search_on_links;const Y=useSwCache;useSwCache=v.use_sw_cache,
window.CHAT_CONFIG&&(window.CHAT_CONFIG.clearCacheOnVersionUpdate=!!v.clear_cache_on_version_update),
compactPromptMode=v.compact_prompt_mode,minimalPromptMode=v.minimal_prompt_mode,voiceStudioUiEnabled=
v.voice_studio_ui!==!1,temporaryChatTimeoutSeconds=v.temp_chat_timeout_seconds,applyThemeColor(v.theme_color,
!0),syncThemeInputs(v.theme_color),applyLightMode(v.light_mode_enabled),applyLiquidGlassMode(v.liquid_glass_enabled),
applyAdaptiveBlurPreference(get("set-background-blur-mode")?get("set-background-blur-mode").value:adaptiveBlurPreferenceMode),
minimalPromptMode?setMinimalPromptMode(!0):setCompactPromptMode(compactPromptMode),updateStsUi(),Y!==
useSwCache&&applyCacheMode(useSwCache,{forceCleanup:!useSwCache}),showToast(E,"success"),syncClientDebugLogToggle(
v.enable_client_debug_log,"settings saved"),syncHeaderFeedbackButtonVisibility(v.show_header_feedback_button),
v.new_username&&v.new_username!==N?setTimeout(()=>location.reload(),1e3):v.new_password&&showToast("\
\u30D1\u30B9\u30EF\u30FC\u30C9\u3092\u5909\u66F4\u3057\u307E\u3057\u305F\u3002\u6B21\u56DE\u30ED\u30B0\u30A4\u30F3\u6642\u304B\u3089\u6709\u52B9\u3067\u3059\u3002",
"info")}else{let E={};try{E=await A.json()}catch{}showToast(E.error||"\u8A2D\u5B9A\u306E\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}},get("disable-2fa-btn").onclick=async()=>{if(confirm("Disable 2FA?"))if((await apiFetch(
CHAT_CONFIG.urls.handleSettings,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.
stringify({disable_2fa:!0})})).ok){showToast("2FA\u3092\u7121\u52B9\u5316\u3057\u307E\u3057\u305F","\
success"),get("disable-2fa-btn").classList.add("hidden");const m=get("2fa-badge");m&&(m.innerText="D\
ISABLED",m.className="px-2 py-0.5 rounded text-xs font-bold bg-gray-700 text-gray-400")}else showToast(
"2FA\u306E\u7121\u52B9\u5316\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",!0)},get("bot-unban-\
btn")&&(get("bot-unban-btn").onclick=async()=>{const u=get("bot-unban-username"),m=u?u.value.trim():
"";if(!m){showToast("\u30E6\u30FC\u30B6\u30FC\u540D\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}if(!confirm(`\u30E6\u30FC\u30B6\u30FC ${m} \u306EBAN\u3092\u89E3\u9664\u3057\u307E\u3059\u304B\uFF1F`))
return;const h=await apiFetch("/api/bot/unban",{method:"POST",headers:{"Content-Type":"application/j\
son"},body:JSON.stringify({username:m,mode:"single"})}),v=await h.json(),_=get("bot-unban-result");if(h.
ok&&v&&v.status==="ok")_&&(_.textContent=`${m} \u306EBAN\u3092\u5358\u72EC\u89E3\u9664\u3057\u307E\u3057\u305F`,
_.classList.remove("hidden")),u&&(u.value="");else{const M=v&&v.error?v.error:"\u89E3\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F";
showToast(M,"error",!0)}}),get("bot-unban-linked-btn")&&(get("bot-unban-linked-btn").onclick=async()=>{
const u=get("bot-unban-username"),m=u?u.value.trim():"";if(!m){showToast("\u30E6\u30FC\u30B6\u30FC\u540D\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}if(!confirm(`\u30E6\u30FC\u30B6\u30FC ${m} \u306E\u9023\u9396BAN\u3092\u89E3\u9664\u3057\u307E\u3059\u304B\uFF1F`))
return;const h=await apiFetch("/api/bot/unban",{method:"POST",headers:{"Content-Type":"application/j\
son"},body:JSON.stringify({username:m,mode:"linked"})}),v=await h.json(),_=get("bot-unban-result");if(h.
ok&&v&&v.status==="ok")_&&(_.textContent=`${m} \u306E\u9023\u9396BAN\u3092\u89E3\u9664\u3057\u307E\u3057\u305F`,
_.classList.remove("hidden")),u&&(u.value="");else{const M=v&&v.error?v.error:"\u89E3\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F";
showToast(M,"error",!0)}}),get("bot-speed-test-btn")&&(get("bot-speed-test-btn").onclick=async()=>{const u=get(
"bot-speed-test-btn"),m=get("bot-speed-test-result");u&&(u.disabled=!0),u&&u.classList.add("opacity-\
60","cursor-not-allowed"),m&&(m.classList.remove("hidden"),m.textContent="\u5B9F\u884C\u4E2D...");try{
const h=r(le=>{m&&(m.textContent=le)},"setBox"),v=r(()=>`${Date.now()}_${Math.random().toString(36).
slice(2)}`,"cacheBust"),_=r((le,fe)=>!le||!fe||fe<=0?0:le*8/(fe/1e3)/1e3/1e3,"toMbps"),M=r(le=>Number.
isFinite(le)?`${le.toFixed(0)} ms`:"-","fmtMs"),A=r(le=>Number.isFinite(le)?`${le.toFixed(le>=100?0:
1)} Mbps`:"-","fmtMbps"),L=r(async(le,fe)=>{const ye=await le.json().catch(()=>({}));return ye&&ye.error?
ye.error:fe},"parseErr"),E=[];h("\u6E2C\u5B9A\u4E2D... ping");for(let le=0;le<4;le++){const fe=performance.
now(),ye=await apiFetch(`/api/speedtest/ping?_=${v()}`,{cache:"no-store"}),De=performance.now();if(!ye.
ok)throw new Error(await L(ye,"ping_failed"));await ye.json().catch(()=>({})),E.push(De-fe)}const N=E.
reduce((le,fe)=>le+fe,0)/Math.max(1,E.length),D=Math.min(...E),Y=r(async le=>{const fe=performance.now(),
ye=await apiFetch(`/api/speedtest/download?bytes=${le}&_=${v()}`,{cache:"no-store"});if(!ye.ok)throw new Error(
await L(ye,"download_failed"));const De=await ye.arrayBuffer(),Ke=performance.now();return{bytes:De.
byteLength||le,ms:Ke-fe,mbps:_(De.byteLength||le,Ke-fe)}},"runDownload");h(`\u6E2C\u5B9A\u4E2D... ping ${M(
N)}
\u6E2C\u5B9A\u4E2D... download`);const X=[];for(const le of[2*1024*1024,8*1024*1024])X.push(await Y(
le)),h(`\u6E2C\u5B9A\u4E2D... ping ${M(N)}
download ${A(Math.max(...X.map(fe=>fe.mbps)))}
\u6E2C\u5B9A\u4E2D... upload`);const ce=Math.max(...X.map(le=>le.mbps)),se=r(async le=>{const fe=new Uint8Array(
le),ye=performance.now(),De=await apiFetch(`/api/speedtest/upload?_=${v()}`,{method:"POST",headers:{
"Content-Type":"application/octet-stream"},body:fe,cache:"no-store"}),Ke=performance.now();if(!De.ok)
throw new Error(await L(De,"upload_failed"));const gt=await De.json().catch(()=>({})),ht=Number(gt.bytes_received||
le)||le;return{bytes:ht,ms:Ke-ye,mbps:_(ht,Ke-ye),serverMs:Number(gt.server_elapsed_ms||0)||0}},"run\
Upload"),ge=[];for(const le of[1*1024*1024,4*1024*1024])ge.push(await se(le));const Z=Math.max(...ge.
map(le=>le.mbps)),ve=["\u7D50\u679C (\u30D6\u30E9\u30A6\u30B6\u21D4\u3053\u306E\u30B5\u30FC\u30D0\u30FC)",
`Ping (avg/min): ${M(N)} / ${M(D)}`,`Download (best): ${A(ce)}`,`Upload (best): ${A(Z)}`,`Download r\
uns: ${X.map(le=>`${Math.round(le.bytes/1024/1024)}MB=${A(le.mbps)}`).join(", ")}`,`Upload runs: ${ge.
map(le=>`${Math.round(le.bytes/1024/1024)}MB=${A(le.mbps)}`).join(", ")}`,"\u6CE8\u8A18: fast.com \u306E\u3088\u3046\u306A\u30A4\u30F3\u30BF\u30FC\u30CD\u30C3\u30C8\u5168\
\u4F53\u306E\u901F\u5EA6\u3067\u306F\u306A\u304F\u3001\u3053\u306E\u30A2\u30D7\u30EA\u30B5\u30FC\u30D0\u30FC\u307E\u3067\u306E\u56DE\u7DDA\u901F\u5EA6\u306E\u76EE\u5B89\u3067\u3059\u3002"];
h(ve.join(`
`)),showToast("\u56DE\u7DDA\u901F\u5EA6\u30C6\u30B9\u30C8\u3092\u5B9F\u884C\u3057\u307E\u3057\u305F",
"success")}catch(h){m&&(m.textContent=`\u30A8\u30E9\u30FC: ${h&&h.message?h.message:"\u56DE\u7DDA\u901F\u5EA6\u30C6\u30B9\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F"}`),
showToast("\u56DE\u7DDA\u901F\u5EA6\u30C6\u30B9\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F","er\
ror",!0)}finally{u&&(u.disabled=!1,u.classList.remove("opacity-60","cursor-not-allowed"))}}),get("ba\
n-appeal-refresh")&&(get("ban-appeal-refresh").onclick=()=>Ht()),get("ban-appeal-mark-read")&&(get("\
ban-appeal-mark-read").onclick=()=>Gn()),get("ban-appeal-list")&&get("ban-appeal-list").addEventListener(
"click",async u=>{const m=u.target.closest("button");if(!m)return;const h=m.getAttribute("data-id");
if(m.classList.contains("ban-appeal-mark")){h&&await Gn([Number(h)]);return}if(m.classList.contains(
"ban-appeal-status")){const v=m.getAttribute("data-status");h&&v&&await We({id:Number(h),status:v});
return}if(m.classList.contains("ban-appeal-reply-send")){const v=m.closest("[data-appeal-id]"),_=v?v.
querySelector(".ban-appeal-reply"):null,M=_?_.value:"";h&&await We({id:Number(h),admin_reply:M});return}
if(m.classList.contains("ban-appeal-block")){if(!confirm("\u3053\u306E\u30E6\u30FC\u30B6\u30FC\u306E\u7570\u8B70\u7533\u3057\u7ACB\u3066\u3092\u30D6\u30ED\u30C3\u30AF\u3057\u307E\u3059\u304B\uFF1F"))
return;const v=prompt("\u30D6\u30ED\u30C3\u30AF\u7406\u7531 (\u4EFB\u610F)")||"";h&&await We({id:Number(
h),block_user:!0,block_reason:v});return}}),get("upload-modal-close")&&(get("upload-modal-close").onclick=
()=>closeUploadModal()),get("upload-select-btn")&&(get("upload-select-btn").onclick=()=>get("file-in\
put").click()),get("upload-camera-btn")&&(get("upload-camera-btn").onclick=()=>openCameraCaptureModal()),
get("upload-photo-btn")&&(get("upload-photo-btn").onclick=()=>get("photo-input").click()),get("camer\
a-modal-close")&&(get("camera-modal-close").onclick=()=>closeCameraCaptureModal()),get("camera-captu\
re-btn")&&(get("camera-capture-btn").onclick=()=>captureCameraShot()),get("camera-attach-btn")&&(get(
"camera-attach-btn").onclick=()=>attachCameraCapturedFiles()),get("camera-switch-btn")&&(get("camera\
-switch-btn").onclick=()=>toggleCameraCaptureFacing()),get("camera-clear-btn")&&(get("camera-clear-b\
tn").onclick=()=>resetCameraCapturePending()),get("camera-fallback-btn")&&(get("camera-fallback-btn").
onclick=()=>{closeCameraCaptureModal();const u=get(get("camera-split-enabled").checked?"image-split-\
input":"photo-input");u&&u.click()}),get("upload-clear-btn")&&(get("upload-clear-btn").onclick=()=>{
resetUploadState()}),get("marker-modal-close")&&(get("marker-modal-close").onclick=()=>{closeMarkerModal(),
markerState.row=null}),get("marker-tool-draw")&&(get("marker-tool-draw").onclick=()=>setMarkerMode("\
draw")),get("marker-tool-auto")&&(get("marker-tool-auto").onclick=()=>setMarkerMode("auto")),get("ma\
rker-tool-mosaic")&&(get("marker-tool-mosaic").onclick=()=>setMarkerMode("mosaic")),get("marker-tool\
-crop")&&(get("marker-tool-crop").onclick=()=>setMarkerMode("crop")),get("marker-auto-tolerance")&&(get(
"marker-auto-tolerance").oninput=u=>{const m=get("marker-auto-tolerance-value");m&&(m.textContent=String(
u.target.value))});const Vn=get("marker-color-picker");Vn&&(Vn.oninput=u=>setMarkerColor(u.target.value),
Vn.onchange=u=>setMarkerColor(u.target.value));const Jn=get("marker-opacity");Jn&&(Jn.oninput=u=>setMarkerOpacity(
u.target.value),Jn.onchange=u=>setMarkerOpacity(u.target.value));const In=get("marker-opacity-number");
In&&(In.onchange=u=>setMarkerOpacity(u.target.value),In.onblur=u=>setMarkerOpacity(u.target.value),In.
onkeydown=u=>{u.key==="Enter"&&(setMarkerOpacity(u.target.value),u.target.blur())}),document.querySelectorAll(
"#marker-toolbar .marker-color-chip[data-marker-color]").forEach(u=>{u.onclick=()=>setMarkerColor(u.
getAttribute("data-marker-color"))}),get("marker-view-reset")&&(get("marker-view-reset").onclick=()=>resetMarkerTransform()),
get("marker-crop-reset")&&(get("marker-crop-reset").onclick=()=>clearCropRect()),get("marker-undo")&&
(get("marker-undo").onclick=()=>undoMarkerCanvas()),get("marker-clear")&&(get("marker-clear").onclick=
()=>clearMarkerCanvas()),get("marker-save")&&(get("marker-save").onclick=()=>saveMarkerToRow()),syncMarkerColorControls(),
initMarkerCanvas(),initCropCanvas(),window.addEventListener("resize",()=>{const u=get("marker-modal");
!u||u.classList.contains("hidden")||(applyMarkerTransform(),renderCropOverlay())});const Di=r(()=>{const u=get(
"upload-modal");return!!(u&&!u.classList.contains("hidden"))},"isUploadModalOpen"),un=get("drop-over\
lay");let wn=0;const Hi=r(()=>{Di()||un&&(un.classList.remove("hidden"),un.classList.add("flex"))},"\
showDropOverlay"),xn=r(()=>{wn=0,un&&(un.classList.add("hidden"),un.classList.remove("flex"))},"hide\
DropOverlay");window.hideDropOverlay=xn;const qt=get("upload-dropzone");qt&&(qt.addEventListener("dr\
agover",u=>{u.preventDefault(),qt.classList.add("dragover")}),qt.addEventListener("dragleave",()=>{qt.
classList.remove("dragover")}),qt.addEventListener("drop",u=>{u.preventDefault(),u.stopPropagation(),
qt.classList.remove("dragover"),xn();const m=u.dataTransfer?u.dataTransfer.files:null;m&&m.length&&handleFiles(
m)})),window.addEventListener("dragenter",u=>{!u.dataTransfer||!u.dataTransfer.types||!u.dataTransfer.
types.includes("Files")||(wn+=1,Hi())}),window.addEventListener("dragover",u=>{!u.dataTransfer||!u.dataTransfer.
types||!u.dataTransfer.types.includes("Files")||u.preventDefault()}),window.addEventListener("dragle\
ave",u=>{!u.dataTransfer||!u.dataTransfer.types||!u.dataTransfer.types.includes("Files")||(wn=Math.max(
0,wn-1),(wn===0||!u.relatedTarget||u.clientY<=0||u.clientX<=0||u.clientX>=window.innerWidth||u.clientY>=
window.innerHeight)&&xn())}),window.addEventListener("dragend",()=>{xn()}),window.addEventListener("\
drop",u=>{xn(),!(!u.dataTransfer||!u.dataTransfer.files||u.dataTransfer.files.length===0)&&(u.preventDefault(),
!(qt&&qt.contains(u.target))&&handleFiles(u.dataTransfer.files))});const pi=get("bot-admin-modal"),qi=r(
u=>{const m=get("bot-admin-list");if(m){if(m.innerHTML="",!u||!u.length){m.innerHTML='<div class="te\
xt-xs text-gray-400">\u8A72\u5F53\u30E6\u30FC\u30B6\u30FC\u304C\u3044\u307E\u305B\u3093\u3002</div>';
return}u.forEach((h,v)=>{const _=!!h.is_bot_banned,M=h.bot_detection_enabled!==!1,A=Number(h.lock_remaining_seconds)||
0,L=document.createElement("div");L.className="flex flex-wrap items-center gap-2 bg-gray-900 border \
border-gray-700 rounded p-2 text-xs model-list-animate",L.style.animationDelay=`${Math.min(v,12)*.02}\
s`,L.innerHTML=`
                        <div class="flex-1 min-w-0">
                            <div class="text-gray-200 font-bold bot-log-wrap">${escapeHtml(h.username)}\
</div>
                            <div class="text-[10px] text-gray-500">${_?"BAN\u4E2D":"\u6B63\u5E38"}${A?
`\u30FB\u30ED\u30C3\u30AF\u4E2D\uFF08\u6B8B\u308A${Math.ceil(A/60)}\u5206\uFF09`:""} ${h.bot_ban_reason?
" / "+escapeHtml(h.bot_ban_reason):""}</div>
                        </div>
                        <button class="bot-toggle-detect bg-gray-700 hover:bg-gray-600 text-white px\
-2 py-1 rounded" data-user="${escapeHtml(h.username)}" data-enabled="${M?"1":"0"}">${M?"\u691C\u51FAON":
"\u691C\u51FAOFF"}</button>
                        <button class="bot-toggle-ban ${_?"bg-green-600 hover:bg-green-500":"bg-red-\
600 hover:bg-red-500"} text-white px-2 py-1 rounded" data-user="${escapeHtml(h.username)}" data-bann\
ed="${_?"1":"0"}">${_?"\u5358\u72EC\u89E3\u9664":"BAN"}</button>                        ${_?`<button\
 class="bot-toggle-unban-linked bg-rose-600 hover:bg-rose-500 text-white px-2 py-1 rounded" data-use\
r="${escapeHtml(h.username)}">\u9023\u9396\u89E3\u9664</button>`:""}
                        ${h.is_admin?"":`<button class="bot-delete-account bg-red-800 hover:bg-red-7\
00 text-white px-2 py-1 rounded" data-progress-expected-slow="true" data-user="${escapeHtml(h.username)}\
">\u524A\u9664</button>`}
                    `,m.appendChild(L)})}},"renderBotUsers"),kn=r(async(u="")=>{const m=get("bot-adm\
in-list");m&&(m.innerHTML='<div class="text-xs text-gray-400 py-2"><i class="fas fa-spinner fa-spin \
mr-1"></i>\u8AAD\u307F\u8FBC\u307F\u4E2D...</div>');try{const h=await apiFetch(`/api/bot/users?q=${encodeURIComponent(
u)}`),v=await h.json();h.ok&&v&&v.users?qi(v.users):(m&&(m.innerHTML='<div class="text-xs text-red-4\
00">\u30E6\u30FC\u30B6\u30FC\u4E00\u89A7\u306E\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002</div>'),
showToast("\u30E6\u30FC\u30B6\u30FC\u4E00\u89A7\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0))}catch{m&&(m.innerHTML='<div class="text-xs text-red-400">\u30E6\u30FC\u30B6\u30FC\u4E00\u89A7\u306E\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002</div>'),
showToast("\u30E6\u30FC\u30B6\u30FC\u4E00\u89A7\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}},"loadBotUsers"),Kn=r(async()=>{if(!isAdminUser||!(get("bot-admin-modal")||pi))return;const m=get(
"settings-modal");m&&(m.classList.contains("modal-open")||m.classList.contains("modal-prep"))&&hideModal(
"settings-modal"),showModal("bot-admin-modal"),location.pathname!=="/admin-bots"&&history.pushState(
{modal:"admin-bots"},"","/admin-bots"),await kn(get("bot-admin-search")?get("bot-admin-search").value.
trim():"")},"openBotAdminModal");window.openBotAdminModal=Kn;const Xn=r(async()=>{if(!isAdminUser||!get(
"bot-log-modal")||!window.BotAdminLog)return;const u=get("settings-modal");u&&(u.classList.contains(
"modal-open")||u.classList.contains("modal-prep"))&&hideModal("settings-modal"),showModal("bot-log-m\
odal"),location.pathname!=="/admin-bot-logs"&&history.pushState({modal:"admin-bot-logs"},"","/admin-\
bot-logs"),window.BotAdminLog.bind(),await window.BotAdminLog.openList()},"openBotLogModal");window.
openBotLogModal=Xn,window.closeBotLogModal=(u=!1)=>{get("bot-log-modal")&&hideModal("bot-log-modal"),
!u&&location.pathname==="/admin-bot-logs"&&history.back()},get("bot-log-open")&&(get("bot-log-open").
onclick=()=>{Xn()}),get("bot-log-close")&&(get("bot-log-close").onclick=()=>window.closeBotLogModal()),
window.closeBotAdminModal=(u=!1)=>{(get("bot-admin-modal")||pi)&&hideModal("bot-admin-modal"),!u&&location.
pathname==="/admin-bots"&&history.back()},get("bot-admin-open")&&(get("bot-admin-open").onclick=()=>{
Kn()}),get("bot-admin-close")&&(get("bot-admin-close").onclick=()=>closeBotAdminModal()),get("bot-ad\
min-search-btn")&&(get("bot-admin-search-btn").onclick=async()=>{await kn(get("bot-admin-search")?get(
"bot-admin-search").value.trim():"")}),get("bot-admin-refresh-btn")&&(get("bot-admin-refresh-btn").onclick=
async()=>{await kn("")}),get("bot-admin-search")&&get("bot-admin-search").addEventListener("keydown",
async u=>{u.key==="Enter"&&await kn(get("bot-admin-search").value.trim())}),get("bot-admin-list")&&(get(
"bot-admin-list").onclick=async u=>{const m=u.target.closest("button");if(!m)return;const h=m.getAttribute(
"data-user");if(!h)return;let v;if(m.classList.contains("bot-toggle-detect")){const _=m.getAttribute(
"data-enabled")!=="1";v=await apiFetch("/api/bot/update",{method:"POST",headers:{"Content-Type":"app\
lication/json"},body:JSON.stringify({username:h,action:"toggle_detection",enabled:_})})}else if(m.classList.
contains("bot-toggle-ban"))if(m.getAttribute("data-banned")==="1")v=await apiFetch("/api/bot/update",
{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({username:h,action:"u\
nban"})});else{if(!confirm(`\u30E6\u30FC\u30B6\u30FC ${h} \u3092BAN\u3057\u307E\u3059\u304B\uFF1F`))
return;v=await apiFetch("/api/bot/update",{method:"POST",headers:{"Content-Type":"application/json"},
body:JSON.stringify({username:h,action:"ban",reason:"Admin ban"})})}else if(m.classList.contains("bo\
t-toggle-unban-linked")){if(!confirm(`\u30E6\u30FC\u30B6\u30FC ${h} \u306E\u9023\u9396BAN\u3092\u89E3\u9664\u3057\u307E\u3059\u304B\uFF1F`))
return;v=await apiFetch("/api/bot/update",{method:"POST",headers:{"Content-Type":"application/json"},
body:JSON.stringify({username:h,action:"unban_linked"})})}else if(m.classList.contains("bot-delete-a\
ccount")){if(!confirm(`\u30E6\u30FC\u30B6\u30FC ${h} \u306E\u30A2\u30AB\u30A6\u30F3\u30C8\u3092\u5B8C\u5168\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F
\u95A2\u9023\u30C7\u30FC\u30BF\u3082\u5373\u6642\u524A\u9664\u3055\u308C\u3001\u3053\u306E\u64CD\u4F5C\u306F\u53D6\u308A\u6D88\u305B\u307E\u305B\u3093\u3002`))
return;v=await apiFetch("/api/bot/update",{method:"POST",headers:{"Content-Type":"application/json"},
body:JSON.stringify({username:h,action:"delete_account"})})}if(v){if(v.status===404)showToast(`\u30E6\u30FC\u30B6\u30FC ${h}\
 \u306F\u65E2\u306B\u898B\u3064\u304B\u308A\u307E\u305B\u3093\uFF08\u524A\u9664\u3055\u308C\u305F\u53EF\u80FD\u6027\u304C\u3042\u308A\u307E\u3059\uFF09`,
"error",!0);else if(v.ok){if(m.classList.contains("bot-delete-account")&&(showToast(`\u30E6\u30FC\u30B6\u30FC ${h}\
 \u3092\u524A\u9664\u3057\u307E\u3057\u305F`,"success"),h===currentUsername)){location.href="/";return}}else{
let _={};try{_=await v.json()}catch{}showToast(_.error==="admin_account"?"\u7BA1\u7406\u8005\u30A2\u30AB\u30A6\u30F3\u30C8\u306F\u524A\u9664\u3067\u304D\u307E\u305B\u3093":
_.error||"\u30A8\u30E9\u30FC\u304C\u767A\u751F\u3057\u307E\u3057\u305F","error",!0)}await kn(get("bo\
t-admin-search")?get("bot-admin-search").value.trim():"")}});const Yt={"/settings":{id:"settings-mod\
al",open:r(()=>window.openSettingsModal(),"open")},"/upload":{id:"upload-modal",open:r(()=>openUploadModal(),
"open")},"/library":{id:"lib-modal",open:r(()=>{Oi(!1),showModal("lib-modal"),loadLibraryFiles()},"o\
pen")},"/history":{id:"history-modal",open:r(()=>window.showHistoryModal(),"open")},"/branch":{id:"b\
ranch-modal",open:r(()=>window.showBranchModal(),"open")},"/batch":{id:"batch-modal",open:r(()=>window.
showBatchModal(),"open")},"/paste":{id:"rich-paste-modal",open:r(()=>openRichPasteModal(),"open")},"\
/camera":{id:"camera-capture-modal",open:r(()=>openCameraCaptureModal(),"open")},"/edit-image":{id:"\
marker-modal",open:r(()=>{},"open")},"/chat-settings":{id:"thread-modal",open:r(()=>window.openThreadModal(),
"open")},"/model":{id:"model-modal",open:r(()=>openModelModal(),"open")},"/token-details":{id:"token\
-detail-modal",open:r(()=>{history.state&&history.state.promptEstimate?restorePromptTokenDetail():history.
state&&history.state.messageId!==void 0?openTokenDetail(history.state.messageId):showTokenDetailModal()},
"open")},"/encryption-status":{id:"encryption-status-modal",open:r(()=>showEncryptionStatusModal(),"\
open")},"/python-execution":{id:"python-exec-modal",open:r(()=>showPythonExecDetailModal(),"open")},
"/skill":{id:"skill-modal",open:r(()=>{editingSkillUuid=null,get("skill-modal-title").textContent="C\
reate New Skill",showModal("skill-modal")},"open")},"/project":{id:"project-modal",open:r(()=>{typeof window.
openProjectModal=="function"&&window.openProjectModal(null)},"open")},"/compression":{id:"compressio\
n-modal",open:r(()=>window.openCompressionModal(),"open")},"/math-steps":{id:"math-steps-config-moda\
l",open:r(()=>window.openMathStepsModal(),"open")},"/admin-bots":{id:"bot-admin-modal",open:r(()=>Kn(),
"open")},"/admin-bot-logs":{id:"bot-log-modal",open:r(()=>Xn(),"open")}};Yt["/gem"]=Yt["/skill"];const fi=r(
(u,m=!1)=>{switch(u){case"settings-modal":at(m);break;case"upload-modal":closeUploadModal(m);break;case"\
image-split-modal":closeImageSplit();break;case"image-split-compression-modal":hideModal(u);break;case"\
camera-capture-modal":closeCameraCaptureModal(m?{skipHistory:!0}:{});break;case"history-modal":window.
closeHistoryModal&&window.closeHistoryModal(m);break;case"lib-modal":window.closeLibModal&&window.closeLibModal(
m);break;case"branch-modal":window.closeBranchModal&&window.closeBranchModal(m);break;case"batch-mod\
al":window.closeBatchModal&&window.closeBatchModal(m);break;case"rich-paste-modal":window.closeRichPasteModal&&
window.closeRichPasteModal(m);break;case"marker-modal":window.closeMarkerModal&&window.closeMarkerModal(
m);break;case"thread-modal":window.closeThreadModal&&window.closeThreadModal(m);break;case"model-mod\
al":window.closeModelModal&&window.closeModelModal(m);break;case"token-detail-modal":closeTokenDetail(
m);break;case"encryption-status-modal":closeEncryptionModal(m);break;case"python-exec-modal":closePythonExecDetail(
m);break;case"skill-modal":window.closeSkillModal&&window.closeSkillModal(m);break;case"project-moda\
l":window.closeProjectModal?window.closeProjectModal(m):hideModal(u);break;case"move-thread-project-\
modal":window.closeMoveThreadProjectModal?window.closeMoveThreadProjectModal():hideModal(u);break;case"\
compression-modal":window.closeCompressionModal&&window.closeCompressionModal(m);break;case"math-ste\
ps-config-modal":window.closeMathStepsModal?window.closeMathStepsModal(m):hideModal(u);break;case"bo\
t-admin-modal":window.closeBotAdminModal&&window.closeBotAdminModal(m);break;case"bot-log-modal":window.
closeBotLogModal&&window.closeBotLogModal(m);break;case"mcp-decision-modal":typeof submitMcpDecision==
"function"?submitMcpDecision("deny"):hideModal(u);break;case"api-key-required-modal":{const v=get("a\
pi-key-modal-cancel-btn");v&&typeof v.onclick=="function"?v.click():hideModal(u);break}case"lyria-st\
udio-modal":window.closeLyriaStudio&&window.closeLyriaStudio();break;case"voice-studio-modal":window.
AudioSettingsPopover&&window.AudioSettingsPopover.close();break;case"version-update-modal":const h=localStorage.
getItem("app_version")||"";h&&localStorage.setItem("version_notified",h),hideModal(u);break;default:
hideModal(u);break}},"closeModalById");window.addEventListener("popstate",u=>{var A,L;const m=(A=u.state)==
null?void 0:A.settingsModelPicker;if(location.pathname==="/settings"&&settingsModelPickerTargets.includes(
m)){const E=r(()=>openSettingsModelPicker(m,!0),"restorePicker");(L=get("settings-modal"))!=null&&L.
classList.contains("modal-open")?E():window.openSettingsModal().then(()=>{var N;location.pathname===
"/settings"&&((N=history.state)==null?void 0:N.settingsModelPicker)===m&&E()});return}settingsModelPickerTarget&&
window.closeModelModal(!0);let h=!1;Object.values(Yt).forEach(E=>{const N=get(E.id);N&&N.classList.contains(
"modal-open")&&location.pathname!==Object.keys(Yt).find(D=>Yt[D].id===E.id)&&(fi(E.id,!0),h=!0)});const v=location.
pathname.match(/^\/c\/(.+)$/),_=location.pathname.match(/^\/p\/(.+)$/);if(v){const E=decodeURIComponent(
v[1]);String(currentThreadId)!==String(E)&&loadMessages(E,{skipHistory:!0})}else if(_){const E=decodeURIComponent(
_[1]);typeof window.openProjectView=="function"&&window.openProjectView(E,{skipHistory:!0})}else location.
pathname==="/"&&(typeof window.closeProjectView=="function"&&window.closeProjectView({skipHistory:!0}),
currentThreadId&&startNewChat({skipHistory:!0}));const M=Yt[location.pathname];if(M){const E=get(M.id);
E&&!E.classList.contains("modal-open")&&M.open()}}),document.addEventListener("keydown",u=>{u.key===
"Escape"&&settingsModelPickerTarget&&(u.preventDefault(),window.closeModelModal())});const mi=location.
pathname;Yt[mi]&&(history.replaceState({},"","/"),setTimeout(()=>Yt[mi].open(),500)),get("easy-login\
-generate")&&(get("easy-login-generate").onclick=async()=>{const u=get("easy-login-mins"),m=u?parseInt(
u.value||"5",10):5;if(!confirm(`\u7C21\u6613\u30ED\u30B0\u30A4\u30F3\u3092${m}\u5206\u9593\u6709\u52B9\u306B\u3057\u307E\u3059\u304B\uFF1F`))
return;const v=await(await apiFetch("/api/easy_login",{method:"POST",headers:{"Content-Type":"applic\
ation/json"},body:JSON.stringify({minutes:m})})).json();v&&v.temp_password?(get("easy-login-code").textContent=
v.temp_password,get("easy-login-exp").textContent=v.expires_at||"",get("easy-login-result").classList.
remove("hidden")):showToast("\u7C21\u6613\u30ED\u30B0\u30A4\u30F3\u306E\u767A\u884C\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}),get("easy-login-cancel")&&(get("easy-login-cancel").onclick=async()=>{if(!confirm("\u73FE\u5728\u306E\
\u4E00\u6642\u30D1\u30B9\u30EF\u30FC\u30C9\u767A\u884C\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3059\u304B\uFF1F"))
return;const m=await(await apiFetch("/api/easy_login",{method:"POST",headers:{"Content-Type":"applic\
ation/json"},body:JSON.stringify({cancel:!0})})).json();if(m&&m.cancelled){const h=get("easy-login-r\
esult");h&&h.classList.add("hidden"),showToast("\u7C21\u6613\u30ED\u30B0\u30A4\u30F3\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F",
"success")}else showToast("\u30AD\u30E3\u30F3\u30BB\u30EB\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)});const Ui=4,Gi=5*1024*1024;function gi(u,m,h){let v=[];const _=r(()=>{h&&(h.innerHTML="",
v.forEach((M,A)=>{const L=document.createElement("div");L.className="relative w-16 h-16 rounded bord\
er border-gray-600 overflow-hidden";const E=document.createElement("img");E.src=M.url,E.alt=M.file.name,
E.className="w-full h-full object-cover";const N=document.createElement("button");N.type="button",N.
className="absolute top-0 right-0 bg-black/70 text-white text-[10px] leading-none px-1 py-0.5",N.textContent=
"\xD7",N.onclick=()=>{URL.revokeObjectURL(M.url),v.splice(A,1),_()},L.appendChild(E),L.appendChild(N),
h.appendChild(L)}))},"render");return u&&m&&(u.onclick=()=>m.click(),m.onchange=M=>{for(const A of Array.
from(M.target.files||[])){if(!/^image\/(png|jpeg|webp|gif)$/.test(A.type)){showToast("PNG\u30FBJPEG\u30FBWebP\u30FB\
GIF \u306E\u753B\u50CF\u3092\u9078\u629E\u3057\u3066\u304F\u3060\u3055\u3044","error",!0);continue}if(A.
size>Gi){showToast("\u753B\u50CF\u306F1\u679A5MB\u307E\u3067\u3067\u3059","error",!0);continue}if(v.
length>=Ui){showToast("\u6DFB\u4ED8\u3067\u304D\u308B\u753B\u50CF\u306F4\u679A\u307E\u3067\u3067\u3059",
"error",!0);break}v.push({file:A,url:URL.createObjectURL(A)})}M.target.value="",_()}),{files:r(()=>v.
map(M=>M.file),"files"),clear:r(()=>{v.forEach(M=>URL.revokeObjectURL(M.url)),v=[],_()},"clear")}}r(
gi,"createFbImagePicker");async function hi(u,m){try{const h=new FormData;return m.forEach(v=>h.append(
"images",v,v.name)),(await apiFetch(u,{method:"POST",body:h})).ok}catch{return!1}}r(hi,"uploadFbImag\
es");const bi=gi(get("fb-images-add"),get("fb-images-input"),get("fb-images-list"));function Wi(u){const m=String(
u||"");if(!m)return;const h=`[data-feedback-id="${m.replace(/["\\]/g,"\\$&")}"]`,v=r(()=>document.querySelector(
h),"findRow"),_=r(()=>{const N=v();return N?(N.hidden&&(get("fb-search")&&(get("fb-search").value=""),
get("fb-admin-search")&&(get("fb-admin-search").value=""),get("fb-admin-status-filter")&&(get("fb-ad\
min-status-filter").value="all"),jn(),_n()),typeof jumpToSetting=="function"?jumpToSetting("feedback",
N):(N.scrollIntoView({behavior:"smooth",block:"center"}),N.classList.add("settings-jump-highlight"),
setTimeout(()=>N.classList.remove("settings-jump-highlight"),2e3)),!0):!1},"reveal");if(_())return;const M=get(
"settings-modal");!(M&&(M.classList.contains("modal-open")||M.classList.contains("modal-prep")))&&typeof window.
openSettingsModal=="function"&&window.openSettingsModal();let L=0;const E=setInterval(()=>{L++,(_()||
L>=40)&&clearInterval(E)},150)}r(Wi,"openFeedbackById"),get("fb-submit").onclick=async()=>{const u=get(
"fb-title").value.trim(),m=get("fb-message").value.trim();if(!m){showToast("\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u5185\u5BB9\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}const h=r(N=>{try{window.ActivityLog&&window.ActivityLog.log("change",{tab:"feedb\
ack",state:N})}catch{}},"logFeedback"),v={title:u,message:m,client:"web",version:window.CHAT_CONFIG&&
window.CHAT_CONFIG.appVersion||""},_=get("fb-attach-logs"),M=_&&_.checked&&window.ActivityLog?window.
ActivityLog.feedbackPayload():null;M&&(v.client_logs=M);const A=get("fb-attach-chat"),L=!!(A&&A.checked);
if(L&&!currentThreadId){showToast("\u30B3\u30D4\u30FC\u3092\u9001\u4FE1\u3059\u308B\u30C1\u30E3\u30C3\u30C8\u304C\u958B\u304B\u308C\u3066\u3044\u307E\u305B\u3093",
"error",!0);return}L&&(v.chat_copy=window.ActivityLog?window.ActivityLog.chatCopyPayload(currentThreadId):
{client:"web",thread_id:String(currentThreadId)});const E=typeof window.showTopProgress=="function"?
window.showTopProgress("\u9001\u4FE1\u5185\u5BB9\u3092\u6E96\u5099\u3057\u3066\u3044\u307E\u3059"):null;
E==null||E.set(8,"\u9001\u4FE1\u5185\u5BB9\u3092\u6E96\u5099\u3057\u3066\u3044\u307E\u3059"),h("star\
t");try{E==null||E.set(22,"\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u3092\u9001\u4FE1\u3057\u3066\u3044\u307E\u3059"),
E==null||E.ramp(58,"\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u3092\u9001\u4FE1\u3057\u3066\u3044\u307E\u3059");
const N=await apiFetch("/api/feedback",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.
stringify(v)}),D=N.ok?await N.clone().json().catch(()=>({})):{};E==null||E.set(N.ok?62:92,N.ok?"\u30D5\u30A3\u30FC\u30C9\
\u30D0\u30C3\u30AF\u3092\u53D7\u3051\u4ED8\u3051\u307E\u3057\u305F":"\u9001\u4FE1\u7D50\u679C\u3092\u78BA\u8A8D\u3057\u3066\u3044\u307E\u3059");
const Y=bi.files(),X={count:Y.length,saved:!0};N.ok&&X.count&&(E==null||E.set(68,`\u753B\u50CF\u3092\u9001\u4FE1\u3057\u3066\u3044\u307E\u3059\uFF08${X.
count}\u679A\uFF09`),E==null||E.ramp(90,`\u753B\u50CF\u3092\u9001\u4FE1\u3057\u3066\u3044\u307E\u3059\uFF08${X.
count}\u679A\uFF09`),X.saved=await hi(`/api/feedback/${D.public_id}/images`,Y)),E==null||E.set(92,"\u9001\
\u4FE1\u7D50\u679C\u3092\u78BA\u8A8D\u3057\u3066\u3044\u307E\u3059");const ce=N.ok&&D.public_id?D:null;
if(!(window.ActivityLog?await window.ActivityLog.reportFeedback(N,M,L,X,ce?()=>Wi(ce.public_id):null):
N.ok)){h("error"),E==null||E.fail("\u9001\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F");return}h(
"done"),E==null||E.done("\u9001\u4FE1\u3057\u307E\u3057\u305F"),get("fb-title").value="",get("fb-mes\
sage").value="",bi.clear(),A&&(A.checked=!1),_&&(_.checked=!0),fn()}catch{h("error"),E==null||E.fail(
"\u9001\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F"),showToast("\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u306E\u9001\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}};async function yi(u){if(!confirm(`\u3053\u306E\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u3092\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F
\u4E00\u7DD2\u306B\u9001\u4FE1\u3057\u305F\u64CD\u4F5C\u30ED\u30B0\u3068\u30C1\u30E3\u30C3\u30C8\u306E\u30B3\u30D4\u30FC\u3082\u524A\u9664\u3055\u308C\u307E\u3059\u3002`))
return;if(!(await apiFetch(`/api/feedback/${u}`,{method:"DELETE"})).ok){showToast("\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u3092\u524A\u9664\u3067\u304D\u307E\u305B\u3093\u3067\u3057\
\u305F","error",!0);return}showToast("\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u3092\u524A\u9664\u3057\u307E\u3057\u305F",
"success"),fn()}r(yi,"deleteFeedback");const zi="\u4FDD\u5B58\u671F\u9593\u5185\u306E\u64CD\u4F5C\u30ED\u30B0\u3092\u4E00\u7DD2\u306B\u9001\u4FE1\u3059\u308B";
let Yn=[];function vi(u,m){const h=u.replies||[];return h.length?`<div class="fb-replies mt-2 space-\
y-2 border-l-2 border-gray-700 pl-2">${h.map(v=>{const _=v.role==="admin"?m&&v.author?`\u7BA1\u7406\u8005 (${v.
author})`:"\u7BA1\u7406\u8005":m?"\u9001\u4FE1\u8005":"\u3042\u306A\u305F",M=m?[v.log_file&&`\u64CD\u4F5C\u30ED\u30B0: ${v.
log_file}`,v.chat_file&&`\u30C1\u30E3\u30C3\u30C8\u306E\u30B3\u30D4\u30FC: ${v.chat_file}`,v.image_dir&&
`\u6DFB\u4ED8\u753B\u50CF\uFF08${v.image_count}\u679A\uFF09: ${v.image_dir}`]:[v.image_count&&`\u6DFB\u4ED8\u753B\u50CF:\
 ${v.image_count}\u679A`];return`<div class="text-[11px]"><div class="text-gray-400">${escapeHtml(_)}\
 / ${escapeHtml(v.created_at||"")}</div><div class="text-sm whitespace-pre-wrap ${v.role==="admin"?"\
text-green-300":"text-gray-200"}">${escapeHtml(v.message)}</div>${M.filter(Boolean).map(A=>`<div cla\
ss="${m?"text-amber-300":"text-gray-400"}">${escapeHtml(A)}</div>`).join("")}</div>`}).join("")}</di\
v>`:""}r(vi,"feedbackRepliesHtml");function wi(){return`<div class="fb-reply-form mt-2 space-y-2">
                    <textarea class="fb-reply-message w-full bg-gray-900 border border-gray-700 roun\
ded px-2 py-1 text-xs text-white" rows="2" placeholder="\u8FD4\u4FE1\u5185\u5BB9"></textarea>
                    <div>
                        <input type="file" class="fb-reply-images-input hidden" accept="image/png,im\
age/jpeg,image/webp,image/gif" multiple>
                        <button type="button" class="fb-reply-images-add bg-gray-700 hover:bg-gray-6\
00 text-white rounded px-3 py-1 text-xs"><i class="fas fa-image mr-1"></i>\u753B\u50CF\u3092\u6DFB\u4ED8</button>
                        <span class="text-[10px] text-gray-500 ml-2">PNG\u30FBJPEG\u30FBWebP\u30FBGIF\u30014\u679A\u307E\u3067\u30011\u679A5MB\u307E\u3067<\
/span>
                        <div class="fb-reply-images-list flex flex-wrap gap-2 mt-2"></div>
                    </div>
                    <label class="flex items-start gap-2 cursor-pointer">
                        <input type="checkbox" class="fb-reply-logs accent-amber-500 mt-0.5 shrink-0\
">
                        <span>
                            <span class="block text-xs font-bold text-white">${zi}</span>
                            <span class="fb-reply-logs-note block text-[10px] text-gray-500 mt-1"></\
span>
                        </span>
                    </label>
                    <label class="flex items-start gap-2 cursor-pointer">
                        <input type="checkbox" class="fb-reply-chat accent-amber-500 mt-0.5 shrink-0\
">
                        <span class="text-xs text-white">\u73FE\u5728\u958B\u3044\u3066\u3044\u308B\u30C1\u30E3\u30C3\u30C8\u306E\u30B3\u30D4\u30FC\u3092\u9001\u4FE1\u3059\u308B<span class="block text\
-[10px] text-gray-500">\u958B\u3044\u3066\u3044\u308B\u30C1\u30E3\u30C3\u30C8\u306E\u30E1\u30C3\u30BB\u30FC\u30B8\u3001\u56DE\u7B54\u3001\u601D\u8003\u904E\u7A0B\u3001\u6DFB\u4ED8\u30D5\u30A1\u30A4\u30EB\u3001\u30C1\u30E3\u30C3\u30C8\u306E\u8A2D\u5B9A\u3068\u3001\u305D\u306E\u30C1\u30E3\u30C3\u30C8\u306B\u95A2\u3059\u308B\u30A8\u30E9\u30FC\u30ED\u30B0\u306A\u3069\u306E\u8A18\u9332\u3092\u5FA9\u53F7\u3057\u3066\u3001\u4E0D\u5177\u5408\u306E\u8ABF\u67FB\u7528\u306B\u9001\u4FE1\u3057\
\u307E\u3059\u3002\u9001\u4FE1\u3057\u305F\u30B3\u30D4\u30FC\u306F\u3001\u30C1\u30E3\u30C3\u30C8\u3092\u524A\u9664\u3057\u3066\u3082\u6B8B\u308A\u307E\u3059\u3002</span></span>
                    </label>
                    <button type="button" class="fb-reply-send bg-blue-600 hover:bg-blue-500 text-wh\
ite px-3 py-1 rounded text-xs">\u8FD4\u4FE1</button>
                </div>`}r(wi,"feedbackReplyFormHtml");function xi(u,m){const h=m.querySelector(".fb-\
reply-form");if(!h)return;const v=h.querySelector(".fb-reply-logs"),_=h.querySelector(".fb-reply-log\
s-note"),M=!!(window.ActivityLog&&window.ActivityLog.canAttach());v.disabled=!M,_.textContent=M?"\u30C1\u30A7\u30C3\
\u30AF\u3057\u305F\u3068\u304D\u3060\u3051\u3001\u300C\u30ED\u30B0\u306E\u53CE\u96C6\u3092\u5F37\u5316\u300D\u3067\u8A18\u9332\u3057\u305F\u4FDD\u5B58\u671F\u9593\u5185\u306E\u30ED\u30B0\u3092\u8FD4\u4FE1\u3068\u4E00\u7DD2\u306B\u9001\u4FE1\u3057\u307E\u3059\u3002":
"\u300C\u30ED\u30B0\u306E\u53CE\u96C6\u3092\u5F37\u5316\u300D\u304C\u30AA\u30D5\u306E\u305F\u3081\u3001\u30ED\u30B0\u306F\u9001\u4FE1\u3067\u304D\u307E\u305B\u3093\u3002";
const A=gi(h.querySelector(".fb-reply-images-add"),h.querySelector(".fb-reply-images-input"),h.querySelector(
".fb-reply-images-list"));Yn.push(A);const L=h.querySelector(".fb-reply-send");L.onclick=async()=>{const E=h.
querySelector(".fb-reply-message").value.trim();if(!E){showToast("\u8FD4\u4FE1\u5185\u5BB9\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}const N={message:E,client:"web",version:window.CHAT_CONFIG&&window.CHAT_CONFIG.appVersion||
""},D=v.checked&&window.ActivityLog?window.ActivityLog.feedbackPayload():null;D&&(N.client_logs=D);const Y=h.
querySelector(".fb-reply-chat").checked;if(Y&&!currentThreadId){showToast("\u30B3\u30D4\u30FC\u3092\u9001\u4FE1\u3059\u308B\u30C1\u30E3\u30C3\u30C8\u304C\u958B\u304B\u308C\u3066\u3044\u307E\u305B\u3093",
"error",!0);return}Y&&(N.chat_copy=window.ActivityLog?window.ActivityLog.chatCopyPayload(currentThreadId):
{client:"web",thread_id:String(currentThreadId)});const X=A.files();L.disabled=!0;try{const ce=await apiFetch(
`/api/feedback/${u.public_id}/replies`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.
stringify(N)}),se=await ce.json().catch(()=>({}));if(!ce.ok){showToast(se.error||"\u8FD4\u4FE1\u3092\u9001\u4FE1\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F",
"error",!0);return}const ge=!X.length||await hi(`/api/feedback/${u.public_id}/replies/${se.reply_id}\
/images`,X),Z=[];if(D&&se.logs_saved===!1&&Z.push("\u30ED\u30B0"),ge||Z.push("\u753B\u50CF"),Y&&se.chat_copy_saved!==
!0&&Z.push("\u30C1\u30E3\u30C3\u30C8\u306E\u30B3\u30D4\u30FC"),Z.length)showToast(`\u8FD4\u4FE1\u3092\u9001\u4FE1\u3057\u307E\u3057\u305F\uFF08${Z.
join("\u3068")}\u306F\u4FDD\u5B58\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\uFF09`,"error",!0);else{
const ve=["\u8FD4\u4FE1"];Y&&ve.push("\u30C1\u30E3\u30C3\u30C8\u306E\u30B3\u30D4\u30FC"),D&&ve.push(
`\u4FDD\u5B58\u671F\u9593\u5185\u306E\u30ED\u30B0\uFF08${typeof se.logs_count=="number"?se.logs_count:
D.entries.length}\u4EF6\uFF09`),X.length&&ve.push(`\u753B\u50CF\uFF08${X.length}\u679A\uFF09`),showToast(
ve.join(ve.length>2?"\u3001":"\u3068")+"\u3092\u9001\u4FE1\u3057\u307E\u3057\u305F","success")}fn()}finally{
L.disabled=!1}}}r(xi,"bindFeedbackReply");let Bt=[],pn=!1;const Vi="\u6DFB\u4ED8\u3057\u305F\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u4E00\u89A7\u3068\u95A2\u9023\u753B\u50CF\u306E\u5185\u5BB9\u3092\u78BA\u8A8D\u3057\u3001\u5168\u4F53\u306E\u6982\u8981\u3001\
\u4E3B\u306A\u8981\u671B\u30FB\u4E0D\u5177\u5408\u306E\u50BE\u5411\u3001\u512A\u5148\u5EA6\u3084\u5BFE\u5FDC\u72B6\u6CC1\u304C\u5206\u304B\u308B\u3088\u3046\u306B\u8981\u7D04\u3057\u3066\u304F\u3060\u3055\u3044\u3002",
Ji="\u6DFB\u4ED8\u3057\u305F\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u4E00\u89A7\u306E\u5185\u5BB9\u3092\u78BA\u8A8D\u3057\u3001\u5168\u4F53\u306E\u6982\u8981\u3001\u4E3B\u306A\u8981\u671B\u30FB\u4E0D\u5177\u5408\u306E\u50BE\u5411\u3001\u512A\u5148\u5EA6\u3084\u5BFE\u5FDC\u72B6\u6CC1\u304C\u5206\u304B\u308B\u3088\u3046\u306B\u8981\u7D04\u3057\u3066\u304F\u3060\u3055\u3044\u3002";
function Ki(u,m){const h=[u.public_id||"",u.title||"",u.message||"",u.status||"",u.status==="resolve\
d_unreleased"?"resolved\uFF08non-released\uFF09":"",u.created_at||""];return m&&(u.agent_name&&h.push(
`agent:${u.agent_name}`),u.handled_by&&h.push(u.handled_by),u.user_id!==void 0&&u.user_id!==null&&h.
push(`user:${u.user_id}`)),(u.replies||[]).forEach(v=>{h.push(v.message||""),m&&v.author&&h.push(v.author)}),
h.join(`
`).toLowerCase()}r(Ki,"feedbackSearchHaystack");function Qn(u,m,h){const v=String(m||"").trim().toLowerCase().
split(/\s+/).filter(Boolean);if(!v.length)return!0;const _=Ki(u,h);return v.every(M=>_.includes(M))}
r(Qn,"feedbackMatchesQuery");function ki(u,m){const h=u.status||"new";return m==="all"||(m==="unreso\
lved"?["new","in_review","replied"].includes(h):h===m)}r(ki,"feedbackMatchesStatus");function jn(){const u=get(
"fb-list"),m=get("fb-empty"),h=get("fb-summarize-btn");if(!u)return;const v=get("fb-search")?get("fb\
-search").value:"",_=typeof Bt!="undefined"&&Array.isArray(Bt)?Bt:[],M=new Map(_.map(E=>[String(E.public_id||
E.id||""),E]));let A=0;u.querySelectorAll("[data-feedback-id]").forEach(E=>{const N=M.get(E.dataset.
feedbackId||""),D=!N||Qn(N,v,!1);E.hidden=!D,D&&A++});const L=typeof pn!="undefined"&&pn;m&&m.classList.
toggle("hidden",L||A!==0),h&&(h.disabled=A===0)}r(jn,"filterUserFeedback");function _n(){const u=get(
"fb-admin-list"),m=get("fb-admin-empty"),h=get("fb-admin-summarize-btn");if(!u)return;const v=get("f\
b-admin-status-filter")?get("fb-admin-status-filter").value:"all",_=get("fb-admin-search")?get("fb-a\
dmin-search").value:"",M=typeof Bt!="undefined"&&Array.isArray(Bt)?Bt:[],A=new Map(M.map(E=>[String(
E.public_id||E.id||""),E]));let L=0;u.querySelectorAll("[data-feedback-status]").forEach(E=>{const N=A.
get(E.dataset.feedbackId||""),D=N?ki(N,v):v==="all"||(v==="unresolved"?["new","in_review","replied"].
includes(E.dataset.feedbackStatus):E.dataset.feedbackStatus===v),Y=!N||Qn(N,_,!0),X=D&&Y;E.hidden=!X,
X&&L++}),m&&m.classList.toggle("hidden",L!==0),h&&(h.disabled=L===0)}r(_n,"filterAdminFeedback");function Xi(u,m){
const h=[`# \u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u4E00\u89A7\uFF08${u.length}\u4EF6\uFF09`,""];
return u.forEach((v,_)=>{const M=String(v.public_id||v.id||""),A=v.status==="resolved_unreleased"?"r\
esolved\uFF08non-released\uFF09":v.status||"new";h.push(`## ${_+1}. ${v.title||"No Title"}`),h.push(
`- ID: ${M}`),h.push(`- \u30B9\u30C6\u30FC\u30BF\u30B9: ${A}`),v.created_at&&h.push(`- \u4F5C\u6210\u65E5\u6642: ${v.
created_at}`);const L=Array.isArray(v.images)?v.images:[];L.length&&h.push(`- \u6DFB\u4ED8\u753B\u50CF: ${L.
map(N=>`feedback_${M}_${N}`).join(", ")}`),h.push("","### \u672C\u6587",String(v.message||""),"");const E=Array.
isArray(v.replies)?v.replies:[];E.length&&(h.push("### \u8FD4\u4FE1",""),E.forEach((N,D)=>{const Y=N.
role==="admin"?m&&N.author?`\u7BA1\u7406\u8005 (${N.author})`:"\u7BA1\u7406\u8005":m?"\u9001\u4FE1\u8005":
"\u3042\u306A\u305F";h.push(`#### \u8FD4\u4FE1 ${D+1}\uFF08${Y}${N.created_at?` / ${N.created_at}`:""}\
\uFF09`);const X=Array.isArray(N.images)?N.images:[];X.length&&h.push(`- \u6DFB\u4ED8\u753B\u50CF: ${X.
map(ce=>`feedback_${M}_reply_${N.id}_${ce}`).join(", ")}`),h.push("",String(N.message||""),"")}))}),
h.join(`
`)}r(Xi,"buildFeedbackSummaryMarkdown");function Yi(u){const m=String(u||"").split(".").pop().toLowerCase();
return m==="png"?"image/png":m==="jpg"||m==="jpeg"?"image/jpeg":m==="webp"?"image/webp":m==="gif"?"i\
mage/gif":"application/octet-stream"}r(Yi,"feedbackImageMimeFromName");async function _i(u,m){const h=u&&
get("fb-admin-status-filter")?get("fb-admin-status-filter").value:"all",v=u?get("fb-admin-search")?get(
"fb-admin-search").value:"":get("fb-search")?get("fb-search").value:"",M=(typeof Bt!="undefined"&&Array.
isArray(Bt)?Bt:[]).filter(L=>(!u||ki(L,h))&&Qn(L,v,u));if(!M.length){showToast("\u8981\u7D04\u5BFE\u8C61\u306E\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u304C\u3042\u308A\u307E\u305B\u3093",
"error",!0);return}const A=m?m.innerHTML:"";m&&(m.disabled=!0,m.innerHTML='<i class="fas fa-spinner \
fa-spin mr-1"></i>\u6E96\u5099\u4E2D...');try{const L=new Date,E=r(fe=>String(fe).padStart(2,"0"),"p\
ad"),N=`${L.getFullYear()}${E(L.getMonth()+1)}${E(L.getDate())}_${E(L.getHours())}${E(L.getMinutes())}${E(
L.getSeconds())}`,D=Xi(M,u),Y=new File([D],`feedback_summary_${N}.md`,{type:"text/markdown;charset=u\
tf-8",lastModified:Date.now()}),X=[];M.forEach(fe=>{const ye=String(fe.public_id||fe.id||"");ye&&((Array.
isArray(fe.images)?fe.images:[]).forEach(De=>{X.push({url:`/api/feedback/${encodeURIComponent(ye)}/i\
mages/${encodeURIComponent(De)}`,filename:`feedback_${ye}_${De}`})}),(Array.isArray(fe.replies)?fe.replies:
[]).forEach(De=>{!De||!De.id||(Array.isArray(De.images)?De.images:[]).forEach(Ke=>{X.push({url:`/api\
/feedback/${encodeURIComponent(ye)}/replies/${encodeURIComponent(De.id)}/images/${encodeURIComponent(
Ke)}`,filename:`feedback_${ye}_reply_${De.id}_${Ke}`})})}))});const ce=[];let se=0;for(const fe of X)
try{const ye=await apiFetch(fe.url);if(!ye.ok){se++;continue}const De=ye.headers?ye.headers.get("con\
tent-type"):null,Ke=De&&De.startsWith("image/")?De:Yi(fe.filename),gt=await ye.arrayBuffer();ce.push(
new File([gt],fe.filename,{type:Ke,lastModified:Date.now()}))}catch{se++}const ge=ce.length?Vi:Ji,Z=get(
"prompt-input");if(Z){const fe=Z.value||"";Z.value=fe.trim()?`${fe.trimEnd()}

${ge}`:ge,Z.dispatchEvent(new Event("input",{bubbles:!0}))}typeof at=="function"&&at();const ve=[Y,...ce];
if(await handleFiles(ve,{openModal:!1}),Z)try{Z.focus()}catch{}const le=ce.length?`\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\uFF08${M.
length}\u4EF6\u30FB\u753B\u50CF${ce.length}\u679A\uFF09`:`\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\uFF08${M.
length}\u4EF6\uFF09`;se>0?showToast(`${le}\u3092\u30C1\u30E3\u30C3\u30C8\u306B\u6DFB\u4ED8\u3057\u307E\u3057\u305F\uFF08\u753B\u50CF${se}\
\u679A\u306E\u53D6\u5F97\u306B\u5931\u6557\uFF09\u3002\u5185\u5BB9\u3092\u78BA\u8A8D\u3057\u3066\u9001\u4FE1\u3057\u3066\u304F\u3060\u3055\u3044\u3002`,
"info"):showToast(`${le}\u3092\u30C1\u30E3\u30C3\u30C8\u306B\u6DFB\u4ED8\u3057\u307E\u3057\u305F\u3002\u5185\u5BB9\u3092\u78BA\u8A8D\u3057\u3066\u9001\u4FE1\u3057\u3066\u304F\u3060\u3055\u3044\u3002`,
"success")}catch(L){console.error("[FeedbackSummary] failed:",L),showToast("\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u306E\u8981\u7D04\u6E96\u5099\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}finally{m&&(m.innerHTML=A,m.disabled=!1),jn(),_n()}}r(_i,"prepareFeedbackSummaryInChat"),
get("fb-search")&&(get("fb-search").oninput=jn),get("fb-summarize-btn")&&(get("fb-summarize-btn").onclick=
()=>_i(!1,get("fb-summarize-btn"))),get("fb-admin-status-filter")&&(get("fb-admin-status-filter").onchange=
_n),get("fb-admin-search")&&(get("fb-admin-search").oninput=_n),get("fb-admin-summarize-btn")&&(get(
"fb-admin-summarize-btn").onclick=()=>_i(!0,get("fb-admin-summarize-btn")));let Zn=0,Si=!1;function Ci(u,m=3){
const h=[{meta:52,title:68,body1:96,body2:74},{meta:46,title:60,body1:92,body2:64},{meta:58,title:74,
body1:98,body2:80}];return Array.from({length:m},(v,_)=>{const M=h[_%h.length],A=u?'<div class="fb-s\
keleton-actions"><div class="fb-skeleton-pill fb-skeleton-shimmer" style="width:6rem"></div><div cla\
ss="fb-skeleton-pill fb-skeleton-shimmer" style="width:4.5rem"></div><div class="fb-skeleton-pill fb\
-skeleton-shimmer" style="width:3rem"></div></div>':'<div class="fb-skeleton-line fb-skeleton-meta f\
b-skeleton-shimmer" style="width:28%"></div>';return`<div class="fb-skeleton-item" aria-hidden="true\
"><div class="fb-skeleton-line fb-skeleton-meta fb-skeleton-shimmer" style="width:${M.meta}%"></div>\
<div class="fb-skeleton-line fb-skeleton-title fb-skeleton-shimmer" style="width:${M.title}%"></div>\
<div class="fb-skeleton-line fb-skeleton-body fb-skeleton-shimmer" style="width:${M.body1}%"></div><\
div class="fb-skeleton-line fb-skeleton-body fb-skeleton-shimmer" style="width:${M.body2}%"></div>${A}\
</div>`}).join("")}r(Ci,"buildFeedbackSkeletonHtml");function Qi(){const u=get("fb-list"),m=get("fb-\
empty"),h=get("fb-summarize-btn"),v=get("fb-admin-panel"),_=get("fb-admin-list"),M=get("fb-admin-emp\
ty"),A=get("fb-admin-summarize-btn");pn||!!(v&&!v.classList.contains("hidden"))?(M&&M.classList.add(
"hidden"),A&&(A.disabled=!0),_&&(_.setAttribute("aria-busy","true"),_.innerHTML=Ci(!0)),m&&m.classList.
add("hidden")):(m&&m.classList.add("hidden"),h&&(h.disabled=!0),u&&(u.setAttribute("aria-busy","true"),
u.innerHTML=Ci(!1)))}r(Qi,"renderFeedbackLoadingSkeleton");function Zi(u){if(!u)return;u.innerHTML="";
const m=document.createElement("div");m.className="p-2 rounded border border-gray-700 bg-gray-800/50\
 flex items-center justify-between gap-2 text-xs text-gray-300";const h=document.createElement("span");
h.textContent="\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u4E00\u89A7\u306E\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002";
const v=document.createElement("button");v.type="button",v.className="bg-gray-700 hover:bg-gray-600 \
text-white px-2 py-1 rounded text-xs shrink-0",v.textContent="\u518D\u8AAD\u307F\u8FBC\u307F",v.onclick=
()=>fn(),m.appendChild(h),m.appendChild(v),u.appendChild(m)}r(Zi,"renderFeedbackLoadError");async function fn(){
const u=++Zn,m=get("fb-list"),h=get("fb-admin-panel"),v=get("fb-admin-list"),_=!Si||(!m||!m.querySelector(
"[data-feedback-id]"))&&(!v||!v.querySelector("[data-feedback-id]"));_?Qi():(m&&m.setAttribute("aria\
-busy","true"),v&&v.setAttribute("aria-busy","true"));let M;try{const L=await apiFetch("/api/feedbac\
k?all=1");if(!L.ok)throw new Error(`HTTP ${L.status}`);M=await L.json()}catch(L){if(u!==Zn)return;if(console.
error("[feedback] load failed",L&&L.message?L.message:L),m&&m.setAttribute("aria-busy","false"),v&&v.
setAttribute("aria-busy","false"),_){const E=pn||!!(h&&!h.classList.contains("hidden"));Zi(E?v:m)}return}
if(u!==Zn)return;Yn.forEach(L=>L.clear()),Yn=[],Bt=Array.isArray(M.items)?M.items:[],pn=!!M.is_admin,
Si=!0;const A=get("fb-mine-controls");A&&A.classList.toggle("hidden",pn),m&&(m.setAttribute("aria-bu\
sy","false"),m.innerHTML="",(M.items||[]).filter(L=>!M.is_admin||L.user_id===void 0||L.user_id===null||
!0).forEach(L=>{if(M.is_admin)return;const E=document.createElement("div");E.className="p-2 rounded \
border border-gray-700 bg-gray-800/50",L.public_id?E.dataset.feedbackId=String(L.public_id):L.id!==void 0&&
L.id!==null&&(E.dataset.feedbackId=String(L.id)),E.innerHTML=`<div class="text-[11px] text-gray-400"\
>ID: <span class="select-all font-mono">${escapeHtml(L.public_id||"")}</span> / ${L.created_at}</div\
><div class="font-bold text-sm">${escapeHtml(L.title||"No Title")}</div><div class="text-sm whitespa\
ce-pre-wrap">${escapeHtml(L.message)}</div><div class="text-[11px] text-gray-400 mt-1">Status: ${escapeHtml(
L.status==="resolved_unreleased"?"resolved\uFF08non-released\uFF09":L.status)}</div>${L.image_count?
`<div class="text-[11px] text-gray-400 mt-1">\u6DFB\u4ED8\u753B\u50CF: ${L.image_count}\u679A</div>`:
""}${vi(L,!1)}${wi()}<div class="mt-2"><button type="button" class="fb-delete bg-red-700 hover:bg-re\
d-600 text-white px-2 py-1 rounded text-[10px]">\u524A\u9664</button></div>`;const N=E.querySelector(
".fb-delete");N&&(N.onclick=()=>yi(L.public_id)),xi(L,E),m.appendChild(E)})),jn(),h&&v&&(v.setAttribute(
"aria-busy","false"),M.is_admin?(h.classList.remove("hidden"),v.innerHTML="",(M.items||[]).forEach(L=>{
const E=document.createElement("div");E.className="p-2 rounded border border-gray-700 bg-gray-800/50\
 space-y-2",E.dataset.feedbackStatus=L.status||"new",L.public_id?E.dataset.feedbackId=String(L.public_id):
L.id!==void 0&&L.id!==null&&(E.dataset.feedbackId=String(L.id)),E.innerHTML=`
                                <div class="text-[11px] text-gray-400">ID: <span class="select-all f\
ont-mono">${escapeHtml(L.public_id||"")}</span> / ${L.agent_name?`agent:${escapeHtml(L.agent_name)}`:
`user:${L.user_id}`} / ${L.created_at}${L.handled_by?` / \u5BFE\u5FDC: ${escapeHtml(L.handled_by)}`:
""}</div>
                                <div class="font-bold text-sm">${escapeHtml(L.title||"No Title")}</d\
iv>
                                <div class="text-sm whitespace-pre-wrap">${escapeHtml(L.message)}</d\
iv>
                                ${[L.log_file&&`\u64CD\u4F5C\u30ED\u30B0: ${L.log_file}`,L.chat_file&&
`\u30C1\u30E3\u30C3\u30C8\u306E\u30B3\u30D4\u30FC: ${L.chat_file}`,L.image_dir&&`\u6DFB\u4ED8\u753B\u50CF\uFF08${L.
image_count}\u679A\uFF09: ${L.image_dir}`].filter(Boolean).map(X=>`<div class="text-[11px] text-ambe\
r-300">${escapeHtml(X)}</div>`).join("")}
                                <div class="flex items-center gap-2">
                                    <select class="fb-status bg-gray-900 border border-gray-700 roun\
ded px-2 py-1 text-xs text-white">
                                        <option value="new">new</option>
                                        <option value="in_review">in_review</option>
                                        <option value="replied">replied</option>
                                        <option value="rejected">rejected</option>
                                        <option value="resolved">resolved</option>
                                        <option value="resolved_unreleased">resolved\uFF08non-released\uFF09</\
option>
                                    </select>
                                    <button class="fb-save bg-blue-600 hover:bg-blue-500 text-white \
px-3 py-1 rounded text-xs">\u72B6\u614B\u3092\u4FDD\u5B58</button>
                                    <button type="button" class="fb-delete bg-red-700 hover:bg-red-6\
00 text-white px-3 py-1 rounded text-xs">\u524A\u9664</button>
                                </div>
                                ${vi(L,!0)}
                                ${wi()}
                            `;const N=E.querySelector(".fb-status");N&&(N.value=L.status||"new");const D=E.
querySelector(".fb-save");D&&(D.onclick=async()=>{const X=N?N.value:"new";await apiFetch(`/api/feedb\
ack/${L.public_id}/update`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(
{status:X})}),fn()});const Y=E.querySelector(".fb-delete");Y&&(Y.onclick=()=>yi(L.public_id)),xi(L,E),
v.appendChild(E)}),_n()):h.classList.add("hidden"))}r(fn,"loadFeedback"),window.setupTOTP=async()=>{
const m=await(await apiFetch("/api/2fa/totp/setup",{method:"POST"})).json();get("totp-qr").src=m.qr_image,
get("totp-secret-disp").innerText=m.secret,get("totp-setup-area").classList.remove("hidden")},window.
enableTOTP=async()=>{const u=get("totp-verify-code").value;if(!u)return;(await apiFetch("/api/2fa/to\
tp/enable",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({code:u})})).
ok?(showToast("TOTP\u304C\u6709\u52B9\u306B\u306A\u308A\u307E\u3057\u305F","success"),get("totp-setu\
p-area").classList.add("hidden"),get("totp-verify-code").value="",openSettingsModal()):showToast("\u8A8D\u8A3C\
\u30B3\u30FC\u30C9\u304C\u6B63\u3057\u304F\u3042\u308A\u307E\u305B\u3093","error",!0)},window.registerWebAuthn=
async()=>{const u=get("register-webauthn-btn"),m=get("webauthn-name"),h=m?String(m.value||"").trim():
"";try{u&&(u.disabled=!0);const v=await apiFetch("/api/2fa/webauthn/register/options",{method:"POST"}),
_=await v.json();if(!v.ok){showToast(_.error||"\u30D1\u30B9\u30AD\u30FC\u767B\u9332\u306E\u6E96\u5099\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0);return}const A=await(await ensureWebAuthnJson()).create({publicKey:_}),L=await apiFetch(
"/api/2fa/webauthn/register/verify",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.
stringify(Object.assign({},A,{name:h}))}),E=await L.json().catch(()=>({}));L.ok?(m&&(m.value=""),showToast(
"\u30D1\u30B9\u30AD\u30FC\u3092\u767B\u9332\u3057\u307E\u3057\u305F","success"),openSettingsModal()):
showToast(E.error||"\u30D1\u30B9\u30AD\u30FC\u767B\u9332\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}catch(v){showToast(`WebAuthn Error: ${v}`,"error",!0)}finally{u&&(u.disabled=!1)}},window.
removeWebAuthnCredential=async u=>{if(!u||!confirm("\u3053\u306E\u30D1\u30B9\u30AD\u30FC\u3092\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F"))
return;const m=await apiFetch("/api/2fa/webauthn/remove",{method:"POST",headers:{"Content-Type":"app\
lication/json"},body:JSON.stringify({id:u})}),h=await m.json().catch(()=>({}));if(m.ok){showToast("\u30D1\
\u30B9\u30AD\u30FC\u3092\u524A\u9664\u3057\u307E\u3057\u305F","success"),openSettingsModal();return}
showToast(h.error||"\u30D1\u30B9\u30AD\u30FC\u524A\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)},get("delete-account-btn")&&(get("delete-account-btn").onclick=async()=>{if(!confirm(`\u672C\u5F53\
\u306B\u30A2\u30AB\u30A6\u30F3\u30C8\u3092\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F
\u3053\u306E\u64CD\u4F5C\u306F\u53D6\u308A\u6D88\u305B\u307E\u305B\u3093\u3002`))return;let u;try{u=
await apiFetch(CHAT_CONFIG.urls.deleteAccount,{method:"POST"})}catch{showToast("\u901A\u4FE1\u30A8\u30E9\u30FC\u304C\u767A\u751F\u3057\u307E\u3057\u305F\u3002\u6642\u9593\u3092\u304A\u3044\u3066\u518D\
\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044\u3002","error",!0);return}if(u.ok){location.href="/";
return}let m={};try{m=await u.json()}catch{}if(m&&m.error==="turnstile_required"){showToast("\u30A2\u30AB\u30A6\u30F3\u30C8\u3092\u524A\
\u9664\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\u3002\u3057\u3070\u3089\u304F\u5F85\u3063\u3066\u304B\u3089\u518D\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044\u3002",
"error",!0);return}showToast(m.error||"\u30A2\u30AB\u30A6\u30F3\u30C8\u3092\u524A\u9664\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\u3002\u6642\u9593\u3092\u304A\u3044\u3066\u518D\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044\u3002",
"error",!0)}),get("prompt-input").onkeydown=u=>{if(u.isComposing)return;const m=get("prompt-input");
if(slashSuggestionsVisible){const h=get("slash-command-suggestions");if(u.key==="ArrowDown"){u.preventDefault(),
slashSelectedIndex=Math.min(slashSelectedIndex+1,visibleSlashCommands(lastSlashFilter||"").length-1),
showSlashCommandSuggestions(slashCommandSuggestionFilter(extractSlashCommandToken(m.value),m.value));
return}if(u.key==="ArrowUp"){u.preventDefault(),slashSelectedIndex=Math.max(slashSelectedIndex-1,0),
showSlashCommandSuggestions(slashCommandSuggestionFilter(extractSlashCommandToken(m.value),m.value));
return}if(u.key==="Enter"){u.preventDefault();const v=visibleSlashCommands(slashCommandSuggestionFilter(
extractSlashCommandToken(m.value),m.value));v[slashSelectedIndex]?selectSlashCommand(v[slashSelectedIndex].
id):v.length>0&&selectSlashCommand(v[0].id);return}if(u.key==="Escape"){u.preventDefault(),hideSlashCommandSuggestions();
return}}if(skillSuggestionsVisible){const h=m.value.trim();if(u.key==="ArrowDown"){u.preventDefault(),
skillSelectedIndex=skillSelectedIndex+1,showSkillSuggestions(h.substring(1));return}if(u.key==="Arro\
wUp"){u.preventDefault(),skillSelectedIndex=Math.max(skillSelectedIndex-1,0),showSkillSuggestions(h.
substring(1));return}if(u.key==="Enter"){u.preventDefault();const v=h.substring(1).toLowerCase(),_=loadedSkills.
filter(M=>M.name.toLowerCase().includes(v)||M.description&&M.description.toLowerCase().includes(v));
_[skillSelectedIndex]?selectSkillSuggestion(_[skillSelectedIndex]):_.length>0&&selectSkillSuggestion(
_[0]);return}if(u.key==="Escape"){u.preventDefault(),hideSkillSuggestions();return}}if(u.key==="Esca\
pe"&&pendingSlashCommand){u.preventDefault(),hidePendingSlashCommandIndicator();return}if(u.key==="E\
scape"&&Qt){u.preventDefault(),On(!1,{focus:!0});return}u.key==="ArrowUp"&&(m.selectionStart===0||u.
ctrlKey)?promptHistory.length>0&&(historyIndex===-1&&(tempPrompt=m.value),historyIndex<promptHistory.
length-1&&(u.preventDefault(),historyIndex++,m.value=promptHistory[historyIndex],m.dispatchEvent(new Event(
"input")))):u.key==="ArrowDown"&&(m.selectionEnd===m.value.length||u.ctrlKey)&&historyIndex>-1&&(u.preventDefault(),
historyIndex--,historyIndex===-1?m.value=tempPrompt:m.value=promptHistory[historyIndex],m.dispatchEvent(
new Event("input"))),enterToSend?u.key==="Enter"&&!u.shiftKey&&(u.preventDefault(),sendMessage()):(u.
metaKey||u.ctrlKey)&&u.key==="Enter"&&(u.preventDefault(),sendMessage())};let Qt=!1,Sn=null,Cn=0;function es(){
try{return!!(window.matchMedia&&window.matchMedia("(prefers-reduced-motion: reduce)").matches)}catch{
return!1}}r(es,"prefersReducedPromptMotion");function Li(u){const m=get("prompt-expand-btn");if(!m)return;
const h=u?"\u5165\u529B\u6B04\u3092\u5143\u306B\u623B\u3059":"\u5165\u529B\u6B04\u3092\u62E1\u5927";
m.setAttribute("aria-expanded",u?"true":"false"),m.setAttribute("title",h),m.setAttribute("aria-labe\
l",h);const v=m.querySelector("i");v&&(v.classList.toggle("fa-expand-alt",!u),v.classList.toggle("fa\
-compress-alt",u))}r(Li,"syncPromptExpandButton");function On(u,{focus:m=!1,immediate:h=!1}={}){const v=!!u,
_=document.body,M=get("prompt-expand-backdrop"),A=get("prompt-input");Sn!==null&&(clearTimeout(Sn),Sn=
null),Cn&&(cancelAnimationFrame(Cn),Cn=0);const L=!!(h||es());if(v){if(Qt=!0,Li(!0),M&&(M.classList.
remove("hidden"),M.setAttribute("aria-hidden","false")),_){_.classList.remove("prompt-expanded-closi\
ng");const D=_.classList.contains("prompt-expanded");D||(_.classList.remove("prompt-expanded-open"),
_.classList.add("prompt-expanded")),L||D?_.classList.add("prompt-expanded-open"):(_.offsetWidth,Cn=requestAnimationFrame(
()=>{Cn=0,Qt&&document.body&&document.body.classList.add("prompt-expanded-open")}))}if(A&&(A.style.height=
"",m))try{A.focus()}catch{}return}const E=Qt||!!(_&&_.classList.contains("prompt-expanded"));Qt=!1,Li(
!1);const N=r(()=>{document.body&&document.body.classList.remove("prompt-expanded","prompt-expanded-\
open","prompt-expanded-closing");const D=get("prompt-expand-backdrop");D&&(D.classList.add("hidden"),
D.setAttribute("aria-hidden","true"));const Y=get("prompt-input");if(Y&&(Y.style.height="auto",Y.style.
height=Y.scrollHeight+"px",m))try{Y.focus()}catch{}},"finishClose");if(!E||L){N();return}_&&(_.classList.
remove("prompt-expanded-open"),_.classList.add("prompt-expanded-closing")),Sn=setTimeout(()=>{Sn=null,
N()},220)}r(On,"setPromptExpanded"),window.setPromptExpanded=On;const ei=get("prompt-expand-btn");ei&&
(ei.addEventListener("mousedown",u=>{u.preventDefault()}),ei.addEventListener("click",()=>{On(!Qt,{focus:!0})}));
const Ti=get("prompt-expand-backdrop");if(Ti&&Ti.addEventListener("click",()=>{Qt&&On(!1)}),get("pro\
mpt-input")&&(get("prompt-input").addEventListener("input",function(){Qt||(this.style.height="auto",
this.style.height=this.scrollHeight+"px"),schedulePromptTokenEstimate(),codingModeEnabled&&syncCodingModeUi(
!0,{persist:!1});const u=this.value.trim();if(pendingSlashCommand)skillSuggestionsVisible&&hideSkillSuggestions(),
slashSuggestionsVisible&&hideSlashCommandSuggestions(),lastSlashFilter=null;else if(u.startsWith("@")){
const m=u.substring(1);showSkillSuggestions(m),slashSuggestionsVisible&&hideSlashCommandSuggestions(),
lastSlashFilter=null}else if(u.startsWith("/")){const m=slashCommandSuggestionFilter(extractSlashCommandToken(
u),this.value);(!slashSuggestionsVisible||m!==lastSlashFilter)&&(lastSlashFilter=m,showSlashCommandSuggestions(
m)),skillSuggestionsVisible&&hideSkillSuggestions()}else skillSuggestionsVisible&&hideSkillSuggestions(),
slashSuggestionsVisible&&hideSlashCommandSuggestions(),lastSlashFilter=null}),get("prompt-input").addEventListener(
"blur",()=>{setTimeout(()=>{slashSuggestionsVisible&&hideSlashCommandSuggestions(),skillSuggestionsVisible&&
hideSkillSuggestions()},150)})),get("cancel-edit-btn")&&(get("cancel-edit-btn").onclick=cancelEdit),
updatePromptPlaceholder(),aiSettingsConversation.length>0&&(pendingSlashCommand="settings",showPendingSlashCommandIndicator(
"settings")),get("search-box")&&(get("search-box").addEventListener("input",u=>{const m=get("search-\
box");if(m&&isUserInitiatedSearchInput(u))markThreadSearchUserEdited(m);else if(m&&!m.dataset.userEdited){
discardAutofilledThreadSearch("cleared-autofill-search-box-input");return}if(isSettingsModalOpen()){
snapshotSidebarHistory("ignore-search-input-settings-open");return}clearTimeout(searchTimeout),searchTimeout=
setTimeout(()=>{loadThreads(!1)},300)}),hardenThreadSearchInputs()),get("mobile-new-chat-btn")&&(get(
"mobile-new-chat-btn").onclick=()=>startNewChat()),get("sts-mic-btn")&&(get("sts-mic-btn").onclick=()=>{
isStsModel()&&get("mic-btn").click()}),get("sts-cancel-btn")&&(get("sts-cancel-btn").onclick=()=>{isStsModel()&&
Ii()}),get("voice-only-cancel-btn")&&(get("voice-only-cancel-btn").onclick=()=>{isStsModel()&&Ii()}),
get("sts-stop-btn")&&(get("sts-stop-btn").onclick=()=>{isStsModel()&&typeof Ft!="undefined"&&Ft.isActive()&&
Ft.stop()}),get("prompt-input")&&get("prompt-input").addEventListener("paste",async u=>{const m=(u.clipboardData||
window.clipboardData).items,h=[];for(let v=0;v<m.length;v++)if(m[v].kind==="file"){const _=m[v].getAsFile();
_&&h.push(_)}h.length>0&&(u.preventDefault(),await handleFiles(h,{openModal:!1}))}),get("rich-paste-\
btn")&&(get("rich-paste-btn").onclick=()=>openRichPasteModal()),get("rich-paste-modal-close")&&(get(
"rich-paste-modal-close").onclick=()=>closeRichPasteModal()),get("rich-paste-close-btn")&&(get("rich\
-paste-close-btn").onclick=()=>closeRichPasteModal()),get("rich-paste-focus-btn")&&(get("rich-paste-\
focus-btn").onclick=()=>focusRichPasteEditor()),get("rich-paste-clear-btn")&&(get("rich-paste-clear-\
btn").onclick=()=>clearRichPasteEditor(!0)),get("rich-paste-preview-btn")&&(get("rich-paste-preview-\
btn").onclick=()=>openRichPastePreviewTab()),get("rich-paste-send-btn")&&(get("rich-paste-send-btn").
onclick=()=>sendRichPasteToModel()),get("rich-paste-send-server-btn")&&(get("rich-paste-send-server-\
btn").onclick=()=>sendRichPasteToModel({serverSide:!0})),get("rich-paste-import-btn")&&(get("rich-pa\
ste-import-btn").onclick=async()=>{try{await readClipboardRichContent()||showToast("\u30AF\u30EA\u30C3\u30D7\u30DC\u30FC\u30C9\u306B\u30EA\u30C3\u30C1\u30C6\u30AD\u30B9\u30C8\u304C\
\u898B\u3064\u304B\u308A\u307E\u305B\u3093\u3067\u3057\u305F\u3002Ctrl+V \u3067\u8CBC\u308A\u4ED8\u3051\u3066\u304F\u3060\u3055\u3044\u3002",
"warning",!0)}catch(u){const m=u&&u.message?u.message:"\u30AF\u30EA\u30C3\u30D7\u30DC\u30FC\u30C9\u306E\u53D6\u308A\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F";
showToast(m,"error",!0)}}),get("rich-paste-prompt")&&get("rich-paste-prompt").addEventListener("inpu\
t",()=>{richPastePromptPreferenceSyncing||queueRichPastePromptPreferenceSave()}),get("rich-paste-use\
-default")&&get("rich-paste-use-default").addEventListener("change",()=>{richPastePromptPreferenceSyncing||
queueRichPastePromptPreferenceSave()}),get("rich-paste-capture")){const u=get("rich-paste-capture");
u.addEventListener("paste",async m=>{const h=m.clipboardData||window.clipboardData;if(h){m.preventDefault();
try{await ingestRichPasteClipboardData(h)||showToast("\u30AF\u30EA\u30C3\u30D7\u30DC\u30FC\u30C9\u306B\u8CBC\u308A\u4ED8\u3051\u53EF\u80FD\u306A\u5185\u5BB9\u304C\u3042\u308A\u307E\u305B\u3093\u3067\u3057\u305F",
"warning",!0),updateRichPasteStatus()}catch{showToast("\u8CBC\u308A\u4ED8\u3051\u306E\u53D6\u308A\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}}}),u.addEventListener("input",()=>{u.value=""})}get("chat-container").addEventListener(
"click",u=>{const m=u.target.closest("img.chat-image"),h=m?m.dataset.viewerSrc||m.currentSrc||m.src:
"";m&&h&&(u.preventDefault(),openImageViewer(h,".chat-image",m))});const Ln=document.querySelector("\
.viewer-content");Ln&&(Ln.addEventListener("touchstart",onViewerTouchStart,{passive:!1}),Ln.addEventListener(
"touchmove",onViewerTouchMove,{passive:!1}),Ln.addEventListener("touchend",onViewerTouchEnd),Ln.addEventListener(
"touchcancel",onViewerTouchEnd)),get("image-viewer").addEventListener("click",u=>{if(suppressViewerCloseClick){
suppressViewerCloseClick=!1;return}(u.target.id==="image-viewer"||u.target.classList.contains("viewe\
r-content"))&&closeImageViewer()}),get("file-viewer").addEventListener("click",u=>{u.target.id==="fi\
le-viewer"&&closeFileViewer()}),document.addEventListener("keydown",u=>{u.key==="Escape"&&closeImageViewer()});
let Lt,Nn=[],ti=!1,Rn=null,mn=null,sn=null,Tn=null,ni=0,Bn=!1,Mn=null,gn=null,Zt=null,An=null,Fn=null,
an=null,Dn=null,Hn=null;function Mi(){const u=get("mic-waveform");if(!u)return[];if(Array.isArray(Dn)&&
Dn.length)return Dn;u.innerHTML="";const m=[];for(let h=0;h<24;h++){const v=document.createElement("\
span");v.className="block rounded-full",v.style.background="rgba(252, 165, 165, 0.92)",v.style.width=
"2px",v.style.transition="height 75ms linear, opacity 75ms linear",v.style.height="2px",v.style.opacity=
"0.4",m.push(v),u.appendChild(v)}return Dn=m,m}r(Mi,"ensureMicWaveformBars");function on(u,m="hidden"){
const h=get("mic-recording-indicator"),v=get("mic-recording-text");if(h){if(Hn&&(clearTimeout(Hn),Hn=
null),m==="hidden"){h.classList.add("hidden");return}v&&u&&(v.innerText=u),h.classList.remove("hidde\
n"),m==="recording"?h.style.color="rgb(252 165 165)":m==="processing"?h.style.color="rgb(253 224 71)":
h.style.color="rgb(209 213 219)"}}r(on,"setMicRecordingIndicator");function Ai(){Mi().forEach(m=>{m.
style.height="2px",m.style.opacity="0.35"})}r(Ai,"resetMicWaveformBars");function hn(){if(Fn&&(cancelAnimationFrame(
Fn),Fn=null),An){try{An.disconnect()}catch{}An=null}if(gn){try{gn.close()}catch{}gn=null}Zt=null,an=
null,Ai()}r(hn,"stopMicWaveform");function ts(u){hn();const m=Mi();if(!m.length)return;const h=window.
AudioContext||window.webkitAudioContext;if(!h)return;try{gn=new h,Zt=gn.createAnalyser(),Zt.fftSize=
256,Zt.smoothingTimeConstant=0,An=gn.createMediaStreamSource(u),An.connect(Zt),an=new Uint8Array(Zt.
frequencyBinCount)}catch{hn();return}const v=r(()=>{if(!Zt||!an)return;Zt.getByteFrequencyData(an);const _=Math.
max(1,Math.floor(an.length/m.length));for(let M=0;M<m.length;M++){const L=(an[Math.min(an.length-1,M*
_)]||0)/255,E=Math.max(2,Math.round(2+L*10));m[M].style.height=`${E}px`,m[M].style.opacity=`${.35+L*
.65}`}Fn=requestAnimationFrame(v)},"render");v()}r(ts,"startMicWaveform");function qn(){if(Rn&&(clearInterval(
Rn),Rn=null),Tn){try{Tn.disconnect()}catch{}Tn=null}if(mn){try{mn.close()}catch{}mn=null}sn=null}r(qn,
"stopSilenceMonitor");function ns(u){if(!isStsModel()||!stsOpt("sts-auto-send"))return;qn();const m=window.
AudioContext||window.webkitAudioContext;if(!m)return;mn=new m,sn=mn.createAnalyser(),sn.fftSize=2048,
Tn=mn.createMediaStreamSource(u),Tn.connect(sn);const h=new Uint8Array(sn.fftSize),v=getStsSilenceMs(),
_=.02;ni=0,Bn=!1,Rn=setInterval(()=>{if(!sn)return;sn.getByteTimeDomainData(h);let M=0;for(let L=0;L<
h.length;L++){const E=(h[L]-128)/128;M+=E*E}if(Math.sqrt(M/h.length)>_){Bn||(Bn=!0),ni=Date.now();return}
Bn&&Date.now()-ni>v&&Lt&&Lt.state==="recording"&&Lt.stop()},200)}r(ns,"startSilenceMonitor");const si=class si{constructor(m=24e3){
const h=window.AudioContext||window.webkitAudioContext;this.ctx=new h({sampleRate:m}),this.nextStartTime=
0,this.bufferDelay=.1,this.started=!1}async addChunk(m){if(!this.ctx)return;const h=atob(m),v=new Uint8Array(
h.length);for(let N=0;N<h.length;N++)v[N]=h.charCodeAt(N);const _=new Int16Array(v.buffer),M=new Float32Array(
_.length);for(let N=0;N<_.length;N++)M[N]=_[N]/32768;const A=this.ctx.createBuffer(1,M.length,this.ctx.
sampleRate);A.getChannelData(0).set(M),this.ctx.state==="suspended"&&await this.ctx.resume();const L=this.
ctx.createBufferSource();L.buffer=A,L.connect(this.ctx.destination),this.started||(this.nextStartTime=
this.ctx.currentTime+this.bufferDelay,this.started=!0);const E=Math.max(this.ctx.currentTime,this.nextStartTime);
L.start(E),this.nextStartTime=E+A.duration}stop(){this.ctx&&(this.ctx.close(),this.ctx=null)}};r(si,
"RealTimeAudioPlayer");let En=si;const ai=class ai{constructor(){this.active=!1,this.capturing=!1,this.
sessionId=null,this.abortCtrl=null,this.reader=null,this.audioCtx=null,this.processor=null,this.stream=
null,this.rtPlayer=null,this.rateIn=24e3,this.rateOut=24e3,this.userTranscript="",this.assistantTranscript=
"",this.assistantThought="",this.speechActive=!1,this.responseDoneCount=0,this.lastAudioAt=0,this.streamError=
null,this.saved=!1,this.saving=!1,this.stopping=!1,this.audioQueue=[],this.audioFlush=null,this.direct=
!1,this.ws=null,this.directReady=null,this.directUrl="",this.directToken="",this.directExpiresAt=0,this.
resumeHandle=null,this.directResumes=0,this.directSetup=null,this.directModel="",this.directTranscribe=
!1,this.directTranslate=!1,this.directThinking=!1,this.transcriptionMode="VERBATIM",this.assistantAudioChunks=
[],this.assistantAudioBytes=0,this.userRecorder=null,this.userAudioChunks=[],this.userRecorderDone=null,
this.userTurnBreak=!1,this.assistantTurnBreak=!1,this.userInterim="",this.goAwayNotified=!1}isActive(){
return this.active}async start(m={}){if(this.active)return;const h=!!(m&&m.textOnly);if(this.saving||
this.stopping){showToast("\u524D\u306E\u4F1A\u8A71\u3092\u51E6\u7406\u4E2D\u3067\u3059\u3002\u3057\u3070\u3089\u304F\u304A\u5F85\u3061\u304F\u3060\u3055\u3044\u3002",
"warning",!0);return}const v=get("model-select")?get("model-select").value:"";if(!isRealtimeSessionModel()){
showToast("\u3053\u306E\u30E2\u30C7\u30EB\u306F\u30EA\u30A2\u30EB\u30BF\u30A4\u30E0\u4F1A\u8A71\u306B\u5BFE\u5FDC\u3057\u3066\u3044\u307E\u305B\u3093",
"warning",!0);return}if(window.LiveChatTranscript&&window.LiveChatTranscript.reset(),!currentThreadId)
try{const L=await(await apiFetch(CHAT_CONFIG.urls.handleThreads,{method:"POST",headers:{"Content-Typ\
e":"application/json"},body:JSON.stringify({is_temporary:temporaryChatEnabled})})).json();currentThreadId=
L.id!==null&&L.id!==void 0?String(L.id):L.id,setTemporaryChatUiState(!!(L&&L.is_temporary)),setCurrentChatHeaderTitle(
L&&L.title),applyTemporaryChatRuntimeMeta(L||{}),ensureTemporaryChatHeartbeat(!0),history.pushState(
{},"","/c/"+L.id),get("welcome-screen").classList.add("hidden")}catch(A){showToast("\u30B9\u30EC\u30C3\u30C9\u306E\u4F5C\u6210\u306B\u5931\u6557\u3057\u307E\u3057\u305F: "+
A.message,"error",!0);return}const _={model:v,thread_id:currentThreadId,voice:get("sts-voice")?get("\
sts-voice").value:"",speed:get("sts-speed")?get("sts-speed").value:"",rate_in:get("sts-rate-in")?get(
"sts-rate-in").value:"",rate_out:get("sts-rate-out")?get("sts-rate-out").value:"",thinking_level:get(
"sts-thinking-level")?get("sts-thinking-level").value:"",include_thoughts:get("sts-include-thoughts")?
get("sts-include-thoughts").checked:!1,reasoning_effort:get("sts-reasoning-effort")?get("sts-reasoni\
ng-effort").value:"",target_lang:(isGeminiLiveTranslateModel()||v==="gpt-realtime-translate")&&get("\
sts-target-lang")?get("sts-target-lang").value:""};isXaiLiveTranscribeModel()&&get("sts-custom-vocab")&&
(_.custom_vocabulary=get("sts-custom-vocab").value.split(/[,、\n]/)),isGeminiLiveTranscribeModel()&&
(_.transcription_mode=get("sts-transcribe-mode")?get("sts-transcribe-mode").value:"VERBATIM",_.custom_vocabulary=
get("sts-custom-vocab")?get("sts-custom-vocab").value.split(/[,、\n]/).map(A=>A.trim()).filter(Boolean).
slice(0,1e3):[]),this.saved=!1,this.userTranscript="",this.assistantTranscript="",this.assistantThought=
"",this.responseDoneCount=0,this.lastAudioAt=0,this.streamError=null,this.rtPlayer=null,this.audioQueue=
[],this.audioFlush=null,this.assistantAudioChunks=[],this.assistantAudioBytes=0,this.userAudioChunks=
[],this.userTurnBreak=!1,this.assistantTurnBreak=!1,this.userInterim="",setStsStatus("\u63A5\u7D9A\u4E2D...",
!0);let M=!1;if(isGeminiLiveModel()&&(M=await this._tryStartDirect(_)),!M){try{const A=await apiFetch(
"/api/realtime/start",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(
_)}),L=await A.json().catch(()=>({}));if(!A.ok)throw new Error(L.error||"\u30BB\u30C3\u30B7\u30E7\u30F3\u958B\u59CB\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
this.sessionId=L.session_id,this.rateIn=L.rate_in||this.rateIn,this.rateOut=L.rate_out||this.rateOut}catch(A){
setStsStatus("\u63A5\u7D9A\u30A8\u30E9\u30FC",!1),showToast("\u30EA\u30A2\u30EB\u30BF\u30A4\u30E0\u30BB\u30C3\u30B7\u30E7\u30F3\u3092\u958B\u59CB\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F: "+
A.message,"error",!0);return}this.abortCtrl=new AbortController,this._openStream()}if(this.active=!0,
this.capturing=!1,h)setStsStatus("\u30E9\u30A4\u30D6\u63A5\u7D9A\u4E2D\uFF08\u30C6\u30AD\u30B9\u30C8/\u97F3\u58F0\uFF09",
!0);else{try{await this._startCapture(),this.capturing=!0}catch(A){setStsStatus("\u30DE\u30A4\u30AF\u30A8\u30E9\u30FC",
!1),showToast("\u30DE\u30A4\u30AF\u3092\u5229\u7528\u3067\u304D\u307E\u305B\u3093: "+A.message,"erro\
r",!0),this._cancel();return}get("mic-btn")&&(get("mic-btn").classList.remove("bg-gray-700"),get("mi\
c-btn").classList.add("bg-red-600","animate-pulse")),setStsStatus("\u8A71\u3057\u3066\u304F\u3060\u3055\u3044...",
!0)}}_buildDirectSetup(m){const h=m.model,v=this.directTranscribe,_=this.directTranslate,M={responseModalities:v?
["TEXT"]:["AUDIO"]},A={model:"models/"+h,generationConfig:M,sessionResumption:{}};return v?(A.inputAudioTranscription=
{mode:m.transcription_mode||"VERBATIM",languageCodes:[]},m.custom_vocabulary&&m.custom_vocabulary.length&&
(A.inputAudioTranscription.customVocabulary=m.custom_vocabulary)):(A.inputAudioTranscription={},A.outputAudioTranscription=
{},_?M.translationConfig={targetLanguageCode:normalizeGeminiTargetLang(m.target_lang),echoTargetLanguage:!1}:
m.voice&&(M.speechConfig={voiceConfig:{prebuiltVoiceConfig:{voiceName:m.voice}}}),this.directThinking&&
m.thinking_level&&(M.thinkingConfig={thinkingLevel:m.thinking_level,includeThoughts:!!m.include_thoughts})),
{setup:A}}async _tryStartDirect(m){let h=null;this.directModel=m.model,this.directTranscribe=isGeminiLiveTranscribeModel(),
this.directTranslate=isGeminiLiveTranslateModel(),this.directThinking=isGeminiLiveThinkingModel();const v={
model:m.model};this.directTranscribe?(v.transcription_mode=m.transcription_mode||"VERBATIM",v.custom_vocabulary=
m.custom_vocabulary||[]):(v.voice=m.voice,v.thinking_level=m.thinking_level,v.include_thoughts=m.include_thoughts,
v.target_lang=m.target_lang);try{const _=await apiFetch("/api/gemini/session",{method:"POST",headers:{
"Content-Type":"application/json"},body:JSON.stringify(v)}),M=await _.json().catch(()=>({}));if(!_.ok||
!M.direct||!M.token)return M.reason!=="vertex_ai"&&console.warn("Gemini Live: browser-direct unavail\
able, using the server session",M.reason||M.error||_.status),!1;h=M}catch(_){return console.warn("Ge\
mini Live: token request failed, using the server session",_),!1}this.rateIn=h.rate_in||16e3,this.rateOut=
h.rate_out||24e3,this.directUrl=h.url,this.directToken=h.token,this.directExpiresAt=Date.parse(h.expires_at||
"")||0,this.directSetup=this._buildDirectSetup(m),this.transcriptionMode=(m.transcription_mode||"VER\
BATIM").toUpperCase(),this.resumeHandle=null,this.directResumes=0,this.goAwayNotified=!1,this.usageMetadata=
null,this.directStartedAt=Date.now();try{return await this._connectDirect(),!0}catch(_){if(console.warn(
"Gemini Live: direct connection failed, using the server session",_),this.direct=!1,this.directSetup=
null,this.ws){try{this.ws.close()}catch{}this.ws=null}return this.rateIn=24e3,this.rateOut=24e3,!1}}_connectDirect(){
return new Promise((m,h)=>{let v=!1;const _=r(L=>{v||(v=!0,clearTimeout(M),L?h(L):m())},"finish"),M=setTimeout(
()=>_(new Error("\u63A5\u7D9A\u304C\u30BF\u30A4\u30E0\u30A2\u30A6\u30C8\u3057\u307E\u3057\u305F")),12e3);
let A;try{A=new WebSocket(this.directUrl+"?access_token="+encodeURIComponent(this.directToken))}catch(L){
_(L);return}this.ws=A,this.direct=!0,this.directReady=_,A.binaryType="arraybuffer",A.onopen=()=>{if(this.
ws!==A)return;const L=JSON.parse(JSON.stringify(this.directSetup));this.resumeHandle&&(L.setup.sessionResumption=
{handle:this.resumeHandle});try{A.send(JSON.stringify(L))}catch(E){_(E)}},A.onmessage=L=>{this.ws===
A&&this._handleDirectMessage(L)},A.onerror=()=>_(new Error("\u63A5\u7D9A\u306B\u5931\u6557\u3057\u307E\u3057\u305F")),
A.onclose=L=>{this.ws===A&&this._directClosed(L)}})}_handleDirectMessage(m){let h=null;try{h=JSON.parse(
typeof m.data=="string"?m.data:new TextDecoder().decode(m.data))}catch{return}if(h.setupComplete!==void 0){
const L=this.directReady;this.directReady=null,L&&L()}const v=h.usageMetadata||h.usage_metadata;v&&typeof v==
"object"&&(this.usageMetadata=v);const _=h.serverContent;if(_){if(_.modelTurn&&(_.modelTurn.parts||[]).
forEach(L=>{const E=L.inlineData||{};E.data&&this._playDirectAudio(E.data),L.text&&(L.thought?(this.
assistantThought+=L.text,window.LiveChatTranscript&&window.LiveChatTranscript.logThought(this.assistantThought)):
this.directTranscribe||this._appendDirectAssistant(L.text))}),_.outputTranscription&&_.outputTranscription.
text&&this._appendDirectAssistant(_.outputTranscription.text),_.inputTranscription&&_.inputTranscription.
text){const L=String(_.inputTranscription.text);this.directTranscribe&&this.transcriptionMode==="SMA\
RT"?this.userTranscript=L:this.userTranscript+=(this.userTurnBreak&&this.userTranscript?`
`:"")+L,this.userInterim="",this.userTurnBreak=!1,window.VoiceStudio&&window.VoiceStudio.log("user",
this.userTranscript)}else if(_.interimInputTranscription&&typeof _.interimInputTranscription.text=="\
string"){this.userInterim=_.interimInputTranscription.text;const L=this.userInterim?this.userTranscript?
this.userTranscript+`
`+this.userInterim:this.userInterim:this.userTranscript;window.VoiceStudio&&window.VoiceStudio.log("\
user",L)}_.interrupted&&this._stopPlayback(),_.turnComplete&&(this.userTurnBreak=!0,this.assistantTurnBreak=
!0,this.responseDoneCount+=1)}const M=h.interactionStatus||h.serverContent&&h.serverContent.interactionStatus;
if(M){const L=String(M).toUpperCase();setStsStatus(L==="IN_PROGRESS"?"\u8003\u3048\u4E2D...":"\u8A71\u3057\u3066\u304F\u3060\u3055\
\u3044...",!0),L==="IDLE"&&(this.responseDoneCount+=1)}const A=h.sessionResumptionUpdate;A&&A.resumable&&
A.newHandle&&(this.resumeHandle=A.newHandle),h.goAway&&!this.goAwayNotified&&(this.goAwayNotified=!0,
showToast("Gemini Live\u306E\u30BB\u30C3\u30B7\u30E7\u30F3\u4E0A\u9650\u304C\u8FD1\u3065\u3044\u3066\u3044\u307E\u3059\u3002\u307E\u3082\u306A\u304F\u81EA\u52D5\u3067\u7D42\u4E86\u3057\u307E\u3059\u3002",
"warning",!0)),h.error&&(this.streamError=h.error&&h.error.message||"Gemini Live \u30A8\u30E9\u30FC",
setStsStatus("\u30A8\u30E9\u30FC",!1))}_appendDirectAssistant(m){m&&(this.assistantTurnBreak&&this.assistantTranscript&&
!this.assistantTranscript.endsWith(`
`)&&(m=`
`+m),this.assistantTurnBreak=!1,this.assistantTranscript+=m,window.VoiceStudio&&window.VoiceStudio.log(
"assistant",this.assistantTranscript))}_playDirectAudio(m){this.lastAudioAt=Date.now();const h=atob(
m),v=new Uint8Array(h.length);for(let _=0;_<h.length;_++)v[_]=h.charCodeAt(_);this.assistantAudioBytes+
v.length<=20*1024*1024&&(this.assistantAudioChunks.push(v),this.assistantAudioBytes+=v.length),stsOpt(
"sts-auto-play")&&(this.rtPlayer||(this.rtPlayer=new En(this.rateOut||24e3),rn=this.rtPlayer),setStsStatus(
"\u518D\u751F\u4E2D...",!0),this.rtPlayer.addChunk(m))}_directClosed(m){const h=this.directReady;if(this.
directReady=null,h&&h(new Error("\u63A5\u7D9A\u304C\u7D42\u4E86\u3057\u307E\u3057\u305F")),this.ws=null,
!(!this.direct||!this.active||this.saved||this.stopping)){if(this.resumeHandle&&(!this.directExpiresAt||
Date.now()<this.directExpiresAt)&&this.directResumes<3){this.directResumes+=1,setStsStatus("\u518D\u63A5\u7D9A\u4E2D...",
!0),this._connectDirect().catch(()=>{this.streamError="Gemini Live \u306E\u518D\u63A5\u7D9A\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
this.stop()});return}m&&m.code&&m.code!==1e3&&(this.streamError="Gemini Live \u306E\u63A5\u7D9A\u304C\u7D42\u4E86\u3057\u307E\u3057\u305F"+
(m.reason?": "+m.reason:" (code "+m.code+")")),this.stop()}}_openStream(){const m="/api/realtime/str\
eam?session_id="+encodeURIComponent(this.sessionId),h=window.ProgressSpinner&&typeof window.ProgressSpinner.
manualRequestOptions=="function"?window.ProgressSpinner.manualRequestOptions({credentials:"include",
signal:this.abortCtrl.signal}):{credentials:"include",signal:this.abortCtrl.signal};fetch(m,h).then(
v=>{if(!v.ok)throw new Error("SSE stream failed ("+v.status+")");this.reader=v.body.getReader(),this.
_readLoop()}).catch(v=>{v&&v.name==="AbortError"||(this.streamError=v&&v.message?v.message:"\u30B9\u30C8\u30EA\u30FC\u30E0\u30A8\u30E9\u30FC",
this.active&&(setStsStatus("\u30B9\u30C8\u30EA\u30FC\u30E0\u30A8\u30E9\u30FC",!1),showToast("\u30EA\u30A2\u30EB\u30BF\u30A4\u30E0\u63A5\
\u7D9A\u304C\u5207\u65AD\u3055\u308C\u307E\u3057\u305F","error",!0)))})}async _readLoop(){const m=new TextDecoder;
let h="";try{for(;this.reader;){const{done:v,value:_}=await this.reader.read();if(v)break;h+=m.decode(
_,{stream:!0});let M;for(;(M=h.indexOf(`

`))>=0;){const A=h.slice(0,M);h=h.slice(M+2);for(const L of A.split(`
`)){if(!L.startsWith("data: "))continue;let E=null;try{E=JSON.parse(L.slice(6))}catch{continue}this.
_handleEvent(E)}}}}catch(v){if(v&&v.name==="AbortError")return;this.active&&(this.streamError=v&&v.message?
v.message:"\u30B9\u30C8\u30EA\u30FC\u30E0\u30A8\u30E9\u30FC")}finally{this.reader=null}}_handleEvent(m){
if(m)switch(m.type){case"audio":this.lastAudioAt=Date.now(),stsOpt("sts-auto-play")&&(this.rtPlayer||
(this.rtPlayer=new En(this.rateOut||24e3),rn=this.rtPlayer),setStsStatus("\u518D\u751F\u4E2D...",!0),
this.rtPlayer.addChunk(m.data));break;case"transcript":m.role==="user"?(m.cumulative?this.userTranscript=
m.delta:this.userTranscript+=m.delta,window.VoiceStudio&&window.VoiceStudio.log("user",this.userTranscript)):
m.role==="assistant"?(this.assistantTranscript+=m.delta,window.VoiceStudio&&window.VoiceStudio.log("\
assistant",this.assistantTranscript)):m.role==="thought"&&(this.assistantThought+=m.delta,window.LiveChatTranscript&&
window.LiveChatTranscript.logThought(this.assistantThought));break;case"speech_started":this.speechActive=
!0,this._stopPlayback(),setStsStatus("\u805E\u304D\u53D6\u308A\u4E2D...",!0);break;case"speech_stopp\
ed":this.speechActive=!1,setStsStatus("\u5FDC\u7B54\u5F85\u3061...",!0);break;case"interrupted":this.
_stopPlayback();break;case"response_done":case"turn_complete":this.responseDoneCount+=1;break;case"s\
tatus":m.status==="ready"&&this.active&&setStsStatus("\u8A71\u3057\u3066\u304F\u3060\u3055\u3044...",
!0);break;case"interaction_status":this.active&&setStsStatus(m.status==="IN_PROGRESS"?"\u8003\u3048\u4E2D...":
"\u8A71\u3057\u3066\u304F\u3060\u3055\u3044...",!0);break;case"notice":m.message&&showToast("\u30EA\u30A2\u30EB\u30BF\u30A4\u30E0\u97F3\
\u58F0: "+m.message,"warning",!0);break;case"error":this.streamError=m.message||"\u30EA\u30A2\u30EB\u30BF\u30A4\u30E0\u30A8\u30E9\u30FC",
setStsStatus("\u30A8\u30E9\u30FC",!1);break;case"final":this.active&&!this.saved&&this._save();break}}_stopPlayback(){
if(this.rtPlayer){try{this.rtPlayer.stop()}catch{}this.rtPlayer=null}rn=null}_startCapture(){return navigator.
mediaDevices.getUserMedia(ji()).then(m=>{if(this.stream=m,this.direct&&window.MediaRecorder)try{this.
userAudioChunks=[];try{this.userRecorder=new MediaRecorder(m,{audioBitsPerSecond:32e3})}catch{this.userRecorder=
new MediaRecorder(m)}this.userRecorder.ondataavailable=L=>{L.data&&L.data.size&&this.userAudioChunks.
push(L.data)},this.userRecorder.start(500)}catch{this.userRecorder=null}const h=this.rateIn||24e3,v=is(
m,h);this.audioCtx=v.ctx;const _=v.source,M=this.audioCtx.sampleRate,A=4096;this.processor=this.audioCtx.
createScriptProcessor(A,1,1),this.processor.onaudioprocess=L=>{if(!this.active||!this.capturing)return;
const E=L.inputBuffer.getChannelData(0),N=ss(E,M,h);!N||!N.byteLength||this._sendAudio(N)},_.connect(
this.processor),this.processor.connect(this.audioCtx.destination)})}_sendAudio(m){if(this.active){if(this.
direct){if(!this.ws||this.ws.readyState!==WebSocket.OPEN)return;try{this.ws.send(JSON.stringify({realtimeInput:{
audio:{data:Ei(new Uint8Array(m)),mimeType:"audio/pcm;rate="+(this.rateIn||16e3)}}}))}catch{}return}
this.sessionId&&(this.audioQueue.push(new Uint8Array(m)),this.audioFlush||(this.audioFlush=this._flushAudio()))}}async _flushAudio(){
try{for(;this.audioQueue.length&&this.sessionId;){const m=this.audioQueue.splice(0,this.audioQueue.length),
h=m.reduce((E,N)=>E+N.byteLength,0),v=new Uint8Array(h);let _=0;m.forEach(E=>{v.set(E,_),_+=E.byteLength});
const M="/api/realtime/audio?session_id="+encodeURIComponent(this.sessionId),A={method:"POST",credentials:"\
include",headers:{"X-CSRF-Token":csrfToken,"Content-Type":"application/octet-stream"},body:v.buffer},
L=window.ProgressSpinner&&typeof window.ProgressSpinner.manualRequestOptions=="function"?window.ProgressSpinner.
manualRequestOptions(A):A;try{await fetch(M,L)}catch{}}}finally{this.audioFlush=null}}_stopCapture(){
if(this.capturing=!1,this.processor){try{this.processor.disconnect()}catch{}this.processor=null}if(this.
userRecorder){const m=this.userRecorder;this.userRecorder=null,this.userRecorderDone=new Promise(h=>{
let v=!1;const _=r(()=>{v||(v=!0,h())},"finish");m.addEventListener("stop",_,{once:!0});try{m.stop()}catch{
_()}setTimeout(_,1500)})}if(this.stream){try{this.stream.getTracks().forEach(m=>m.stop())}catch{}this.
stream=null}if(this.audioCtx){try{this.audioCtx.close()}catch{}this.audioCtx=null}qn(),hn()}async enableMicCapture(){
if(!(!this.active||this.capturing))try{await this._startCapture(),this.capturing=!0,get("mic-btn")&&
(get("mic-btn").classList.remove("bg-gray-700"),get("mic-btn").classList.add("bg-red-600","animate-p\
ulse")),setStsStatus("\u8A71\u3057\u3066\u304F\u3060\u3055\u3044...",!0)}catch(m){showToast("\u30DE\u30A4\u30AF\u3092\u5229\u7528\u3067\
\u304D\u307E\u305B\u3093: "+(m&&m.message?m.message:m),"error",!0)}}async sendText(m){const h=String(
m||"").trim();if(!h||!this.active)return!1;if(!supportsLiveTextInput())return showToast("\u3053\u306E\u30E2\u30C7\u30EB\u306F\u97F3\u58F0\u5165\u529B\u5C02\
\u7528\u3067\u3059","warning",!0),!1;if(this.direct){if(!this.ws||this.ws.readyState!==WebSocket.OPEN)
return showToast("\u30E9\u30A4\u30D6\u63A5\u7D9A\u304C\u78BA\u7ACB\u3055\u308C\u3066\u3044\u307E\u305B\u3093",
"error",!0),!1;try{return this.ws.send(JSON.stringify({clientContent:{turns:[{role:"user",parts:[{text:h}]}],
turnComplete:!0}})),this.userTranscript+=(this.userTranscript?`
`:"")+h,window.LiveChatTranscript&&window.LiveChatTranscript.log("user",this.userTranscript),setStsStatus(
"\u5FDC\u7B54\u5F85\u3061...",!0),!0}catch(v){return showToast("\u30C6\u30AD\u30B9\u30C8\u9001\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F: "+
(v&&v.message?v.message:v),"error",!0),!1}}try{const v=await apiFetch("/api/realtime/text",{method:"\
POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({session_id:this.sessionId,text:h})}),
_=await v.json().catch(()=>({}));if(!v.ok)throw new Error(_.error||"\u30C6\u30AD\u30B9\u30C8\u9001\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
return setStsStatus("\u5FDC\u7B54\u5F85\u3061...",!0),!0}catch(v){return showToast("\u30C6\u30AD\u30B9\u30C8\u9001\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F: "+
(v&&v.message?v.message:v),"error",!0),!1}}async sendTextOrStart(m){const h=String(m||"").trim();return!h||
!this.active&&(await this.start({textOnly:!0}),!this.active)?!1:await this.sendText(h)}async stop(){
if(!this.active)return;if(this.active=!1,this.stopping=!0,this._stopCapture(),setStsStatus("\u5FDC\u7B54\u3092\u5F85\u3063\u3066\u3044\u307E\
\u3059...",!0),this.audioFlush)try{await this.audioFlush}catch{}if(this.direct){if(this.ws&&this.ws.
readyState===WebSocket.OPEN)try{this.ws.send(JSON.stringify({realtimeInput:{audioStreamEnd:!0}}))}catch{}}else
try{await apiFetch("/api/realtime/commit",{method:"POST",headers:{"Content-Type":"application/json"},
body:JSON.stringify({session_id:this.sessionId})})}catch{}const m=Date.now(),h=this.responseDoneCount;
let v=this.lastAudioAt;for(;Date.now()-m<2e4&&!(this.responseDoneCount>h||(this.lastAudioAt>v&&(v=this.
lastAudioAt),!this.speechActive&&Date.now()-m>2e3&&Date.now()-v>2500));)await new Promise(_=>setTimeout(
_,250));await this._save()}async _save(){if(!this.saved){this.saved=!0,this.saving=!0;try{if(this.direct)
await this._postDirectSave();else{const m=await apiFetch("/api/realtime/save",{method:"POST",headers:{
"Content-Type":"application/json"},body:JSON.stringify({session_id:this.sessionId,thread_id:currentThreadId})}),
h=await m.json().catch(()=>({}));if(!m.ok)throw new Error(h.error||"\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
h.thread_id&&!currentThreadId&&(currentThreadId=String(h.thread_id))}if(this.streamError)setStsStatus(
"\u30A8\u30E9\u30FC",!1),showToast("\u30EA\u30A2\u30EB\u30BF\u30A4\u30E0\u4F1A\u8A71\u3067\u30A8\u30E9\u30FC\u304C\u767A\u751F\u3057\u307E\u3057\u305F: "+
this.streamError,"error",!0);else{setStsStatus("\u4FDD\u5B58\u3057\u307E\u3057\u305F",!1),setTimeout(
()=>setStsStatus("Tap to speak",!1),1200);try{await loadMessages(currentThreadId)}catch{}window.LiveChatTranscript&&
window.LiveChatTranscript.clear()}}catch(m){setStsStatus("\u4FDD\u5B58\u30A8\u30E9\u30FC",!1),showToast(
"\u97F3\u58F0\u4F1A\u8A71\u306E\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F: "+(m&&m.message?
m.message:m),"error",!0)}finally{this.saving=!1,this.stopping=!1,this._cleanup()}}}async _postDirectSave(){
let m="";if(this.assistantAudioChunks.length){const M=this.assistantAudioChunks.reduce((E,N)=>E+N.byteLength,
0),A=new Uint8Array(M);let L=0;this.assistantAudioChunks.forEach(E=>{A.set(E,L),L+=E.byteLength}),m=
Ei(A)}if(this.userRecorderDone)try{await this.userRecorderDone}catch{}const h=this.userAudioChunks.length?
await as(new Blob(this.userAudioChunks)):"",v=await apiFetch("/api/gemini/save_sts",{method:"POST",headers:{
"Content-Type":"application/json"},body:JSON.stringify({thread_id:currentThreadId,model:this.directModel||
get("model-select").value,user_text:this.userTranscript,assistant_text:this.assistantTranscript,assistant_thought:this.
assistantThought,audio_base64:m,user_audio_base64:h,usage_metadata:this.usageMetadata||null,duration_ms:this.
directStartedAt?Math.max(0,Date.now()-this.directStartedAt):null})}),_=await v.json().catch(()=>({}));
if(!v.ok)throw new Error(_.error||"\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F");_.thread_id&&
!currentThreadId&&(currentThreadId=String(_.thread_id))}_cancel(){if(window.LiveChatTranscript&&window.
LiveChatTranscript.clear(),this.direct){if(this.active=!1,this.ws){try{this.ws.close(1e3)}catch{}this.
ws=null}}else this.sessionId&&apiFetch("/api/realtime/cancel",{method:"POST",headers:{"Content-Type":"\
application/json"},body:JSON.stringify({session_id:this.sessionId})}).catch(()=>{});this._cleanup(),
setStsStatus("Canceled",!1),setTimeout(()=>setStsStatus("Tap to speak",!1),800)}_cleanup(){if(this.active=
!1,this.capturing=!1,this.stopping=!1,this.audioQueue=[],this.ws){try{this.ws.close(1e3)}catch{}this.
ws=null}if(this.direct=!1,this.directReady=null,this.directSetup=null,this.resumeHandle=null,this.assistantAudioChunks=
[],this.assistantAudioBytes=0,this.userAudioChunks=[],this.userRecorderDone=null,this._stopCapture(),
this._stopPlayback(),this.abortCtrl){try{this.abortCtrl.abort()}catch{}this.abortCtrl=null}this.reader=
null,this.sessionId=null;const m=get("mic-btn");m&&(m.classList.remove("bg-red-600","animate-pulse"),
m.classList.add("bg-gray-700"))}};r(ai,"RealtimeVoiceSession");let ii=ai;function is(u,m){const h=window.
AudioContext||window.webkitAudioContext;if(!h)throw new Error("AudioContext not supported");let v=null;
try{return v=new h({sampleRate:m}),{ctx:v,source:v.createMediaStreamSource(u)}}catch{if(v)try{v.close()}catch{}
return v=new h,{ctx:v,source:v.createMediaStreamSource(u)}}}r(is,"openMicAudioSource");function ss(u,m,h){
let v=u;if(m!==h&&m>0&&h>0){const M=m/h,A=Math.floor(v.length/M),L=new Float32Array(A);for(let E=0;E<
A;E++)L[E]=v[Math.min(Math.floor(E*M),v.length-1)];v=L}const _=new Int16Array(v.length);for(let M=0;M<
v.length;M++){const A=Math.max(-1,Math.min(1,v[M]));_[M]=A<0?A*32768:A*32767}return _.buffer}r(ss,"p\
cm16FromFloat32");function Ei(u){let m="";for(let v=0;v<u.length;v+=32768)m+=String.fromCharCode.apply(
null,u.subarray(v,v+32768));return btoa(m)}r(Ei,"bytesToBase64");function as(u){return new Promise((m,h)=>{
const v=new FileReader;v.onload=()=>m(String(v.result||"").split(",")[1]||""),v.onerror=()=>h(v.error||
new Error("\u97F3\u58F0\u306E\u8AAD\u307F\u53D6\u308A\u306B\u5931\u6557\u3057\u307E\u3057\u305F")),v.
readAsDataURL(u)})}r(as,"blobToBase64");const Ft=new ii,$i=(()=>{const h={idle:"bg-gray-600",connecting:"\
bg-amber-500 animate-pulse",streaming:"bg-emerald-600 animate-pulse",paused:"bg-amber-500",stopped:"\
bg-gray-600",error:"bg-red-600",closed:"bg-gray-600"};let v=null,_=null,M=!1,A=null,L=!1,E=0,N=0,D=null,
Y="idle",X=!1,ce=null;const se=r(ne=>document.getElementById(ne),"$"),ge=r(ne=>{const de=Object.assign(
{},ne||{});return window.ProgressSpinner&&typeof window.ProgressSpinner.manualRequestOptions=="funct\
ion"?window.ProgressSpinner.manualRequestOptions(de):(de.progressSpinner=!1,de)},"noSpinner");function Z(ne,de){
Y=de;const Ee=se("lyria-status-text"),_e=se("lyria-status-dot");Ee&&(Ee.textContent=ne),_e&&(_e.className=
"w-2 h-2 rounded-full inline-block "+(h[de]||h.idle)),ye(),De()}r(Z,"setStatus");function ve(){const ne=N?
Math.floor((Date.now()-N)/1e3):0,de=String(Math.floor(ne/60)).padStart(2,"0"),Ee=String(ne%60).padStart(
2,"0");return`${de}:${Ee}`}r(ve,"formatElapsed");function le(){N||(N=Date.now());const ne=se("lyria-\
elapsed");ne&&(ne.textContent=ve()),D||(D=window.setInterval(()=>{const de=se("lyria-elapsed");de&&(de.
textContent=ve())},1e3))}r(le,"startElapsedTimer");function fe(){D&&(window.clearInterval(D),D=null)}
r(fe,"stopElapsedTimer");function ye(){const ne=se("lyria-play-btn"),de=se("lyria-pause-btn"),Ee=se(
"lyria-stop-btn"),_e=se("lyria-reset-btn"),Oe=!!v,Ye=Y==="streaming"||Y==="connecting";if(ne){ne.disabled=
X;const bt=ne.querySelector("i");bt&&(bt.className="fas fa-play")}de&&(de.disabled=X||!Ye),Ee&&(Ee.disabled=
X||!Oe||!Ye),_e&&(_e.disabled=X||!Oe||!Ye)}r(ye,"updateTransportButtons");function De(){const ne=se(
"lyria-save-btn");if(!ne)return;const de=!!v&&Y!=="idle"&&Y!=="connecting"&&Y!=="error";ne.classList.
toggle("hidden",!de)}r(De,"updateSaveButton");function Ke(ne,de){const Ee=se("lyria-prompt-rows");if(!Ee)
return;const _e=document.createElement("div");_e.className="flex items-center gap-2",_e.innerHTML=`
                        <input type="text" value="${escapeHtml(ne||"")}" placeholder="\u4F8B: minimal tec\
hno / warm acoustic guitar" class="flex-1 bg-gray-700 border border-gray-600 rounded px-2 py-1.5 tex\
t-[11px] text-white outline-none min-w-0" maxlength="4000">
                        <label class="flex items-center gap-1 text-[10px] text-gray-400 shrink-0">
                            <span>w</span>
                            <input type="range" min="0.1" max="5" step="0.1" value="${typeof de=="nu\
mber"?de:1}" class="accent-purple-400 w-16">
                            <span class="lyria-weight-label font-mono text-purple-300 w-8 text-right\
">${(typeof de=="number"?de:1).toFixed(1)}</span>
                        </label>
                        <button type="button" data-progress-no-spinner="true" class="lyria-prompt-re\
move shrink-0 w-6 h-6 rounded-full bg-gray-800 hover:bg-red-600 text-gray-400 hover:text-white text-\
[10px] flex items-center justify-center transition btn-hover"><i class="fas fa-times"></i></button>
                    `;const Oe=_e.querySelector('input[type="range"]'),Ye=_e.querySelector(".lyria-w\
eight-label");Oe&&Ye&&Oe.addEventListener("input",()=>{Ye.textContent=parseFloat(Oe.value).toFixed(1)});
const bt=_e.querySelector(".lyria-prompt-remove");bt&&bt.addEventListener("click",()=>{Ee.querySelectorAll(
".lyria-prompt-row-wrap").length<=1||_e.remove()}),_e.classList.add("lyria-prompt-row-wrap"),Ee.appendChild(
_e)}r(Ke,"addPromptRow");function gt(){const ne=document.querySelectorAll("#lyria-prompt-rows .lyria\
-prompt-row-wrap"),de=[];return ne.forEach(Ee=>{const _e=Ee.querySelector('input[type="text"]'),Oe=Ee.
querySelector('input[type="range"]'),Ye=(_e?_e.value:"").trim();Ye&&de.push({text:Ye,weight:parseFloat(
Oe?Oe.value:1)||1})}),de}r(gt,"collectPrompts");function ht(){const ne={},de=r(ls=>{const oi=se(ls);
return oi&&oi.value!==""?parseFloat(oi.value):void 0},"num"),Ee=de("lyria-bpm");Ee!==void 0&&(ne.bpm=
Math.round(Ee));const _e=de("lyria-guidance");_e!==void 0&&(ne.guidance=_e);const Oe=de("lyria-densi\
ty");Oe!==void 0&&(ne.density=Oe);const Ye=de("lyria-brightness");Ye!==void 0&&(ne.brightness=Ye);const bt=de(
"lyria-temperature");bt!==void 0&&(ne.temperature=bt);const ot=se("lyria-scale");ot&&ot.value&&(ne.scale=
ot.value);const Tt=se("lyria-mode");Tt&&Tt.value&&(ne.music_generation_mode=Tt.value);const Wt=se("l\
yria-mute-bass"),cn=se("lyria-mute-drums"),Fi=se("lyria-only-bass-drums");return Wt&&(ne.mute_bass=Wt.
checked),cn&&(ne.mute_drums=cn.checked),Fi&&(ne.only_bass_and_drums=Fi.checked),ne}r(ht,"collectConf\
ig");function en(){[["lyria-bpm","lyria-bpm-label"],["lyria-guidance","lyria-guidance-label"],["lyri\
a-density","lyria-density-label"],["lyria-brightness","lyria-brightness-label"],["lyria-temperature",
"lyria-temperature-label"]].forEach(([de,Ee])=>{const _e=se(de),Oe=se(Ee);!_e||!Oe||_e.addEventListener(
"input",()=>{const Ye=parseFloat(_e.value);Oe.textContent=de==="lyria-bpm"?String(Math.round(Ye)):Ye.
toFixed(1)})})}r(en,"bindRangeLabels");function Ut(){if(A){try{A.close()}catch{}A=null}L=!1,E=0}r(Ut,
"resetPlayback");function ln(){if(M=!1,_&&typeof _.abort=="function")try{_.abort()}catch{}_=null}r(ln,
"closeStream");async function tn(){ln(),_=new AbortController,M=!0;try{const ne=await fetch(`/api/ge\
mini/music/stream?session_id=${encodeURIComponent(v)}`,ge({method:"GET",signal:_.signal,headers:{Accept:"\
text/event-stream"},cache:"no-store"}));if(!ne.ok){const Oe=await ne.json().catch(()=>({}));throw new Error(
Oe.error||"\u30B9\u30C8\u30EA\u30FC\u30E0\u63A5\u7D9A\u306B\u5931\u6557\u3057\u307E\u3057\u305F")}const de=ne.
body.getReader(),Ee=new TextDecoder;let _e="";for(;M;){const{done:Oe,value:Ye}=await de.read();if(Oe)
break;_e+=Ee.decode(Ye,{stream:!0});const bt=_e.split(`

`);_e=bt.pop();for(const ot of bt){const Tt=ot.split(`
`).find(cn=>cn.startsWith("data: "));if(!Tt)continue;const Wt=Tt.slice(6);try{const cn=JSON.parse(Wt);
Pe(cn)}catch{}}}}catch(ne){if(ne&&ne.name==="AbortError")return;M&&(Z("\u30B9\u30C8\u30EA\u30FC\u30E0\u5207\u65AD\u3002\u518D\u63A5\u7D9A\u3057\u307E\u3059\u2026",
"connecting"),window.setTimeout(()=>{M&&v&&tn()},1200))}finally{M=!1}}r(tn,"openStream");function Pe(ne){
if(ne&&ne.snapshot){const de=ne.status;if(de==="error"){Z("\u30A8\u30E9\u30FC","error"),fe();return}
if(de==="closed"||de==="stopped"){Z("\u7D42\u4E86","closed"),fe();return}Z(de==="paused"?"\u4E00\u6642\u505C\u6B62\u4E2D":
"\u63A5\u7D9A\u4E2D...",de==="paused"?"paused":"connecting");return}if(ne&&ne.audio){Z("\u518D\u751F\u4E2D...",
"streaming"),le(),Le(ne.audio);return}if(ne&&ne.error){Z("\u30A8\u30E9\u30FC: "+ne.error,"error"),fe();
return}if(ne&&ne.final){Z("\u7D42\u4E86","closed"),fe(),ye();return}}r(Pe,"handleStreamMessage");function Le(ne){
if(!ne)return;if(!A){const ot=window.AudioContext||window.webkitAudioContext;if(!ot)return;A=new ot(
{sampleRate:48e3}),L=!1,E=0}let de;try{const ot=atob(ne);de=new Uint8Array(ot.length);for(let Tt=0;Tt<
ot.length;Tt++)de[Tt]=ot.charCodeAt(Tt)}catch{return}const Ee=new Int16Array(de.buffer),_e=Math.floor(
Ee.length/2);if(_e<1)return;const Oe=A.createBuffer(2,_e,48e3);for(let ot=0;ot<2;ot++){const Tt=Oe.getChannelData(
ot);for(let Wt=0;Wt<_e;Wt++)Tt[Wt]=Ee[Wt*2+ot]/32768}A.state==="suspended"&&A.resume();const Ye=A.createBufferSource();
Ye.buffer=Oe,Ye.connect(A.destination),L||(E=A.currentTime+.08,L=!0);const bt=Math.max(A.currentTime,
E);Ye.start(bt),E=bt+Oe.duration}r(Le,"playChunk");async function Xe(ne,de){const Ee=await fetch("/a\
pi/gemini/music/command",ge({method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(
Object.assign({session_id:v,type:ne},de||{}))})),_e=await Ee.json().catch(()=>({}));if(!Ee.ok)throw new Error(
_e.error||"\u30B3\u30DE\u30F3\u30C9\u9001\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F");return _e}
r(Xe,"apiCommand");async function dt(){if(X)return;const ne=gt();if(!ne.length){showToast("\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u5165\u529B\u3057\
\u3066\u304F\u3060\u3055\u3044","warning",!0);return}X=!0,ye(),Z("\u63A5\u7D9A\u4E2D...","connecting");
try{const de=await fetch("/api/gemini/music/start",ge({method:"POST",headers:{"Content-Type":"applic\
ation/json"},body:JSON.stringify({weighted_prompts:ne,config:ht()})})),Ee=await de.json().catch(()=>({}));
if(!de.ok)throw new Error(Ee.error||"\u30BB\u30C3\u30B7\u30E7\u30F3\u958B\u59CB\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
v=Ee.session_id,ce=ht(),Z("\u63A5\u7D9A\u4E2D...","connecting"),tn()}catch(de){Z("\u30A8\u30E9\u30FC: "+
de.message,"error"),showToast("Lyria RealTime: "+de.message,"error",!0)}finally{X=!1,ye()}}r(dt,"sta\
rtSession");async function wt(ne){if(v){X=!0,ye();try{await Xe("control",{action:ne}),ne==="PLAY"?Z(
"\u518D\u751F\u4E2D...","streaming"):ne==="PAUSE"?Z("\u4E00\u6642\u505C\u6B62\u4E2D","paused"):ne===
"STOP"?Z("\u505C\u6B62\u4E2D","stopped"):ne==="RESET_CONTEXT"&&Z("\u30B3\u30F3\u30C6\u30AD\u30B9\u30C8\u3092\u30EA\u30BB\u30C3\u30C8...",
"connecting")}catch(de){showToast("Lyria RealTime: "+de.message,"error",!0),Z("\u30A8\u30E9\u30FC: "+
de.message,"error")}finally{X=!1,ye()}}}r(wt,"control");async function Gt(){if(!v)return;const ne=gt();
if(!ne.length){showToast("\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"warning",!0);return}X=!0;try{await Xe("prompts",{weighted_prompts:ne}),Z("\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u9069\u7528\u3057\u307E\u3057\u305F",
Y==="paused"?"paused":"streaming"),showToast("\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u9069\u7528\u3057\u307E\u3057\u305F",
"success")}catch(de){showToast("Lyria RealTime: "+de.message,"error",!0)}finally{X=!1,ye()}}r(Gt,"ap\
plyPrompts");async function ke(){if(!v)return;const ne=ht(),de=ce||{},Ee=ne.bpm!==void 0&&ne.bpm!==de.
bpm,_e=ne.scale!==void 0&&ne.scale!==de.scale,Oe=Ee||_e;X=!0;try{await Xe("config",{config:ne,reset_context:Oe}),
ce=ne,Z(Oe?"\u8A2D\u5B9A\u3092\u9069\u7528\u3057\u307E\u3057\u305F\uFF08\u30B3\u30F3\u30C6\u30AD\u30B9\u30C8\u3092\u30EA\u30BB\u30C3\u30C8\uFF09":
"\u8A2D\u5B9A\u3092\u9069\u7528\u3057\u307E\u3057\u305F",Y==="paused"?"paused":"streaming"),showToast(
Oe?"\u8A2D\u5B9A\u3092\u9069\u7528\u3057\u307E\u3057\u305F\uFF08\u30B3\u30F3\u30C6\u30AD\u30B9\u30C8\u3092\u30EA\u30BB\u30C3\u30C8\uFF09":
"\u8A2D\u5B9A\u3092\u9069\u7528\u3057\u307E\u3057\u305F","success")}catch(Ye){showToast("Lyria RealT\
ime: "+Ye.message,"error",!0)}finally{X=!1,ye()}}r(ke,"applyConfig");async function je(){if(v){X=!0,
Z("\u4FDD\u5B58\u4E2D...","connecting"),ye();try{const ne=await fetch("/api/gemini/music/save",ge({method:"\
POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({session_id:v,thread_id:currentThreadId||
null})})),de=await ne.json().catch(()=>({}));if(!ne.ok)throw new Error(de.error||"\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
Z("\u4FDD\u5B58\u3057\u307E\u3057\u305F","closed"),fe(),showToast("\u30C1\u30E3\u30C3\u30C8\u306B\u4FDD\u5B58\u3057\u307E\u3057\u305F",
"success"),de.thread_id&&(currentThreadId=String(de.thread_id),history.pushState({},"","/c/"+de.thread_id),
get("welcome-screen").classList.add("hidden")),await loadMessages(de.thread_id||currentThreadId),bn(
!0)}catch(ne){Z("\u30A8\u30E9\u30FC: "+ne.message,"error"),showToast("Lyria RealTime: "+ne.message,"\
error",!0)}finally{X=!1,ye()}}}r(je,"saveSession");async function Ue(){if(ln(),v)try{await fetch("/a\
pi/gemini/music/cancel",ge({method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(
{session_id:v})}))}catch{}v=null,fe(),Ut(),Z("\u6E96\u5099\u5B8C\u4E86","idle")}r(Ue,"cancelSession");
function Ze(){const ne=se("lyria-prompt-rows");ne&&(ne.innerHTML=""),Ke("",1),ce=null,N=0,["lyria-bp\
m","lyria-guidance","lyria-density","lyria-brightness","lyria-temperature"].forEach(_e=>{const Oe=se(
_e);Oe&&(Oe.value=_e==="lyria-bpm"?"120":_e==="lyria-guidance"?"4":_e==="lyria-temperature"?"1.1":"0\
.5")});const de=se("lyria-scale");de&&(de.value="");const Ee=se("lyria-mode");Ee&&(Ee.value="QUALITY"),
["lyria-mute-bass","lyria-mute-drums","lyria-only-bass-drums"].forEach(_e=>{const Oe=se(_e);Oe&&(Oe.
checked=!1)}),en()}r(Ze,"resetControls");function bn(ne){ln(),v&&fetch("/api/gemini/music/cancel",ge(
{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({session_id:v})})).catch(
()=>{}),v=null,M=!1,fe(),Ut()}r(bn,"closeAndCleanup");async function yn(ne){if(!isLyriaRealtimeModel()){
showToast("Lyria RealTime \u30E2\u30C7\u30EB\u3092\u9078\u629E\u3057\u3066\u304F\u3060\u3055\u3044",
"warning",!0);return}const de=String(ne||"").trim(),Ee=se("lyria-prompt-rows");if(de&&Ee&&(Ee.innerHTML=
"",Ke(de,1)),v){await Gt();return}!de&&Ee&&!Ee.children.length&&Ke("ambient electronic",1),await dt()}
r(yn,"sendPromptFromChat");function Un(){const ne=se("lyria-play-btn");ne&&ne.addEventListener("clic\
k",()=>{if(!v){dt();return}wt("PLAY")});const de=se("lyria-pause-btn");de&&de.addEventListener("clic\
k",()=>wt("PAUSE"));const Ee=se("lyria-stop-btn");Ee&&Ee.addEventListener("click",()=>wt("STOP"));const _e=se(
"lyria-reset-btn");_e&&_e.addEventListener("click",()=>wt("RESET_CONTEXT"));const Oe=se("lyria-add-p\
rompt-btn");Oe&&Oe.addEventListener("click",()=>Ke("",1));const Ye=se("lyria-apply-prompts-btn");Ye&&
Ye.addEventListener("click",Gt);const bt=se("lyria-apply-config-btn");bt&&bt.addEventListener("click",
ke);const ot=se("lyria-save-btn");ot&&ot.addEventListener("click",je),en(),Ze(),window.openLyriaStudio=
yn,window.sendLyriaRealtimePrompt=yn}r(Un,"init");function Pn(){X||bn(!1)}return r(Pn,"requestClose"),
{init:Un,open:yn,sendPromptFromChat:yn,requestClose:Pn}})();$i.init(),window.closeLyriaStudio=()=>$i.
requestClose();const Pi=(()=>{const u="live-chat-turn-container",m=r(E=>document.getElementById(E),"\
$");function h(){const E=m("chat-container");if(!E)return null;const N=m("welcome-screen");N&&N.classList.
add("hidden");let D=m(u);return D||(D=document.createElement("div"),D.id=u,D.className="live-chat-tu\
rn max-w-3xl mx-auto w-full",E.appendChild(D)),D}r(h,"ensureContainer");function v(){const E=m("chat\
-container");E&&(E.scrollTop=E.scrollHeight)}r(v,"scrollChat");function _(){M()}r(_,"reset");function M(){
const E=m(u);E&&E.remove()}r(M,"clear");function A(E,N){if(!N||!String(N).trim())return;const D=h();
if(!D)return;const Y=E==="user"?'[data-live-role="user"]':'[data-live-role="assistant"]';let X=D.querySelector(
Y);X||(X=document.createElement("div"),X.dataset.liveRole=E,X.className=E==="user"?"flex justify-end":
"flex justify-start",E==="user"?X.innerHTML='<div class="max-w-[85%] rounded-2xl px-4 py-2.5 bg-blue\
-600/80 text-white text-sm shadow"><div class="live-chat-badge"><span class="audio-live-dot"></span>\
<span>Live \u767A\u8A71</span></div><div class="live-chat-text whitespace-pre-wrap break-words"></div></div>':
X.innerHTML='<div class="max-w-[90%] rounded-2xl px-4 py-3 bg-gray-800/85 border border-gray-700/80 \
text-gray-100 text-sm shadow"><div class="live-chat-badge"><span class="audio-live-dot"></span><span\
>Live \u5FDC\u7B54</span></div><div class="live-chat-thought hidden"></div><div class="live-chat-text whitespa\
ce-pre-wrap break-words"></div></div>',D.appendChild(X));const ce=X.querySelector(".live-chat-text");
ce&&(ce.textContent=String(N)),v()}r(A,"log");function L(E){if(!E||!String(E).trim())return;const N=h();
if(!N)return;let D=N.querySelector('[data-live-role="assistant"]');if(D||(A("assistant","\u2026"),D=
N.querySelector('[data-live-role="assistant"]')),!D)return;const Y=D.querySelector(".live-chat-thoug\
ht");Y&&(Y.textContent=String(E),Y.classList.remove("hidden")),v()}return r(L,"logThought"),window.LiveChatTranscript=
{reset:_,clear:M,log:A,logThought:L},{reset:_,clear:M,log:A,logThought:L}})();(()=>{const u=r(N=>document.
getElementById(N),"$");let m=!1,h=null;function v(){const N=u("audio-settings-popover"),D=u("audio-s\
ettings-trigger");!N||m||(typeof closeMinimalOptions=="function"&&closeMinimalOptions(),typeof hideThinkingSlider==
"function"&&hideThinkingSlider(),h&&(clearTimeout(h),h=null),N.classList.remove("hidden"),m=!0,D&&D.
setAttribute("aria-expanded","true"),requestAnimationFrame(()=>{requestAnimationFrame(()=>{m&&N.classList.
add("is-open")})}))}r(v,"open");function _(){const N=u("audio-settings-popover"),D=u("audio-settings\
-trigger");!N||!m||(m=!1,N.classList.remove("is-open"),D&&D.setAttribute("aria-expanded","false"),h&&
clearTimeout(h),h=setTimeout(()=>{m||N.classList.add("hidden"),h=null},260))}r(_,"close");function M(){
m?_():v()}r(M,"toggle");function A(){var ce,se,ge;const N=typeof getAudioUiMode=="function"?getAudioUiMode():
"none",D=u("sts-mode-label"),Y=u("audio-settings-summary-text");if(!Y)return;const X=[];if(N==="live\
-hybrid"||N==="voice-only"){const Z=u("model-select")?u("model-select").value:"";D&&(isGeminiLiveTranslateModel()||
Z==="gpt-realtime-translate"?D.textContent="Translate":isGeminiLiveTranscribeModel()||isXaiLiveTranscribeModel()||
isTranscriptionModel()?D.textContent="STT":D.textContent="Live");const ve=u("sts-voice-wrap"),le=u("\
sts-voice");ve&&!ve.classList.contains("hidden")&&le&&le.value&&X.push(((ce=le.options[le.selectedIndex])==
null?void 0:ce.text)||le.value);const fe=u("sts-lang-wrap"),ye=u("sts-target-lang");fe&&!fe.classList.
contains("hidden")&&ye&&X.push(`\u2192 ${((se=ye.options[ye.selectedIndex])==null?void 0:se.text)||ye.
value}`);const De=u("sts-speed-wrap"),Ke=u("sts-speed");De&&!De.classList.contains("hidden")&&Ke&&X.
push(`${Number(Ke.value||1).toFixed(2)}x`)}else if(N==="tts"){D&&(D.textContent="TTS");const Z=u("tt\
s-voice");Z&&Z.value&&X.push(((ge=Z.options[Z.selectedIndex])==null?void 0:ge.text)||Z.value);const ve=u(
"tts-speed");ve&&!ve.disabled&&X.push(`${Number(ve.value||1).toFixed(2)}x`)}else if(N==="asr"){D&&(D.
textContent="ASR");const Z=u("sarashina-asr-format");Z&&Z.value&&X.push(Z.value)}else if(N==="lyria"){
D&&(D.textContent="Music");const Z=u("music-instrumental");X.push(Z&&Z.checked?"\u30A4\u30F3\u30B9\u30C8\u30A5\u30EB\u30E1\u30F3\u30BF\u30EB":
"\u30DC\u30FC\u30AB\u30EB\u3042\u308A")}else if(N==="lyria-realtime"){D&&(D.textContent="Lyria Live");
const Z=u("lyria-bpm");Z&&X.push(`${Z.value} BPM`)}Y.textContent=X.length?X.join(" \xB7 "):"\u8A2D\u5B9A"}
r(A,"updateSummary");function L(N){N==="none"&&_(),A()}r(L,"syncModel");function E(){const N=u("audi\
o-settings-trigger"),D=u("audio-settings-summary"),Y=u("audio-settings-popover-close"),X=u("audio-se\
ttings-popover");N&&N.addEventListener("click",ce=>{ce.stopPropagation(),M()}),D&&D.addEventListener(
"click",ce=>{ce.stopPropagation(),M()}),Y&&Y.addEventListener("click",()=>_()),X&&(X.addEventListener(
"change",()=>A()),X.addEventListener("input",()=>A())),document.addEventListener("click",ce=>{if(!m)
return;const se=u("audio-composer-wrap");se&&!se.contains(ce.target)&&_()}),document.addEventListener(
"keydown",ce=>{m&&ce.key==="Escape"&&_()}),window.AudioSettingsPopover={open:v,close:_,toggle:M,updateSummary:A,
syncModel:L},window.VoiceStudioOpen=!1,window.VoiceStudio={open:v,close:_,closeIfOpen:_,log:Pi.log,logThought:Pi.
logThought,isStudioMode:r(()=>isStsModel(),"isStudioMode"),syncDock:r(()=>A(),"syncDock")},A()}return r(
E,"init"),{init:E,open:v,close:_,toggle:M,updateSummary:A,syncModel:L}})().init();let rn=null;function os(){
if(rn&&(rn.stop(),rn=null),Mn){try{Mn.pause()}catch{}try{Mn.src=""}catch{}Mn=null}}r(os,"stopStsPlay\
back");async function us(u){os();const m=new Audio;return m.src=u,m.preload="auto",m.autoplay=!0,m.playsInline=
!0,Mn=m,await m.play(),new Promise(h=>{m.onended=()=>h("ended"),m.onerror=()=>h("error")})}r(us,"pla\
yStsAudio");function Ii(){if(Ft.isActive()){Ft._cancel();return}Lt&&Lt.state==="recording"&&(ti=!0,Lt.
stop())}r(Ii,"cancelRecording");function ji(){if(isStsModel())return{audio:!0};const m=navigator.mediaDevices&&
navigator.mediaDevices.getSupportedConstraints?navigator.mediaDevices.getSupportedConstraints():{},h={
channelCount:1};return m.echoCancellation&&(h.echoCancellation=!1),m.noiseSuppression&&(h.noiseSuppression=
!1),m.autoGainControl&&(h.autoGainControl=!1),{audio:h}}r(ji,"getMicCaptureConstraints"),get("mic-bt\
n").onclick=async()=>{if(abortController){showToast("\u56DE\u7B54\u751F\u6210\u4E2D\u3067\u3059\u3002\u5B8C\u4E86\u307E\u3067\u304A\u5F85\u3061\u3044\u305F\u3060\u304F\u304B\u3001\u505C\u6B62\u3057\u3066\u304F\u3060\u3055\u3044\u3002",
"warning",!0);return}if(uploadProgressState.active>0){showToast("\u30D5\u30A1\u30A4\u30EB\u306E\u9001\u4FE1\u30FB\u51E6\u7406\u4E2D\u3067\u3059\u3002\u3057\u3070\u3089\u304F\u304A\u5F85\u3061\u304F\u3060\u3055\u3044\u3002",
"warning",!0);return}if(Ft.isActive()){if(!Ft.capturing){await Ft.enableMicCapture();return}get("mic\
-btn").classList.remove("bg-red-600","animate-pulse","is-live-active"),get("mic-btn").classList.add(
"bg-gray-700"),Ft.stop();return}if(Lt&&Lt.state==="recording"){Lt.stop(),get("mic-btn").classList.remove(
"bg-red-600","animate-pulse"),get("mic-btn").classList.add("bg-gray-700"),isStsModel()||on("\u9332\u97F3\u3092\u51E6\u7406\u4E2D\u2026",
"processing"),isStsModel()&&setStsStatus("Processing...",!0);return}try{if(isStsModel())try{const h=new Audio;
h.src="data:audio/wav;base64,UklGRiQAAABXQVZFRm10IBAAAAABAAEARKwAAIhYAQACABAAZGF0YQAAAAA=",h.play().
catch(()=>{})}catch{}if(isRealtimeSessionModel()){await Ft.start();return}isStsModel()||(Ai(),on("\u9332\u97F3\
\u6E96\u5099\u4E2D\u2026","processing"));const u=await navigator.mediaDevices.getUserMedia(ji());Lt=
new MediaRecorder(u),Nn=[],ti=!1;const m=isStsModel();Lt.ondataavailable=h=>Nn.push(h.data),Lt.onstop=
async()=>{if(ti){Nn=[],get("file-preview").classList.add("hidden"),u.getTracks().forEach(A=>A.stop()),
qn(),hn(),m||(on("\u9332\u97F3\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F","idle"),
Hn=setTimeout(()=>on("","hidden"),900)),isStsModel()&&setStsStatus("Canceled",!1),setTimeout(()=>{isStsModel()&&
setStsStatus("Tap to speak",!1)},800);return}const h=new Blob(Nn,{type:"audio/webm"}),v=new File([h],
"recording.webm",{type:"audio/webm"}),_=new FormData;_.append("file",v),get("file-preview").classList.
remove("hidden");const M=m;get("file-name").innerText=M?"Processing voice...":"Transcribing...";try{
if(M){if(!currentThreadId){const Z=await(await apiFetch(CHAT_CONFIG.urls.handleThreads,{method:"POST",
headers:{"Content-Type":"application/json"},body:JSON.stringify({is_temporary:temporaryChatEnabled})})).
json();currentThreadId=Z.id!==null&&Z.id!==void 0?String(Z.id):Z.id,setTemporaryChatUiState(!!(Z&&Z.
is_temporary)),setCurrentChatHeaderTitle(Z&&Z.title),applyTemporaryChatRuntimeMeta(Z||{}),ensureTemporaryChatHeartbeat(
!0),history.pushState({},"","/c/"+Z.id),get("welcome-screen").classList.add("hidden")}currentThreadId&&
activeSkill&&(threadSkillMap[currentThreadId]=activeSkill,pendingSkillForNewThread=null),_.append("m\
odel",get("model-select").value),_.append("thread_id",currentThreadId),get("sts-voice")&&_.append("s\
ts_voice",get("sts-voice").value||""),get("sts-reasoning-effort")&&_.append("sts_reasoning_effort",get(
"sts-reasoning-effort").value||""),get("sts-speed")&&_.append("sts_speed",get("sts-speed").value||""),
get("sts-rate-in")&&_.append("sts_rate_in",get("sts-rate-in").value||""),get("sts-rate-out")&&_.append(
"sts_rate_out",get("sts-rate-out").value||""),get("sts-thinking-level")&&_.append("sts_thinking_leve\
l",get("sts-thinking-level").value||""),get("sts-include-thoughts")&&_.append("sts_include_thoughts",
get("sts-include-thoughts").checked?"true":""),setStsStatus("Sending audio...",!0);const A=await apiFetch(
"/sts",{method:"POST",body:_});if(!A.ok){const ge=await A.json().catch(()=>({}));throw new Error(ge.
error||"Speech-to-speech failed")}const L=A.body.getReader(),E=new TextDecoder;let N="",D=null,Y=null;
stsOpt("sts-auto-play")&&(Y=new En,rn=Y),setStsStatus(isTranscriptionModel()?"Transcribing...":"Proc\
essing audio...",!0);let X=!0,ce="",se="";for(;;){const{done:ge,value:Z}=await L.read();if(ge)break;
N+=E.decode(Z,{stream:!0});const ve=N.split(`
`);N=ve.pop();for(const le of ve){if(!le.trim())continue;const fe=JSON.parse(le);if(fe.error)throw new Error(
fe.error);fe.audio_delta&&Y&&(X&&(setStsStatus("Playing response...",!1),X=!1),await Y.addChunk(fe.audio_delta)),
fe.input_delta&&(ce+=fe.input_delta,window.VoiceStudio&&window.VoiceStudio.log("user",ce)),fe.transcript_delta&&
(se+=fe.transcript_delta,window.VoiceStudio&&window.VoiceStudio.log("assistant",se)),(fe.final||fe.audio_url)&&
(D=fe)}}window.VoiceStudio&&!ce.trim()&&window.VoiceStudio.log("user","\uFF08\u97F3\u58F0\u30E1\u30C3\u30BB\u30FC\u30B8\uFF09"),
D&&(D.audio_url||D.transcription_only)&&(stsOpt("sts-auto-restart")&&isStsModel()?setTimeout(()=>{setStsStatus(
"Listening...",!0),get("mic-btn").click()},500):setStsStatus("Tap to speak",!1),await loadMessages(currentThreadId))}else{
const A=get("set-mic-transcribe-mode");if(!!(A&&A.value==="llm")&&!supportsAudioInputModel()){showToast(
"\u73FE\u5728\u306E\u30E2\u30C7\u30EB\u306FLLM\u97F3\u58F0\u6587\u5B57\u8D77\u3053\u3057\uFF08\u97F3\u58F0\u5165\u529B\uFF09\u306B\u5BFE\u5FDC\u3057\u3066\u3044\u307E\u305B\u3093",
"error",!0);return}_.append("llm_model",get("model-select")&&get("model-select").value||"");const N=await(await apiFetch(
CHAT_CONFIG.urls.transcribe,{method:"POST",body:_})).json();if(N.transcript){const D=get("prompt-inp\
ut");D.value+=(D.value?" ":"")+N.transcript,D.style.height="auto",D.style.height=D.scrollHeight+"px"}else
showToast(N.error||"Transcription failed","error",!0)}}catch(A){showToast("Audio processing error: "+
A.message,"error",!0)}finally{get("file-preview").classList.add("hidden"),u.getTracks().forEach(A=>A.
stop()),qn(),hn(),M||on("","hidden"),M&&setStsStatus("Tap to speak",!1)}},Lt.start(),get("mic-btn").
classList.remove("bg-gray-700"),get("mic-btn").classList.add("bg-red-600","animate-pulse"),isStsModel()||
(on("\u9332\u97F3\u4E2D\u2026","recording"),ts(u)),ns(u),isStsModel()&&setStsStatus("Recording... Ta\
p to stop",!0)}catch{hn(),isStsModel()||on("","hidden"),alert("Microphone access denied or not avail\
able.")}};const $n=r((u,m)=>{if(!u)return;const h=u.querySelector("span");h?h.textContent=m:u.textContent=
m},"setLibBtnLabel");window.updateLibSelectionUi=function(){lib.selected||(lib.selected=new Set);const u=lib.
selected.size,m=get("lib-del-btn"),h=get("lib-download-btn"),v=get("lib-attach-btn"),_=get("lib-rena\
me-btn"),M=get("lib-usage-btn");if(m&&(m.disabled=u===0,$n(m,u?`\u524A\u9664 (${u})`:"\u524A\u9664")),
h&&(h.disabled=u===0,$n(h,u?`\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9 (${u})`:"\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9")),
v&&(v.disabled=u===0,$n(v,u?`\u6DFB\u4ED8 (${u})`:"\u6DFB\u4ED8")),_&&(_.disabled=u!==1,$n(_,"\u540D\u524D\u5909\u66F4")),
M&&(M.disabled=u!==1,$n(M,"\u4F7F\u7528\u30C1\u30E3\u30C3\u30C8")),lib.modal){const A=window.matchMedia(
"(max-width: 768px)").matches;lib.modal.classList.toggle("lib-selecting",A&&u>0)}};function Oi(u){lib.
attachMode=!!u}r(Oi,"setLibAttachMode");const Ni=r((u=!1)=>{Oi(u),showModal("lib-modal"),loadLibraryFiles(),
location.pathname!=="/library"&&history.pushState({modal:"library"},"","/library")},"openLibModal");
if(window.closeLibModal=(u=!1)=>{window.__libProjectAttachCallback=null,hideModal("lib-modal"),!u&&location.
pathname==="/library"&&history.back()},get("lib-btn").onclick=()=>Ni(!1),get("lib-del-btn").onclick=
deleteSelectedFiles,get("lib-download-btn")&&(get("lib-download-btn").onclick=()=>downloadSelectedLibraryFiles()),
get("lib-attach-btn")&&(get("lib-attach-btn").onclick=()=>{if(typeof window.__libProjectAttachCallback==
"function"){const u=window.__libProjectAttachCallback;window.__libProjectAttachCallback=null,u(Array.
from(lib.selected||[]));return}attachSelectedLibraryFiles()}),get("lib-rename-btn")&&(get("lib-renam\
e-btn").onclick=()=>renameSelectedLibraryFile()),get("lib-usage-btn")&&(get("lib-usage-btn").onclick=
()=>showSelectedFileUsage()),get("upload-lib-btn")&&(get("upload-lib-btn").onclick=()=>Ni(!0)),get("\
lib-search")){let u=null;get("lib-search").oninput=()=>{lib.searchQuery=(get("lib-search").value||"").
trim(),u&&clearTimeout(u),u=setTimeout(()=>loadLibraryFiles(),250)}}if(get("lib-sort")){const u=localStorage.
getItem(LIB_SORT_KEY)||"newest";get("lib-sort").value=u,get("lib-sort").onchange=()=>{const m=get("l\
ib-sort").value||"newest";localStorage.setItem(LIB_SORT_KEY,m),loadLibraryFiles()}}get("lib-favorite\
-filter-btn")&&(lib.favoritesOnly=localStorage.getItem(LIB_FAVORITES_ONLY_KEY)==="true",get("lib-fav\
orite-filter-btn").onclick=()=>{lib.favoritesOnly=!lib.favoritesOnly,localStorage.setItem(LIB_FAVORITES_ONLY_KEY,
String(lib.favoritesOnly)),loadLibraryFiles()}),get("lib-load-more-btn")&&(get("lib-load-more-btn").
onclick=()=>loadLibraryFiles(!0));const rs=r(()=>{editingSkillUuid=null,get("skill-modal-title").textContent=
"Create New Skill",get("save-skill-btn").innerText="Create Skill",showModal("skill-modal"),get("skil\
l-name").value="",get("skill-desc").value="",get("skill-inst").value="",location.pathname!=="/skill"&&
history.pushState({modal:"skill"},"","/skill")},"openSkillModal");window.closeSkillModal=(u=!1)=>{hideModal(
"skill-modal"),!u&&location.pathname==="/skill"&&history.back()},get("add-skill-btn").onclick=()=>rs(),
get("save-skill-btn").onclick=async()=>{const u=get("skill-name").value,m=get("skill-desc").value,h=get(
"skill-inst").value;if(u&&h){const v=editingSkillUuid?"PUT":"POST",_=editingSkillUuid?`/api/skills/${editingSkillUuid}`:
CHAT_CONFIG.urls.handleSkills;await apiFetch(_,{method:v,headers:{"Content-Type":"application/json"},
body:JSON.stringify({name:u,description:m,instruction:h})}),window.closeSkillModal(),loadSkills(),editingSkillUuid&&
activeSkill&&activeSkill.uuid===editingSkillUuid&&(activeSkill.name=u,activeSkill.instruction=h,applyActiveSkill(
activeSkill))}else alert("Name and Instruction are required.")},document.addEventListener("click",function(u){
if(u.target.closest(".edit-btn")){const h=u.target.closest(".edit-btn").getAttribute("data-id");beginEditMessage(
h)}if(u.target.closest(".code-toggle")){const m=u.target.closest(".code-toggle"),h=m.closest(".code-\
wrapper");if(!h)return;const v=h.classList.toggle("collapsed");h.setAttribute("data-collapsed",v?"tr\
ue":"false"),m.setAttribute("aria-expanded",v?"false":"true"),m.innerHTML=v?'<i class="fas fa-chevro\
n-down"></i>':'<i class="fas fa-chevron-up"></i>',m.title=v?"\u5C55\u958B":"\u6298\u308A\u305F\u305F\u3080",
m.setAttribute("aria-label",v?"\u5C55\u958B":"\u6298\u308A\u305F\u305F\u3080")}if(u.target.closest("\
.download-btn")){const m=u.target.closest(".download-btn"),h=m.getAttribute("data-code"),v=(m.getAttribute(
"data-lang")||"txt").toLowerCase();if(h)try{const _=decodeURIComponent(h),M=new Blob([_],{type:"text\
/plain"}),A=URL.createObjectURL(M),L=document.createElement("a");L.href=A;let N={python:"py",javascript:"\
js",typescript:"ts",markdown:"md",html:"html",css:"css",json:"json",xml:"xml",sql:"sql",bash:"sh",sh:"\
sh",shell:"sh",zsh:"sh",c:"c",cpp:"cpp",csharp:"cs",cs:"cs",java:"java",kotlin:"kt",swift:"swift",go:"\
go",rust:"rs",ruby:"rb",php:"php",perl:"pl",lua:"lua",r:"r",matlab:"m",yaml:"yaml",yml:"yaml",toml:"\
toml",ini:"ini",plaintext:"txt",text:"txt"}[v]||v;(v.length>8||/[^a-z0-9]/.test(v))&&(N="txt");let D=`\
code.${N}`;v==="dockerfile"&&(D="Dockerfile"),v==="makefile"&&(D="Makefile"),L.download=D,document.body.
appendChild(L),L.click(),document.body.removeChild(L),URL.revokeObjectURL(A)}catch(_){console.error(
"Download failed",_)}}if(u.target.closest(".coding-target-btn")&&selectCodingTargetFromButton(u.target.
closest(".coding-target-btn")),u.target.closest(".copy-btn")){const m=u.target.closest(".copy-btn"),
h=m.getAttribute("data-code");h&&window.copyCode(m,h)}if(u.target.closest(".html-preview-btn")){const h=u.
target.closest(".html-preview-btn").getAttribute("data-code");h&&openHtmlCodePreview(h)}if(u.target.
closest(".canvas-preview-btn")){const m=u.target.closest(".canvas-preview-btn");previewCanvasCodeFromButton(
m)}}),document.querySelectorAll(".modal-overlay").forEach(u=>{u.addEventListener("click",m=>{m.target===
u&&fi(u.id)})}),currentThreadId?loadMessages(currentThreadId):schedulePromptTokenEstimate(!0)});function updateFilePreview(){
const e=get("file-preview"),t=get("file-name"),n=get("upload-total-progress"),i=get("upload-total-pr\
ogress-bar"),a=get("file-preview-thumbs"),o=get("upload-modal-status-text"),l=get("upload-modal-tota\
l-progress"),c=get("upload-modal-total-progress-bar");if(!e||!t)return;if(a){const C=document.querySelectorAll(
"#upload-list .upload-row");a.innerHTML="",C.forEach(($,O)=>{const q=$.getAttribute("data-local-url"),
K=$.getAttribute("data-filename"),R=$.querySelector("img.upload-preview")!==null;let j;if(R){let T=q;
if(!T&&K){const I=K.replace(/^\d+\//,"");T=buildAttachmentPreviewUrl(I)}T&&(j=document.createElement(
"img"),j.src=T,j.className="thumb-item shadow-sm",j.dataset.viewerSrc=T,j.dataset.viewerFilename=K||
T.split("/").pop(),j.uploadRow=$,j.onclick=function(I){I.preventDefault(),openImageViewer(this.dataset.
viewerSrc,".thumb-item",this)},j.onerror=function(){this.parentElement.replaceChild(d("ERR"),this)})}
j||(j=d("FILE")),j.style.animationDelay=`${O*32}ms`,a.appendChild(j)}),C.length>0?a.classList.remove(
"hidden"):a.classList.add("hidden")}function d(C){const $=document.createElement("div");return $.className=
"thumb-item bg-gray-800 flex items-center justify-center text-gray-500 text-[9px] shadow-sm font-bol\
d",$.innerText=C,$}r(d,"createFileThumb");const f=collectImageUrlsForSend(),g=uploadProgressState.total,
b=uploadProgressState.completed,y=uploadProgressState.active;g===0&&(e.classList.add("hidden"),n&&n.
classList.add("hidden"),l&&l.classList.add("hidden"),a&&a.classList.add("hidden"));const w=get("send\
-btn"),x=get("mic-btn"),k=get("mask-btn"),S=isStopMode;if(y>0?(w&&(w.disabled=!0),x&&(x.disabled=!0),
k&&(k.disabled=!0)):S||(w&&(w.disabled=!1),x&&(x.disabled=!1),k&&(k.disabled=!1)),y>0){const C=`Prep\
aring... (${b}/${g})`;e.classList.remove("hidden"),t.innerText=C,o&&(o.innerText=`(${b}/${g})`);let $=b*
100,O=0;for(let R in uploadProgressState.perFilePct)$+=uploadProgressState.perFilePct[R],O++;const q=g>
0?$/(g*100)*100:0,K=`${Math.min(100,q)}%`;n&&i&&(n.classList.remove("hidden"),i.style.width=K),l&&c&&
(l.classList.remove("hidden"),c.style.width=K)}else o&&(o.innerText=""),l&&l.classList.add("hidden"),
f.length>0?(e.classList.remove("hidden"),t.innerText=`${f.length} files ready`,n&&n.classList.add("h\
idden")):(e.classList.add("hidden"),t.innerText="",n&&n.classList.add("hidden"));schedulePromptTokenEstimate()}
r(updateFilePreview,"updateFilePreview");function updateMaskPreview(){const e=get("mask-preview"),t=get(
"mask-name");!e||!t||(currentMaskImage?(e.classList.remove("hidden"),t.innerText=`Mask: ${currentMaskImage.
split("/").pop()}`):(e.classList.add("hidden"),t.innerText=""))}r(updateMaskPreview,"updateMaskPrevi\
ew");const markerToolHints={draw:"\u30DE\u30FC\u30AB\u30FC\uFF08\u8272\u30FB\u900F\u660E\u5EA6\u5909\u66F4\u53EF\uFF09 / \u4E8C\u672C\u6307\u3067\u62E1\u5927",
mosaic:"\u30C9\u30E9\u30C3\u30B0\u3067\u7BC4\u56F2\u30E2\u30B6\u30A4\u30AF\uFF08\u8907\u6570\u8FFD\u52A0\u53EF\uFF09 / \u4E8C\u672C\u6307\u3067\u62E1\u5927",
crop:"\u5916\u5074\u3092\u30C9\u30E9\u30C3\u30B0\u3057\u3066\u5207\u308A\u53D6\u308A / \u4E8C\u672C\u6307\u3067\u62E1\u5927"};
function normalizeMarkerHexColor(e){const t=String(e||"").trim().toLowerCase();if(/^#[0-9a-f]{6}$/.test(
t))return t;if(/^#[0-9a-f]{3}$/.test(t)){const n=t[1],i=t[2],a=t[3];return`#${n}${n}${i}${i}${a}${a}`}
return"#facc15"}r(normalizeMarkerHexColor,"normalizeMarkerHexColor");function markerHexToRgb(e){const t=normalizeMarkerHexColor(
e);return{r:parseInt(t.slice(1,3),16),g:parseInt(t.slice(3,5),16),b:parseInt(t.slice(5,7),16)}}r(markerHexToRgb,
"markerHexToRgb");function clampMarkerOpacityPct(e,t=60){const n=Number(e),i=Number.isFinite(n)?n:t;
return Math.max(MARKER_OPACITY_MIN_PCT,Math.min(MARKER_OPACITY_MAX_PCT,i))}r(clampMarkerOpacityPct,"\
clampMarkerOpacityPct");function formatMarkerOpacityPct(e){const t=Math.round(clampMarkerOpacityPct(
e)*10)/10;return Number.isInteger(t)?String(t):String(t).replace(/\.0$/,"")}r(formatMarkerOpacityPct,
"formatMarkerOpacityPct");function getMarkerStrokeStyle(){const e=markerHexToRgb(markerState.colorHex),
t=Math.max(MARKER_OPACITY_MIN_ALPHA,Math.min(1,Number(markerState.opacity)||.6));return`rgba(${e.r},${e.
g},${e.b},${t})`}r(getMarkerStrokeStyle,"getMarkerStrokeStyle");function syncMarkerColorControls(){const e=normalizeMarkerHexColor(
markerState.colorHex);markerState.colorHex=e;const t=Math.max(MARKER_OPACITY_MIN_ALPHA,Math.min(1,Number(
markerState.opacity)||.6));markerState.opacity=t;const n=t*100,i=formatMarkerOpacityPct(n),a=get("ma\
rker-color-picker");a&&a.value!==e&&(a.value=e);const o=get("marker-opacity");o&&o.value!==i&&(o.value=
i);const l=get("marker-opacity-number");l&&l.value!==i&&(l.value=i);const c=get("marker-opacity-valu\
e");c&&(c.textContent=`${i}%`),document.querySelectorAll("#marker-toolbar .marker-color-chip[data-ma\
rker-color]").forEach(f=>{const g=normalizeMarkerHexColor(f.getAttribute("data-marker-color"));f.classList.
toggle("active",g===e)})}r(syncMarkerColorControls,"syncMarkerColorControls");function setMarkerColor(e){
markerState.colorHex=normalizeMarkerHexColor(e),syncMarkerColorControls()}r(setMarkerColor,"setMarke\
rColor");function setMarkerOpacity(e){const t=clampMarkerOpacityPct(e,60);markerState.opacity=t/100,
syncMarkerColorControls()}r(setMarkerOpacity,"setMarkerOpacity");function setMarkerMode(e){markerState.
mode=e,e!=="mosaic"&&(markerState.mosaicPreviewRect=null);const t=get("marker-tool-draw"),n=get("mar\
ker-tool-mosaic"),i=get("marker-tool-crop");t&&t.classList.toggle("active",e==="draw"),n&&n.classList.
toggle("active",e==="mosaic"),i&&i.classList.toggle("active",e==="crop");const a=get("marker-tool-hi\
nt");a&&(a.textContent=markerState.maskMode?e==="auto"?"\u753B\u50CF\u3092\u30BF\u30C3\u30D7\u3059\u308B\u3068\u8FD1\u4F3C\u8272\u306E\u3064\u306A\u304C\u3063\u305F\u7BC4\u56F2\u3092\u5857\u308A\u307E\u3059":
"\u767D\u304F\u5857\u3063\u305F\u90E8\u5206\u304C\u524A\u9664\u5BFE\u8C61\u306B\u306A\u308A\u307E\u3059 / \u4E8C\u672C\u6307\u3067\u62E1\u5927":
markerToolHints[e]||"");const o=get("marker-crop-reset");o&&o.classList.toggle("hidden",e!=="crop"),
document.querySelectorAll(".marker-edit-only").forEach(C=>C.classList.toggle("hidden",markerState.maskMode));
const l=get("marker-tool-mosaic"),c=get("marker-tool-crop");l&&l.classList.toggle("hidden",markerState.
maskMode),c&&c.classList.toggle("hidden",markerState.maskMode);const d=get("marker-tool-draw"),f=get(
"marker-tool-auto");d&&(d.textContent=markerState.maskMode?"\u30D6\u30E9\u30B7":"\u30DE\u30FC\u30AB\u30FC"),
f&&(f.classList.toggle("hidden",!markerState.maskMode),f.classList.toggle("active",e==="auto")),d&&d.
classList.toggle("active",e==="draw");const g=get("marker-brush-control");g&&g.classList.toggle("hid\
den",markerState.maskMode&&e==="auto");const b=get("marker-auto-tolerance-control");b&&b.classList.toggle(
"hidden",!markerState.maskMode||e!=="auto");const y=get("marker-modal-title"),w=get("marker-modal-de\
scription"),x=get("marker-save");y&&(y.textContent=markerState.maskMode?"\u30DE\u30B9\u30AF\u4F5C\u6210":
"\u753B\u50CF\u7DE8\u96C6"),w&&(w.textContent=markerState.maskMode?"\u767D\u304F\u5857\u3063\u305F\u9818\u57DF\u304C\u524A\u9664\u5BFE\u8C61\u3067\u3059\u3002\u30D6\u30E9\u30B7\u307E\u305F\u306F\u81EA\u52D5\u5857\u308A\u3092\u4F7F\u3048\u307E\u3059\u3002\u30DE\
\u30B9\u30AF\u306F\u5BFE\u8C61\u753B\u50CF\u3068\u540C\u3058\u30B5\u30A4\u30BA\u3067\u4F5C\u6210\u3055\u308C\u307E\u3059\u3002":
"\u30DE\u30FC\u30AB\u30FC\u30FB\u30E2\u30B6\u30A4\u30AF\u30FB\u30C8\u30EA\u30DF\u30F3\u30B0\u304C\u53EF\u80FD\u3067\u3059\u3002\u9001\u4FE1\u6642\u306B\u7DE8\u96C6\u6E08\u307F\u753B\u50CF\u306E\u78BA\u8A8D\u3092\u4FC3\u3057\u307E\u3059\u3002"),
x&&(x.textContent=markerState.maskMode?"\u30DE\u30B9\u30AF\u3092\u4F5C\u6210":"\u4FDD\u5B58\u3057\u3066\u53CD\u6620");
const k=get("marker-canvas");k&&(k.style.pointerEvents=e==="crop"?"none":"auto");const S=get("marker\
-crop-canvas");S&&(S.style.pointerEvents=e==="crop"?"auto":"none"),e==="crop"&&(!markerState.cropRect||
markerState.cropRect.w<=1||markerState.cropRect.h<=1)&&resetCropRectToFull(),renderCropOverlay()}r(setMarkerMode,
"setMarkerMode");function clearCropRect(){resetCropRectToFull(),renderCropOverlay()}r(clearCropRect,
"clearCropRect");function resetCropRectToFull(){const e=get("marker-crop-canvas");if(!e)return;const t=Math.
max(1,e.width||0),n=Math.max(1,e.height||0);t<=1||n<=1||(markerState.cropRect={x:0,y:0,w:t,h:n})}r(resetCropRectToFull,
"resetCropRectToFull");function clampMarkerViewOffset(){if(markerView.scale=Math.min(markerView.maxScale,
Math.max(markerView.minScale,Number(markerView.scale)||1)),markerView.scale<=markerView.minScale+1e-4){
markerView.offsetX=0,markerView.offsetY=0;return}const e=get("marker-stage"),t=get("marker-viewport");
if(!e||!t)return;const n=Math.max(1,e.clientWidth||0),i=Math.max(1,e.clientHeight||0),a=Math.max(1,t.
offsetWidth||t.clientWidth||0),o=Math.max(1,t.offsetHeight||t.clientHeight||0);if(n<=1||i<=1||a<=1||
o<=1)return;const l=(n-a)/2,c=(i-o)/2,d=a*markerView.scale,f=o*markerView.scale,g=Math.min(n*.45,Math.
max(24,n*.12)),b=Math.min(i*.45,Math.max(24,i*.12)),y=g-l-d,w=n-g-l,x=b-c-f,k=i-b-c,S=r((C,$,O)=>Number.
isFinite(C)?$>O?($+O)/2:Math.min(O,Math.max($,C)):0,"clampOffset");markerView.offsetX=S(markerView.offsetX,
y,w),markerView.offsetY=S(markerView.offsetY,x,k)}r(clampMarkerViewOffset,"clampMarkerViewOffset");function applyMarkerTransform(){
const e=get("marker-viewport");e&&(clampMarkerViewOffset(),e.style.transform=`translate(${markerView.
offsetX}px, ${markerView.offsetY}px) scale(${markerView.scale})`)}r(applyMarkerTransform,"applyMarke\
rTransform");function resetMarkerTransform(){markerView.scale=1,markerView.offsetX=0,markerView.offsetY=
0,applyMarkerTransform()}r(resetMarkerTransform,"resetMarkerTransform");function getRowMarkerKey(e){
return e&&(e.dataset.uploadId||e.getAttribute("data-filename"))||null}r(getRowMarkerKey,"getRowMarke\
rKey");function setRowMarkerState(e,t){const n=getRowMarkerKey(e);n&&(t?markerAppliedUploads.add(n):
markerAppliedUploads.delete(n));const i=e?e.querySelector(".upload-marker-tag"):null;i&&i.classList.
toggle("hidden",!t)}r(setRowMarkerState,"setRowMarkerState");function hasMarkerHint(){return markerAppliedUploads.
size>0}r(hasMarkerHint,"hasMarkerHint");function normalizeAttachmentSource(e){const t=String(e||"").
trim().toLowerCase();return t==="library"||t==="lib"?"library":t==="upload"||t==="uploaded"?"upload":
"unknown"}r(normalizeAttachmentSource,"normalizeAttachmentSource");function normalizeAttachmentDisplayName(e){
if(e==null)return"";let t=String(e).replace(/\u0000/g,"");return t=t.replace(/\r/g," ").replace(/\n/g,
" ").replace(/\t/g," "),t=t.trim(),!t||(t=t.split("/").pop().split("\\").pop().trim(),t=t.replace(/\s{2,}/g,
" "),t=t.replace(/[<>:"/\\|?*]+/g,"_"),!t||t==="."||t==="..")?"":(t.length>180&&(t=t.slice(0,180).trim()),
t)}r(normalizeAttachmentDisplayName,"normalizeAttachmentDisplayName");function defaultAttachmentDisplayName(e){
const t=normalizeAttachmentPath(e);return t?t.split("/").pop()||t:""}r(defaultAttachmentDisplayName,
"defaultAttachmentDisplayName");function setAttachmentNameForPath(e,t){const n=normalizeAttachmentPath(
e);if(!n)return;const i=normalizeAttachmentDisplayName(t)||defaultAttachmentDisplayName(n);i&&attachmentNameByPath.
set(n,i)}r(setAttachmentNameForPath,"setAttachmentNameForPath");function getAttachmentNameForPath(e){
const t=normalizeAttachmentPath(e);if(!t)return"";const n=normalizeAttachmentDisplayName(attachmentNameByPath.
get(t));return n||defaultAttachmentDisplayName(t)}r(getAttachmentNameForPath,"getAttachmentNameForPa\
th");function setRowAttachmentName(e,t){if(!e)return;const n=normalizeAttachmentDisplayName(t)||getAttachmentNameForPath(
e.getAttribute("data-filename"))||"file";e.dataset.displayName=n;const i=e.querySelector(".truncate");
i&&(i.textContent=n);const a=e.getAttribute("data-filename");a&&setAttachmentNameForPath(a,n)}r(setRowAttachmentName,
"setRowAttachmentName");function isRowAttachmentNameCustomized(e){return!!(e&&e.dataset.sendNameCustomized===
"1")}r(isRowAttachmentNameCustomized,"isRowAttachmentNameCustomized");function setRowAttachmentNameCustomized(e,t){
e&&(e.dataset.sendNameCustomized=t?"1":"")}r(setRowAttachmentNameCustomized,"setRowAttachmentNameCus\
tomized");function getRowDefaultAttachmentName(e){if(!e)return"file";const t=e.getAttribute("data-fi\
lename");if(t)return defaultAttachmentDisplayName(t)||"file";const n=normalizeAttachmentDisplayName(
e.dataset.defaultDisplayName);return n||normalizeAttachmentDisplayName(e.dataset.displayName)||"file"}
r(getRowDefaultAttachmentName,"getRowDefaultAttachmentName");function promptRowAttachmentName(e){if(!e)
return;const t=getRowAttachmentName(e)||getRowDefaultAttachmentName(e)||"file",n=prompt("\u9001\u4FE1\u6642\u306E\u30D5\u30A1\u30A4\u30EB\u540D\u3092\u5165\
\u529B\u3057\u3066\u304F\u3060\u3055\u3044\uFF08\u7A7A\u6B04\u3067\u30C7\u30D5\u30A9\u30EB\u30C8\u306B\u623B\u3059\uFF09",
t);if(n===null)return;const i=normalizeAttachmentDisplayName(n);if(!i){const a=getRowDefaultAttachmentName(
e);setRowAttachmentName(e,a),setRowAttachmentNameCustomized(e,!1),showToast("\u9001\u4FE1\u540D\u3092\u30C7\u30D5\u30A9\u30EB\u30C8\u306B\u623B\u3057\u307E\u3057\u305F",
"success");return}setRowAttachmentName(e,i),setRowAttachmentNameCustomized(e,!0),showToast("\u9001\u4FE1\u540D\u3092\u66F4\u65B0\u3057\u307E\
\u3057\u305F","success")}r(promptRowAttachmentName,"promptRowAttachmentName");function getRowAttachmentName(e){
if(!e)return"";const t=e.getAttribute("data-filename"),n=getAttachmentNameForPath(t);if(n)return n;const i=normalizeAttachmentDisplayName(
e.dataset.displayName);if(i)return i;const a=e.querySelector(".truncate"),o=normalizeAttachmentDisplayName(
a?a.textContent:"");return o||getAttachmentNameForPath(t)}r(getRowAttachmentName,"getRowAttachmentNa\
me");function setAttachmentSourceForPath(e,t){const n=normalizeAttachmentPath(e);if(!n)return;const i=normalizeAttachmentSource(
t);i!=="unknown"&&attachmentSourceByPath.set(n,i)}r(setAttachmentSourceForPath,"setAttachmentSourceF\
orPath");function getAttachmentSourceForPath(e){const t=normalizeAttachmentPath(e);return t?normalizeAttachmentSource(
attachmentSourceByPath.get(t)):"unknown"}r(getAttachmentSourceForPath,"getAttachmentSourceForPath");
function setRowAttachmentSource(e,t){if(!e)return;const n=normalizeAttachmentSource(t);e.dataset.fileSource=
n;const i=e.getAttribute("data-filename");i&&setAttachmentSourceForPath(i,n)}r(setRowAttachmentSource,
"setRowAttachmentSource");function getRowAttachmentSource(e){if(!e)return"unknown";const t=normalizeAttachmentSource(
e.dataset.fileSource);if(t!=="unknown")return t;const n=e.getAttribute("data-filename");return getAttachmentSourceForPath(
n)}r(getRowAttachmentSource,"getRowAttachmentSource");function getRowOriginalAttachmentSource(e){if(!e)
return"unknown";const t=normalizeAttachmentSource(e.dataset.originalSource);if(t!=="unknown")return t;
const n=e.getAttribute("data-original-filename");return getAttachmentSourceForPath(n)}r(getRowOriginalAttachmentSource,
"getRowOriginalAttachmentSource");function prepareMarkerBaseCanvas(e,t,n){const i=document.createElement(
"canvas");i.width=t,i.height=n;const a=i.getContext("2d");a?(a.drawImage(e,0,0,t,n),markerState.baseImageData=
a.getImageData(0,0,t,n),markerState.baseCanvas=i):(markerState.baseImageData=null,markerState.baseCanvas=
null)}r(prepareMarkerBaseCanvas,"prepareMarkerBaseCanvas");function renderCropOverlay(){const e=get(
"marker-crop-canvas");if(!e)return;const t=e.getContext("2d");if(!t)return;t.clearRect(0,0,e.width,e.
height);const n=r((l,c,d=null,f=!1)=>{if(!l)return;const g=Math.max(0,l.x),b=Math.max(0,l.y),y=Math.
max(1,l.w),w=Math.max(1,l.h);d&&(t.fillStyle=d,t.fillRect(g,b,y,w)),t.save(),f&&t.setLineDash([6,4]),
t.strokeStyle=c,t.lineWidth=2,t.strokeRect(g+.5,b+.5,Math.max(1,y-1),Math.max(1,w-1)),t.restore()},"\
drawRect"),i=markerState.cropRect,a=i&&i.x===0&&i.y===0&&Math.abs(i.w-e.width)<1&&Math.abs(i.h-e.height)<
1;if(i&&(markerState.mode==="crop"||!a)){t.fillStyle="rgba(0,0,0,0.35)",t.fillRect(0,0,e.width,e.height);
const l=Math.max(0,i.x),c=Math.max(0,i.y),d=Math.max(1,i.w),f=Math.max(1,i.h);t.clearRect(l,c,d,f),markerState.
mode==="crop"?n(i,"rgba(250,204,21,0.9)"):n(i,"rgba(250,204,21,0.4)")}if(markerState.mode==="crop"||
markerState.mode!=="mosaic")return;(Array.isArray(markerState.mosaicRects)?markerState.mosaicRects:[]).
forEach(l=>n(l,"rgba(250,204,21,0.9)","rgba(250,204,21,0.10)")),markerState.mosaicPreviewRect&&n(markerState.
mosaicPreviewRect,"rgba(56,189,248,0.95)","rgba(56,189,248,0.14)",!0)}r(renderCropOverlay,"renderCro\
pOverlay");function collectImageUrlsForSend(){return collectAttachmentItemsForSend().map(e=>e.path)}
r(collectImageUrlsForSend,"collectImageUrlsForSend");function collectAttachmentItemsForSend(){const e=[],
t=new Map,n=r((a,o,l)=>{const c=normalizeAttachmentPath(a);if(!c)return;const d=normalizeAttachmentSource(
o),f=normalizeAttachmentDisplayName(l)||getAttachmentNameForPath(c),g=t.get(c);if(g===void 0){const w=e.
length;t.set(c,w),e.push({path:c,source:d,name:f});return}const b=e[g];if(!b)return;const y=normalizeAttachmentSource(
b.source);(y==="unknown"&&d!=="unknown"||y==="library"&&d==="upload")&&(b.source=d),!normalizeAttachmentDisplayName(
b.name)&&f&&(b.name=f)},"pushItem"),i=get("upload-list");return i&&i.querySelectorAll("[data-filenam\
e]").forEach(a=>{const o=a.getAttribute("data-filename");n(o,getRowAttachmentSource(a),getRowAttachmentName(
a));const l=a.getAttribute("data-original-filename");a.dataset.attachOriginal==="1"&&n(l,getRowOriginalAttachmentSource(
a),getAttachmentNameForPath(l))}),currentImageUrls&&currentImageUrls.length&&currentImageUrls.forEach(
a=>{n(a,getAttachmentSourceForPath(a),getAttachmentNameForPath(a))}),e}r(collectAttachmentItemsForSend,
"collectAttachmentItemsForSend");function collectUploadedImageUrlsForSend(){return collectAttachmentItemsForSend().
filter(e=>normalizeAttachmentSource(e.source)==="upload").map(e=>e.path)}r(collectUploadedImageUrlsForSend,
"collectUploadedImageUrlsForSend");function purgeUnsupportedAttachments(e=!0){const t=getModelMediaSupport(
get("model-select").value);let n=0,i=0;if(Array.isArray(currentImageUrls)&&currentImageUrls.length){
const o=[];currentImageUrls.forEach(l=>{const c=normalizeAttachmentPath(l);if(!c)return;const d=isAudioPath(
c),f=isVideoPath(c);if(d&&!t.audio||f&&!t.video){d&&(n+=1),f&&(i+=1);return}o.push(c)}),o.length!==currentImageUrls.
length&&(currentImageUrls=o)}const a=get("upload-list");if(a&&(a.querySelectorAll("[data-filename]").
forEach(o=>{const l=o.getAttribute("data-filename");l&&!currentImageUrls.includes(l)&&(isAudioPath(l)||
isVideoPath(l))&&(setRowMarkerState(o,!1),o.remove())}),a.children.length===0&&(a.innerHTML='<div cl\
ass="text-xs text-gray-500">\u307E\u3060\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u304C\u3042\u308A\u307E\u305B\u3093\u3002</div>')),
updateFilePreview(),e&&(n||i)){const o=[];n&&o.push(`${n}\u4EF6\u306E\u97F3\u58F0`),i&&o.push(`${i}\u4EF6\
\u306E\u52D5\u753B`),showToast(`\u3053\u306E\u30E2\u30C7\u30EB\u306F${o.join("\u30FB")}\u5165\u529B\u306B\u975E\u5BFE\u5FDC\u306E\u305F\u3081\u524A\u9664\u3057\u307E\
\u3057\u305F`,"error",!0)}}r(purgeUnsupportedAttachments,"purgeUnsupportedAttachments");function getRowImageSource(e){
if(!e)return"";const t=e.getAttribute("data-local-url");if(t)return t;const n=e.getAttribute("data-f\
ilename");return n?buildFileUrl(n):""}r(getRowImageSource,"getRowImageSource");function buildFileUrl(e){
const t=normalizeAttachmentPath(e);return t?FILE_BASE_URL+t:""}r(buildFileUrl,"buildFileUrl");function buildAttachmentPreviewUrl(e){
const t=normalizeAttachmentPath(e);return t?isImagePath(t)?FILE_THUMB_BASE_URL+t:FILE_BASE_URL+t:""}
r(buildAttachmentPreviewUrl,"buildAttachmentPreviewUrl"),window.closeMarkerModal=(e=!1)=>{hideModal(
"marker-modal"),!e&&location.pathname==="/edit-image"&&history.back()};function openMarkerModalForRow(e,t=!1){
const n=getRowImageSource(e);if(!n){showToast("\u753B\u50CF\u304C\u8AAD\u307F\u8FBC\u3081\u307E\u305B\u3093\u3067\u3057\u305F",
"error",!0);return}markerState.row=e,markerState.maskMode=t;const i=e?e.querySelector(".truncate"):null;
markerState.filename=i?i.textContent.trim():"image.png",markerState.hasStroke=!1,markerState.history=
[],markerState.naturalWidth=0,markerState.naturalHeight=0,markerState.cropRect=null,markerState.mosaicRects=
[],markerState.mosaicPreviewRect=null,markerState.baseCanvas=null,markerState.baseImageData=null,setMarkerMode(
"draw");const a=get("marker-attach-original");a&&(a.checked=e.dataset.attachOriginal==="1");const o=get(
"marker-image"),l=get("marker-canvas"),c=get("marker-crop-canvas");if(l){const d=l.getContext("2d");
d&&d.clearRect(0,0,l.width,l.height)}if(c){const d=c.getContext("2d");d&&d.clearRect(0,0,c.width,c.height)}
resetMarkerTransform(),showModal("marker-modal"),location.pathname!=="/edit-image"&&history.pushState(
{modal:"marker"},"","/edit-image"),o&&(o.onload=()=>{if(!get("marker-stage")||!l)return;const f=Math.
max(1,Math.floor(o.clientWidth)),g=Math.max(1,Math.floor(o.clientHeight));l.width=f,l.height=g,l.style.
width=`${f}px`,l.style.height=`${g}px`,l.style.left="0px",l.style.top="0px",c&&(c.width=f,c.height=g,
c.style.width=`${f}px`,c.style.height=`${g}px`,c.style.left="0px",c.style.top="0px"),markerState.naturalWidth=
o.naturalWidth||f,markerState.naturalHeight=o.naturalHeight||g;const b=l.getContext("2d");b&&b.clearRect(
0,0,l.width,l.height),prepareMarkerBaseCanvas(o,f,g),saveMarkerHistory(),markerState.mode==="crop"&&
!markerState.cropRect&&resetCropRectToFull(),renderCropOverlay(),resetMarkerTransform()},o.src=n)}r(
openMarkerModalForRow,"openMarkerModalForRow");let uploadProgressState={total:0,completed:0,active:0,
perFilePct:{}};const uploadCancelTokens=new Set;let uploadGeneration=0;function isUploadCancelled(e){
return!!(e&&(e.generation!==void 0&&e.generation!==uploadGeneration||e.uploadId&&uploadCancelTokens.
has(e.uploadId)||e.row&&!e.row.isConnected))}r(isUploadCancelled,"isUploadCancelled");function updateGlobalUploadProgress(e,t){
uploadProgressState.perFilePct.hasOwnProperty(e)&&(uploadProgressState.perFilePct[e]=t,updateFilePreview())}
r(updateGlobalUploadProgress,"updateGlobalUploadProgress");function resetUploadState(){uploadGeneration++,
browserFastLocalFiles.forEach(l=>{const c=l&&l.rowObj?l.rowObj.row:null,d=c?c.getAttribute("data-loc\
al-url"):null;d&&URL.revokeObjectURL(d)}),browserFastLocalFiles.clear(),waifu2xLocalFiles.forEach(l=>{
const c=l&&l.rowObj?l.rowObj.row:null,d=c?c.getAttribute("data-local-url"):null;d&&URL.revokeObjectURL(
d)}),waifu2xLocalFiles.clear(),currentImageUrls=[],currentMaskImage=null,uploadProgressState={total:0,
completed:0,active:0,perFilePct:{}},uploadCancelTokens.clear(),markerAppliedUploads.clear();const e=get(
"file-preview");e&&e.classList.add("hidden");const t=get("file-preview-thumbs");t&&(t.innerHTML="",t.
classList.add("hidden"));const n=get("upload-list");n&&(n.innerHTML='<div class="text-xs text-gray-5\
00">\u307E\u3060\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u304C\u3042\u308A\u307E\u305B\u3093\u3002</div>'),
updateFilePreview(),updateMaskPreview();const i=get("file-input");i&&(i.value="");const a=get("photo\
-input");a&&(a.value="");const o=get("mask-input");o&&(o.value="")}r(resetUploadState,"resetUploadSt\
ate");async function uploadMaskFile(e){if(!e)return!1;const t=new FormData;t.append("file",e);try{const n=await fetch(
CHAT_CONFIG.urls.upload,{method:"POST",body:t}),i=await n.json();if(n.ok&&i.filename)return currentMaskImage=
i.filename,updateMaskPreview(),!0;showToast(i.error||"Mask upload failed","error",!0)}catch{showToast(
"Mask upload failed","error",!0)}return!1}r(uploadMaskFile,"uploadMaskFile");function setCameraCaptureStatus(e,t=!1){
const n=get("camera-status");n&&(n.textContent=e||"",n.classList.toggle("text-red-300",!!t),n.classList.
toggle("text-gray-400",!t))}r(setCameraCaptureStatus,"setCameraCaptureStatus");function updateCameraCapturePendingUi(){
const e=cameraCapturePendingFiles.length,t=get("camera-attach-btn");t&&(t.disabled=e===0||cameraCaptureBusy,
t.textContent=e?`\u6DFB\u4ED8 (${e})`:"\u6DFB\u4ED8 (0)");const n=get("camera-clear-btn");n&&(n.disabled=
e===0||cameraCaptureBusy);const i=get("camera-capture-preview-list");i&&(i.innerHTML="",cameraCapturePendingPreviewUrls.
forEach((a,o)=>{const l=document.createElement("div");l.className="relative rounded overflow-hidden \
border border-gray-700 bg-black aspect-square",l.innerHTML=`
                        <img src="${a}" alt="capture ${o+1}" class="w-full h-full object-cover block\
">
                        <div class="absolute bottom-0 right-0 text-[10px] px-1 py-0.5 bg-black/70 te\
xt-white">${o+1}</div>
                    `,i.appendChild(l)}),i.classList.toggle("hidden",e===0))}r(updateCameraCapturePendingUi,
"updateCameraCapturePendingUi");function resetCameraCapturePending(e={}){for(;cameraCapturePendingPreviewUrls.
length;){const t=cameraCapturePendingPreviewUrls.pop();try{URL.revokeObjectURL(t)}catch{}}cameraCapturePendingFiles.
length=0,updateCameraCapturePendingUi(),e.keepStatus||setCameraCaptureStatus(cameraCaptureStream?"\u64AE\u5F71\
\u3057\u3066\u8FFD\u52A0\u3067\u304D\u307E\u3059\u3002\u6700\u5F8C\u306B\u300C\u6DFB\u4ED8\u300D\u3092\u62BC\u3057\u3066\u304F\u3060\u3055\u3044\u3002":
"\u30AB\u30E1\u30E9\u3092\u8D77\u52D5\u4E2D...")}r(resetCameraCapturePending,"resetCameraCapturePend\
ing");function stopCameraCaptureStream(){const e=get("camera-video");if(e&&e.srcObject){try{e.pause()}catch{}
e.srcObject=null}if(cameraCaptureStream)try{cameraCaptureStream.getTracks().forEach(i=>{try{i.stop()}catch{}})}catch{}
cameraCaptureStream=null,cameraCaptureBusy=!1;const t=get("camera-capture-btn");t&&(t.disabled=!0);const n=get(
"camera-switch-btn");n&&(n.disabled=!0)}r(stopCameraCaptureStream,"stopCameraCaptureStream");async function startCameraCaptureStream(e="\
environment"){const t=get("camera-video");if(!t)throw new Error("camera video element not found");if(!navigator.
mediaDevices||!navigator.mediaDevices.getUserMedia)throw new Error("\u3053\u306E\u30D6\u30E9\u30A6\u30B6\u306F\u30AB\u30E1\u30E9API\u306B\u5BFE\u5FDC\u3057\u3066\u3044\u307E\u305B\u3093");
stopCameraCaptureStream(),setCameraCaptureStatus("\u30AB\u30E1\u30E9\u3092\u8D77\u52D5\u4E2D...");const n=get(
"camera-switch-btn");n&&(n.disabled=!0);const i=[{video:{facingMode:{ideal:e},width:{ideal:1920},height:{
ideal:1080}},audio:!1},{video:{facingMode:e},audio:!1},{video:!0,audio:!1}];let a=null;for(const o of i)
try{const l=await navigator.mediaDevices.getUserMedia(o);cameraCaptureStream=l,t.srcObject=l;try{await t.
play()}catch{}const c=l.getVideoTracks&&l.getVideoTracks()[0],d=c&&c.getSettings?c.getSettings():{},
f=String(d.facingMode||"").toLowerCase();f==="user"||f==="environment"?cameraCaptureFacingMode=f:cameraCaptureFacingMode=
e;const g=get("camera-capture-btn");return g&&(g.disabled=!1),n&&(n.disabled=!1),setCameraCaptureStatus(
cameraCapturePendingFiles.length>0?`${cameraCapturePendingFiles.length}\u679A\u64AE\u5F71\u6E08\u307F\u3002\u7D9A\u3051\u3066\u64AE\u5F71\u3059\u308B\u304B\u300C\u6DFB\u4ED8\u300D\u3092\u62BC\u3057\u3066\u304F\u3060\u3055\u3044\u3002`:
"\u64AE\u5F71\u3057\u3066\u8FFD\u52A0\u3067\u304D\u307E\u3059\u3002\u6700\u5F8C\u306B\u300C\u6DFB\u4ED8\u300D\u3092\u62BC\u3057\u3066\u304F\u3060\u3055\u3044\u3002"),
updateCameraCapturePendingUi(),l}catch(l){a=l}throw a||new Error("\u30AB\u30E1\u30E9\u3092\u8D77\u52D5\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F")}
r(startCameraCaptureStream,"startCameraCaptureStream");async function openCameraCaptureModal(){if(!window.
isSecureContext&&location.hostname!=="localhost"&&location.hostname!=="127.0.0.1"){showToast("\u30AB\u30E1\u30E9\u8D77\u52D5\u306F\
 HTTPS / localhost \u74B0\u5883\u3067\u5229\u7528\u3067\u304D\u307E\u3059\u3002\u5199\u771F\u9078\u629E\u306B\u5207\u308A\u66FF\u3048\u307E\u3059\u3002",
"warning",!0);const e=get("photo-input");e&&e.click();return}resetCameraCapturePending({keepStatus:!0}),
updateCameraCapturePendingUi(),showModal("camera-capture-modal"),location.pathname!=="/camera"&&history.
pushState({modal:"camera"},"","/camera");try{await startCameraCaptureStream(cameraCaptureFacingMode||
"environment")}catch(e){const t=e&&e.message?e.message:"\u30AB\u30E1\u30E9\u3092\u8D77\u52D5\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F";
setCameraCaptureStatus(t,!0),showToast(t,"error",!0);const n=get("camera-capture-btn");n&&(n.disabled=
!0);const i=get("camera-attach-btn");i&&(i.disabled=!0)}}r(openCameraCaptureModal,"openCameraCapture\
Modal");function closeCameraCaptureModal(e={}){const t=e.skipHistory||!1;hideModal("camera-capture-m\
odal",e),!t&&location.pathname==="/camera"&&history.back()}r(closeCameraCaptureModal,"closeCameraCap\
tureModal");async function toggleCameraCaptureFacing(){if(cameraCaptureBusy)return;const e=get("came\
ra-switch-btn");e&&(e.disabled=!0);const t=String(cameraCaptureFacingMode||"").toLowerCase()==="user"?
"environment":"user";cameraCaptureFacingMode=t;try{await startCameraCaptureStream(t)}catch(n){const i=n&&
n.message?n.message:"\u30AB\u30E1\u30E9\u5207\u66FF\u306B\u5931\u6557\u3057\u307E\u3057\u305F";setCameraCaptureStatus(
i,!0),showToast(i,"error",!0)}finally{e&&get("camera-capture-modal")&&!get("camera-capture-modal").classList.
contains("hidden")&&(e.disabled=!1)}}r(toggleCameraCaptureFacing,"toggleCameraCaptureFacing");function buildCameraCaptureFilename(){
const e=new Date,t=r(a=>String(a).padStart(2,"0"),"pad"),n=String(e.getMilliseconds()).padStart(3,"0");
cameraCaptureSequence=(cameraCaptureSequence+1)%1e3;const i=String(cameraCaptureSequence).padStart(3,
"0");return`camera_${e.getFullYear()}${t(e.getMonth()+1)}${t(e.getDate())}_${t(e.getHours())}${t(e.getMinutes())}${t(
e.getSeconds())}_${n}_${i}.jpg`}r(buildCameraCaptureFilename,"buildCameraCaptureFilename");async function captureCameraShot(){
if(cameraCaptureBusy)return;const e=get("camera-video"),t=get("camera-canvas"),n=get("camera-capture\
-modal");if(!e||!t||!n)return;if(!e.videoWidth||!e.videoHeight){showToast("\u30AB\u30E1\u30E9\u6620\u50CF\u306E\u6E96\u5099\u4E2D\u3067\u3059\u3002\u5C11\u3057\u5F85\u3063\u3066\u304B\u3089\u518D\u5EA6\u304A\u8A66\u3057\u304F\
\u3060\u3055\u3044\u3002","warning",!0);return}cameraCaptureBusy=!0;const i=get("camera-capture-btn");
i&&(i.disabled=!0);const a=get("camera-attach-btn");a&&(a.disabled=!0),setCameraCaptureStatus("\u64AE\u5F71\u4E2D..\
.");try{t.width=e.videoWidth,t.height=e.videoHeight;const o=t.getContext("2d");if(!o)throw new Error(
"\u64AE\u5F71\u51E6\u7406\u306B\u5931\u6557\u3057\u307E\u3057\u305F");o.drawImage(e,0,0,t.width,t.height);
const l=await new Promise((d,f)=>{t.toBlob(g=>{g?d(g):f(new Error("\u753B\u50CF\u306E\u751F\u6210\u306B\u5931\u6557\u3057\u307E\u3057\u305F"))},
"image/jpeg",.92)}),c=new File([l],buildCameraCaptureFilename(),{type:"image/jpeg",lastModified:Date.
now()});cameraCapturePendingFiles.push(c),cameraCapturePendingPreviewUrls.push(URL.createObjectURL(l)),
updateCameraCapturePendingUi(),setCameraCaptureStatus(`${cameraCapturePendingFiles.length}\u679A\u64AE\u5F71\u6E08\u307F\u3002\u7D9A\u3051\u3066\u64AE\
\u5F71\u3059\u308B\u304B\u300C\u6DFB\u4ED8\u300D\u3092\u62BC\u3057\u3066\u304F\u3060\u3055\u3044\u3002`)}catch(o){
const l=o&&o.message?o.message:"\u64AE\u5F71\u306B\u5931\u6557\u3057\u307E\u3057\u305F";setCameraCaptureStatus(
l,!0),showToast(l,"error",!0)}finally{cameraCaptureBusy=!1,i&&n&&!n.classList.contains("hidden")&&(i.
disabled=!1),updateCameraCapturePendingUi()}}r(captureCameraShot,"captureCameraShot");async function attachCameraCapturedFiles(){
if(cameraCaptureBusy)return;if(!cameraCapturePendingFiles.length){showToast("\u5148\u306B\u64AE\u5F71\u3057\u3066\u304F\u3060\u3055\u3044",
"warning",!0);return}const e=get("camera-capture-modal");cameraCaptureBusy=!0;const t=get("camera-ca\
pture-btn"),n=get("camera-switch-btn"),i=get("camera-attach-btn"),a=get("camera-clear-btn");t&&(t.disabled=
!0),n&&(n.disabled=!0),i&&(i.disabled=!0),a&&(a.disabled=!0);const o=Array.from(cameraCapturePendingFiles).
reverse();closeCameraCaptureModal({skipReset:!0}),cameraCaptureBusy=!0,setCameraCaptureStatus(`${o.length}\
\u679A\u3092\u6DFB\u4ED8\u4E2D...`);try{if(get("camera-split-enabled").checked)await openImageSplit(
o);else{const c=(await handleFiles(o,{openModal:!1,cameraCapture:!0})).filter(Boolean).length;c>0&&showToast(
`${c}\u679A\u306E\u753B\u50CF\u3092\u6DFB\u4ED8\u3057\u307E\u3057\u305F`,"success"),c<o.length&&(showToast(
"\u6DFB\u4ED8\u3067\u304D\u306A\u304B\u3063\u305F\u753B\u50CF\u306F\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u753B\u9762\u304B\u3089\u518D\u8A66\u884C\u3067\u304D\u307E\u3059\u3002",
"warning",!0),openUploadModal())}}catch(l){const c=l&&l.message?l.message:"\u64AE\u5F71\u753B\u50CF\u306E\u6DFB\u4ED8\u306B\u5931\u6557\u3057\u307E\u3057\u305F";
showToast(c,"error",!0)}finally{cameraCaptureBusy=!1,resetCameraCapturePending({keepStatus:!0}),e&&!e.
classList.contains("hidden")&&(t&&(t.disabled=!1),n&&(n.disabled=!1),updateCameraCapturePendingUi())}}
r(attachCameraCapturedFiles,"attachCameraCapturedFiles");function openUploadModal(){typeof window.hideDropOverlay==
"function"&&window.hideDropOverlay(),syncUploadRowsFromCurrent(),showModal("upload-modal"),location.
pathname!=="/upload"&&history.pushState({modal:"upload"},"","/upload");const e=get("vision-model-inf\
o");if(e){const n=(get("model-select")?get("model-select").value:"").toLowerCase(),i=n==="deepseek-v\
4.1-flash"||n==="deepseek-v4-flash-vision-exp",a=["glm-5.3-flash","glm-5.3-flashx","glm-4.6v","glm-4\
.6v-flashx","glm-4.6v-flash","glm-4.5v"].includes(n),o=n.includes("deepseek")&&!i||n.startsWith("glm\
-")&&!a;e.classList.toggle("hidden",!o)}_syncVisionModelDisplay()}r(openUploadModal,"openUploadModal");
function _syncVisionModelDisplay(){const e=get("vision-model-display");if(!e)return;const t=currentVisionModel;
if(t){let n=t;MODELS.forEach(i=>(i.items||[]).forEach(a=>{a.id===t&&(n=a.name)})),e.textContent=n}else
e.textContent="\u8A2D\u5B9A\u304B\u3089\u9078\u629E"}r(_syncVisionModelDisplay,"_syncVisionModelDisp\
lay");function _openVisionModelSelector(){window._visionPickerActive=!0,openModelModal(),setTimeout(
()=>{const e=get("model-search");e&&(e.value=""),renderModelList("")},50)}r(_openVisionModelSelector,
"_openVisionModelSelector");function closeUploadModal(e=!1){typeof window.hideDropOverlay=="function"&&
window.hideDropOverlay(),hideModal("upload-modal"),!e&&location.pathname==="/upload"&&history.back()}
r(closeUploadModal,"closeUploadModal");function syncUploadRowsFromCurrent(){const e=get("upload-list");
if(!e)return;const t=new Set;e.querySelectorAll("[data-filename]").forEach(n=>{const i=n.getAttribute(
"data-filename");i&&t.add(i)}),currentImageUrls.forEach(n=>{t.has(n)||addStoredUploadRow(n,{source:getAttachmentSourceForPath(
n),displayName:getAttachmentNameForPath(n)})}),e.children.length===0&&(e.innerHTML='<div class="text\
-xs text-gray-500">\u307E\u3060\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u304C\u3042\u308A\u307E\u305B\u3093\u3002</div>')}
r(syncUploadRowsFromCurrent,"syncUploadRowsFromCurrent");function decrementUploadTotal(e){uploadProgressState.
total>0&&uploadProgressState.total--,uploadProgressState.perFilePct.hasOwnProperty(e)&&(delete uploadProgressState.
perFilePct[e],uploadProgressState.active>0&&uploadProgressState.active--),uploadProgressState.active<=
0&&(uploadProgressState.total=0,uploadProgressState.completed=0,uploadProgressState.active=0,uploadProgressState.
perFilePct={}),updateFilePreview()}r(decrementUploadTotal,"decrementUploadTotal");function addStoredUploadRow(e,t={}){
if(!e||(e=normalizeAttachmentPath(e),!e))return null;const n=normalizeAttachmentSource(t.source),i=get(
"upload-list");if(!i)return null;i.children.length===1&&i.children[0].classList.contains("text-gray-\
500")&&(i.innerHTML="");const a=e.split("/").pop()||e,o=normalizeAttachmentDisplayName(t.displayName)||
getAttachmentNameForPath(e)||a,l=(a.split(".").pop()||"").toLowerCase(),c=["png","jpg","jpeg","webp",
"gif"].includes(l),d=buildFileUrl(e),f=c?buildAttachmentPreviewUrl(e):d,g=`lib_${Date.now()}_${Math.
random().toString(36).slice(2,8)}`,b=document.createElement("div");b.className="upload-row ui-enter \
bg-gray-900/60 rounded p-2",b.dataset.uploadId=g,b.setAttribute("data-filename",e),b.dataset.fileSource=
n,b.dataset.displayName=o,b.dataset.defaultDisplayName=o,b.dataset.sendNameCustomized="";const y=escapeHtml(
o),w=c&&!browserFastModeEnabled?'<button class="upload-marker text-[10px] border rounded px-2 py-1">\
\u753B\u50CF\u7DE8\u96C6</button>':"",x=c&&isDenoisableStaticImageUrl(d,o)?'<button class="upload-de\
noise text-[10px] border rounded px-2 py-1" title="\u7AEF\u672B\u5185\u3067\u30CE\u30A4\u30BA\u9664\u53BB">\u30CE\u30A4\u30BA\u9664\u53BB</button>':
"",k=c?`<img src="${f}" loading="lazy" decoding="async" class="upload-preview w-12 h-12 object-cover\
 rounded border border-gray-700 cursor-pointer" alt="${y}">`:'<div class="upload-preview w-12 h-12 b\
g-gray-800 rounded border border-gray-700 flex items-center justify-center text-gray-400 text-sm cur\
sor-pointer">FILE</div>';b.innerHTML=`
                <div class="flex items-center gap-3">
                    ${k}
                    <div class="flex-1 min-w-0">
                        <div class="truncate text-xs text-gray-200">${y}</div>
                        <div class="flex items-center gap-2">
                            <div class="upload-status text-[10px] text-gray-400">ready</div>
                            <span class="upload-marker-tag hidden">\u7DE8\u96C6\u6E08\u307F</span>
                        </div>
                    </div>
                    <div class="flex items-center gap-1 flex-wrap justify-end">
                        ${x}
                        ${w}
                        <button class="upload-send-name text-[10px] text-gray-300 hover:text-white b\
order border-gray-700 rounded px-2 py-1">\u9001\u4FE1\u540D</button>
                        <button class="upload-remove text-[10px] text-gray-400 hover:text-red-400 bo\
rder border-gray-700 rounded px-2 py-1">\u524A\u9664</button>
                    </div>
                </div>
                <div class="upload-progress h-2 rounded mt-2 overflow-hidden">
                    <div style="width:100%"></div>
                </div>
            `;const S=b.querySelector(".upload-preview");S&&(S.onclick=()=>openFileViewer(d,getRowAttachmentName(
b)||o));const C=b.querySelector(".upload-send-name");C&&(C.onclick=()=>promptRowAttachmentName(b));const $=b.
querySelector(".upload-remove");$&&($.onclick=()=>{uploadCancelTokens.add(g),browserFastLocalFiles.delete(
g),waifu2xLocalFiles.delete(g),decrementUploadTotal(g);const K=b.getAttribute("data-filename");K&&(currentImageUrls=
currentImageUrls.filter(R=>R!==K)),setRowMarkerState(b,!1),b.remove(),updateFilePreview(),i.children.
length===0&&(i.innerHTML='<div class="text-xs text-gray-500">\u307E\u3060\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u304C\u3042\u308A\u307E\u305B\u3093\u3002</div>')});
const O=b.querySelector(".upload-marker");O&&(O.onclick=()=>openMarkerModalForRow(b));const q=b.querySelector(
".upload-denoise");return q&&(q.onclick=()=>openAnimeDenoiseForRow(b)),setAttachmentSourceForPath(e,
n),setAttachmentNameForPath(e,o),i.prepend(b),{row:b,bar:b.querySelector(".upload-progress > div"),status:b.
querySelector(".upload-status"),uploadId:g}}r(addStoredUploadRow,"addStoredUploadRow");function addUploadRow(e){
const t=get("upload-list");if(!t)return null;t.children.length===1&&t.children[0].classList.contains(
"text-gray-500")&&(t.innerHTML="");const n=`up_${Date.now()}_${Math.random().toString(36).slice(2,8)}`,
i=document.createElement("div");i.className="upload-row ui-enter bg-gray-900/60 rounded p-2",i.dataset.
uploadId=n,i.dataset.fileSource="upload";const a=normalizeAttachmentDisplayName(e.name||"file")||"fi\
le";i.dataset.displayName=a,i.dataset.defaultDisplayName=a,i.dataset.sendNameCustomized="";const o=escapeHtml(
a),l=e&&e.type&&e.type.startsWith("image/");let c='<div class="upload-preview w-12 h-12 bg-gray-800 \
rounded border border-gray-700 flex items-center justify-center text-gray-400 text-sm">FILE</div>';const d=l&&
!browserFastModeEnabled?'<button class="upload-marker text-[10px] border rounded px-2 py-1">\u753B\u50CF\u7DE8\u96C6</bu\
tton>':"",f=l&&isDenoisableStaticImageUrl("",a)?'<button class="upload-denoise text-[10px] border ro\
unded px-2 py-1" title="\u7AEF\u672B\u5185\u3067\u30CE\u30A4\u30BA\u9664\u53BB">\u30CE\u30A4\u30BA\u9664\u53BB</button>':
"";let g="";l?(g=URL.createObjectURL(e),c=`<img src="${g}" class="upload-preview w-12 h-12 object-co\
ver rounded border border-gray-700 cursor-pointer" alt="${o}">`):(g=URL.createObjectURL(e),c='<div c\
lass="upload-preview w-12 h-12 bg-gray-800 rounded border border-gray-700 flex items-center justify-\
center text-gray-400 text-sm cursor-pointer">FILE</div>'),i.innerHTML=`
                <div class="flex items-center gap-3">
                    ${c}
                    <div class="flex-1 min-w-0">
                        <div class="truncate text-xs text-gray-200">${o}</div>
                        <div class="flex items-center gap-2">
                            <div class="upload-status text-[10px] text-gray-400">\u5F85\u6A5F\u4E2D</div>
                            <span class="upload-marker-tag hidden">\u7DE8\u96C6\u6E08\u307F</span>
                        </div>
                    </div>
                    <div class="flex items-center gap-1 flex-wrap justify-end">
                        ${f}
                        ${d}
                        <button class="upload-send-name text-[10px] text-gray-300 hover:text-white b\
order border-gray-700 rounded px-2 py-1">\u9001\u4FE1\u540D</button>
                        <button class="upload-remove text-[10px] text-gray-400 hover:text-red-400 bo\
rder border-gray-700 rounded px-2 py-1">\u524A\u9664</button>
                    </div>
                </div>
                <div class="upload-progress h-2 rounded mt-2 overflow-hidden">
                    <div style="width:0%"></div>
                </div>
            `,g&&i.setAttribute("data-local-url",g);const b=i.querySelector(".upload-preview");b&&(b.
onclick=()=>{const S=i.getAttribute("data-filename"),C=S?buildFileUrl(S):i.getAttribute("data-local-\
url"),$=normalizeAttachmentDisplayName(i.dataset.displayName)||e.name||S||"";openFileViewer(C,$)});const y=i.
querySelector(".upload-remove");y&&(y.onclick=()=>{uploadCancelTokens.add(n),browserFastLocalFiles.delete(
n),waifu2xLocalFiles.delete(n),decrementUploadTotal(n);const S=i.getAttribute("data-local-url");S&&URL.
revokeObjectURL(S);const C=i.getAttribute("data-filename");C&&(currentImageUrls=currentImageUrls.filter(
$=>$!==C)),setRowMarkerState(i,!1),i.remove(),updateFilePreview(),t.children.length===0&&(t.innerHTML=
'<div class="text-xs text-gray-500">\u307E\u3060\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u304C\u3042\u308A\u307E\u305B\u3093\u3002</div>')});
const w=i.querySelector(".upload-marker");w&&(w.onclick=()=>openMarkerModalForRow(i));const x=i.querySelector(
".upload-denoise");x&&(x.onclick=()=>openAnimeDenoiseForRow(i));const k=i.querySelector(".upload-sen\
d-name");return k&&(k.onclick=()=>promptRowAttachmentName(i)),t.prepend(i),{uploadId:n,row:i,status:i.
querySelector(".upload-status"),bar:i.querySelector(".upload-progress > div")}}r(addUploadRow,"addUp\
loadRow");const CHUNK_THRESHOLD_BYTES=20*1024*1024;async function uploadFileChunked(e,t){if(isUploadCancelled(
t)||!e)return!1;let n=!1;window.ConnectionMonitor&&(window.ConnectionMonitor.operationStarted(),n=!0);
try{const i=await apiFetch("/upload/init",{method:"POST",headers:{"Content-Type":"application/json",
"X-CSRF-Token":csrfToken},body:JSON.stringify({filename:e.name,size:e.size})}),a=await i.json();if(!i.
ok){const b=a&&a.error?a.error:"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u306B\u5931\u6557\u3057\u307E\u3057\u305F";
return t&&t.status&&(t.status.textContent="\u5931\u6557"),showToast(b,"error",!0),!1}const o=a.upload_id,
l=a.chunk_size||10*1024*1024,c=Math.ceil(e.size/l);for(let b=0;b<c;b++){const y=b*l,w=Math.min(e.size,
y+l),x=e.slice(y,w);if(!await new Promise(S=>{const C=new XMLHttpRequest;C.open("POST","/upload/chun\
k",!0),C.setRequestHeader("X-CSRF-Token",csrfToken),C.upload.onprogress=O=>{if(O.lengthComputable&&t&&
t.bar){const q=y+O.loaded,K=Math.min(100,Math.floor(q/e.size*100));t.bar.style.width=`${K}%`,t.status&&
(t.status.textContent=`${K}%`),t.uploadId&&updateGlobalUploadProgress(t.uploadId,K)}window.ConnectionMonitor&&
window.ConnectionMonitor.reportActivity()},C.onload=()=>{C.status>=200&&C.status<300?S(!0):S(!1)},C.
onerror=()=>S(!1);const $=new FormData;$.append("upload_id",o),$.append("index",String(b)),$.append(
"total",String(c)),$.append("chunk",x,e.name),C.send($)}))return t&&t.status&&(t.status.textContent=
"\u5931\u6557"),showToast("\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0),!1}t&&t.status&&(t.status.textContent="\u51E6\u7406\u4E2D...");const d=await apiFetch("/\
upload/complete",{method:"POST",headers:{"Content-Type":"application/json","X-CSRF-Token":csrfToken},
body:JSON.stringify({upload_id:o})}),f=await d.json();if(d.ok&&f&&f.filename){if(isUploadCancelled(t))
return t.row&&t.row.parentNode&&t.row.remove(),!1;if(t&&t.row){const w=t.row.getAttribute("data-loca\
l-url");w&&URL.revokeObjectURL(w),t.row.removeAttribute("data-local-url");const x=t.row.querySelector(
"img.upload-preview");if(x){const k=f.filename.replace(/^\d+\//,"");x.src=buildAttachmentPreviewUrl(
k)}}const b=normalizeAttachmentPath(f.filename);if(b&&currentImageUrls.push(b),t&&t.row&&(t.row.setAttribute(
"data-filename",b||f.filename),setRowAttachmentSource(t.row,"upload"),b)){const w=isRowAttachmentNameCustomized(
t.row),x=defaultAttachmentDisplayName(b),k=w&&normalizeAttachmentDisplayName(t.row.dataset.displayName)||
x;t.row.dataset.defaultDisplayName=x,setRowAttachmentName(t.row,k)}return b&&setAttachmentSourceForPath(
b,"upload"),t&&t.status&&(t.status.textContent="\u5B8C\u4E86"),updateFilePreview(),(Array.isArray(f.
filenames)&&f.filenames.length?f.filenames:[f.filename]).forEach(w=>addLibraryFileFromPath(w)),!0}const g=f&&
f.error?f.error:"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u306B\u5931\u6557\u3057\u307E\u3057\u305F";return t&&
t.status&&(t.status.textContent="\u5931\u6557"),showToast(g,"error",!0),!1}catch{return t&&t.status&&
(t.status.textContent="\u5931\u6557"),showToast("\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u4E2D\u306B\u30A8\u30E9\u30FC\u304C\u767A\u751F\u3057\u307E\u3057\u305F",
"error",!0),!1}finally{n&&window.ConnectionMonitor&&window.ConnectionMonitor.operationEnded()}}r(uploadFileChunked,
"uploadFileChunked");function uploadFileWithProgress(e,t,n={}){return new Promise(i=>{if(e&&e.size>CHUNK_THRESHOLD_BYTES){
uploadFileChunked(e,t).then(i);return}if(isUploadCancelled(t)){i(!1);return}let a=!1;window.ConnectionMonitor&&
(window.ConnectionMonitor.operationStarted(),a=!0);const o=r(()=>{a&&window.ConnectionMonitor&&(window.
ConnectionMonitor.operationEnded(),a=!1)},"finishUploadOp"),l=new XMLHttpRequest;l.open("POST",CHAT_CONFIG.
urls.upload,!0),l.setRequestHeader("X-CSRF-Token",csrfToken),l.upload.onprogress=d=>{if(d.lengthComputable&&
t&&t.bar){const f=Math.min(100,Math.floor(d.loaded/d.total*100));t.bar.style.width=`${f}%`,t.status&&
(t.status.textContent=`${f}%`),t.uploadId&&updateGlobalUploadProgress(t.uploadId,f)}window.ConnectionMonitor&&
window.ConnectionMonitor.reportActivity()},l.onload=()=>{let d={};try{d=JSON.parse(l.responseText||"\
{}")}catch{}if(l.status>=200&&l.status<300&&d&&d.filename){if(isUploadCancelled(t)){t.row&&t.row.parentNode&&
t.row.remove(),o(),i(!1);return}if(t&&t.row){const b=t.row.getAttribute("data-local-url");b&&URL.revokeObjectURL(
b),t.row.removeAttribute("data-local-url");const y=t.row.querySelector("img.upload-preview");if(y){const w=d.
filename.replace(/^\d+\//,"");y.src=buildAttachmentPreviewUrl(w)}}const f=normalizeAttachmentPath(d.
filename);if(f&&currentImageUrls.push(f),t&&t.row&&(t.row.setAttribute("data-filename",f||d.filename),
setRowAttachmentSource(t.row,"upload"),f)){const b=isRowAttachmentNameCustomized(t.row),y=defaultAttachmentDisplayName(
f),w=b&&normalizeAttachmentDisplayName(t.row.dataset.displayName)||y;t.row.dataset.defaultDisplayName=
y,setRowAttachmentName(t.row,w)}f&&setAttachmentSourceForPath(f,"upload"),t&&t.status&&(t.status.textContent=
"\u5B8C\u4E86"),updateFilePreview(),(Array.isArray(d.filenames)&&d.filenames.length?d.filenames:[d.filename]).
forEach(b=>addLibraryFileFromPath(b)),o(),i(!0)}else{const f=[502,503,504].includes(l.status)||l.status>=
520&&l.status<=527;if(n.cameraCapture&&f&&!d.error&&!isUploadCancelled(t)){t&&t.status&&(t.status.textContent=
"\u5206\u5272\u3057\u3066\u518D\u9001\u4E2D..."),o(),uploadFileChunked(e,t).then(i);return}const g=d&&
d.error?d.error:"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u306B\u5931\u6557\u3057\u307E\u3057\u305F";t&&
t.status&&(t.status.textContent="\u5931\u6557"),showToast(g,"error",!0),o(),i(!1)}},l.onerror=()=>{t&&
t.status&&(t.status.textContent="\u5931\u6557"),showToast("\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u4E2D\u306B\u30A8\u30E9\u30FC\u304C\u767A\u751F\u3057\u307E\u3057\u305F",
"error",!0),o(),i(!1)};const c=new FormData;c.append("file",e),l.send(c)})}r(uploadFileWithProgress,
"uploadFileWithProgress");function isVideoFile(e){return e?e.type&&e.type.startsWith("video/")?!0:VIDEO_EXTS.
includes(getFileExt(e.name||"")):!1}r(isVideoFile,"isVideoFile");function isAudioFile(e){return e?e.
type&&e.type.startsWith("audio/")?!0:AUDIO_EXTS.includes(getFileExt(e.name||"")):!1}r(isAudioFile,"i\
sAudioFile");function encodeWav(e,t){let n=0;e.forEach(f=>{n+=f.length});const i=new Float32Array(n);
let a=0;e.forEach(f=>{i.set(f,a),a+=f.length});const o=new ArrayBuffer(44+i.length*2),l=new DataView(
o),c=r((f,g)=>{for(let b=0;b<g.length;b++)l.setUint8(f+b,g.charCodeAt(b))},"writeString");c(0,"RIFF"),
l.setUint32(4,36+i.length*2,!0),c(8,"WAVE"),c(12,"fmt "),l.setUint32(16,16,!0),l.setUint16(20,1,!0),
l.setUint16(22,1,!0),l.setUint32(24,t,!0),l.setUint32(28,t*2,!0),l.setUint16(32,2,!0),l.setUint16(34,
16,!0),c(36,"data"),l.setUint32(40,i.length*2,!0);let d=44;for(let f=0;f<i.length;f++){const g=Math.
max(-1,Math.min(1,i[f]));l.setInt16(d,g<0?g*32768:g*32767,!0),d+=2}return new Blob([l],{type:"audio/\
wav"})}r(encodeWav,"encodeWav");function pickAudioRecorderType(){if(typeof MediaRecorder=="undefined")
return"";const e=["audio/webm;codecs=opus","audio/webm","audio/ogg;codecs=opus","audio/ogg"];for(const t of e)
if(MediaRecorder.isTypeSupported(t))return t;return""}r(pickAudioRecorderType,"pickAudioRecorderType");
function updateUploadRowFile(e,t){if(!e||!e.row||!t)return;const n=e.row.querySelector(".truncate"),
i=isRowAttachmentNameCustomized(e.row),a=i?normalizeAttachmentDisplayName(e.row.dataset.displayName)||
"file":normalizeAttachmentDisplayName(t.name||"file")||"file";n&&(n.textContent=a),e.row.dataset.displayName=
a,i||(e.row.dataset.defaultDisplayName=a);const o=e.row.getAttribute("data-local-url");o&&URL.revokeObjectURL(
o);const l=URL.createObjectURL(t);e.row.setAttribute("data-local-url",l);const c=t.type&&t.type.startsWith(
"image/"),d=escapeHtml(a),f=c?`<img src="${l}" class="upload-preview w-12 h-12 object-cover rounded \
border border-gray-700 cursor-pointer" alt="${d}">`:'<div class="upload-preview w-12 h-12 bg-gray-80\
0 rounded border border-gray-700 flex items-center justify-center text-gray-400 text-sm cursor-point\
er">FILE</div>',g=e.row.querySelector(".upload-preview");g&&(g.outerHTML=f);const b=e.row.querySelector(
".upload-preview");b&&(b.onclick=()=>{const x=e.row.getAttribute("data-filename"),k=x?buildFileUrl(x):
e.row.getAttribute("data-local-url");openFileViewer(k,getRowAttachmentName(e.row)||a||x||"")});const y=e.
row.querySelector(".upload-marker");y&&y.classList.toggle("hidden",!c);const w=e.row.querySelector("\
.upload-denoise");w&&w.classList.toggle("hidden",!(c&&isDenoisableStaticImageUrl("",a))),c||(setRowMarkerState(
e.row,!1),e.row.dataset.originalFilename="",e.row.dataset.originalSource="",e.row.dataset.attachOriginal=
"")}r(updateUploadRowFile,"updateUploadRowFile");function saveMarkerHistory(){const e=get("marker-ca\
nvas");if(!e)return;const t=e.getContext("2d");if(!t)return;const n=Array.isArray(markerState.mosaicRects)?
markerState.mosaicRects.map(i=>({x:i.x,y:i.y,w:i.w,h:i.h})):[];markerState.history.push({imageData:t.
getImageData(0,0,e.width,e.height),mosaicRects:n}),markerState.history.length>40&&markerState.history.
shift()}r(saveMarkerHistory,"saveMarkerHistory");function undoMarkerCanvas(){if(markerState.history.
length<=1)return;markerState.history.pop();const e=get("marker-canvas");if(!e)return;const t=e.getContext(
"2d");if(!t)return;const n=markerState.history[markerState.history.length-1];t.clearRect(0,0,e.width,
e.height),n&&n.imageData?(t.putImageData(n.imageData,0,0),markerState.mosaicRects=Array.isArray(n.mosaicRects)?
n.mosaicRects.map(i=>({x:i.x,y:i.y,w:i.w,h:i.h})):[]):n?(t.putImageData(n,0,0),markerState.mosaicRects=
[]):markerState.mosaicRects=[],markerState.mosaicPreviewRect=null,markerState.hasStroke=markerState.
history.length>1,renderCropOverlay()}r(undoMarkerCanvas,"undoMarkerCanvas");function clearMarkerCanvas(){
const e=get("marker-canvas");if(!e)return;const t=e.getContext("2d");t&&t.clearRect(0,0,e.width,e.height),
markerState.hasStroke=!1,markerState.mosaicRects=[],markerState.mosaicPreviewRect=null,renderCropOverlay(),
saveMarkerHistory()}r(clearMarkerCanvas,"clearMarkerCanvas");function initMarkerCanvas(){const e=get(
"marker-canvas");if(!e)return;const t=e.getContext("2d"),n=get("marker-size"),i=new Map;let a=!1,o=0,
l=markerView.scale,c={x:0,y:0},d={x:0,y:0},f=[],g=16,b="",y=null,w=null,x=null,k=null,S=null,C=!1,$=null;
const O=r(W=>{const ae=e.getBoundingClientRect(),re=(W.clientX-ae.left)*(e.width/ae.width),ue=(W.clientY-
ae.top)*(e.height/ae.height);return{x:re,y:ue}},"getPoint"),q=r((W,ae)=>({x:(W.x+ae.x)/2,y:(W.y+ae.y)/
2}),"getMid"),K=r((W,ae)=>Math.hypot(W.x-ae.x,W.y-ae.y),"getDist");let R=!1;const j=r(()=>{w||(w=document.
createElement("canvas"),x=w.getContext("2d")),k||(k=document.createElement("canvas"),S=k.getContext(
"2d")),(w.width!==e.width||w.height!==e.height)&&(w.width=e.width,w.height=e.height),(k.width!==e.width||
k.height!==e.height)&&(k.width=e.width,k.height=e.height)},"ensureDrawBuffers"),T=r(()=>{if(!t||!w||
!k)return;const W=markerState.maskMode?1:Math.max(MARKER_OPACITY_MIN_ALPHA,Math.min(1,Number(markerState.
opacity)||.6));t.clearRect(0,0,e.width,e.height),t.drawImage(w,0,0),t.save(),t.globalAlpha=W,t.drawImage(
k,0,0),t.restore()},"renderDrawPreview"),I=r(()=>{S&&(S.strokeStyle=b,S.fillStyle=b,S.lineWidth=g,S.
lineCap="round",S.lineJoin="round")},"applyMarkerBrush"),B=r(W=>{if(!W)return!1;if(f.length===0)return f.
push(W),!0;const ae=f[f.length-1],re=W.x-ae.x,ue=W.y-ae.y,te=Math.hypot(re,ue),pe=Math.max(.35,g*.04);
if(te<pe)return!1;const Q=Math.max(1,g*.25),Te=Math.max(1,Math.ceil(te/Q));for(let we=1;we<=Te;we++){
const Se=we/Te;f.push({x:ae.x+re*Se,y:ae.y+ue*Se})}return!0},"appendStrokePoint"),F=r(()=>{if(S&&(S.
clearRect(0,0,k.width,k.height),f.length!==0)){if(I(),f.length===1){const W=f[0];S.beginPath(),S.arc(
W.x,W.y,g/2,0,Math.PI*2),S.fill();return}if(S.beginPath(),S.moveTo(f[0].x,f[0].y),f.length===2)S.lineTo(
f[1].x,f[1].y);else{for(let re=1;re<f.length-2;re++){const ue=f[re],te=f[re+1],pe=q(ue,te);S.quadraticCurveTo(
ue.x,ue.y,pe.x,pe.y)}const W=f[f.length-2],ae=f[f.length-1];S.quadraticCurveTo(W.x,W.y,ae.x,ae.y)}S.
stroke()}},"renderStrokeLayer"),G=r((W,ae)=>{if(!W||!ae)return null;const re=Math.min(W.x,ae.x),ue=Math.
min(W.y,ae.y),te=Math.abs(W.x-ae.x),pe=Math.abs(W.y-ae.y);return{x:re,y:ue,w:te,h:pe}},"normalizeMos\
aicRect"),P=r(W=>{const ae=n?Number(n.value||16):16,re=Math.max(6,Math.floor(ae)),ue=Math.floor(re/2);
return{x:W.x-ue,y:W.y-ue,w:re,h:re}},"buildMosaicRectFromPoint"),U=r(()=>{const W=document.createElement(
"canvas");W.width=e.width,W.height=e.height;const ae=W.getContext("2d");if(!ae)return null;markerState.
baseCanvas&&ae.drawImage(markerState.baseCanvas,0,0),ae.drawImage(e,0,0);try{return ae.getImageData(
0,0,e.width,e.height)}catch{return null}},"getMosaicSourceImageData"),J=r(W=>{if(!t||!W)return!1;const ae=U();
if(!ae)return!1;const re=n?Number(n.value||16):16,ue=Math.max(4,Math.floor(re/2)),te=Math.max(0,Math.
floor(W.x)),pe=Math.max(0,Math.floor(W.y)),Q=Math.min(e.width,Math.ceil(W.x+W.w)),Te=Math.min(e.height,
Math.ceil(W.y+W.h));if(Q<=te||Te<=pe)return!1;for(let we=pe;we<Te;we+=ue)for(let Se=te;Se<Q;Se+=ue){
const Ie=Math.min(ue,Q-Se),xe=Math.min(ue,Te-we),it=Math.min(e.width-1,Math.max(0,Se+Math.floor(Ie/2))),
be=(Math.min(e.height-1,Math.max(0,we+Math.floor(xe/2)))*e.width+it)*4,Ce=ae.data[be],ee=ae.data[be+
1],Je=ae.data[be+2];t.fillStyle=`rgb(${Ce},${ee},${Je})`,t.fillRect(Se,we,Ie,xe)}return!0},"applyMos\
aicRect"),H=r(W=>{if(!t)return;if(i.set(W.pointerId,{x:W.clientX,y:W.clientY}),i.size>=2){const re=Array.
from(i.values()),ue=re[0],te=re[1];a=!0,R=!1,f=[],C=!1,$=null,y=null,markerState.mosaicPreviewRect=null,
o=K(ue,te)||1,l=markerView.scale,c={x:markerView.offsetX,y:markerView.offsetY},d=q(ue,te),renderCropOverlay(),
e.setPointerCapture&&e.setPointerCapture(W.pointerId),W.preventDefault();return}if(a||markerState.mode===
"crop")return;R=!0;const ae=O(W);if(markerState.mode==="auto"&&markerState.maskMode)y=ae;else if(markerState.
mode==="mosaic")C=!0,$=ae,markerState.mosaicPreviewRect=P(ae),renderCropOverlay();else{if(j(),!x||!S)
return;x.clearRect(0,0,w.width,w.height),x.drawImage(e,0,0),S.clearRect(0,0,k.width,k.height),g=n?Number(
n.value||16):16,b=markerState.maskMode?"#ffffff":normalizeMarkerHexColor(markerState.colorHex),f=[],
B(ae),F(),markerState.hasStroke=!0,T()}e.setPointerCapture&&e.setPointerCapture(W.pointerId),W.preventDefault()},
"start"),V=r(W=>{if(i.has(W.pointerId)&&i.set(W.pointerId,{x:W.clientX,y:W.clientY}),a&&i.size>=2){const re=Array.
from(i.values()),ue=re[0],te=re[1],pe=q(ue,te),Q=K(ue,te)||1,Te=l*(Q/o);markerView.scale=Math.min(markerView.
maxScale,Math.max(markerView.minScale,Te)),markerView.offsetX=c.x+(pe.x-d.x),markerView.offsetY=c.y+
(pe.y-d.y),applyMarkerTransform(),W.preventDefault();return}if(!R||!t)return;if(markerState.mode==="\
auto"&&markerState.maskMode){W.preventDefault();return}const ae=O(W);if(markerState.mode==="mosaic"){
if(!C||!$)return;markerState.mosaicPreviewRect=G($,ae)||P(ae),renderCropOverlay()}else B(ae)&&(F(),T());
W.preventDefault()},"move"),oe=r(W=>{const ae=R;if(i.delete(W.pointerId),i.size<2&&(a=!1),i.size===0){
R=!1;const re=ae&&W.type!=="pointercancel"&&markerState.mode==="auto"&&markerState.maskMode&&y?fillMaskSimilarRegion(
y):!1;if(y=null,ae&&t&&markerState.mode==="draw"&&f.length>0&&(F(),T()),ae&&markerState.mode==="mosa\
ic"&&$){const ue=O(W);let te=G($,ue);(!te||te.w<2||te.h<2)&&(te=P($)),J(te)&&(markerState.hasStroke=
!0,markerState.mosaicRects.push(te))}f=[],C=!1,$=null,markerState.mosaicPreviewRect=null,renderCropOverlay(),
ae&&(markerState.mode!=="auto"||re)&&saveMarkerHistory()}e.releasePointerCapture&&e.releasePointerCapture(
W.pointerId),W.preventDefault()},"end");e.addEventListener("pointerdown",H),e.addEventListener("poin\
termove",V),e.addEventListener("pointerup",oe),e.addEventListener("pointercancel",oe)}r(initMarkerCanvas,
"initMarkerCanvas");function fillMaskSimilarRegion(e){var R;const t=get("marker-canvas"),n=markerState.
baseImageData;if(!t||!n)return showToast("\u753B\u50CF\u306E\u8272\u3092\u8AAD\u307F\u53D6\u308C\u307E\u305B\u3093\u3067\u3057\u305F",
"error",!0),!1;const i=n.width,a=n.height,o=Math.floor(e.x),l=Math.floor(e.y);if(o<0||l<0||o>=i||l>=
a)return!1;const c=n.data,d=l*i+o,f=d*4;if(c[f+3]<16)return!1;const g=c[f],b=c[f+1],y=c[f+2],w=Number(
((R=get("marker-auto-tolerance"))==null?void 0:R.value)||32),x=new Uint8Array(i*a),k=[d],S=[],C=25e4,
$=r(j=>{const T=j*4;return c[T+3]>=16&&Math.max(Math.abs(c[T]-g),Math.abs(c[T+1]-b),Math.abs(c[T+2]-
y))<=w},"matches");for(x[d]=1;k.length;){const j=k.pop();if(x[j]===2||!$(j))continue;const T=Math.floor(
j/i);let I=j%i,B=I;for(;I>0&&x[T*i+I-1]!==2&&$(T*i+I-1);)I--;for(;B+1<i&&x[T*i+B+1]!==2&&$(T*i+B+1);)
B++;for(let F=I;F<=B;F++)x[T*i+F]=2;if(S.push(T,I,B+1),S.length/3>C)return showToast("\u7BC4\u56F2\u304C\u8907\u96D1\u3067\u3059\u3002\u8A31\u5BB9\u5DEE\u3092\u4E0B\u3052\
\u3066\u304F\u3060\u3055\u3044","error",!0),!1;for(const F of[T-1,T+1]){if(F<0||F>=a)continue;let G=I;
for(;G<=B;){const P=F*i+G;if(x[P]===0&&$(P))for(x[P]=1,k.push(P);G+1<=B&&x[F*i+G+1]===0&&$(F*i+G+1);)
G++,x[F*i+G]=1;G++}}}if(!S.length)return!1;const O=t.getContext("2d");if(!O)return!1;const q=O.getImageData(
0,0,i,a),K=q.data;for(let j=0;j<S.length;j+=3){const T=S[j]*i+S[j+1],I=S[j]*i+S[j+2];for(let B=T;B<I;B++){
const F=B*4;K[F]=K[F+1]=K[F+2]=K[F+3]=255}}return O.putImageData(q,0,0),markerState.hasStroke=!0,!0}
r(fillMaskSimilarRegion,"fillMaskSimilarRegion");function initCropCanvas(){const e=get("marker-crop-\
canvas");if(!e)return;const t=e.getContext("2d"),n=new Map;let i=!1,a=null,o=null,l=null,c=!1,d=0,f=markerView.
scale,g={x:0,y:0},b={x:0,y:0};const y=8,w=14,x=r((j,T,I)=>Math.min(I,Math.max(T,j)),"clamp"),k=r(j=>{
const T=e.getBoundingClientRect(),I=(j.clientX-T.left)*(e.width/T.width),B=(j.clientY-T.top)*(e.height/
T.height);return{x:I,y:B}},"getPoint"),S=r((j,T)=>({x:(j.x+T.x)/2,y:(j.y+T.y)/2}),"getMid"),C=r((j,T)=>Math.
hypot(j.x-T.x,j.y-T.y),"getDist"),$=r(()=>(markerState.cropRect||resetCropRectToFull(),markerState.cropRect),
"ensureCropRect"),O=r((j,T)=>{if(!T)return"move";const I=T.x,B=T.y,F=T.x+T.w,G=T.y+T.h,P=Math.abs(j.
x-I)<=w,U=Math.abs(j.x-F)<=w,J=Math.abs(j.y-B)<=w,H=Math.abs(j.y-G)<=w;if(P&&J)return"nw";if(U&&J)return"\
ne";if(P&&H)return"sw";if(U&&H)return"se";if(J)return"n";if(H)return"s";if(P)return"w";if(U)return"e";
if(j.x>I+w&&j.x<F-w&&j.y>B+w&&j.y<G-w)return"move";const oe=j.x<I?"left":j.x>F?"right":null,W=j.y<B?
"top":j.y>G?"bottom":null;if(oe&&W){if(oe==="left"&&W==="top")return"nw";if(oe==="right"&&W==="top")
return"ne";if(oe==="left"&&W==="bottom")return"sw";if(oe==="right"&&W==="bottom")return"se"}return oe?
oe==="left"?"w":"e":W?W==="top"?"n":"s":"move"},"hitTest"),q=r(j=>{if(markerState.mode!=="crop")return;
if(n.set(j.pointerId,{x:j.clientX,y:j.clientY}),n.size>=2){const B=Array.from(n.values()),F=B[0],G=B[1];
c=!0,i=!1,d=C(F,G)||1,f=markerView.scale,g={x:markerView.offsetX,y:markerView.offsetY},b=S(F,G),e.setPointerCapture&&
e.setPointerCapture(j.pointerId),j.preventDefault();return}if(c)return;i=!0;const T=k(j),I=$();o=O(T,
I),a=T,l=I?{x:I.x,y:I.y,w:I.w,h:I.h}:null,renderCropOverlay(),e.setPointerCapture&&e.setPointerCapture(
j.pointerId),j.preventDefault()},"start"),K=r(j=>{if(markerState.mode!=="crop")return;if(n.has(j.pointerId)&&
n.set(j.pointerId,{x:j.clientX,y:j.clientY}),c&&n.size>=2){const oe=Array.from(n.values()),W=oe[0],ae=oe[1],
re=S(W,ae),ue=C(W,ae)||1,te=f*(ue/d);markerView.scale=Math.min(markerView.maxScale,Math.max(markerView.
minScale,te)),markerView.offsetX=g.x+(re.x-b.x),markerView.offsetY=g.y+(re.y-b.y),applyMarkerTransform(),
renderCropOverlay(),j.preventDefault();return}if(!i||!a||!l)return;const T=k(j),I=e.width,B=e.height,
F={x:l.x,y:l.y,w:l.w,h:l.h},G=l.x+l.w,P=l.y+l.h,U=r(()=>{const oe=x(T.x,0,G-y);F.x=oe,F.w=G-oe},"app\
lyW"),J=r(()=>{F.w=x(T.x-l.x,y,I-l.x)},"applyE"),H=r(()=>{const oe=x(T.y,0,P-y);F.y=oe,F.h=P-oe},"ap\
plyN"),V=r(()=>{F.h=x(T.y-l.y,y,B-l.y)},"applyS");switch(o){case"move":{const oe=T.x-a.x,W=T.y-a.y;F.
x=x(l.x+oe,0,I-l.w),F.y=x(l.y+W,0,B-l.h);break}case"w":U();break;case"e":J();break;case"n":H();break;case"\
s":V();break;case"nw":H(),U();break;case"ne":H(),J();break;case"sw":V(),U();break;case"se":V(),J();break;default:
break}F.x=x(F.x,0,I-F.w),F.y=x(F.y,0,B-F.h),markerState.cropRect=F,renderCropOverlay(),j.preventDefault()},
"move"),R=r(j=>{n.delete(j.pointerId),n.size<2&&(c=!1),n.size===0&&(renderCropOverlay(),i=!1,a=null,
o=null,l=null),e.releasePointerCapture&&e.releasePointerCapture(j.pointerId),j.preventDefault()},"en\
d");e.addEventListener("pointerdown",q),e.addEventListener("pointermove",K),e.addEventListener("poin\
terup",R),e.addEventListener("pointercancel",R),e.addEventListener("pointerleave",R)}r(initCropCanvas,
"initCropCanvas");async function saveMarkerToRow(){const e=markerState.row,t=get("marker-image"),n=get(
"marker-canvas");if(!e||!t||!n)return;const i=get("marker-attach-original");i&&(e.dataset.attachOriginal=
i.checked?"1":"");let a=document.createElement("canvas");const o=markerState.naturalWidth||t.naturalWidth||
n.width,l=markerState.naturalHeight||t.naturalHeight||n.height;if(markerState.maskMode){if(!markerState.
hasStroke){showToast("\u524A\u9664\u3059\u308B\u7BC4\u56F2\u3092\u767D\u304F\u5857\u3063\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}const S=document.createElement("canvas");S.width=o,S.height=l;const C=S.getContext(
"2d");if(!C)return;C.fillStyle="#000000",C.fillRect(0,0,o,l),C.drawImage(n,0,0,o,l);const $=await new Promise(
K=>S.toBlob(K,"image/png"));if(!$){showToast("\u30DE\u30B9\u30AF\u753B\u50CF\u306E\u751F\u6210\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0);return}const O=(markerState.filename||"image").replace(/\.[^/.]+$/,"");await uploadMaskFile(
new File([$],`${O}_mask.png`,{type:"image/png"}))&&(window.closeMarkerModal(),markerState.row=null,markerState.
maskMode=!1);return}a.width=o,a.height=l;const c=a.getContext("2d");if(!c)return;if(c.drawImage(t,0,
0,o,l),c.drawImage(n,0,0,o,l),markerState.cropRect){const S=o/n.width,C=l/n.height,$=Math.max(0,Math.
floor(markerState.cropRect.x*S)),O=Math.max(0,Math.floor(markerState.cropRect.y*C)),q=Math.min(o,Math.
max(1,Math.floor(markerState.cropRect.w*S))),K=Math.min(l,Math.max(1,Math.floor(markerState.cropRect.
h*C))),R=document.createElement("canvas");R.width=q,R.height=K;const j=R.getContext("2d");j&&(j.drawImage(
a,$,O,q,K,0,0,q,K),a=R)}const d=await new Promise(S=>a.toBlob(S,"image/png",.92));if(!d){showToast("\
\u7DE8\u96C6\u753B\u50CF\u306E\u751F\u6210\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",!0);return}
const g=(markerState.filename||"marked.png").replace(/\.[^/.]+$/,""),b=new File([d],`${g}_marked.png`,
{type:"image/png"}),y={row:e,uploadId:e.dataset.uploadId,status:e.querySelector(".upload-status"),bar:e.
querySelector(".upload-progress > div")};y.status&&(y.status.textContent="\u7DE8\u96C6\u53CD\u6620\u4E2D..."),
updateUploadRowFile(y,b);const w=e.getAttribute("data-filename"),x=getRowAttachmentSource(e);w&&!e.dataset.
originalFilename&&(e.dataset.originalFilename=w,e.dataset.originalSource=x,setAttachmentSourceForPath(
w,x)),await uploadFileWithProgress(b,y)?(w&&(currentImageUrls=currentImageUrls.filter(S=>S!==w)),setRowAttachmentSource(
e,"upload"),setRowMarkerState(e,!0)):showToast("\u7DE8\u96C6\u753B\u50CF\u306E\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0),updateFilePreview(),window.closeMarkerModal(),markerState.row=null,markerState.maskMode=
!1}r(saveMarkerToRow,"saveMarkerToRow");async function extractAudioFromVideo(e,t){return!isVideoFile(
e)||!HTMLMediaElement.prototype.captureStream?null:(t&&t.status&&(t.status.textContent="\u97F3\u58F0\u62BD\u51FA\u4E2D..."),
new Promise(n=>{const i=document.createElement("video");i.preload="auto",i.muted=!0,i.playsInline=!0,
i.src=URL.createObjectURL(e);let a=null,o=null,l=null,c=null,d=[],f=null;const g=r(()=>{f&&clearTimeout(
f);try{URL.revokeObjectURL(i.src)}catch{}try{i.remove()}catch{}if(a&&a.getTracks().forEach(y=>y.stop()),
l)try{l.disconnect()}catch{}if(c)try{c.disconnect()}catch{}if(o)try{o.close()}catch{}},"cleanup"),b=r(
()=>{g(),n(null)},"fail");i.onloadedmetadata=async()=>{try{a=i.captureStream();const y=a.getAudioTracks();
if(!y||!y.length)return b();o=new(window.AudioContext||window.webkitAudioContext)({sampleRate:16e3}),
c=o.createMediaStreamSource(new MediaStream(y)),l=o.createScriptProcessor(4096,1,1),l.onaudioprocess=
x=>{const k=x.inputBuffer.getChannelData(0);d.push(new Float32Array(k))},c.connect(l),l.connect(o.destination);
const w=isFinite(i.duration)?Math.max(1,Math.ceil(i.duration*1e3)):0;w>0&&(f=setTimeout(()=>{const x=(e.
name||"video").replace(/\.[^/.]+$/,""),k=encodeWav(d,o.sampleRate),S=new File([k],`${x}.audio.wav`,{
type:"audio/wav"});g(),n(S)},w+250)),await i.play(),i.onended=()=>{const x=(e.name||"video").replace(
/\.[^/.]+$/,""),k=encodeWav(d,o.sampleRate),S=new File([k],`${x}.audio.wav`,{type:"audio/wav"});g(),
n(S)}}catch{b()}},i.onerror=()=>b()}))}r(extractAudioFromVideo,"extractAudioFromVideo");async function handleFiles(e,t={}){
if(!e||!e.length)return;const n=Array.from(e).filter(Boolean);if(!n.length)return;const i=n,a=uploadGeneration;
t.openModal!==!1?openUploadModal():syncUploadRowsFromCurrent(),uploadProgressState.total+=i.length,uploadProgressState.
active+=i.length,updateFilePreview();const o=!!(get("upload-audio-only")&&get("upload-audio-only").checked),
l=getModelMediaSupport(get("model-select").value),c=r(async y=>{let w=null;if(a!==uploadGeneration)return!1;
try{if(isAudioFile(y)&&!l.audio)return showToast("\u3053\u306E\u30E2\u30C7\u30EB\u306F\u97F3\u58F0\u5165\u529B\u306B\u5BFE\u5FDC\u3057\u3066\u3044\u307E\u305B\u3093",
"error",!0),uploadProgressState.total>0&&uploadProgressState.total--,uploadProgressState.active>0&&uploadProgressState.
active--,!1;if(isVideoFile(y)&&!l.video)return showToast("\u3053\u306E\u30E2\u30C7\u30EB\u306F\u52D5\u753B\u5165\u529B\u306B\u5BFE\u5FDC\u3057\u3066\u3044\u307E\u305B\u3093",
"error",!0),uploadProgressState.total>0&&uploadProgressState.total--,uploadProgressState.active>0&&uploadProgressState.
active--,!1;if(browserFastModeEnabled&&(!y.type||!y.type.startsWith("image/")))return showToast("\u9AD8\u901F\u30E2\
\u30FC\u30C9\u3067\u306F\u753B\u50CF\u30D5\u30A1\u30A4\u30EB\u3060\u3051\u3092\u6DFB\u4ED8\u3067\u304D\u307E\u3059",
"error",!0),uploadProgressState.total>0&&uploadProgressState.total--,uploadProgressState.active>0&&uploadProgressState.
active--,!1;if(isWaifu2xModel()&&(!y.type||!y.type.startsWith("image/")))return showToast("Waifu2x \u306F\
\u753B\u50CF\u30D5\u30A1\u30A4\u30EB\uFF08PNG / JPEG / WebP\uFF09\u306E\u307F\u5BFE\u5FDC\u3057\u3066\u3044\u307E\u3059",
"error",!0),uploadProgressState.total>0&&uploadProgressState.total--,uploadProgressState.active>0&&uploadProgressState.
active--,!1;const x=addUploadRow(y);x.generation=a,updateFilePreview(),w=x.uploadId,uploadProgressState.
perFilePct[w]=0;let k=y;if(o&&isVideoFile(y)){const C=await extractAudioFromVideo(y,x);C?(k=C,updateUploadRowFile(
x,C),x&&x.status&&(x.status.textContent="\u97F3\u58F0\u306E\u307F")):(x&&x.status&&(x.status.textContent=
"\u62BD\u51FA\u5931\u6557: \u52D5\u753B\u9001\u4FE1"),showToast("\u97F3\u58F0\u62BD\u51FA\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002\u52D5\u753B\u306E\u307E\u307E\u9001\u4FE1\u3057\u307E\u3059\u3002",
"error",!0))}if(!t.skipCompression&&!isWaifu2xModel()&&y.type.startsWith("image/"))try{k=await applyImageCompression(
y,readComposerCompression()),k!==y&&updateUploadRowFile(x,k)}catch{}if(isUploadCancelled(x))return!1;
if(isWaifu2xModel())return waifu2xLocalFiles.size>=4?(x&&x.status&&(x.status.textContent="\u4E0A\u9650\u8D85\u904E"),
x&&x.row&&x.row.remove(),showToast("Waifu2x \u306F\u4E00\u5EA6\u306B4\u679A\u307E\u3067\u6DFB\u4ED8\u3067\u304D\u307E\u3059",
"error",!0),!1):(waifu2xLocalFiles.set(x.uploadId,{file:k,rowObj:x}),x.status&&(x.status.textContent=
"\u7AEF\u672B\u5185\u30ED\u30FC\u30AB\u30EB\u6E96\u5099\u5B8C\u4E86"),x.bar&&(x.bar.style.width="100\
%"),x.row&&(x.row.dataset.waifu2xLocal="1"),!0);if(browserFastModeEnabled){const C=Array.from(browserFastLocalFiles.
values()).reduce(($,O)=>$+Number(O.file&&O.file.size||0),0);return browserFastLocalFiles.size>=BROWSER_FAST_MAX_IMAGES||
C+k.size>BROWSER_FAST_MAX_BYTES?(x&&x.status&&(x.status.textContent="\u4E0A\u9650\u8D85\u904E"),x&&x.
row&&x.row.remove(),showToast("\u9AD8\u901F\u30E2\u30FC\u30C9\u306E\u753B\u50CF\u306F4\u679A\u30FB\u5408\u8A0812MB\u307E\u3067\u3067\u3059",
"error",!0),!1):(browserFastLocalFiles.set(x.uploadId,{file:k,rowObj:x}),x.status&&(x.status.textContent=
"\u30ED\u30FC\u30AB\u30EB\u4FDD\u6301\uFF08\u672A\u4FDD\u5B58\uFF09"),x.bar&&(x.bar.style.width="100\
%"),x.row&&(x.row.dataset.browserFastLocal="1"),!0)}const S=await uploadFileWithProgress(k,x,t);if(!S&&
t.cameraCapture&&!isUploadCancelled(x)){const C=document.createElement("button");C.className="text-x\
s border border-gray-700 rounded px-2 py-1",C.textContent="\u518D\u8A66\u884C",C.onclick=()=>{if(isUploadCancelled(
x))return;C.disabled=!0;const $=x.row.getAttribute("data-local-url");$&&URL.revokeObjectURL($),x.row.
remove(),handleFiles([k],{...t,openModal:!0,skipCompression:!0})},x.row.appendChild(C)}return S}finally{
a===uploadGeneration&&(w&&uploadProgressState.perFilePct.hasOwnProperty(w)&&(delete uploadProgressState.
perFilePct[w],uploadProgressState.completed++,uploadProgressState.active--),uploadProgressState.active<=
0&&(uploadProgressState.total=0,uploadProgressState.completed=0,uploadProgressState.active=0,uploadProgressState.
perFilePct={}),updateFilePreview())}},"processOne"),d=new Array(i.length).fill(!1);let f=0;const g=Math.
min(UPLOAD_CONCURRENCY,i.length),b=Array.from({length:g}).map(async()=>{for(;;){const y=f++;if(y>=i.
length)break;d[y]=await c(i[y])}});return await Promise.all(b),d}r(handleFiles,"handleFiles"),get("c\
lear-file-btn").onclick=e=>{e.stopPropagation(),resetUploadState()},get("clear-mask-btn")&&(get("cle\
ar-mask-btn").onclick=()=>{currentMaskImage=null,updateMaskPreview()}),get("mask-btn")&&get("mask-in\
put")&&(get("mask-btn").onclick=()=>{if(isIdeogramObjectRemoval()){const e=Array.from(document.querySelectorAll(
"#upload-list .upload-row")).find(t=>getRowImageSource(t));if(!e){showToast("\u5148\u306B\u30DE\u30B9\u30AF\u5BFE\u8C61\u306E\u753B\u50CF\u3092\u6DFB\u4ED8\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}openMarkerModalForRow(e,!0);return}get("mask-input").click()},get("mask-input").addEventListener(
"change",async e=>{const t=e.target.files&&e.target.files[0];t&&(await uploadMaskFile(t),e.target.value=
"")}));function extractMarkdownFootnotes(e){const t=String(e||"").split(/\r?\n/),n=new Map,i=[];let a=null;
for(let g=0;g<t.length;g++){const b=t[g];if(a){i.push(b);const x=b.trimStart();x.startsWith(a)&&x.trimEnd().
split("").every(k=>k===a[0])&&(a=null);continue}const y=b.match(/^\s*(`{3,}|~{3,})(.*)$/);if(y&&!(y[1][0]===
"`"&&y[2].includes("`"))){a=y[1],i.push(b);continue}const w=b.match(/^ {0,3}\[\^([^\s\]]+)\]:[ \t]*(.*)$/);
if(w){const x=w[1],k=[w[2]];for(;g+1<t.length;){const S=t[g+1];if(/^(?: {2,}|\t)\S/.test(S))k.push(S.
replace(/^(?: {2,4}|\t)/,"")),g++;else if(S.trim()===""&&g+2<t.length&&/^(?: {2,}|\t)\S/.test(t[g+2]))
k.push(""),g++;else break}n.has(x)||n.set(x,k.join(`
`).trim());continue}i.push(b)}if(n.size===0)return{text:e,footnotes:[]};const o=new Map,l=r(g=>n.has(
g)?(o.has(g)||o.set(g,o.size+1),o.get(g)):null,"assignNumber"),c=[];let d=null;for(const g of i){if(d){
c.push(g);const x=g.trimStart();x.startsWith(d)&&x.trimEnd().split("").every(k=>k===d[0])&&(d=null);
continue}const b=g.match(/^\s*(`{3,}|~{3,})(.*)$/);if(b&&!(b[1][0]==="`"&&b[2].includes("`"))){d=b[1],
c.push(g);continue}let y="",w=0;for(;w<g.length;){if(g[w]==="\\"&&w+1<g.length){y+=g.slice(w,w+2),w+=
2;continue}if(g[w]==="`"){let x=0;for(;w+x<g.length&&g[w+x]==="`";)x++;const k="`".repeat(x),S=g.indexOf(
k,w+x);if(S>=0){y+=g.slice(w,S+x),w=S+x;continue}y+=k,w+=x;continue}if(g[w]==="["&&g[w+1]==="^"){const x=g.
slice(w).match(/^\[\^([^\s\]]+)\]/);if(x&&n.has(x[1])&&g[w+x[0].length]!==":"){const k=l(x[1]);y+=`<\
sup class="footnote-ref">[${k}]</sup>`,w+=x[0].length;continue}}y+=g[w],w++}c.push(y)}for(const g of n.
keys())l(g);const f=Array.from(o.entries()).sort((g,b)=>g[1]-b[1]).map(([g,b])=>({id:g,num:b,text:n.
get(g)}));return{text:c.join(`
`),footnotes:f}}r(extractMarkdownFootnotes,"extractMarkdownFootnotes");const messageMeta={};let markdownLibraryFallbackReported=!1;
function sanitizeMarkdownHtml(e,t={}){const n=String(e||"");if(!window.marked||typeof window.marked.
parse!="function"||!window.DOMPurify||typeof window.DOMPurify.sanitize!="function")return markdownLibraryFallbackReported||
(markdownLibraryFallbackReported=!0,console.error("Markdown sanitizer is unavailable; rendering esca\
ped plain text.")),escapeHtml(n).replace(/\n/g,"<br>");const i=protectMathSegments(n);if(t.inline===
!0&&typeof window.marked.parseInline=="function")return window.DOMPurify.sanitize(restoreMathSegments(
window.marked.parseInline(i.text),i.blocks,t));const o=extractMarkdownFootnotes(i.text);markdownOpenFenceBody=
/<\/svg/i.test(n)?findOpenMarkdownFenceBody(n):null;let l="";try{l=window.marked.parse(o.text)}finally{
markdownOpenFenceBody=null}if(o.footnotes.length>0){const d=o.footnotes.map(f=>`<li>${typeof window.
marked.parseInline=="function"?window.marked.parseInline(f.text):window.marked.parse(f.text)}</li>`).
join("");l+=`<section class="footnotes"><hr><ol>${d}</ol></section>`}const c=restoreMathSegments(l,i.
blocks,t);return window.DOMPurify.sanitize(c)}r(sanitizeMarkdownHtml,"sanitizeMarkdownHtml");let markdownOpenFenceBody=null;
function findOpenMarkdownFenceBody(e){const t=String(e||"").split(/\r?\n/);let n=null,i=[];for(const a of t){
if(!n){const l=a.match(/^\s*(`{3,}|~{3,})(.*)$/);l&&!(l[1][0]==="`"&&l[2].includes("`"))&&(n=l[1],i=
[]);continue}const o=a.trim();if(o.length>=n.length&&o[0]===n[0]&&/^(`+|~+)$/.test(o)){n=null;continue}
i.push(a)}return n?i.join(`
`):null}r(findOpenMarkdownFenceBody,"findOpenMarkdownFenceBody");const SVG_CODE_RENDER_MAX_CHARS=3e5;
function getRenderableSvgCode(e,t){const n=String(e||"").trim().toLowerCase();if(n!=="svg"&&n!=="xml"&&
n!=="image/svg+xml"&&n!=="mathsvg")return"";const i=String(t||"").trim();if(!i||i.length>SVG_CODE_RENDER_MAX_CHARS)
return"";const a=i.replace(/^(?:<\?xml[\s\S]*?\?>\s*|<!--[\s\S]*?-->\s*|<!DOCTYPE[^>]*>\s*)*/i,"");return!/^<svg[\s>]/i.
test(a)||!/<\/svg\s*>$/i.test(a)||markdownOpenFenceBody!==null&&markdownOpenFenceBody.replace(/\s+/g,
"")===i.replace(/\s+/g,"")?"":i}r(getRenderableSvgCode,"getRenderableSvgCode");function buildSvgCodeRenderHtml(e,t){
let n=!0;const i=String(e||"").replace(/<svg\b([^>]*)>/i,(o,l)=>{let c=l;/\sxmlns\s*=/i.test(c)||(c=
` xmlns="http://www.w3.org/2000/svg"${c}`),/\bxlink:/i.test(e)&&!/\sxmlns:xlink\s*=/i.test(c)&&(c=` \
xmlns:xlink="http://www.w3.org/1999/xlink"${c}`);const d=c.match(/\swidth\s*=\s*["']?\s*([\d.]+)\s*(px)?\s*(?:["'\s/]|$)/i);
return d&&Number(d[1])>0&&(n=!1),`<svg${c}>`}),a=`data:image/svg+xml;charset=utf-8,${encodeURIComponent(
i)}`;return`<div class="svg-render-box svg-code-render" data-svg-key="${escapeHtml(String(t||""))}">\
<img src="${a}" alt="SVG"${n?' class="svg-code-fill"':""} decoding="async"></div>`}r(buildSvgCodeRenderHtml,
"buildSvgCodeRenderHtml");function getCanvasModeElements(){const e=get("canvas-panel");return e?{panel:e,
stage:get("conversation-stage"),title:get("canvas-panel-title"),status:get("canvas-panel-status"),blockCount:get(
"canvas-block-count"),blockList:get("canvas-block-list"),panelTabs:get("canvas-panel-tabs"),previewLang:get(
"canvas-preview-lang"),sourceSelect:get("canvas-source-select"),frame:get("canvas-preview-frame"),empty:get(
"canvas-preview-empty"),sourceScroll:get("canvas-source-scroll"),code:get("canvas-code-text"),copyBtn:get(
"canvas-panel-copy-btn"),clearBtn:get("canvas-panel-clear-btn"),closeBtn:get("canvas-panel-close-btn")}:
null}r(getCanvasModeElements,"getCanvasModeElements");function isCanvasHtmlPreviewCandidate(e,t){const n=String(
e||"").trim().toLowerCase();if(n==="html"||n==="htm"||n==="xhtml")return!0;if(n)return!1;const i=String(
t||"");return/<!doctype\s+html/i.test(i)||/<html[\s>]/i.test(i)}r(isCanvasHtmlPreviewCandidate,"isCa\
nvasHtmlPreviewCandidate");function normalizeCanvasBlock(e,t){const n=String(e&&e.lang?e.lang:"").trim(),
i=String(e&&e.code!==void 0&&e.code!==null?e.code:""),a=!!(e&&e.open);return{...e,index:t,lang:n,code:i,
open:a,key:hashString(`${n||"TEXT"}
${i||""}`)}}r(normalizeCanvasBlock,"normalizeCanvasBlock");function parseCanvasMarkdown(e){const t=String(
e||""),n=t.split(/\r?\n/),i=[],a=[],o=/^(\s*)(`{3,}|~{3,})(.*)$/;let l=null,c="",d=[];for(const b of n){
if(!l){const x=b.match(o);if(x){l=x[2],c=String(x[3]||"").trim(),d=[],i.push({lang:c,code:"",open:!0}),
a.push('<div class="canvas-code-placeholder">Canvas\u3067\u8868\u793A\u4E2D</div>');continue}a.push(
b);continue}const y=String(b||"").trim();if(y&&y.replace(/\s+/g,"")===l){const x=i[i.length-1];x&&(x.
code=d.join(`
`),x.open=!1),l=null,c="",d=[];continue}d.push(b);const w=i[i.length-1];w&&(w.code=d.join(`
`))}if(l&&i.length){const b=i[i.length-1];b&&(b.code=d.join(`
`),b.open=!0)}const f=i.map((b,y)=>normalizeCanvasBlock(b,y)),g=selectCanvasPreviewBlock(f,t);return{
renderText:a.join(`
`),blocks:f,primaryBlock:g?g.block:null,primaryIndex:g?g.index:-1,rawText:t}}r(parseCanvasMarkdown,"\
parseCanvasMarkdown");function selectCanvasPreviewBlock(e,t="",n=-1){const i=Array.isArray(e)?e:[];if(Number.
isInteger(n)&&n>=0&&n<i.length){const o=i[n];return{block:o,index:n,previewType:isCanvasHtmlPreviewCandidate(
o.lang,o.code)?"html":"code"}}if(i.length>0){const o=i.length-1,l=i[o];return{block:l,index:o,previewType:isCanvasHtmlPreviewCandidate(
l.lang,l.code)?"html":"code"}}const a=String(t||"");return isCanvasHtmlPreviewCandidate("",a)?{block:normalizeCanvasBlock(
{lang:"html",code:a,open:!0,fallback:!0},0),index:-1,previewType:"html"}:null}r(selectCanvasPreviewBlock,
"selectCanvasPreviewBlock");function getCanvasSelectedBlock(){const e=Array.isArray(canvasPreviewState.
blocks)?canvasPreviewState.blocks:[];if(!e.length){const i=String(canvasPreviewState.rawText||"");return isCanvasHtmlPreviewCandidate(
"",i)?{block:normalizeCanvasBlock({lang:"html",code:i,open:!0,fallback:!0},0),index:-1}:null}const t=Number.
isInteger(canvasPreviewState.selectedIndex)?canvasPreviewState.selectedIndex:-1,n=selectCanvasPreviewBlock(
e,canvasPreviewState.rawText,t);return!n||!n.block?null:n}r(getCanvasSelectedBlock,"getCanvasSelecte\
dBlock");function syncCanvasPreviewButtons(e=document){if(!e||typeof e.querySelectorAll!="function")
return;const t=String(canvasPreviewState.selectedKey||"");e.querySelectorAll(".canvas-preview-btn").
forEach(n=>{const i=String(n.getAttribute("data-code-key")||""),a=!!t&&t===i;n.classList.toggle("can\
vas-active",a),n.setAttribute("aria-pressed",a?"true":"false"),n.setAttribute("data-canvas-active",a?
"1":"0"),n.innerHTML=a?'<i class="fas fa-layer-group"></i>':'<i class="fas fa-window-restore"></i>',
n.title=a?"Canvas\u3067\u8868\u793A\u4E2D":"Canvas\u3067\u30D7\u30EC\u30D3\u30E5\u30FC\u3059\u308B",
n.setAttribute("aria-label",a?"Canvas\u3067\u8868\u793A\u4E2D":"Canvas\u3067\u30D7\u30EC\u30D3\u30E5\u30FC\u3059\u308B")})}
r(syncCanvasPreviewButtons,"syncCanvasPreviewButtons");function isCanvasMobileLayout(){try{return window.
matchMedia("(max-width: 1023px)").matches}catch{return!1}}r(isCanvasMobileLayout,"isCanvasMobileLayo\
ut");function animateCanvasMobileViewEntry(e,t,n){if(!e||!isCanvasMobileLayout()||t===n)return;const i={
preview:get("canvas-preview-shell"),blocks:get("canvas-block-shell"),source:get("canvas-source-shell")},
a={preview:0,blocks:1,source:2},o=i[n];if(!o||!(t in a)||!(n in a))return;canvasPreviewState.viewAnimationToken+=
1;const l=canvasPreviewState.viewAnimationToken;canvasPreviewState.viewAnimationTimer&&(clearTimeout(
canvasPreviewState.viewAnimationTimer),canvasPreviewState.viewAnimationTimer=null),Object.values(i).
forEach(d=>{d&&d.classList.remove("canvas-view-enter-from-left","canvas-view-enter-from-right")}),o.
offsetWidth;const c=a[n]<a[t]?"canvas-view-enter-from-left":"canvas-view-enter-from-right";o.classList.
add(c),canvasPreviewState.viewAnimationTimer=setTimeout(()=>{l===canvasPreviewState.viewAnimationToken&&
(o.classList.remove(c),canvasPreviewState.viewAnimationTimer=null)},340)}r(animateCanvasMobileViewEntry,
"animateCanvasMobileViewEntry");function syncCanvasPanelViewUi(e=canvasPreviewState.mobileView,t={}){
var l,c;const n=getCanvasModeElements();if(!n||!n.panel)return;const i=["preview","blocks","source"].
includes(e)?e:"preview",a=["preview","blocks","source"].includes(t.fromView)?t.fromView:canvasPreviewState.
mobileView;canvasPreviewState.mobileView=i,n.panel.dataset.canvasMobileView=i,(n.panelTabs?Array.from(
n.panelTabs.querySelectorAll("[data-canvas-panel-view]")):[]).forEach(d=>{const f=d.getAttribute("da\
ta-canvas-panel-view")===i;d.classList.toggle("active",f),d.setAttribute("aria-pressed",f?"true":"fa\
lse")}),t.animate===!0&&animateCanvasMobileViewEntry(n,a,i),t.focus!==!1&&isCanvasMobileLayout()&&(i===
"preview"&&n.frame&&!n.frame.classList.contains("hidden")?n.frame.focus({preventScroll:!0}):i==="sou\
rce"&&n.sourceScroll?n.sourceScroll.focus({preventScroll:!0}):i==="blocks"&&n.blockList&&((c=(l=n.blockList).
focus)==null||c.call(l,{preventScroll:!0})))}r(syncCanvasPanelViewUi,"syncCanvasPanelViewUi");function renderCanvasBlockChips(){
const e=getCanvasModeElements();if(!e||!e.blockList)return;const t=Array.isArray(canvasPreviewState.
blocks)?canvasPreviewState.blocks:[];if(e.blockCount&&(e.blockCount.textContent=String(t.length)),!t.
length){e.blockList.innerHTML='<div class="px-2 py-3 text-xs text-gray-500">\u30B3\u30FC\u30C9\u30D6\u30ED\u30C3\u30AF\u3092\u5F85\u6A5F\u4E2D</div>';
return}const n=Number.isInteger(canvasPreviewState.selectedIndex)?canvasPreviewState.selectedIndex:-1;
e.blockList.innerHTML=t.map((i,a)=>{const o=String(i&&i.lang?i.lang:"text").trim()||"text",l=a===n,c=i&&
i.open?"\u751F\u6210\u4E2D":"\u8868\u793A",g=(String(i&&i.code?i.code:"").split(/\r?\n/).find(w=>w.trim())||
"\u7A7A\u306E\u30B3\u30FC\u30C9\u30D6\u30ED\u30C3\u30AF").trim().replace(/\s+/g," ").slice(0,120),b=`${l?
"\u73FE\u5728\u8868\u793A\u4E2D":"\u5207\u308A\u66FF\u3048"}: ${o}`,y=`${b}\u3001${g}`;return`<butto\
n type="button" class="canvas-block-chip${l?" active":""}" data-canvas-block-index="${a}" title="${escapeHtml(
b)}" aria-label="${escapeHtml(y)}" aria-pressed="${l?"true":"false"}"><span class="canvas-block-chip\
-index">#${a+1}</span><span class="canvas-block-chip-main"><span class="canvas-block-chip-lang">${escapeHtml(
o)}</span><span class="canvas-block-chip-preview">${escapeHtml(g)}</span></span><span class="canvas-\
block-chip-state">${l?"\u8868\u793A\u4E2D":c}</span></button>`}).join("")}r(renderCanvasBlockChips,"\
renderCanvasBlockChips");function renderCanvasSourceOptions(){const e=getCanvasModeElements();if(!e||
!e.sourceSelect)return;const t=Array.isArray(canvasPreviewState.blocks)?canvasPreviewState.blocks:[];
if(!t.length){e.sourceSelect.innerHTML='<option value="">-</option>',e.sourceSelect.disabled=!0,e.sourceSelect.
dataset.canvasOptionsSignature="";return}const n=Number.isInteger(canvasPreviewState.selectedIndex)?
canvasPreviewState.selectedIndex:t.length-1;e.sourceSelect.disabled=!1;const i=t.map((o,l)=>{const c=String(
o&&o.lang?o.lang:"text").trim()||"text";return`#${l+1} ${c}`}),a=JSON.stringify(i);e.sourceSelect.dataset.
canvasOptionsSignature!==a&&(e.sourceSelect.innerHTML=i.map((o,l)=>`<option value="${l}">${escapeHtml(
o)}</option>`).join(""),e.sourceSelect.dataset.canvasOptionsSignature=a),e.sourceSelect.value=String(
n)}r(renderCanvasSourceOptions,"renderCanvasSourceOptions");function resetCanvasScrollState(){canvasPreviewState.
sourceScrollTop=0,canvasPreviewState.sourceScrollLeft=0,canvasPreviewState.frameScrollX=0,canvasPreviewState.
frameScrollY=0;const e=getCanvasModeElements();e&&e.sourceScroll&&(e.sourceScroll.scrollTop=0,e.sourceScroll.
scrollLeft=0)}r(resetCanvasScrollState,"resetCanvasScrollState");function instrumentCanvasPreviewDocument(e,t){
const n=Math.max(0,Number(canvasPreviewState.frameScrollX)||0),i=Math.max(0,Number(canvasPreviewState.
frameScrollY)||0),a=String(e||""),o=`(function(){const token=${JSON.stringify(t)};let timer=0;functi\
on report(){parent.postMessage({type:'canvas-preview-scroll',token:token,x:window.scrollX||0,y:windo\
w.scrollY||0},'*')}addEventListener('scroll',function(){clearTimeout(timer);timer=setTimeout(report,\
40)},{passive:true});addEventListener('message',function(event){const data=event.data||{};if(data.ty\
pe==='canvas-preview-restore-scroll'&&data.token===token){requestAnimationFrame(function(){scrollTo(\
Number(data.x)||0,Number(data.y)||0);report()})}});requestAnimationFrame(function(){scrollTo(${n},${i}\
);report()})})();`;try{const l=new DOMParser().parseFromString(a,"text/html"),c=l.createElement("scr\
ipt");return c.setAttribute("data-canvas-scroll-bridge","true"),c.textContent=o,(l.body||l.documentElement).
appendChild(c),`<!DOCTYPE html>
`+l.documentElement.outerHTML}catch{return`${a}<script data-canvas-scroll-bridge>${o}<\/script>`}}r(
instrumentCanvasPreviewDocument,"instrumentCanvasPreviewDocument"),window.addEventListener("message",
e=>{const t=e&&e.data?e.data:null;if(!t||t.type!=="canvas-preview-scroll")return;const n=getCanvasModeElements();
!n||!n.frame||e.source!==n.frame.contentWindow||t.token===canvasPreviewState.frameRenderToken&&(canvasPreviewState.
frameScrollX=Math.max(0,Number(t.x)||0),canvasPreviewState.frameScrollY=Math.max(0,Number(t.y)||0))});
function showCanvasPreviewPanel(){const e=getCanvasModeElements();if(!e)return;canvasPreviewState.panelAnimationToken+=
1;const t=canvasPreviewState.panelAnimationToken;canvasPreviewState.panelHideTimer&&(clearTimeout(canvasPreviewState.
panelHideTimer),canvasPreviewState.panelHideTimer=null),e.panel.classList.remove("hidden","canvas-cl\
osing"),e.stage&&e.stage.classList.add("canvas-enabled"),requestAnimationFrame(()=>{t===canvasPreviewState.
panelAnimationToken&&e.panel.classList.add("canvas-panel-open")})}r(showCanvasPreviewPanel,"showCanv\
asPreviewPanel");function hideCanvasPreviewPanel(e=!0){const t=getCanvasModeElements();if(t){if(canvasPreviewState.
panelAnimationToken+=1,canvasPreviewState.panelHideTimer&&(clearTimeout(canvasPreviewState.panelHideTimer),
canvasPreviewState.panelHideTimer=null),!e){t.panel.classList.add("hidden"),t.panel.classList.remove(
"canvas-panel-open","canvas-closing"),t.stage&&t.stage.classList.remove("canvas-enabled");return}t.panel.
classList.remove("canvas-panel-open"),t.panel.classList.add("canvas-closing"),canvasPreviewState.panelHideTimer=
window.setTimeout(()=>{t.panel.classList.add("hidden"),t.panel.classList.remove("canvas-closing"),t.
stage&&t.stage.classList.remove("canvas-enabled"),canvasPreviewState.panelHideTimer=null},220)}}r(hideCanvasPreviewPanel,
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
en")),t.empty&&t.empty.classList.remove("hidden"),syncCanvasPreviewButtons())}r(resetCanvasPreviewPanel,
"resetCanvasPreviewPanel");function updateCanvasPreviewState(e=null){const t=e||canvasPreviewState.lastCanvasData;
if(!t)return null;canvasPreviewState.lastCanvasData=t,canvasPreviewState.blocks=Array.isArray(t.blocks)?
t.blocks.slice():[],canvasPreviewState.rawText=String(t.rawText||""),canvasPreviewState.renderText=String(
t.renderText||"");const n=canvasPreviewState.blocks,i=Number.isInteger(canvasPreviewState.selectedIndex)?
canvasPreviewState.selectedIndex:-1;if(!n.length){const l=selectCanvasPreviewBlock([],canvasPreviewState.
rawText);return l&&l.block?(canvasPreviewState.selectedIndex=-1,canvasPreviewState.selectedKey=l.block.
key||"",l.block):(canvasPreviewState.selectedIndex=-1,canvasPreviewState.selectedKey="",canvasPreviewState.
selectionMode="auto",i!==-1&&resetCanvasScrollState(),null)}let a=n.length-1;canvasPreviewState.selectionMode===
"manual"&&i>=0&&i<n.length?a=i:canvasPreviewState.selectionMode="auto";const o=n[a]||null;return canvasPreviewState.
selectedIndex=o?a:-1,canvasPreviewState.selectedKey=o&&o.key?o.key:"",i!==canvasPreviewState.selectedIndex&&
resetCanvasScrollState(),o}r(updateCanvasPreviewState,"updateCanvasPreviewState");function refreshCanvasPreviewPanel(){
const e=getCanvasModeElements();if(!e||!canvasModeEnabled)return;showCanvasPreviewPanel(),syncCanvasPanelViewUi(
canvasPreviewState.mobileView||"preview",{focus:!1});const t=Array.isArray(canvasPreviewState.blocks)?
canvasPreviewState.blocks:[],n=getCanvasSelectedBlock(),i=n&&n.block?n.block:null,a=n&&Number.isInteger(
n.index)?n.index:-1,o=!!i,l=String(i&&i.lang?i.lang:"").trim(),c=String(i&&i.code!==void 0&&i.code!==
null?i.code:""),d=o?isCanvasHtmlPreviewCandidate(l,c):!1,f=o?d?"HTML \u3092\u30EA\u30A2\u30EB\u30BF\u30A4\u30E0\u3067\u30D7\u30EC\u30D3\u30E5\u30FC\u3057\u3066\u3044\u307E\u3059":
i&&i.open?"\u30B3\u30FC\u30C9\u30D6\u30ED\u30C3\u30AF\u3092\u751F\u6210\u4E2D":"\u30B3\u30FC\u30C9\u30D6\u30ED\u30C3\u30AF\u3092\u30D7\u30EC\u30D3\u30E5\u30FC\u3057\u3066\u3044\u307E\u3059":
"\u30B3\u30FC\u30C9\u30D6\u30ED\u30C3\u30AF\u3092\u5F85\u6A5F\u4E2D",g=o?d?`HTML Canvas Preview${t.length>
1&&a>=0?` #${a+1}/${t.length}`:""}`:`Canvas Preview: ${l||"text"}${t.length>1&&a>=0?` #${a+1}/${t.length}`:
""}`:"Canvas\u3067\u8868\u793A\u4E2D";e.title&&(e.title.textContent=g),e.status&&(e.status.textContent=
f),e.previewLang&&(e.previewLang.textContent=o?l||"text":"idle");const b=e.sourceScroll?e.sourceScroll.
scrollTop:canvasPreviewState.sourceScrollTop,y=e.sourceScroll?e.sourceScroll.scrollLeft:canvasPreviewState.
sourceScrollLeft;if(e.code&&(e.code.textContent=c),e.sourceScroll&&(e.sourceScroll.scrollTop=b,e.sourceScroll.
scrollLeft=y,canvasPreviewState.sourceScrollTop=e.sourceScroll.scrollTop,canvasPreviewState.sourceScrollLeft=
e.sourceScroll.scrollLeft),e.blockCount&&(e.blockCount.textContent=String(t.length)),renderCanvasBlockChips(),
renderCanvasSourceOptions(),o){canvasPreviewState.frameRenderToken+=1;const w=canvasPreviewState.frameRenderToken,
x=instrumentCanvasPreviewDocument(buildCanvasPreviewDocument(i),w);e.frame&&(e.frame.srcdoc=x,e.frame.
classList.remove("hidden"),e.frame.addEventListener("load",()=>{w!==canvasPreviewState.frameRenderToken||
!e.frame.contentWindow||e.frame.contentWindow.postMessage({type:"canvas-preview-restore-scroll",token:w,
x:canvasPreviewState.frameScrollX,y:canvasPreviewState.frameScrollY},"*")},{once:!0})),e.empty&&e.empty.
classList.add("hidden")}else e.frame&&(e.frame.removeAttribute("srcdoc"),e.frame.classList.add("hidd\
en")),e.empty&&e.empty.classList.remove("hidden");syncCanvasPreviewButtons()}r(refreshCanvasPreviewPanel,
"refreshCanvasPreviewPanel");function applyCanvasSelection(e,t={}){const n=Array.isArray(canvasPreviewState.
blocks)?canvasPreviewState.blocks:[];if(!n.length)return!1;const i=Number(e);if(!Number.isInteger(i)||
i<0||i>=n.length)return!1;const a=canvasPreviewState.selectedIndex!==i;return canvasPreviewState.selectedIndex=
i,canvasPreviewState.selectedKey=n[i]&&n[i].key?n[i].key:"",canvasPreviewState.selectionMode="manual",
a&&resetCanvasScrollState(),syncCanvasPanelViewUi(t.view||"preview",{focus:!1,animate:t.animateView===
!0,fromView:t.transitionFrom}),renderCanvasBlockChips(),syncCanvasPreviewButtons(),refreshCanvasPreviewPanel(),
!0}r(applyCanvasSelection,"applyCanvasSelection");function applyCanvasSelectionByKey(e){const t=Array.
isArray(canvasPreviewState.blocks)?canvasPreviewState.blocks:[];if(!t.length)return!1;const n=String(
e||"");if(!n)return!1;const i=t.findIndex(a=>a&&a.key===n);return i===-1?!1:applyCanvasSelection(i)}
r(applyCanvasSelectionByKey,"applyCanvasSelectionByKey");function decodeCanvasPreviewButtonCode(e){if(!e)
return null;const t=e.getAttribute("data-code")||"";if(!t)return null;let n="";try{n=decodeURIComponent(
t)}catch{n=t}const i=String(e.getAttribute("data-canvas-lang")||e.getAttribute("data-lang")||"").trim(),
a=String(e.getAttribute("data-code-key")||hashString(`${i||"TEXT"}
${n||""}`));return{code:n,lang:i,codeKey:a}}r(decodeCanvasPreviewButtonCode,"decodeCanvasPreviewButt\
onCode");function collectCanvasBlocksFromButton(e){const t=decodeCanvasPreviewButtonCode(e);if(!t)return null;
const n=e&&typeof e.closest=="function"?e.closest(".message-group"):null,i=n?Array.from(n.querySelectorAll(
".canvas-preview-btn")):[];if(!i.length){const c=normalizeCanvasBlock({lang:t.lang,code:t.code,open:!1},
0);return{blocks:[c],selectedIndex:0,selectedKey:c.key||t.codeKey||""}}const a=[];let o=-1;if(i.forEach(
(c,d)=>{const f=decodeCanvasPreviewButtonCode(c);if(!f)return;const g=normalizeCanvasBlock({lang:f.lang,
code:f.code,open:!1},d);a.push(g),o===-1&&f.codeKey===t.codeKey&&(o=a.length-1)}),!a.length)return null;
o===-1&&(o=0);const l=a[o]||a[0]||null;return{blocks:a,selectedIndex:o,selectedKey:l&&l.key?l.key:t.
codeKey||""}}r(collectCanvasBlocksFromButton,"collectCanvasBlocksFromButton");function previewCanvasCodeFromButton(e){
var o;if((o=window.ActivityLog)==null||o.log("html_preview.start"),!e)return!1;const t=collectCanvasBlocksFromButton(
e);if(!t||!t.blocks||!t.blocks.length)return!1;const n=Array.isArray(canvasPreviewState.blocks)?canvasPreviewState.
blocks:[],i=n.findIndex(l=>l&&l.key===t.selectedKey);if(i!==-1&&n.length>1)return applyCanvasSelection(
i);const a=t.blocks[t.selectedIndex]||t.blocks[0]||null;return canvasPreviewState.blocks=t.blocks,canvasPreviewState.
rawText=a&&a.code!==void 0&&a.code!==null?String(a.code):"",canvasPreviewState.renderText=canvasPreviewState.
rawText,canvasPreviewState.selectedIndex=Number.isInteger(t.selectedIndex)?t.selectedIndex:0,canvasPreviewState.
selectedKey=t.selectedKey||a&&a.key||"",canvasPreviewState.selectionMode="manual",resetCanvasScrollState(),
canvasPreviewState.lastCanvasData={renderText:canvasPreviewState.renderText,blocks:t.blocks,primaryBlock:a,
primaryIndex:canvasPreviewState.selectedIndex,rawText:canvasPreviewState.rawText},canvasPreviewState.
mobileView="preview",syncCanvasPanelViewUi("preview",{focus:!1}),refreshCanvasPreviewPanel(),!0}r(previewCanvasCodeFromButton,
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
'<span class="muted">Canvas\u3067\u8868\u793A\u4E2D</span>'}</pre></div></body></html>`}r(buildCanvasPreviewDocument,
"buildCanvasPreviewDocument");function syncCanvasModeUi(e=canvasModeEnabled,t={}){const n=t.persist!==
!1;if(canvasModeEnabled=!!e,n)try{localStorage.setItem(CANVAS_MODE_STORAGE_KEY,canvasModeEnabled?"tr\
ue":"false")}catch{}const i=get("enable-canvas-mode");if(i&&i.checked!==canvasModeEnabled&&(i.checked=
canvasModeEnabled),!canvasModeEnabled){if(hideCanvasPreviewPanel(t.animate!==!1),!activeStreamingBubbleId&&
currentThreadId)try{renderThreadTree({silent:!0,keepScroll:!0})}catch{}return}if(showCanvasPreviewPanel(),
isCanvasMobileLayout()&&syncCanvasPanelViewUi("preview",{focus:!1}),syncCanvasPanelViewUi(canvasPreviewState.
mobileView||"preview",{focus:!1}),!t.skipReset){if(activeStreamingBubbleId)refreshCanvasPreviewPanel();else if(resetCanvasPreviewPanel(),
currentThreadId)try{renderThreadTree({silent:!0,keepScroll:!0})}catch{}}}r(syncCanvasModeUi,"syncCan\
vasModeUi");function normalizeMarkdownNewlines(e){return String(e||"").replace(/\r\n/g,`
`).replace(/\r/g,`
`)}r(normalizeMarkdownNewlines,"normalizeMarkdownNewlines");function stripExactFencedBlock(e,t,n){let i=normalizeMarkdownNewlines(
e);const a=normalizeMarkdownNewlines(n);if(!a&&a!=="")return i;const o=t?[String(t),""]:[""];for(const l of[
"`","~"])for(let c=3;c<=10;c++){const d=l.repeat(c);for(const f of o){const g=`${d}${f}
`,b=`
${d}`,y=g+a+b;i.includes(y)&&(i=i.split(y).join(""))}}return i}r(stripExactFencedBlock,"stripExactFe\
ncedBlock");function stripVisiblePythonOutputBlock(e,t){let n=normalizeMarkdownNewlines(e);const i=normalizeMarkdownNewlines(
t==null?"":String(t)),a=[`**Output:**
`,`**Output:** 
`,"**Output:**"];for(const o of a)for(const l of["`","~"])for(let c=3;c<=10;c++){const d=l.repeat(c);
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
${d}`].forEach(g=>{n.includes(g)&&(n=n.split(g).join(`
`))})}return n}r(stripVisiblePythonOutputBlock,"stripVisiblePythonOutputBlock");function buildChatErrorBubbleHtml(e){
const t=String(e==null?"":e).trim()||"Unknown error";return`<div class="text-red-400 text-xs mt-2 bo\
rder border-red-500 p-2 rounded chat-error-box" role="alert"><i class="fas fa-triangle-exclamation m\
r-1"></i>Error: ${escapeHtml(t)}</div>`}r(buildChatErrorBubbleHtml,"buildChatErrorBubbleHtml");function buildChatErrorMarkdown(e,t=""){
let n=String(e==null?"":e).trim()||"Unknown error";n=n.replace(/```/g,"'''"),n.length>5e4&&(n=n.slice(
0,5e4)+"\u2026");const i="```chat_error\n"+n+"\n```",a=String(t==null?"":t).replace(/\s+$/,"");return a?
a+`

`+i:i}r(buildChatErrorMarkdown,"buildChatErrorMarkdown");function extractPythonExecutionsFromContent(e){
const t=normalizeMarkdownNewlines(e),n=[],i=[];if(!t)return{text:"",executions:n};const a=/(?:^|\n)(`{3,}|~{3,})pyexec[ \t]*\n([\s\S]*?)\n\1[ \t]*(?=\n|$)/g;
let o=t.replace(a,(y,w,x,k)=>{i.push(k);const S=String(x||"").trim();try{const C=JSON.parse(S);n.push(
{code:C&&C.code!=null?String(C.code):"",output:C&&C.output!=null?String(C.output):"",images:C&&Array.
isArray(C.images)?C.images.filter($=>typeof $=="string"):[]})}catch{n.push({code:S,output:""})}return`\

`});const l=/!\[Agentic View\]\(([^)]+)\)/g;if(!n.length&&/!\[Agentic View\]\(/.test(t)&&(o=t.replace(
/(?:^|\n)```python\n([\s\S]*?)\n```(?:\n+\*\*Output:\*\*\n```\n([\s\S]*?)\n```)?/g,(y,w,x,k)=>(i.push(
k),n.push({code:w,output:x||"",images:[]}),`
`))),n.length){const y=new Set(n.flatMap(w=>w.images||[]));for(const w of t.matchAll(l)){if(y.has(w[1]))
continue;let x=i.length-1;for(;x>0&&i[x]>w.index;)x--;const k=n[x];k.images=Array.from(new Set([...k.
images||[],w[1]]))}o=o.replace(l,"")}n.forEach(y=>{y.code&&(o=stripExactFencedBlock(o,"python",y.code),
o=stripExactFencedBlock(o,"py",y.code)),o=stripVisiblePythonOutputBlock(o,y.output)});const c=new Set(
n.flatMap(y=>y.images||[]));o=o.replace(/(`{3,}[\s\S]*?`{3,}|~{3,}[\s\S]*?~{3,}|`[^`\n]*`)|(?<!!)\[([^\]\n]*)\]\(([^)\s]+)\)/g,
(y,w,x,k)=>!w&&c.has(k)&&/\.(?:png|jpe?g|webp|gif|bmp)(?:[?#].*)?$/i.test(k)?`![${x}](${k})`:y);const d=n.
slice().reverse().find(y=>y.images&&y.images.length),f=o.replace(/`{3,}[\s\S]*?`{3,}|~{3,}[\s\S]*?~{3,}|`[^`\n]*`/g,
""),g=new Set(Array.from(f.matchAll(/!\[[^\]\n]*\]\(([^)\s]+)\)/g),y=>y[1])),b=(d?d.images:[]).filter(
y=>/^\/files\/[A-Za-z0-9_./%-]+$/.test(y)&&!g.has(y));return b.length&&(o+=`

**Python\u306E\u6700\u5F8C\u306E\u5B9F\u884C\u753B\u50CF**

`+b.map(y=>`![Python\u306E\u6700\u5F8C\u306E\u5B9F\u884C\u753B\u50CF](${y})`).join(`

`)),o=o.replace(/[ \t]+\n/g,`
`).replace(/\n{3,}/g,`

`).replace(/^\n+/,"").replace(/\n+$/,""),{text:o,executions:n}}r(extractPythonExecutionsFromContent,
"extractPythonExecutionsFromContent");function extractMcpExecutionNotesFromContent(e){const t=normalizeMarkdownNewlines(
e),n=[];if(!t)return{text:"",notes:n};const i=[];return t.split(`
`).forEach(o=>{/^>\s*(?:🔧|🚫)\s*\*\*MCPツール実行(?:[:：]|は|（)/.test(o)?n.push(o.trim()):
i.push(o)}),{text:i.join(`
`).replace(/[ \t]+\n/g,`
`).replace(/\n{3,}/g,`

`).replace(/^\n+/,"").replace(/\n+$/,""),notes:n}}r(extractMcpExecutionNotesFromContent,"extractMcpE\
xecutionNotesFromContent");function appendMcpExecutionNotes(e,t){const n=String(e||"").trim(),i=Array.
isArray(t)?t.filter(Boolean):[];return i.length?n?`${n}

${i.join(`
`)}`:i.join(`
`):n}r(appendMcpExecutionNotes,"appendMcpExecutionNotes");function buildPythonExecDetailBoxHtml(e,t,n){
const i=e&&e.code!=null?String(e.code):"",a=e&&e.output!=null?String(e.output):"";let o="";try{window.
hljs&&typeof window.hljs.highlight=="function"?o=window.hljs.highlight(i,{language:"python"}).value:
o=escapeHtml(i)}catch{o=escapeHtml(i)}const l=(e.images||[]).filter(k=>/^\/files\/[A-Za-z0-9_./%-]+$/.
test(k)).map(k=>`![Python output](${k})`).join(`
`),c=l?`<div class="python-section"><div class="python-label">Images</div>${sanitizeMarkdownHtml(marked.
parse(l))}</div>`:"",d=escapeHtml(a),f=encodeURIComponent(i).replace(/'/g,"%27"),g=encodeURIComponent(
a).replace(/'/g,"%27"),b=hashString(`pyexec-detail
${i}
${a}
${t}`),y=n>1?`Python Execution ${t+1}/${n}`:"Python Execution",w=`<button class="download-btn" data-\
code="${f}" data-lang="python" title="\u30B3\u30FC\u30C9\u3092\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9" aria-label="\u30B3\u30FC\u30C9\u3092\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9"><i class="fas fa-download"\
></i></button>`,x=`<button class="coding-target-btn" data-code="${f}" data-code-key="${b}" data-codi\
ng-lang="python" aria-pressed="false" title="Coding Mode\u306E\u7DE8\u96C6\u5BFE\u8C61\u306B\u6307\u5B9A" aria-label="\u7DE8\u96C6\u5BFE\u8C61\u306B\u6307\u5B9A"><i class="fas\
 fa-quote-right"></i></button>`;return`<div class="code-wrapper python-box" data-collapsed="false" d\
ata-code-key="${b}"><div class="code-header"><span class="code-lang"><i class="fas fa-terminal"></i>\
 ${escapeHtml(y)}</span><div class="code-actions">${x}${w}<button class="copy-btn" data-copy="code" \
data-code="${f}" title="\u30B3\u30FC\u30C9\u3092\u30B3\u30D4\u30FC" aria-label="\u30B3\u30FC\u30C9\u3092\u30B3\u30D4\u30FC"><i class="fas fa-copy"></i></button><button cl\
ass="copy-btn" data-copy="output" data-code="${g}" title="\u51FA\u529B\u3092\u30B3\u30D4\u30FC" aria-label="\u51FA\u529B\u3092\u30B3\u30D4\u30FC"><i class="fas \
fa-align-left"></i></button></div></div><div class="code-body"><div class="python-section"><div clas\
s="python-label">Code</div><pre><code class="hljs language-python python-code">${o}</code></pre></di\
v><div class="python-section"><div class="python-label">Output</div><pre><code class="hljs language-\
plaintext python-output">${d}</code></pre></div>${c}</div></div>`}r(buildPythonExecDetailBoxHtml,"bu\
ildPythonExecDetailBoxHtml");function showPythonExecDetailModal(e=null){if(location.pathname!=="/pyt\
hon-execution"){const t={modal:"python-execution"};e!==null&&(t.messageId=e),history.pushState(t,"",
"/python-execution")}showModal("python-exec-modal")}r(showPythonExecDetailModal,"showPythonExecDetai\
lModal");function openPythonExecDetail(e){const t=messageMeta[e],n=get("python-exec-modal"),i=get("p\
ython-exec-modal-body"),a=get("python-exec-modal-title");if(!n||!i)return;const o=t&&Array.isArray(t.
python_executions)?t.python_executions:[];if(!o.length){showToast("Python\u5B9F\u884C\u7D50\u679C\u304C\u3042\u308A\u307E\u305B\u3093",
"info",!1);return}if(a){const l=o.length>1?`\uFF08${o.length}\u4EF6\uFF09`:"";a.textContent=`Python \
\u5B9F\u884C\u7D50\u679C${l}`}i.innerHTML=o.map((l,c)=>buildPythonExecDetailBoxHtml(l,c,o.length)).join(
""),i.querySelectorAll("img").forEach(l=>{l.addEventListener("click",()=>openImageViewer(l.dataset.viewerSrc||
l.src,"#python-exec-modal-body img",l))}),codingModeEnabled&&(syncCodingTargetButtons(i),syncCodingModeUi(
!0,{persist:!1})),showPythonExecDetailModal(e)}r(openPythonExecDetail,"openPythonExecDetail"),window.
openPythonExecDetail=openPythonExecDetail;function closePythonExecDetail(e=!1){get("python-exec-moda\
l")&&(hideModal("python-exec-modal"),!e&&location.pathname==="/python-execution"&&history.back())}r(
closePythonExecDetail,"closePythonExecDetail"),window.closePythonExecDetail=closePythonExecDetail;function buildAiMarkdownHtml(e,t={}){
const n=extractMcpExecutionNotesFromContent(e),i=appendMcpExecutionNotes(n.text,n.notes);if(typeof window.
buildMathStepsBubbleHtml=="function"){const l=window.buildMathStepsBubbleHtml(i,t);if(l)return!lowBandwidthMode&&
maybeNeedsMathJax(i)&&ensureMathJaxLoaded().catch(()=>{}),l}const a=canvasModeEnabled?parseCanvasMarkdown(
i):{renderText:i,blocks:[],primaryBlock:null,rawText:i};canvasModeEnabled&&(updateCanvasPreviewState(
a),refreshCanvasPreviewPanel());const o=document.createElement("div");return o.className="prose pros\
e-invert text-sm break-words",o.innerHTML=sanitizeMarkdownHtml(a.renderText),wrapRenderedSvgBoxes(o),
lowBandwidthMode||(maybeNeedsHighlight(a.renderText,o)&&ensureHighlightLoaded().catch(()=>{}),maybeNeedsMathJax(
a.renderText)&&ensureMathJaxLoaded().catch(()=>{})),o.outerHTML}r(buildAiMarkdownHtml,"buildAiMarkdo\
wnHtml");function renderAiMarkdownInto(e,t,n={}){if(!e)return;const i=extractMcpExecutionNotesFromContent(
t),a=appendMcpExecutionNotes(i.text,i.notes);if(typeof window.renderMathStepsInto=="function"&&window.
renderMathStepsInto(e,a,n)){lowBandwidthMode||maybeNeedsMathJax(a)&&ensureMathJaxLoaded().catch(()=>{});
return}const o=canvasModeEnabled?parseCanvasMarkdown(a):{renderText:a,blocks:[],primaryBlock:null,rawText:a};
if(canvasModeEnabled&&(updateCanvasPreviewState(o),refreshCanvasPreviewPanel()),n.incrementalMath){const c=document.
createElement("template");c.innerHTML=sanitizeMarkdownHtml(o.renderText,{streamMathSegments:!0});const d=new Map;
e.querySelectorAll(".stream-math-segment[data-stream-math-key]").forEach(g=>{const b=g.getAttribute(
"data-stream-math-key");b&&d.set(b,g)});const f=[];c.content.querySelectorAll(".stream-math-segment[\
data-stream-math-key]").forEach(g=>{const b=d.get(g.getAttribute("data-stream-math-key"));b?g.replaceWith(
b):f.push(g)}),restoreSvgCodeRenders(c.content,collectSvgCodeRenders(e)),e.replaceChildren(c.content),
wrapRenderedSvgBoxes(e),typeof attachGptImageDenoiseButtons=="function"&&attachGptImageDenoiseButtons(
e,get("model-select")&&get("model-select").value||""),queueHighlight(e,o.renderText),queueIncrementalMathTypeset(
f);return}const l=collectSvgCodeRenders(e);e.innerHTML=sanitizeMarkdownHtml(o.renderText),restoreSvgCodeRenders(
e,l),wrapRenderedSvgBoxes(e),typeof attachGptImageDenoiseButtons=="function"&&attachGptImageDenoiseButtons(
e,get("model-select")&&get("model-select").value||""),queueMessageDecorations(e,o.renderText)}r(renderAiMarkdownInto,
"renderAiMarkdownInto");function collectSvgCodeRenders(e){const t=new Map;return!e||typeof e.querySelectorAll!=
"function"||e.querySelectorAll(".svg-code-render[data-svg-key]").forEach(n=>{const i=n.getAttribute(
"data-svg-key");i&&!t.has(i)&&t.set(i,n)}),t}r(collectSvgCodeRenders,"collectSvgCodeRenders");function restoreSvgCodeRenders(e,t){
!e||!t||!t.size||typeof e.querySelectorAll!="function"||e.querySelectorAll(".svg-code-render[data-sv\
g-key]").forEach(n=>{const i=n.getAttribute("data-svg-key"),a=i?t.get(i):null;a&&(t.delete(i),n.replaceWith(
a))})}r(restoreSvgCodeRenders,"restoreSvgCodeRenders");function wrapRenderedSvgBoxes(e){!e||typeof e.
querySelectorAll!="function"||e.querySelectorAll("svg").forEach(t=>{if(!t||!t.parentNode||t.closest(
".svg-render-box")||t.closest("pre, code, .code-wrapper, .thought-container"))return;const n=document.
createElement("span");n.className="svg-render-box",t.parentNode.insertBefore(n,t),n.appendChild(t)})}
r(wrapRenderedSvgBoxes,"wrapRenderedSvgBoxes");const SEARCH_COMPLETE_HTML='<div class="search-box vi\
sible mb-2"><i class="fas fa-check-circle text-green-400"></i> Search complete</div>';
