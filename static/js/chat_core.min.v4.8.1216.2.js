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
"active")})}),document.addEventListener("DOMContentLoaded",()=>{var ji,Oi;initThemeFromServer(),applyLiquidGlassMode(
INITIAL_LIQUID_GLASS_ENABLED),updateCurrentChatHeaderUi();try{sessionStorage.removeItem("browser_fas\
t_mode_gemini_key")}catch{}const e=get("enable-browser-fast-mode");e&&(e.checked=!1,e.onchange=()=>{
if(e.checked){const u=get("enable-batch-mode");u&&u.checked&&(u.checked=!1),requestBrowserFastModeEnable()}else
setBrowserFastModeEnabled(!1)});const t=get("enable-gemini-free-tier");t&&t.addEventListener("change",
()=>{if(browserFastApiKey="",browserFastApiKeyModel="",browserFastBootstrap=null,t.checked){const u=get(
"enable-gemini-flex");u&&u.checked&&(u.checked=!1)}typeof updateGeminiFlexUi=="function"&&updateGeminiFlexUi(
get("model-select")?get("model-select").value:""),typeof schedulePromptTokenEstimate=="function"&&schedulePromptTokenEstimate(
!0)});const n=get("enable-gemini-flex");n&&n.addEventListener("change",()=>{const u=get("gemini-flex\
-container");if(u&&(u.classList.toggle("ring-1",n.checked),u.classList.toggle("ring-lime-300",n.checked)),
n.checked){const f=get("enable-gemini-free-tier");f&&f.checked&&(f.checked=!1,showToast("Flex\u306F\u6709\u6599\u67A0\u306E\u307F\u306E\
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
!0);const f=get("browser-fast-mode-ignore-warning");if(f&&f.checked)try{localStorage.setItem(BROWSER_FAST_IGNORE_WARNING_STORAGE,
"1")}catch{}hideModal("browser-fast-mode-modal"),setBrowserFastModeEnabled(!0,{clearKey:!1}),showToast(
"\u9AD8\u901F\u30E2\u30FC\u30C9\u3092\u6709\u52B9\u306B\u3057\u307E\u3057\u305F\u3002\u751F\u6210\u4E2D\u306F\u518D\u8AAD\u307F\u8FBC\u307F\u3057\u306A\u3044\u3067\u304F\u3060\u3055\u3044\u3002",
"warning",!0)}catch(f){showToast(f.message||"\u4FDD\u5B58\u6E08\u307FGemini API\u30AD\u30FC\u3092\u53D6\u5F97\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F",
"error",!0)}finally{o.disabled=!1,o.innerHTML=u}});const l=get("browser-fast-mode-cancel-btn");l&&(l.
onclick=()=>{hideModal("browser-fast-mode-modal"),setBrowserFastModeEnabled(!1)});const c=document.getElementById(
"alpha-bar");setTimeout(()=>{if(c){const u=document.getElementById("version-display");if(u){const f=c.
getBoundingClientRect(),h=u.getBoundingClientRect(),v=h.left+h.width/2-(f.left+f.width/2),_=h.top+h.
height/2-(f.top+f.height/2);c.style.transform=`translate(${v}px, ${_}px) scale(0.1)`,c.style.opacity=
"0",setTimeout(()=>{u.classList.add("pulse-target"),setTimeout(()=>u.classList.remove("pulse-target"),
2e3),c.remove()},800)}else c.style.opacity="0",setTimeout(()=>c.remove(),1e3)}},3e3);function d(){const u=get(
"gpt-image-options");if(!u)return;isGptImageModel()?u.classList.remove("hidden"):u.classList.add("hi\
dden");const h=(get("model-select").value||"").toLowerCase().includes("gpt-image-2.6"),v=get("gpt-im\
age-format");get("gpt-image-complexity-wrap")&&get("gpt-image-complexity-wrap").classList.toggle("hi\
dden",!h),v&&(Array.from(v.options).forEach(A=>{A.hasAttribute("data-gpt-image-26")&&(A.hidden=!h)}),
!h&&v.value==="gif"&&(v.value="jpeg"));const _=h&&v&&v.value==="gif",T=get("gpt-image-compression-wr\
ap");v&&T&&(v.value==="png"||v.value==="gif"?T.classList.add("hidden"):T.classList.remove("hidden")),
get("gpt-image-gif-wrap")&&get("gpt-image-gif-wrap").classList.toggle("hidden",!_)}r(d,"updateGptIma\
geUi");function m(){const u=get("gemini-image-options");if(!u)return;isGeminiImageModel()?u.classList.
remove("hidden"):u.classList.add("hidden");const h=(get("model-select").value||"").toLowerCase().includes(
"gemini-3.1-flash-lite-image");[get("gemini-image-size"),get("modal-gemini-image-size")].forEach(v=>{
v&&(Array.from(v.options).forEach(_=>{_.value!=="1K"&&(_.disabled=h)}),h&&v.value!=="1K"&&(v.value="\
1K"))})}r(m,"updateGeminiImageUi");function g(){const u=get("grok-image-options");if(!u)return;const f=(get(
"model-select").value||"").toLowerCase(),h=isGrokImageModel(),v=f==="grok-imagine-image-quality"||f===
"grok-imagine-image-2.0",_=f==="grok-imagine-image-2.0";if(h){u.classList.remove("hidden");const A=get(
"grok-image-resolution")?get("grok-image-resolution").parentElement:null;A&&A.classList.toggle("hidd\
en",!v);const M=get("grok-image-quality")?get("grok-image-quality").parentElement:null;M&&M.classList.
toggle("hidden",!_)}else u.classList.add("hidden");if(get("modal-grok-image-options")){const A=get("\
modal-grok-image-resolution")?get("modal-grok-image-resolution").parentElement:null;A&&A.classList.toggle(
"hidden",!v);const M=get("modal-grok-image-quality")?get("modal-grok-image-quality").parentElement:null;
M&&M.classList.toggle("hidden",!_)}}r(g,"updateGrokImageUi");function b(){var ne,oe,pe;const u=get("\
ideogram-image-options"),f=get("modal-ideogram-image-options"),h=get("model-select")&&get("model-sel\
ect").value||"",v=isIdeogramModel(h),_=ideogramModelTraits(h),T={resolution:_.resolution,quality:_.quality,
speed:_.speed,style:_.style,negative:_.negative};if(u&&u.classList.toggle("hidden",!v),f&&f.classList.
toggle("hidden",!v),updateIdeogramPromptInputUi(),!v)return;const A=((ne=get("ideogram-image-operati\
on"))==null?void 0:ne.value)==="remove_background",M=((oe=get("ideogram-image-operation"))==null?void 0:
oe.value)==="remove_object";IDEOGRAM_IMAGE_FIELDS.forEach(ie=>{const he=ie==="operation"||M&&ie==="s\
eed"||!(A||M)&&T[ie]!==!1;["ideogram-image-","modal-ideogram-image-"].forEach(se=>{const Le=get(se+ie);
!Le||!Le.parentElement||Le.parentElement.classList.toggle("hidden",!he)})}),["ideogram-image-style",
"modal-ideogram-image-style"].forEach(ie=>{const he=get(ie);if(!he)return;const se=_.styleOptions.join(
"|");if(he.dataset.options!==se){const Le=he.value;he.innerHTML=_.styleOptions.map(le=>`<option valu\
e="${le}">${le==="auto"?"Auto":le}</option>`).join(""),he.dataset.options=se,he.value=_.styleOptions.
includes(Le)?Le:"auto"}});const $=String(((pe=get("ideogram-image-quality"))==null?void 0:pe.value)||
"").toLowerCase(),D=!!_.resolution4k&&$!=="very_low";["ideogram-image-resolution","modal-ideogram-im\
age-resolution"].forEach(ie=>{const he=get(ie);if(!he)return;const se=Array.from(he.options||[]).find(
Le=>Le.value==="4k");se&&(se.disabled=!D),!D&&he.value==="4k"&&(he.value="2k")});const G=get("ideogr\
am-image-note");G&&(G.textContent=A?"\u203B \u80CC\u666F\u3092\u524A\u9664: \u753B\u50CF1\u679A / 25MB\u307E\u3067 / PNG\u30FBJPEG\u30FBWEBP\u3002\u6DFB\u4ED8\u304C\u306A\u3044\u5834\u5408\u306F\u8868\u793A\u4E2D\u306E\u30D6\u30E9\u30F3\u30C1\u306E\u6700\u5F8C\u306E\u753B\u50CF\u3002\u9001\
\u4FE1\u30DC\u30BF\u30F3\u3060\u3051\u3067\u5B9F\u884C\u3057\u3001\u900F\u904EPNG\u3067\u51FA\u529B":
M?"\u203B Object Remover: \u753B\u50CF1\u679A + \u540C\u3058\u30B5\u30A4\u30BA\u306E\u767D\u9ED2\u30DE\u30B9\u30AF\u753B\u50CF\u304C\u5FC5\u8981\u3067\u3059\u3002\u30DE\u30B9\u30AF\u306E\u767D\u3044\u90E8\u5206\u3092\u524A\u9664\u3057\u307E\u3059":
h.toLowerCase()==="ideogram-4.6"?"\u203B Ideogram 4.6: 4K\u51FA\u529B\u5BFE\u5FDC\uFF08Very low\u306F2K\u307E\u3067\uFF09\u3002\u753B\u50CF\u3092\u6DFB\u4ED8\uFF08\u307E\u305F\u306F\u76F4\u524D\u306E\u753B\u50CF\u304C\u3042\u308B\u5834\u5408\uFF09\u306F Precis\
e Edit\uFF08\u5143\u753B\u50CF\u3068\u540C\u30B5\u30A4\u30BA\uFF09":_.edit?"\u203B Ideogram 4.5: \u753B\u50CF\u3092\u6DFB\u4ED8\uFF08\u307E\u305F\
\u306F\u76F4\u524D\u306E\u753B\u50CF\u304C\u3042\u308B\u5834\u5408\uFF09\u306F Precise Edit\u3002\u51FA\u529B\u306F\u5143\u753B\u50CF\u3068\u540C\u30B5\u30A4\u30BA":
"\u203B Ideogram: \u30C6\u30AD\u30B9\u30C8\u304B\u3089\u306E\u751F\u6210\u306E\u307F\uFF08\u753B\u50CF\u7DE8\u96C6\u306F Ideogram 4.6 / 4.5 \u306E\u307F\uFF09")}
r(b,"updateIdeogramImageUi"),["ideogram-image-operation","modal-ideogram-image-operation","ideogram-\
image-quality","modal-ideogram-image-quality"].forEach(u=>{var f;(f=get(u))==null||f.addEventListener(
"change",()=>{const h=u.startsWith("modal-")?u.slice(6):`modal-${u}`,v=get(h);v&&(v.value=get(u).value),
b(),u.endsWith("operation")&&E()})});function y(){var v;const u=get("grok-video-options");if(!u)return;
const f=String(((v=get("model-select"))==null?void 0:v.value)||"").toLowerCase();isGrokVideoModel()?
u.classList.remove("hidden"):u.classList.add("hidden");const h=get("grok-video-resolution");if(h){const _=Array.
from(h.options).find(A=>A.value==="1080p"),T=["grok-imagine-video-1.5","grok-imagine-video-1.5-lite"].
includes(f);_&&(_.disabled=!T),!T&&h.value==="1080p"&&(h.value="720p")}}r(y,"updateGrokVideoUi");function w(){
var _;const u=get("gemini-video-options");if(!u)return;const f=String(((_=get("model-select"))==null?
void 0:_.value)||"").toLowerCase();isGeminiVideoModel()?u.classList.remove("hidden"):u.classList.add(
"hidden");const h=get("gemini-video-resolution");if(h){const T=Array.from(h.options).find(M=>M.value===
"4K"),A=f==="veo-3.1-lite-generate-preview"||f==="veo-3.1-fast-generate-preview"||f==="gemini-omni-f\
lash";T&&(T.disabled=A),A&&h.value==="4K"&&(h.value="1080p")}const v=get("gemini-video-duration-wrap");
v&&v.classList.toggle("hidden",f==="gemini-omni-1.1-flash")}r(w,"updateGeminiVideoUi");function x(){
const u=get("gemini-music-options");if(!u)return;const f=isGeminiRealtimeMusicModel(),h=isGeminiMusicModel()&&
!f;u.classList.toggle("hidden",!h);const v=get("lyria-realtime-studio-bar");v&&v.classList.toggle("h\
idden",!f)}r(x,"updateGeminiMusicUi");function k(){var A;const u=get("xai-chat-options");if(!u)return;
const f=String(((A=get("model-select"))==null?void 0:A.value)||"").toLowerCase(),h=f.startsWith("gro\
k-")&&!isGrokImageModel(f)&&!isGrokVideoModel(f)&&!f.includes("voice");u.classList.toggle("hidden",!h);
const v=get("xai-logprobs"),_=get("xai-top-logprobs"),T=f.includes("grok-4.20");v&&(v.disabled=T,T&&
(v.checked=!1)),_&&(_.disabled=T,T&&(_.value=""))}r(k,"updateXaiChatUi");function S(){const u=isMistralOcrModel(),
f=get("mistral-ocr-options");f&&f.classList.toggle("hidden",!u);const h=get("modal-mistral-ocr-optio\
ns");h&&h.classList.toggle("hidden",!u),["canvas-mode-container","coding-mode-container","browser-fa\
st-mode-container"].forEach(v=>{const _=get(v);_&&(_.classList.toggle("opacity-50",u),_.classList.toggle(
"pointer-events-none",u))}),u&&(canvasModeEnabled&&syncCanvasModeUi(!1,{persist:!1}),codingModeEnabled&&
syncCodingModeUi(!1,{persist:!1}),typeof browserFastModeEnabled!="undefined"&&browserFastModeEnabled&&
setBrowserFastModeEnabled(!1))}r(S,"updateMistralOcrUi");function C(){const u=get("image-input-limit\
s");if(!u)return;const f=(get("model-select").value||"").toLowerCase();let h="",v=!1;if(f.includes("\
gpt-image"))v=!0,h=['<div class="font-bold text-gray-300 mb-1">GPT-Image \u5165\u529B\u5236\u9650</div>',
"<div>\u6700\u5927 16 \u679A / \u753B\u50CF1\u679A\u3042\u305F\u308A 50MB \u672A\u6E80 / PNG\u30FBJPG\u30FBWEBP</div>",
"<div>\u30DE\u30B9\u30AF\u4F7F\u7528\u6642: PNG\u306E\u307F\u30014MB\u672A\u6E80\u3001\u5143\u753B\u50CF\u3068\u540C\u30B5\u30A4\u30BA</div>"].
join("");else if(f==="deepseek-v4.1-flash"||f==="deepseek-v4-flash-vision-exp")v=!0,h=['<div class="\
font-bold text-gray-300 mb-1">DeepSeek V4.1 Flash \u5165\u529B\u5236\u9650</div>',"<div>JPEG\u30FBPNG\u30FBGIF\
\u30FBWebP / \u753B\u50CF1\u679A\u3042\u305F\u308A\u6700\u592732MB / \u30EA\u30AF\u30A8\u30B9\u30C8\u5408\u8A0848MB</div>",
"<div>\u753B\u50CF\u306F\u7D04800\xD7800\u76F8\u5F53\u3078\u81EA\u52D5\u30EA\u30B5\u30A4\u30BA\uFF081\u679A\u3042\u305F\u308A\u6700\u5927384\u30C8\u30FC\u30AF\u30F3\uFF09</div>"].
join("");else if(!f.includes("deepseek"))if(isGeminiImageModelKey(f))v=!0,f.includes("gemini-3.1-fla\
sh-lite-image")?h=['<div class="font-bold text-gray-300 mb-1">Nano Banana 2 Lite \u5165\u529B\u76EE\u5B89</div>',
"<div>\u753B\u50CF\u751F\u6210\u30FB\u7DE8\u96C6 / 1K\u51FA\u529B / \u6700\u592714\u679A\u306E\u53C2\u7167\u753B\u50CF\u306B\u5BFE\u5FDC</div>",
"<div>\u8907\u6570\u53C2\u7167\u3084\u9023\u7D9A\u7DE8\u96C6\u3088\u308A\u3001\u4F4E\u9045\u5EF6\u30FB\u5927\u91CF\u751F\u6210\u5411\u3051\u3067\u3059</div>"].
join(""):f==="gemini-nano-banana-2.1"?h=['<div class="font-bold text-gray-300 mb-1">Nano Banana 2.1 \
\u5165\u529B\u76EE\u5B89</div>',"<div>\u753B\u50CF\u751F\u6210\u30FB\u7DE8\u96C6 / 1K\u30FB2K\u30FB4K\u51FA\u529B / \u6700\u592714\u679A\u306E\u53C2\u7167\u753B\u50CF\u306B\u5BFE\u5FDC</div>",
"<div>\u52D5\u753B\u3092\u53C2\u8003\u306B\u3057\u305F\u753B\u50CF\u751F\u6210\u306B\u3082\u5BFE\u5FDC\u3057\u307E\u3059</div>"].
join(""):f.includes("gemini-3.1-flash-image")?h=['<div class="font-bold text-gray-300 mb-1">Nano Ban\
ana 2 \u5165\u529B\u76EE\u5B89</div>',"<div>\u753B\u50CF\u5165\u529B\u306F\u6700\u59273\u679A\u7A0B\u5EA6\u3092\u63A8\u5968\uFF08Gemini 3.1 Flash Image\uFF09</div>"].
join(""):f.includes("gemini-2.5")&&f.includes("image")?h=['<div class="font-bold text-gray-300 mb-1"\
>Nano Banana \u5165\u529B\u76EE\u5B89</div>',"<div>\u753B\u50CF\u5165\u529B\u306F\u6700\u59273\u679A\u307E\u3067\u304C\u63A8\u5968</div>"].
join(""):h=['<div class="font-bold text-gray-300 mb-1">Nano Banana Pro \u5165\u529B\u76EE\u5B89</div>',
"<div>\u9AD8\u7CBE\u5EA6\u306F\u6700\u59275\u679A / \u5408\u8A0814\u679A\u307E\u3067\u5BFE\u5FDC</div>"].
join("");else if(isMistralOcrModel(f))v=!0,h=['<div class="font-bold text-gray-300 mb-1">Mistral OCR\
 4 \u5165\u529B</div>',"<div>PDF / PNG / JPEG / TIFF / BMP / GIF / WEBP / DOCX / PPTX\u3001\u307E\u305F\u306F\u516C\u958BURL</div>",
"<div>\u6700\u5927 512MB / \u4F1A\u8A71\u5C65\u6B74\u306F\u9001\u4FE1\u3057\u307E\u305B\u3093 / \u30C1\u30E3\u30C3\u30C8\u88DC\u5B8C\u30FBSearch\u30FBPython\u30FBCanvas \u975E\u5BFE\u5FDC</div>"].
join("");else if(f.includes("grok"))v=!0,h=['<div class="font-bold text-gray-300 mb-1">Grok \u753B\u50CF\u5165\u529B\u5236\u9650</\
div>',"<div>\u6700\u5927 20MiB / PNG\u30FBJPG \u306E\u307F / \u679A\u6570\u5236\u9650\u306A\u3057</div>"].
join("");else if(isIdeogramModel(f)){v=!0;const _=f.toLowerCase()==="ideogram-4.6"?"Ideogram 4.6 \u5165\u529B\u5236\
\u9650":"Ideogram 4.5 \u5165\u529B\u5236\u9650";h=ideogramModelTraits(f).edit?[`<div class="font-bol\
d text-gray-300 mb-1">${_}</div>`,"<div>\u7DE8\u96C6\u3059\u308B\u753B\u50CF1\u679A + \u53C2\u8003\u753B\u50CF\u306F\u6700\u59274\u679A / 1\u679A\u3042\u305F\u308A25MB\u307E\u3067 / PNG\u30FBJPEG\u30FBWEBP</div>",
"<div>\u753B\u50CF\u304C\u306A\u3044\u5834\u5408\u306F\u76F4\u524D\u306E\u753B\u50CF\u3092\u7DE8\u96C6\u3057\u307E\u3059\u3002\u80CC\u666F\u524A\u9664\u3068 Object Remover \u3082\u5229\u7528\u3067\u304D\u307E\u3059</div>"].
join(""):['<div class="font-bold text-gray-300 mb-1">Ideogram \u5165\u529B</div>',"<div>\u751F\u6210\u30FB\u7DE8\u96C6\u3067\u306F\u753B\u50CF\u5165\u529B\u306F\
 Ideogram 4.6 / 4.5 \u306E\u307F\u3002\u80CC\u666F\u524A\u9664\u3068 Object Remover \u306F\u5168\u30E2\u30C7\u30EB\u3067\u5229\u7528\u3067\u304D\u307E\u3059</div>"].
join("")}else f.includes("grok")&&f.includes("video")&&(v=!0,h=['<div class="font-bold text-gray-300\
 mb-1">Grok \u52D5\u753B\u751F\u6210\u5236\u9650</div>',"<div>Duration: 1-15s / Resolution: 720p, 48\
0p</div>","<div>\u753B\u50CF\u304B\u3089\u306E\u52D5\u753B\u751F\u6210\u306B\u5BFE\u5FDC (PNG\u30FBJPG)</div>"].
join(""));v?(u.innerHTML=h,u.classList.remove("hidden")):(u.classList.add("hidden"),u.innerHTML="")}
r(C,"updateImageInputLimits");function E(){const u=get("enable-sys-prompt"),f=!!(u&&u.disabled),h=!!(u&&
u.checked);H(),u&&(u.disabled?!f&&h?u.dataset.restoreChecked="1":f||delete u.dataset.restoreChecked:
(f&&u.dataset.restoreChecked==="1"&&(u.checked=!0),delete u.dataset.restoreChecked))}r(E,"toggleOpti\
ons"),window.toggleOptions=E;function j(u){const f=get("thinking-options"),h=get("thinking-level"),v=get(
"reasoning-effort"),_=get("enable-thinking"),T=get("thinking-budget-label"),A=get("thinking-budget"),
M=u==="effort";if(f&&(f.dataset.thinkingMode=M?"effort":"thinking"),h&&h.classList.toggle("hidden",M),
v&&v.classList.toggle("hidden",!M),T&&T.classList.toggle("hidden",M),A&&A.classList.toggle("hidden",
M),!!_)if(M){_.dataset.thinkingChecked===void 0&&(_.dataset.thinkingChecked=_.checked?"1":"0");const $=v?
Array.from(v.options).find(G=>G.value==="none"):null,D=!!($&&!$.disabled&&!$.classList.contains("hid\
den"));_.checked=D?!!(v&&String(v.value||"").toLowerCase()!=="none"):!0,_.disabled=!D}else _.dataset.
thinkingChecked!==void 0&&(_.checked=_.dataset.thinkingChecked==="1",delete _.dataset.thinkingChecked)}
r(j,"setComposerThinkingMode");function H(){const u=get("model-select");if(!u)return;const f=u.value,
h=String(f||"").toLowerCase(),v=h.includes("deepseek"),_=h.startsWith("glm-"),T=get("thinking-option\
s"),A=get("reasoning-effort-container"),M=get("enable-thinking"),$=get("thinking-level"),D=get("thin\
king-budget"),G=get("enable-search"),ne=get("search-container"),oe=get("url-context-container"),pe=get(
"enable-maps"),ie=get("maps-grounding-container"),he=get("enable-sys-prompt"),se=get("sys-prompt-opt\
ion"),Le=get("enable-python"),le=get("python-container"),ge=get("prompt-cache-container"),_e=get("en\
able-prompt-cache"),ce=f==="gpt-5-search-api",xe=f.includes("tts"),Fe=isMistralOcrModel(f),De=h.includes(
"gemini-3.1-flash-lite-image"),_t=h==="gemini-nano-banana-2.1",ut=h.includes("gemini-3.1-flash-image")&&
!De||_t,It=isClaudeModelKey(f),Zt=h==="gemini-3.8-flash-cyber",Ie=isLlmModel()&&!v&&!xe&&!h.includes(
"realtime")&&!h.includes("native-audio")&&!h.includes("live");ge&&(Ie?(ge.classList.remove("hidden",
"opacity-50","pointer-events-none"),_e&&(_e.disabled=!1)):(_e&&(_e.checked=!1,_e.disabled=!0),ge.classList.
add("opacity-50","pointer-events-none"))),updatePromptCacheUi(),T&&T.classList.add("hidden"),A&&A.classList.
add("hidden"),j("thinking");const Me=get("vision-model-info");if(Me&&Me.classList.add("hidden"),A){const $e=get(
"reasoning-effort");if($e){Array.from($e.options).forEach(Ge=>{const Ze=h==="gpt-5.6"||h.startsWith(
"gpt-5.6-"),ln=h.startsWith("gpt-6"),$n=h==="gpt-6-sol"||h==="gpt-6-luna"||h==="gpt-6.1-terra",Gn=h===
"deepseek-v4.1-flash"||h==="deepseek-v4-flash-0731"||h==="deepseek-v4-flash"||h==="deepseek-v4-flash\
-vision-exp",Pn=h==="deepseek-v4-pro",Q=h.includes("grok-4.5"),re=h.includes("grok-4.6");Ge.value===
"max"?Ge.classList.toggle("hidden",!Ze&&!ln&&!Gn&&!Pn):Ge.value==="xhigh"?Ge.classList.toggle("hidde\
n",!re&&!h.includes("multi-agent")&&!Ze&&!ln):Ge.value==="medium"?Ge.classList.toggle("hidden",!(isSarashinaThinkingModel(
f)||h.includes("grok-4.3")||Q||re||h.includes("grok-4.20-0309-reasoning")||h.includes("grok-build")||
h.includes("multi-agent")||h.includes("gpt-5")||ln||h.includes("o1")||h.includes("o3"))):Ge.value===
"none"?Ge.classList.toggle("hidden",!h.includes("grok-4.3")&&!h.includes("grok-build")&&!h.includes(
"gpt-5")&&!$n&&!Gn&&!Pn):Ge.value==="low"&&Ge.classList.toggle("hidden",Pn)});const Je=$e.selectedOptions&&
$e.selectedOptions[0];Je&&Je.classList.contains("hidden")&&($e.value=v?"high":"medium")}}oe&&oe.classList.
add("hidden"),ie&&ie.classList.add("hidden"),M&&(M.disabled=!1),D&&(D.disabled=!0,D.classList.add("o\
pacity-50"));const Qe=isGeminiImageModelKey(f);if(xe||Fe)ne&&(get("enable-search").checked=!1,ne.classList.
add("opacity-50","pointer-events-none")),oe&&(get("enable-url-context").checked=!1,oe.classList.add(
"opacity-50","pointer-events-none")),ie&&pe&&(pe.checked=!1,ie.classList.add("opacity-50","pointer-e\
vents-none")),le&&(Le.checked=!1,le.classList.add("opacity-50","pointer-events-none")),he&&se&&(he.checked=
!1,he.disabled=!0,se.classList.add("opacity-50"));else if(ut||De)ie&&pe&&(pe.checked=!1,ie.classList.
add("hidden","opacity-50","pointer-events-none")),T.classList.remove("hidden"),_t?(Array.from($.options).
forEach($e=>{$e.disabled=$e.value==="low"}),["minimal","medium","high"].includes($.value)||($.value=
"medium")):(Array.from($.options).forEach($e=>{["low","medium"].includes($e.value)&&($e.disabled=!0),
["minimal","high"].includes($e.value)&&($e.disabled=!1)}),["minimal","high"].includes($.value)||($.value=
De?"minimal":"high")),M&&(M.disabled=!1),De&&(G&&(G.checked=!1,G.disabled=!0),ne&&ne.classList.add("\
opacity-50","pointer-events-none"));else if(Qe)ie&&pe&&(pe.checked=!1,ie.classList.add("hidden","opa\
city-50","pointer-events-none"));else if(It)T.classList.remove("hidden"),D&&(D.disabled=!1,D.classList.
remove("opacity-50")),Array.from($.options).forEach($e=>{$e.disabled=!0}),le&&(Le.checked=!1,le.classList.
add("opacity-50","pointer-events-none"));else if(Zt){T&&T.classList.remove("hidden"),M&&(M.checked=!0,
M.disabled=!0),Array.from($.options).forEach(Je=>{Je.disabled=!["low","medium","high"].includes(Je.value)}),
["low","medium","high"].includes($.value)||($.value="medium"),[ne,oe,ie,le].forEach(Je=>{Je&&Je.classList.
add("opacity-50","pointer-events-none")}),[G,pe,Le].forEach(Je=>{Je&&(Je.checked=!1,Je.disabled=!0)});
const $e=get("enable-url-context");$e&&($e.checked=!1,$e.disabled=!0),he&&se&&(he.disabled=!1,se.classList.
remove("opacity-50"))}else if(f.includes("gemini")&&!Qe){T.classList.remove("hidden"),oe&&oe.classList.
remove("hidden","opacity-50","pointer-events-none");const $e=f.includes("gemini-3")||f.includes("gem\
ini-4");ie&&($e?ie.classList.remove("hidden","opacity-50","pointer-events-none"):(pe&&(pe.checked=!1),
ie.classList.add("hidden","opacity-50","pointer-events-none")));const Je=f.includes("flash"),Ge=f===
"gemini-4-hydrogen";Array.from($.options).forEach(Ze=>{Ge?Ze.disabled=!["low","medium","high","xhigh"].
includes(Ze.value):f==="gemini-4-carbon"||f==="gemini-4-argon"||f==="gemini-3.8-flash"||f==="gemini-\
3.7-flash"?Ze.disabled=!["low","medium","high"].includes(Ze.value):f==="gemini-3.6-flash"?Ze.disabled=
!["medium","high"].includes(Ze.value):f==="gemini-3.5-flash-lite"?Ze.disabled=!["minimal","medium","\
high"].includes(Ze.value):Ze.value==="xhigh"?Ze.disabled=!0:["minimal","medium"].includes(Ze.value)?
Ze.disabled=!Je:Ze.disabled=!1}),Ge&&!["low","medium","high","xhigh"].includes($.value)?$.value="hig\
h":(f==="gemini-4-carbon"||f==="gemini-4-argon"||f==="gemini-3.8-flash"||f==="gemini-3.7-flash")&&![
"low","medium","high"].includes($.value)||f==="gemini-3.6-flash"&&!["medium","high"].includes($.value)?
$.value="medium":f==="gemini-3.5-flash-lite"&&!["minimal","medium","high"].includes($.value)?$.value=
"minimal":!Je&&["minimal","medium"].includes($.value)&&($.value="high"),$e?M&&(M.checked=!0,M.disabled=
!0):M&&(M.disabled=!1),D&&f.includes("gemini-2.5")&&(D.disabled=!1,D.classList.remove("opacity-50")),
D&&!f.includes("gemini-2.5")&&(D.disabled=!0,D.classList.add("opacity-50"))}if(isLlmModel()&&(h.includes(
"gpt-5")||h.includes("o1")||h.includes("o3")||h.includes("grok-4.3")||h.includes("grok-4.5")||h.includes(
"grok-4.6")||h.includes("grok-4.20-0309-reasoning")||h.includes("grok-build")||h.includes("multi-age\
nt")||h.includes("gpt")&&!h.includes("tts")))T&&T.classList.remove("hidden"),j("effort"),ne&&ne.classList.
remove("opacity-50","pointer-events-none");else if(v){T&&T.classList.remove("hidden"),j("effort");const $e=get(
"vision-model-info");if($e&&$e.classList.toggle("hidden",h==="deepseek-v4.1-flash"||h==="deepseek-v4\
-flash-vision-exp"),G&&(G.disabled=!1),ne&&ne.classList.remove("opacity-50","pointer-events-none"),oe){
const Je=get("enable-url-context");Je&&(Je.checked=!1),oe.classList.add("opacity-50","pointer-events\
-none")}ie&&pe&&(pe.checked=!1,ie.classList.add("opacity-50","pointer-events-none"))}else Fe||(ne&&ne.
classList.remove("opacity-50","pointer-events-none"),ie&&pe&&(pe.checked=!1,ie.classList.add("hidden",
"opacity-50","pointer-events-none")));if(xe?le&&le.classList.add("opacity-50","pointer-events-none"):
(le&&le.classList.remove("opacity-50","pointer-events-none"),(!Qe||ut)&&!f.includes("gpt-image")&&(he.
disabled=!1,se.classList.remove("opacity-50"))),(Qe&&!ut||f.includes("gpt-image")||isGrokImageModel()||
isIdeogramModel(f)||isGrokVideoModel()||Fe)&&he&&se&&(he.checked=!1,he.disabled=!0,se.classList.add(
"opacity-50")),le&&(isLlmModel()?(le.classList.remove("hidden"),Le.disabled=!1):(Le.checked=!1,Le.disabled=
!0,le.classList.add("hidden"))),ce?(G&&(G.checked=!0,G.disabled=!0),ne&&ne.classList.add("opacity-50",
"pointer-events-none"),le&&(Le.checked=!1,Le.disabled=!0,le.classList.add("opacity-50","pointer-even\
ts-none"))):G&&!f.includes("tts")&&!Fe&&!De&&(G.disabled=!1),Zt){[G,pe,Le].forEach(Je=>{Je&&(Je.checked=
!1,Je.disabled=!0)});const $e=get("enable-url-context");$e&&($e.checked=!1,$e.disabled=!0),[ne,oe,ie,
le].forEach(Je=>{Je&&Je.classList.add("opacity-50","pointer-events-none")})}_&&(Me&&Me.classList.toggle(
"hidden",["glm-5.3-flash","glm-5.3-flashx","glm-4.6v","glm-4.6v-flashx","glm-4.6v-flash","glm-4.5v"].
includes(h)),[G,Le].forEach($e=>{$e&&($e.checked=!1,$e.disabled=!0)}),[ne,le].forEach($e=>{$e&&$e.classList.
add("opacity-50","pointer-events-none")})),applySarashinaToggleOptions(f,h,{searchChk:G,pyChk:Le,searchCont:ne,
pyCont:le,thinkOpts:T,thinkChk:M,reasonOpts:A,sysChk:he,sysLbl:se,vmi:Me,setMode:j}),updateSarashinaTaskUi(
f);const St=get("mask-btn");St&&(isGptImageModel()||isIdeogramObjectRemoval()?St.classList.remove("h\
idden"):(St.classList.add("hidden"),currentMaskImage=null,updateMaskPreview())),updateTtsUi(),updateStsUi(),
updateStsOptions(),d(),m(),g(),b(),y(),w(),x(),updateBatchUi(f);const en=get("gemini-free-tier-conta\
iner");if(en){const $e=typeof isGeminiApiModel=="function"&&isGeminiApiModel(f)&&(typeof currentGeminiBackend!=
"function"||currentGeminiBackend()!=="vertex_ai");en.classList.toggle("hidden",!$e)}k(),S(),C(),purgeUnsupportedAttachments(
!0),refreshMinimalOptionsIfOpen(),applyMcpPromptChipUi()}r(H,"toggleOptionsForModel"),get("model-sel\
ect")&&(get("model-select").addEventListener("change",E),get("model-select").addEventListener("chang\
e",()=>schedulePromptTokenEstimate(!0))),bindPromptCacheControls(),E(),minimalPromptMode?setMinimalPromptMode(
!0):setCompactPromptMode(compactPromptMode,!0),renderWelcomeQuickStart();const J=get("enable-canvas-\
mode");J&&(J.checked=canvasModeEnabled,J.addEventListener("change",()=>syncCanvasModeUi(J.checked))),
syncCanvasModeUi(canvasModeEnabled,{persist:!1,skipReset:!1});const q=get("enable-coding-mode");q&&(q.
checked=codingModeEnabled,q.addEventListener("change",()=>syncCodingModeUi(q.checked))),get("clear-c\
oding-target-btn")&&get("clear-coding-target-btn").addEventListener("click",()=>{codingTargetSelection=
null,syncCodingModeUi(codingModeEnabled,{persist:!1}),showToast("\u6700\u65B0\u306E\u30B3\u30FC\u30C9\u30D6\u30ED\u30C3\u30AF\u3092\u81EA\u52D5\u9078\u629E\u3057\u307E\u3059",
"info",!1)}),syncCodingModeUi(codingModeEnabled,{persist:!1}),get("canvas-panel-close-btn")&&get("ca\
nvas-panel-close-btn").addEventListener("click",()=>syncCanvasModeUi(!1)),get("canvas-panel-clear-bt\
n")&&get("canvas-panel-clear-btn").addEventListener("click",()=>{canvasModeEnabled&&(resetCanvasPreviewPanel(),
showToast("Canvas\u30D7\u30EC\u30D3\u30E5\u30FC\u3092\u30AF\u30EA\u30A2\u3057\u307E\u3057\u305F","in\
fo",!1))}),get("canvas-block-list")&&get("canvas-block-list").addEventListener("click",u=>{const f=u.
target.closest("[data-canvas-block-index]");if(!f)return;const h=Number(f.getAttribute("data-canvas-\
block-index"));applyCanvasSelection(h,{view:"preview",animateView:!0,transitionFrom:"blocks"})}),get(
"canvas-source-select")&&get("canvas-source-select").addEventListener("change",u=>{if(u.target.value===
"")return;const f=Number(u.target.value);Number.isInteger(f)&&applyCanvasSelection(f,{view:"source"})}),
get("canvas-panel-tabs")&&get("canvas-panel-tabs").addEventListener("click",u=>{const f=u.target.closest(
"[data-canvas-panel-view]");if(!f)return;const h=f.getAttribute("data-canvas-panel-view");syncCanvasPanelViewUi(
h,{focus:!1})}),get("canvas-panel-copy-btn")&&get("canvas-panel-copy-btn").addEventListener("click",
()=>{const u=getCanvasModeElements(),f=u&&u.code&&u.code.textContent||"";if(!f.trim()){showToast("\u30B3\u30D4\
\u30FC\u3059\u308B\u30B3\u30FC\u30C9\u304C\u3042\u308A\u307E\u305B\u3093","info",!1);return}copyToClipboard(
f,()=>showToast("Canvas\u30B3\u30FC\u30C9\u3092\u30B3\u30D4\u30FC\u3057\u307E\u3057\u305F","success"),
()=>showToast("\u30B3\u30D4\u30FC\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",!0))});const I=get(
"prompt-controls-toggle-btn");I&&(I.onclick=()=>togglePromptControlDetails()),get("tts-voice")&&get(
"tts-voice").addEventListener("change",updateTtsUi),get("sarashina-rerank-task-type")&&get("sarashin\
a-rerank-task-type").addEventListener("change",()=>{const u=get("sarashina-rerank-inst-wrap");u&&u.classList.
toggle("hidden",get("sarashina-rerank-task-type").value!=="CUSTOMIZE")}),get("gpt-image-format")&&get(
"gpt-image-format").addEventListener("change",()=>d()),get("gemini-image-size")&&get("gemini-image-s\
ize").addEventListener("change",()=>m()),get("tts-speed")&&get("tts-speed-label")&&get("tts-speed").
addEventListener("input",()=>{get("tts-speed-label").textContent=`${Number(get("tts-speed").value||1).
toFixed(2)}x`}),get("sts-speed")&&get("sts-speed-label")&&get("sts-speed").addEventListener("input",
()=>{get("sts-speed-label").textContent=`${Number(get("sts-speed").value||1).toFixed(2)}x`}),window.
marked&&typeof window.marked.use=="function"&&window.marked.use({renderer:{code(u,f,h){const v=(f||"").
match(/\S*/)[0];if(v==="pyexec")return"";if(v==="chat_error")return buildChatErrorBubbleHtml(u||"");
const _=u||"",T=(v||"").toLowerCase();if(T==="mathsvg"){const se=getRenderableSvgCode("mathsvg",_);return se&&
typeof window.buildMathSvgRenderHtml=="function"?window.buildMathSvgRenderHtml(se):""}let A="";try{const se=hljs.
getLanguage(v)?v:"plaintext";activeStreamingBubbleId&&_.length>2e4?A=escapeHtml(_):A=hljs.highlight(
_,{language:se}).value}catch{A=escapeHtml(_)}const M=encodeURIComponent(_).replace(/'/g,"%27"),$=detectBlockedScriptsInCode(
_),D=hashString(`${v||"TEXT"}
${_||""}`);let G="";if(canvasModeEnabled){const se=String(canvasPreviewState.selectedKey||"")===D,Le=se?
"Canvas\u3067\u8868\u793A\u4E2D":"Canvas\u3067\u30D7\u30EC\u30D3\u30E5\u30FC\u3059\u308B";G=`<button\
 class="canvas-preview-btn${se?" canvas-active":""}" data-code="${M}" data-code-key="${D}" data-canv\
as-lang="${escapeHtml(v||"txt")}" title="${Le}" aria-label="${Le}" aria-pressed="${se?"true":"false"}\
"><i class="fas ${se?"fa-layer-group":"fa-window-restore"}"></i></button>`}else if(isHtmlPreviewCandidate(
T,_)){const se=$?"\u30BB\u30FC\u30D5\u30D7\u30EC\u30D3\u30E5\u30FC":"\u30D7\u30EC\u30D3\u30E5\u30FC";
G=`<button class="html-preview-btn" data-code="${M}" ${$?'data-suspicious="1"':""} title="${se}" ari\
a-label="${se}"><i class="fas ${$?"fa-shield-halved":"fa-up-right-from-square"}"></i></button>`}const ne=`\
<button class="download-btn" data-code="${M}" data-lang="${v||"txt"}" title="\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9" aria-label="\u30C0\u30A6\u30F3\
\u30ED\u30FC\u30C9"><i class="fas fa-download"></i></button>`,oe=T==="diff"?"":`<button class="codin\
g-target-btn" data-code="${M}" data-code-key="${D}" data-coding-lang="${escapeHtml(v||"text")}" aria\
-pressed="false" title="Coding Mode\u306E\u7DE8\u96C6\u5BFE\u8C61\u306B\u6307\u5B9A" aria-label="\u7DE8\u96C6\u5BFE\u8C61\u306B\u6307\u5B9A"><i class="fas fa-quote-right"></i>\
</button>`,pe=(v||"TEXT")+($?' <span class="suspicious-badge" title="polyfill.io \u306A\u3069\u306E\u5371\u967A\u30B9\u30AF\u30EA\u30D7\u30C8URL\u3092\u691C\u51FA\u3057\u307E\u3057\
\u305F">\u26A0</span>':""),ie=getRenderableSvgCode(T,_);return`${ie?buildSvgCodeRenderHtml(ie,D):""}\
<div class="code-wrapper collapsed" data-collapsed="true" data-code-key="${D}"><div class="code-head\
er"><span class="code-lang">${pe}</span><div class="code-actions"><button class="code-toggle" aria-e\
xpanded="false" title="\u5C55\u958B" aria-label="\u5C55\u958B"><i class="fas fa-chevron-down"></i></button>${oe}${G}${ne}\
<button class="copy-btn" data-code="${M}" title="\u30B3\u30D4\u30FC" aria-label="\u30B3\u30D4\u30FC"><i class="fas fa-copy"></i></\
button></div></div><div class="code-body"><pre><code class="hljs language-${v}">${A}</code></pre></d\
iv></div>`},link(u,f,h){return`<a href="${u}" title="${f||""}" target="_blank">${h}</a>`},image(u,f,h){
return buildChatImageHtml(u,{alt:h,title:f})}},breaks:!0,gfm:!0}),threadObserver=new IntersectionObserver(
u=>{u[0].isIntersecting&&hasMoreThreads&&loadThreads(!0)},{root:get("thread-list"),threshold:.1}),threadObserver.
observe(get("scroll-sentinel")),initLowBandwidthMode(),checkVersion(),(ji=get("version-update-dismis\
s"))==null||ji.addEventListener("click",()=>{const u=localStorage.getItem("app_version")||"";u&&localStorage.
setItem("version_notified",u),hideModal("version-update-modal")});const L=get("version-update-clear-\
cache");if(L&&(L.checked=!!(window.CHAT_CONFIG&&window.CHAT_CONFIG.clearCacheOnVersionUpdate),L.addEventListener(
"change",()=>{versionUpdateCachePreferenceSavePromise=saveVersionUpdateCachePreference(L.checked)})),
(Oi=get("version-update-reload"))==null||Oi.addEventListener("click",async()=>{var f;await versionUpdateCachePreferenceSavePromise.
catch(()=>{}),!!((f=get("version-update-clear-cache"))!=null&&f.checked)?await clearSiteCacheAndReload(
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
u)}}else{const u=get("turnstile-container");u&&u.classList.add("hidden")}const O=r(u=>{if(!u)return"\
\u4E0D\u660E";const f=new Date(u);return Number.isNaN(f.getTime())?u:f.toLocaleString()},"formatSess\
ionTime"),R=r(u=>{const f=Array.isArray(u)?u:[],h=get("passkey-list"),v=get("passkey-count");if(v&&(v.
innerText=String(f.length)),!!h){if(!f.length){h.innerHTML='<div class="text-[11px] text-gray-500">\u767B\
\u9332\u6E08\u307F\u306E\u30D1\u30B9\u30AD\u30FC\u306F\u3042\u308A\u307E\u305B\u3093\u3002</div>';return}
h.innerHTML="",f.forEach((_,T)=>{const A=_&&_.id?String(_.id):"",M=document.createElement("div");M.className=
"bg-gray-800/60 border border-gray-700 rounded p-2 flex items-center justify-between gap-2";const $=document.
createElement("div");$.className="min-w-0";const D=document.createElement("div");D.className="text-x\
s text-gray-200 truncate",D.innerText=_&&_.name?String(_.name):`Security Key ${T+1}`;const G=document.
createElement("div");G.className="text-[10px] text-gray-500 mt-1",G.innerText=_&&_.created_at?`\u767B\u9332\u65E5\u6642:\
 ${O(_.created_at)}`:"\u767B\u9332\u65E5\u6642: \u4E0D\u660E",$.appendChild(D),$.appendChild(G),M.appendChild(
$);const ne=document.createElement("button");ne.type="button",ne.className="bg-red-700 hover:bg-red-\
600 text-white px-2 py-1 rounded text-[10px] font-bold btn-hover shrink-0",ne.innerText="\u524A\u9664",
ne.disabled=!A,A&&(ne.onclick=()=>window.removeWebAuthnCredential(A)),M.appendChild(ne),h.appendChild(
M)})}},"renderPasskeyList"),N=r(u=>{const f=get("session-list");if(f){if(!u||!u.length){f.innerHTML=
'<div class="text-xs text-gray-500">\u30A2\u30AF\u30C6\u30A3\u30D6\u306A\u30BB\u30C3\u30B7\u30E7\u30F3\u306F\u3042\u308A\u307E\u305B\u3093\u3002</div>';
return}f.innerHTML=u.map(h=>{const v=h.is_current?'<span class="text-[10px] bg-blue-600 text-white p\
x-1.5 py-0.5 rounded">\u73FE\u5728</span>':"",_=h.is_revoked?'<span class="text-[10px] bg-gray-700 t\
ext-gray-300 px-1.5 py-0.5 rounded">\u5931\u52B9</span>':"",T=!h.is_current&&!h.is_revoked?`<button \
data-session-id="${escapeHtml(h.id)}" class="session-revoke-btn bg-gray-700 hover:bg-gray-600 text-w\
hite px-3 py-1 rounded text-[11px] font-bold btn-hover">\u30ED\u30B0\u30A2\u30A6\u30C8</button>`:"",
A=(h.user_agent||"Unknown").slice(0,120),M=h.ip_address||"Unknown";return`<div class="ui-enter-item \
bg-gray-800/60 border border-gray-700 rounded p-3 flex items-center justify-between gap-3"><div clas\
s="min-w-0"><div class="flex items-center gap-2 mb-1">${v}${_}<div class="text-xs text-gray-200">${escapeHtml(
M)}</div></div><div class="text-[11px] text-gray-400 truncate">${escapeHtml(A)}</div><div class="tex\
t-[10px] text-gray-500 mt-1">\u6700\u7D42\u30A2\u30AF\u30BB\u30B9: ${escapeHtml(O(h.last_seen_at))} \
/ \u4F5C\u6210: ${escapeHtml(O(h.created_at))}</div></div>${T}</div>`}).join(""),f.querySelectorAll(
".session-revoke-btn").forEach(h=>{h.onclick=async()=>{const v=h.getAttribute("data-session-id");if(!v||
!confirm("\u3053\u306E\u30BB\u30C3\u30B7\u30E7\u30F3\u3092\u30ED\u30B0\u30A2\u30A6\u30C8\u3057\u307E\u3059\u304B\uFF1F"))
return;const _=await apiFetch("/api/sessions/revoke",{method:"POST",headers:{"Content-Type":"applica\
tion/json"},body:JSON.stringify({id:v})});let T={};try{T=await _.json()}catch{}if(_.ok){if(T.logged_out){
location.href="/login";return}await K()}else showToast(T&&T.error||"\u30ED\u30B0\u30A2\u30A6\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}})}},"renderSessions"),K=r(async()=>{const u=get("session-list");u&&(u.innerHTML='<div c\
lass="text-xs text-gray-500">\u8AAD\u307F\u8FBC\u307F\u4E2D...</div>');const f=await apiFetch("/api/\
sessions");let h={};try{h=await f.json()}catch{}if(!f.ok){if(h&&h.error==="session_revoked"){location.
href="/login";return}u&&(u.innerHTML='<div class="text-xs text-red-400">\u30BB\u30C3\u30B7\u30E7\u30F3\u306E\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002</div>');
return}const v=(h.sessions||[]).filter(_=>!_.is_revoked);N(v)},"loadSessions"),P=r(()=>{const u=get(
"session-refresh-btn");u&&(u.onclick=()=>K());const f=get("session-revoke-others-btn");f&&(f.onclick=
async()=>{if(!confirm("\u73FE\u5728\u306E\u7AEF\u672B\u4EE5\u5916\u3092\u30ED\u30B0\u30A2\u30A6\u30C8\u3057\u307E\u3059\u304B\uFF1F"))
return;(await apiFetch("/api/sessions/revoke_others",{method:"POST"})).ok?await K():showToast("\u64CD\u4F5C\u306B\u5931\u6557\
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
u.show_header_feedback_button===!0));const f=get("enable-sys-prompt");f&&u&&u.system_prompt&&String(
u.system_prompt).trim()&&(!f.disabled&&!u.default_enable_system_prompt&&!u.use_last_chat_settings&&(f.
checked=!0),E())}).catch(()=>{}),installAdminSidebarDebugObserver(),isAdminSidebarDebugEnabled())try{
nativeConsoleInfo(ADMIN_SIDEBAR_DEBUG_PREFIX,"enabled. Open the browser DevTools Console (F12). Afte\
r reproducing, run copyAdminSidebarDebug() and paste the result.")}catch{}snapshotSidebarHistory("pa\
ge-init"),loadThreads(),loadSkills(),typeof window.loadProjects=="function"&&window.loadProjects(),get(
"send-btn").onclick=()=>{isStopMode?stopGeneration():sendMessage()},get("new-chat-btn").onclick=()=>startNewChat(),
bindUploadButton(),bindThinkingEffortSync(),bindMinimalOptionsEvents();const F=get("vision-model-cha\
nge-btn");F&&(F.onclick=()=>_openVisionModelSelector());const V=get("compression-format-only");V&&(V.
onchange=()=>{const u=V.checked,f=get("compression-max-size"),h=get("compression-max-dim");f&&(f.disabled=
u),h&&(h.disabled=u);const v=get("compression-size-wrap"),_=get("compression-dim-wrap");v&&(v.style.
opacity=u?"0.4":"1"),_&&(_.style.opacity=u?"0.4":"1")});const B=r(()=>{const u=get("enable-temporary\
-chat");!u||u.dataset.bound==="1"||(u.dataset.bound="1",u.checked=!!temporaryChatEnabled,u.onchange=
async()=>{const f=temporaryChatEnabled;await applyTemporaryChatSetting(u.checked)||(setTemporaryChatUiState(
f),ensureTemporaryChatHeartbeat(!1))})},"bindTemporaryChatToggle");B(),document.addEventListener("vi\
sibilitychange",()=>{document.visibilityState==="visible"&&ensureTemporaryChatHeartbeat(!0)}),window.
addEventListener("focus",()=>{ensureTemporaryChatHeartbeat(!0)}),window.addEventListener("beforeunlo\
ad",()=>{stopTemporaryChatHeartbeat(),stopCameraCaptureStream()});const U=get("storage-usage-refresh");
U&&(U.onclick=()=>loadStorageUsage());let te=null;const W=r(()=>{const u=new Uint8Array(16);return window.
crypto.getRandomValues(u),Array.from(u,f=>f.toString(16).padStart(2,"0")).join("")},"createAccountTr\
ansferId"),X=r((u={})=>{const f=get("account-transfer-progress"),h=get("account-transfer-progress-ba\
r"),v=get("account-transfer-progress-percent"),_=get("account-transfer-progress-text"),T=get("accoun\
t-transfer-progress-detail"),A=Math.max(0,Math.min(100,Number(u.progress)||0));if(f&&f.classList.remove(
"hidden"),h&&(h.style.width=`${A}%`),v&&(v.textContent=`${Math.round(A)}%`),_&&(_.textContent=u.message||
"\u51E6\u7406\u72B6\u6CC1\u3092\u78BA\u8A8D\u3057\u3066\u3044\u307E\u3059"),T){const $={queued:"\u9806\u756A\u5F85\u3061",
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
completed:"\u5B8C\u4E86",failed:"\u5931\u6557"};T.textContent=$[u.phase]||"\u51E6\u7406\u72B6\u6CC1\u3092\u78BA\u8A8D\u3057\u3066\u3044\u307E\u3059\u3002"}
const M=get("account-transfer-cancel-btn");M&&M.classList.toggle("hidden",["ready","completed","fail\
ed","cancelled","expired"].includes(u.phase))},"renderAccountTransferProgress"),de=r(u=>{Se&&(Se.disabled=
!!u);const f=get("account-import-btn");f&&(f.disabled=!!u);const h=get("account-transfer-cancel-btn");
h&&(h.disabled=!u)},"setAccountTransferControls"),ue=r((u={})=>{const f=get("account-export-ready"),
h=get("account-export-ready-text"),v=get("account-export-expiry"),_=get("account-export-download-btn"),
T=!!(u.available&&u.download_url);if(f&&f.classList.toggle("hidden",!T),!T){_&&_.removeAttribute("hr\
ef");return}const A=Math.max(0,Number(u.size_bytes)||0),M=A>=1024*1024*1024?`${(A/(1024*1024*1024)).
toFixed(2)} GB`:`${(A/(1024*1024)).toFixed(1)} MB`;if(h){const $=Number(u.unreadable_count)>0?`\uFF08\u8AAD\u53D6\u4E0D\u80FD\
 ${Number(u.unreadable_count)}\u4EF6\u3092\u5FA9\u65E7\u7528\u3068\u3057\u3066\u53CE\u9332\uFF09`:"";
h.textContent=`\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8ZIP\u3092\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9\u3067\u304D\u307E\u3059\uFF1A${M}${$}`}
if(v){const $=u.expires_at?new Date(u.expires_at):null;v.textContent=$&&!Number.isNaN($.getTime())?`\
\u4FDD\u5B58\u671F\u9650\uFF1A${$.toLocaleString()}\uFF08\u671F\u9650\u5F8C\u306B\u81EA\u52D5\u524A\u9664\uFF09`:
"\u5B8C\u6210\u304B\u30891\u6642\u9593\u5F8C\u306B\u81EA\u52D5\u524A\u9664\u3055\u308C\u307E\u3059\u3002"}
_&&(_.href=u.download_url)},"renderAccountExportAvailability"),ee=r(async u=>{for(;te===u&&!u.stopped;){
try{const f=await apiFetch(`/api/account/transfer/${u.id}`,manualSpinnerRequestOptions({cache:"no-st\
ore"})),h=await f.json().catch(()=>({}));if(f.ok&&(h.state!=="pending"&&X(h),["ready","completed","f\
ailed","cancelled","expired"].includes(h.state)))return h}catch{}await new Promise(f=>setTimeout(f,700))}
return null},"pollAccountTransfer"),me=r((u,f,h=!0)=>{f&&(X(f),ue(f),h&&f.state==="ready"?showToast(
f.message||"\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8ZIP\u306E\u6E96\u5099\u304C\u5B8C\u4E86\u3057\u307E\u3057\u305F",
Number(f.unreadable_count)>0?"warning":"success",Number(f.unreadable_count)>0):h&&f.state==="failed"&&
showToast(f.message||"\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0),Te(u))},"handleFinishedAccountExport"),Y=r(async()=>{try{const u=await apiFetch("/api/ac\
count/export/latest",manualSpinnerRequestOptions({cache:"no-store"})),f=await u.json().catch(()=>({}));
if(!u.ok)return;if(ue(f),f.state==="ready"){X(f);return}if(["failed","cancelled","expired"].includes(
f.state)){X(f);return}if(!["queued","running","cancelling"].includes(f.state)||!f.job_id||te&&te.id===
f.job_id||te)return;const h={id:f.job_id,type:"export",stopped:!1,restored:!0};te=h,de(!0),X(f);const v=await ee(
h);v&&me(h,v,!0)}catch{}},"refreshLatestAccountExport"),Te=r(u=>{te===u&&(te=null),u.stopped=!0,de(!1)},
"finishAccountTransfer"),ke=get("account-transfer-cancel-btn");ke&&(ke.onclick=async()=>{const u=te;
if(!(!u||u.stopped)){u.cancelRequested=!0,ke.disabled=!0,X({progress:0,phase:"cancelling",message:"\u30AD\
\u30E3\u30F3\u30BB\u30EB\u3057\u3066\u3044\u307E\u3059"});try{await apiFetch(`/api/account/transfer/${u.
id}/cancel`,manualSpinnerRequestOptions({method:"POST"}))}catch{}u.controller&&u.controller.abort(),
X({progress:0,phase:"cancelled",message:"\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F"}),u.
type==="export"&&ue({available:!1}),Te(u),showToast("\u51E6\u7406\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F",
"info")}});const Se=get("account-export-btn");Se&&(Se.onclick=async()=>{if(te)return;const u={id:W(),
type:"export",stopped:!1};te=u,de(!0),ue({available:!1}),X({progress:0,phase:"queued",message:"\u30A8\u30AF\u30B9\u30DD\u30FC\
\u30C8\u3092\u53D7\u3051\u4ED8\u3051\u3066\u3044\u307E\u3059"});try{const f=await apiFetch("/api/acc\
ount/export",manualSpinnerRequestOptions({method:"POST",headers:{"Content-Type":"application/json"},
body:JSON.stringify({job_id:u.id}),keepalive:!0})),h=await f.json().catch(()=>({}));if(f.status===409&&
h.error==="export_in_progress"&&h.job_id)u.id=h.job_id;else if(!f.ok)throw new Error(h.error==="rate\
_limit"?"\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8\u56DE\u6570\u306E\u4E0A\u9650\u306B\u9054\u3057\u307E\u3057\u305F":
h.error||"\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8\u3092\u958B\u59CB\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F");
X({progress:0,phase:"queued",message:"\u30D0\u30C3\u30AF\u30B0\u30E9\u30A6\u30F3\u30C9\u3067\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8\u3057\u3066\u3044\u307E\u3059"});
const v=await ee(u);!u.cancelRequested&&v&&me(u,v,!0)}catch(f){const h=f&&f.message?f.message:"\u30A8\u30AF\u30B9\u30DD\u30FC\
\u30C8\u3092\u958B\u59CB\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F";X({progress:0,phase:"faile\
d",message:h}),showToast(h,"error",!0),Te(u)}});const Oe=get("account-export-download-btn");Oe&&Oe.addEventListener(
"click",async u=>{const f=Oe.getAttribute("href");if(!(!f||f==="#")){u.preventDefault();try{const h=await apiFetch(
"/api/account/export/latest",manualSpinnerRequestOptions({cache:"no-store"})),v=await h.json().catch(
()=>({}));h.ok&&v.available&&v.download_url?(Oe.href=v.download_url,window.location.assign(v.download_url)):
(ue(v),X(v),showToast("\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8ZIP\u3092\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9\u3067\u304D\u307E\u305B\u3093\u3002\u6700\u65B0\u306E\u72B6\u614B\u3092\u78BA\u8A8D\u3057\u3066\u304F\u3060\u3055\u3044\u3002",
"warning",!0),Y())}catch{window.location.assign(f)}}}),de(!1),Y();const Ce=get("import-files-grid"),
dt=get("import-files-info"),be=get("import-files-summary"),we=r(u=>{const f=Math.max(0,Number(u)||0);
return f>=1024*1024*1024?`${(f/(1024*1024*1024)).toFixed(2)} GB`:f>=1024*1024?`${(f/(1024*1024)).toFixed(
1)} MB`:f>=1024?`${Math.round(f/1024)} KB`:`${f} B`},"importFormatBytes");let fe=null;const ae=r(()=>{
if(!fe)return;const u=fe.files,f=fe.selection;let h=0;u.forEach(T=>{f.has(T.archive_path)&&(h+=Number(
T.size_bytes)||0)});const v=Number(fe.available_bytes)||0,_=h>v;be&&(be.textContent=`\u9078\u629E\u4E2D: ${we(
h)} / \u5229\u7528\u53EF\u80FD: ${we(v)}${_?" \uFF08\u5BB9\u91CF\u8D85\u904E\uFF09":""}`,be.classList.
toggle("text-red-300",_)),dt&&(dt.textContent=`${u.length} files`)},"updateImportFileSelectionUi"),Ye=r(
()=>{if(!Ce||!fe)return;Ce.innerHTML="";const u=fe.files;if(!u.length){Ce.innerHTML='<div class="tex\
t-xs text-gray-500">\u30A4\u30F3\u30DD\u30FC\u30C8\u53EF\u80FD\u306A\u30D5\u30A1\u30A4\u30EB\u304C\u3042\u308A\u307E\u305B\u3093\u3002</div>',
ae();return}u.forEach(f=>{const h=document.createElement("label"),v=fe.selection.has(f.archive_path);
h.className=`relative bg-gray-800 border rounded flex items-center gap-2 p-2 cursor-pointer transiti\
on hover:border-blue-500 ${v?"border-blue-500":"border-gray-600"}`,h.innerHTML=`<input type="checkbo\
x" class="import-file-check accent-blue-500 w-4 h-4 shrink-0"${v?" checked":""}><div class="min-w-0 \
flex-1"><div class="text-xs text-gray-200 truncate" title="${escapeHtml(f.display_name)}">${escapeHtml(
f.display_name)}</div><div class="text-[10px] text-gray-500">${we(f.size_bytes)}</div></div>`;const _=h.
querySelector(".import-file-check");_.addEventListener("change",()=>{_.checked?fe.selection.add(f.archive_path):
fe.selection.delete(f.archive_path),h.classList.toggle("border-blue-500",_.checked),h.classList.toggle(
"border-gray-600",!_.checked),ae()}),Ce.appendChild(h)}),ae()},"renderImportFileItems"),nt=r(u=>new Promise(
f=>{if(fe={files:u.files||[],selection:new Set((u.files||[]).map(h=>h.archive_path)),available_bytes:u.
available_bytes,resolve:f},Ye(),!get("import-files-modal")){f(null);return}showModal("import-files-m\
odal")}),"showImportFileSelection"),wt=r(u=>{if(hideModal("import-files-modal"),fe){const f=fe.resolve;
fe=null,f(u)}},"closeImportFileSelection"),Mt=get("import-files-close");Mt&&(Mt.onclick=()=>wt(null));
const He=get("import-files-cancel");He&&(He.onclick=()=>wt(null));const ot=get("import-files-confirm");
ot&&(ot.onclick=()=>{if(!fe)return;const u=Array.from(fe.selection);wt(u.length?u.join(","):"__none_\
_")});const Ke=get("import-files-select-all");Ke&&(Ke.onclick=()=>{fe&&(fe.files.forEach(u=>fe.selection.
add(u.archive_path)),Ye())});const At=get("import-files-none");At&&(At.onclick=()=>{fe&&(fe.selection.
clear(),Ye())});const Bt={system_prompt:"\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8",system_prompt_enabled:"\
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
Et=r(u=>{if(u===!0)return"ON";if(u===!1)return"OFF";if(u==null||u==="")return"\u672A\u8A2D\u5B9A";const f=String(
u);return f.length>60?f.slice(0,60)+"\u2026":f},"formatAccountSettingValue");let qe=null;const pt=r(
u=>{if(qe){const f=qe;qe=null,hideModal("settings-confirmation-modal"),f(u)}},"resolveSettingsImport\
Confirmation"),Ve=r(u=>new Promise(f=>{if(!get("settings-confirmation-modal")){f(!0);return}qe=f;const v=Array.
isArray(u&&u.settings_changes)?u.settings_changes:[],_=get("settings-confirmation-list");_&&(v.length?
_.innerHTML=v.map(A=>{const M=Bt[A.field]||A.field,$=Et(A.current),D=Et(A.incoming);return`<div clas\
s="rounded border border-gray-700 bg-gray-800/60 p-2">
                                <div class="text-xs font-bold text-gray-100">${escapeHtml(M)}</div>
                                <div class="text-[11px] text-gray-400 mt-1">\u73FE\u5728: ${escapeHtml(
$)}</div>
                                <div class="text-[11px] text-emerald-300">\u2192 ${escapeHtml(D)}</d\
iv>
                            </div>`}).join(""):_.innerHTML='<div class="text-xs text-gray-400">\u5909\u66F4\u3055\u308C\u308B\
\u8A2D\u5B9A\u306F\u3042\u308A\u307E\u305B\u3093\u3067\u3057\u305F\u3002</div>');const T=get("settin\
gs-confirmation-count");T&&(T.textContent=`${v.length}\u4EF6\u306E\u8A2D\u5B9A\u304C\u5909\u66F4\u3055\u308C\u307E\u3059`),
showModal("settings-confirmation-modal")}),"showSettingsImportConfirmation"),xt=get("settings-confir\
mation-modal");xt&&xt.addEventListener("click",u=>{u.target===xt&&pt(!1)});const st=get("settings-co\
nfirmation-close");st&&(st.onclick=()=>pt(!1));const mt=get("settings-confirmation-cancel");mt&&(mt.
onclick=()=>pt(!1));const Vt=get("settings-confirmation-confirm");Vt&&(Vt.onclick=()=>pt(!0));const Ft=get(
"account-import-btn"),$t=get("account-import-inplace"),zt=get("account-import-inplace-warning");if($t&&
zt){const u=r(()=>zt.classList.toggle("hidden",!$t.checked),"syncInplaceWarn");$t.addEventListener("\
change",u),u()}Ft&&(Ft.onclick=async()=>{const u=get("account-import-file"),f=u&&u.files?u.files[0]:
null,h=get("account-import-categories"),v=h?Array.from(h.querySelectorAll('input[type="checkbox"]:ch\
ecked')).map(pe=>pe.value):[],_=get("account-import-inplace"),T=!!(_&&_.checked),A=get("account-impo\
rt-settings-bypass"),M=!!(A&&A.checked);let $=!1;if(!f){showToast("\u30A4\u30F3\u30DD\u30FC\u30C8\u3059\u308BZIP\u30D5\u30A1\u30A4\u30EB\u3092\u9078\u629E\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}if(!v.length){showToast("\u30A4\u30F3\u30DD\u30FC\u30C8\u3059\u308B\u30C7\u30FC\u30BF\u30921\u3064\u4EE5\u4E0A\u9078\u629E\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}const D=h?Array.from(h.querySelectorAll('input[type="checkbox"]:checked')).map(pe=>(pe.
closest("label")&&pe.closest("label").textContent||pe.value).trim()):v;if(!confirm(`\u6B21\u306E\u30C7\u30FC\u30BF\u3092\u30A4\u30F3\u30DD\u30FC\u30C8\u3057\u307E\u3059\u3002\u65E2\
\u5B58\u30C7\u30FC\u30BF\u306F\u524A\u9664\u3055\u308C\u307E\u305B\u3093\u3002\u3059\u3067\u306B\u540C\u3058\u5185\u5BB9\u306E\u30C7\u30FC\u30BF\u304C\u3042\u308B\u5834\u5408\u306F\u30B9\u30AD\u30C3\u30D7\u3055\u308C\u307E\u3059\u3002

${D.join("\u3001")}${T?`
\u203B\u300C\u5143\u306E\u5834\u6240\u3078\u5FA9\u5143\u300D: \u3053\u306E\u30A2\u30AB\u30A6\u30F3\u30C8\u306E\u540C\u540D\u30D5\u30A1\u30A4\u30EB\u3092\u4E0A\u66F8\u304D\u3057\u307E\u3059`:
""}

\u7D9A\u884C\u3057\u307E\u3059\u304B\uFF1F`))return;const G={id:W(),type:"import",stopped:!1,controller:new AbortController};
te=G,de(!0),X({progress:0,phase:"uploading",message:"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u3092\u6E96\u5099\u3057\u3066\u3044\u307E\u3059"});
const ne=get("account-import-result");let oe=Promise.resolve(null);try{const ie=Math.max(1,Math.ceil(
f.size/10485760)),he=await apiFetch("/api/account/import/upload/start",manualSpinnerRequestOptions({
method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({size:f.size}),signal:G.
controller.signal})),se=await he.json().catch(()=>({}));if(!he.ok)throw new Error(se.error||"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u3092\
\u958B\u59CB\u3067\u304D\u307E\u305B\u3093");G.uploadId=se.upload_id;const Le=se.chunk_size||10485760;
let le=0,ge=0;const _e=r(async()=>{for(;;){const Ie=ge++;if(Ie>=ie)return;const Me=f.slice(Ie*Le,Math.
min(f.size,(Ie+1)*Le)),Qe=new FormData;Qe.append("chunk",Me,f.name),Qe.append("index",String(Ie));const bt=await apiFetch(
`/api/account/import/upload/${encodeURIComponent(G.uploadId)}/chunk`,manualSpinnerRequestOptions({method:"\
POST",body:Qe,signal:G.controller.signal})),St=await bt.json().catch(()=>({}));if(!bt.ok)throw new Error(
St.error||"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u306B\u5931\u6557\u3057\u307E\u3057\u305F");le++,X({
progress:Math.min(35,Math.round(le/ie*35)),phase:"uploading",message:`ZIP\u3092\u4E26\u5217\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u3057\u3066\u3044\u307E\u3059\uFF08${le}\
/${ie}\uFF09`}),window.ConnectionMonitor&&window.ConnectionMonitor.reportActivity()}},"uploadWorker");
let ce=!1;window.ConnectionMonitor&&(window.ConnectionMonitor.operationStarted(),ce=!0);try{await Promise.
all([_e(),_e(),_e()]);const Ie=await apiFetch(`/api/account/import/upload/${encodeURIComponent(G.uploadId)}\
/complete`,manualSpinnerRequestOptions({method:"POST",signal:G.controller.signal})),Me=await Ie.json().
catch(()=>({}));if(!Ie.ok)throw new Error(Me.error||"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u3092\u5B8C\u4E86\u3067\u304D\u307E\u305B\u3093");
X({progress:35,phase:"validating",message:"ZIP\u3092\u691C\u8A3C\u3057\u3066\u3044\u307E\u3059"})}finally{
ce&&window.ConnectionMonitor&&window.ConnectionMonitor.operationEnded()}let xe="",Fe=!1,De=0;const _t=r(
async()=>{let Ie=!1;const Me=r(()=>{Ie||(Ie=!0,setTimeout(()=>{location.reload()},1100))},"scheduleR\
eload");try{const Qe=await apiFetch(CHAT_CONFIG.urls.handleSettingsQuery,{cache:"no-store"}),bt=await Qe.
json().catch(()=>null);if(!Qe.ok||!bt){Me();return}cacheUserSettings(bt);const St=get("settings-moda\
l");if(St&&St.classList.contains("modal-open"))try{Ne(bt)}catch{}bt.theme_color&&applyThemeColor(bt.
theme_color,!0),Object.prototype.hasOwnProperty.call(bt,"minimal_prompt_mode")&&bt.minimal_prompt_mode?
setMinimalPromptMode(!0):Object.prototype.hasOwnProperty.call(bt,"compact_prompt_mode")&&setCompactPromptMode(
!!bt.compact_prompt_mode)}catch{}Me()},"refreshSettingsFormAfterImport"),ut=r(Ie=>{const Me=Ie&&Ie.message||
"\u30A4\u30F3\u30DD\u30FC\u30C8\u304C\u5B8C\u4E86\u3057\u307E\u3057\u305F";ne&&(ne.textContent=`\u5B8C\u4E86: ${Me}`,
ne.classList.remove("hidden","text-red-300"),ne.classList.add("text-emerald-300")),X({progress:100,phase:"\
completed",message:Me}),showToast("\u9078\u629E\u3057\u305F\u30A2\u30AB\u30A6\u30F3\u30C8\u30C7\u30FC\u30BF\u3092\u30A4\u30F3\u30DD\u30FC\u30C8\u3057\u307E\u3057\u305F",
"success"),v.includes("chats")&&loadThreads(),v.includes("skills")&&loadSkills(),v.includes("project\
s")&&typeof window.loadProjects=="function"&&window.loadProjects(),v.includes("files")&&loadStorageUsage(),
(v.includes("settings")||v.includes("api_credentials"))&&_t()},"finishImportSuccess"),It=r(async()=>{
try{const Me=await(await apiFetch(`/api/account/transfer/${G.id}`,manualSpinnerRequestOptions({cache:"\
no-store"}))).json().catch(()=>null);return Me&&Me.state?Me:null}catch{return null}},"fetchImportSta\
tus"),Zt=r(async()=>{const Ie=await It();if(!Ie)return{status:"unknown"};if(Ie.state==="completed")return ut(
Ie),{status:"done"};if(["failed","cancelled","expired"].includes(Ie.state))throw new Error(Ie.message||
"\u30A4\u30F3\u30DD\u30FC\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F");if(Ie.state==="needs_sel\
ection"&&Array.isArray(Ie.files)){const Me=await nt({files:Ie.files,available_bytes:Ie.available_bytes});
return Me===null?(X({progress:0,phase:"cancelled",message:"\u30D5\u30A1\u30A4\u30EB\u9078\u629E\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F"}),
G.uploadId&&apiFetch(`/api/account/import/upload/${encodeURIComponent(G.uploadId)}`,manualSpinnerRequestOptions(
{method:"DELETE"})).catch(()=>null),{status:"cancelled"}):(xe=Me,{status:"reselect"})}if(Ie.state===
"needs_settings_confirmation"&&Array.isArray(Ie.settings_changes))return await Ve({settings_changes:Ie.
settings_changes})?($=!0,{status:"reselect"}):(X({progress:0,phase:"cancelled",message:"\u8A2D\u5B9A\u306E\u30A4\u30F3\u30DD\u30FC\u30C8\u3092\u30AD\u30E3\u30F3\
\u30BB\u30EB\u3057\u307E\u3057\u305F"}),G.uploadId&&apiFetch(`/api/account/import/upload/${encodeURIComponent(
G.uploadId)}`,manualSpinnerRequestOptions({method:"DELETE"})).catch(()=>null),{status:"cancelled"});
if(Ie.state==="running"){const Me=await Promise.race([oe.catch(()=>null),new Promise(Qe=>setTimeout(
()=>Qe(null),6e4))]);if(Me&&Me.state==="completed")return ut(Me),{status:"done"};throw Me&&["failed",
"cancelled","expired"].includes(Me.state)?new Error(Me.message||"\u30A4\u30F3\u30DD\u30FC\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F"):
new Error("\u30A4\u30F3\u30DD\u30FC\u30C8\u51E6\u7406\u304C\u30B5\u30FC\u30D0\u30FC\u5074\u3067\u7D99\u7D9A\u4E2D\u3067\u3059\u3002\u3057\u3070\u3089\u304F\u3057\u3066\u304B\u3089\u30DA\u30FC\u30B8\u3092\u518D\u8AAD\u307F\u8FBC\u307F\u3057\u3066\u78BA\u8A8D\u3057\u3066\u304F\u3060\u3055\u3044")}
return{status:"unknown"}},"settleUnreadableImport");for(;!Fe;){G.stopped=!0,await oe.catch(()=>null),
G.stopped=!1,oe=ee(G);let Ie;try{Ie=await apiFetch("/api/account/import",manualSpinnerRequestOptions(
{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({upload_id:G.uploadId,
categories:v.join(","),job_id:G.id,selected_files:xe,restore_inplace:T,confirm_settings:$||M}),signal:G.
controller.signal}))}catch(Ge){if(G.cancelRequested||Ge&&Ge.name==="AbortError")throw Ge;const Ze=await Zt();
if(Ze.status==="done"){Fe=!0;break}if(Ze.status==="cancelled")return;if(Ze.status==="reselect")continue;
if(De<2){De++;continue}throw new Error("\u30A4\u30F3\u30DD\u30FC\u30C8\u5FDC\u7B54\u3092\u53D6\u5F97\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\u3002\u901A\u4FE1\u74B0\u5883\u3092\u3054\u78BA\u8A8D\u306E\u3046\u3048\u3001\u3082\u3046\u4E00\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044")}
let Me=null;try{Me=await Ie.json()}catch{Me=null}if(Me===null){const Ge=await Zt();if(Ge.status==="d\
one"){Fe=!0;break}if(Ge.status==="cancelled")return;if(Ge.status==="reselect")continue;if(Ie.ok)throw new Error(
"\u30A4\u30F3\u30DD\u30FC\u30C8\u7D50\u679C\u3092\u78BA\u8A8D\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\u3002\u30DA\u30FC\u30B8\u3092\u518D\u8AAD\u307F\u8FBC\u307F\u3057\u3066\u78BA\u8A8D\u3057\u3066\u304F\u3060\u3055\u3044");
if(De<2){De++;continue}throw new Error("\u30A4\u30F3\u30DD\u30FC\u30C8\u5FDC\u7B54\u3092\u53D6\u5F97\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\u3002\u901A\u4FE1\u74B0\u5883\u3092\u3054\u78BA\u8A8D\u306E\u3046\u3048\u3001\u3082\u3046\u4E00\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044")}
if(!Ie.ok&&Me.error==="storage_limit_files"&&Me.files){const Ge=await nt(Me);if(Ge===null){X({progress:0,
phase:"cancelled",message:"\u30D5\u30A1\u30A4\u30EB\u9078\u629E\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F"}),
G.uploadId&&apiFetch(`/api/account/import/upload/${encodeURIComponent(G.uploadId)}`,manualSpinnerRequestOptions(
{method:"DELETE"})).catch(()=>null);return}xe=Ge;continue}if(Me&&Me.status==="settings_confirmation"&&
Array.isArray(Me.settings_changes)){if(!await Ve(Me)){X({progress:0,phase:"cancelled",message:"\u8A2D\u5B9A\u306E\u30A4\u30F3\
\u30DD\u30FC\u30C8\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F"}),G.uploadId&&apiFetch(
`/api/account/import/upload/${encodeURIComponent(G.uploadId)}`,manualSpinnerRequestOptions({method:"\
DELETE"})).catch(()=>null);return}$=!0;continue}if(!Ie.ok)throw new Error(Me.error||"\u30A4\u30F3\u30DD\u30FC\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
const Qe=Me.imported||{},bt=[`\u8A2D\u5B9A ${Qe.settings||0}\u4EF6`,`API\u8A8D\u8A3C ${Qe.api_credentials||
0}\u4EF6`,`\u30C1\u30E3\u30C3\u30C8 ${Qe.chats||0}\u4EF6`,`Skill ${Qe.skills||0}\u4EF6`,`\u30D5\u30A1\u30A4\u30EB ${Qe.
files||0}\u4EF6`,`\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF ${Qe.feedback||0}\u4EF6`,`\u8A3A\u65AD\u30C7\u30FC\u30BF ${Qe.
diagnostics||0}\u4EF6`].join(" / "),St=Me.duplicates||{},en={chats:"\u30C1\u30E3\u30C3\u30C8",skills:"\
Skill",files:"\u30D5\u30A1\u30A4\u30EB",feedback:"\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF",diagnostics:"\
\u8A3A\u65AD\u30C7\u30FC\u30BF"},$e=[];for(const Ge of Object.keys(en)){const Ze=Number(St[Ge])||0;Ze>
0&&$e.push(`${en[Ge]} ${Ze}\u4EF6`)}const Je=$e.length?`\uFF08\u91CD\u8907\u3092\u30B9\u30AD\u30C3\u30D7: ${$e.
join("\u3001")}\uFF09`:"";ne&&(ne.textContent=`\u5B8C\u4E86: ${bt}${Je}`,ne.classList.remove("hidden",
"text-red-300"),ne.classList.add("text-emerald-300")),X({progress:100,phase:"completed",message:"\u30A4\u30F3\u30DD\
\u30FC\u30C8\u304C\u5B8C\u4E86\u3057\u307E\u3057\u305F"}),showToast("\u9078\u629E\u3057\u305F\u30A2\u30AB\u30A6\u30F3\u30C8\u30C7\u30FC\u30BF\u3092\u30A4\u30F3\u30DD\u30FC\u30C8\u3057\u307E\u3057\u305F",
"success"),v.includes("chats")&&loadThreads(),v.includes("skills")&&loadSkills(),v.includes("project\
s")&&typeof window.loadProjects=="function"&&window.loadProjects(),v.includes("files")&&loadStorageUsage(),
(v.includes("settings")||v.includes("api_credentials"))&&_t(),Fe=!0}}catch(pe){if(G.uploadId&&apiFetch(
`/api/account/import/upload/${encodeURIComponent(G.uploadId)}`,manualSpinnerRequestOptions({method:"\
DELETE"})).catch(()=>null),G.cancelRequested||pe&&pe.name==="AbortError")return;const ie=pe&&pe.message?
pe.message:"",he=ie==="storage_limit_exceeded"?"\u30B9\u30C8\u30EC\u30FC\u30B8\u4E0A\u9650\u3092\u8D85\u3048\u308B\u305F\u3081\u30A4\u30F3\u30DD\u30FC\u30C8\u3067\u304D\u307E\u305B\u3093":
ie||"\u30A4\u30F3\u30DD\u30FC\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F";X({progress:0,phase:"\
failed",message:he}),ne&&(ne.textContent=he,ne.classList.remove("hidden","text-emerald-300"),ne.classList.
add("text-red-300")),showToast(he,"error",!0)}finally{G.stopped=!0,await oe.catch(()=>null),Te(G)}});
const Ot=get("account-dedupe-btn"),Nt=get("account-dedupe-result"),Dt=r((u,f=!1)=>{Nt&&(Nt.textContent=
u,Nt.classList.remove("hidden"),Nt.classList.toggle("text-red-300",!!f),Nt.classList.toggle("text-em\
erald-300",!f))},"showDedupeResult");Ot&&(Ot.onclick=async()=>{const u=r(async()=>{const f=await apiFetch(
"/api/account/dedupe/preview",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(
{})}),h=await f.json().catch(()=>null);if(!f.ok||!h)throw new Error(h&&h.error||"\u91CD\u8907\u30C7\u30FC\u30BF\u3092\u78BA\u8A8D\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F");
if(!h.has_duplicates){Dt("\u91CD\u8907\u30C7\u30FC\u30BF\u306F\u898B\u3064\u304B\u308A\u307E\u305B\u3093\u3067\u3057\u305F");
return}const v=[],_={chats:"\u30C1\u30E3\u30C3\u30C8",skills:"Skill",files:"\u30D5\u30A1\u30A4\u30EB",
feedback:"\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF",diagnostics:"\u8A3A\u65AD\u30C7\u30FC\u30BF"};
for(const G of["chats","skills","files","feedback","diagnostics"]){const ne=Number(h.duplicates&&h.duplicates[G])||
0;ne>0&&v.push(`${_[G]} ${ne}\u4EF6`)}const T=Number(h.kept_referenced_files)>0?`
\u203B\u30C1\u30E3\u30C3\u30C8\u304B\u3089\u53C2\u7167\u3055\u308C\u3066\u3044\u308B\u305F\u3081\u3001\u30D5\u30A1\u30A4\u30EB ${h.
kept_referenced_files}\u4EF6\u306F\u524A\u9664\u305B\u305A\u6B8B\u3057\u307E\u3059\u3002`:"";if(!confirm(
`\u91CD\u8907\u30C7\u30FC\u30BF\u304C ${h.total}\u4EF6 \u898B\u3064\u304B\u308A\u307E\u3057\u305F\u3002

${v.join("\u3001")}${T}

\u540C\u3058\u5185\u5BB9\u306E\u30C7\u30FC\u30BF\u306F\u6700\u3082\u53E4\u30441\u4EF6\u3092\u6B8B\u3057\u3066\u524A\u9664\u3057\u307E\u3059\u3002\u7D9A\u884C\u3057\u307E\u3059\u304B\uFF1F`))
return;const A=await apiFetch("/api/account/dedupe/execute",{method:"POST",headers:{"Content-Type":"\
application/json"},body:JSON.stringify({})}),M=await A.json().catch(()=>null);if(!A.ok||!M)throw new Error(
M&&M.error||"\u91CD\u8907\u30C7\u30FC\u30BF\u306E\u4FEE\u5FA9\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
const $=[];for(const G of["chats","skills","files","feedback","diagnostics"]){const ne=Number(M.removed&&
M.removed[G])||0;ne>0&&$.push(`${_[G]} ${ne}\u4EF6`)}const D=Number(M.kept_referenced_files)>0?`\uFF08\u53C2\u7167\u306E\
\u305F\u3081\u6B8B\u3057\u305F\u30D5\u30A1\u30A4\u30EB ${M.kept_referenced_files}\u4EF6\uFF09`:"";Dt(
`\u91CD\u8907\u30C7\u30FC\u30BF\u3092\u4FEE\u5FA9\u3057\u307E\u3057\u305F: ${$.join("\u3001")||"0\u4EF6"}${D}`),
loadThreads(),loadSkills(),loadStorageUsage()},"run");if(!Ot.disabled){Ot.disabled=!0,Dt("\u91CD\u8907\u30C7\u30FC\u30BF\u3092\u78BA\u8A8D\u3057\u3066\
\u3044\u307E\u3059...");try{await u()}catch(f){Dt(f&&f.message||"\u91CD\u8907\u30C7\u30FC\u30BF\u306E\u4FEE\u5FA9\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
!0)}finally{Ot.disabled=!1}}});const Wt=get("site-cache-usage-refresh");Wt&&(Wt.onclick=()=>loadSiteCacheUsage());
const qt=get("clear-site-cache-btn");qt&&(qt.onclick=async()=>{confirm(`\u30B5\u30A4\u30C8\u30AD\u30E3\u30C3\u30B7\u30E5\u3092\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F
Cookie \u306F\u524A\u9664\u3055\u308C\u307E\u305B\u3093\u3002`)&&await clearSiteCacheAndReload(qt)});
const Z=get("enc-scan-result"),ye=r(async(u=null)=>{Z&&(Z.textContent="\u30B9\u30AD\u30E3\u30F3\u4E2D...");
let f="/api/encryption_scan";u&&(f+=`?thread_id=${encodeURIComponent(u)}`);try{const h=await apiFetch(
f,{cache:"no-store"}),v=await h.json();if(!h.ok){Z&&(Z.textContent=v.error||"\u5931\u6557\u3057\u307E\u3057\u305F");
return}const _=v.total||0,T=v.encrypted||0,A=v.unencrypted||0;let M=`Total: ${_} / Encrypted: ${T} /\
 Plain: ${A}`;if(v.samples&&v.samples.length){const $=v.samples.slice(0,8).map(D=>{const G=D.timestamp?
new Date(D.timestamp).toLocaleString():"";return`#${D.id} (${D.role||""}) ${G}`}).join(" / ");M+=`<d\
iv class="text-[10px] text-gray-400 mt-1">\u4F8B: ${$}</div>`}Z&&(Z.innerHTML=M)}catch{Z&&(Z.textContent=
"\u5931\u6557\u3057\u307E\u3057\u305F")}},"runEncScan"),Be=get("enc-scan-all");Be&&(Be.onclick=()=>ye(
null));const Ue=get("enc-scan-thread");Ue&&(Ue.onclick=()=>currentThreadId?ye(currentThreadId):showToast(
"\u30B9\u30EC\u30C3\u30C9\u304C\u3042\u308A\u307E\u305B\u3093","error",!0));const tt=get("admin-enc-\
list");let ft=null,gt=!1;const rt=r(u=>!u||!u.length?null:u.some(f=>!!f.is_encrypted),"computeThread\
EncryptedFromMessages"),Ee=r(()=>{ft=rt(allMessages)},"refreshCurrentThreadEncStateFromMessages"),Pe=r(
async(u,f,{confirmPrompt:h=!0,reloadCurrent:v=!0}={})=>{if(!u)return showToast("\u30C1\u30E3\u30C3\u30C8\u304C\u3042\u308A\u307E\u305B\u3093",
"error",!0),!1;const _=f?"\u518D\u6697\u53F7\u5316":"\u5FA9\u53F7\u5316";if(h&&!confirm(`\u3053\u306E\u30C1\u30E3\u30C3\u30C8\u3092${_}\
\u3057\u307E\u3059\u304B\uFF1F`))return!1;gt=!0;try{const T=await apiFetch(`/api/admin/threads/${encodeURIComponent(
u)}/encryption`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({enable:f})}),
A=await T.json().catch(()=>({}));return T.ok?(showToast(`${_}\u3057\u307E\u3057\u305F\uFF08${A.changed||
0}\u4EF6\u3092\u5909\u63DB\uFF09`,"success"),ft=!!f,v&&currentThreadId&&String(currentThreadId)===String(
u)&&await loadMessages(currentThreadId,{preserveDraft:!0,silent:!0,skipHistory:!0}),tt&&await at(),!0):
(showToast(A.error||`${_}\u306B\u5931\u6557\u3057\u307E\u3057\u305F`,"error",!0),!1)}catch{return showToast(
`${_}\u306B\u5931\u6557\u3057\u307E\u3057\u305F`,"error",!0),!1}finally{gt=!1}},"setAdminThreadEncry\
ption"),ze=r(u=>{if(!tt)return;const f=u.threads||[];if(!f.length){tt.innerHTML='<div class="text-[1\
1px] text-gray-400">\u30C1\u30E3\u30C3\u30C8\u304C\u3042\u308A\u307E\u305B\u3093\u3002</div>';return}
tt.innerHTML=f.map(h=>{const v=h.encrypted_count>0?"enc":"plain",_=v==="enc"?"\u5FA9\u53F7\u5316":"\u518D\
\u6697\u53F7\u5316",T=v==="enc"?"bg-amber-600 hover:bg-amber-500":"bg-cyan-700 hover:bg-cyan-600",A=h.
updated_at?new Date(h.updated_at).toLocaleString():"",M=escapeHtml(String(h.thread_id)),$=currentThreadId&&
String(currentThreadId)===String(h.thread_id);return`<div class="flex items-center gap-2 bg-gray-800\
/60 border border-gray-700 rounded p-2">
                        <div class="flex-1 min-w-0">
                            <div class="font-bold text-gray-200 truncate" title="${escapeHtml(h.title||
"")}">${escapeHtml(h.title||"(\u7121\u984C)")}${$?' <span class="text-[10px] text-cyan-300 font-norm\
al">\uFF08\u8868\u793A\u4E2D\uFF09</span>':""}</div>
                            <div class="text-[10px] text-gray-500">${A} / \u30E1\u30C3\u30BB\u30FC\u30B8: ${h.
message_count} / \u6697\u53F7\u5316: ${h.encrypted_count}</div>
                        </div>
                        <button type="button" class="admin-enc-open bg-gray-700 hover:bg-gray-600 te\
xt-white px-2 py-1 rounded shrink-0" data-id="${M}" title="\u3053\u306E\u30C1\u30E3\u30C3\u30C8\u3092\u958B\u304F"><i class="fas fa-external-link\
-alt mr-1"></i>\u958B\u304F</button>
                        <button type="button" class="admin-enc-toggle ${T} text-white px-2 py-1 roun\
ded shrink-0" data-id="${M}" data-enable="${v==="enc"?"0":"1"}" data-progress-expected-slow="true">${_}\
</button>
                    </div>`}).join("")},"renderAdminEncThreads"),at=r(async()=>{if(tt){tt.innerHTML=
'<div class="text-[11px] text-gray-400"><i class="fas fa-spinner fa-spin mr-1"></i>\u8AAD\u307F\u8FBC\u307F\u4E2D...</div>';
try{const u=await apiFetch("/api/admin/threads",{cache:"no-store"}),f=await u.json().catch(()=>({}));
if(!u.ok){tt.innerHTML=`<div class="text-[11px] text-red-400">${escapeHtml(f.error||"\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F")}\
</div>`;return}if(ze(f),currentThreadId&&Array.isArray(f.threads)){const h=f.threads.find(v=>String(
v.thread_id)===String(currentThreadId));h&&(ft=!!h.encrypted)}}catch{tt.innerHTML='<div class="text-\
[11px] text-red-400">\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F</div>'}}},"l\
oadAdminEncThreads");get("admin-enc-load")&&(get("admin-enc-load").onclick=()=>at()),window.__loadAdminEncThreads=
at,window.__refreshAdminThreadEncState=Ee,window.__setAdminThreadEncryption=Pe;const Ct=get("encrypt\
ion-status-admin-toggle");Ct&&Ct.addEventListener("click",u=>{u.preventDefault(),typeof toggleThreadEncryptionFromModal==
"function"&&toggleThreadEncryptionFromModal()}),tt&&(tt.onclick=async u=>{const f=u.target.closest("\
.admin-enc-open");if(f){u.preventDefault();const M=f.getAttribute("data-id");if(!M)return;typeof lt==
"function"?lt():typeof hideModal=="function"&&hideModal("settings-modal");try{await loadMessages(M)}catch{
showToast("\u30C1\u30E3\u30C3\u30C8\u3092\u958B\u3051\u307E\u305B\u3093\u3067\u3057\u305F","error",!0)}
return}const h=u.target.closest(".admin-enc-toggle");if(!h||gt)return;const v=h.getAttribute("data-i\
d"),_=h.getAttribute("data-enable")==="1";if(!confirm(`\u3053\u306E\u30C1\u30E3\u30C3\u30C8\u3092${_?
"\u518D\u6697\u53F7\u5316":"\u5FA9\u53F7\u5316"}\u3057\u307E\u3059\u304B\uFF1F`))return;h.disabled=!0;
const A=h.textContent;h.textContent="\u51E6\u7406\u4E2D...";try{await Pe(v,_,{confirmPrompt:!1,reloadCurrent:!0})}finally{
h.disabled=!1,h.textContent=A,await at()}}),get("file-input").onchange=u=>{const f=Array.from(u.target.
files||[]);u.target.value="",f.length&&handleFiles(f)},get("photo-input")&&(get("photo-input").onchange=
u=>{const f=Array.from(u.target.files||[]);u.target.value="",f.length&&handleFiles(f)});const Pt=r(u=>{
const f=get("ban-appeal-list");if(f){if(!u||!u.length){f.innerHTML='<div class="text-[11px] text-gra\
y-500">\u73FE\u5728\u3001\u7533\u3057\u7ACB\u3066\u306F\u3042\u308A\u307E\u305B\u3093\u3002</div>';return}
f.innerHTML=u.map(h=>{const v=h.status||"new",_=h.admin_read_at?'<span class="text-[10px] text-gray-\
500 ml-2">\u65E2\u8AAD</span>':'<span class="text-[10px] text-yellow-300 ml-2">\u672A\u8AAD</span>',
T=h.created_at?new Date(h.created_at).toLocaleString():"",A=h.replied_at?new Date(h.replied_at).toLocaleString():
"",M=h.admin_reply||"";return`
                        <div class="border border-gray-700/70 rounded p-2 bg-gray-900/60" data-appea\
l-id="${h.id}">
                            <div class="flex items-center justify-between">
                                <div class="text-xs text-blue-200 font-bold">${escapeHtml(h.username||
"")}${_}</div>
                                <div class="text-[10px] text-gray-500">${escapeHtml(T)}</div>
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
M)}</textarea>
                                ${M?`<div class="text-[10px] text-gray-500 mt-1">\u8FD4\u4FE1\u65E5\u6642: ${escapeHtml(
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
                    `}).join("")}},"renderBanAppeals"),Rt=r(async(u=!1)=>{if(!isAdminUser)return;const f=get(
"ban-appeal-count");if(f)try{const h=await apiFetch("/api/ban/appeals/summary",{cache:"no-store"});if(!h.
ok)return;const _=(await h.json()).unread_count||0;f.textContent=String(_),u&&_>0&&showToast(`BAN\u7570\u8B70\u7533\
\u3057\u7ACB\u3066\u304C${_}\u4EF6\u3042\u308A\u307E\u3059\u3002`,"success")}catch{}},"refreshBanApp\
ealSummary"),kt=r(async()=>{if(!isAdminUser)return;const u=get("ban-appeal-list");if(u){u.innerHTML=
'<div class="text-[11px] text-gray-500">\u8AAD\u307F\u8FBC\u307F\u4E2D...</div>';try{const f=await apiFetch(
"/api/ban/appeals?limit=80",{cache:"no-store"});if(!f.ok)return;const h=await f.json();Pt(h.items||[]),
await Rt(!1)}catch{}}},"loadBanAppeals"),tn=r(async(u=null)=>{if(!isAdminUser)return;const f=u?{ids:u}:
{all:!0};try{(await apiFetch("/api/ban/appeals/mark_read",{method:"POST",headers:{"Content-Type":"ap\
plication/json"},body:JSON.stringify(f)})).ok&&await kt()}catch{}},"markBanAppealsRead"),In=r(async u=>{
if(isAdminUser)try{(await apiFetch("/api/ban/appeals/update",{method:"POST",headers:{"Content-Type":"\
application/json"},body:JSON.stringify(u)})).ok&&await kt()}catch{}},"updateBanAppealStatus"),Xe=r(()=>{
const u=get("tab-general");if(!u||get("temp-chat-settings-card"))return;const f=document.createElement(
"div");f.id="temp-chat-settings-card",f.className="settings-card",f.innerHTML=`
                    <h3 class="settings-card-title">\u4E00\u6642\u30C1\u30E3\u30C3\u30C8</h3>
                    <div class="space-y-3 text-xs text-gray-300">
                        <label class="text-xs text-gray-500 block">\u5207\u65AD\u30BF\u30A4\u30E0\u30A2\u30A6\u30C8\uFF08\u79D2\uFF09</label>
                        <input id="set-temp-chat-timeout-seconds" type="number" min="${TEMP_CHAT_TIMEOUT_MIN_SECONDS}\
" max="${TEMP_CHAT_TIMEOUT_MAX_SECONDS}" step="1" class="w-28 bg-gray-800 border border-gray-600 rou\
nded px-2 py-1 text-xs text-white">
                        <div class="text-[10px] text-gray-500">\u4E00\u6642\u30C1\u30E3\u30C3\u30C8\u3067\u30DA\u30FC\u30B8\u306E\u8868\u793A/\u63A5\u7D9A\u304C\u9014\u5207\u308C\u305F\u72B6\u614B\u304C\u3053\u306E\u79D2\u6570\u3092\u8D85\u3048\u308B\u3068\u3001\u81EA\u52D5\u524A\
\u9664\u3055\u308C\u307E\u3059\u3002</div>
                    </div>
                `,u.appendChild(f)},"ensureTemporaryChatSettingsCard"),We=r(()=>{const u=get("set-st\
t-model");if(!u||get("set-llm-transcribe-prompt"))return;const f=u.closest(".space-y-2");if(!f)return;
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
                `,f.appendChild(h);const v=get("reset-llm-transcribe-prompt");v&&(v.onclick=()=>{const _=get(
"set-llm-transcribe-prompt");_&&(_.value=""),showToast("LLM\u6587\u5B57\u8D77\u3053\u3057\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u65E2\u5B9A\u5024\u306B\u623B\u3057\u307E\u3057\u305F\uFF08\u4FDD\u5B58\u3057\u3066\u304F\u3060\u3055\u3044\uFF09",
"success")})},"ensureLlmTranscribePromptSettingsUi"),ht=[{key:"python",label:"Python \u5B9F\u884C\u6848\u5185"},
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
window.buildAutoSystemPromptRows=(u,f=!1)=>{const h=f?"w-full h-14 bg-gray-950 border border-gray-70\
0 rounded p-2 text-[11px] text-gray-200":"w-full h-20 bg-gray-950 border border-gray-700 rounded p-2\
 text-xs text-gray-200";return ht.map(v=>{const _=v.barLocked===!0,T=v.barLabel||"MCP",A=_?`<div cla\
ss="text-[10px] text-cyan-300/70 mt-1">\u3053\u306E\u9805\u76EE\u306E\u30AA\u30F3\u30FB\u30AA\u30D5\u306F\u30D7\u30ED\u30F3\u30D7\u30C8\u30D0\u30FC\u306E${T}\
\u30B9\u30A4\u30C3\u30C1\u306B\u9023\u52D5\u3057\u307E\u3059\uFF08\u30AA\u30D5\u6642\u306F\u6848\u5185\u6587\u306E\u6CE8\u5165\u3068\u30C4\u30FC\u30EB\u4ED8\u4E0E\u81EA\u4F53\u304C\u7121\u52B9\uFF09\u3002\u6587\u9762\u306F\u7DE8\u96C6\u3067\u304D\u307E\u3059\u3002</div>`:
"",M=_?`<input type="checkbox" id="${u}-auto-sys-${v.key}-enabled" class="accent-yellow-500 w-3 h-3"\
 disabled>`:`<input type="checkbox" id="${u}-auto-sys-${v.key}-enabled" class="accent-yellow-500 w-3\
 h-3">`;return`
                    <div class="rounded border border-gray-700 p-2 bg-gray-950/40">
                        <div class="flex items-center justify-between mb-1">
                            <div class="text-[11px] text-gray-300">${v.label}</div>
                            <label class="flex items-center gap-1 text-[10px] text-gray-500" ${_?`ti\
tle="\u30D7\u30ED\u30F3\u30D7\u30C8\u30D0\u30FC\u306E${T}\u30B9\u30A4\u30C3\u30C1\u306B\u9023\u52D5\u3057\u307E\u3059"`:
""}>
                                ${M}
                                <span>\u9069\u7528</span>
                            </label>
                        </div>
                        <textarea id="${u}-auto-sys-${v.key}-text" class="${h}" placeholder="\u81EA\u52D5\u6CE8\u5165\u6587\u8A00"\
></textarea>
                        ${v.hint?`<div class="text-[10px] text-gray-500 mt-1">${v.hint}</div>`:""}
                        ${A}
                    </div>
                `}).join("")},window.applyAutoSystemPromptConfigToForm=(u,f={})=>{ht.forEach(h=>{const v=f&&
typeof f=="object"?f[h.key]||{}:{},_=get(`${u}-auto-sys-${h.key}-enabled`),T=get(`${u}-auto-sys-${h.
key}-text`);_&&(h.barLocked===!0?_.disabled=!0:_.checked=v.enabled!==!1),T&&(T.value=v.text||"",T.placeholder=
v.default_text||"\u81EA\u52D5\u6CE8\u5165\u6587\u8A00")}),typeof syncMcpAutoSysRows=="function"&&syncMcpAutoSysRows()};
const Ut=r((u,f=null)=>{if(f){const h=get(f);h&&(h.checked=!0)}ht.forEach(h=>{const v=get(`${u}-auto\
-sys-${h.key}-enabled`),_=get(`${u}-auto-sys-${h.key}-text`);if(v&&(h.barLocked!==!0?v.checked=!0:v.
disabled=!0),_){const T=_.placeholder||"";_.value=T}}),typeof syncMcpAutoSysRows=="function"&&syncMcpAutoSysRows()},
"resetAutoSystemPromptConfigToCodeDefaults"),bn=r(u=>{const f={};return ht.forEach(h=>{const v=get(`${u}\
-auto-sys-${h.key}-enabled`),_=get(`${u}-auto-sys-${h.key}-text`);f[h.key]={enabled:h.barLocked===!0?
!0:v?v.checked:!0,text:_?_.value:""}}),f},"collectAutoSystemPromptConfigFromForm");window.collectAutoSystemPromptConfigFromForm=
bn,window.ensureAutoSystemPromptSettingsCard=()=>{const u=get("set-global-sys-prompt-enabled"),f=u?u.
closest(".space-y-4"):null;if(!f||get("auto-sys-prompt-settings"))return;const h=document.createElement(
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
                `,f.appendChild(h)},window.ensureThreadAutoSystemPromptCard=()=>{const u=get("thread\
-global-sys-prompt"),f=u?u.closest(".space-y-3"):null;if(!f||get("thread-auto-sys-prompt-settings"))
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
                `,f.appendChild(h)},Xe(),We(),B();const nn=r(()=>{const u=get("set-default-model");if(!u)
return;const f=u.value;u.innerHTML="",MODELS.forEach(v=>{const _=document.createElement("optgroup");
_.label=v.category,(v.items||[]).forEach(T=>{const A=document.createElement("option");A.value=T.id,A.
textContent=T.name,_.appendChild(A)}),u.appendChild(_)});const h=userSettingsSnapshot&&userSettingsSnapshot.
default_model||f||"gemini-3.6-flash";h&&Array.from(u.options).some(v=>v.value===h)&&(u.value=h),syncSettingsModelPickerLabels()},
"populateDefaultModelOptions"),Ae=r(()=>{const u=get("set-default-vision-model");if(!u)return;const f=u.
value;u.innerHTML="",MODELS.forEach(v=>{const _=(v.items||[]).filter(A=>{const M=(A.id||"").toLowerCase();
return M.startsWith("gemini-")||M.startsWith("gpt-4o")||M.startsWith("claude-")||M.startsWith("grok-\
3")||["glm-5.3-flash","glm-5.3-flashx","glm-4.6v","glm-4.6v-flashx","glm-4.6v-flash","glm-4.5v"].includes(
M)});if(_.length===0)return;const T=document.createElement("optgroup");T.label=v.category,_.forEach(
A=>{const M=document.createElement("option");M.value=A.id,M.textContent=A.name+" \u2605",T.appendChild(
M)}),u.appendChild(T)});const h=userSettingsSnapshot&&userSettingsSnapshot.default_vision_model||f||
"gemini-3-flash-preview";h&&Array.from(u.options).some(v=>v.value===h)&&(u.value=h),syncSettingsModelPickerLabels()},
"populateDefaultVisionModelOptions"),Ne=r(u=>{if(!u)return;cacheUserSettings(u);const f=get("app-glo\
bal-sys-prompt-preview");f&&(f.value=u.global_system_prompt_effective||"");const h=get("app-global-s\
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
ame")&&(get("set-username").value=u.username);const _=get("2fa-badge"),T=get("disable-2fa-btn");u.is_2fa_enabled?
(_.innerText="ENABLED",_.classList.replace("bg-gray-700","bg-green-600"),_.classList.replace("text-g\
ray-400","text-white"),T.classList.remove("hidden")):(_.innerText="DISABLED",_.classList.replace("bg\
-green-600","bg-gray-700"),_.classList.replace("text-white","text-gray-400"),T.classList.add("hidden")),
get("set-skip-2fa-google")&&(get("set-skip-2fa-google").checked=!!u.skip_2fa_on_google_login),get("s\
et-default-2fa-method")&&(get("set-default-2fa-method").value=u.default_2fa_method||"totp");const A=get(
"set-passkey-only-login"),M=get("passkey-only-note"),$=Array.isArray(u.passkey_credentials)?u.passkey_credentials:
[];if(R($),A){A.checked=!!u.passkey_only_login;const pe=$.length>0||!!u.has_webauthn;A.disabled=!pe,
pe||(A.checked=!1),M&&(pe?M.classList.add("hidden"):M.classList.remove("hidden"))}const D=get("mig-s\
tatus-box"),G=get("mig-progress-text"),ne=get("mig-progress-bar");if((u.migration_status||"idle")===
"processing"){D.classList.remove("hidden");const pe=(u.migration_progress||"").split("/");if(pe.length===
2){const ie=parseInt(pe[0]||"0",10),he=parseInt(pe[1]||"0",10);G&&(G.innerText=`${ie} / ${he}`),ne&&
he>0&&(ne.style.width=`${Math.min(100,Math.floor(ie/he*100))}%`)}}else D.classList.add("hidden"),ne&&
(ne.style.width="0%"),G&&(G.innerText="");settingsModalLoaded=!0,setSettingsSaveEnabled(!0)},"popula\
teSettingsFormFromData");let it=null;window.openSettingsModal=async(u={})=>{var A;const f=!!(u&&u.feedbackOnly);
f&&!((A=get("settings-modal"))!=null&&A.classList.contains("is-feedback-only"))?it=activeSettingsTab||
"general":f||(it=null),settingsModalLoaded=!1,setSettingsSaveEnabled(!1),setSettingsModalFeedbackOnly(
f),f&&activateSettingsTabImmediate("feedback"),snapshotSidebarHistory("settings-open-before");const h=await ensureUserSettingsSnapshot();
h&&Ne(h);const v=get("search-box"),_=v?v.value:"";clearTimeout(searchTimeout);const T=get("settings-\
search");if(T&&(T.value=""),filterSettings(),f&&activateSettingsTabImmediate("feedback"),nn(),Ae(),showModal(
"settings-modal"),refreshSettingsTabsScroll(),requestAnimationFrame(()=>refreshSettingsTabsScroll()),
restoreThreadSearchValue(_,"restored-search-box-open"),revealPersistentSidebarLists(),snapshotSidebarHistory(
"settings-open-after"),[50,200,400,800].forEach(M=>{setTimeout(()=>{restoreThreadSearchValue(_,"rest\
ored-search-box-"+M+"ms"),snapshotSidebarHistory("settings-open-later-"+M+"ms")},M)}),syncAdaptiveBlurSettingsUi(),
loadStorageUsage(),loadSiteCacheUsage(),Y(),We(),typeof window.__loadAdminEncThreads=="function")try{
window.__loadAdminEncThreads()}catch{}location.pathname!=="/settings"&&history.pushState({modal:"set\
tings",from:location.pathname},"","/settings"),Rt(!0),kt(),h||(settingsModalLoaded=!1,setSettingsSaveEnabled(
!1),showToast("\u8A2D\u5B9A\u306E\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002\u9589\u3058\u3066\u518D\u5EA6\u958B\u3044\u3066\u304F\u3060\u3055\u3044",
"error",!0)),mn(),P(),K();try{loadMcpServers()}catch{}},window.openFeedbackOnlyModal=async()=>window.
openSettingsModal({feedbackOnly:!0});const lt=r((u=!1)=>{if(settingsModelPickerTarget&&window.closeModelModal(
!0),snapshotSidebarHistory("settings-close-before"),hideModal("settings-modal"),revealPersistentSidebarLists(),
setSettingsModalFeedbackOnly(!1),it){const f=it;it=null,activateSettingsTabImmediate(f)}snapshotSidebarHistory(
"settings-close-after"),setTimeout(()=>snapshotSidebarHistory("settings-close-later-300ms"),300),!u&&
location.pathname==="/settings"&&history.back()},"closeSettingsModal"),Tt=r(()=>{const u=get("set-th\
eme-color"),f=get("set-theme-color-text"),h=get("theme-reset-btn"),v=document.querySelectorAll("#the\
me-presets .theme-swatch"),_=r((T,A=!0)=>{const M=normalizeHex(T);M&&(applyThemeColor(M,A),syncThemeInputs(
M))},"applyFromValue");u&&u.addEventListener("input",()=>_(u.value,!0)),f&&(f.addEventListener("chan\
ge",()=>{const T=normalizeHex(f.value);if(!T){syncThemeInputs(localStorage.getItem(THEME_STORAGE_KEY)||
THEME_DEFAULT);return}_(T,!0)}),f.addEventListener("keydown",T=>{T.key==="Enter"&&(T.preventDefault(),
f.blur())})),h&&(h.onclick=()=>_(THEME_DEFAULT,!0)),v.forEach(T=>{T.addEventListener("click",()=>_(T.
getAttribute("data-color"),!0))})},"bindThemeControls"),Jt=r(()=>{const u=get("reset-global-sys-prom\
pt");u&&(u.onclick=()=>{get("sys-prompt-text")&&(get("sys-prompt-text").value=""),get("set-global-sy\
s-prompt-enabled")&&(get("set-global-sys-prompt-enabled").checked=!1),showToast("\u30E6\u30FC\u30B6\u30FC\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u30EA\u30BB\u30C3\u30C8\u3057\
\u307E\u3057\u305F\uFF08\u4FDD\u5B58\u3057\u3066\u304F\u3060\u3055\u3044\uFF09","success")});const f=get(
"reset-thread-sys-prompt");f&&(f.onclick=()=>{get("thread-global-sys-prompt")&&(get("thread-global-s\
ys-prompt").value=""),get("thread-global-sys-prompt-enabled")&&(get("thread-global-sys-prompt-enable\
d").checked=!1),showToast("\u30E6\u30FC\u30B6\u30FC\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u30EA\u30BB\u30C3\u30C8\u3057\u307E\u3057\u305F\uFF08\u4FDD\u5B58\u3057\u3066\u304F\u3060\u3055\u3044\uFF09",
"success")});const h=get("reset-set-auto-sys-prompt-defaults");h&&(h.onclick=()=>{Ut("set","set-appl\
y-auto-sys-prompt-notices"),showToast("\u81EA\u52D5\u6CE8\u5165\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u65E2\u5B9A\u5024\u306B\u623B\u3057\u307E\u3057\u305F\uFF08\u4FDD\u5B58\u3057\u3066\u304F\u3060\u3055\u3044\uFF09",
"success")});const v=get("reset-thread-auto-sys-prompt-defaults");v&&(v.onclick=()=>{Ut("thread","th\
read-apply-auto-sys-prompt-notices"),showToast("\u81EA\u52D5\u6CE8\u5165\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u65E2\u5B9A\u5024\u306B\u623B\u3057\u307E\u3057\u305F\uFF08\u4FDD\u5B58\u3057\u3066\u304F\u3060\u3055\u3044\uFF09",
"success")})},"bindSystemPromptControls");get("settings-btn").onclick=()=>{openSettingsModal()},get(
"close-settings-btn").onclick=()=>lt();const Kt=get("settings-header-close");Kt&&(Kt.onclick=()=>lt());
const dn=get("settings-search");dn&&(dn.addEventListener("input",filterSettings),dn.addEventListener(
"keydown",u=>{if(u.key==="Enter"){const f=get("tab-"+activeSettingsTab);if(!f)return;const h=f.querySelector(
":scope > .settings-match");h&&h.scrollIntoView({behavior:"smooth",block:"start"})}}));const ri=get(
"settings-search-clear");ri&&ri.addEventListener("click",()=>{dn&&(dn.value="",filterSettings(),dn.focus())}),
Tt(),Jt(),bindModelApiKeySettingsControls(),syncGeminiLocalPyDialogSetting(),syncCompressionSettingsUi();
const Vn=get("set-gemini-local-python-dialog");Vn&&(Vn.onchange=()=>setGeminiLocalPyDialogEnabled(Vn.
checked));const li=get("set-gemini-backend");li&&(li.onchange=()=>{syncGeminiBackendUi(),typeof window.
toggleOptions=="function"&&window.toggleOptions()});const ci=get("set-admin-api-key-mode");ci&&(ci.onchange=
()=>syncAdminApiKeyModeUi());const zn=get("set-temp-chat-timeout-seconds");zn&&(zn.onchange=()=>{applyTemporaryChatTimeoutSeconds(
zn.value)});const di=get("slash-command-cancel-btn");di&&(di.onclick=()=>{hidePendingSlashCommandIndicator();
const u=get("prompt-input");u&&u.focus()}),syncGeminiBackendUi(),syncAdminApiKeyModeUi(),get("save-s\
ettings-btn").onclick=async()=>{var M;if(!settingsModalLoaded){showToast("\u8A2D\u5B9A\u3092\u8AAD\u307F\u8FBC\u307F\u4E2D\u3067\u3059\u3002\u5B8C\u4E86\u3059\u308B\u307E\u3067\u304A\u5F85\u3061\u304F\u3060\u3055\u3044",
"error",!0);return}const u=get("set-username"),f=get("set-password"),h=readPromptBarModeFromForm(),v={
system_prompt:get("sys-prompt-text")?get("sys-prompt-text").value:"",system_prompt_enabled:get("set-\
global-sys-prompt-enabled")?get("set-global-sys-prompt-enabled").checked:!0,apply_global_system_prompt:get(
"set-apply-global-sys-prompt")?get("set-apply-global-sys-prompt").checked:!0,apply_auto_system_prompt_notices:get(
"set-apply-auto-sys-prompt-notices")?get("set-apply-auto-sys-prompt-notices").checked:!0,auto_system_prompt_notices_config:bn(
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
get("set-latency-metrics").checked:!1,server_diagnostic_log_retention_hours:Number(((M=get("set-serv\
er-diagnostic-log-retention-hours"))==null?void 0:M.value)||1),enable_server_diagnostic_log:get("set\
-server-diagnostic-log")?get("set-server-diagnostic-log").checked:!1,enable_client_debug_log:get("se\
t-client-debug-log")?get("set-client-debug-log").checked:!1,show_header_feedback_button:get("set-hea\
der-feedback-button")?get("set-header-feedback-button").checked:!1,passkey_only_login:get("set-passk\
ey-only-login")?get("set-passkey-only-login").checked:!1,skip_2fa_on_google_login:get("set-skip-2fa-\
google")?get("set-skip-2fa-google").checked:!1,default_2fa_method:get("set-default-2fa-method")?get(
"set-default-2fa-method").value:"totp",new_username:u?u.value:null,new_password:f?f.value:null},_=get(
"set-e2ee")?get("set-e2ee").checked:!1,T=userSettingsSnapshot&&Object.prototype.hasOwnProperty.call(
userSettingsSnapshot,"enable_e2ee")?!!userSettingsSnapshot.enable_e2ee:!!(window.CHAT_CONFIG&&window.
CHAT_CONFIG.enableE2EE);_!==T&&(v.enable_e2ee=_),get("set-openai")&&(v.openai_key=get("set-openai").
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
cation/json"},body:JSON.stringify(v)});if(A.ok){let $="\u8A2D\u5B9A\u3092\u4FDD\u5B58\u3057\u307E\u3057\u305F";
try{const oe=await A.json();oe&&oe.message&&($=oe.message)}catch{}cacheUserSettings(Object.assign({},
userSettingsSnapshot||{},{light_mode_enabled:!!v.light_mode_enabled,liquid_glass_enabled:!!v.liquid_glass_enabled,
math_steps_enabled:!!v.math_steps_enabled,default_math_steps:!!v.default_math_steps})),typeof window.
applyMathStepsSettings=="function"&&(window.applyMathStepsSettings({math_steps_enabled:!!v.math_steps_enabled}),
v.math_steps_enabled||setMathStepsEnabled(!1,{persist:!1})),window.applySavedUserSystemPromptSettings(
{system_prompt:v.system_prompt,system_prompt_enabled:v.system_prompt_enabled,apply_global_system_prompt:v.
apply_global_system_prompt,apply_auto_system_prompt_notices:v.apply_auto_system_prompt_notices,auto_system_prompt_notices_config:v.
auto_system_prompt_notices_config}),lt();const D=currentUsername,G=CHAT_CONFIG.enableE2EE;enterToSend=
v.enter_to_send,autoSearchOnLinks=v.auto_search_on_links;const ne=useSwCache;useSwCache=v.use_sw_cache,
window.CHAT_CONFIG&&(window.CHAT_CONFIG.clearCacheOnVersionUpdate=!!v.clear_cache_on_version_update),
compactPromptMode=v.compact_prompt_mode,minimalPromptMode=v.minimal_prompt_mode,voiceStudioUiEnabled=
v.voice_studio_ui!==!1,temporaryChatTimeoutSeconds=v.temp_chat_timeout_seconds,applyThemeColor(v.theme_color,
!0),syncThemeInputs(v.theme_color),applyLightMode(v.light_mode_enabled),applyLiquidGlassMode(v.liquid_glass_enabled),
applyAdaptiveBlurPreference(get("set-background-blur-mode")?get("set-background-blur-mode").value:adaptiveBlurPreferenceMode),
minimalPromptMode?setMinimalPromptMode(!0):setCompactPromptMode(compactPromptMode),updateStsUi(),ne!==
useSwCache&&applyCacheMode(useSwCache,{forceCleanup:!useSwCache}),showToast($,"success"),syncClientDebugLogToggle(
v.enable_client_debug_log,"settings saved"),syncHeaderFeedbackButtonVisibility(v.show_header_feedback_button),
v.new_username&&v.new_username!==D?setTimeout(()=>location.reload(),1e3):v.new_password&&showToast("\
\u30D1\u30B9\u30EF\u30FC\u30C9\u3092\u5909\u66F4\u3057\u307E\u3057\u305F\u3002\u6B21\u56DE\u30ED\u30B0\u30A4\u30F3\u6642\u304B\u3089\u6709\u52B9\u3067\u3059\u3002",
"info")}else{let $={};try{$=await A.json()}catch{}showToast($.error||"\u8A2D\u5B9A\u306E\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}},get("disable-2fa-btn").onclick=async()=>{if(confirm("Disable 2FA?"))if((await apiFetch(
CHAT_CONFIG.urls.handleSettings,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.
stringify({disable_2fa:!0})})).ok){showToast("2FA\u3092\u7121\u52B9\u5316\u3057\u307E\u3057\u305F","\
success"),get("disable-2fa-btn").classList.add("hidden");const f=get("2fa-badge");f&&(f.innerText="D\
ISABLED",f.className="px-2 py-0.5 rounded text-xs font-bold bg-gray-700 text-gray-400")}else showToast(
"2FA\u306E\u7121\u52B9\u5316\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",!0)},get("bot-unban-\
btn")&&(get("bot-unban-btn").onclick=async()=>{const u=get("bot-unban-username"),f=u?u.value.trim():
"";if(!f){showToast("\u30E6\u30FC\u30B6\u30FC\u540D\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}if(!confirm(`\u30E6\u30FC\u30B6\u30FC ${f} \u306EBAN\u3092\u89E3\u9664\u3057\u307E\u3059\u304B\uFF1F`))
return;const h=await apiFetch("/api/bot/unban",{method:"POST",headers:{"Content-Type":"application/j\
son"},body:JSON.stringify({username:f,mode:"single"})}),v=await h.json(),_=get("bot-unban-result");if(h.
ok&&v&&v.status==="ok")_&&(_.textContent=`${f} \u306EBAN\u3092\u5358\u72EC\u89E3\u9664\u3057\u307E\u3057\u305F`,
_.classList.remove("hidden")),u&&(u.value="");else{const T=v&&v.error?v.error:"\u89E3\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F";
showToast(T,"error",!0)}}),get("bot-unban-linked-btn")&&(get("bot-unban-linked-btn").onclick=async()=>{
const u=get("bot-unban-username"),f=u?u.value.trim():"";if(!f){showToast("\u30E6\u30FC\u30B6\u30FC\u540D\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}if(!confirm(`\u30E6\u30FC\u30B6\u30FC ${f} \u306E\u9023\u9396BAN\u3092\u89E3\u9664\u3057\u307E\u3059\u304B\uFF1F`))
return;const h=await apiFetch("/api/bot/unban",{method:"POST",headers:{"Content-Type":"application/j\
son"},body:JSON.stringify({username:f,mode:"linked"})}),v=await h.json(),_=get("bot-unban-result");if(h.
ok&&v&&v.status==="ok")_&&(_.textContent=`${f} \u306E\u9023\u9396BAN\u3092\u89E3\u9664\u3057\u307E\u3057\u305F`,
_.classList.remove("hidden")),u&&(u.value="");else{const T=v&&v.error?v.error:"\u89E3\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F";
showToast(T,"error",!0)}}),get("bot-speed-test-btn")&&(get("bot-speed-test-btn").onclick=async()=>{const u=get(
"bot-speed-test-btn"),f=get("bot-speed-test-result");u&&(u.disabled=!0),u&&u.classList.add("opacity-\
60","cursor-not-allowed"),f&&(f.classList.remove("hidden"),f.textContent="\u5B9F\u884C\u4E2D...");try{
const h=r(le=>{f&&(f.textContent=le)},"setBox"),v=r(()=>`${Date.now()}_${Math.random().toString(36).
slice(2)}`,"cacheBust"),_=r((le,ge)=>!le||!ge||ge<=0?0:le*8/(ge/1e3)/1e3/1e3,"toMbps"),T=r(le=>Number.
isFinite(le)?`${le.toFixed(0)} ms`:"-","fmtMs"),A=r(le=>Number.isFinite(le)?`${le.toFixed(le>=100?0:
1)} Mbps`:"-","fmtMbps"),M=r(async(le,ge)=>{const _e=await le.json().catch(()=>({}));return _e&&_e.error?
_e.error:ge},"parseErr"),$=[];h("\u6E2C\u5B9A\u4E2D... ping");for(let le=0;le<4;le++){const ge=performance.
now(),_e=await apiFetch(`/api/speedtest/ping?_=${v()}`,{cache:"no-store"}),ce=performance.now();if(!_e.
ok)throw new Error(await M(_e,"ping_failed"));await _e.json().catch(()=>({})),$.push(ce-ge)}const D=$.
reduce((le,ge)=>le+ge,0)/Math.max(1,$.length),G=Math.min(...$),ne=r(async le=>{const ge=performance.
now(),_e=await apiFetch(`/api/speedtest/download?bytes=${le}&_=${v()}`,{cache:"no-store"});if(!_e.ok)
throw new Error(await M(_e,"download_failed"));const ce=await _e.arrayBuffer(),xe=performance.now();
return{bytes:ce.byteLength||le,ms:xe-ge,mbps:_(ce.byteLength||le,xe-ge)}},"runDownload");h(`\u6E2C\u5B9A\u4E2D... p\
ing ${T(D)}
\u6E2C\u5B9A\u4E2D... download`);const oe=[];for(const le of[2*1024*1024,8*1024*1024])oe.push(await ne(
le)),h(`\u6E2C\u5B9A\u4E2D... ping ${T(D)}
download ${A(Math.max(...oe.map(ge=>ge.mbps)))}
\u6E2C\u5B9A\u4E2D... upload`);const pe=Math.max(...oe.map(le=>le.mbps)),ie=r(async le=>{const ge=new Uint8Array(
le),_e=performance.now(),ce=await apiFetch(`/api/speedtest/upload?_=${v()}`,{method:"POST",headers:{
"Content-Type":"application/octet-stream"},body:ge,cache:"no-store"}),xe=performance.now();if(!ce.ok)
throw new Error(await M(ce,"upload_failed"));const Fe=await ce.json().catch(()=>({})),De=Number(Fe.bytes_received||
le)||le;return{bytes:De,ms:xe-_e,mbps:_(De,xe-_e),serverMs:Number(Fe.server_elapsed_ms||0)||0}},"run\
Upload"),he=[];for(const le of[1*1024*1024,4*1024*1024])he.push(await ie(le));const se=Math.max(...he.
map(le=>le.mbps)),Le=["\u7D50\u679C (\u30D6\u30E9\u30A6\u30B6\u21D4\u3053\u306E\u30B5\u30FC\u30D0\u30FC)",
`Ping (avg/min): ${T(D)} / ${T(G)}`,`Download (best): ${A(pe)}`,`Upload (best): ${A(se)}`,`Download \
runs: ${oe.map(le=>`${Math.round(le.bytes/1024/1024)}MB=${A(le.mbps)}`).join(", ")}`,`Upload runs: ${he.
map(le=>`${Math.round(le.bytes/1024/1024)}MB=${A(le.mbps)}`).join(", ")}`,"\u6CE8\u8A18: fast.com \u306E\u3088\u3046\u306A\u30A4\u30F3\u30BF\u30FC\u30CD\u30C3\u30C8\u5168\
\u4F53\u306E\u901F\u5EA6\u3067\u306F\u306A\u304F\u3001\u3053\u306E\u30A2\u30D7\u30EA\u30B5\u30FC\u30D0\u30FC\u307E\u3067\u306E\u56DE\u7DDA\u901F\u5EA6\u306E\u76EE\u5B89\u3067\u3059\u3002"];
h(Le.join(`
`)),showToast("\u56DE\u7DDA\u901F\u5EA6\u30C6\u30B9\u30C8\u3092\u5B9F\u884C\u3057\u307E\u3057\u305F",
"success")}catch(h){f&&(f.textContent=`\u30A8\u30E9\u30FC: ${h&&h.message?h.message:"\u56DE\u7DDA\u901F\u5EA6\u30C6\u30B9\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F"}`),
showToast("\u56DE\u7DDA\u901F\u5EA6\u30C6\u30B9\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F","er\
ror",!0)}finally{u&&(u.disabled=!1,u.classList.remove("opacity-60","cursor-not-allowed"))}}),get("ba\
n-appeal-refresh")&&(get("ban-appeal-refresh").onclick=()=>kt()),get("ban-appeal-mark-read")&&(get("\
ban-appeal-mark-read").onclick=()=>tn()),get("ban-appeal-list")&&get("ban-appeal-list").addEventListener(
"click",async u=>{const f=u.target.closest("button");if(!f)return;const h=f.getAttribute("data-id");
if(f.classList.contains("ban-appeal-mark")){h&&await tn([Number(h)]);return}if(f.classList.contains(
"ban-appeal-status")){const v=f.getAttribute("data-status");h&&v&&await In({id:Number(h),status:v});
return}if(f.classList.contains("ban-appeal-reply-send")){const v=f.closest("[data-appeal-id]"),_=v?v.
querySelector(".ban-appeal-reply"):null,T=_?_.value:"";h&&await In({id:Number(h),admin_reply:T});return}
if(f.classList.contains("ban-appeal-block")){if(!confirm("\u3053\u306E\u30E6\u30FC\u30B6\u30FC\u306E\u7570\u8B70\u7533\u3057\u7ACB\u3066\u3092\u30D6\u30ED\u30C3\u30AF\u3057\u307E\u3059\u304B\uFF1F"))
return;const v=prompt("\u30D6\u30ED\u30C3\u30AF\u7406\u7531 (\u4EFB\u610F)")||"";h&&await In({id:Number(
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
"marker-auto-tolerance").oninput=u=>{const f=get("marker-auto-tolerance-value");f&&(f.textContent=String(
u.target.value))});const Wn=get("marker-color-picker");Wn&&(Wn.oninput=u=>setMarkerColor(u.target.value),
Wn.onchange=u=>setMarkerColor(u.target.value));const Jn=get("marker-opacity");Jn&&(Jn.oninput=u=>setMarkerOpacity(
u.target.value),Jn.onchange=u=>setMarkerOpacity(u.target.value));const jn=get("marker-opacity-number");
jn&&(jn.onchange=u=>setMarkerOpacity(u.target.value),jn.onblur=u=>setMarkerOpacity(u.target.value),jn.
onkeydown=u=>{u.key==="Enter"&&(setMarkerOpacity(u.target.value),u.target.blur())}),document.querySelectorAll(
"#marker-toolbar .marker-color-chip[data-marker-color]").forEach(u=>{u.onclick=()=>setMarkerColor(u.
getAttribute("data-marker-color"))}),get("marker-view-reset")&&(get("marker-view-reset").onclick=()=>resetMarkerTransform()),
get("marker-crop-reset")&&(get("marker-crop-reset").onclick=()=>clearCropRect()),get("marker-undo")&&
(get("marker-undo").onclick=()=>undoMarkerCanvas()),get("marker-clear")&&(get("marker-clear").onclick=
()=>clearMarkerCanvas()),get("marker-save")&&(get("marker-save").onclick=()=>saveMarkerToRow()),syncMarkerColorControls(),
initMarkerCanvas(),initCropCanvas(),window.addEventListener("resize",()=>{const u=get("marker-modal");
!u||u.classList.contains("hidden")||(applyMarkerTransform(),renderCropOverlay())});const Ri=r(()=>{const u=get(
"upload-modal");return!!(u&&!u.classList.contains("hidden"))},"isUploadModalOpen"),un=get("drop-over\
lay");let yn=0;const Bi=r(()=>{Ri()||un&&(un.classList.remove("hidden"),un.classList.add("flex"))},"\
showDropOverlay"),vn=r(()=>{yn=0,un&&(un.classList.add("hidden"),un.classList.remove("flex"))},"hide\
DropOverlay");window.hideDropOverlay=vn;const Gt=get("upload-dropzone");Gt&&(Gt.addEventListener("dr\
agover",u=>{u.preventDefault(),Gt.classList.add("dragover")}),Gt.addEventListener("dragleave",()=>{Gt.
classList.remove("dragover")}),Gt.addEventListener("drop",u=>{u.preventDefault(),u.stopPropagation(),
Gt.classList.remove("dragover"),vn();const f=u.dataTransfer?u.dataTransfer.files:null;f&&f.length&&handleFiles(
f)})),window.addEventListener("dragenter",u=>{!u.dataTransfer||!u.dataTransfer.types||!u.dataTransfer.
types.includes("Files")||(yn+=1,Bi())}),window.addEventListener("dragover",u=>{!u.dataTransfer||!u.dataTransfer.
types||!u.dataTransfer.types.includes("Files")||u.preventDefault()}),window.addEventListener("dragle\
ave",u=>{!u.dataTransfer||!u.dataTransfer.types||!u.dataTransfer.types.includes("Files")||(yn=Math.max(
0,yn-1),(yn===0||!u.relatedTarget||u.clientY<=0||u.clientX<=0||u.clientX>=window.innerWidth||u.clientY>=
window.innerHeight)&&vn())}),window.addEventListener("dragend",()=>{vn()}),window.addEventListener("\
drop",u=>{vn(),!(!u.dataTransfer||!u.dataTransfer.files||u.dataTransfer.files.length===0)&&(u.preventDefault(),
!(Gt&&Gt.contains(u.target))&&handleFiles(u.dataTransfer.files))});const ui=get("bot-admin-modal"),Fi=r(
u=>{const f=get("bot-admin-list");if(f){if(f.innerHTML="",!u||!u.length){f.innerHTML='<div class="te\
xt-xs text-gray-400">\u8A72\u5F53\u30E6\u30FC\u30B6\u30FC\u304C\u3044\u307E\u305B\u3093\u3002</div>';
return}u.forEach((h,v)=>{const _=!!h.is_bot_banned,T=h.bot_detection_enabled!==!1,A=Number(h.lock_remaining_seconds)||
0,M=document.createElement("div");M.className="flex flex-wrap items-center gap-2 bg-gray-900 border \
border-gray-700 rounded p-2 text-xs model-list-animate",M.style.animationDelay=`${Math.min(v,12)*.02}\
s`,M.innerHTML=`
                        <div class="flex-1 min-w-0">
                            <div class="text-gray-200 font-bold bot-log-wrap">${escapeHtml(h.username)}\
</div>
                            <div class="text-[10px] text-gray-500">${_?"BAN\u4E2D":"\u6B63\u5E38"}${A?
`\u30FB\u30ED\u30C3\u30AF\u4E2D\uFF08\u6B8B\u308A${Math.ceil(A/60)}\u5206\uFF09`:""} ${h.bot_ban_reason?
" / "+escapeHtml(h.bot_ban_reason):""}</div>
                        </div>
                        <button class="bot-toggle-detect bg-gray-700 hover:bg-gray-600 text-white px\
-2 py-1 rounded" data-user="${escapeHtml(h.username)}" data-enabled="${T?"1":"0"}">${T?"\u691C\u51FAON":
"\u691C\u51FAOFF"}</button>
                        <button class="bot-toggle-ban ${_?"bg-green-600 hover:bg-green-500":"bg-red-\
600 hover:bg-red-500"} text-white px-2 py-1 rounded" data-user="${escapeHtml(h.username)}" data-bann\
ed="${_?"1":"0"}">${_?"\u5358\u72EC\u89E3\u9664":"BAN"}</button>                        ${_?`<button\
 class="bot-toggle-unban-linked bg-rose-600 hover:bg-rose-500 text-white px-2 py-1 rounded" data-use\
r="${escapeHtml(h.username)}">\u9023\u9396\u89E3\u9664</button>`:""}
                        ${h.is_admin?"":`<button class="bot-delete-account bg-red-800 hover:bg-red-7\
00 text-white px-2 py-1 rounded" data-progress-expected-slow="true" data-user="${escapeHtml(h.username)}\
">\u524A\u9664</button>`}
                    `,f.appendChild(M)})}},"renderBotUsers"),wn=r(async(u="")=>{const f=get("bot-adm\
in-list");f&&(f.innerHTML='<div class="text-xs text-gray-400 py-2"><i class="fas fa-spinner fa-spin \
mr-1"></i>\u8AAD\u307F\u8FBC\u307F\u4E2D...</div>');try{const h=await apiFetch(`/api/bot/users?q=${encodeURIComponent(
u)}`),v=await h.json();h.ok&&v&&v.users?Fi(v.users):(f&&(f.innerHTML='<div class="text-xs text-red-4\
00">\u30E6\u30FC\u30B6\u30FC\u4E00\u89A7\u306E\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002</div>'),
showToast("\u30E6\u30FC\u30B6\u30FC\u4E00\u89A7\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0))}catch{f&&(f.innerHTML='<div class="text-xs text-red-400">\u30E6\u30FC\u30B6\u30FC\u4E00\u89A7\u306E\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002</div>'),
showToast("\u30E6\u30FC\u30B6\u30FC\u4E00\u89A7\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}},"loadBotUsers"),Kn=r(async()=>{if(!isAdminUser||!(get("bot-admin-modal")||ui))return;const f=get(
"settings-modal");f&&(f.classList.contains("modal-open")||f.classList.contains("modal-prep"))&&hideModal(
"settings-modal"),showModal("bot-admin-modal"),location.pathname!=="/admin-bots"&&history.pushState(
{modal:"admin-bots"},"","/admin-bots"),await wn(get("bot-admin-search")?get("bot-admin-search").value.
trim():"")},"openBotAdminModal");window.openBotAdminModal=Kn;const Xn=r(async()=>{if(!isAdminUser||!get(
"bot-log-modal")||!window.BotAdminLog)return;const u=get("settings-modal");u&&(u.classList.contains(
"modal-open")||u.classList.contains("modal-prep"))&&hideModal("settings-modal"),showModal("bot-log-m\
odal"),location.pathname!=="/admin-bot-logs"&&history.pushState({modal:"admin-bot-logs"},"","/admin-\
bot-logs"),window.BotAdminLog.bind(),await window.BotAdminLog.openList()},"openBotLogModal");window.
openBotLogModal=Xn,window.closeBotLogModal=(u=!1)=>{get("bot-log-modal")&&hideModal("bot-log-modal"),
!u&&location.pathname==="/admin-bot-logs"&&history.back()},get("bot-log-open")&&(get("bot-log-open").
onclick=()=>{Xn()}),get("bot-log-close")&&(get("bot-log-close").onclick=()=>window.closeBotLogModal()),
window.closeBotAdminModal=(u=!1)=>{(get("bot-admin-modal")||ui)&&hideModal("bot-admin-modal"),!u&&location.
pathname==="/admin-bots"&&history.back()},get("bot-admin-open")&&(get("bot-admin-open").onclick=()=>{
Kn()}),get("bot-admin-close")&&(get("bot-admin-close").onclick=()=>closeBotAdminModal()),get("bot-ad\
min-search-btn")&&(get("bot-admin-search-btn").onclick=async()=>{await wn(get("bot-admin-search")?get(
"bot-admin-search").value.trim():"")}),get("bot-admin-refresh-btn")&&(get("bot-admin-refresh-btn").onclick=
async()=>{await wn("")}),get("bot-admin-search")&&get("bot-admin-search").addEventListener("keydown",
async u=>{u.key==="Enter"&&await wn(get("bot-admin-search").value.trim())}),get("bot-admin-list")&&(get(
"bot-admin-list").onclick=async u=>{const f=u.target.closest("button");if(!f)return;const h=f.getAttribute(
"data-user");if(!h)return;let v;if(f.classList.contains("bot-toggle-detect")){const _=f.getAttribute(
"data-enabled")!=="1";v=await apiFetch("/api/bot/update",{method:"POST",headers:{"Content-Type":"app\
lication/json"},body:JSON.stringify({username:h,action:"toggle_detection",enabled:_})})}else if(f.classList.
contains("bot-toggle-ban"))if(f.getAttribute("data-banned")==="1")v=await apiFetch("/api/bot/update",
{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({username:h,action:"u\
nban"})});else{if(!confirm(`\u30E6\u30FC\u30B6\u30FC ${h} \u3092BAN\u3057\u307E\u3059\u304B\uFF1F`))
return;v=await apiFetch("/api/bot/update",{method:"POST",headers:{"Content-Type":"application/json"},
body:JSON.stringify({username:h,action:"ban",reason:"Admin ban"})})}else if(f.classList.contains("bo\
t-toggle-unban-linked")){if(!confirm(`\u30E6\u30FC\u30B6\u30FC ${h} \u306E\u9023\u9396BAN\u3092\u89E3\u9664\u3057\u307E\u3059\u304B\uFF1F`))
return;v=await apiFetch("/api/bot/update",{method:"POST",headers:{"Content-Type":"application/json"},
body:JSON.stringify({username:h,action:"unban_linked"})})}else if(f.classList.contains("bot-delete-a\
ccount")){if(!confirm(`\u30E6\u30FC\u30B6\u30FC ${h} \u306E\u30A2\u30AB\u30A6\u30F3\u30C8\u3092\u5B8C\u5168\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F
\u95A2\u9023\u30C7\u30FC\u30BF\u3082\u5373\u6642\u524A\u9664\u3055\u308C\u3001\u3053\u306E\u64CD\u4F5C\u306F\u53D6\u308A\u6D88\u305B\u307E\u305B\u3093\u3002`))
return;v=await apiFetch("/api/bot/update",{method:"POST",headers:{"Content-Type":"application/json"},
body:JSON.stringify({username:h,action:"delete_account"})})}if(v){if(v.status===404)showToast(`\u30E6\u30FC\u30B6\u30FC ${h}\
 \u306F\u65E2\u306B\u898B\u3064\u304B\u308A\u307E\u305B\u3093\uFF08\u524A\u9664\u3055\u308C\u305F\u53EF\u80FD\u6027\u304C\u3042\u308A\u307E\u3059\uFF09`,
"error",!0);else if(v.ok){if(f.classList.contains("bot-delete-account")&&(showToast(`\u30E6\u30FC\u30B6\u30FC ${h}\
 \u3092\u524A\u9664\u3057\u307E\u3057\u305F`,"success"),h===currentUsername)){location.href="/";return}}else{
let _={};try{_=await v.json()}catch{}showToast(_.error==="admin_account"?"\u7BA1\u7406\u8005\u30A2\u30AB\u30A6\u30F3\u30C8\u306F\u524A\u9664\u3067\u304D\u307E\u305B\u3093":
_.error||"\u30A8\u30E9\u30FC\u304C\u767A\u751F\u3057\u307E\u3057\u305F","error",!0)}await wn(get("bo\
t-admin-search")?get("bot-admin-search").value.trim():"")}});const Xt={"/settings":{id:"settings-mod\
al",open:r(()=>window.openSettingsModal(),"open")},"/upload":{id:"upload-modal",open:r(()=>openUploadModal(),
"open")},"/library":{id:"lib-modal",open:r(()=>{Pi(!1),showModal("lib-modal"),loadLibraryFiles()},"o\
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
"open")},"/admin-bot-logs":{id:"bot-log-modal",open:r(()=>Xn(),"open")}};Xt["/gem"]=Xt["/skill"];const pi=r(
(u,f=!1)=>{switch(u){case"settings-modal":lt(f);break;case"upload-modal":closeUploadModal(f);break;case"\
image-split-modal":closeImageSplit();break;case"image-split-compression-modal":hideModal(u);break;case"\
camera-capture-modal":closeCameraCaptureModal(f?{skipHistory:!0}:{});break;case"history-modal":window.
closeHistoryModal&&window.closeHistoryModal(f);break;case"lib-modal":window.closeLibModal&&window.closeLibModal(
f);break;case"branch-modal":window.closeBranchModal&&window.closeBranchModal(f);break;case"batch-mod\
al":window.closeBatchModal&&window.closeBatchModal(f);break;case"rich-paste-modal":window.closeRichPasteModal&&
window.closeRichPasteModal(f);break;case"marker-modal":window.closeMarkerModal&&window.closeMarkerModal(
f);break;case"thread-modal":window.closeThreadModal&&window.closeThreadModal(f);break;case"model-mod\
al":window.closeModelModal&&window.closeModelModal(f);break;case"token-detail-modal":closeTokenDetail(
f);break;case"encryption-status-modal":closeEncryptionModal(f);break;case"python-exec-modal":closePythonExecDetail(
f);break;case"skill-modal":window.closeSkillModal&&window.closeSkillModal(f);break;case"project-moda\
l":window.closeProjectModal?window.closeProjectModal(f):hideModal(u);break;case"move-thread-project-\
modal":window.closeMoveThreadProjectModal?window.closeMoveThreadProjectModal():hideModal(u);break;case"\
compression-modal":window.closeCompressionModal&&window.closeCompressionModal(f);break;case"math-ste\
ps-config-modal":window.closeMathStepsModal?window.closeMathStepsModal(f):hideModal(u);break;case"bo\
t-admin-modal":window.closeBotAdminModal&&window.closeBotAdminModal(f);break;case"bot-log-modal":window.
closeBotLogModal&&window.closeBotLogModal(f);break;case"mcp-decision-modal":typeof submitMcpDecision==
"function"?submitMcpDecision("deny"):hideModal(u);break;case"api-key-required-modal":{const v=get("a\
pi-key-modal-cancel-btn");v&&typeof v.onclick=="function"?v.click():hideModal(u);break}case"lyria-st\
udio-modal":window.closeLyriaStudio?window.closeLyriaStudio():hideModal(u);break;case"voice-studio-m\
odal":window.VoiceStudio?window.VoiceStudio.close():hideModal(u);break;case"version-update-modal":const h=localStorage.
getItem("app_version")||"";h&&localStorage.setItem("version_notified",h),hideModal(u);break;default:
hideModal(u);break}},"closeModalById");window.addEventListener("popstate",u=>{var A,M;const f=(A=u.state)==
null?void 0:A.settingsModelPicker;if(location.pathname==="/settings"&&settingsModelPickerTargets.includes(
f)){const $=r(()=>openSettingsModelPicker(f,!0),"restorePicker");(M=get("settings-modal"))!=null&&M.
classList.contains("modal-open")?$():window.openSettingsModal().then(()=>{var D;location.pathname===
"/settings"&&((D=history.state)==null?void 0:D.settingsModelPicker)===f&&$()});return}settingsModelPickerTarget&&
window.closeModelModal(!0);let h=!1;Object.values(Xt).forEach($=>{const D=get($.id);D&&D.classList.contains(
"modal-open")&&location.pathname!==Object.keys(Xt).find(G=>Xt[G].id===$.id)&&(pi($.id,!0),h=!0)});const v=location.
pathname.match(/^\/c\/(.+)$/),_=location.pathname.match(/^\/p\/(.+)$/);if(v){const $=decodeURIComponent(
v[1]);String(currentThreadId)!==String($)&&loadMessages($,{skipHistory:!0})}else if(_){const $=decodeURIComponent(
_[1]);typeof window.openProjectView=="function"&&window.openProjectView($,{skipHistory:!0})}else location.
pathname==="/"&&(typeof window.closeProjectView=="function"&&window.closeProjectView({skipHistory:!0}),
currentThreadId&&startNewChat({skipHistory:!0}));const T=Xt[location.pathname];if(T){const $=get(T.id);
$&&!$.classList.contains("modal-open")&&T.open()}}),document.addEventListener("keydown",u=>{u.key===
"Escape"&&settingsModelPickerTarget&&(u.preventDefault(),window.closeModelModal())});const mi=location.
pathname;Xt[mi]&&(history.replaceState({},"","/"),setTimeout(()=>Xt[mi].open(),500)),get("easy-login\
-generate")&&(get("easy-login-generate").onclick=async()=>{const u=get("easy-login-mins"),f=u?parseInt(
u.value||"5",10):5;if(!confirm(`\u7C21\u6613\u30ED\u30B0\u30A4\u30F3\u3092${f}\u5206\u9593\u6709\u52B9\u306B\u3057\u307E\u3059\u304B\uFF1F`))
return;const v=await(await apiFetch("/api/easy_login",{method:"POST",headers:{"Content-Type":"applic\
ation/json"},body:JSON.stringify({minutes:f})})).json();v&&v.temp_password?(get("easy-login-code").textContent=
v.temp_password,get("easy-login-exp").textContent=v.expires_at||"",get("easy-login-result").classList.
remove("hidden")):showToast("\u7C21\u6613\u30ED\u30B0\u30A4\u30F3\u306E\u767A\u884C\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}),get("easy-login-cancel")&&(get("easy-login-cancel").onclick=async()=>{if(!confirm("\u73FE\u5728\u306E\
\u4E00\u6642\u30D1\u30B9\u30EF\u30FC\u30C9\u767A\u884C\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3059\u304B\uFF1F"))
return;const f=await(await apiFetch("/api/easy_login",{method:"POST",headers:{"Content-Type":"applic\
ation/json"},body:JSON.stringify({cancel:!0})})).json();if(f&&f.cancelled){const h=get("easy-login-r\
esult");h&&h.classList.add("hidden"),showToast("\u7C21\u6613\u30ED\u30B0\u30A4\u30F3\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F",
"success")}else showToast("\u30AD\u30E3\u30F3\u30BB\u30EB\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)});const Di=4,Hi=5*1024*1024;function fi(u,f,h){let v=[];const _=r(()=>{h&&(h.innerHTML="",
v.forEach((T,A)=>{const M=document.createElement("div");M.className="relative w-16 h-16 rounded bord\
er border-gray-600 overflow-hidden";const $=document.createElement("img");$.src=T.url,$.alt=T.file.name,
$.className="w-full h-full object-cover";const D=document.createElement("button");D.type="button",D.
className="absolute top-0 right-0 bg-black/70 text-white text-[10px] leading-none px-1 py-0.5",D.textContent=
"\xD7",D.onclick=()=>{URL.revokeObjectURL(T.url),v.splice(A,1),_()},M.appendChild($),M.appendChild(D),
h.appendChild(M)}))},"render");return u&&f&&(u.onclick=()=>f.click(),f.onchange=T=>{for(const A of Array.
from(T.target.files||[])){if(!/^image\/(png|jpeg|webp|gif)$/.test(A.type)){showToast("PNG\u30FBJPEG\u30FBWebP\u30FB\
GIF \u306E\u753B\u50CF\u3092\u9078\u629E\u3057\u3066\u304F\u3060\u3055\u3044","error",!0);continue}if(A.
size>Hi){showToast("\u753B\u50CF\u306F1\u679A5MB\u307E\u3067\u3067\u3059","error",!0);continue}if(v.
length>=Di){showToast("\u6DFB\u4ED8\u3067\u304D\u308B\u753B\u50CF\u306F4\u679A\u307E\u3067\u3067\u3059",
"error",!0);break}v.push({file:A,url:URL.createObjectURL(A)})}T.target.value="",_()}),{files:r(()=>v.
map(T=>T.file),"files"),clear:r(()=>{v.forEach(T=>URL.revokeObjectURL(T.url)),v=[],_()},"clear")}}r(
fi,"createFbImagePicker");async function gi(u,f){try{const h=new FormData;return f.forEach(v=>h.append(
"images",v,v.name)),(await apiFetch(u,{method:"POST",body:h})).ok}catch{return!1}}r(gi,"uploadFbImag\
es");const hi=fi(get("fb-images-add"),get("fb-images-input"),get("fb-images-list"));function qi(u){const f=String(
u||"");if(!f)return;const h=`[data-feedback-id="${f.replace(/["\\]/g,"\\$&")}"]`,v=r(()=>document.querySelector(
h),"findRow"),_=r(()=>{const D=v();return D?(D.hidden&&(get("fb-search")&&(get("fb-search").value=""),
get("fb-admin-search")&&(get("fb-admin-search").value=""),get("fb-admin-status-filter")&&(get("fb-ad\
min-status-filter").value="all"),On(),xn()),typeof jumpToSetting=="function"?jumpToSetting("feedback",
D):(D.scrollIntoView({behavior:"smooth",block:"center"}),D.classList.add("settings-jump-highlight"),
setTimeout(()=>D.classList.remove("settings-jump-highlight"),2e3)),!0):!1},"reveal");if(_())return;const T=get(
"settings-modal");!(T&&(T.classList.contains("modal-open")||T.classList.contains("modal-prep")))&&typeof window.
openSettingsModal=="function"&&window.openSettingsModal();let M=0;const $=setInterval(()=>{M++,(_()||
M>=40)&&clearInterval($)},150)}r(qi,"openFeedbackById"),get("fb-submit").onclick=async()=>{const u=get(
"fb-title").value.trim(),f=get("fb-message").value.trim();if(!f){showToast("\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u5185\u5BB9\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}const h=r(D=>{try{window.ActivityLog&&window.ActivityLog.log("change",{tab:"feedb\
ack",state:D})}catch{}},"logFeedback"),v={title:u,message:f,client:"web",version:window.CHAT_CONFIG&&
window.CHAT_CONFIG.appVersion||""},_=get("fb-attach-logs"),T=_&&_.checked&&window.ActivityLog?window.
ActivityLog.feedbackPayload():null;T&&(v.client_logs=T);const A=get("fb-attach-chat"),M=!!(A&&A.checked);
if(M&&!currentThreadId){showToast("\u30B3\u30D4\u30FC\u3092\u9001\u4FE1\u3059\u308B\u30C1\u30E3\u30C3\u30C8\u304C\u958B\u304B\u308C\u3066\u3044\u307E\u305B\u3093",
"error",!0);return}M&&(v.chat_copy=window.ActivityLog?window.ActivityLog.chatCopyPayload(currentThreadId):
{client:"web",thread_id:String(currentThreadId)});const $=typeof window.showTopProgress=="function"?
window.showTopProgress("\u9001\u4FE1\u5185\u5BB9\u3092\u6E96\u5099\u3057\u3066\u3044\u307E\u3059"):null;
$==null||$.set(8,"\u9001\u4FE1\u5185\u5BB9\u3092\u6E96\u5099\u3057\u3066\u3044\u307E\u3059"),h("star\
t");try{$==null||$.set(22,"\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u3092\u9001\u4FE1\u3057\u3066\u3044\u307E\u3059"),
$==null||$.ramp(58,"\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u3092\u9001\u4FE1\u3057\u3066\u3044\u307E\u3059");
const D=await apiFetch("/api/feedback",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.
stringify(v)}),G=D.ok?await D.clone().json().catch(()=>({})):{};$==null||$.set(D.ok?62:92,D.ok?"\u30D5\u30A3\u30FC\u30C9\
\u30D0\u30C3\u30AF\u3092\u53D7\u3051\u4ED8\u3051\u307E\u3057\u305F":"\u9001\u4FE1\u7D50\u679C\u3092\u78BA\u8A8D\u3057\u3066\u3044\u307E\u3059");
const ne=hi.files(),oe={count:ne.length,saved:!0};D.ok&&oe.count&&($==null||$.set(68,`\u753B\u50CF\u3092\u9001\u4FE1\u3057\u3066\u3044\u307E\u3059\uFF08${oe.
count}\u679A\uFF09`),$==null||$.ramp(90,`\u753B\u50CF\u3092\u9001\u4FE1\u3057\u3066\u3044\u307E\u3059\uFF08${oe.
count}\u679A\uFF09`),oe.saved=await gi(`/api/feedback/${G.public_id}/images`,ne)),$==null||$.set(92,
"\u9001\u4FE1\u7D50\u679C\u3092\u78BA\u8A8D\u3057\u3066\u3044\u307E\u3059");const pe=D.ok&&G.public_id?
G:null;if(!(window.ActivityLog?await window.ActivityLog.reportFeedback(D,T,M,oe,pe?()=>qi(pe.public_id):
null):D.ok)){h("error"),$==null||$.fail("\u9001\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F");return}
h("done"),$==null||$.done("\u9001\u4FE1\u3057\u307E\u3057\u305F"),get("fb-title").value="",get("fb-m\
essage").value="",hi.clear(),A&&(A.checked=!1),_&&(_.checked=!0),mn()}catch{h("error"),$==null||$.fail(
"\u9001\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F"),showToast("\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u306E\u9001\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}};async function bi(u){if(!confirm(`\u3053\u306E\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u3092\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F
\u4E00\u7DD2\u306B\u9001\u4FE1\u3057\u305F\u64CD\u4F5C\u30ED\u30B0\u3068\u30C1\u30E3\u30C3\u30C8\u306E\u30B3\u30D4\u30FC\u3082\u524A\u9664\u3055\u308C\u307E\u3059\u3002`))
return;if(!(await apiFetch(`/api/feedback/${u}`,{method:"DELETE"})).ok){showToast("\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u3092\u524A\u9664\u3067\u304D\u307E\u305B\u3093\u3067\u3057\
\u305F","error",!0);return}showToast("\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u3092\u524A\u9664\u3057\u307E\u3057\u305F",
"success"),mn()}r(bi,"deleteFeedback");const Ui="\u4FDD\u5B58\u671F\u9593\u5185\u306E\u64CD\u4F5C\u30ED\u30B0\u3092\u4E00\u7DD2\u306B\u9001\u4FE1\u3059\u308B";
let Yn=[];function yi(u,f){const h=u.replies||[];return h.length?`<div class="fb-replies mt-2 space-\
y-2 border-l-2 border-gray-700 pl-2">${h.map(v=>{const _=v.role==="admin"?f&&v.author?`\u7BA1\u7406\u8005 (${v.
author})`:"\u7BA1\u7406\u8005":f?"\u9001\u4FE1\u8005":"\u3042\u306A\u305F",T=f?[v.log_file&&`\u64CD\u4F5C\u30ED\u30B0: ${v.
log_file}`,v.chat_file&&`\u30C1\u30E3\u30C3\u30C8\u306E\u30B3\u30D4\u30FC: ${v.chat_file}`,v.image_dir&&
`\u6DFB\u4ED8\u753B\u50CF\uFF08${v.image_count}\u679A\uFF09: ${v.image_dir}`]:[v.image_count&&`\u6DFB\u4ED8\u753B\u50CF:\
 ${v.image_count}\u679A`];return`<div class="text-[11px]"><div class="text-gray-400">${escapeHtml(_)}\
 / ${escapeHtml(v.created_at||"")}</div><div class="text-sm whitespace-pre-wrap ${v.role==="admin"?"\
text-green-300":"text-gray-200"}">${escapeHtml(v.message)}</div>${T.filter(Boolean).map(A=>`<div cla\
ss="${f?"text-amber-300":"text-gray-400"}">${escapeHtml(A)}</div>`).join("")}</div>`}).join("")}</di\
v>`:""}r(yi,"feedbackRepliesHtml");function vi(){return`<div class="fb-reply-form mt-2 space-y-2">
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
                            <span class="block text-xs font-bold text-white">${Ui}</span>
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
                </div>`}r(vi,"feedbackReplyFormHtml");function wi(u,f){const h=f.querySelector(".fb-\
reply-form");if(!h)return;const v=h.querySelector(".fb-reply-logs"),_=h.querySelector(".fb-reply-log\
s-note"),T=!!(window.ActivityLog&&window.ActivityLog.canAttach());v.disabled=!T,_.textContent=T?"\u30C1\u30A7\u30C3\
\u30AF\u3057\u305F\u3068\u304D\u3060\u3051\u3001\u300C\u30ED\u30B0\u306E\u53CE\u96C6\u3092\u5F37\u5316\u300D\u3067\u8A18\u9332\u3057\u305F\u4FDD\u5B58\u671F\u9593\u5185\u306E\u30ED\u30B0\u3092\u8FD4\u4FE1\u3068\u4E00\u7DD2\u306B\u9001\u4FE1\u3057\u307E\u3059\u3002":
"\u300C\u30ED\u30B0\u306E\u53CE\u96C6\u3092\u5F37\u5316\u300D\u304C\u30AA\u30D5\u306E\u305F\u3081\u3001\u30ED\u30B0\u306F\u9001\u4FE1\u3067\u304D\u307E\u305B\u3093\u3002";
const A=fi(h.querySelector(".fb-reply-images-add"),h.querySelector(".fb-reply-images-input"),h.querySelector(
".fb-reply-images-list"));Yn.push(A);const M=h.querySelector(".fb-reply-send");M.onclick=async()=>{const $=h.
querySelector(".fb-reply-message").value.trim();if(!$){showToast("\u8FD4\u4FE1\u5185\u5BB9\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}const D={message:$,client:"web",version:window.CHAT_CONFIG&&window.CHAT_CONFIG.appVersion||
""},G=v.checked&&window.ActivityLog?window.ActivityLog.feedbackPayload():null;G&&(D.client_logs=G);const ne=h.
querySelector(".fb-reply-chat").checked;if(ne&&!currentThreadId){showToast("\u30B3\u30D4\u30FC\u3092\u9001\u4FE1\u3059\u308B\u30C1\u30E3\u30C3\u30C8\u304C\u958B\u304B\u308C\u3066\u3044\u307E\u305B\u3093",
"error",!0);return}ne&&(D.chat_copy=window.ActivityLog?window.ActivityLog.chatCopyPayload(currentThreadId):
{client:"web",thread_id:String(currentThreadId)});const oe=A.files();M.disabled=!0;try{const pe=await apiFetch(
`/api/feedback/${u.public_id}/replies`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.
stringify(D)}),ie=await pe.json().catch(()=>({}));if(!pe.ok){showToast(ie.error||"\u8FD4\u4FE1\u3092\u9001\u4FE1\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F",
"error",!0);return}const he=!oe.length||await gi(`/api/feedback/${u.public_id}/replies/${ie.reply_id}\
/images`,oe),se=[];if(G&&ie.logs_saved===!1&&se.push("\u30ED\u30B0"),he||se.push("\u753B\u50CF"),ne&&
ie.chat_copy_saved!==!0&&se.push("\u30C1\u30E3\u30C3\u30C8\u306E\u30B3\u30D4\u30FC"),se.length)showToast(
`\u8FD4\u4FE1\u3092\u9001\u4FE1\u3057\u307E\u3057\u305F\uFF08${se.join("\u3068")}\u306F\u4FDD\u5B58\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\uFF09`,
"error",!0);else{const Le=["\u8FD4\u4FE1"];ne&&Le.push("\u30C1\u30E3\u30C3\u30C8\u306E\u30B3\u30D4\u30FC"),
G&&Le.push(`\u4FDD\u5B58\u671F\u9593\u5185\u306E\u30ED\u30B0\uFF08${typeof ie.logs_count=="number"?ie.
logs_count:G.entries.length}\u4EF6\uFF09`),oe.length&&Le.push(`\u753B\u50CF\uFF08${oe.length}\u679A\uFF09`),
showToast(Le.join(Le.length>2?"\u3001":"\u3068")+"\u3092\u9001\u4FE1\u3057\u307E\u3057\u305F","succe\
ss")}mn()}finally{M.disabled=!1}}}r(wi,"bindFeedbackReply");let Ht=[],pn=!1;const Gi="\u6DFB\u4ED8\u3057\u305F\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u4E00\u89A7\u3068\
\u95A2\u9023\u753B\u50CF\u306E\u5185\u5BB9\u3092\u78BA\u8A8D\u3057\u3001\u5168\u4F53\u306E\u6982\u8981\u3001\u4E3B\u306A\u8981\u671B\u30FB\u4E0D\u5177\u5408\u306E\u50BE\u5411\u3001\u512A\u5148\u5EA6\u3084\u5BFE\u5FDC\u72B6\u6CC1\u304C\u5206\u304B\u308B\u3088\u3046\u306B\u8981\u7D04\u3057\u3066\u304F\u3060\u3055\u3044\u3002",
Vi="\u6DFB\u4ED8\u3057\u305F\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u4E00\u89A7\u306E\u5185\u5BB9\u3092\u78BA\u8A8D\u3057\u3001\u5168\u4F53\u306E\u6982\u8981\u3001\u4E3B\u306A\u8981\u671B\u30FB\u4E0D\u5177\u5408\u306E\u50BE\u5411\u3001\u512A\u5148\u5EA6\u3084\u5BFE\u5FDC\u72B6\u6CC1\u304C\u5206\u304B\u308B\u3088\u3046\u306B\u8981\u7D04\u3057\u3066\u304F\u3060\u3055\u3044\u3002";
function zi(u,f){const h=[u.public_id||"",u.title||"",u.message||"",u.status||"",u.status==="resolve\
d_unreleased"?"resolved\uFF08non-released\uFF09":"",u.created_at||""];return f&&(u.agent_name&&h.push(
`agent:${u.agent_name}`),u.handled_by&&h.push(u.handled_by),u.user_id!==void 0&&u.user_id!==null&&h.
push(`user:${u.user_id}`)),(u.replies||[]).forEach(v=>{h.push(v.message||""),f&&v.author&&h.push(v.author)}),
h.join(`
`).toLowerCase()}r(zi,"feedbackSearchHaystack");function Qn(u,f,h){const v=String(f||"").trim().toLowerCase().
split(/\s+/).filter(Boolean);if(!v.length)return!0;const _=zi(u,h);return v.every(T=>_.includes(T))}
r(Qn,"feedbackMatchesQuery");function xi(u,f){const h=u.status||"new";return f==="all"||(f==="unreso\
lved"?["new","in_review","replied"].includes(h):h===f)}r(xi,"feedbackMatchesStatus");function On(){const u=get(
"fb-list"),f=get("fb-empty"),h=get("fb-summarize-btn");if(!u)return;const v=get("fb-search")?get("fb\
-search").value:"",_=typeof Ht!="undefined"&&Array.isArray(Ht)?Ht:[],T=new Map(_.map($=>[String($.public_id||
$.id||""),$]));let A=0;u.querySelectorAll("[data-feedback-id]").forEach($=>{const D=T.get($.dataset.
feedbackId||""),G=!D||Qn(D,v,!1);$.hidden=!G,G&&A++});const M=typeof pn!="undefined"&&pn;f&&f.classList.
toggle("hidden",M||A!==0),h&&(h.disabled=A===0)}r(On,"filterUserFeedback");function xn(){const u=get(
"fb-admin-list"),f=get("fb-admin-empty"),h=get("fb-admin-summarize-btn");if(!u)return;const v=get("f\
b-admin-status-filter")?get("fb-admin-status-filter").value:"all",_=get("fb-admin-search")?get("fb-a\
dmin-search").value:"",T=typeof Ht!="undefined"&&Array.isArray(Ht)?Ht:[],A=new Map(T.map($=>[String(
$.public_id||$.id||""),$]));let M=0;u.querySelectorAll("[data-feedback-status]").forEach($=>{const D=A.
get($.dataset.feedbackId||""),G=D?xi(D,v):v==="all"||(v==="unresolved"?["new","in_review","replied"].
includes($.dataset.feedbackStatus):$.dataset.feedbackStatus===v),ne=!D||Qn(D,_,!0),oe=G&&ne;$.hidden=
!oe,oe&&M++}),f&&f.classList.toggle("hidden",M!==0),h&&(h.disabled=M===0)}r(xn,"filterAdminFeedback");
function Wi(u,f){const h=[`# \u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u4E00\u89A7\uFF08${u.length}\
\u4EF6\uFF09`,""];return u.forEach((v,_)=>{const T=String(v.public_id||v.id||""),A=v.status==="resol\
ved_unreleased"?"resolved\uFF08non-released\uFF09":v.status||"new";h.push(`## ${_+1}. ${v.title||"No\
 Title"}`),h.push(`- ID: ${T}`),h.push(`- \u30B9\u30C6\u30FC\u30BF\u30B9: ${A}`),v.created_at&&h.push(
`- \u4F5C\u6210\u65E5\u6642: ${v.created_at}`);const M=Array.isArray(v.images)?v.images:[];M.length&&
h.push(`- \u6DFB\u4ED8\u753B\u50CF: ${M.map(D=>`feedback_${T}_${D}`).join(", ")}`),h.push("","### \u672C\u6587",
String(v.message||""),"");const $=Array.isArray(v.replies)?v.replies:[];$.length&&(h.push("### \u8FD4\u4FE1",
""),$.forEach((D,G)=>{const ne=D.role==="admin"?f&&D.author?`\u7BA1\u7406\u8005 (${D.author})`:"\u7BA1\u7406\u8005":
f?"\u9001\u4FE1\u8005":"\u3042\u306A\u305F";h.push(`#### \u8FD4\u4FE1 ${G+1}\uFF08${ne}${D.created_at?
` / ${D.created_at}`:""}\uFF09`);const oe=Array.isArray(D.images)?D.images:[];oe.length&&h.push(`- \u6DFB\
\u4ED8\u753B\u50CF: ${oe.map(pe=>`feedback_${T}_reply_${D.id}_${pe}`).join(", ")}`),h.push("",String(
D.message||""),"")}))}),h.join(`
`)}r(Wi,"buildFeedbackSummaryMarkdown");function Ji(u){const f=String(u||"").split(".").pop().toLowerCase();
return f==="png"?"image/png":f==="jpg"||f==="jpeg"?"image/jpeg":f==="webp"?"image/webp":f==="gif"?"i\
mage/gif":"application/octet-stream"}r(Ji,"feedbackImageMimeFromName");async function ki(u,f){const h=u&&
get("fb-admin-status-filter")?get("fb-admin-status-filter").value:"all",v=u?get("fb-admin-search")?get(
"fb-admin-search").value:"":get("fb-search")?get("fb-search").value:"",T=(typeof Ht!="undefined"&&Array.
isArray(Ht)?Ht:[]).filter(M=>(!u||xi(M,h))&&Qn(M,v,u));if(!T.length){showToast("\u8981\u7D04\u5BFE\u8C61\u306E\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u304C\u3042\u308A\u307E\u305B\u3093",
"error",!0);return}const A=f?f.innerHTML:"";f&&(f.disabled=!0,f.innerHTML='<i class="fas fa-spinner \
fa-spin mr-1"></i>\u6E96\u5099\u4E2D...');try{const M=new Date,$=r(ge=>String(ge).padStart(2,"0"),"p\
ad"),D=`${M.getFullYear()}${$(M.getMonth()+1)}${$(M.getDate())}_${$(M.getHours())}${$(M.getMinutes())}${$(
M.getSeconds())}`,G=Wi(T,u),ne=new File([G],`feedback_summary_${D}.md`,{type:"text/markdown;charset=\
utf-8",lastModified:Date.now()}),oe=[];T.forEach(ge=>{const _e=String(ge.public_id||ge.id||"");_e&&((Array.
isArray(ge.images)?ge.images:[]).forEach(ce=>{oe.push({url:`/api/feedback/${encodeURIComponent(_e)}/\
images/${encodeURIComponent(ce)}`,filename:`feedback_${_e}_${ce}`})}),(Array.isArray(ge.replies)?ge.
replies:[]).forEach(ce=>{!ce||!ce.id||(Array.isArray(ce.images)?ce.images:[]).forEach(xe=>{oe.push({
url:`/api/feedback/${encodeURIComponent(_e)}/replies/${encodeURIComponent(ce.id)}/images/${encodeURIComponent(
xe)}`,filename:`feedback_${_e}_reply_${ce.id}_${xe}`})})}))});const pe=[];let ie=0;for(const ge of oe)
try{const _e=await apiFetch(ge.url);if(!_e.ok){ie++;continue}const ce=_e.headers?_e.headers.get("con\
tent-type"):null,xe=ce&&ce.startsWith("image/")?ce:Ji(ge.filename),Fe=await _e.arrayBuffer();pe.push(
new File([Fe],ge.filename,{type:xe,lastModified:Date.now()}))}catch{ie++}const he=pe.length?Gi:Vi,se=get(
"prompt-input");if(se){const ge=se.value||"";se.value=ge.trim()?`${ge.trimEnd()}

${he}`:he,se.dispatchEvent(new Event("input",{bubbles:!0}))}typeof lt=="function"&&lt();const Le=[ne,
...pe];if(await handleFiles(Le,{openModal:!1}),se)try{se.focus()}catch{}const le=pe.length?`\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\uFF08${T.
length}\u4EF6\u30FB\u753B\u50CF${pe.length}\u679A\uFF09`:`\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\uFF08${T.
length}\u4EF6\uFF09`;ie>0?showToast(`${le}\u3092\u30C1\u30E3\u30C3\u30C8\u306B\u6DFB\u4ED8\u3057\u307E\u3057\u305F\uFF08\u753B\u50CF${ie}\
\u679A\u306E\u53D6\u5F97\u306B\u5931\u6557\uFF09\u3002\u5185\u5BB9\u3092\u78BA\u8A8D\u3057\u3066\u9001\u4FE1\u3057\u3066\u304F\u3060\u3055\u3044\u3002`,
"info"):showToast(`${le}\u3092\u30C1\u30E3\u30C3\u30C8\u306B\u6DFB\u4ED8\u3057\u307E\u3057\u305F\u3002\u5185\u5BB9\u3092\u78BA\u8A8D\u3057\u3066\u9001\u4FE1\u3057\u3066\u304F\u3060\u3055\u3044\u3002`,
"success")}catch(M){console.error("[FeedbackSummary] failed:",M),showToast("\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u306E\u8981\u7D04\u6E96\u5099\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}finally{f&&(f.innerHTML=A,f.disabled=!1),On(),xn()}}r(ki,"prepareFeedbackSummaryInChat"),
get("fb-search")&&(get("fb-search").oninput=On),get("fb-summarize-btn")&&(get("fb-summarize-btn").onclick=
()=>ki(!1,get("fb-summarize-btn"))),get("fb-admin-status-filter")&&(get("fb-admin-status-filter").onchange=
xn),get("fb-admin-search")&&(get("fb-admin-search").oninput=xn),get("fb-admin-summarize-btn")&&(get(
"fb-admin-summarize-btn").onclick=()=>ki(!0,get("fb-admin-summarize-btn")));let Zn=0,_i=!1;function Si(u,f=3){
const h=[{meta:52,title:68,body1:96,body2:74},{meta:46,title:60,body1:92,body2:64},{meta:58,title:74,
body1:98,body2:80}];return Array.from({length:f},(v,_)=>{const T=h[_%h.length],A=u?'<div class="fb-s\
keleton-actions"><div class="fb-skeleton-pill fb-skeleton-shimmer" style="width:6rem"></div><div cla\
ss="fb-skeleton-pill fb-skeleton-shimmer" style="width:4.5rem"></div><div class="fb-skeleton-pill fb\
-skeleton-shimmer" style="width:3rem"></div></div>':'<div class="fb-skeleton-line fb-skeleton-meta f\
b-skeleton-shimmer" style="width:28%"></div>';return`<div class="fb-skeleton-item" aria-hidden="true\
"><div class="fb-skeleton-line fb-skeleton-meta fb-skeleton-shimmer" style="width:${T.meta}%"></div>\
<div class="fb-skeleton-line fb-skeleton-title fb-skeleton-shimmer" style="width:${T.title}%"></div>\
<div class="fb-skeleton-line fb-skeleton-body fb-skeleton-shimmer" style="width:${T.body1}%"></div><\
div class="fb-skeleton-line fb-skeleton-body fb-skeleton-shimmer" style="width:${T.body2}%"></div>${A}\
</div>`}).join("")}r(Si,"buildFeedbackSkeletonHtml");function Ki(){const u=get("fb-list"),f=get("fb-\
empty"),h=get("fb-summarize-btn"),v=get("fb-admin-panel"),_=get("fb-admin-list"),T=get("fb-admin-emp\
ty"),A=get("fb-admin-summarize-btn");pn||!!(v&&!v.classList.contains("hidden"))?(T&&T.classList.add(
"hidden"),A&&(A.disabled=!0),_&&(_.setAttribute("aria-busy","true"),_.innerHTML=Si(!0)),f&&f.classList.
add("hidden")):(f&&f.classList.add("hidden"),h&&(h.disabled=!0),u&&(u.setAttribute("aria-busy","true"),
u.innerHTML=Si(!1)))}r(Ki,"renderFeedbackLoadingSkeleton");function Xi(u){if(!u)return;u.innerHTML="";
const f=document.createElement("div");f.className="p-2 rounded border border-gray-700 bg-gray-800/50\
 flex items-center justify-between gap-2 text-xs text-gray-300";const h=document.createElement("span");
h.textContent="\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u4E00\u89A7\u306E\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002";
const v=document.createElement("button");v.type="button",v.className="bg-gray-700 hover:bg-gray-600 \
text-white px-2 py-1 rounded text-xs shrink-0",v.textContent="\u518D\u8AAD\u307F\u8FBC\u307F",v.onclick=
()=>mn(),f.appendChild(h),f.appendChild(v),u.appendChild(f)}r(Xi,"renderFeedbackLoadError");async function mn(){
const u=++Zn,f=get("fb-list"),h=get("fb-admin-panel"),v=get("fb-admin-list"),_=!_i||(!f||!f.querySelector(
"[data-feedback-id]"))&&(!v||!v.querySelector("[data-feedback-id]"));_?Ki():(f&&f.setAttribute("aria\
-busy","true"),v&&v.setAttribute("aria-busy","true"));let T;try{const M=await apiFetch("/api/feedbac\
k?all=1");if(!M.ok)throw new Error(`HTTP ${M.status}`);T=await M.json()}catch(M){if(u!==Zn)return;if(console.
error("[feedback] load failed",M&&M.message?M.message:M),f&&f.setAttribute("aria-busy","false"),v&&v.
setAttribute("aria-busy","false"),_){const $=pn||!!(h&&!h.classList.contains("hidden"));Xi($?v:f)}return}
if(u!==Zn)return;Yn.forEach(M=>M.clear()),Yn=[],Ht=Array.isArray(T.items)?T.items:[],pn=!!T.is_admin,
_i=!0;const A=get("fb-mine-controls");A&&A.classList.toggle("hidden",pn),f&&(f.setAttribute("aria-bu\
sy","false"),f.innerHTML="",(T.items||[]).filter(M=>!T.is_admin||M.user_id===void 0||M.user_id===null||
!0).forEach(M=>{if(T.is_admin)return;const $=document.createElement("div");$.className="p-2 rounded \
border border-gray-700 bg-gray-800/50",M.public_id?$.dataset.feedbackId=String(M.public_id):M.id!==void 0&&
M.id!==null&&($.dataset.feedbackId=String(M.id)),$.innerHTML=`<div class="text-[11px] text-gray-400"\
>ID: <span class="select-all font-mono">${escapeHtml(M.public_id||"")}</span> / ${M.created_at}</div\
><div class="font-bold text-sm">${escapeHtml(M.title||"No Title")}</div><div class="text-sm whitespa\
ce-pre-wrap">${escapeHtml(M.message)}</div><div class="text-[11px] text-gray-400 mt-1">Status: ${escapeHtml(
M.status==="resolved_unreleased"?"resolved\uFF08non-released\uFF09":M.status)}</div>${M.image_count?
`<div class="text-[11px] text-gray-400 mt-1">\u6DFB\u4ED8\u753B\u50CF: ${M.image_count}\u679A</div>`:
""}${yi(M,!1)}${vi()}<div class="mt-2"><button type="button" class="fb-delete bg-red-700 hover:bg-re\
d-600 text-white px-2 py-1 rounded text-[10px]">\u524A\u9664</button></div>`;const D=$.querySelector(
".fb-delete");D&&(D.onclick=()=>bi(M.public_id)),wi(M,$),f.appendChild($)})),On(),h&&v&&(v.setAttribute(
"aria-busy","false"),T.is_admin?(h.classList.remove("hidden"),v.innerHTML="",(T.items||[]).forEach(M=>{
const $=document.createElement("div");$.className="p-2 rounded border border-gray-700 bg-gray-800/50\
 space-y-2",$.dataset.feedbackStatus=M.status||"new",M.public_id?$.dataset.feedbackId=String(M.public_id):
M.id!==void 0&&M.id!==null&&($.dataset.feedbackId=String(M.id)),$.innerHTML=`
                                <div class="text-[11px] text-gray-400">ID: <span class="select-all f\
ont-mono">${escapeHtml(M.public_id||"")}</span> / ${M.agent_name?`agent:${escapeHtml(M.agent_name)}`:
`user:${M.user_id}`} / ${M.created_at}${M.handled_by?` / \u5BFE\u5FDC: ${escapeHtml(M.handled_by)}`:
""}</div>
                                <div class="font-bold text-sm">${escapeHtml(M.title||"No Title")}</d\
iv>
                                <div class="text-sm whitespace-pre-wrap">${escapeHtml(M.message)}</d\
iv>
                                ${[M.log_file&&`\u64CD\u4F5C\u30ED\u30B0: ${M.log_file}`,M.chat_file&&
`\u30C1\u30E3\u30C3\u30C8\u306E\u30B3\u30D4\u30FC: ${M.chat_file}`,M.image_dir&&`\u6DFB\u4ED8\u753B\u50CF\uFF08${M.
image_count}\u679A\uFF09: ${M.image_dir}`].filter(Boolean).map(oe=>`<div class="text-[11px] text-amb\
er-300">${escapeHtml(oe)}</div>`).join("")}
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
                                ${yi(M,!0)}
                                ${vi()}
                            `;const D=$.querySelector(".fb-status");D&&(D.value=M.status||"new");const G=$.
querySelector(".fb-save");G&&(G.onclick=async()=>{const oe=D?D.value:"new";await apiFetch(`/api/feed\
back/${M.public_id}/update`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(
{status:oe})}),mn()});const ne=$.querySelector(".fb-delete");ne&&(ne.onclick=()=>bi(M.public_id)),wi(
M,$),v.appendChild($)}),xn()):h.classList.add("hidden"))}r(mn,"loadFeedback"),window.setupTOTP=async()=>{
const f=await(await apiFetch("/api/2fa/totp/setup",{method:"POST"})).json();get("totp-qr").src=f.qr_image,
get("totp-secret-disp").innerText=f.secret,get("totp-setup-area").classList.remove("hidden")},window.
enableTOTP=async()=>{const u=get("totp-verify-code").value;if(!u)return;(await apiFetch("/api/2fa/to\
tp/enable",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({code:u})})).
ok?(showToast("TOTP\u304C\u6709\u52B9\u306B\u306A\u308A\u307E\u3057\u305F","success"),get("totp-setu\
p-area").classList.add("hidden"),get("totp-verify-code").value="",openSettingsModal()):showToast("\u8A8D\u8A3C\
\u30B3\u30FC\u30C9\u304C\u6B63\u3057\u304F\u3042\u308A\u307E\u305B\u3093","error",!0)},window.registerWebAuthn=
async()=>{const u=get("register-webauthn-btn"),f=get("webauthn-name"),h=f?String(f.value||"").trim():
"";try{u&&(u.disabled=!0);const v=await apiFetch("/api/2fa/webauthn/register/options",{method:"POST"}),
_=await v.json();if(!v.ok){showToast(_.error||"\u30D1\u30B9\u30AD\u30FC\u767B\u9332\u306E\u6E96\u5099\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0);return}const A=await(await ensureWebAuthnJson()).create({publicKey:_}),M=await apiFetch(
"/api/2fa/webauthn/register/verify",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.
stringify(Object.assign({},A,{name:h}))}),$=await M.json().catch(()=>({}));M.ok?(f&&(f.value=""),showToast(
"\u30D1\u30B9\u30AD\u30FC\u3092\u767B\u9332\u3057\u307E\u3057\u305F","success"),openSettingsModal()):
showToast($.error||"\u30D1\u30B9\u30AD\u30FC\u767B\u9332\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}catch(v){showToast(`WebAuthn Error: ${v}`,"error",!0)}finally{u&&(u.disabled=!1)}},window.
removeWebAuthnCredential=async u=>{if(!u||!confirm("\u3053\u306E\u30D1\u30B9\u30AD\u30FC\u3092\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F"))
return;const f=await apiFetch("/api/2fa/webauthn/remove",{method:"POST",headers:{"Content-Type":"app\
lication/json"},body:JSON.stringify({id:u})}),h=await f.json().catch(()=>({}));if(f.ok){showToast("\u30D1\
\u30B9\u30AD\u30FC\u3092\u524A\u9664\u3057\u307E\u3057\u305F","success"),openSettingsModal();return}
showToast(h.error||"\u30D1\u30B9\u30AD\u30FC\u524A\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)},get("delete-account-btn")&&(get("delete-account-btn").onclick=async()=>{if(!confirm(`\u672C\u5F53\
\u306B\u30A2\u30AB\u30A6\u30F3\u30C8\u3092\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F
\u3053\u306E\u64CD\u4F5C\u306F\u53D6\u308A\u6D88\u305B\u307E\u305B\u3093\u3002`))return;let u;try{u=
await apiFetch(CHAT_CONFIG.urls.deleteAccount,{method:"POST"})}catch{showToast("\u901A\u4FE1\u30A8\u30E9\u30FC\u304C\u767A\u751F\u3057\u307E\u3057\u305F\u3002\u6642\u9593\u3092\u304A\u3044\u3066\u518D\
\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044\u3002","error",!0);return}if(u.ok){location.href="/";
return}let f={};try{f=await u.json()}catch{}if(f&&f.error==="turnstile_required"){showToast("\u30A2\u30AB\u30A6\u30F3\u30C8\u3092\u524A\
\u9664\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\u3002\u3057\u3070\u3089\u304F\u5F85\u3063\u3066\u304B\u3089\u518D\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044\u3002",
"error",!0);return}showToast(f.error||"\u30A2\u30AB\u30A6\u30F3\u30C8\u3092\u524A\u9664\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\u3002\u6642\u9593\u3092\u304A\u3044\u3066\u518D\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044\u3002",
"error",!0)}),get("prompt-input").onkeydown=u=>{if(u.isComposing)return;const f=get("prompt-input");
if(slashSuggestionsVisible){const h=get("slash-command-suggestions");if(u.key==="ArrowDown"){u.preventDefault(),
slashSelectedIndex=Math.min(slashSelectedIndex+1,visibleSlashCommands(lastSlashFilter||"").length-1),
showSlashCommandSuggestions(slashCommandSuggestionFilter(extractSlashCommandToken(f.value),f.value));
return}if(u.key==="ArrowUp"){u.preventDefault(),slashSelectedIndex=Math.max(slashSelectedIndex-1,0),
showSlashCommandSuggestions(slashCommandSuggestionFilter(extractSlashCommandToken(f.value),f.value));
return}if(u.key==="Enter"){u.preventDefault();const v=visibleSlashCommands(slashCommandSuggestionFilter(
extractSlashCommandToken(f.value),f.value));v[slashSelectedIndex]?selectSlashCommand(v[slashSelectedIndex].
id):v.length>0&&selectSlashCommand(v[0].id);return}if(u.key==="Escape"){u.preventDefault(),hideSlashCommandSuggestions();
return}}if(skillSuggestionsVisible){const h=f.value.trim();if(u.key==="ArrowDown"){u.preventDefault(),
skillSelectedIndex=skillSelectedIndex+1,showSkillSuggestions(h.substring(1));return}if(u.key==="Arro\
wUp"){u.preventDefault(),skillSelectedIndex=Math.max(skillSelectedIndex-1,0),showSkillSuggestions(h.
substring(1));return}if(u.key==="Enter"){u.preventDefault();const v=h.substring(1).toLowerCase(),_=loadedSkills.
filter(T=>T.name.toLowerCase().includes(v)||T.description&&T.description.toLowerCase().includes(v));
_[skillSelectedIndex]?selectSkillSuggestion(_[skillSelectedIndex]):_.length>0&&selectSkillSuggestion(
_[0]);return}if(u.key==="Escape"){u.preventDefault(),hideSkillSuggestions();return}}if(u.key==="Esca\
pe"&&pendingSlashCommand){u.preventDefault(),hidePendingSlashCommandIndicator();return}if(u.key==="E\
scape"&&Yt){u.preventDefault(),Nn(!1,{focus:!0});return}u.key==="ArrowUp"&&(f.selectionStart===0||u.
ctrlKey)?promptHistory.length>0&&(historyIndex===-1&&(tempPrompt=f.value),historyIndex<promptHistory.
length-1&&(u.preventDefault(),historyIndex++,f.value=promptHistory[historyIndex],f.dispatchEvent(new Event(
"input")))):u.key==="ArrowDown"&&(f.selectionEnd===f.value.length||u.ctrlKey)&&historyIndex>-1&&(u.preventDefault(),
historyIndex--,historyIndex===-1?f.value=tempPrompt:f.value=promptHistory[historyIndex],f.dispatchEvent(
new Event("input"))),enterToSend?u.key==="Enter"&&!u.shiftKey&&(u.preventDefault(),sendMessage()):(u.
metaKey||u.ctrlKey)&&u.key==="Enter"&&(u.preventDefault(),sendMessage())};let Yt=!1,kn=null,_n=0;function Yi(){
try{return!!(window.matchMedia&&window.matchMedia("(prefers-reduced-motion: reduce)").matches)}catch{
return!1}}r(Yi,"prefersReducedPromptMotion");function Ci(u){const f=get("prompt-expand-btn");if(!f)return;
const h=u?"\u5165\u529B\u6B04\u3092\u5143\u306B\u623B\u3059":"\u5165\u529B\u6B04\u3092\u62E1\u5927";
f.setAttribute("aria-expanded",u?"true":"false"),f.setAttribute("title",h),f.setAttribute("aria-labe\
l",h);const v=f.querySelector("i");v&&(v.classList.toggle("fa-expand-alt",!u),v.classList.toggle("fa\
-compress-alt",u))}r(Ci,"syncPromptExpandButton");function Nn(u,{focus:f=!1,immediate:h=!1}={}){const v=!!u,
_=document.body,T=get("prompt-expand-backdrop"),A=get("prompt-input");kn!==null&&(clearTimeout(kn),kn=
null),_n&&(cancelAnimationFrame(_n),_n=0);const M=!!(h||Yi());if(v){if(Yt=!0,Ci(!0),T&&(T.classList.
remove("hidden"),T.setAttribute("aria-hidden","false")),_){_.classList.remove("prompt-expanded-closi\
ng");const G=_.classList.contains("prompt-expanded");G||(_.classList.remove("prompt-expanded-open"),
_.classList.add("prompt-expanded")),M||G?_.classList.add("prompt-expanded-open"):(_.offsetWidth,_n=requestAnimationFrame(
()=>{_n=0,Yt&&document.body&&document.body.classList.add("prompt-expanded-open")}))}if(A&&(A.style.height=
"",f))try{A.focus()}catch{}return}const $=Yt||!!(_&&_.classList.contains("prompt-expanded"));Yt=!1,Ci(
!1);const D=r(()=>{document.body&&document.body.classList.remove("prompt-expanded","prompt-expanded-\
open","prompt-expanded-closing");const G=get("prompt-expand-backdrop");G&&(G.classList.add("hidden"),
G.setAttribute("aria-hidden","true"));const ne=get("prompt-input");if(ne&&(ne.style.height="auto",ne.
style.height=ne.scrollHeight+"px",f))try{ne.focus()}catch{}},"finishClose");if(!$||M){D();return}_&&
(_.classList.remove("prompt-expanded-open"),_.classList.add("prompt-expanded-closing")),kn=setTimeout(
()=>{kn=null,D()},220)}r(Nn,"setPromptExpanded"),window.setPromptExpanded=Nn;const ei=get("prompt-ex\
pand-btn");ei&&(ei.addEventListener("mousedown",u=>{u.preventDefault()}),ei.addEventListener("click",
()=>{Nn(!Yt,{focus:!0})}));const Ti=get("prompt-expand-backdrop");if(Ti&&Ti.addEventListener("click",
()=>{Yt&&Nn(!1)}),get("prompt-input")&&(get("prompt-input").addEventListener("input",function(){Yt||
(this.style.height="auto",this.style.height=this.scrollHeight+"px"),schedulePromptTokenEstimate(),codingModeEnabled&&
syncCodingModeUi(!0,{persist:!1});const u=this.value.trim();if(pendingSlashCommand)skillSuggestionsVisible&&
hideSkillSuggestions(),slashSuggestionsVisible&&hideSlashCommandSuggestions(),lastSlashFilter=null;else if(u.
startsWith("@")){const f=u.substring(1);showSkillSuggestions(f),slashSuggestionsVisible&&hideSlashCommandSuggestions(),
lastSlashFilter=null}else if(u.startsWith("/")){const f=slashCommandSuggestionFilter(extractSlashCommandToken(
u),this.value);(!slashSuggestionsVisible||f!==lastSlashFilter)&&(lastSlashFilter=f,showSlashCommandSuggestions(
f)),skillSuggestionsVisible&&hideSkillSuggestions()}else skillSuggestionsVisible&&hideSkillSuggestions(),
slashSuggestionsVisible&&hideSlashCommandSuggestions(),lastSlashFilter=null}),get("prompt-input").addEventListener(
"blur",()=>{setTimeout(()=>{slashSuggestionsVisible&&hideSlashCommandSuggestions(),skillSuggestionsVisible&&
hideSkillSuggestions()},150)})),get("cancel-edit-btn")&&(get("cancel-edit-btn").onclick=cancelEdit),
updatePromptPlaceholder(),aiSettingsConversation.length>0&&(pendingSlashCommand="settings",showPendingSlashCommandIndicator(
"settings")),get("search-box")&&(get("search-box").addEventListener("input",u=>{const f=get("search-\
box");if(f&&isUserInitiatedSearchInput(u))markThreadSearchUserEdited(f);else if(f&&!f.dataset.userEdited){
discardAutofilledThreadSearch("cleared-autofill-search-box-input");return}if(isSettingsModalOpen()){
snapshotSidebarHistory("ignore-search-input-settings-open");return}clearTimeout(searchTimeout),searchTimeout=
setTimeout(()=>{loadThreads(!1)},300)}),hardenThreadSearchInputs()),get("mobile-new-chat-btn")&&(get(
"mobile-new-chat-btn").onclick=()=>startNewChat()),get("sts-mic-btn")&&(get("sts-mic-btn").onclick=()=>{
isStsModel()&&get("mic-btn").click()}),get("sts-cancel-btn")&&(get("sts-cancel-btn").onclick=()=>{isStsModel()&&
ss()}),get("prompt-input")&&get("prompt-input").addEventListener("paste",async u=>{const f=(u.clipboardData||
window.clipboardData).items,h=[];for(let v=0;v<f.length;v++)if(f[v].kind==="file"){const _=f[v].getAsFile();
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
"warning",!0)}catch(u){const f=u&&u.message?u.message:"\u30AF\u30EA\u30C3\u30D7\u30DC\u30FC\u30C9\u306E\u53D6\u308A\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F";
showToast(f,"error",!0)}}),get("rich-paste-prompt")&&get("rich-paste-prompt").addEventListener("inpu\
t",()=>{richPastePromptPreferenceSyncing||queueRichPastePromptPreferenceSave()}),get("rich-paste-use\
-default")&&get("rich-paste-use-default").addEventListener("change",()=>{richPastePromptPreferenceSyncing||
queueRichPastePromptPreferenceSave()}),get("rich-paste-capture")){const u=get("rich-paste-capture");
u.addEventListener("paste",async f=>{const h=f.clipboardData||window.clipboardData;if(h){f.preventDefault();
try{await ingestRichPasteClipboardData(h)||showToast("\u30AF\u30EA\u30C3\u30D7\u30DC\u30FC\u30C9\u306B\u8CBC\u308A\u4ED8\u3051\u53EF\u80FD\u306A\u5185\u5BB9\u304C\u3042\u308A\u307E\u305B\u3093\u3067\u3057\u305F",
"warning",!0),updateRichPasteStatus()}catch{showToast("\u8CBC\u308A\u4ED8\u3051\u306E\u53D6\u308A\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}}}),u.addEventListener("input",()=>{u.value=""})}get("chat-container").addEventListener(
"click",u=>{const f=u.target.closest("img.chat-image"),h=f?f.dataset.viewerSrc||f.currentSrc||f.src:
"";f&&h&&(u.preventDefault(),openImageViewer(h,".chat-image",f))});const Sn=document.querySelector("\
.viewer-content");Sn&&(Sn.addEventListener("touchstart",onViewerTouchStart,{passive:!1}),Sn.addEventListener(
"touchmove",onViewerTouchMove,{passive:!1}),Sn.addEventListener("touchend",onViewerTouchEnd),Sn.addEventListener(
"touchcancel",onViewerTouchEnd)),get("image-viewer").addEventListener("click",u=>{if(suppressViewerCloseClick){
suppressViewerCloseClick=!1;return}(u.target.id==="image-viewer"||u.target.classList.contains("viewe\
r-content"))&&closeImageViewer()}),get("file-viewer").addEventListener("click",u=>{u.target.id==="fi\
le-viewer"&&closeFileViewer()}),document.addEventListener("keydown",u=>{u.key==="Escape"&&closeImageViewer()});
let Lt,Rn=[],ti=!1,Bn=null,fn=null,sn=null,Cn=null,ni=0,Fn=!1,Tn=null,gn=null,Qt=null,Ln=null,Dn=null,
an=null,Hn=null,qn=null;function Li(){const u=get("mic-waveform");if(!u)return[];if(Array.isArray(Hn)&&
Hn.length)return Hn;u.innerHTML="";const f=[];for(let h=0;h<24;h++){const v=document.createElement("\
span");v.className="block rounded-full",v.style.background="rgba(252, 165, 165, 0.92)",v.style.width=
"2px",v.style.transition="height 75ms linear, opacity 75ms linear",v.style.height="2px",v.style.opacity=
"0.4",f.push(v),u.appendChild(v)}return Hn=f,f}r(Li,"ensureMicWaveformBars");function on(u,f="hidden"){
const h=get("mic-recording-indicator"),v=get("mic-recording-text");if(h){if(qn&&(clearTimeout(qn),qn=
null),f==="hidden"){h.classList.add("hidden");return}v&&u&&(v.innerText=u),h.classList.remove("hidde\
n"),f==="recording"?h.style.color="rgb(252 165 165)":f==="processing"?h.style.color="rgb(253 224 71)":
h.style.color="rgb(209 213 219)"}}r(on,"setMicRecordingIndicator");function Mi(){Li().forEach(f=>{f.
style.height="2px",f.style.opacity="0.35"})}r(Mi,"resetMicWaveformBars");function hn(){if(Dn&&(cancelAnimationFrame(
Dn),Dn=null),Ln){try{Ln.disconnect()}catch{}Ln=null}if(gn){try{gn.close()}catch{}gn=null}Qt=null,an=
null,Mi()}r(hn,"stopMicWaveform");function Qi(u){hn();const f=Li();if(!f.length)return;const h=window.
AudioContext||window.webkitAudioContext;if(!h)return;try{gn=new h,Qt=gn.createAnalyser(),Qt.fftSize=
256,Qt.smoothingTimeConstant=0,Ln=gn.createMediaStreamSource(u),Ln.connect(Qt),an=new Uint8Array(Qt.
frequencyBinCount)}catch{hn();return}const v=r(()=>{if(!Qt||!an)return;Qt.getByteFrequencyData(an);const _=Math.
max(1,Math.floor(an.length/f.length));for(let T=0;T<f.length;T++){const M=(an[Math.min(an.length-1,T*
_)]||0)/255,$=Math.max(2,Math.round(2+M*10));f[T].style.height=`${$}px`,f[T].style.opacity=`${.35+M*
.65}`}Dn=requestAnimationFrame(v)},"render");v()}r(Qi,"startMicWaveform");function Un(){if(Bn&&(clearInterval(
Bn),Bn=null),Cn){try{Cn.disconnect()}catch{}Cn=null}if(fn){try{fn.close()}catch{}fn=null}sn=null}r(Un,
"stopSilenceMonitor");function Zi(u){if(!isStsModel()||!stsOpt("sts-auto-send"))return;Un();const f=window.
AudioContext||window.webkitAudioContext;if(!f)return;fn=new f,sn=fn.createAnalyser(),sn.fftSize=2048,
Cn=fn.createMediaStreamSource(u),Cn.connect(sn);const h=new Uint8Array(sn.fftSize),v=getStsSilenceMs(),
_=.02;ni=0,Fn=!1,Bn=setInterval(()=>{if(!sn)return;sn.getByteTimeDomainData(h);let T=0;for(let M=0;M<
h.length;M++){const $=(h[M]-128)/128;T+=$*$}if(Math.sqrt(T/h.length)>_){Fn||(Fn=!0),ni=Date.now();return}
Fn&&Date.now()-ni>v&&Lt&&Lt.state==="recording"&&Lt.stop()},200)}r(Zi,"startSilenceMonitor");const si=class si{constructor(f=24e3){
const h=window.AudioContext||window.webkitAudioContext;this.ctx=new h({sampleRate:f}),this.nextStartTime=
0,this.bufferDelay=.1,this.started=!1}async addChunk(f){if(!this.ctx)return;const h=atob(f),v=new Uint8Array(
h.length);for(let D=0;D<h.length;D++)v[D]=h.charCodeAt(D);const _=new Int16Array(v.buffer),T=new Float32Array(
_.length);for(let D=0;D<_.length;D++)T[D]=_[D]/32768;const A=this.ctx.createBuffer(1,T.length,this.ctx.
sampleRate);A.getChannelData(0).set(T),this.ctx.state==="suspended"&&await this.ctx.resume();const M=this.
ctx.createBufferSource();M.buffer=A,M.connect(this.ctx.destination),this.started||(this.nextStartTime=
this.ctx.currentTime+this.bufferDelay,this.started=!0);const $=Math.max(this.ctx.currentTime,this.nextStartTime);
M.start($),this.nextStartTime=$+A.duration}stop(){this.ctx&&(this.ctx.close(),this.ctx=null)}};r(si,
"RealTimeAudioPlayer");let Mn=si;const ai=class ai{constructor(){this.active=!1,this.capturing=!1,this.
sessionId=null,this.abortCtrl=null,this.reader=null,this.audioCtx=null,this.processor=null,this.stream=
null,this.rtPlayer=null,this.rateIn=24e3,this.rateOut=24e3,this.userTranscript="",this.assistantTranscript=
"",this.assistantThought="",this.speechActive=!1,this.responseDoneCount=0,this.lastAudioAt=0,this.streamError=
null,this.saved=!1,this.saving=!1,this.stopping=!1,this.audioQueue=[],this.audioFlush=null,this.direct=
!1,this.ws=null,this.directReady=null,this.directUrl="",this.directToken="",this.directExpiresAt=0,this.
resumeHandle=null,this.directResumes=0,this.directSetup=null,this.directModel="",this.directTranscribe=
!1,this.directTranslate=!1,this.directThinking=!1,this.transcriptionMode="VERBATIM",this.assistantAudioChunks=
[],this.assistantAudioBytes=0,this.userRecorder=null,this.userAudioChunks=[],this.userRecorderDone=null,
this.userTurnBreak=!1,this.assistantTurnBreak=!1,this.goAwayNotified=!1}isActive(){return this.active}async start(){
if(this.active)return;if(this.saving||this.stopping){showToast("\u524D\u306E\u4F1A\u8A71\u3092\u51E6\u7406\u4E2D\u3067\u3059\u3002\u3057\u3070\u3089\u304F\u304A\u5F85\u3061\u304F\u3060\u3055\u3044\u3002",
"warning",!0);return}const f=get("model-select")?get("model-select").value:"";if(!isRealtimeSessionModel()){
showToast("\u3053\u306E\u30E2\u30C7\u30EB\u306F\u30EA\u30A2\u30EB\u30BF\u30A4\u30E0\u4F1A\u8A71\u306B\u5BFE\u5FDC\u3057\u3066\u3044\u307E\u305B\u3093",
"warning",!0);return}if(!currentThreadId)try{const T=await(await apiFetch(CHAT_CONFIG.urls.handleThreads,
{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({is_temporary:temporaryChatEnabled})})).
json();currentThreadId=T.id!==null&&T.id!==void 0?String(T.id):T.id,setTemporaryChatUiState(!!(T&&T.
is_temporary)),setCurrentChatHeaderTitle(T&&T.title),applyTemporaryChatRuntimeMeta(T||{}),ensureTemporaryChatHeartbeat(
!0),history.pushState({},"","/c/"+T.id),get("welcome-screen").classList.add("hidden")}catch(_){showToast(
"\u30B9\u30EC\u30C3\u30C9\u306E\u4F5C\u6210\u306B\u5931\u6557\u3057\u307E\u3057\u305F: "+_.message,"\
error",!0);return}const h={model:f,thread_id:currentThreadId,voice:get("sts-voice")?get("sts-voice").
value:"",speed:get("sts-speed")?get("sts-speed").value:"",rate_in:get("sts-rate-in")?get("sts-rate-i\
n").value:"",rate_out:get("sts-rate-out")?get("sts-rate-out").value:"",thinking_level:get("sts-think\
ing-level")?get("sts-thinking-level").value:"",include_thoughts:get("sts-include-thoughts")?get("sts\
-include-thoughts").checked:!1,reasoning_effort:get("sts-reasoning-effort")?get("sts-reasoning-effor\
t").value:"",target_lang:(isGeminiLiveTranslateModel()||f==="gpt-realtime-translate")&&get("sts-targ\
et-lang")?get("sts-target-lang").value:""};isXaiLiveTranscribeModel()&&get("sts-custom-vocab")&&(h.custom_vocabulary=
get("sts-custom-vocab").value.split(/[,、\n]/)),isGeminiLiveTranscribeModel()&&(h.transcription_mode=
get("sts-transcribe-mode")?get("sts-transcribe-mode").value:"VERBATIM",h.custom_vocabulary=get("sts-\
custom-vocab")?get("sts-custom-vocab").value.split(/[,、\n]/).map(_=>_.trim()).filter(Boolean).slice(
0,1e3):[]),this.saved=!1,this.userTranscript="",this.assistantTranscript="",this.assistantThought="",
this.responseDoneCount=0,this.lastAudioAt=0,this.streamError=null,this.rtPlayer=null,this.audioQueue=
[],this.audioFlush=null,this.assistantAudioChunks=[],this.assistantAudioBytes=0,this.userAudioChunks=
[],this.userTurnBreak=!1,this.assistantTurnBreak=!1,setStsStatus("\u63A5\u7D9A\u4E2D...",!0);let v=!1;
if(isGeminiLiveModel()&&(v=await this._tryStartDirect(h)),!v){try{const _=await apiFetch("/api/realt\
ime/start",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(h)}),T=await _.
json().catch(()=>({}));if(!_.ok)throw new Error(T.error||"\u30BB\u30C3\u30B7\u30E7\u30F3\u958B\u59CB\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
this.sessionId=T.session_id,this.rateIn=T.rate_in||this.rateIn,this.rateOut=T.rate_out||this.rateOut}catch(_){
setStsStatus("\u63A5\u7D9A\u30A8\u30E9\u30FC",!1),showToast("\u30EA\u30A2\u30EB\u30BF\u30A4\u30E0\u30BB\u30C3\u30B7\u30E7\u30F3\u3092\u958B\u59CB\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F: "+
_.message,"error",!0);return}this.abortCtrl=new AbortController,this._openStream()}this.active=!0,this.
capturing=!0;try{await this._startCapture()}catch(_){setStsStatus("\u30DE\u30A4\u30AF\u30A8\u30E9\u30FC",
!1),showToast("\u30DE\u30A4\u30AF\u3092\u5229\u7528\u3067\u304D\u307E\u305B\u3093: "+_.message,"erro\
r",!0),this._cancel();return}get("mic-btn").classList.remove("bg-gray-700"),get("mic-btn").classList.
add("bg-red-600","animate-pulse"),setStsStatus("\u8A71\u3057\u3066\u304F\u3060\u3055\u3044...",!0)}_buildDirectSetup(f){
const h=f.model,v=this.directTranscribe,_=this.directTranslate,T={responseModalities:v?["TEXT"]:["AU\
DIO"]},A={model:"models/"+h,generationConfig:T,sessionResumption:{}};return v?(A.inputAudioTranscription=
{mode:f.transcription_mode||"VERBATIM",languageCodes:[]},f.custom_vocabulary&&f.custom_vocabulary.length&&
(A.inputAudioTranscription.customVocabulary=f.custom_vocabulary)):(A.inputAudioTranscription={},A.outputAudioTranscription=
{},_?T.translationConfig={targetLanguageCode:normalizeGeminiTargetLang(f.target_lang),echoTargetLanguage:!1}:
f.voice&&(T.speechConfig={voiceConfig:{prebuiltVoiceConfig:{voiceName:f.voice}}}),this.directThinking&&
f.thinking_level&&(T.thinkingConfig={thinkingLevel:f.thinking_level,includeThoughts:!!f.include_thoughts})),
{setup:A}}async _tryStartDirect(f){let h=null;this.directModel=f.model,this.directTranscribe=isGeminiLiveTranscribeModel(),
this.directTranslate=isGeminiLiveTranslateModel(),this.directThinking=isGeminiLiveThinkingModel();const v={
model:f.model};this.directTranscribe?(v.transcription_mode=f.transcription_mode||"VERBATIM",v.custom_vocabulary=
f.custom_vocabulary||[]):(v.voice=f.voice,v.thinking_level=f.thinking_level,v.include_thoughts=f.include_thoughts,
v.target_lang=f.target_lang);try{const _=await apiFetch("/api/gemini/session",{method:"POST",headers:{
"Content-Type":"application/json"},body:JSON.stringify(v)}),T=await _.json().catch(()=>({}));if(!_.ok||
!T.direct||!T.token)return T.reason!=="vertex_ai"&&console.warn("Gemini Live: browser-direct unavail\
able, using the server session",T.reason||T.error||_.status),!1;h=T}catch(_){return console.warn("Ge\
mini Live: token request failed, using the server session",_),!1}this.rateIn=h.rate_in||16e3,this.rateOut=
h.rate_out||24e3,this.directUrl=h.url,this.directToken=h.token,this.directExpiresAt=Date.parse(h.expires_at||
"")||0,this.directSetup=this._buildDirectSetup(f),this.transcriptionMode=(f.transcription_mode||"VER\
BATIM").toUpperCase(),this.resumeHandle=null,this.directResumes=0,this.goAwayNotified=!1,this.usageMetadata=
null,this.directStartedAt=Date.now();try{return await this._connectDirect(),!0}catch(_){if(console.warn(
"Gemini Live: direct connection failed, using the server session",_),this.direct=!1,this.directSetup=
null,this.ws){try{this.ws.close()}catch{}this.ws=null}return this.rateIn=24e3,this.rateOut=24e3,!1}}_connectDirect(){
return new Promise((f,h)=>{let v=!1;const _=r(M=>{v||(v=!0,clearTimeout(T),M?h(M):f())},"finish"),T=setTimeout(
()=>_(new Error("\u63A5\u7D9A\u304C\u30BF\u30A4\u30E0\u30A2\u30A6\u30C8\u3057\u307E\u3057\u305F")),12e3);
let A;try{A=new WebSocket(this.directUrl+"?access_token="+encodeURIComponent(this.directToken))}catch(M){
_(M);return}this.ws=A,this.direct=!0,this.directReady=_,A.binaryType="arraybuffer",A.onopen=()=>{if(this.
ws!==A)return;const M=JSON.parse(JSON.stringify(this.directSetup));this.resumeHandle&&(M.setup.sessionResumption=
{handle:this.resumeHandle});try{A.send(JSON.stringify(M))}catch($){_($)}},A.onmessage=M=>{this.ws===
A&&this._handleDirectMessage(M)},A.onerror=()=>_(new Error("\u63A5\u7D9A\u306B\u5931\u6557\u3057\u307E\u3057\u305F")),
A.onclose=M=>{this.ws===A&&this._directClosed(M)}})}_handleDirectMessage(f){let h=null;try{h=JSON.parse(
typeof f.data=="string"?f.data:new TextDecoder().decode(f.data))}catch{return}if(h.setupComplete!==void 0){
const M=this.directReady;this.directReady=null,M&&M()}const v=h.usageMetadata||h.usage_metadata;v&&typeof v==
"object"&&(this.usageMetadata=v);const _=h.serverContent;if(_){if(_.modelTurn&&(_.modelTurn.parts||[]).
forEach(M=>{const $=M.inlineData||{};$.data&&this._playDirectAudio($.data),M.text&&(M.thought?this.assistantThought+=
M.text:this.directTranscribe||this._appendDirectAssistant(M.text))}),_.outputTranscription&&_.outputTranscription.
text&&this._appendDirectAssistant(_.outputTranscription.text),_.inputTranscription&&_.inputTranscription.
text){const M=String(_.inputTranscription.text);this.directTranscribe&&this.transcriptionMode==="SMA\
RT"?this.userTranscript=M:this.userTranscript+=(this.userTurnBreak&&this.userTranscript?`
`:"")+M,this.userTurnBreak=!1,window.VoiceStudio&&window.VoiceStudio.log("user",this.userTranscript)}
_.turnComplete&&(this.userTurnBreak=!0,this.assistantTurnBreak=!0,this.responseDoneCount+=1)}const T=h.
interactionStatus||h.serverContent&&h.serverContent.interactionStatus;if(T){const M=String(T).toUpperCase();
setStsStatus(M==="IN_PROGRESS"?"\u8003\u3048\u4E2D...":"\u8A71\u3057\u3066\u304F\u3060\u3055\u3044...",
!0),M==="IDLE"&&(this.responseDoneCount+=1)}const A=h.sessionResumptionUpdate;A&&A.resumable&&A.newHandle&&
(this.resumeHandle=A.newHandle),h.goAway&&!this.goAwayNotified&&(this.goAwayNotified=!0,showToast("G\
emini Live\u306E\u30BB\u30C3\u30B7\u30E7\u30F3\u4E0A\u9650\u304C\u8FD1\u3065\u3044\u3066\u3044\u307E\u3059\u3002\u307E\u3082\u306A\u304F\u81EA\u52D5\u3067\u7D42\u4E86\u3057\u307E\u3059\u3002",
"warning",!0)),h.error&&(this.streamError=h.error&&h.error.message||"Gemini Live \u30A8\u30E9\u30FC",
setStsStatus("\u30A8\u30E9\u30FC",!1))}_appendDirectAssistant(f){f&&(this.assistantTurnBreak&&this.assistantTranscript&&
!this.assistantTranscript.endsWith(`
`)&&(f=`
`+f),this.assistantTurnBreak=!1,this.assistantTranscript+=f,window.VoiceStudio&&window.VoiceStudio.log(
"assistant",this.assistantTranscript))}_playDirectAudio(f){this.lastAudioAt=Date.now();const h=atob(
f),v=new Uint8Array(h.length);for(let _=0;_<h.length;_++)v[_]=h.charCodeAt(_);this.assistantAudioBytes+
v.length<=20*1024*1024&&(this.assistantAudioChunks.push(v),this.assistantAudioBytes+=v.length),stsOpt(
"sts-auto-play")&&(this.rtPlayer||(this.rtPlayer=new Mn(this.rateOut||24e3),rn=this.rtPlayer),setStsStatus(
"\u518D\u751F\u4E2D...",!0),this.rtPlayer.addChunk(f))}_directClosed(f){const h=this.directReady;if(this.
directReady=null,h&&h(new Error("\u63A5\u7D9A\u304C\u7D42\u4E86\u3057\u307E\u3057\u305F")),this.ws=null,
!(!this.direct||!this.active||this.saved||this.stopping)){if(this.resumeHandle&&(!this.directExpiresAt||
Date.now()<this.directExpiresAt)&&this.directResumes<3){this.directResumes+=1,setStsStatus("\u518D\u63A5\u7D9A\u4E2D...",
!0),this._connectDirect().catch(()=>{this.streamError="Gemini Live \u306E\u518D\u63A5\u7D9A\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
this.stop()});return}f&&f.code&&f.code!==1e3&&(this.streamError="Gemini Live \u306E\u63A5\u7D9A\u304C\u7D42\u4E86\u3057\u307E\u3057\u305F"+
(f.reason?": "+f.reason:" (code "+f.code+")")),this.stop()}}_openStream(){const f="/api/realtime/str\
eam?session_id="+encodeURIComponent(this.sessionId),h=window.ProgressSpinner&&typeof window.ProgressSpinner.
manualRequestOptions=="function"?window.ProgressSpinner.manualRequestOptions({credentials:"include",
signal:this.abortCtrl.signal}):{credentials:"include",signal:this.abortCtrl.signal};fetch(f,h).then(
v=>{if(!v.ok)throw new Error("SSE stream failed ("+v.status+")");this.reader=v.body.getReader(),this.
_readLoop()}).catch(v=>{v&&v.name==="AbortError"||(this.streamError=v&&v.message?v.message:"\u30B9\u30C8\u30EA\u30FC\u30E0\u30A8\u30E9\u30FC",
this.active&&(setStsStatus("\u30B9\u30C8\u30EA\u30FC\u30E0\u30A8\u30E9\u30FC",!1),showToast("\u30EA\u30A2\u30EB\u30BF\u30A4\u30E0\u63A5\
\u7D9A\u304C\u5207\u65AD\u3055\u308C\u307E\u3057\u305F","error",!0)))})}async _readLoop(){const f=new TextDecoder;
let h="";try{for(;this.reader;){const{done:v,value:_}=await this.reader.read();if(v)break;h+=f.decode(
_,{stream:!0});let T;for(;(T=h.indexOf(`

`))>=0;){const A=h.slice(0,T);h=h.slice(T+2);for(const M of A.split(`
`)){if(!M.startsWith("data: "))continue;let $=null;try{$=JSON.parse(M.slice(6))}catch{continue}this.
_handleEvent($)}}}}catch(v){if(v&&v.name==="AbortError")return;this.active&&(this.streamError=v&&v.message?
v.message:"\u30B9\u30C8\u30EA\u30FC\u30E0\u30A8\u30E9\u30FC")}finally{this.reader=null}}_handleEvent(f){
if(f)switch(f.type){case"audio":this.lastAudioAt=Date.now(),stsOpt("sts-auto-play")&&(this.rtPlayer||
(this.rtPlayer=new Mn(this.rateOut||24e3),rn=this.rtPlayer),setStsStatus("\u518D\u751F\u4E2D...",!0),
this.rtPlayer.addChunk(f.data));break;case"transcript":f.role==="user"?(f.cumulative?this.userTranscript=
f.delta:this.userTranscript+=f.delta,window.VoiceStudio&&window.VoiceStudio.log("user",this.userTranscript)):
f.role==="assistant"?(this.assistantTranscript+=f.delta,window.VoiceStudio&&window.VoiceStudio.log("\
assistant",this.assistantTranscript)):f.role==="thought"&&(this.assistantThought+=f.delta);break;case"\
speech_started":this.speechActive=!0,this._stopPlayback(),setStsStatus("\u805E\u304D\u53D6\u308A\u4E2D...",
!0);break;case"speech_stopped":this.speechActive=!1,setStsStatus("\u5FDC\u7B54\u5F85\u3061...",!0);break;case"\
interrupted":this._stopPlayback();break;case"response_done":case"turn_complete":this.responseDoneCount+=
1;break;case"status":f.status==="ready"&&this.active&&setStsStatus("\u8A71\u3057\u3066\u304F\u3060\u3055\u3044...",
!0);break;case"interaction_status":this.active&&setStsStatus(f.status==="IN_PROGRESS"?"\u8003\u3048\u4E2D...":
"\u8A71\u3057\u3066\u304F\u3060\u3055\u3044...",!0);break;case"notice":f.message&&showToast("\u30EA\u30A2\u30EB\u30BF\u30A4\u30E0\u97F3\
\u58F0: "+f.message,"warning",!0);break;case"error":this.streamError=f.message||"\u30EA\u30A2\u30EB\u30BF\u30A4\u30E0\u30A8\u30E9\u30FC",
setStsStatus("\u30A8\u30E9\u30FC",!1);break;case"final":this.active&&!this.saved&&this._save();break}}_stopPlayback(){
if(this.rtPlayer){try{this.rtPlayer.stop()}catch{}this.rtPlayer=null}rn=null}_startCapture(){return navigator.
mediaDevices.getUserMedia($i()).then(f=>{if(this.stream=f,this.direct&&window.MediaRecorder)try{this.
userAudioChunks=[];try{this.userRecorder=new MediaRecorder(f,{audioBitsPerSecond:32e3})}catch{this.userRecorder=
new MediaRecorder(f)}this.userRecorder.ondataavailable=M=>{M.data&&M.data.size&&this.userAudioChunks.
push(M.data)},this.userRecorder.start(500)}catch{this.userRecorder=null}const h=this.rateIn||24e3,v=es(
f,h);this.audioCtx=v.ctx;const _=v.source,T=this.audioCtx.sampleRate,A=4096;this.processor=this.audioCtx.
createScriptProcessor(A,1,1),this.processor.onaudioprocess=M=>{if(!this.active||!this.capturing)return;
const $=M.inputBuffer.getChannelData(0),D=ts($,T,h);!D||!D.byteLength||this._sendAudio(D)},_.connect(
this.processor),this.processor.connect(this.audioCtx.destination)})}_sendAudio(f){if(this.active){if(this.
direct){if(!this.ws||this.ws.readyState!==WebSocket.OPEN)return;try{this.ws.send(JSON.stringify({realtimeInput:{
audio:{data:Ai(new Uint8Array(f)),mimeType:"audio/pcm;rate="+(this.rateIn||16e3)}}}))}catch{}return}
this.sessionId&&(this.audioQueue.push(new Uint8Array(f)),this.audioFlush||(this.audioFlush=this._flushAudio()))}}async _flushAudio(){
try{for(;this.audioQueue.length&&this.sessionId;){const f=this.audioQueue.splice(0,this.audioQueue.length),
h=f.reduce(($,D)=>$+D.byteLength,0),v=new Uint8Array(h);let _=0;f.forEach($=>{v.set($,_),_+=$.byteLength});
const T="/api/realtime/audio?session_id="+encodeURIComponent(this.sessionId),A={method:"POST",credentials:"\
include",headers:{"X-CSRF-Token":csrfToken,"Content-Type":"application/octet-stream"},body:v.buffer},
M=window.ProgressSpinner&&typeof window.ProgressSpinner.manualRequestOptions=="function"?window.ProgressSpinner.
manualRequestOptions(A):A;try{await fetch(T,M)}catch{}}}finally{this.audioFlush=null}}_stopCapture(){
if(this.capturing=!1,this.processor){try{this.processor.disconnect()}catch{}this.processor=null}if(this.
userRecorder){const f=this.userRecorder;this.userRecorder=null,this.userRecorderDone=new Promise(h=>{
let v=!1;const _=r(()=>{v||(v=!0,h())},"finish");f.addEventListener("stop",_,{once:!0});try{f.stop()}catch{
_()}setTimeout(_,1500)})}if(this.stream){try{this.stream.getTracks().forEach(f=>f.stop())}catch{}this.
stream=null}if(this.audioCtx){try{this.audioCtx.close()}catch{}this.audioCtx=null}Un(),hn()}async stop(){
if(!this.active)return;if(this.active=!1,this.stopping=!0,this._stopCapture(),setStsStatus("\u5FDC\u7B54\u3092\u5F85\u3063\u3066\u3044\u307E\
\u3059...",!0),this.audioFlush)try{await this.audioFlush}catch{}if(this.direct){if(this.ws&&this.ws.
readyState===WebSocket.OPEN)try{this.ws.send(JSON.stringify({realtimeInput:{audioStreamEnd:!0}}))}catch{}}else
try{await apiFetch("/api/realtime/commit",{method:"POST",headers:{"Content-Type":"application/json"},
body:JSON.stringify({session_id:this.sessionId})})}catch{}const f=Date.now(),h=this.responseDoneCount;
let v=this.lastAudioAt;for(;Date.now()-f<2e4&&!(this.responseDoneCount>h||(this.lastAudioAt>v&&(v=this.
lastAudioAt),!this.speechActive&&Date.now()-f>2e3&&Date.now()-v>2500));)await new Promise(_=>setTimeout(
_,250));await this._save()}async _save(){if(!this.saved){this.saved=!0,this.saving=!0;try{if(this.direct)
await this._postDirectSave();else{const f=await apiFetch("/api/realtime/save",{method:"POST",headers:{
"Content-Type":"application/json"},body:JSON.stringify({session_id:this.sessionId,thread_id:currentThreadId})}),
h=await f.json().catch(()=>({}));if(!f.ok)throw new Error(h.error||"\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
h.thread_id&&!currentThreadId&&(currentThreadId=String(h.thread_id))}if(this.streamError)setStsStatus(
"\u30A8\u30E9\u30FC",!1),showToast("\u30EA\u30A2\u30EB\u30BF\u30A4\u30E0\u4F1A\u8A71\u3067\u30A8\u30E9\u30FC\u304C\u767A\u751F\u3057\u307E\u3057\u305F: "+
this.streamError,"error",!0);else{setStsStatus("\u4FDD\u5B58\u3057\u307E\u3057\u305F",!1),setTimeout(
()=>setStsStatus("Tap to speak",!1),1200);try{await loadMessages(currentThreadId)}catch{}}}catch(f){
setStsStatus("\u4FDD\u5B58\u30A8\u30E9\u30FC",!1),showToast("\u97F3\u58F0\u4F1A\u8A71\u306E\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F: "+
(f&&f.message?f.message:f),"error",!0)}finally{this.saving=!1,this.stopping=!1,this._cleanup()}}}async _postDirectSave(){
let f="";if(this.assistantAudioChunks.length){const T=this.assistantAudioChunks.reduce(($,D)=>$+D.byteLength,
0),A=new Uint8Array(T);let M=0;this.assistantAudioChunks.forEach($=>{A.set($,M),M+=$.byteLength}),f=
Ai(A)}if(this.userRecorderDone)try{await this.userRecorderDone}catch{}const h=this.userAudioChunks.length?
await ns(new Blob(this.userAudioChunks)):"",v=await apiFetch("/api/gemini/save_sts",{method:"POST",headers:{
"Content-Type":"application/json"},body:JSON.stringify({thread_id:currentThreadId,model:this.directModel||
get("model-select").value,user_text:this.userTranscript,assistant_text:this.assistantTranscript,assistant_thought:this.
assistantThought,audio_base64:f,user_audio_base64:h,usage_metadata:this.usageMetadata||null,duration_ms:this.
directStartedAt?Math.max(0,Date.now()-this.directStartedAt):null})}),_=await v.json().catch(()=>({}));
if(!v.ok)throw new Error(_.error||"\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F");_.thread_id&&
!currentThreadId&&(currentThreadId=String(_.thread_id))}_cancel(){if(this.direct){if(this.active=!1,
this.ws){try{this.ws.close(1e3)}catch{}this.ws=null}}else this.sessionId&&apiFetch("/api/realtime/ca\
ncel",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({session_id:this.
sessionId})}).catch(()=>{});this._cleanup(),setStsStatus("Canceled",!1),setTimeout(()=>setStsStatus(
"Tap to speak",!1),800)}_cleanup(){if(this.active=!1,this.capturing=!1,this.stopping=!1,this.audioQueue=
[],this.ws){try{this.ws.close(1e3)}catch{}this.ws=null}if(this.direct=!1,this.directReady=null,this.
directSetup=null,this.resumeHandle=null,this.assistantAudioChunks=[],this.assistantAudioBytes=0,this.
userAudioChunks=[],this.userRecorderDone=null,this._stopCapture(),this._stopPlayback(),this.abortCtrl){
try{this.abortCtrl.abort()}catch{}this.abortCtrl=null}this.reader=null,this.sessionId=null;const f=get(
"mic-btn");f&&(f.classList.remove("bg-red-600","animate-pulse"),f.classList.add("bg-gray-700"))}};r(
ai,"RealtimeVoiceSession");let ii=ai;function es(u,f){const h=window.AudioContext||window.webkitAudioContext;
if(!h)throw new Error("AudioContext not supported");let v=null;try{return v=new h({sampleRate:f}),{ctx:v,
source:v.createMediaStreamSource(u)}}catch{if(v)try{v.close()}catch{}return v=new h,{ctx:v,source:v.
createMediaStreamSource(u)}}}r(es,"openMicAudioSource");function ts(u,f,h){let v=u;if(f!==h&&f>0&&h>
0){const T=f/h,A=Math.floor(v.length/T),M=new Float32Array(A);for(let $=0;$<A;$++)M[$]=v[Math.min(Math.
floor($*T),v.length-1)];v=M}const _=new Int16Array(v.length);for(let T=0;T<v.length;T++){const A=Math.
max(-1,Math.min(1,v[T]));_[T]=A<0?A*32768:A*32767}return _.buffer}r(ts,"pcm16FromFloat32");function Ai(u){
let f="";for(let v=0;v<u.length;v+=32768)f+=String.fromCharCode.apply(null,u.subarray(v,v+32768));return btoa(
f)}r(Ai,"bytesToBase64");function ns(u){return new Promise((f,h)=>{const v=new FileReader;v.onload=()=>f(
String(v.result||"").split(",")[1]||""),v.onerror=()=>h(v.error||new Error("\u97F3\u58F0\u306E\u8AAD\u307F\u53D6\u308A\u306B\u5931\u6557\u3057\u307E\u3057\u305F")),
v.readAsDataURL(u)})}r(ns,"blobToBase64");const An=new ii,Ei=(()=>{const h={idle:"bg-gray-600",connecting:"\
bg-amber-500 animate-pulse",streaming:"bg-emerald-600 animate-pulse",paused:"bg-amber-500",stopped:"\
bg-gray-600",error:"bg-red-600",closed:"bg-gray-600"};let v=null,_=null,T=!1,A=null,M=!1,$=0,D=0,G=null,
ne="idle",oe=!1,pe=null;const ie=r(Q=>document.getElementById(Q),"$"),he=r(Q=>{const re=Object.assign(
{},Q||{});return window.ProgressSpinner&&typeof window.ProgressSpinner.manualRequestOptions=="functi\
on"?window.ProgressSpinner.manualRequestOptions(re):(re.progressSpinner=!1,re)},"noSpinner");function se(Q,re){
ne=re;const je=ie("lyria-status-text"),ve=ie("lyria-status-dot");je&&(je.textContent=Q),ve&&(ve.className=
"w-2 h-2 rounded-full inline-block "+(h[re]||h.idle)),_e(),ce()}r(se,"setStatus");function Le(){const Q=D?
Math.floor((Date.now()-D)/1e3):0,re=String(Math.floor(Q/60)).padStart(2,"0"),je=String(Q%60).padStart(
2,"0");return`${re}:${je}`}r(Le,"formatElapsed");function le(){D||(D=Date.now());const Q=ie("lyria-e\
lapsed");Q&&(Q.textContent=Le()),G||(G=window.setInterval(()=>{const re=ie("lyria-elapsed");re&&(re.
textContent=Le())},1e3))}r(le,"startElapsedTimer");function ge(){G&&(window.clearInterval(G),G=null)}
r(ge,"stopElapsedTimer");function _e(){const Q=ie("lyria-play-btn"),re=ie("lyria-pause-btn"),je=ie("\
lyria-stop-btn"),ve=ie("lyria-reset-btn"),Re=!!v,et=ne==="streaming"||ne==="connecting";if(Q){Q.disabled=
oe;const yt=Q.querySelector("i");yt&&(yt.className="fas fa-play")}re&&(re.disabled=oe||!et),je&&(je.
disabled=oe||!Re||!et),ve&&(ve.disabled=oe||!Re||!et)}r(_e,"updateTransportButtons");function ce(){const Q=ie(
"lyria-save-btn");if(!Q)return;const re=!!v&&ne!=="idle"&&ne!=="connecting"&&ne!=="error";Q.classList.
toggle("hidden",!re)}r(ce,"updateSaveButton");function xe(Q,re){const je=ie("lyria-prompt-rows");if(!je)
return;const ve=document.createElement("div");ve.className="flex items-center gap-2",ve.innerHTML=`
                        <input type="text" value="${escapeHtml(Q||"")}" placeholder="\u4F8B: minimal tech\
no / warm acoustic guitar" class="flex-1 bg-gray-700 border border-gray-600 rounded px-2 py-1.5 text\
-[11px] text-white outline-none min-w-0" maxlength="4000">
                        <label class="flex items-center gap-1 text-[10px] text-gray-400 shrink-0">
                            <span>w</span>
                            <input type="range" min="0.1" max="5" step="0.1" value="${typeof re=="nu\
mber"?re:1}" class="accent-purple-400 w-16">
                            <span class="lyria-weight-label font-mono text-purple-300 w-8 text-right\
">${(typeof re=="number"?re:1).toFixed(1)}</span>
                        </label>
                        <button type="button" data-progress-no-spinner="true" class="lyria-prompt-re\
move shrink-0 w-6 h-6 rounded-full bg-gray-800 hover:bg-red-600 text-gray-400 hover:text-white text-\
[10px] flex items-center justify-center transition btn-hover"><i class="fas fa-times"></i></button>
                    `;const Re=ve.querySelector('input[type="range"]'),et=ve.querySelector(".lyria-w\
eight-label");Re&&et&&Re.addEventListener("input",()=>{et.textContent=parseFloat(Re.value).toFixed(1)});
const yt=ve.querySelector(".lyria-prompt-remove");yt&&yt.addEventListener("click",()=>{je.querySelectorAll(
".lyria-prompt-row-wrap").length<=1||ve.remove()}),ve.classList.add("lyria-prompt-row-wrap"),je.appendChild(
ve)}r(xe,"addPromptRow");function Fe(){const Q=document.querySelectorAll("#lyria-prompt-rows .lyria-\
prompt-row-wrap"),re=[];return Q.forEach(je=>{const ve=je.querySelector('input[type="text"]'),Re=je.
querySelector('input[type="range"]'),et=(ve?ve.value:"").trim();et&&re.push({text:et,weight:parseFloat(
Re?Re.value:1)||1})}),re}r(Fe,"collectPrompts");function De(){const Q={},re=r(os=>{const oi=ie(os);return oi&&
oi.value!==""?parseFloat(oi.value):void 0},"num"),je=re("lyria-bpm");je!==void 0&&(Q.bpm=Math.round(
je));const ve=re("lyria-guidance");ve!==void 0&&(Q.guidance=ve);const Re=re("lyria-density");Re!==void 0&&
(Q.density=Re);const et=re("lyria-brightness");et!==void 0&&(Q.brightness=et);const yt=re("lyria-tem\
perature");yt!==void 0&&(Q.temperature=yt);const ct=ie("lyria-scale");ct&&ct.value&&(Q.scale=ct.value);
const vt=ie("lyria-mode");vt&&vt.value&&(Q.music_generation_mode=vt.value);const jt=ie("lyria-mute-b\
ass"),cn=ie("lyria-mute-drums"),Ni=ie("lyria-only-bass-drums");return jt&&(Q.mute_bass=jt.checked),cn&&
(Q.mute_drums=cn.checked),Ni&&(Q.only_bass_and_drums=Ni.checked),Q}r(De,"collectConfig");function _t(){
[["lyria-bpm","lyria-bpm-label"],["lyria-guidance","lyria-guidance-label"],["lyria-density","lyria-d\
ensity-label"],["lyria-brightness","lyria-brightness-label"],["lyria-temperature","lyria-temperature\
-label"]].forEach(([re,je])=>{const ve=ie(re),Re=ie(je);!ve||!Re||ve.addEventListener("input",()=>{const et=parseFloat(
ve.value);Re.textContent=re==="lyria-bpm"?String(Math.round(et)):et.toFixed(1)})})}r(_t,"bindRangeLa\
bels");function ut(){if(A){try{A.close()}catch{}A=null}M=!1,$=0}r(ut,"resetPlayback");function It(){
if(T=!1,_&&typeof _.abort=="function")try{_.abort()}catch{}_=null}r(It,"closeStream");async function Zt(){
It(),_=new AbortController,T=!0;try{const Q=await fetch(`/api/gemini/music/stream?session_id=${encodeURIComponent(
v)}`,he({method:"GET",signal:_.signal,headers:{Accept:"text/event-stream"},cache:"no-store"}));if(!Q.
ok){const Re=await Q.json().catch(()=>({}));throw new Error(Re.error||"\u30B9\u30C8\u30EA\u30FC\u30E0\u63A5\u7D9A\u306B\u5931\u6557\u3057\u307E\u3057\u305F")}
const re=Q.body.getReader(),je=new TextDecoder;let ve="";for(;T;){const{done:Re,value:et}=await re.read();
if(Re)break;ve+=je.decode(et,{stream:!0});const yt=ve.split(`

`);ve=yt.pop();for(const ct of yt){const vt=ct.split(`
`).find(cn=>cn.startsWith("data: "));if(!vt)continue;const jt=vt.slice(6);try{const cn=JSON.parse(jt);
Ie(cn)}catch{}}}}catch(Q){if(Q&&Q.name==="AbortError")return;T&&(se("\u30B9\u30C8\u30EA\u30FC\u30E0\u5207\u65AD\u3002\u518D\u63A5\u7D9A\u3057\u307E\u3059\u2026",
"connecting"),window.setTimeout(()=>{T&&v&&Zt()},1200))}finally{T=!1}}r(Zt,"openStream");function Ie(Q){
if(Q&&Q.snapshot){const re=Q.status;if(re==="error"){se("\u30A8\u30E9\u30FC","error"),ge();return}if(re===
"closed"||re==="stopped"){se("\u7D42\u4E86","closed"),ge();return}se(re==="paused"?"\u4E00\u6642\u505C\u6B62\u4E2D":
"\u63A5\u7D9A\u4E2D...",re==="paused"?"paused":"connecting");return}if(Q&&Q.audio){se("\u518D\u751F\u4E2D...",
"streaming"),le(),Me(Q.audio);return}if(Q&&Q.error){se("\u30A8\u30E9\u30FC: "+Q.error,"error"),ge();
return}if(Q&&Q.final){se("\u7D42\u4E86","closed"),ge(),_e();return}}r(Ie,"handleStreamMessage");function Me(Q){
if(!Q)return;if(!A){const ct=window.AudioContext||window.webkitAudioContext;if(!ct)return;A=new ct({
sampleRate:48e3}),M=!1,$=0}let re;try{const ct=atob(Q);re=new Uint8Array(ct.length);for(let vt=0;vt<
ct.length;vt++)re[vt]=ct.charCodeAt(vt)}catch{return}const je=new Int16Array(re.buffer),ve=Math.floor(
je.length/2);if(ve<1)return;const Re=A.createBuffer(2,ve,48e3);for(let ct=0;ct<2;ct++){const vt=Re.getChannelData(
ct);for(let jt=0;jt<ve;jt++)vt[jt]=je[jt*2+ct]/32768}A.state==="suspended"&&A.resume();const et=A.createBufferSource();
et.buffer=Re,et.connect(A.destination),M||($=A.currentTime+.08,M=!0);const yt=Math.max(A.currentTime,
$);et.start(yt),$=yt+Re.duration}r(Me,"playChunk");async function Qe(Q,re){const je=await fetch("/ap\
i/gemini/music/command",he({method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(
Object.assign({session_id:v,type:Q},re||{}))})),ve=await je.json().catch(()=>({}));if(!je.ok)throw new Error(
ve.error||"\u30B3\u30DE\u30F3\u30C9\u9001\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F");return ve}
r(Qe,"apiCommand");async function bt(){if(oe)return;const Q=Fe();if(!Q.length){showToast("\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u5165\u529B\u3057\u3066\
\u304F\u3060\u3055\u3044","warning",!0);return}oe=!0,_e(),se("\u63A5\u7D9A\u4E2D...","connecting");try{
const re=await fetch("/api/gemini/music/start",he({method:"POST",headers:{"Content-Type":"applicatio\
n/json"},body:JSON.stringify({weighted_prompts:Q,config:De()})})),je=await re.json().catch(()=>({}));
if(!re.ok)throw new Error(je.error||"\u30BB\u30C3\u30B7\u30E7\u30F3\u958B\u59CB\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
v=je.session_id,pe=De(),se("\u63A5\u7D9A\u4E2D...","connecting"),Zt()}catch(re){se("\u30A8\u30E9\u30FC: "+
re.message,"error"),showToast("Lyria RealTime: "+re.message,"error",!0)}finally{oe=!1,_e()}}r(bt,"st\
artSession");async function St(Q){if(v){oe=!0,_e();try{await Qe("control",{action:Q}),Q==="PLAY"?se(
"\u518D\u751F\u4E2D...","streaming"):Q==="PAUSE"?se("\u4E00\u6642\u505C\u6B62\u4E2D","paused"):Q==="\
STOP"?se("\u505C\u6B62\u4E2D","stopped"):Q==="RESET_CONTEXT"&&se("\u30B3\u30F3\u30C6\u30AD\u30B9\u30C8\u3092\u30EA\u30BB\u30C3\u30C8...",
"connecting")}catch(re){showToast("Lyria RealTime: "+re.message,"error",!0),se("\u30A8\u30E9\u30FC: "+
re.message,"error")}finally{oe=!1,_e()}}}r(St,"control");async function en(){if(!v)return;const Q=Fe();
if(!Q.length){showToast("\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"warning",!0);return}oe=!0;try{await Qe("prompts",{weighted_prompts:Q}),se("\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u9069\u7528\u3057\u307E\u3057\u305F",
ne==="paused"?"paused":"streaming"),showToast("\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u9069\u7528\u3057\u307E\u3057\u305F",
"success")}catch(re){showToast("Lyria RealTime: "+re.message,"error",!0)}finally{oe=!1,_e()}}r(en,"a\
pplyPrompts");async function $e(){if(!v)return;const Q=De(),re=pe||{},je=Q.bpm!==void 0&&Q.bpm!==re.
bpm,ve=Q.scale!==void 0&&Q.scale!==re.scale,Re=je||ve;oe=!0;try{await Qe("config",{config:Q,reset_context:Re}),
pe=Q,se(Re?"\u8A2D\u5B9A\u3092\u9069\u7528\u3057\u307E\u3057\u305F\uFF08\u30B3\u30F3\u30C6\u30AD\u30B9\u30C8\u3092\u30EA\u30BB\u30C3\u30C8\uFF09":
"\u8A2D\u5B9A\u3092\u9069\u7528\u3057\u307E\u3057\u305F",ne==="paused"?"paused":"streaming"),showToast(
Re?"\u8A2D\u5B9A\u3092\u9069\u7528\u3057\u307E\u3057\u305F\uFF08\u30B3\u30F3\u30C6\u30AD\u30B9\u30C8\u3092\u30EA\u30BB\u30C3\u30C8\uFF09":
"\u8A2D\u5B9A\u3092\u9069\u7528\u3057\u307E\u3057\u305F","success")}catch(et){showToast("Lyria RealT\
ime: "+et.message,"error",!0)}finally{oe=!1,_e()}}r($e,"applyConfig");async function Je(){if(v){oe=!0,
se("\u4FDD\u5B58\u4E2D...","connecting"),_e();try{const Q=await fetch("/api/gemini/music/save",he({method:"\
POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({session_id:v,thread_id:currentThreadId||
null})})),re=await Q.json().catch(()=>({}));if(!Q.ok)throw new Error(re.error||"\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
se("\u4FDD\u5B58\u3057\u307E\u3057\u305F","closed"),ge(),showToast("\u30C1\u30E3\u30C3\u30C8\u306B\u4FDD\u5B58\u3057\u307E\u3057\u305F",
"success"),re.thread_id&&(currentThreadId=String(re.thread_id),history.pushState({},"","/c/"+re.thread_id),
get("welcome-screen").classList.add("hidden")),await loadMessages(re.thread_id||currentThreadId),ln(
!0)}catch(Q){se("\u30A8\u30E9\u30FC: "+Q.message,"error"),showToast("Lyria RealTime: "+Q.message,"er\
ror",!0)}finally{oe=!1,_e()}}}r(Je,"saveSession");async function Ge(){if(It(),v)try{await fetch("/ap\
i/gemini/music/cancel",he({method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(
{session_id:v})}))}catch{}v=null,ge(),ut(),se("\u6E96\u5099\u5B8C\u4E86","idle")}r(Ge,"cancelSession");
function Ze(){const Q=ie("lyria-prompt-rows");Q&&(Q.innerHTML=""),xe("",1),pe=null,D=0,["lyria-bpm",
"lyria-guidance","lyria-density","lyria-brightness","lyria-temperature"].forEach(ve=>{const Re=ie(ve);
Re&&(Re.value=ve==="lyria-bpm"?"120":ve==="lyria-guidance"?"4":ve==="lyria-temperature"?"1.1":"0.5")});
const re=ie("lyria-scale");re&&(re.value="");const je=ie("lyria-mode");je&&(je.value="QUALITY"),["ly\
ria-mute-bass","lyria-mute-drums","lyria-only-bass-drums"].forEach(ve=>{const Re=ie(ve);Re&&(Re.checked=
!1)}),_t()}r(Ze,"resetControls");function ln(Q){It(),v&&fetch("/api/gemini/music/cancel",he({method:"\
POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({session_id:v})})).catch(()=>{}),
v=null,T=!1,ge(),ut(),hideModal("lyria-studio-modal")}r(ln,"closeAndCleanup");function $n(Q){if(!isLyriaRealtimeModel()){
showToast("Lyria RealTime \u30E2\u30C7\u30EB\u3092\u9078\u629E\u3057\u3066\u304B\u3089\u958B\u3044\u3066\u304F\u3060\u3055\u3044",
"warning",!0);return}const re=ie("lyria-studio-modal");if(re&&re.classList.contains("modal-open")&&v){
if(Q&&typeof Q=="string"){const ve=ie("lyria-prompt-rows");ve&&(ve.innerHTML=""),xe(Q,1)}return}if(v&&
Ge(),Ze(),Q&&typeof Q=="string"){const ve=ie("lyria-prompt-rows");ve&&(ve.innerHTML=""),xe(Q,1)}v=null,
T=!1,ge(),ut(),se("\u6E96\u5099\u5B8C\u4E86","idle"),showModal("lyria-studio-modal")}r($n,"open");function Gn(){
const Q=ie("lyria-open-studio-btn");Q&&Q.addEventListener("click",()=>$n(""));const re=ie("lyria-stu\
dio-close");re&&re.addEventListener("click",()=>ln(!1));const je=ie("lyria-play-btn");je&&je.addEventListener(
"click",()=>{if(!v){bt();return}St("PLAY")});const ve=ie("lyria-pause-btn");ve&&ve.addEventListener(
"click",()=>St("PAUSE"));const Re=ie("lyria-stop-btn");Re&&Re.addEventListener("click",()=>St("STOP"));
const et=ie("lyria-reset-btn");et&&et.addEventListener("click",()=>St("RESET_CONTEXT"));const yt=ie(
"lyria-add-prompt-btn");yt&&yt.addEventListener("click",()=>xe("",1));const ct=ie("lyria-apply-promp\
ts-btn");ct&&ct.addEventListener("click",en);const vt=ie("lyria-apply-config-btn");vt&&vt.addEventListener(
"click",$e);const jt=ie("lyria-save-btn");jt&&jt.addEventListener("click",Je),_t(),Ze(),window.openLyriaStudio=
$n}r(Gn,"init");function Pn(){oe||ln(!1)}return r(Pn,"requestClose"),{init:Gn,open:$n,requestClose:Pn}})();
Ei.init(),window.closeLyriaStudio=()=>Ei.requestClose(),(()=>{let u=null,f=null,h=null;const v="voic\
eDockSettingsOpen",_="\u4F1A\u8A71\u306E\u6587\u5B57\u8D77\u3053\u3057\u304C\u3053\u3053\u306B\u8868\u793A\u3055\u308C\u307E\u3059\u3002",
T=r(ce=>document.getElementById(ce),"$");function A(){return isStsModel()&&voiceStudioUiEnabled!==!1}
r(A,"isStudioMode");function M(){const ce=get("model-select")?get("model-select").value:"",xe=T("voi\
ce-studio-title");xe&&(ce==="gpt-transcribe"||ce==="gpt-live-transcribe"||ce==="grok-voice-transcrib\
e-2.0-file"?xe.textContent="\u97F3\u58F0\u6587\u5B57\u8D77\u3053\u3057\u30B9\u30BF\u30B8\u30AA":ce===
"gemini-3.5-live-translate-preview"?xe.textContent="\u30EA\u30A2\u30EB\u30BF\u30A4\u30E0\u97F3\u58F0\u7FFB\u8A33\u30B9\u30BF\u30B8\u30AA":
xe.textContent="\u97F3\u58F0\u30B9\u30BF\u30B8\u30AA")}r(M,"updateTitle");function $(){const ce=T("v\
oice-studio-transcript");ce&&(ce.innerHTML=`<div class="voice-studio-placeholder text-[10px] text-gr\
ay-500">${_}</div>`);const xe=T("sts-live-transcript");xe&&(xe.innerHTML="",xe.classList.add("hidden"))}
r($,"resetTranscript");function D(ce,xe,Fe){const De=ce.querySelectorAll(".voice-studio-line");let _t=null;
for(let ut=De.length-1;ut>=0;ut--)if(De[ut].dataset.role===xe){_t=De[ut];break}if(_t)_t.innerHTML=Fe;else{
const ut=ce.querySelector(".voice-studio-placeholder");ut&&ut.remove();const It=document.createElement(
"div");It.className="voice-studio-line",It.dataset.role=xe,It.innerHTML=Fe,ce.appendChild(It)}ce.classList.
remove("hidden"),ce.scrollTop=ce.scrollHeight}r(D,"writeLine");function G(ce,xe){if(!xe||!String(xe).
trim()||!A())return;const _t=`<span class="${ce==="user"?"text-cyan-300":"text-gray-100"} font-bold"\
>${escapeHtml(ce==="user"?"\u3042\u306A\u305F":"AI")}:</span> <span class="text-gray-200">${escapeHtml(
xe)}</span>`;[T("voice-studio-transcript"),T("sts-live-transcript")].filter(Boolean).forEach(ut=>D(ut,
ce,_t))}r(G,"log");function ne(ce,xe=!0){const Fe=T("sts-panel"),De=T("sts-settings-toggle");if(Fe&&
Fe.classList.toggle("settings-open",!!ce),De&&De.setAttribute("aria-expanded",ce?"true":"false"),xe)
try{localStorage.setItem(v,ce?"1":"0")}catch{}}r(ne,"setSettingsOpen");function oe(){try{return localStorage.
getItem(v)==="1"}catch{return!1}}r(oe,"readSettingsOpen");let pe=null;function ie(){const ce=get("mo\
del-select")?get("model-select").value:"";ce!==pe&&(pe=ce,$()),ne(oe(),!1),M()}r(ie,"syncDock");function he(){
const ce=T("sts-panel"),xe=T("voice-studio-panel-host");ce&&xe&&ce.parentNode!==xe&&(u=ce.parentNode,
f=ce.nextSibling,xe.appendChild(ce));const Fe=T("file-preview"),De=T("voice-studio-file-host");Fe&&De&&
Fe.parentNode!==De&&(h=Fe.parentNode,De.appendChild(Fe),De.classList.remove("hidden"))}r(he,"movePan\
elIntoModal");function se(){const ce=T("sts-panel");ce&&u&&ce.parentNode!==u&&(f&&f.parentNode===u?u.
insertBefore(ce,f):u.appendChild(ce));const xe=T("file-preview");xe&&h&&xe.parentNode!==h&&h.appendChild(
xe);const Fe=T("voice-studio-file-host");Fe&&Fe.classList.add("hidden"),u=null,f=null,h=null}r(se,"m\
ovePanelBack");function Le(){if(!A())return;he();const ce=T("sts-panel");ce&&ce.classList.remove("hi\
dden"),M(),window.VoiceStudioOpen=!0,showModal("voice-studio-modal")}r(Le,"open");function le(){window.
VoiceStudioOpen=!1,se(),hideModal("voice-studio-modal")}r(le,"close");function ge(){window.VoiceStudioOpen&&
le()}r(ge,"closeIfOpen");function _e(){window.VoiceStudioOpen=!1;const ce=T("voice-studio-open-btn");
ce&&ce.addEventListener("click",()=>Le());const xe=T("voice-studio-close");xe&&xe.addEventListener("\
click",()=>le());const Fe=T("sts-settings-toggle");Fe&&Fe.addEventListener("click",()=>{const De=T("\
sts-panel");ne(!(De&&De.classList.contains("settings-open")))}),window.VoiceStudio={open:Le,close:le,
closeIfOpen:ge,log:G,isStudioMode:A,syncDock:ie},ie()}return r(_e,"init"),{init:_e}})().init();let rn=null;
function is(){if(rn&&(rn.stop(),rn=null),Tn){try{Tn.pause()}catch{}try{Tn.src=""}catch{}Tn=null}}r(is,
"stopStsPlayback");async function cs(u){is();const f=new Audio;return f.src=u,f.preload="auto",f.autoplay=
!0,f.playsInline=!0,Tn=f,await f.play(),new Promise(h=>{f.onended=()=>h("ended"),f.onerror=()=>h("er\
ror")})}r(cs,"playStsAudio");function ss(){if(An.isActive()){An._cancel();return}Lt&&Lt.state==="rec\
ording"&&(ti=!0,Lt.stop())}r(ss,"cancelRecording");function $i(){if(isStsModel())return{audio:!0};const f=navigator.
mediaDevices&&navigator.mediaDevices.getSupportedConstraints?navigator.mediaDevices.getSupportedConstraints():
{},h={channelCount:1};return f.echoCancellation&&(h.echoCancellation=!1),f.noiseSuppression&&(h.noiseSuppression=
!1),f.autoGainControl&&(h.autoGainControl=!1),{audio:h}}r($i,"getMicCaptureConstraints"),get("mic-bt\
n").onclick=async()=>{if(abortController){showToast("\u56DE\u7B54\u751F\u6210\u4E2D\u3067\u3059\u3002\u5B8C\u4E86\u307E\u3067\u304A\u5F85\u3061\u3044\u305F\u3060\u304F\u304B\u3001\u505C\u6B62\u3057\u3066\u304F\u3060\u3055\u3044\u3002",
"warning",!0);return}if(uploadProgressState.active>0){showToast("\u30D5\u30A1\u30A4\u30EB\u306E\u9001\u4FE1\u30FB\u51E6\u7406\u4E2D\u3067\u3059\u3002\u3057\u3070\u3089\u304F\u304A\u5F85\u3061\u304F\u3060\u3055\u3044\u3002",
"warning",!0);return}if(An.isActive()){get("mic-btn").classList.remove("bg-red-600","animate-pulse"),
get("mic-btn").classList.add("bg-gray-700"),An.stop();return}if(Lt&&Lt.state==="recording"){Lt.stop(),
get("mic-btn").classList.remove("bg-red-600","animate-pulse"),get("mic-btn").classList.add("bg-gray-\
700"),isStsModel()||on("\u9332\u97F3\u3092\u51E6\u7406\u4E2D\u2026","processing"),isStsModel()&&setStsStatus(
"Processing...",!0);return}try{if(isStsModel())try{const h=new Audio;h.src="data:audio/wav;base64,Uk\
lGRiQAAABXQVZFRm10IBAAAAABAAEARKwAAIhYAQACABAAZGF0YQAAAAA=",h.play().catch(()=>{})}catch{}if(isRealtimeSessionModel()){
await An.start();return}isStsModel()||(Mi(),on("\u9332\u97F3\u6E96\u5099\u4E2D\u2026","processing"));
const u=await navigator.mediaDevices.getUserMedia($i());Lt=new MediaRecorder(u),Rn=[],ti=!1;const f=isStsModel();
Lt.ondataavailable=h=>Rn.push(h.data),Lt.onstop=async()=>{if(ti){Rn=[],get("file-preview").classList.
add("hidden"),u.getTracks().forEach(A=>A.stop()),Un(),hn(),f||(on("\u9332\u97F3\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F",
"idle"),qn=setTimeout(()=>on("","hidden"),900)),isStsModel()&&setStsStatus("Canceled",!1),setTimeout(
()=>{isStsModel()&&setStsStatus("Tap to speak",!1)},800);return}const h=new Blob(Rn,{type:"audio/web\
m"}),v=new File([h],"recording.webm",{type:"audio/webm"}),_=new FormData;_.append("file",v),get("fil\
e-preview").classList.remove("hidden");const T=f;get("file-name").innerText=T?"Processing voice...":
"Transcribing...";try{if(T){if(!currentThreadId){const se=await(await apiFetch(CHAT_CONFIG.urls.handleThreads,
{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({is_temporary:temporaryChatEnabled})})).
json();currentThreadId=se.id!==null&&se.id!==void 0?String(se.id):se.id,setTemporaryChatUiState(!!(se&&
se.is_temporary)),setCurrentChatHeaderTitle(se&&se.title),applyTemporaryChatRuntimeMeta(se||{}),ensureTemporaryChatHeartbeat(
!0),history.pushState({},"","/c/"+se.id),get("welcome-screen").classList.add("hidden")}currentThreadId&&
activeSkill&&(threadSkillMap[currentThreadId]=activeSkill,pendingSkillForNewThread=null),_.append("m\
odel",get("model-select").value),_.append("thread_id",currentThreadId),get("sts-voice")&&_.append("s\
ts_voice",get("sts-voice").value||""),get("sts-reasoning-effort")&&_.append("sts_reasoning_effort",get(
"sts-reasoning-effort").value||""),get("sts-speed")&&_.append("sts_speed",get("sts-speed").value||""),
get("sts-rate-in")&&_.append("sts_rate_in",get("sts-rate-in").value||""),get("sts-rate-out")&&_.append(
"sts_rate_out",get("sts-rate-out").value||""),get("sts-thinking-level")&&_.append("sts_thinking_leve\
l",get("sts-thinking-level").value||""),get("sts-include-thoughts")&&_.append("sts_include_thoughts",
get("sts-include-thoughts").checked?"true":""),setStsStatus("Sending audio...",!0);const A=await apiFetch(
"/sts",{method:"POST",body:_});if(!A.ok){const he=await A.json().catch(()=>({}));throw new Error(he.
error||"Speech-to-speech failed")}const M=A.body.getReader(),$=new TextDecoder;let D="",G=null,ne=null;
stsOpt("sts-auto-play")&&(ne=new Mn,rn=ne),setStsStatus(isTranscriptionModel()?"Transcribing...":"Pr\
ocessing audio...",!0);let oe=!0,pe="",ie="";for(;;){const{done:he,value:se}=await M.read();if(he)break;
D+=$.decode(se,{stream:!0});const Le=D.split(`
`);D=Le.pop();for(const le of Le){if(!le.trim())continue;const ge=JSON.parse(le);if(ge.error)throw new Error(
ge.error);ge.audio_delta&&ne&&(oe&&(setStsStatus("Playing response...",!1),oe=!1),await ne.addChunk(
ge.audio_delta)),ge.input_delta&&(pe+=ge.input_delta,window.VoiceStudio&&window.VoiceStudio.log("use\
r",pe)),ge.transcript_delta&&(ie+=ge.transcript_delta,window.VoiceStudio&&window.VoiceStudio.log("as\
sistant",ie)),(ge.final||ge.audio_url)&&(G=ge)}}window.VoiceStudio&&!pe.trim()&&window.VoiceStudio.log(
"user","\uFF08\u97F3\u58F0\u30E1\u30C3\u30BB\u30FC\u30B8\uFF09"),G&&(G.audio_url||G.transcription_only)&&
(stsOpt("sts-auto-restart")&&isStsModel()?setTimeout(()=>{setStsStatus("Listening...",!0),get("mic-b\
tn").click()},500):setStsStatus("Tap to speak",!1),await loadMessages(currentThreadId))}else{const A=get(
"set-mic-transcribe-mode");if(!!(A&&A.value==="llm")&&!supportsAudioInputModel()){showToast("\u73FE\u5728\u306E\u30E2\u30C7\u30EB\u306F\
LLM\u97F3\u58F0\u6587\u5B57\u8D77\u3053\u3057\uFF08\u97F3\u58F0\u5165\u529B\uFF09\u306B\u5BFE\u5FDC\u3057\u3066\u3044\u307E\u305B\u3093",
"error",!0);return}_.append("llm_model",get("model-select")&&get("model-select").value||"");const D=await(await apiFetch(
CHAT_CONFIG.urls.transcribe,{method:"POST",body:_})).json();if(D.transcript){const G=get("prompt-inp\
ut");G.value+=(G.value?" ":"")+D.transcript,G.style.height="auto",G.style.height=G.scrollHeight+"px"}else
showToast(D.error||"Transcription failed","error",!0)}}catch(A){showToast("Audio processing error: "+
A.message,"error",!0)}finally{get("file-preview").classList.add("hidden"),u.getTracks().forEach(A=>A.
stop()),Un(),hn(),T||on("","hidden"),T&&setStsStatus("Tap to speak",!1)}},Lt.start(),get("mic-btn").
classList.remove("bg-gray-700"),get("mic-btn").classList.add("bg-red-600","animate-pulse"),isStsModel()||
(on("\u9332\u97F3\u4E2D\u2026","recording"),Qi(u)),Zi(u),isStsModel()&&setStsStatus("Recording... Ta\
p to stop",!0)}catch{hn(),isStsModel()||on("","hidden"),alert("Microphone access denied or not avail\
able.")}};const En=r((u,f)=>{if(!u)return;const h=u.querySelector("span");h?h.textContent=f:u.textContent=
f},"setLibBtnLabel");window.updateLibSelectionUi=function(){lib.selected||(lib.selected=new Set);const u=lib.
selected.size,f=get("lib-del-btn"),h=get("lib-download-btn"),v=get("lib-attach-btn"),_=get("lib-rena\
me-btn"),T=get("lib-usage-btn");if(f&&(f.disabled=u===0,En(f,u?`\u524A\u9664 (${u})`:"\u524A\u9664")),
h&&(h.disabled=u===0,En(h,u?`\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9 (${u})`:"\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9")),
v&&(v.disabled=u===0,En(v,u?`\u6DFB\u4ED8 (${u})`:"\u6DFB\u4ED8")),_&&(_.disabled=u!==1,En(_,"\u540D\u524D\u5909\u66F4")),
T&&(T.disabled=u!==1,En(T,"\u4F7F\u7528\u30C1\u30E3\u30C3\u30C8")),lib.modal){const A=window.matchMedia(
"(max-width: 768px)").matches;lib.modal.classList.toggle("lib-selecting",A&&u>0)}};function Pi(u){lib.
attachMode=!!u}r(Pi,"setLibAttachMode");const Ii=r((u=!1)=>{Pi(u),showModal("lib-modal"),loadLibraryFiles(),
location.pathname!=="/library"&&history.pushState({modal:"library"},"","/library")},"openLibModal");
if(window.closeLibModal=(u=!1)=>{window.__libProjectAttachCallback=null,hideModal("lib-modal"),!u&&location.
pathname==="/library"&&history.back()},get("lib-btn").onclick=()=>Ii(!1),get("lib-del-btn").onclick=
deleteSelectedFiles,get("lib-download-btn")&&(get("lib-download-btn").onclick=()=>downloadSelectedLibraryFiles()),
get("lib-attach-btn")&&(get("lib-attach-btn").onclick=()=>{if(typeof window.__libProjectAttachCallback==
"function"){const u=window.__libProjectAttachCallback;window.__libProjectAttachCallback=null,u(Array.
from(lib.selected||[]));return}attachSelectedLibraryFiles()}),get("lib-rename-btn")&&(get("lib-renam\
e-btn").onclick=()=>renameSelectedLibraryFile()),get("lib-usage-btn")&&(get("lib-usage-btn").onclick=
()=>showSelectedFileUsage()),get("upload-lib-btn")&&(get("upload-lib-btn").onclick=()=>Ii(!0)),get("\
lib-search")){let u=null;get("lib-search").oninput=()=>{lib.searchQuery=(get("lib-search").value||"").
trim(),u&&clearTimeout(u),u=setTimeout(()=>loadLibraryFiles(),250)}}if(get("lib-sort")){const u=localStorage.
getItem(LIB_SORT_KEY)||"newest";get("lib-sort").value=u,get("lib-sort").onchange=()=>{const f=get("l\
ib-sort").value||"newest";localStorage.setItem(LIB_SORT_KEY,f),loadLibraryFiles()}}get("lib-favorite\
-filter-btn")&&(lib.favoritesOnly=localStorage.getItem(LIB_FAVORITES_ONLY_KEY)==="true",get("lib-fav\
orite-filter-btn").onclick=()=>{lib.favoritesOnly=!lib.favoritesOnly,localStorage.setItem(LIB_FAVORITES_ONLY_KEY,
String(lib.favoritesOnly)),loadLibraryFiles()}),get("lib-load-more-btn")&&(get("lib-load-more-btn").
onclick=()=>loadLibraryFiles(!0));const as=r(()=>{editingSkillUuid=null,get("skill-modal-title").textContent=
"Create New Skill",get("save-skill-btn").innerText="Create Skill",showModal("skill-modal"),get("skil\
l-name").value="",get("skill-desc").value="",get("skill-inst").value="",location.pathname!=="/skill"&&
history.pushState({modal:"skill"},"","/skill")},"openSkillModal");window.closeSkillModal=(u=!1)=>{hideModal(
"skill-modal"),!u&&location.pathname==="/skill"&&history.back()},get("add-skill-btn").onclick=()=>as(),
get("save-skill-btn").onclick=async()=>{const u=get("skill-name").value,f=get("skill-desc").value,h=get(
"skill-inst").value;if(u&&h){const v=editingSkillUuid?"PUT":"POST",_=editingSkillUuid?`/api/skills/${editingSkillUuid}`:
CHAT_CONFIG.urls.handleSkills;await apiFetch(_,{method:v,headers:{"Content-Type":"application/json"},
body:JSON.stringify({name:u,description:f,instruction:h})}),window.closeSkillModal(),loadSkills(),editingSkillUuid&&
activeSkill&&activeSkill.uuid===editingSkillUuid&&(activeSkill.name=u,activeSkill.instruction=h,applyActiveSkill(
activeSkill))}else alert("Name and Instruction are required.")},document.addEventListener("click",function(u){
if(u.target.closest(".edit-btn")){const h=u.target.closest(".edit-btn").getAttribute("data-id");beginEditMessage(
h)}if(u.target.closest(".code-toggle")){const f=u.target.closest(".code-toggle"),h=f.closest(".code-\
wrapper");if(!h)return;const v=h.classList.toggle("collapsed");h.setAttribute("data-collapsed",v?"tr\
ue":"false"),f.setAttribute("aria-expanded",v?"false":"true"),f.innerHTML=v?'<i class="fas fa-chevro\
n-down"></i>':'<i class="fas fa-chevron-up"></i>',f.title=v?"\u5C55\u958B":"\u6298\u308A\u305F\u305F\u3080",
f.setAttribute("aria-label",v?"\u5C55\u958B":"\u6298\u308A\u305F\u305F\u3080")}if(u.target.closest("\
.download-btn")){const f=u.target.closest(".download-btn"),h=f.getAttribute("data-code"),v=(f.getAttribute(
"data-lang")||"txt").toLowerCase();if(h)try{const _=decodeURIComponent(h),T=new Blob([_],{type:"text\
/plain"}),A=URL.createObjectURL(T),M=document.createElement("a");M.href=A;let D={python:"py",javascript:"\
js",typescript:"ts",markdown:"md",html:"html",css:"css",json:"json",xml:"xml",sql:"sql",bash:"sh",sh:"\
sh",shell:"sh",zsh:"sh",c:"c",cpp:"cpp",csharp:"cs",cs:"cs",java:"java",kotlin:"kt",swift:"swift",go:"\
go",rust:"rs",ruby:"rb",php:"php",perl:"pl",lua:"lua",r:"r",matlab:"m",yaml:"yaml",yml:"yaml",toml:"\
toml",ini:"ini",plaintext:"txt",text:"txt"}[v]||v;(v.length>8||/[^a-z0-9]/.test(v))&&(D="txt");let G=`\
code.${D}`;v==="dockerfile"&&(G="Dockerfile"),v==="makefile"&&(G="Makefile"),M.download=G,document.body.
appendChild(M),M.click(),document.body.removeChild(M),URL.revokeObjectURL(A)}catch(_){console.error(
"Download failed",_)}}if(u.target.closest(".coding-target-btn")&&selectCodingTargetFromButton(u.target.
closest(".coding-target-btn")),u.target.closest(".copy-btn")){const f=u.target.closest(".copy-btn"),
h=f.getAttribute("data-code");h&&window.copyCode(f,h)}if(u.target.closest(".html-preview-btn")){const h=u.
target.closest(".html-preview-btn").getAttribute("data-code");h&&openHtmlCodePreview(h)}if(u.target.
closest(".canvas-preview-btn")){const f=u.target.closest(".canvas-preview-btn");previewCanvasCodeFromButton(
f)}}),document.querySelectorAll(".modal-overlay").forEach(u=>{u.addEventListener("click",f=>{f.target===
u&&pi(u.id)})}),currentThreadId?loadMessages(currentThreadId):schedulePromptTokenEstimate(!0)});function updateFilePreview(){
const e=get("file-preview"),t=get("file-name"),n=get("upload-total-progress"),i=get("upload-total-pr\
ogress-bar"),a=get("file-preview-thumbs"),o=get("upload-modal-status-text"),l=get("upload-modal-tota\
l-progress"),c=get("upload-modal-total-progress-bar");if(!e||!t)return;if(a){const C=document.querySelectorAll(
"#upload-list .upload-row");a.innerHTML="",C.forEach((E,j)=>{const H=E.getAttribute("data-local-url"),
J=E.getAttribute("data-filename"),q=E.querySelector("img.upload-preview")!==null;let I;if(q){let L=H;
if(!L&&J){const O=J.replace(/^\d+\//,"");L=buildAttachmentPreviewUrl(O)}L&&(I=document.createElement(
"img"),I.src=L,I.className="thumb-item shadow-sm",I.dataset.viewerSrc=L,I.dataset.viewerFilename=J||
L.split("/").pop(),I.uploadRow=E,I.onclick=function(O){O.preventDefault(),openImageViewer(this.dataset.
viewerSrc,".thumb-item",this)},I.onerror=function(){this.parentElement.replaceChild(d("ERR"),this)})}
I||(I=d("FILE")),I.style.animationDelay=`${j*32}ms`,a.appendChild(I)}),C.length>0?a.classList.remove(
"hidden"):a.classList.add("hidden")}function d(C){const E=document.createElement("div");return E.className=
"thumb-item bg-gray-800 flex items-center justify-center text-gray-500 text-[9px] shadow-sm font-bol\
d",E.innerText=C,E}r(d,"createFileThumb");const m=collectImageUrlsForSend(),g=uploadProgressState.total,
b=uploadProgressState.completed,y=uploadProgressState.active;g===0&&(e.classList.add("hidden"),n&&n.
classList.add("hidden"),l&&l.classList.add("hidden"),a&&a.classList.add("hidden"));const w=get("send\
-btn"),x=get("mic-btn"),k=get("mask-btn"),S=isStopMode;if(y>0?(w&&(w.disabled=!0),x&&(x.disabled=!0),
k&&(k.disabled=!0)):S||(w&&(w.disabled=!1),x&&(x.disabled=!1),k&&(k.disabled=!1)),y>0){const C=`Prep\
aring... (${b}/${g})`;e.classList.remove("hidden"),t.innerText=C,o&&(o.innerText=`(${b}/${g})`);let E=b*
100,j=0;for(let q in uploadProgressState.perFilePct)E+=uploadProgressState.perFilePct[q],j++;const H=g>
0?E/(g*100)*100:0,J=`${Math.min(100,H)}%`;n&&i&&(n.classList.remove("hidden"),i.style.width=J),l&&c&&
(l.classList.remove("hidden"),c.style.width=J)}else o&&(o.innerText=""),l&&l.classList.add("hidden"),
m.length>0?(e.classList.remove("hidden"),t.innerText=`${m.length} files ready`,n&&n.classList.add("h\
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
rker-color]").forEach(m=>{const g=normalizeMarkerHexColor(m.getAttribute("data-marker-color"));m.classList.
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
maskMode),c&&c.classList.toggle("hidden",markerState.maskMode);const d=get("marker-tool-draw"),m=get(
"marker-tool-auto");d&&(d.textContent=markerState.maskMode?"\u30D6\u30E9\u30B7":"\u30DE\u30FC\u30AB\u30FC"),
m&&(m.classList.toggle("hidden",!markerState.maskMode),m.classList.toggle("active",e==="auto")),d&&d.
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
o<=1)return;const l=(n-a)/2,c=(i-o)/2,d=a*markerView.scale,m=o*markerView.scale,g=Math.min(n*.45,Math.
max(24,n*.12)),b=Math.min(i*.45,Math.max(24,i*.12)),y=g-l-d,w=n-g-l,x=b-c-m,k=i-b-c,S=r((C,E,j)=>Number.
isFinite(C)?E>j?(E+j)/2:Math.min(j,Math.max(E,C)):0,"clampOffset");markerView.offsetX=S(markerView.offsetX,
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
height);const n=r((l,c,d=null,m=!1)=>{if(!l)return;const g=Math.max(0,l.x),b=Math.max(0,l.y),y=Math.
max(1,l.w),w=Math.max(1,l.h);d&&(t.fillStyle=d,t.fillRect(g,b,y,w)),t.save(),m&&t.setLineDash([6,4]),
t.strokeStyle=c,t.lineWidth=2,t.strokeRect(g+.5,b+.5,Math.max(1,y-1),Math.max(1,w-1)),t.restore()},"\
drawRect"),i=markerState.cropRect,a=i&&i.x===0&&i.y===0&&Math.abs(i.w-e.width)<1&&Math.abs(i.h-e.height)<
1;if(i&&(markerState.mode==="crop"||!a)){t.fillStyle="rgba(0,0,0,0.35)",t.fillRect(0,0,e.width,e.height);
const l=Math.max(0,i.x),c=Math.max(0,i.y),d=Math.max(1,i.w),m=Math.max(1,i.h);t.clearRect(l,c,d,m),markerState.
mode==="crop"?n(i,"rgba(250,204,21,0.9)"):n(i,"rgba(250,204,21,0.4)")}if(markerState.mode==="crop"||
markerState.mode!=="mosaic")return;(Array.isArray(markerState.mosaicRects)?markerState.mosaicRects:[]).
forEach(l=>n(l,"rgba(250,204,21,0.9)","rgba(250,204,21,0.10)")),markerState.mosaicPreviewRect&&n(markerState.
mosaicPreviewRect,"rgba(56,189,248,0.95)","rgba(56,189,248,0.14)",!0)}r(renderCropOverlay,"renderCro\
pOverlay");function collectImageUrlsForSend(){return collectAttachmentItemsForSend().map(e=>e.path)}
r(collectImageUrlsForSend,"collectImageUrlsForSend");function collectAttachmentItemsForSend(){const e=[],
t=new Map,n=r((a,o,l)=>{const c=normalizeAttachmentPath(a);if(!c)return;const d=normalizeAttachmentSource(
o),m=normalizeAttachmentDisplayName(l)||getAttachmentNameForPath(c),g=t.get(c);if(g===void 0){const w=e.
length;t.set(c,w),e.push({path:c,source:d,name:m});return}const b=e[g];if(!b)return;const y=normalizeAttachmentSource(
b.source);(y==="unknown"&&d!=="unknown"||y==="library"&&d==="upload")&&(b.source=d),!normalizeAttachmentDisplayName(
b.name)&&m&&(b.name=m)},"pushItem"),i=get("upload-list");return i&&i.querySelectorAll("[data-filenam\
e]").forEach(a=>{const o=a.getAttribute("data-filename");n(o,getRowAttachmentSource(a),getRowAttachmentName(
a));const l=a.getAttribute("data-original-filename");a.dataset.attachOriginal==="1"&&n(l,getRowOriginalAttachmentSource(
a),getAttachmentNameForPath(l))}),currentImageUrls&&currentImageUrls.length&&currentImageUrls.forEach(
a=>{n(a,getAttachmentSourceForPath(a),getAttachmentNameForPath(a))}),e}r(collectAttachmentItemsForSend,
"collectAttachmentItemsForSend");function collectUploadedImageUrlsForSend(){return collectAttachmentItemsForSend().
filter(e=>normalizeAttachmentSource(e.source)==="upload").map(e=>e.path)}r(collectUploadedImageUrlsForSend,
"collectUploadedImageUrlsForSend");function purgeUnsupportedAttachments(e=!0){const t=getModelMediaSupport(
get("model-select").value);let n=0,i=0;if(Array.isArray(currentImageUrls)&&currentImageUrls.length){
const o=[];currentImageUrls.forEach(l=>{const c=normalizeAttachmentPath(l);if(!c)return;const d=isAudioPath(
c),m=isVideoPath(c);if(d&&!t.audio||m&&!t.video){d&&(n+=1),m&&(i+=1);return}o.push(c)}),o.length!==currentImageUrls.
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
{modal:"marker"},"","/edit-image"),o&&(o.onload=()=>{if(!get("marker-stage")||!l)return;const m=Math.
max(1,Math.floor(o.clientWidth)),g=Math.max(1,Math.floor(o.clientHeight));l.width=m,l.height=g,l.style.
width=`${m}px`,l.style.height=`${g}px`,l.style.left="0px",l.style.top="0px",c&&(c.width=m,c.height=g,
c.style.width=`${m}px`,c.style.height=`${g}px`,c.style.left="0px",c.style.top="0px"),markerState.naturalWidth=
o.naturalWidth||m,markerState.naturalHeight=o.naturalHeight||g;const b=l.getContext("2d");b&&b.clearRect(
0,0,l.width,l.height),prepareMarkerBaseCanvas(o,m,g),saveMarkerHistory(),markerState.mode==="crop"&&
!markerState.cropRect&&resetCropRectToFull(),renderCropOverlay(),resetMarkerTransform()},o.src=n)}r(
openMarkerModalForRow,"openMarkerModalForRow");let uploadProgressState={total:0,completed:0,active:0,
perFilePct:{}};const uploadCancelTokens=new Set;let uploadGeneration=0;function isUploadCancelled(e){
return!!(e&&(e.generation!==void 0&&e.generation!==uploadGeneration||e.uploadId&&uploadCancelTokens.
has(e.uploadId)||e.row&&!e.row.isConnected))}r(isUploadCancelled,"isUploadCancelled");function updateGlobalUploadProgress(e,t){
uploadProgressState.perFilePct.hasOwnProperty(e)&&(uploadProgressState.perFilePct[e]=t,updateFilePreview())}
r(updateGlobalUploadProgress,"updateGlobalUploadProgress");function resetUploadState(){uploadGeneration++,
browserFastLocalFiles.forEach(l=>{const c=l&&l.rowObj?l.rowObj.row:null,d=c?c.getAttribute("data-loc\
al-url"):null;d&&URL.revokeObjectURL(d)}),browserFastLocalFiles.clear(),currentImageUrls=[],currentMaskImage=
null,uploadProgressState={total:0,completed:0,active:0,perFilePct:{}},uploadCancelTokens.clear(),markerAppliedUploads.
clear();const e=get("file-preview");e&&e.classList.add("hidden");const t=get("file-preview-thumbs");
t&&(t.innerHTML="",t.classList.add("hidden"));const n=get("upload-list");n&&(n.innerHTML='<div class\
="text-xs text-gray-500">\u307E\u3060\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u304C\u3042\u308A\u307E\u305B\u3093\u3002</div>'),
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
m=String(d.facingMode||"").toLowerCase();m==="user"||m==="environment"?cameraCaptureFacingMode=m:cameraCaptureFacingMode=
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
const l=await new Promise((d,m)=>{t.toBlob(g=>{g?d(g):m(new Error("\u753B\u50CF\u306E\u751F\u6210\u306B\u5931\u6557\u3057\u307E\u3057\u305F"))},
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
"gif"].includes(l),d=buildFileUrl(e),m=c?buildAttachmentPreviewUrl(e):d,g=`lib_${Date.now()}_${Math.
random().toString(36).slice(2,8)}`,b=document.createElement("div");b.className="upload-row ui-enter \
bg-gray-900/60 rounded p-2",b.dataset.uploadId=g,b.setAttribute("data-filename",e),b.dataset.fileSource=
n,b.dataset.displayName=o,b.dataset.defaultDisplayName=o,b.dataset.sendNameCustomized="";const y=escapeHtml(
o),w=c&&!browserFastModeEnabled?'<button class="upload-marker text-[10px] border rounded px-2 py-1">\
\u753B\u50CF\u7DE8\u96C6</button>':"",x=c?`<img src="${m}" loading="lazy" decoding="async" class="up\
load-preview w-12 h-12 object-cover rounded border border-gray-700 cursor-pointer" alt="${y}">`:'<di\
v class="upload-preview w-12 h-12 bg-gray-800 rounded border border-gray-700 flex items-center justi\
fy-center text-gray-400 text-sm cursor-pointer">FILE</div>';b.innerHTML=`
                <div class="flex items-center gap-3">
                    ${x}
                    <div class="flex-1 min-w-0">
                        <div class="truncate text-xs text-gray-200">${y}</div>
                        <div class="flex items-center gap-2">
                            <div class="upload-status text-[10px] text-gray-400">ready</div>
                            <span class="upload-marker-tag hidden">\u7DE8\u96C6\u6E08\u307F</span>
                        </div>
                    </div>
                    <div class="flex items-center gap-1">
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
            `;const k=b.querySelector(".upload-preview");k&&(k.onclick=()=>openFileViewer(d,getRowAttachmentName(
b)||o));const S=b.querySelector(".upload-send-name");S&&(S.onclick=()=>promptRowAttachmentName(b));const C=b.
querySelector(".upload-remove");C&&(C.onclick=()=>{uploadCancelTokens.add(g),browserFastLocalFiles.delete(
g),decrementUploadTotal(g);const j=b.getAttribute("data-filename");j&&(currentImageUrls=currentImageUrls.
filter(H=>H!==j)),setRowMarkerState(b,!1),b.remove(),updateFilePreview(),i.children.length===0&&(i.innerHTML=
'<div class="text-xs text-gray-500">\u307E\u3060\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u304C\u3042\u308A\u307E\u305B\u3093\u3002</div>')});
const E=b.querySelector(".upload-marker");return E&&(E.onclick=()=>openMarkerModalForRow(b)),setAttachmentSourceForPath(
e,n),setAttachmentNameForPath(e,o),i.prepend(b),{row:b,bar:b.querySelector(".upload-progress > div"),
status:b.querySelector(".upload-status"),uploadId:g}}r(addStoredUploadRow,"addStoredUploadRow");function addUploadRow(e){
const t=get("upload-list");if(!t)return null;t.children.length===1&&t.children[0].classList.contains(
"text-gray-500")&&(t.innerHTML="");const n=`up_${Date.now()}_${Math.random().toString(36).slice(2,8)}`,
i=document.createElement("div");i.className="upload-row ui-enter bg-gray-900/60 rounded p-2",i.dataset.
uploadId=n,i.dataset.fileSource="upload";const a=normalizeAttachmentDisplayName(e.name||"file")||"fi\
le";i.dataset.displayName=a,i.dataset.defaultDisplayName=a,i.dataset.sendNameCustomized="";const o=escapeHtml(
a),l=e&&e.type&&e.type.startsWith("image/");let c='<div class="upload-preview w-12 h-12 bg-gray-800 \
rounded border border-gray-700 flex items-center justify-center text-gray-400 text-sm">FILE</div>';const d=l&&
!browserFastModeEnabled?'<button class="upload-marker text-[10px] border rounded px-2 py-1">\u753B\u50CF\u7DE8\u96C6</bu\
tton>':"";let m="";l?(m=URL.createObjectURL(e),c=`<img src="${m}" class="upload-preview w-12 h-12 ob\
ject-cover rounded border border-gray-700 cursor-pointer" alt="${o}">`):(m=URL.createObjectURL(e),c=
'<div class="upload-preview w-12 h-12 bg-gray-800 rounded border border-gray-700 flex items-center j\
ustify-center text-gray-400 text-sm cursor-pointer">FILE</div>'),i.innerHTML=`
                <div class="flex items-center gap-3">
                    ${c}
                    <div class="flex-1 min-w-0">
                        <div class="truncate text-xs text-gray-200">${o}</div>
                        <div class="flex items-center gap-2">
                            <div class="upload-status text-[10px] text-gray-400">\u5F85\u6A5F\u4E2D</div>
                            <span class="upload-marker-tag hidden">\u7DE8\u96C6\u6E08\u307F</span>
                        </div>
                    </div>
                    <div class="flex items-center gap-1">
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
            `,m&&i.setAttribute("data-local-url",m);const g=i.querySelector(".upload-preview");g&&(g.
onclick=()=>{const x=i.getAttribute("data-filename"),k=x?buildFileUrl(x):i.getAttribute("data-local-\
url"),S=normalizeAttachmentDisplayName(i.dataset.displayName)||e.name||x||"";openFileViewer(k,S)});const b=i.
querySelector(".upload-remove");b&&(b.onclick=()=>{uploadCancelTokens.add(n),browserFastLocalFiles.delete(
n),decrementUploadTotal(n);const x=i.getAttribute("data-local-url");x&&URL.revokeObjectURL(x);const k=i.
getAttribute("data-filename");k&&(currentImageUrls=currentImageUrls.filter(S=>S!==k)),setRowMarkerState(
i,!1),i.remove(),updateFilePreview(),t.children.length===0&&(t.innerHTML='<div class="text-xs text-g\
ray-500">\u307E\u3060\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u304C\u3042\u308A\u307E\u305B\u3093\u3002</div>')});
const y=i.querySelector(".upload-marker");y&&(y.onclick=()=>openMarkerModalForRow(i));const w=i.querySelector(
".upload-send-name");return w&&(w.onclick=()=>promptRowAttachmentName(i)),t.prepend(i),{uploadId:n,row:i,
status:i.querySelector(".upload-status"),bar:i.querySelector(".upload-progress > div")}}r(addUploadRow,
"addUploadRow");const CHUNK_THRESHOLD_BYTES=20*1024*1024;async function uploadFileChunked(e,t){if(isUploadCancelled(
t)||!e)return!1;let n=!1;window.ConnectionMonitor&&(window.ConnectionMonitor.operationStarted(),n=!0);
try{const i=await apiFetch("/upload/init",{method:"POST",headers:{"Content-Type":"application/json",
"X-CSRF-Token":csrfToken},body:JSON.stringify({filename:e.name,size:e.size})}),a=await i.json();if(!i.
ok){const b=a&&a.error?a.error:"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u306B\u5931\u6557\u3057\u307E\u3057\u305F";
return t&&t.status&&(t.status.textContent="\u5931\u6557"),showToast(b,"error",!0),!1}const o=a.upload_id,
l=a.chunk_size||10*1024*1024,c=Math.ceil(e.size/l);for(let b=0;b<c;b++){const y=b*l,w=Math.min(e.size,
y+l),x=e.slice(y,w);if(!await new Promise(S=>{const C=new XMLHttpRequest;C.open("POST","/upload/chun\
k",!0),C.setRequestHeader("X-CSRF-Token",csrfToken),C.upload.onprogress=j=>{if(j.lengthComputable&&t&&
t.bar){const H=y+j.loaded,J=Math.min(100,Math.floor(H/e.size*100));t.bar.style.width=`${J}%`,t.status&&
(t.status.textContent=`${J}%`),t.uploadId&&updateGlobalUploadProgress(t.uploadId,J)}window.ConnectionMonitor&&
window.ConnectionMonitor.reportActivity()},C.onload=()=>{C.status>=200&&C.status<300?S(!0):S(!1)},C.
onerror=()=>S(!1);const E=new FormData;E.append("upload_id",o),E.append("index",String(b)),E.append(
"total",String(c)),E.append("chunk",x,e.name),C.send(E)}))return t&&t.status&&(t.status.textContent=
"\u5931\u6557"),showToast("\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0),!1}t&&t.status&&(t.status.textContent="\u51E6\u7406\u4E2D...");const d=await apiFetch("/\
upload/complete",{method:"POST",headers:{"Content-Type":"application/json","X-CSRF-Token":csrfToken},
body:JSON.stringify({upload_id:o})}),m=await d.json();if(d.ok&&m&&m.filename){if(isUploadCancelled(t))
return t.row&&t.row.parentNode&&t.row.remove(),!1;if(t&&t.row){const w=t.row.getAttribute("data-loca\
l-url");w&&URL.revokeObjectURL(w),t.row.removeAttribute("data-local-url");const x=t.row.querySelector(
"img.upload-preview");if(x){const k=m.filename.replace(/^\d+\//,"");x.src=buildAttachmentPreviewUrl(
k)}}const b=normalizeAttachmentPath(m.filename);if(b&&currentImageUrls.push(b),t&&t.row&&(t.row.setAttribute(
"data-filename",b||m.filename),setRowAttachmentSource(t.row,"upload"),b)){const w=isRowAttachmentNameCustomized(
t.row),x=defaultAttachmentDisplayName(b),k=w&&normalizeAttachmentDisplayName(t.row.dataset.displayName)||
x;t.row.dataset.defaultDisplayName=x,setRowAttachmentName(t.row,k)}return b&&setAttachmentSourceForPath(
b,"upload"),t&&t.status&&(t.status.textContent="\u5B8C\u4E86"),updateFilePreview(),(Array.isArray(m.
filenames)&&m.filenames.length?m.filenames:[m.filename]).forEach(w=>addLibraryFileFromPath(w)),!0}const g=m&&
m.error?m.error:"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u306B\u5931\u6557\u3057\u307E\u3057\u305F";return t&&
t.status&&(t.status.textContent="\u5931\u6557"),showToast(g,"error",!0),!1}catch{return t&&t.status&&
(t.status.textContent="\u5931\u6557"),showToast("\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u4E2D\u306B\u30A8\u30E9\u30FC\u304C\u767A\u751F\u3057\u307E\u3057\u305F",
"error",!0),!1}finally{n&&window.ConnectionMonitor&&window.ConnectionMonitor.operationEnded()}}r(uploadFileChunked,
"uploadFileChunked");function uploadFileWithProgress(e,t,n={}){return new Promise(i=>{if(e&&e.size>CHUNK_THRESHOLD_BYTES){
uploadFileChunked(e,t).then(i);return}if(isUploadCancelled(t)){i(!1);return}let a=!1;window.ConnectionMonitor&&
(window.ConnectionMonitor.operationStarted(),a=!0);const o=r(()=>{a&&window.ConnectionMonitor&&(window.
ConnectionMonitor.operationEnded(),a=!1)},"finishUploadOp"),l=new XMLHttpRequest;l.open("POST",CHAT_CONFIG.
urls.upload,!0),l.setRequestHeader("X-CSRF-Token",csrfToken),l.upload.onprogress=d=>{if(d.lengthComputable&&
t&&t.bar){const m=Math.min(100,Math.floor(d.loaded/d.total*100));t.bar.style.width=`${m}%`,t.status&&
(t.status.textContent=`${m}%`),t.uploadId&&updateGlobalUploadProgress(t.uploadId,m)}window.ConnectionMonitor&&
window.ConnectionMonitor.reportActivity()},l.onload=()=>{let d={};try{d=JSON.parse(l.responseText||"\
{}")}catch{}if(l.status>=200&&l.status<300&&d&&d.filename){if(isUploadCancelled(t)){t.row&&t.row.parentNode&&
t.row.remove(),o(),i(!1);return}if(t&&t.row){const b=t.row.getAttribute("data-local-url");b&&URL.revokeObjectURL(
b),t.row.removeAttribute("data-local-url");const y=t.row.querySelector("img.upload-preview");if(y){const w=d.
filename.replace(/^\d+\//,"");y.src=buildAttachmentPreviewUrl(w)}}const m=normalizeAttachmentPath(d.
filename);if(m&&currentImageUrls.push(m),t&&t.row&&(t.row.setAttribute("data-filename",m||d.filename),
setRowAttachmentSource(t.row,"upload"),m)){const b=isRowAttachmentNameCustomized(t.row),y=defaultAttachmentDisplayName(
m),w=b&&normalizeAttachmentDisplayName(t.row.dataset.displayName)||y;t.row.dataset.defaultDisplayName=
y,setRowAttachmentName(t.row,w)}m&&setAttachmentSourceForPath(m,"upload"),t&&t.status&&(t.status.textContent=
"\u5B8C\u4E86"),updateFilePreview(),(Array.isArray(d.filenames)&&d.filenames.length?d.filenames:[d.filename]).
forEach(b=>addLibraryFileFromPath(b)),o(),i(!0)}else{const m=[502,503,504].includes(l.status)||l.status>=
520&&l.status<=527;if(n.cameraCapture&&m&&!d.error&&!isUploadCancelled(t)){t&&t.status&&(t.status.textContent=
"\u5206\u5272\u3057\u3066\u518D\u9001\u4E2D..."),o(),uploadFileChunked(e,t).then(i);return}const g=d&&
d.error?d.error:"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u306B\u5931\u6557\u3057\u307E\u3057\u305F";t&&
t.status&&(t.status.textContent="\u5931\u6557"),showToast(g,"error",!0),o(),i(!1)}},l.onerror=()=>{t&&
t.status&&(t.status.textContent="\u5931\u6557"),showToast("\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u4E2D\u306B\u30A8\u30E9\u30FC\u304C\u767A\u751F\u3057\u307E\u3057\u305F",
"error",!0),o(),i(!1)};const c=new FormData;c.append("file",e),l.send(c)})}r(uploadFileWithProgress,
"uploadFileWithProgress");function isVideoFile(e){return e?e.type&&e.type.startsWith("video/")?!0:VIDEO_EXTS.
includes(getFileExt(e.name||"")):!1}r(isVideoFile,"isVideoFile");function isAudioFile(e){return e?e.
type&&e.type.startsWith("audio/")?!0:AUDIO_EXTS.includes(getFileExt(e.name||"")):!1}r(isAudioFile,"i\
sAudioFile");function encodeWav(e,t){let n=0;e.forEach(m=>{n+=m.length});const i=new Float32Array(n);
let a=0;e.forEach(m=>{i.set(m,a),a+=m.length});const o=new ArrayBuffer(44+i.length*2),l=new DataView(
o),c=r((m,g)=>{for(let b=0;b<g.length;b++)l.setUint8(m+b,g.charCodeAt(b))},"writeString");c(0,"RIFF"),
l.setUint32(4,36+i.length*2,!0),c(8,"WAVE"),c(12,"fmt "),l.setUint32(16,16,!0),l.setUint16(20,1,!0),
l.setUint16(22,1,!0),l.setUint32(24,t,!0),l.setUint32(28,t*2,!0),l.setUint16(32,2,!0),l.setUint16(34,
16,!0),c(36,"data"),l.setUint32(40,i.length*2,!0);let d=44;for(let m=0;m<i.length;m++){const g=Math.
max(-1,Math.min(1,i[m]));l.setInt16(d,g<0?g*32768:g*32767,!0),d+=2}return new Blob([l],{type:"audio/\
wav"})}r(encodeWav,"encodeWav");function pickAudioRecorderType(){if(typeof MediaRecorder=="undefined")
return"";const e=["audio/webm;codecs=opus","audio/webm","audio/ogg;codecs=opus","audio/ogg"];for(const t of e)
if(MediaRecorder.isTypeSupported(t))return t;return""}r(pickAudioRecorderType,"pickAudioRecorderType");
function updateUploadRowFile(e,t){if(!e||!e.row||!t)return;const n=e.row.querySelector(".truncate"),
i=isRowAttachmentNameCustomized(e.row),a=i?normalizeAttachmentDisplayName(e.row.dataset.displayName)||
"file":normalizeAttachmentDisplayName(t.name||"file")||"file";n&&(n.textContent=a),e.row.dataset.displayName=
a,i||(e.row.dataset.defaultDisplayName=a);const o=e.row.getAttribute("data-local-url");o&&URL.revokeObjectURL(
o);const l=URL.createObjectURL(t);e.row.setAttribute("data-local-url",l);const c=t.type&&t.type.startsWith(
"image/"),d=escapeHtml(a),m=c?`<img src="${l}" class="upload-preview w-12 h-12 object-cover rounded \
border border-gray-700 cursor-pointer" alt="${d}">`:'<div class="upload-preview w-12 h-12 bg-gray-80\
0 rounded border border-gray-700 flex items-center justify-center text-gray-400 text-sm cursor-point\
er">FILE</div>',g=e.row.querySelector(".upload-preview");g&&(g.outerHTML=m);const b=e.row.querySelector(
".upload-preview");b&&(b.onclick=()=>{const w=e.row.getAttribute("data-filename"),x=w?buildFileUrl(w):
e.row.getAttribute("data-local-url");openFileViewer(x,getRowAttachmentName(e.row)||a||w||"")});const y=e.
row.querySelector(".upload-marker");y&&y.classList.toggle("hidden",!c),c||(setRowMarkerState(e.row,!1),
e.row.dataset.originalFilename="",e.row.dataset.originalSource="",e.row.dataset.attachOriginal="")}r(
updateUploadRowFile,"updateUploadRowFile");function saveMarkerHistory(){const e=get("marker-canvas");
if(!e)return;const t=e.getContext("2d");if(!t)return;const n=Array.isArray(markerState.mosaicRects)?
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
l=markerView.scale,c={x:0,y:0},d={x:0,y:0},m=[],g=16,b="",y=null,w=null,x=null,k=null,S=null,C=!1,E=null;
const j=r(W=>{const X=e.getBoundingClientRect(),de=(W.clientX-X.left)*(e.width/X.width),ue=(W.clientY-
X.top)*(e.height/X.height);return{x:de,y:ue}},"getPoint"),H=r((W,X)=>({x:(W.x+X.x)/2,y:(W.y+X.y)/2}),
"getMid"),J=r((W,X)=>Math.hypot(W.x-X.x,W.y-X.y),"getDist");let q=!1;const I=r(()=>{w||(w=document.createElement(
"canvas"),x=w.getContext("2d")),k||(k=document.createElement("canvas"),S=k.getContext("2d")),(w.width!==
e.width||w.height!==e.height)&&(w.width=e.width,w.height=e.height),(k.width!==e.width||k.height!==e.
height)&&(k.width=e.width,k.height=e.height)},"ensureDrawBuffers"),L=r(()=>{if(!t||!w||!k)return;const W=markerState.
maskMode?1:Math.max(MARKER_OPACITY_MIN_ALPHA,Math.min(1,Number(markerState.opacity)||.6));t.clearRect(
0,0,e.width,e.height),t.drawImage(w,0,0),t.save(),t.globalAlpha=W,t.drawImage(k,0,0),t.restore()},"r\
enderDrawPreview"),O=r(()=>{S&&(S.strokeStyle=b,S.fillStyle=b,S.lineWidth=g,S.lineCap="round",S.lineJoin=
"round")},"applyMarkerBrush"),R=r(W=>{if(!W)return!1;if(m.length===0)return m.push(W),!0;const X=m[m.
length-1],de=W.x-X.x,ue=W.y-X.y,ee=Math.hypot(de,ue),me=Math.max(.35,g*.04);if(ee<me)return!1;const Y=Math.
max(1,g*.25),Te=Math.max(1,Math.ceil(ee/Y));for(let ke=1;ke<=Te;ke++){const Se=ke/Te;m.push({x:X.x+de*
Se,y:X.y+ue*Se})}return!0},"appendStrokePoint"),N=r(()=>{if(S&&(S.clearRect(0,0,k.width,k.height),m.
length!==0)){if(O(),m.length===1){const W=m[0];S.beginPath(),S.arc(W.x,W.y,g/2,0,Math.PI*2),S.fill();
return}if(S.beginPath(),S.moveTo(m[0].x,m[0].y),m.length===2)S.lineTo(m[1].x,m[1].y);else{for(let de=1;de<
m.length-2;de++){const ue=m[de],ee=m[de+1],me=H(ue,ee);S.quadraticCurveTo(ue.x,ue.y,me.x,me.y)}const W=m[m.
length-2],X=m[m.length-1];S.quadraticCurveTo(W.x,W.y,X.x,X.y)}S.stroke()}},"renderStrokeLayer"),K=r(
(W,X)=>{if(!W||!X)return null;const de=Math.min(W.x,X.x),ue=Math.min(W.y,X.y),ee=Math.abs(W.x-X.x),me=Math.
abs(W.y-X.y);return{x:de,y:ue,w:ee,h:me}},"normalizeMosaicRect"),P=r(W=>{const X=n?Number(n.value||16):
16,de=Math.max(6,Math.floor(X)),ue=Math.floor(de/2);return{x:W.x-ue,y:W.y-ue,w:de,h:de}},"buildMosai\
cRectFromPoint"),F=r(()=>{const W=document.createElement("canvas");W.width=e.width,W.height=e.height;
const X=W.getContext("2d");if(!X)return null;markerState.baseCanvas&&X.drawImage(markerState.baseCanvas,
0,0),X.drawImage(e,0,0);try{return X.getImageData(0,0,e.width,e.height)}catch{return null}},"getMosa\
icSourceImageData"),V=r(W=>{if(!t||!W)return!1;const X=F();if(!X)return!1;const de=n?Number(n.value||
16):16,ue=Math.max(4,Math.floor(de/2)),ee=Math.max(0,Math.floor(W.x)),me=Math.max(0,Math.floor(W.y)),
Y=Math.min(e.width,Math.ceil(W.x+W.w)),Te=Math.min(e.height,Math.ceil(W.y+W.h));if(Y<=ee||Te<=me)return!1;
for(let ke=me;ke<Te;ke+=ue)for(let Se=ee;Se<Y;Se+=ue){const Oe=Math.min(ue,Y-Se),Ce=Math.min(ue,Te-ke),
dt=Math.min(e.width-1,Math.max(0,Se+Math.floor(Oe/2))),we=(Math.min(e.height-1,Math.max(0,ke+Math.floor(
Ce/2)))*e.width+dt)*4,fe=X.data[we],ae=X.data[we+1],Ye=X.data[we+2];t.fillStyle=`rgb(${fe},${ae},${Ye}\
)`,t.fillRect(Se,ke,Oe,Ce)}return!0},"applyMosaicRect"),B=r(W=>{if(!t)return;if(i.set(W.pointerId,{x:W.
clientX,y:W.clientY}),i.size>=2){const de=Array.from(i.values()),ue=de[0],ee=de[1];a=!0,q=!1,m=[],C=
!1,E=null,y=null,markerState.mosaicPreviewRect=null,o=J(ue,ee)||1,l=markerView.scale,c={x:markerView.
offsetX,y:markerView.offsetY},d=H(ue,ee),renderCropOverlay(),e.setPointerCapture&&e.setPointerCapture(
W.pointerId),W.preventDefault();return}if(a||markerState.mode==="crop")return;q=!0;const X=j(W);if(markerState.
mode==="auto"&&markerState.maskMode)y=X;else if(markerState.mode==="mosaic")C=!0,E=X,markerState.mosaicPreviewRect=
P(X),renderCropOverlay();else{if(I(),!x||!S)return;x.clearRect(0,0,w.width,w.height),x.drawImage(e,0,
0),S.clearRect(0,0,k.width,k.height),g=n?Number(n.value||16):16,b=markerState.maskMode?"#ffffff":normalizeMarkerHexColor(
markerState.colorHex),m=[],R(X),N(),markerState.hasStroke=!0,L()}e.setPointerCapture&&e.setPointerCapture(
W.pointerId),W.preventDefault()},"start"),U=r(W=>{if(i.has(W.pointerId)&&i.set(W.pointerId,{x:W.clientX,
y:W.clientY}),a&&i.size>=2){const de=Array.from(i.values()),ue=de[0],ee=de[1],me=H(ue,ee),Y=J(ue,ee)||
1,Te=l*(Y/o);markerView.scale=Math.min(markerView.maxScale,Math.max(markerView.minScale,Te)),markerView.
offsetX=c.x+(me.x-d.x),markerView.offsetY=c.y+(me.y-d.y),applyMarkerTransform(),W.preventDefault();return}
if(!q||!t)return;if(markerState.mode==="auto"&&markerState.maskMode){W.preventDefault();return}const X=j(
W);if(markerState.mode==="mosaic"){if(!C||!E)return;markerState.mosaicPreviewRect=K(E,X)||P(X),renderCropOverlay()}else
R(X)&&(N(),L());W.preventDefault()},"move"),te=r(W=>{const X=q;if(i.delete(W.pointerId),i.size<2&&(a=
!1),i.size===0){q=!1;const de=X&&W.type!=="pointercancel"&&markerState.mode==="auto"&&markerState.maskMode&&
y?fillMaskSimilarRegion(y):!1;if(y=null,X&&t&&markerState.mode==="draw"&&m.length>0&&(N(),L()),X&&markerState.
mode==="mosaic"&&E){const ue=j(W);let ee=K(E,ue);(!ee||ee.w<2||ee.h<2)&&(ee=P(E)),V(ee)&&(markerState.
hasStroke=!0,markerState.mosaicRects.push(ee))}m=[],C=!1,E=null,markerState.mosaicPreviewRect=null,renderCropOverlay(),
X&&(markerState.mode!=="auto"||de)&&saveMarkerHistory()}e.releasePointerCapture&&e.releasePointerCapture(
W.pointerId),W.preventDefault()},"end");e.addEventListener("pointerdown",B),e.addEventListener("poin\
termove",U),e.addEventListener("pointerup",te),e.addEventListener("pointercancel",te)}r(initMarkerCanvas,
"initMarkerCanvas");function fillMaskSimilarRegion(e){var q;const t=get("marker-canvas"),n=markerState.
baseImageData;if(!t||!n)return showToast("\u753B\u50CF\u306E\u8272\u3092\u8AAD\u307F\u53D6\u308C\u307E\u305B\u3093\u3067\u3057\u305F",
"error",!0),!1;const i=n.width,a=n.height,o=Math.floor(e.x),l=Math.floor(e.y);if(o<0||l<0||o>=i||l>=
a)return!1;const c=n.data,d=l*i+o,m=d*4;if(c[m+3]<16)return!1;const g=c[m],b=c[m+1],y=c[m+2],w=Number(
((q=get("marker-auto-tolerance"))==null?void 0:q.value)||32),x=new Uint8Array(i*a),k=[d],S=[],C=25e4,
E=r(I=>{const L=I*4;return c[L+3]>=16&&Math.max(Math.abs(c[L]-g),Math.abs(c[L+1]-b),Math.abs(c[L+2]-
y))<=w},"matches");for(x[d]=1;k.length;){const I=k.pop();if(x[I]===2||!E(I))continue;const L=Math.floor(
I/i);let O=I%i,R=O;for(;O>0&&x[L*i+O-1]!==2&&E(L*i+O-1);)O--;for(;R+1<i&&x[L*i+R+1]!==2&&E(L*i+R+1);)
R++;for(let N=O;N<=R;N++)x[L*i+N]=2;if(S.push(L,O,R+1),S.length/3>C)return showToast("\u7BC4\u56F2\u304C\u8907\u96D1\u3067\u3059\u3002\u8A31\u5BB9\u5DEE\u3092\u4E0B\u3052\
\u3066\u304F\u3060\u3055\u3044","error",!0),!1;for(const N of[L-1,L+1]){if(N<0||N>=a)continue;let K=O;
for(;K<=R;){const P=N*i+K;if(x[P]===0&&E(P))for(x[P]=1,k.push(P);K+1<=R&&x[N*i+K+1]===0&&E(N*i+K+1);)
K++,x[N*i+K]=1;K++}}}if(!S.length)return!1;const j=t.getContext("2d");if(!j)return!1;const H=j.getImageData(
0,0,i,a),J=H.data;for(let I=0;I<S.length;I+=3){const L=S[I]*i+S[I+1],O=S[I]*i+S[I+2];for(let R=L;R<O;R++){
const N=R*4;J[N]=J[N+1]=J[N+2]=J[N+3]=255}}return j.putImageData(H,0,0),markerState.hasStroke=!0,!0}
r(fillMaskSimilarRegion,"fillMaskSimilarRegion");function initCropCanvas(){const e=get("marker-crop-\
canvas");if(!e)return;const t=e.getContext("2d"),n=new Map;let i=!1,a=null,o=null,l=null,c=!1,d=0,m=markerView.
scale,g={x:0,y:0},b={x:0,y:0};const y=8,w=14,x=r((I,L,O)=>Math.min(O,Math.max(L,I)),"clamp"),k=r(I=>{
const L=e.getBoundingClientRect(),O=(I.clientX-L.left)*(e.width/L.width),R=(I.clientY-L.top)*(e.height/
L.height);return{x:O,y:R}},"getPoint"),S=r((I,L)=>({x:(I.x+L.x)/2,y:(I.y+L.y)/2}),"getMid"),C=r((I,L)=>Math.
hypot(I.x-L.x,I.y-L.y),"getDist"),E=r(()=>(markerState.cropRect||resetCropRectToFull(),markerState.cropRect),
"ensureCropRect"),j=r((I,L)=>{if(!L)return"move";const O=L.x,R=L.y,N=L.x+L.w,K=L.y+L.h,P=Math.abs(I.
x-O)<=w,F=Math.abs(I.x-N)<=w,V=Math.abs(I.y-R)<=w,B=Math.abs(I.y-K)<=w;if(P&&V)return"nw";if(F&&V)return"\
ne";if(P&&B)return"sw";if(F&&B)return"se";if(V)return"n";if(B)return"s";if(P)return"w";if(F)return"e";
if(I.x>O+w&&I.x<N-w&&I.y>R+w&&I.y<K-w)return"move";const te=I.x<O?"left":I.x>N?"right":null,W=I.y<R?
"top":I.y>K?"bottom":null;if(te&&W){if(te==="left"&&W==="top")return"nw";if(te==="right"&&W==="top")
return"ne";if(te==="left"&&W==="bottom")return"sw";if(te==="right"&&W==="bottom")return"se"}return te?
te==="left"?"w":"e":W?W==="top"?"n":"s":"move"},"hitTest"),H=r(I=>{if(markerState.mode!=="crop")return;
if(n.set(I.pointerId,{x:I.clientX,y:I.clientY}),n.size>=2){const R=Array.from(n.values()),N=R[0],K=R[1];
c=!0,i=!1,d=C(N,K)||1,m=markerView.scale,g={x:markerView.offsetX,y:markerView.offsetY},b=S(N,K),e.setPointerCapture&&
e.setPointerCapture(I.pointerId),I.preventDefault();return}if(c)return;i=!0;const L=k(I),O=E();o=j(L,
O),a=L,l=O?{x:O.x,y:O.y,w:O.w,h:O.h}:null,renderCropOverlay(),e.setPointerCapture&&e.setPointerCapture(
I.pointerId),I.preventDefault()},"start"),J=r(I=>{if(markerState.mode!=="crop")return;if(n.has(I.pointerId)&&
n.set(I.pointerId,{x:I.clientX,y:I.clientY}),c&&n.size>=2){const te=Array.from(n.values()),W=te[0],X=te[1],
de=S(W,X),ue=C(W,X)||1,ee=m*(ue/d);markerView.scale=Math.min(markerView.maxScale,Math.max(markerView.
minScale,ee)),markerView.offsetX=g.x+(de.x-b.x),markerView.offsetY=g.y+(de.y-b.y),applyMarkerTransform(),
renderCropOverlay(),I.preventDefault();return}if(!i||!a||!l)return;const L=k(I),O=e.width,R=e.height,
N={x:l.x,y:l.y,w:l.w,h:l.h},K=l.x+l.w,P=l.y+l.h,F=r(()=>{const te=x(L.x,0,K-y);N.x=te,N.w=K-te},"app\
lyW"),V=r(()=>{N.w=x(L.x-l.x,y,O-l.x)},"applyE"),B=r(()=>{const te=x(L.y,0,P-y);N.y=te,N.h=P-te},"ap\
plyN"),U=r(()=>{N.h=x(L.y-l.y,y,R-l.y)},"applyS");switch(o){case"move":{const te=L.x-a.x,W=L.y-a.y;N.
x=x(l.x+te,0,O-l.w),N.y=x(l.y+W,0,R-l.h);break}case"w":F();break;case"e":V();break;case"n":B();break;case"\
s":U();break;case"nw":B(),F();break;case"ne":B(),V();break;case"sw":U(),F();break;case"se":U(),V();break;default:
break}N.x=x(N.x,0,O-N.w),N.y=x(N.y,0,R-N.h),markerState.cropRect=N,renderCropOverlay(),I.preventDefault()},
"move"),q=r(I=>{n.delete(I.pointerId),n.size<2&&(c=!1),n.size===0&&(renderCropOverlay(),i=!1,a=null,
o=null,l=null),e.releasePointerCapture&&e.releasePointerCapture(I.pointerId),I.preventDefault()},"en\
d");e.addEventListener("pointerdown",H),e.addEventListener("pointermove",J),e.addEventListener("poin\
terup",q),e.addEventListener("pointercancel",q),e.addEventListener("pointerleave",q)}r(initCropCanvas,
"initCropCanvas");async function saveMarkerToRow(){const e=markerState.row,t=get("marker-image"),n=get(
"marker-canvas");if(!e||!t||!n)return;const i=get("marker-attach-original");i&&(e.dataset.attachOriginal=
i.checked?"1":"");let a=document.createElement("canvas");const o=markerState.naturalWidth||t.naturalWidth||
n.width,l=markerState.naturalHeight||t.naturalHeight||n.height;if(markerState.maskMode){if(!markerState.
hasStroke){showToast("\u524A\u9664\u3059\u308B\u7BC4\u56F2\u3092\u767D\u304F\u5857\u3063\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}const S=document.createElement("canvas");S.width=o,S.height=l;const C=S.getContext(
"2d");if(!C)return;C.fillStyle="#000000",C.fillRect(0,0,o,l),C.drawImage(n,0,0,o,l);const E=await new Promise(
J=>S.toBlob(J,"image/png"));if(!E){showToast("\u30DE\u30B9\u30AF\u753B\u50CF\u306E\u751F\u6210\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0);return}const j=(markerState.filename||"image").replace(/\.[^/.]+$/,"");await uploadMaskFile(
new File([E],`${j}_mask.png`,{type:"image/png"}))&&(window.closeMarkerModal(),markerState.row=null,markerState.
maskMode=!1);return}a.width=o,a.height=l;const c=a.getContext("2d");if(!c)return;if(c.drawImage(t,0,
0,o,l),c.drawImage(n,0,0,o,l),markerState.cropRect){const S=o/n.width,C=l/n.height,E=Math.max(0,Math.
floor(markerState.cropRect.x*S)),j=Math.max(0,Math.floor(markerState.cropRect.y*C)),H=Math.min(o,Math.
max(1,Math.floor(markerState.cropRect.w*S))),J=Math.min(l,Math.max(1,Math.floor(markerState.cropRect.
h*C))),q=document.createElement("canvas");q.width=H,q.height=J;const I=q.getContext("2d");I&&(I.drawImage(
a,E,j,H,J,0,0,H,J),a=q)}const d=await new Promise(S=>a.toBlob(S,"image/png",.92));if(!d){showToast("\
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
i.src=URL.createObjectURL(e);let a=null,o=null,l=null,c=null,d=[],m=null;const g=r(()=>{m&&clearTimeout(
m);try{URL.revokeObjectURL(i.src)}catch{}try{i.remove()}catch{}if(a&&a.getTracks().forEach(y=>y.stop()),
l)try{l.disconnect()}catch{}if(c)try{c.disconnect()}catch{}if(o)try{o.close()}catch{}},"cleanup"),b=r(
()=>{g(),n(null)},"fail");i.onloadedmetadata=async()=>{try{a=i.captureStream();const y=a.getAudioTracks();
if(!y||!y.length)return b();o=new(window.AudioContext||window.webkitAudioContext)({sampleRate:16e3}),
c=o.createMediaStreamSource(new MediaStream(y)),l=o.createScriptProcessor(4096,1,1),l.onaudioprocess=
x=>{const k=x.inputBuffer.getChannelData(0);d.push(new Float32Array(k))},c.connect(l),l.connect(o.destination);
const w=isFinite(i.duration)?Math.max(1,Math.ceil(i.duration*1e3)):0;w>0&&(m=setTimeout(()=>{const x=(e.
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
active--,!1;const x=addUploadRow(y);x.generation=a,updateFilePreview(),w=x.uploadId,uploadProgressState.
perFilePct[w]=0;let k=y;if(o&&isVideoFile(y)){const C=await extractAudioFromVideo(y,x);C?(k=C,updateUploadRowFile(
x,C),x&&x.status&&(x.status.textContent="\u97F3\u58F0\u306E\u307F")):(x&&x.status&&(x.status.textContent=
"\u62BD\u51FA\u5931\u6557: \u52D5\u753B\u9001\u4FE1"),showToast("\u97F3\u58F0\u62BD\u51FA\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002\u52D5\u753B\u306E\u307E\u307E\u9001\u4FE1\u3057\u307E\u3059\u3002",
"error",!0))}if(!t.skipCompression&&y.type.startsWith("image/"))try{k=await applyImageCompression(y,
readComposerCompression()),k!==y&&updateUploadRowFile(x,k)}catch{}if(isUploadCancelled(x))return!1;if(browserFastModeEnabled){
const C=Array.from(browserFastLocalFiles.values()).reduce((E,j)=>E+Number(j.file&&j.file.size||0),0);
return browserFastLocalFiles.size>=BROWSER_FAST_MAX_IMAGES||C+k.size>BROWSER_FAST_MAX_BYTES?(x&&x.status&&
(x.status.textContent="\u4E0A\u9650\u8D85\u904E"),x&&x.row&&x.row.remove(),showToast("\u9AD8\u901F\u30E2\u30FC\u30C9\u306E\u753B\u50CF\u306F4\u679A\u30FB\u5408\u8A08\
12MB\u307E\u3067\u3067\u3059","error",!0),!1):(browserFastLocalFiles.set(x.uploadId,{file:k,rowObj:x}),
x.status&&(x.status.textContent="\u30ED\u30FC\u30AB\u30EB\u4FDD\u6301\uFF08\u672A\u4FDD\u5B58\uFF09"),
x.bar&&(x.bar.style.width="100%"),x.row&&(x.row.dataset.browserFastLocal="1"),!0)}const S=await uploadFileWithProgress(
k,x,t);if(!S&&t.cameraCapture&&!isUploadCancelled(x)){const C=document.createElement("button");C.className=
"text-xs border border-gray-700 rounded px-2 py-1",C.textContent="\u518D\u8A66\u884C",C.onclick=()=>{
if(isUploadCancelled(x))return;C.disabled=!0;const E=x.row.getAttribute("data-local-url");E&&URL.revokeObjectURL(
E),x.row.remove(),handleFiles([k],{...t,openModal:!0,skipCompression:!0})},x.row.appendChild(C)}return S}finally{
a===uploadGeneration&&(w&&uploadProgressState.perFilePct.hasOwnProperty(w)&&(delete uploadProgressState.
perFilePct[w],uploadProgressState.completed++,uploadProgressState.active--),uploadProgressState.active<=
0&&(uploadProgressState.total=0,uploadProgressState.completed=0,uploadProgressState.active=0,uploadProgressState.
perFilePct={}),updateFilePreview())}},"processOne"),d=new Array(i.length).fill(!1);let m=0;const g=Math.
min(UPLOAD_CONCURRENCY,i.length),b=Array.from({length:g}).map(async()=>{for(;;){const y=m++;if(y>=i.
length)break;d[y]=await c(i[y])}});return await Promise.all(b),d}r(handleFiles,"handleFiles"),get("c\
lear-file-btn").onclick=e=>{e.stopPropagation(),resetUploadState()},get("clear-mask-btn")&&(get("cle\
ar-mask-btn").onclick=()=>{currentMaskImage=null,updateMaskPreview()}),get("mask-btn")&&get("mask-in\
put")&&(get("mask-btn").onclick=()=>{if(isIdeogramObjectRemoval()){const e=Array.from(document.querySelectorAll(
"#upload-list .upload-row")).find(t=>getRowImageSource(t));if(!e){showToast("\u5148\u306B\u30DE\u30B9\u30AF\u5BFE\u8C61\u306E\u753B\u50CF\u3092\u6DFB\u4ED8\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}openMarkerModalForRow(e,!0);return}get("mask-input").click()},get("mask-input").addEventListener(
"change",async e=>{const t=e.target.files&&e.target.files[0];t&&(await uploadMaskFile(t),e.target.value=
"")}));const messageMeta={};let markdownLibraryFallbackReported=!1;function sanitizeMarkdownHtml(e,t={}){
const n=String(e||"");if(!window.marked||typeof window.marked.parse!="function"||!window.DOMPurify||
typeof window.DOMPurify.sanitize!="function")return markdownLibraryFallbackReported||(markdownLibraryFallbackReported=
!0,console.error("Markdown sanitizer is unavailable; rendering escaped plain text.")),escapeHtml(n).
replace(/\n/g,"<br>");const i=protectMathSegments(n);if(t.inline===!0&&typeof window.marked.parseInline==
"function")return window.DOMPurify.sanitize(restoreMathSegments(window.marked.parseInline(i.text),i.
blocks,t));markdownOpenFenceBody=/<\/svg/i.test(n)?findOpenMarkdownFenceBody(n):null;let o="";try{o=
window.marked.parse(i.text)}finally{markdownOpenFenceBody=null}const l=restoreMathSegments(o,i.blocks,
t);return window.DOMPurify.sanitize(l)}r(sanitizeMarkdownHtml,"sanitizeMarkdownHtml");let markdownOpenFenceBody=null;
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
`),b.open=!0)}const m=i.map((b,y)=>normalizeCanvasBlock(b,y)),g=selectCanvasPreviewBlock(m,t);return{
renderText:a.join(`
`),blocks:m,primaryBlock:g?g.block:null,primaryIndex:g?g.index:-1,rawText:t}}r(parseCanvasMarkdown,"\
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
n.panelTabs.querySelectorAll("[data-canvas-panel-view]")):[]).forEach(d=>{const m=d.getAttribute("da\
ta-canvas-panel-view")===i;d.classList.toggle("active",m),d.setAttribute("aria-pressed",m?"true":"fa\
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
null?i.code:""),d=o?isCanvasHtmlPreviewCandidate(l,c):!1,m=o?d?"HTML \u3092\u30EA\u30A2\u30EB\u30BF\u30A4\u30E0\u3067\u30D7\u30EC\u30D3\u30E5\u30FC\u3057\u3066\u3044\u307E\u3059":
i&&i.open?"\u30B3\u30FC\u30C9\u30D6\u30ED\u30C3\u30AF\u3092\u751F\u6210\u4E2D":"\u30B3\u30FC\u30C9\u30D6\u30ED\u30C3\u30AF\u3092\u30D7\u30EC\u30D3\u30E5\u30FC\u3057\u3066\u3044\u307E\u3059":
"\u30B3\u30FC\u30C9\u30D6\u30ED\u30C3\u30AF\u3092\u5F85\u6A5F\u4E2D",g=o?d?`HTML Canvas Preview${t.length>
1&&a>=0?` #${a+1}/${t.length}`:""}`:`Canvas Preview: ${l||"text"}${t.length>1&&a>=0?` #${a+1}/${t.length}`:
""}`:"Canvas\u3067\u8868\u793A\u4E2D";e.title&&(e.title.textContent=g),e.status&&(e.status.textContent=
m),e.previewLang&&(e.previewLang.textContent=o?l||"text":"idle");const b=e.sourceScroll?e.sourceScroll.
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
(c,d)=>{const m=decodeCanvasPreviewButtonCode(c);if(!m)return;const g=normalizeCanvasBlock({lang:m.lang,
code:m.code,open:!1},d);a.push(g),o===-1&&m.codeKey===t.codeKey&&(o=a.length-1)}),!a.length)return null;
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
"`","~"])for(let c=3;c<=10;c++){const d=l.repeat(c);for(const m of o){const g=`${d}${m}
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
isArray(C.images)?C.images.filter(E=>typeof E=="string"):[]})}catch{n.push({code:S,output:""})}return`\

`});const l=/!\[Agentic View\]\(([^)]+)\)/g;if(!n.length&&/!\[Agentic View\]\(/.test(t)&&(o=t.replace(
/(?:^|\n)```python\n([\s\S]*?)\n```(?:\n+\*\*Output:\*\*\n```\n([\s\S]*?)\n```)?/g,(y,w,x,k)=>(i.push(
k),n.push({code:w,output:x||"",images:[]}),`
`))),n.length){const y=new Set(n.flatMap(w=>w.images||[]));for(const w of t.matchAll(l)){if(y.has(w[1]))
continue;let x=i.length-1;for(;x>0&&i[x]>w.index;)x--;const k=n[x];k.images=Array.from(new Set([...k.
images||[],w[1]]))}o=o.replace(l,"")}n.forEach(y=>{y.code&&(o=stripExactFencedBlock(o,"python",y.code),
o=stripExactFencedBlock(o,"py",y.code)),o=stripVisiblePythonOutputBlock(o,y.output)});const c=new Set(
n.flatMap(y=>y.images||[]));o=o.replace(/(`{3,}[\s\S]*?`{3,}|~{3,}[\s\S]*?~{3,}|`[^`\n]*`)|(?<!!)\[([^\]\n]*)\]\(([^)\s]+)\)/g,
(y,w,x,k)=>!w&&c.has(k)&&/\.(?:png|jpe?g|webp|gif|bmp)(?:[?#].*)?$/i.test(k)?`![${x}](${k})`:y);const d=n.
slice().reverse().find(y=>y.images&&y.images.length),m=o.replace(/`{3,}[\s\S]*?`{3,}|~{3,}[\s\S]*?~{3,}|`[^`\n]*`/g,
""),g=new Set(Array.from(m.matchAll(/!\[[^\]\n]*\]\(([^)\s]+)\)/g),y=>y[1])),b=(d?d.images:[]).filter(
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
parse(l))}</div>`:"",d=escapeHtml(a),m=encodeURIComponent(i).replace(/'/g,"%27"),g=encodeURIComponent(
a).replace(/'/g,"%27"),b=hashString(`pyexec-detail
${i}
${a}
${t}`),y=n>1?`Python Execution ${t+1}/${n}`:"Python Execution",w=`<button class="download-btn" data-\
code="${m}" data-lang="python" title="\u30B3\u30FC\u30C9\u3092\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9" aria-label="\u30B3\u30FC\u30C9\u3092\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9"><i class="fas fa-download"\
></i></button>`,x=`<button class="coding-target-btn" data-code="${m}" data-code-key="${b}" data-codi\
ng-lang="python" aria-pressed="false" title="Coding Mode\u306E\u7DE8\u96C6\u5BFE\u8C61\u306B\u6307\u5B9A" aria-label="\u7DE8\u96C6\u5BFE\u8C61\u306B\u6307\u5B9A"><i class="fas\
 fa-quote-right"></i></button>`;return`<div class="code-wrapper python-box" data-collapsed="false" d\
ata-code-key="${b}"><div class="code-header"><span class="code-lang"><i class="fas fa-terminal"></i>\
 ${escapeHtml(y)}</span><div class="code-actions">${x}${w}<button class="copy-btn" data-copy="code" \
data-code="${m}" title="\u30B3\u30FC\u30C9\u3092\u30B3\u30D4\u30FC" aria-label="\u30B3\u30FC\u30C9\u3092\u30B3\u30D4\u30FC"><i class="fas fa-copy"></i></button><button cl\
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
"data-stream-math-key");b&&d.set(b,g)});const m=[];c.content.querySelectorAll(".stream-math-segment[\
data-stream-math-key]").forEach(g=>{const b=d.get(g.getAttribute("data-stream-math-key"));b?g.replaceWith(
b):m.push(g)}),restoreSvgCodeRenders(c.content,collectSvgCodeRenders(e)),e.replaceChildren(c.content),
wrapRenderedSvgBoxes(e),queueHighlight(e,o.renderText),queueIncrementalMathTypeset(m);return}const l=collectSvgCodeRenders(
e);e.innerHTML=sanitizeMarkdownHtml(o.renderText),restoreSvgCodeRenders(e,l),wrapRenderedSvgBoxes(e),
queueMessageDecorations(e,o.renderText)}r(renderAiMarkdownInto,"renderAiMarkdownInto");function collectSvgCodeRenders(e){
const t=new Map;return!e||typeof e.querySelectorAll!="function"||e.querySelectorAll(".svg-code-rende\
r[data-svg-key]").forEach(n=>{const i=n.getAttribute("data-svg-key");i&&!t.has(i)&&t.set(i,n)}),t}r(
collectSvgCodeRenders,"collectSvgCodeRenders");function restoreSvgCodeRenders(e,t){!e||!t||!t.size||
typeof e.querySelectorAll!="function"||e.querySelectorAll(".svg-code-render[data-svg-key]").forEach(
n=>{const i=n.getAttribute("data-svg-key"),a=i?t.get(i):null;a&&(t.delete(i),n.replaceWith(a))})}r(restoreSvgCodeRenders,
"restoreSvgCodeRenders");function wrapRenderedSvgBoxes(e){!e||typeof e.querySelectorAll!="function"||
e.querySelectorAll("svg").forEach(t=>{if(!t||!t.parentNode||t.closest(".svg-render-box")||t.closest(
"pre, code, .code-wrapper, .thought-container"))return;const n=document.createElement("span");n.className=
"svg-render-box",t.parentNode.insertBefore(n,t),n.appendChild(t)})}r(wrapRenderedSvgBoxes,"wrapRende\
redSvgBoxes");const SEARCH_COMPLETE_HTML='<div class="search-box visible mb-2"><i class="fas fa-chec\
k-circle text-green-400"></i> Search complete</div>';function updateSearchBox(e,t,n){return n!=="sea\
rching"&&n!=="done"||(t||(e.insertAdjacentHTML("afterbegin",SEARCH_COMPLETE_HTML),t=e.querySelector(
".search-box")),t.classList.toggle("animate-pulse",n==="searching"),t.innerHTML=n==="searching"?'<i \
class="fas fa-globe"></i> Searching web...':'<i class="fas fa-check-circle text-green-400"></i> Sear\
ch complete'),t}r(updateSearchBox,"updateSearchBox");function renderMessage(e,t,n,i,a,o,l=null,c=!0,d=null,m=null,g=null,b=null,y=null,w=null,x=null,k=null,S=!0,C=null,E=null,j=null,H=null,J=null,q=null){
const I=t==="user",L=I?"bg-blue-600":"bg-gray-700",O=I?"justify-end":"justify-start";messageStore[e]=
n;const R=!I&&n?extractPythonExecutionsFromContent(n):{text:n||"",executions:[]},N=I?n:R.text;let K=m;
if(K==null){const be=g!=null?Number(g):0,we=b!=null?Number(b):0;(g!=null||b!=null)&&(K=be+we)}const P=costCacheUsage(
a);messageMeta[e]={tokens_in:g,tokens_out:b,tokens_total:K,tokens_content:w,tokens_thought:x,cache_read_tokens:P?
P.read:null,cache_write_tokens:P?P.write:null,cache_write_ttls:P?P.ttls:null,is_encrypted:y,role:t,model:o,
parent_id:C,quote_text:d,image_url:i,image_mask:H,skill_name:E,batch_job:j,thought_data:a,processing_time:J,
python_executions:I?[]:R.executions||[]};let F="";d&&(F=`<div class="mb-2 p-2 bg-black/20 rounded bo\
rder-l-4 border-blue-400 text-xs text-gray-300 italic truncate max-w-full"><i class="fas fa-quote-le\
ft mr-1 opacity-50"></i>${escapeHtml(d)}</div>`);const V=E?`<div class="skill-notice visible"><i cla\
ss="fas fa-wand-magic-sparkles"></i><span>Skill: <span class="font-bold">${escapeHtml(E)}</span></sp\
an></div>`:"";let B="";if(a&&!I){let be="";try{const we=JSON.parse(a);be=we.text||"",we.search_used===
!0&&(B=SEARCH_COMPLETE_HTML)}catch{be=a}be&&(B+=`<div class="thought-container"><div class="thought-\
header" onclick="toggleThinking(this)"><i class="fas fa-brain text-purple-400"></i> Thinking Process\
</div><div class="thought-content collapsed">${escapeHtml(be)}</div></div>`)}let U="";const te=new Set;
if(!I){const be=String(N||"").replace(/`{3,}[\s\S]*?`{3,}|~{3,}[\s\S]*?~{3,}|`[^`\n]*`/g,""),we=Array.
from(be.matchAll(/!\[[^\]\n]*\]\(([^)\s]+)\)/g),fe=>fe[1]);we.push(...(R.executions||[]).flatMap(fe=>fe.
images||[])),we.forEach(fe=>{if(/^https?:\/\//i.test(fe)&&!fe.startsWith(FILE_BASE_URL))try{if(new URL(
fe).origin!==window.location.origin)return}catch{return}const ae=normalizeAttachmentPath(fe);ae&&te.
add(ae)})}if(i)try{const be=JSON.parse(i);if(be.length){const we=[];if(be.forEach(fe=>{let ae=fe,Ye="\
unknown";if(ae&&typeof ae=="object"&&(Ye=normalizeAttachmentSource(ae.source),ae=ae.filepath||ae.path||
ae.url||ae.file||""),ae=normalizeAttachmentPath(ae)||ae,!ae||!I&&te.has(ae))return;setAttachmentSourceForPath(
ae,Ye);const nt=ae.replace(/^\d+\//,""),wt=buildFileUrl(nt),Mt=buildAttachmentPreviewUrl(nt),He=ae.split(
"/").pop(),ot=He.split(".").pop().toLowerCase();["jpg","jpeg","png","webp","gif"].includes(ot)?we.push(
buildChatImageHtml(Mt,{viewerSrc:wt,alt:He,title:He,filename:He})):we.push(`<div class="file-thumb b\
g-gray-800 border border-gray-600 rounded flex flex-col items-center justify-center cursor-pointer h\
over:bg-gray-700" onclick="window.open('${wt}')" title="${He}"><i class="fas fa-file text-2xl text-g\
ray-400 mb-1"></i><span class="text-[9px] truncate w-20 text-center">${He}</span></div>`)}),we.length>
0){let fe="grid-multi";we.length===1?fe="grid-1":we.length===2?fe="grid-2":we.length===3?fe="grid-3":
we.length===4&&(fe="grid-4"),U=`<div class="image-grid ${fe}">${we.join("")}</div>`}}}catch{}let W="";
if(I&&H)try{const be=normalizeAttachmentPath(H)||String(H),we=be.replace(/^\d+\//,""),fe=buildFileUrl(
we),ae=buildAttachmentPreviewUrl(we),Ye=be.split("/").pop();W=`<div class="mt-2 max-w-xs rounded-lg \
border border-amber-300/40 bg-black/10 p-2"><div class="mb-1 text-[10px] font-semibold text-amber-10\
0"><i class="fas fa-mask mr-1" aria-hidden="true"></i>\u30DE\u30B9\u30AF\u753B\u50CF\uFF08\u524A\u9664\u7BC4\u56F2\uFF09</div>${buildChatImageHtml(
ae,{viewerSrc:fe,alt:"Object Remover mask",title:"\u30DE\u30B9\u30AF\u753B\u50CF\uFF08\u524A\u9664\u7BC4\u56F2\uFF09",
filename:Ye})}</div>`}catch{}const X=I?"":`<button class="ctrl-btn" onclick="regenerateMessage('${e}\
')"><i class="fas fa-rotate-right"></i></button>`,de=`<div class="msg-controls-sticky"><div class="m\
sg-controls"><button class="ctrl-btn" onclick="window.copyMessage('${e}', this)"><i class="fas fa-co\
py"></i></button>${I?`<button class="ctrl-btn edit-btn" data-id="${e}"><i class="fas fa-pen"></i></b\
utton>`:""}${X}${/^\d+$/.test(String(e))?`<button class="ctrl-btn" title="\u65B0\u3057\u3044\u30C1\u30E3\u30C3\u30C8\u306B\u5206\u5C90" aria-label="\u65B0\u3057\
\u3044\u30C1\u30E3\u30C3\u30C8\u306B\u5206\u5C90" onclick="branchChatMessage('${e}', this)"><i class\
="fas fa-code-branch"></i></button>`:""}<button class="ctrl-btn" onclick="deleteMessage('${e}')"><i \
class="fas fa-trash"></i></button></div></div>`,ue=[];!I&&o&&ue.push(escapeHtml(o));const ee=[];if(g!=
null&&ee.push(`In ${g}`),b!=null){let be=`Out ${b}`;x!=null&&Number(x)>0&&(be+=` (Thought ${x})`),ee.
push(be)}if(ee.length||m!=null){const be=ee.length?ee.join(" / "):`${m} tokens`;ue.push(`<button cla\
ss="underline decoration-dotted hover:text-white token-detail-btn" onclick="openTokenDetail('${e}')"\
>${be}</button>`)}if(!I&&(n||b!=null&&Number(b)>0||a)){const fe=typeof costPricing!="undefined"&&costPricing?
"\u8CBB\u7528\u4E88\u60F3: \u8A08\u7B97\u4E2D\u2026":`\u8CBB\u7528\u4E88\u60F3: ${typeof costPricingFailed!=
"undefined"&&costPricingFailed?"\u7B97\u51FA\u4E0D\u53EF":"\u6599\u91D1\u3092\u8AAD\u307F\u8FBC\u307F\u4E2D\u2026"}`;
ue.push(`<button class="underline decoration-dotted hover:text-white msg-cost-estimate-btn" data-msg\
-id="${escapeHtml(String(e))}" onclick="openTokenDetail('${e}')">${fe}</button>`)}if(y!=null){const be=y?
"fa-lock":"fa-lock-open",we=isAdminUser?y?"\u6697\u53F7\u5316\u72B6\u614B\uFF08\u30BF\u30C3\u30D7\u3067\u5FA9\u53F7\u5316\uFF09":
"\u5E73\u6587\u72B6\u614B\uFF08\u30BF\u30C3\u30D7\u3067\u518D\u6697\u53F7\u5316\uFF09":y?"Encrypted":
"Plain",fe=isAdminUser?y?"text-amber-300/90 hover:text-amber-200":"text-cyan-300/90 hover:text-cyan-\
200":"text-slate-300/80 hover:text-white";ue.push(`<button class="${fe}" title="${we}" onclick="open\
EncryptionSettings('${e}')"><i class="fas ${be}"></i></button>`)}if(!I&&R.executions&&R.executions.length){
const be=R.executions.length,we=be>1?`Python \xD7${be}`:"Python";ue.push(`<button type="button" clas\
s="python-exec-btn" onclick="openPythonExecDetail('${e}')" title="Python\u5B9F\u884C\u7D50\u679C\u3092\u8868\u793A" aria-label="Python\u5B9F\
\u884C\u7D50\u679C\u3092\u8868\u793A"><i class="fas fa-terminal"></i><span>${we}</span></button>`)}const me=ue.
length?`<div class="text-[10px] text-slate-300/90 mt-2 text-right font-mono message-footer-meta">${ue.
join(" \u2022 ")}</div>`:"",Y=I?"":buildProcessingTimeHtml(e,J);let Te;const ke=!I&&j?(()=>{const be=String(
j.state||"").toUpperCase(),we=j.status_text||(be==="JOB_STATE_SUCCEEDED"?"Batch\u51E6\u7406\u304C\u5B8C\u4E86\u3057\u307E\u3057\u305F":
be==="JOB_STATE_FAILED"?"Batch\u51E6\u7406\u306B\u5931\u6557\u3057\u307E\u3057\u305F":"Batch API\u3067\u51E6\u7406\u4E2D\
\u3067\u3059");return`<div class="batch-status-card mb-3 rounded-lg border ${be==="JOB_STATE_FAILED"||
be==="JOB_STATE_CANCELLED"||be==="JOB_STATE_EXPIRED"?"border-red-400/40 bg-red-950/30 text-red-100":
be==="JOB_STATE_SUCCEEDED"?"border-emerald-400/40 bg-emerald-950/30 text-emerald-100":"border-violet\
-400/40 bg-violet-950/30 text-violet-100"} px-3 py-2 text-xs"><div class="font-semibold"><i class="f\
as fa-layer-group mr-1"></i>Batch</div><div class="mt-1 opacity-90">${escapeHtml(we)}</div></div>`})():
"";I?Te=`<div class="prompt-collapsible" data-message-id="${escapeHtml(String(e))}"><div class="cont\
ent-area whitespace-pre-wrap font-sans text-sm break-words">${escapeHtml(n||"")}</div><button type="\
button" class="prompt-collapse-toggle hidden" aria-expanded="false" onclick="togglePromptBubbleColla\
pse(this)"><i class="fas fa-chevron-down" aria-hidden="true"></i><span>\u3059\u3079\u3066\u8868\u793A</span></button></div>`:
(Te=ke+(N&&String(N).trim()?buildAiMarkdownHtml(N,{mathSteps:{messageId:e,state:q}}):j?'<div class="\
content-area prose prose-invert text-sm break-words text-gray-300">\u56DE\u7B54\u3092\u6E96\u5099\u3057\u3066\u3044\u307E\u3059\u2026</div>':
buildAiMarkdownHtml(N,{mathSteps:{messageId:e,state:q}})),Te.includes("content-area")||(Te=Te.replace(
"prose ","content-area prose ")));let Se="";if(l){const be=l.siblings[l.current-2],we=l.siblings[l.current];
Se=`
                    <div class="flex items-center gap-2 text-[10px] text-gray-400 mt-1 select-none">\

                        <button class="hover:text-white disabled:opacity-30" onclick="switchVersion(${be}\
)" ${be?"":"disabled"}><i class="fas fa-chevron-left"></i></button>
                        <span>${l.current} / ${l.total}</span>
                        <button class="hover:text-white disabled:opacity-30" onclick="switchVersion(${we}\
)" ${we?"":"disabled"}><i class="fas fa-chevron-right"></i></button>
                    </div>
                `}const Oe=c?"fade-in":"",Ce=document.createElement("div");Ce.className=`flex ${O} m\
b-4 ${Oe} relative message-group group`,Ce.id=`msg-${e}`,Ce.innerHTML=`<div class="message-bubble ${L}\
 text-white p-4 rounded-2xl shadow-md relative">${de}${F}${V}${B}${Te}${U}${W}${Se}${me}${Y}</div>`;
const dt=k||get("chat-container");if(dt&&(dt.appendChild(Ce),I&&Ce.isConnected&&syncPromptBubbleCollapse(
Ce),S&&scrollToBottom(),!I)){const be=Ce.querySelector(".message-bubble");if(be&&(be.setAttribute("d\
ata-message-id",String(e)),q!=null))try{be.setAttribute("data-math-steps-state",typeof q=="string"?q:
JSON.stringify(q))}catch{}Ce.isConnected&&queueMessageDecorations(Ce,N),syncCodingTargetButtons(Ce),
syncCodingModeUi(codingModeEnabled,{persist:!1})}return Ce}r(renderMessage,"renderMessage");const PROMPT_COLLAPSE_THRESHOLD_PX=220,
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
g===null?"-":g),x){const C=["5m","1h","30m","12h"].map(E=>{var H;const j=Number(((H=t.cache_write_ttls)==
null?void 0:H[E])||0);return j>0?`${E}: ${j}`:""}).filter(Boolean);x.textContent=C.length?`TTL ${C.join(
" \xB7 ")}`:"",x.classList.toggle("hidden",!b||!C.length)}const k=get("token-detail-cost");if(k){k.replaceChildren();
const C=t.cost_estimate||(t.role==="assistant"&&costPricing&&typeof estimateConversationCost=="funct\
ion"?estimateConversationCost([{id:e,role:t.role,model:t.model,thought_data:t.thought_data,tokens_in:t.
tokens_in,tokens_out:t.tokens_out,tokens_thought:t.tokens_thought,tokens_content:t.tokens_content,parent_id:t.
parent_id,image_url:t.image_url,batch_job:t.batch_job}],costPricing,costBarPath):null),E=t.role==="t\
otal"&&C||t.role==="assistant"&&C;if(k.classList.toggle("hidden",!E),E){const j=document.createElement(
"p");j.textContent=costEstimateLabel(C);const H=document.createElement("p");H.id="token-detail-cost-\
jpy",k.append(j,H),fillCostEstimateJpy(H,C);const J=Array.isArray(C==null?void 0:C.items)?C.items:[];
if(J.length){const q=document.createElement("details");q.className="pt-2 border-t border-gray-700";const I=document.
createElement("summary");I.className="cursor-pointer",I.textContent=`\u30EA\u30AF\u30A8\u30B9\u30C8\u5185\u8A33\uFF08${J.
length}\u4EF6\uFF09`,q.appendChild(I),appendCostItemList(q,J),k.appendChild(q)}for(const q of[`\u96C6\u8A08\u3057\u305FA\
PI\u547C\u3073\u51FA\u3057: ${(C==null?void 0:C.requests)||0}\u56DE`,COST_ESTIMATE_NOTE,`\u516C\u5F0F\u6599\u91D1\u78BA\u8A8D\u65E5: ${(costPricing==
null?void 0:costPricing.checked_at)||"\u53D6\u5F97\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F"}`]){
const I=document.createElement("p");I.textContent=q,k.appendChild(I)}for(const[q,I]of Object.entries(
(costPricing==null?void 0:costPricing.sources)||{})){const L=document.createElement("a");L.href=I,L.
textContent=`${q} \u516C\u5F0F\u6599\u91D1 `,L.target="_blank",L.rel="noopener noreferrer",L.className=
"underline",k.appendChild(L)}}}const S=t.model?`${t.model} (${t.role})`:`${t.role}`;get("token-detai\
l-title").innerText=S,showTokenDetailModal(e)}r(openTokenDetail,"openTokenDetail");function closeTokenDetail(e=!1){
cancelPromptTokenDetail(),get("token-detail-modal")&&(hideModal("token-detail-modal"),!e&&location.pathname===
"/token-details"&&history.back())}r(closeTokenDetail,"closeTokenDetail");function openEncryptionSettings(e){
const t=messageMeta[e];t&&openEncryptionModal(t.is_encrypted)}r(openEncryptionSettings,"openEncrypti\
onSettings");function openEncryptionModal(e){if(!get("encryption-status-modal"))return;const n=get("\
encryption-status-title"),i=get("encryption-status-body"),a=get("encryption-status-admin-actions"),o=get(
"encryption-status-admin-toggle"),l=!!e;l?(n&&(n.innerText="\u6697\u53F7\u5316\u3055\u308C\u3066\u3044\u307E\u3059"),
i&&(i.innerText=isAdminUser?"\u3053\u306E\u30E1\u30C3\u30BB\u30FC\u30B8\u306FE2EE\u3067\u6697\u53F7\u5316\u3055\u308C\u3066\u3044\u307E\u3059\u3002\u7BA1\u7406\u8005\u306F\u4E0B\u306E\u30DC\u30BF\u30F3\u3067\u3053\u306E\u30C1\u30E3\u30C3\u30C8\u5168\u4F53\u3092\u5FA9\u53F7\u5316\u3067\u304D\u307E\u3059\u3002":
"\u3053\u306E\u30E1\u30C3\u30BB\u30FC\u30B8\u306FE2EE\u3067\u6697\u53F7\u5316\u3055\u308C\u3066\u3044\u307E\u3059\u3002")):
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
"showSlashCommandSuggestions");
