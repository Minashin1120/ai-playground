document.addEventListener("DOMContentLoaded",()=>{var bi,yi;initThemeFromServer(),applyLiquidGlassMode(
INITIAL_LIQUID_GLASS_ENABLED),updateCurrentChatHeaderUi();try{sessionStorage.removeItem("browser_fas\
t_mode_gemini_key")}catch{}const e=get("enable-browser-fast-mode");e&&(e.checked=!1,e.onchange=()=>{
if(e.checked){const m=get("enable-batch-mode");m&&m.checked&&(m.checked=!1),requestBrowserFastModeEnable()}else
setBrowserFastModeEnabled(!1)});const t=get("enable-gemini-free-tier");t&&t.addEventListener("change",
()=>{if(browserFastApiKey="",browserFastApiKeyModel="",browserFastBootstrap=null,t.checked){const m=get(
"enable-gemini-flex");m&&m.checked&&(m.checked=!1)}typeof updateGeminiFlexUi=="function"&&updateGeminiFlexUi(
get("model-select")?get("model-select").value:""),typeof schedulePromptTokenEstimate=="function"&&schedulePromptTokenEstimate(
!0)});const n=get("enable-gemini-flex");n&&n.addEventListener("change",()=>{const m=get("gemini-flex\
-container");if(m&&(m.classList.toggle("ring-1",n.checked),m.classList.toggle("ring-lime-300",n.checked)),
n.checked){const f=get("enable-gemini-free-tier");f&&f.checked&&(f.checked=!1,showToast("Flex\u306F\u6709\u6599\u67A0\u306E\u307F\u306E\
\u305F\u3081\u3001\u7121\u6599\u67A0\u3092\u89E3\u9664\u3057\u307E\u3057\u305F","info",!1));const b=get(
"enable-batch-mode");b&&b.checked&&(b.checked=!1),typeof updateBatchUi=="function"&&updateBatchUi(get(
"model-select")?get("model-select").value:"")}});const i=get("enable-batch-mode");i&&(i.onchange=()=>{
if(i.checked){browserFastModeEnabled&&setBrowserFastModeEnabled(!1);const m=get("enable-coding-mode");
m&&m.checked&&(m.checked=!1,typeof syncCodingModeUi=="function"&&syncCodingModeUi(!1),showToast("Bat\
ch API\u3067\u306FCoding Mode\u3092\u5229\u7528\u3067\u304D\u306A\u3044\u305F\u3081\u89E3\u9664\u3057\u307E\u3057\u305F",
"warning",!0))}updateBatchUi(get("model-select")?get("model-select").value:"")});const a=get("model-\
select");a&&a.addEventListener("change",()=>{setTimeout(()=>{if(!browserFastModeEnabled)return;const m=String(
a.value||"").toLowerCase();browserFastApiKey="",browserFastApiKeyModel="",browserFastBootstrap=null,
!m.startsWith("gemini-")||/(image|native-audio|tts|live|flash-cyber)/.test(m)?(setBrowserFastModeEnabled(
!1),a.dispatchEvent(new Event("change")),showToast("\u5BFE\u8C61\u5916\u30E2\u30C7\u30EB\u3092\u9078\u629E\u3057\u305F\u305F\u3081\u9AD8\u901F\u30E2\u30FC\u30C9\u3092\u89E3\u9664\u3057\u307E\u3057\u305F",
"warning",!0)):applyBrowserFastModeRestrictions()},0)});const o=get("browser-fast-mode-enable-btn");
o&&(o.onclick=async()=>{const m=o.innerHTML;o.disabled=!0,o.innerHTML='<i class="fas fa-spinner fa-s\
pin mr-1"></i>\u4FDD\u5B58\u6E08\u307F\u30AD\u30FC\u3092\u53D6\u5F97\u4E2D...';try{await fetchBrowserFastBootstrap(
!0);const f=get("browser-fast-mode-ignore-warning");if(f&&f.checked)try{localStorage.setItem(BROWSER_FAST_IGNORE_WARNING_STORAGE,
"1")}catch{}hideModal("browser-fast-mode-modal"),setBrowserFastModeEnabled(!0,{clearKey:!1}),showToast(
"\u9AD8\u901F\u30E2\u30FC\u30C9\u3092\u6709\u52B9\u306B\u3057\u307E\u3057\u305F\u3002\u751F\u6210\u4E2D\u306F\u518D\u8AAD\u307F\u8FBC\u307F\u3057\u306A\u3044\u3067\u304F\u3060\u3055\u3044\u3002",
"warning",!0)}catch(f){showToast(f.message||"\u4FDD\u5B58\u6E08\u307FGemini API\u30AD\u30FC\u3092\u53D6\u5F97\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F",
"error",!0)}finally{o.disabled=!1,o.innerHTML=m}});const l=get("browser-fast-mode-cancel-btn");l&&(l.
onclick=()=>{hideModal("browser-fast-mode-modal"),setBrowserFastModeEnabled(!1)});const c=document.getElementById(
"alpha-bar");setTimeout(()=>{if(c){const m=document.getElementById("version-display");if(m){const f=c.
getBoundingClientRect(),b=m.getBoundingClientRect(),v=b.left+b.width/2-(f.left+f.width/2),_=b.top+b.
height/2-(f.top+f.height/2);c.style.transform=`translate(${v}px, ${_}px) scale(0.1)`,c.style.opacity=
"0",setTimeout(()=>{m.classList.add("pulse-target"),setTimeout(()=>m.classList.remove("pulse-target"),
2e3),c.remove()},800)}else c.style.opacity="0",setTimeout(()=>c.remove(),1e3)}},3e3);function d(){const m=get(
"gpt-image-options");if(!m)return;isGptImageModel()?m.classList.remove("hidden"):m.classList.add("hi\
dden");const b=(get("model-select").value||"").toLowerCase().includes("gpt-image-2.6"),v=get("gpt-im\
age-format");get("gpt-image-complexity-wrap")&&get("gpt-image-complexity-wrap").classList.toggle("hi\
dden",!b),v&&(Array.from(v.options).forEach(A=>{A.hasAttribute("data-gpt-image-26")&&(A.hidden=!b)}),
!b&&v.value==="gif"&&(v.value="jpeg"));const _=b&&v&&v.value==="gif",C=get("gpt-image-compression-wr\
ap");v&&C&&(v.value==="png"||v.value==="gif"?C.classList.add("hidden"):C.classList.remove("hidden")),
get("gpt-image-gif-wrap")&&get("gpt-image-gif-wrap").classList.toggle("hidden",!_)}r(d,"updateGptIma\
geUi");function u(){const m=get("gemini-image-options");if(!m)return;isGeminiImageModel()?m.classList.
remove("hidden"):m.classList.add("hidden");const b=(get("model-select").value||"").toLowerCase().includes(
"gemini-3.1-flash-lite-image");[get("gemini-image-size"),get("modal-gemini-image-size")].forEach(v=>{
v&&(Array.from(v.options).forEach(_=>{_.value!=="1K"&&(_.disabled=b)}),b&&v.value!=="1K"&&(v.value="\
1K"))})}r(u,"updateGeminiImageUi");function g(){const m=get("grok-image-options");if(!m)return;const f=(get(
"model-select").value||"").toLowerCase(),b=isGrokImageModel(),v=f==="grok-imagine-image-quality"||f===
"grok-imagine-image-2.0",_=f==="grok-imagine-image-2.0";if(b){m.classList.remove("hidden");const A=get(
"grok-image-resolution")?get("grok-image-resolution").parentElement:null;A&&A.classList.toggle("hidd\
en",!v);const $=get("grok-image-quality")?get("grok-image-quality").parentElement:null;$&&$.classList.
toggle("hidden",!_)}else m.classList.add("hidden");if(get("modal-grok-image-options")){const A=get("\
modal-grok-image-resolution")?get("modal-grok-image-resolution").parentElement:null;A&&A.classList.toggle(
"hidden",!v);const $=get("modal-grok-image-quality")?get("modal-grok-image-quality").parentElement:null;
$&&$.classList.toggle("hidden",!_)}}r(g,"updateGrokImageUi");function y(){var se,ue,fe;const m=get("\
ideogram-image-options"),f=get("modal-ideogram-image-options"),b=get("model-select")&&get("model-sel\
ect").value||"",v=isIdeogramModel(b),_=ideogramModelTraits(b),C={resolution:_.resolution,quality:_.quality,
speed:_.speed,style:_.style,negative:_.negative};if(m&&m.classList.toggle("hidden",!v),f&&f.classList.
toggle("hidden",!v),updateIdeogramPromptInputUi(),!v)return;const A=((se=get("ideogram-image-operati\
on"))==null?void 0:se.value)==="remove_background",$=((ue=get("ideogram-image-operation"))==null?void 0:
ue.value)==="remove_object";IDEOGRAM_IMAGE_FIELDS.forEach(ne=>{const he=ne==="operation"||$&&ne==="s\
eed"||!(A||$)&&C[ne]!==!1;["ideogram-image-","modal-ideogram-image-"].forEach(ae=>{const Ee=get(ae+ne);
!Ee||!Ee.parentElement||Ee.parentElement.classList.toggle("hidden",!he)})}),["ideogram-image-style",
"modal-ideogram-image-style"].forEach(ne=>{const he=get(ne);if(!he)return;const ae=_.styleOptions.join(
"|");if(he.dataset.options!==ae){const Ee=he.value;he.innerHTML=_.styleOptions.map(re=>`<option valu\
e="${re}">${re==="auto"?"Auto":re}</option>`).join(""),he.dataset.options=ae,he.value=_.styleOptions.
includes(Ee)?Ee:"auto"}});const O=String(((fe=get("ideogram-image-quality"))==null?void 0:fe.value)||
"").toLowerCase(),W=!!_.resolution4k&&O!=="very_low";["ideogram-image-resolution","modal-ideogram-im\
age-resolution"].forEach(ne=>{const he=get(ne);if(!he)return;const ae=Array.from(he.options||[]).find(
Ee=>Ee.value==="4k");ae&&(ae.disabled=!W),!W&&he.value==="4k"&&(he.value="2k")});const X=get("ideogr\
am-image-note");X&&(X.textContent=A?"\u203B \u80CC\u666F\u3092\u524A\u9664: \u753B\u50CF1\u679A / 25MB\u307E\u3067 / PNG\u30FBJPEG\u30FBWEBP\u3002\u6DFB\u4ED8\u304C\u306A\u3044\u5834\u5408\u306F\u8868\u793A\u4E2D\u306E\u30D6\u30E9\u30F3\u30C1\u306E\u6700\u5F8C\u306E\u753B\u50CF\u3002\u9001\
\u4FE1\u30DC\u30BF\u30F3\u3060\u3051\u3067\u5B9F\u884C\u3057\u3001\u900F\u904EPNG\u3067\u51FA\u529B":
$?"\u203B Object Remover: \u753B\u50CF1\u679A + \u540C\u3058\u30B5\u30A4\u30BA\u306E\u767D\u9ED2\u30DE\u30B9\u30AF\u753B\u50CF\u304C\u5FC5\u8981\u3067\u3059\u3002\u30DE\u30B9\u30AF\u306E\u767D\u3044\u90E8\u5206\u3092\u524A\u9664\u3057\u307E\u3059":
b.toLowerCase()==="ideogram-4.6"?"\u203B Ideogram 4.6: 4K\u51FA\u529B\u5BFE\u5FDC\uFF08Very low\u306F2K\u307E\u3067\uFF09\u3002\u753B\u50CF\u3092\u6DFB\u4ED8\uFF08\u307E\u305F\u306F\u76F4\u524D\u306E\u753B\u50CF\u304C\u3042\u308B\u5834\u5408\uFF09\u306F Precis\
e Edit\uFF08\u5143\u753B\u50CF\u3068\u540C\u30B5\u30A4\u30BA\uFF09":_.edit?"\u203B Ideogram 4.5: \u753B\u50CF\u3092\u6DFB\u4ED8\uFF08\u307E\u305F\
\u306F\u76F4\u524D\u306E\u753B\u50CF\u304C\u3042\u308B\u5834\u5408\uFF09\u306F Precise Edit\u3002\u51FA\u529B\u306F\u5143\u753B\u50CF\u3068\u540C\u30B5\u30A4\u30BA":
"\u203B Ideogram: \u30C6\u30AD\u30B9\u30C8\u304B\u3089\u306E\u751F\u6210\u306E\u307F\uFF08\u753B\u50CF\u7DE8\u96C6\u306F Ideogram 4.6 / 4.5 \u306E\u307F\uFF09")}
r(y,"updateIdeogramImageUi"),["ideogram-image-operation","modal-ideogram-image-operation","ideogram-\
image-quality","modal-ideogram-image-quality"].forEach(m=>{var f;(f=get(m))==null||f.addEventListener(
"change",()=>{const b=m.startsWith("modal-")?m.slice(6):`modal-${m}`,v=get(b);v&&(v.value=get(m).value),
y(),m.endsWith("operation")&&L()})});function h(){var v;const m=get("grok-video-options");if(!m)return;
const f=String(((v=get("model-select"))==null?void 0:v.value)||"").toLowerCase();isGrokVideoModel()?
m.classList.remove("hidden"):m.classList.add("hidden");const b=get("grok-video-resolution");if(b){const _=Array.
from(b.options).find(A=>A.value==="1080p"),C=["grok-imagine-video-1.5","grok-imagine-video-1.5-lite"].
includes(f);_&&(_.disabled=!C),!C&&b.value==="1080p"&&(b.value="720p")}}r(h,"updateGrokVideoUi");function w(){
var _;const m=get("gemini-video-options");if(!m)return;const f=String(((_=get("model-select"))==null?
void 0:_.value)||"").toLowerCase();isGeminiVideoModel()?m.classList.remove("hidden"):m.classList.add(
"hidden");const b=get("gemini-video-resolution");if(b){const C=Array.from(b.options).find($=>$.value===
"4K"),A=f==="veo-3.1-lite-generate-preview"||f==="veo-3.1-fast-generate-preview"||f==="gemini-omni-f\
lash";C&&(C.disabled=A),A&&b.value==="4K"&&(b.value="1080p")}const v=get("gemini-video-duration-wrap");
v&&v.classList.toggle("hidden",f==="gemini-omni-1.1-flash")}r(w,"updateGeminiVideoUi");function x(){
const m=get("gemini-music-options");if(!m)return;const f=isGeminiRealtimeMusicModel(),b=isGeminiMusicModel()&&
!f;m.classList.toggle("hidden",!b);const v=get("lyria-realtime-studio-bar");v&&v.classList.toggle("h\
idden",!f)}r(x,"updateGeminiMusicUi");function k(){var A;const m=get("xai-chat-options");if(!m)return;
const f=String(((A=get("model-select"))==null?void 0:A.value)||"").toLowerCase(),b=f.startsWith("gro\
k-")&&!isGrokImageModel(f)&&!isGrokVideoModel(f)&&!f.includes("voice");m.classList.toggle("hidden",!b);
const v=get("xai-logprobs"),_=get("xai-top-logprobs"),C=f.includes("grok-4.20");v&&(v.disabled=C,C&&
(v.checked=!1)),_&&(_.disabled=C,C&&(_.value=""))}r(k,"updateXaiChatUi");function S(){const m=isMistralOcrModel(),
f=get("mistral-ocr-options");f&&f.classList.toggle("hidden",!m);const b=get("modal-mistral-ocr-optio\
ns");b&&b.classList.toggle("hidden",!m),["canvas-mode-container","coding-mode-container","browser-fa\
st-mode-container"].forEach(v=>{const _=get(v);_&&(_.classList.toggle("opacity-50",m),_.classList.toggle(
"pointer-events-none",m))}),m&&(canvasModeEnabled&&syncCanvasModeUi(!1,{persist:!1}),codingModeEnabled&&
syncCodingModeUi(!1,{persist:!1}),typeof browserFastModeEnabled!="undefined"&&browserFastModeEnabled&&
setBrowserFastModeEnabled(!1))}r(S,"updateMistralOcrUi");function T(){const m=get("image-input-limit\
s");if(!m)return;const f=(get("model-select").value||"").toLowerCase();let b="",v=!1;if(f.includes("\
gpt-image"))v=!0,b=['<div class="font-bold text-gray-300 mb-1">GPT-Image \u5165\u529B\u5236\u9650</div>',
"<div>\u6700\u5927 16 \u679A / \u753B\u50CF1\u679A\u3042\u305F\u308A 50MB \u672A\u6E80 / PNG\u30FBJPG\u30FBWEBP</div>",
"<div>\u30DE\u30B9\u30AF\u4F7F\u7528\u6642: PNG\u306E\u307F\u30014MB\u672A\u6E80\u3001\u5143\u753B\u50CF\u3068\u540C\u30B5\u30A4\u30BA</div>"].
join("");else if(f==="deepseek-v4.1-flash"||f==="deepseek-v4-flash-vision-exp")v=!0,b=['<div class="\
font-bold text-gray-300 mb-1">DeepSeek V4.1 Flash \u5165\u529B\u5236\u9650</div>',"<div>JPEG\u30FBPNG\u30FBGIF\
\u30FBWebP / \u753B\u50CF1\u679A\u3042\u305F\u308A\u6700\u592732MB / \u30EA\u30AF\u30A8\u30B9\u30C8\u5408\u8A0848MB</div>",
"<div>\u753B\u50CF\u306F\u7D04800\xD7800\u76F8\u5F53\u3078\u81EA\u52D5\u30EA\u30B5\u30A4\u30BA\uFF081\u679A\u3042\u305F\u308A\u6700\u5927384\u30C8\u30FC\u30AF\u30F3\uFF09</div>"].
join("");else if(!f.includes("deepseek"))if(isGeminiImageModelKey(f))v=!0,f.includes("gemini-3.1-fla\
sh-lite-image")?b=['<div class="font-bold text-gray-300 mb-1">Nano Banana 2 Lite \u5165\u529B\u76EE\u5B89</div>',
"<div>\u753B\u50CF\u751F\u6210\u30FB\u7DE8\u96C6 / 1K\u51FA\u529B / \u6700\u592714\u679A\u306E\u53C2\u7167\u753B\u50CF\u306B\u5BFE\u5FDC</div>",
"<div>\u8907\u6570\u53C2\u7167\u3084\u9023\u7D9A\u7DE8\u96C6\u3088\u308A\u3001\u4F4E\u9045\u5EF6\u30FB\u5927\u91CF\u751F\u6210\u5411\u3051\u3067\u3059</div>"].
join(""):f==="gemini-nano-banana-2.1"?b=['<div class="font-bold text-gray-300 mb-1">Nano Banana 2.1 \
\u5165\u529B\u76EE\u5B89</div>',"<div>\u753B\u50CF\u751F\u6210\u30FB\u7DE8\u96C6 / 1K\u30FB2K\u30FB4K\u51FA\u529B / \u6700\u592714\u679A\u306E\u53C2\u7167\u753B\u50CF\u306B\u5BFE\u5FDC</div>",
"<div>\u52D5\u753B\u3092\u53C2\u8003\u306B\u3057\u305F\u753B\u50CF\u751F\u6210\u306B\u3082\u5BFE\u5FDC\u3057\u307E\u3059</div>"].
join(""):f.includes("gemini-3.1-flash-image")?b=['<div class="font-bold text-gray-300 mb-1">Nano Ban\
ana 2 \u5165\u529B\u76EE\u5B89</div>',"<div>\u753B\u50CF\u5165\u529B\u306F\u6700\u59273\u679A\u7A0B\u5EA6\u3092\u63A8\u5968\uFF08Gemini 3.1 Flash Image\uFF09</div>"].
join(""):f.includes("gemini-2.5")&&f.includes("image")?b=['<div class="font-bold text-gray-300 mb-1"\
>Nano Banana \u5165\u529B\u76EE\u5B89</div>',"<div>\u753B\u50CF\u5165\u529B\u306F\u6700\u59273\u679A\u307E\u3067\u304C\u63A8\u5968</div>"].
join(""):b=['<div class="font-bold text-gray-300 mb-1">Nano Banana Pro \u5165\u529B\u76EE\u5B89</div>',
"<div>\u9AD8\u7CBE\u5EA6\u306F\u6700\u59275\u679A / \u5408\u8A0814\u679A\u307E\u3067\u5BFE\u5FDC</div>"].
join("");else if(isMistralOcrModel(f))v=!0,b=['<div class="font-bold text-gray-300 mb-1">Mistral OCR\
 4 \u5165\u529B</div>',"<div>PDF / PNG / JPEG / TIFF / BMP / GIF / WEBP / DOCX / PPTX\u3001\u307E\u305F\u306F\u516C\u958BURL</div>",
"<div>\u6700\u5927 512MB / \u4F1A\u8A71\u5C65\u6B74\u306F\u9001\u4FE1\u3057\u307E\u305B\u3093 / \u30C1\u30E3\u30C3\u30C8\u88DC\u5B8C\u30FBSearch\u30FBPython\u30FBCanvas \u975E\u5BFE\u5FDC</div>"].
join("");else if(f.includes("grok"))v=!0,b=['<div class="font-bold text-gray-300 mb-1">Grok \u753B\u50CF\u5165\u529B\u5236\u9650</\
div>',"<div>\u6700\u5927 20MiB / PNG\u30FBJPG \u306E\u307F / \u679A\u6570\u5236\u9650\u306A\u3057</div>"].
join("");else if(isIdeogramModel(f)){v=!0;const _=f.toLowerCase()==="ideogram-4.6"?"Ideogram 4.6 \u5165\u529B\u5236\
\u9650":"Ideogram 4.5 \u5165\u529B\u5236\u9650";b=ideogramModelTraits(f).edit?[`<div class="font-bol\
d text-gray-300 mb-1">${_}</div>`,"<div>\u7DE8\u96C6\u3059\u308B\u753B\u50CF1\u679A + \u53C2\u8003\u753B\u50CF\u306F\u6700\u59274\u679A / 1\u679A\u3042\u305F\u308A25MB\u307E\u3067 / PNG\u30FBJPEG\u30FBWEBP</div>",
"<div>\u753B\u50CF\u304C\u306A\u3044\u5834\u5408\u306F\u76F4\u524D\u306E\u753B\u50CF\u3092\u7DE8\u96C6\u3057\u307E\u3059\u3002\u80CC\u666F\u524A\u9664\u3068 Object Remover \u3082\u5229\u7528\u3067\u304D\u307E\u3059</div>"].
join(""):['<div class="font-bold text-gray-300 mb-1">Ideogram \u5165\u529B</div>',"<div>\u751F\u6210\u30FB\u7DE8\u96C6\u3067\u306F\u753B\u50CF\u5165\u529B\u306F\
 Ideogram 4.6 / 4.5 \u306E\u307F\u3002\u80CC\u666F\u524A\u9664\u3068 Object Remover \u306F\u5168\u30E2\u30C7\u30EB\u3067\u5229\u7528\u3067\u304D\u307E\u3059</div>"].
join("")}else f.includes("grok")&&f.includes("video")&&(v=!0,b=['<div class="font-bold text-gray-300\
 mb-1">Grok \u52D5\u753B\u751F\u6210\u5236\u9650</div>',"<div>Duration: 1-15s / Resolution: 720p, 48\
0p</div>","<div>\u753B\u50CF\u304B\u3089\u306E\u52D5\u753B\u751F\u6210\u306B\u5BFE\u5FDC (PNG\u30FBJPG)</div>"].
join(""));v?(m.innerHTML=b,m.classList.remove("hidden")):(m.classList.add("hidden"),m.innerHTML="")}
r(T,"updateImageInputLimits");function L(){const m=get("enable-sys-prompt"),f=!!(m&&m.disabled),b=!!(m&&
m.checked);D(),m&&(m.disabled?!f&&b?m.dataset.restoreChecked="1":f||delete m.dataset.restoreChecked:
(f&&m.dataset.restoreChecked==="1"&&(m.checked=!0),delete m.dataset.restoreChecked))}r(L,"toggleOpti\
ons"),window.toggleOptions=L;function j(m){const f=get("thinking-options"),b=get("thinking-level"),v=get(
"reasoning-effort"),_=get("enable-thinking"),C=get("thinking-budget-label"),A=get("thinking-budget"),
$=m==="effort";if(f&&(f.dataset.thinkingMode=$?"effort":"thinking"),b&&b.classList.toggle("hidden",$),
v&&v.classList.toggle("hidden",!$),C&&C.classList.toggle("hidden",$),A&&A.classList.toggle("hidden",
$),!!_)if($){_.dataset.thinkingChecked===void 0&&(_.dataset.thinkingChecked=_.checked?"1":"0");const O=v?
Array.from(v.options).find(X=>X.value==="none"):null,W=!!(O&&!O.disabled&&!O.classList.contains("hid\
den"));_.checked=W?!!(v&&String(v.value||"").toLowerCase()!=="none"):!0,_.disabled=!W}else _.dataset.
thinkingChecked!==void 0&&(_.checked=_.dataset.thinkingChecked==="1",delete _.dataset.thinkingChecked)}
r(j,"setComposerThinkingMode");function D(){const m=get("model-select");if(!m)return;const f=m.value,
b=String(f||"").toLowerCase(),v=b.includes("deepseek"),_=b.startsWith("glm-"),C=get("thinking-option\
s"),A=get("reasoning-effort-container"),$=get("enable-thinking"),O=get("thinking-level"),W=get("thin\
king-budget"),X=get("enable-search"),se=get("search-container"),ue=get("url-context-container"),fe=get(
"enable-maps"),ne=get("maps-grounding-container"),he=get("enable-sys-prompt"),ae=get("sys-prompt-opt\
ion"),Ee=get("enable-python"),re=get("python-container"),Te=get("prompt-cache-container"),je=get("en\
able-prompt-cache"),me=f==="gpt-5-search-api",ke=f.includes("tts"),Fe=isMistralOcrModel(f),De=b.includes(
"gemini-3.1-flash-lite-image"),_t=b==="gemini-nano-banana-2.1",ct=b.includes("gemini-3.1-flash-image")&&
!De||_t,It=isClaudeModelKey(f),Xt=b==="gemini-3.8-flash-cyber",Pe=isLlmModel()&&!v&&!ke&&!b.includes(
"realtime")&&!b.includes("native-audio")&&!b.includes("live");Te&&(Pe?(Te.classList.remove("hidden",
"opacity-50","pointer-events-none"),je&&(je.disabled=!1)):(je&&(je.checked=!1,je.disabled=!0),Te.classList.
add("opacity-50","pointer-events-none"))),updatePromptCacheUi(),C&&C.classList.add("hidden"),A&&A.classList.
add("hidden"),j("thinking");const Me=get("vision-model-info");if(Me&&Me.classList.add("hidden"),A){const Ae=get(
"reasoning-effort");if(Ae){Array.from(Ae.options).forEach(ze=>{const Ze=b==="gpt-5.6"||b.startsWith(
"gpt-5.6-"),on=b.startsWith("gpt-6"),Sn=b==="gpt-6-sol"||b==="gpt-6-luna"||b==="gpt-6.1-terra",jn=b===
"deepseek-v4.1-flash"||b==="deepseek-v4-flash-0731"||b==="deepseek-v4-flash"||b==="deepseek-v4-flash\
-vision-exp",Cn=b==="deepseek-v4-pro",Q=b.includes("grok-4.5"),oe=b.includes("grok-4.6");ze.value===
"max"?ze.classList.toggle("hidden",!Ze&&!on&&!jn&&!Cn):ze.value==="xhigh"?ze.classList.toggle("hidde\
n",!oe&&!b.includes("multi-agent")&&!Ze&&!on):ze.value==="medium"?ze.classList.toggle("hidden",!(b.includes(
"grok-4.3")||Q||oe||b.includes("grok-4.20-0309-reasoning")||b.includes("grok-build")||b.includes("mu\
lti-agent")||b.includes("gpt-5")||on||b.includes("o1")||b.includes("o3"))):ze.value==="none"?ze.classList.
toggle("hidden",!b.includes("grok-4.3")&&!b.includes("grok-build")&&!b.includes("gpt-5")&&!Sn&&!jn&&
!Cn):ze.value==="low"&&ze.classList.toggle("hidden",Cn)});const Je=Ae.selectedOptions&&Ae.selectedOptions[0];
Je&&Je.classList.contains("hidden")&&(Ae.value=v?"high":"medium")}}ue&&ue.classList.add("hidden"),ne&&
ne.classList.add("hidden"),$&&($.disabled=!1),W&&(W.disabled=!0,W.classList.add("opacity-50"));const Qe=isGeminiImageModelKey(
f);if(ke||Fe)se&&(get("enable-search").checked=!1,se.classList.add("opacity-50","pointer-events-none")),
ue&&(get("enable-url-context").checked=!1,ue.classList.add("opacity-50","pointer-events-none")),ne&&
fe&&(fe.checked=!1,ne.classList.add("opacity-50","pointer-events-none")),re&&(Ee.checked=!1,re.classList.
add("opacity-50","pointer-events-none")),he&&ae&&(he.checked=!1,he.disabled=!0,ae.classList.add("opa\
city-50"));else if(ct||De)ne&&fe&&(fe.checked=!1,ne.classList.add("hidden","opacity-50","pointer-eve\
nts-none")),C.classList.remove("hidden"),_t?(Array.from(O.options).forEach(Ae=>{Ae.disabled=Ae.value===
"low"}),["minimal","medium","high"].includes(O.value)||(O.value="medium")):(Array.from(O.options).forEach(
Ae=>{["low","medium"].includes(Ae.value)&&(Ae.disabled=!0),["minimal","high"].includes(Ae.value)&&(Ae.
disabled=!1)}),["minimal","high"].includes(O.value)||(O.value=De?"minimal":"high")),$&&($.disabled=!1),
De&&(X&&(X.checked=!1,X.disabled=!0),se&&se.classList.add("opacity-50","pointer-events-none"));else if(Qe)
ne&&fe&&(fe.checked=!1,ne.classList.add("hidden","opacity-50","pointer-events-none"));else if(It)C.classList.
remove("hidden"),W&&(W.disabled=!1,W.classList.remove("opacity-50")),Array.from(O.options).forEach(Ae=>{
Ae.disabled=!0}),re&&(Ee.checked=!1,re.classList.add("opacity-50","pointer-events-none"));else if(Xt){
C&&C.classList.remove("hidden"),$&&($.checked=!0,$.disabled=!0),Array.from(O.options).forEach(Je=>{Je.
disabled=!["low","medium","high"].includes(Je.value)}),["low","medium","high"].includes(O.value)||(O.
value="medium"),[se,ue,ne,re].forEach(Je=>{Je&&Je.classList.add("opacity-50","pointer-events-none")}),
[X,fe,Ee].forEach(Je=>{Je&&(Je.checked=!1,Je.disabled=!0)});const Ae=get("enable-url-context");Ae&&(Ae.
checked=!1,Ae.disabled=!0),he&&ae&&(he.disabled=!1,ae.classList.remove("opacity-50"))}else if(f.includes(
"gemini")&&!Qe){C.classList.remove("hidden"),ue&&ue.classList.remove("hidden","opacity-50","pointer-\
events-none");const Ae=f.includes("gemini-3")||f.includes("gemini-4");ne&&(Ae?ne.classList.remove("h\
idden","opacity-50","pointer-events-none"):(fe&&(fe.checked=!1),ne.classList.add("hidden","opacity-5\
0","pointer-events-none")));const Je=f.includes("flash"),ze=f==="gemini-4-hydrogen";Array.from(O.options).
forEach(Ze=>{ze?Ze.disabled=!["low","medium","high","xhigh"].includes(Ze.value):f==="gemini-4-carbon"||
f==="gemini-4-argon"||f==="gemini-3.8-flash"||f==="gemini-3.7-flash"?Ze.disabled=!["low","medium","h\
igh"].includes(Ze.value):f==="gemini-3.6-flash"?Ze.disabled=!["medium","high"].includes(Ze.value):f===
"gemini-3.5-flash-lite"?Ze.disabled=!["minimal","medium","high"].includes(Ze.value):Ze.value==="xhig\
h"?Ze.disabled=!0:["minimal","medium"].includes(Ze.value)?Ze.disabled=!Je:Ze.disabled=!1}),ze&&!["lo\
w","medium","high","xhigh"].includes(O.value)?O.value="high":(f==="gemini-4-carbon"||f==="gemini-4-a\
rgon"||f==="gemini-3.8-flash"||f==="gemini-3.7-flash")&&!["low","medium","high"].includes(O.value)||
f==="gemini-3.6-flash"&&!["medium","high"].includes(O.value)?O.value="medium":f==="gemini-3.5-flash-\
lite"&&!["minimal","medium","high"].includes(O.value)?O.value="minimal":!Je&&["minimal","medium"].includes(
O.value)&&(O.value="high"),Ae?$&&($.checked=!0,$.disabled=!0):$&&($.disabled=!1),W&&f.includes("gemi\
ni-2.5")&&(W.disabled=!1,W.classList.remove("opacity-50")),W&&!f.includes("gemini-2.5")&&(W.disabled=
!0,W.classList.add("opacity-50"))}if(isLlmModel()&&(b.includes("gpt-5")||b.includes("o1")||b.includes(
"o3")||b.includes("grok-4.3")||b.includes("grok-4.5")||b.includes("grok-4.6")||b.includes("grok-4.20\
-0309-reasoning")||b.includes("grok-build")||b.includes("multi-agent")||b.includes("gpt")&&!b.includes(
"tts")))C&&C.classList.remove("hidden"),j("effort"),se&&se.classList.remove("opacity-50","pointer-ev\
ents-none");else if(v){C&&C.classList.remove("hidden"),j("effort");const Ae=get("vision-model-info");
if(Ae&&Ae.classList.toggle("hidden",b==="deepseek-v4.1-flash"||b==="deepseek-v4-flash-vision-exp"),X&&
(X.disabled=!1),se&&se.classList.remove("opacity-50","pointer-events-none"),ue){const Je=get("enable\
-url-context");Je&&(Je.checked=!1),ue.classList.add("opacity-50","pointer-events-none")}ne&&fe&&(fe.
checked=!1,ne.classList.add("opacity-50","pointer-events-none"))}else Fe||(se&&se.classList.remove("\
opacity-50","pointer-events-none"),ne&&fe&&(fe.checked=!1,ne.classList.add("hidden","opacity-50","po\
inter-events-none")));if(ke?re&&re.classList.add("opacity-50","pointer-events-none"):(re&&re.classList.
remove("opacity-50","pointer-events-none"),(!Qe||ct)&&!f.includes("gpt-image")&&(he.disabled=!1,ae.classList.
remove("opacity-50"))),(Qe&&!ct||f.includes("gpt-image")||isGrokImageModel()||isIdeogramModel(f)||isGrokVideoModel()||
Fe)&&he&&ae&&(he.checked=!1,he.disabled=!0,ae.classList.add("opacity-50")),re&&(isLlmModel()?(re.classList.
remove("hidden"),Ee.disabled=!1):(Ee.checked=!1,Ee.disabled=!0,re.classList.add("hidden"))),me?(X&&(X.
checked=!0,X.disabled=!0),se&&se.classList.add("opacity-50","pointer-events-none"),re&&(Ee.checked=!1,
Ee.disabled=!0,re.classList.add("opacity-50","pointer-events-none"))):X&&!f.includes("tts")&&!Fe&&!De&&
(X.disabled=!1),Xt){[X,fe,Ee].forEach(Je=>{Je&&(Je.checked=!1,Je.disabled=!0)});const Ae=get("enable\
-url-context");Ae&&(Ae.checked=!1,Ae.disabled=!0),[se,ue,ne,re].forEach(Je=>{Je&&Je.classList.add("o\
pacity-50","pointer-events-none")})}_&&(Me&&Me.classList.toggle("hidden",["glm-5.3-flash","glm-5.3-f\
lashx","glm-4.6v","glm-4.6v-flashx","glm-4.6v-flash","glm-4.5v"].includes(b)),[X,Ee].forEach(Ae=>{Ae&&
(Ae.checked=!1,Ae.disabled=!0)}),[se,re].forEach(Ae=>{Ae&&Ae.classList.add("opacity-50","pointer-eve\
nts-none")}));const St=get("mask-btn");St&&(isGptImageModel()||isIdeogramObjectRemoval()?St.classList.
remove("hidden"):(St.classList.add("hidden"),currentMaskImage=null,updateMaskPreview())),updateTtsUi(),
updateStsUi(),updateStsOptions(),d(),u(),g(),y(),h(),w(),x(),updateBatchUi(f);const Yt=get("gemini-f\
ree-tier-container");if(Yt){const Ae=typeof isGeminiApiModel=="function"&&isGeminiApiModel(f)&&(typeof currentGeminiBackend!=
"function"||currentGeminiBackend()!=="vertex_ai");Yt.classList.toggle("hidden",!Ae)}k(),S(),T(),purgeUnsupportedAttachments(
!0),refreshMinimalOptionsIfOpen(),applyMcpPromptChipUi()}r(D,"toggleOptionsForModel"),get("model-sel\
ect")&&(get("model-select").addEventListener("change",L),get("model-select").addEventListener("chang\
e",()=>schedulePromptTokenEstimate(!0))),bindPromptCacheControls(),L(),minimalPromptMode?setMinimalPromptMode(
!0):setCompactPromptMode(compactPromptMode,!0),renderWelcomeQuickStart();const J=get("enable-canvas-\
mode");J&&(J.checked=canvasModeEnabled,J.addEventListener("change",()=>syncCanvasModeUi(J.checked))),
syncCanvasModeUi(canvasModeEnabled,{persist:!1,skipReset:!1});const H=get("enable-coding-mode");H&&(H.
checked=codingModeEnabled,H.addEventListener("change",()=>syncCodingModeUi(H.checked))),get("clear-c\
oding-target-btn")&&get("clear-coding-target-btn").addEventListener("click",()=>{codingTargetSelection=
null,syncCodingModeUi(codingModeEnabled,{persist:!1}),showToast("\u6700\u65B0\u306E\u30B3\u30FC\u30C9\u30D6\u30ED\u30C3\u30AF\u3092\u81EA\u52D5\u9078\u629E\u3057\u307E\u3059",
"info",!1)}),syncCodingModeUi(codingModeEnabled,{persist:!1}),get("canvas-panel-close-btn")&&get("ca\
nvas-panel-close-btn").addEventListener("click",()=>syncCanvasModeUi(!1)),get("canvas-panel-clear-bt\
n")&&get("canvas-panel-clear-btn").addEventListener("click",()=>{canvasModeEnabled&&(resetCanvasPreviewPanel(),
showToast("Canvas\u30D7\u30EC\u30D3\u30E5\u30FC\u3092\u30AF\u30EA\u30A2\u3057\u307E\u3057\u305F","in\
fo",!1))}),get("canvas-block-list")&&get("canvas-block-list").addEventListener("click",m=>{const f=m.
target.closest("[data-canvas-block-index]");if(!f)return;const b=Number(f.getAttribute("data-canvas-\
block-index"));applyCanvasSelection(b,{view:"preview",animateView:!0,transitionFrom:"blocks"})}),get(
"canvas-source-select")&&get("canvas-source-select").addEventListener("change",m=>{if(m.target.value===
"")return;const f=Number(m.target.value);Number.isInteger(f)&&applyCanvasSelection(f,{view:"source"})}),
get("canvas-panel-tabs")&&get("canvas-panel-tabs").addEventListener("click",m=>{const f=m.target.closest(
"[data-canvas-panel-view]");if(!f)return;const b=f.getAttribute("data-canvas-panel-view");syncCanvasPanelViewUi(
b,{focus:!1})}),get("canvas-panel-copy-btn")&&get("canvas-panel-copy-btn").addEventListener("click",
()=>{const m=getCanvasModeElements(),f=m&&m.code&&m.code.textContent||"";if(!f.trim()){showToast("\u30B3\u30D4\
\u30FC\u3059\u308B\u30B3\u30FC\u30C9\u304C\u3042\u308A\u307E\u305B\u3093","info",!1);return}copyToClipboard(
f,()=>showToast("Canvas\u30B3\u30FC\u30C9\u3092\u30B3\u30D4\u30FC\u3057\u307E\u3057\u305F","success"),
()=>showToast("\u30B3\u30D4\u30FC\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",!0))});const I=get(
"prompt-controls-toggle-btn");I&&(I.onclick=()=>togglePromptControlDetails()),get("tts-voice")&&get(
"tts-voice").addEventListener("change",updateTtsUi),get("gpt-image-format")&&get("gpt-image-format").
addEventListener("change",()=>d()),get("gemini-image-size")&&get("gemini-image-size").addEventListener(
"change",()=>u()),get("tts-speed")&&get("tts-speed-label")&&get("tts-speed").addEventListener("input",
()=>{get("tts-speed-label").textContent=`${Number(get("tts-speed").value||1).toFixed(2)}x`}),get("st\
s-speed")&&get("sts-speed-label")&&get("sts-speed").addEventListener("input",()=>{get("sts-speed-lab\
el").textContent=`${Number(get("sts-speed").value||1).toFixed(2)}x`}),window.marked&&typeof window.marked.
use=="function"&&window.marked.use({renderer:{code(m,f,b){const v=(f||"").match(/\S*/)[0];if(v==="py\
exec")return"";if(v==="chat_error")return buildChatErrorBubbleHtml(m||"");const _=m||"",C=(v||"").toLowerCase();
if(C==="mathsvg"){const ae=getRenderableSvgCode("mathsvg",_);return ae&&typeof window.buildMathSvgRenderHtml==
"function"?window.buildMathSvgRenderHtml(ae):""}let A="";try{const ae=hljs.getLanguage(v)?v:"plainte\
xt";activeStreamingBubbleId&&_.length>2e4?A=escapeHtml(_):A=hljs.highlight(_,{language:ae}).value}catch{
A=escapeHtml(_)}const $=encodeURIComponent(_).replace(/'/g,"%27"),O=detectBlockedScriptsInCode(_),W=hashString(
`${v||"TEXT"}
${_||""}`);let X="";if(canvasModeEnabled){const ae=String(canvasPreviewState.selectedKey||"")===W,Ee=ae?
"Canvas\u3067\u8868\u793A\u4E2D":"Canvas\u3067\u30D7\u30EC\u30D3\u30E5\u30FC\u3059\u308B";X=`<button\
 class="canvas-preview-btn${ae?" canvas-active":""}" data-code="${$}" data-code-key="${W}" data-canv\
as-lang="${escapeHtml(v||"txt")}" title="${Ee}" aria-label="${Ee}" aria-pressed="${ae?"true":"false"}\
"><i class="fas ${ae?"fa-layer-group":"fa-window-restore"}"></i></button>`}else if(isHtmlPreviewCandidate(
C,_)){const ae=O?"\u30BB\u30FC\u30D5\u30D7\u30EC\u30D3\u30E5\u30FC":"\u30D7\u30EC\u30D3\u30E5\u30FC";
X=`<button class="html-preview-btn" data-code="${$}" ${O?'data-suspicious="1"':""} title="${ae}" ari\
a-label="${ae}"><i class="fas ${O?"fa-shield-halved":"fa-up-right-from-square"}"></i></button>`}const se=`\
<button class="download-btn" data-code="${$}" data-lang="${v||"txt"}" title="\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9" aria-label="\u30C0\u30A6\u30F3\
\u30ED\u30FC\u30C9"><i class="fas fa-download"></i></button>`,ue=C==="diff"?"":`<button class="codin\
g-target-btn" data-code="${$}" data-code-key="${W}" data-coding-lang="${escapeHtml(v||"text")}" aria\
-pressed="false" title="Coding Mode\u306E\u7DE8\u96C6\u5BFE\u8C61\u306B\u6307\u5B9A" aria-label="\u7DE8\u96C6\u5BFE\u8C61\u306B\u6307\u5B9A"><i class="fas fa-quote-right"></i>\
</button>`,fe=(v||"TEXT")+(O?' <span class="suspicious-badge" title="polyfill.io \u306A\u3069\u306E\u5371\u967A\u30B9\u30AF\u30EA\u30D7\u30C8URL\u3092\u691C\u51FA\u3057\u307E\u3057\
\u305F">\u26A0</span>':""),ne=getRenderableSvgCode(C,_);return`${ne?buildSvgCodeRenderHtml(ne,W):""}\
<div class="code-wrapper collapsed" data-collapsed="true" data-code-key="${W}"><div class="code-head\
er"><span class="code-lang">${fe}</span><div class="code-actions"><button class="code-toggle" aria-e\
xpanded="false" title="\u5C55\u958B" aria-label="\u5C55\u958B"><i class="fas fa-chevron-down"></i></button>${ue}${X}${se}\
<button class="copy-btn" data-code="${$}" title="\u30B3\u30D4\u30FC" aria-label="\u30B3\u30D4\u30FC"><i class="fas fa-copy"></i></\
button></div></div><div class="code-body"><pre><code class="hljs language-${v}">${A}</code></pre></d\
iv></div>`},link(m,f,b){return`<a href="${m}" title="${f||""}" target="_blank">${b}</a>`},image(m,f,b){
return buildChatImageHtml(m,{alt:b,title:f})}},breaks:!0,gfm:!0}),threadObserver=new IntersectionObserver(
m=>{m[0].isIntersecting&&hasMoreThreads&&loadThreads(!0)},{root:get("thread-list"),threshold:.1}),threadObserver.
observe(get("scroll-sentinel")),initLowBandwidthMode(),checkVersion(),(bi=get("version-update-dismis\
s"))==null||bi.addEventListener("click",()=>{const m=localStorage.getItem("app_version")||"";m&&localStorage.
setItem("version_notified",m),hideModal("version-update-modal")});const M=get("version-update-clear-\
cache");if(M&&(M.checked=!!(window.CHAT_CONFIG&&window.CHAT_CONFIG.clearCacheOnVersionUpdate),M.addEventListener(
"change",()=>{versionUpdateCachePreferenceSavePromise=saveVersionUpdateCachePreference(M.checked)})),
(yi=get("version-update-reload"))==null||yi.addEventListener("click",async()=>{var f;await versionUpdateCachePreferenceSavePromise.
catch(()=>{}),!!((f=get("version-update-clear-cache"))!=null&&f.checked)?await clearSiteCacheAndReload(
get("version-update-reload"),{scanFirst:!0}):location.reload()}),window.ConnectionMonitor&&(window.ConnectionMonitor.
setVersionChangeHandler(m=>{m&&m!==appVersion&&(localStorage.getItem("version_notified")||"")!==m&&(localStorage.
setItem("app_version",m),purgeCaches().then(()=>checkAndNotifyVersion(m)))}),window.ConnectionMonitor.
start(),window.addEventListener("online",()=>window.ConnectionMonitor.probeNow()),window.addEventListener(
"offline",()=>{window.ConnectionMonitor.cancelProbe(),window.ConnectionMonitor.setUnavailable("offli\
ne")}),window.addEventListener("focus",()=>window.ConnectionMonitor.probeNow()),document.addEventListener(
"visibilitychange",()=>{document.hidden||window.ConnectionMonitor.probeNow()}),window.addEventListener(
"pagehide",()=>window.ConnectionMonitor.stop())),applyCacheMode(useSwCache),botConfig&&botConfig.lock&&
botConfig.lock.active&&!isAdminUser&&showBotLockOverlay(botConfig.lock.message,botConfig.lock.remaining_seconds),
window.__turnstileApiLoaded&&window.initTurnstileWidget&&window.initTurnstileWidget(),botConfig&&botConfig.
globalEnabled&&botConfig.accountEnabled&&!isAdminUser){botConfig.turnstileVerified&&(botDetectionVerified=
!0);try{botTelemetry.start()}catch(m){console.error(m)}try{runBotDetectionGate()}catch(m){console.error(
m)}}else{const m=get("turnstile-container");m&&m.classList.add("hidden")}const P=r(m=>{if(!m)return"\
\u4E0D\u660E";const f=new Date(m);return Number.isNaN(f.getTime())?m:f.toLocaleString()},"formatSess\
ionTime"),R=r(m=>{const f=Array.isArray(m)?m:[],b=get("passkey-list"),v=get("passkey-count");if(v&&(v.
innerText=String(f.length)),!!b){if(!f.length){b.innerHTML='<div class="text-[11px] text-gray-500">\u767B\
\u9332\u6E08\u307F\u306E\u30D1\u30B9\u30AD\u30FC\u306F\u3042\u308A\u307E\u305B\u3093\u3002</div>';return}
b.innerHTML="",f.forEach((_,C)=>{const A=_&&_.id?String(_.id):"",$=document.createElement("div");$.className=
"bg-gray-800/60 border border-gray-700 rounded p-2 flex items-center justify-between gap-2";const O=document.
createElement("div");O.className="min-w-0";const W=document.createElement("div");W.className="text-x\
s text-gray-200 truncate",W.innerText=_&&_.name?String(_.name):`Security Key ${C+1}`;const X=document.
createElement("div");X.className="text-[10px] text-gray-500 mt-1",X.innerText=_&&_.created_at?`\u767B\u9332\u65E5\u6642:\
 ${P(_.created_at)}`:"\u767B\u9332\u65E5\u6642: \u4E0D\u660E",O.appendChild(W),O.appendChild(X),$.appendChild(
O);const se=document.createElement("button");se.type="button",se.className="bg-red-700 hover:bg-red-\
600 text-white px-2 py-1 rounded text-[10px] font-bold btn-hover shrink-0",se.innerText="\u524A\u9664",
se.disabled=!A,A&&(se.onclick=()=>window.removeWebAuthnCredential(A)),$.appendChild(se),b.appendChild(
$)})}},"renderPasskeyList"),N=r(m=>{const f=get("session-list");if(f){if(!m||!m.length){f.innerHTML=
'<div class="text-xs text-gray-500">\u30A2\u30AF\u30C6\u30A3\u30D6\u306A\u30BB\u30C3\u30B7\u30E7\u30F3\u306F\u3042\u308A\u307E\u305B\u3093\u3002</div>';
return}f.innerHTML=m.map(b=>{const v=b.is_current?'<span class="text-[10px] bg-blue-600 text-white p\
x-1.5 py-0.5 rounded">\u73FE\u5728</span>':"",_=b.is_revoked?'<span class="text-[10px] bg-gray-700 t\
ext-gray-300 px-1.5 py-0.5 rounded">\u5931\u52B9</span>':"",C=!b.is_current&&!b.is_revoked?`<button \
data-session-id="${escapeHtml(b.id)}" class="session-revoke-btn bg-gray-700 hover:bg-gray-600 text-w\
hite px-3 py-1 rounded text-[11px] font-bold btn-hover">\u30ED\u30B0\u30A2\u30A6\u30C8</button>`:"",
A=(b.user_agent||"Unknown").slice(0,120),$=b.ip_address||"Unknown";return`<div class="ui-enter-item \
bg-gray-800/60 border border-gray-700 rounded p-3 flex items-center justify-between gap-3"><div clas\
s="min-w-0"><div class="flex items-center gap-2 mb-1">${v}${_}<div class="text-xs text-gray-200">${escapeHtml(
$)}</div></div><div class="text-[11px] text-gray-400 truncate">${escapeHtml(A)}</div><div class="tex\
t-[10px] text-gray-500 mt-1">\u6700\u7D42\u30A2\u30AF\u30BB\u30B9: ${escapeHtml(P(b.last_seen_at))} \
/ \u4F5C\u6210: ${escapeHtml(P(b.created_at))}</div></div>${C}</div>`}).join(""),f.querySelectorAll(
".session-revoke-btn").forEach(b=>{b.onclick=async()=>{const v=b.getAttribute("data-session-id");if(!v||
!confirm("\u3053\u306E\u30BB\u30C3\u30B7\u30E7\u30F3\u3092\u30ED\u30B0\u30A2\u30A6\u30C8\u3057\u307E\u3059\u304B\uFF1F"))
return;const _=await apiFetch("/api/sessions/revoke",{method:"POST",headers:{"Content-Type":"applica\
tion/json"},body:JSON.stringify({id:v})});let C={};try{C=await _.json()}catch{}if(_.ok){if(C.logged_out){
location.href="/login";return}await V()}else showToast(C&&C.error||"\u30ED\u30B0\u30A2\u30A6\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}})}},"renderSessions"),V=r(async()=>{const m=get("session-list");m&&(m.innerHTML='<div c\
lass="text-xs text-gray-500">\u8AAD\u307F\u8FBC\u307F\u4E2D...</div>');const f=await apiFetch("/api/\
sessions");let b={};try{b=await f.json()}catch{}if(!f.ok){if(b&&b.error==="session_revoked"){location.
href="/login";return}m&&(m.innerHTML='<div class="text-xs text-red-400">\u30BB\u30C3\u30B7\u30E7\u30F3\u306E\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002</div>');
return}const v=(b.sessions||[]).filter(_=>!_.is_revoked);N(v)},"loadSessions"),E=r(()=>{const m=get(
"session-refresh-btn");m&&(m.onclick=()=>V());const f=get("session-revoke-others-btn");f&&(f.onclick=
async()=>{if(!confirm("\u73FE\u5728\u306E\u7AEF\u672B\u4EE5\u5916\u3092\u30ED\u30B0\u30A2\u30A6\u30C8\u3057\u307E\u3059\u304B\uFF1F"))
return;(await apiFetch("/api/sessions/revoke_others",{method:"POST"})).ok?await V():showToast("\u64CD\u4F5C\u306B\u5931\u6557\
\u3057\u307E\u3057\u305F","error",!0)});const b=get("session-revoke-all-btn");b&&(b.onclick=async()=>{
if(!confirm("\u5168\u30BB\u30C3\u30B7\u30E7\u30F3\u3092\u5F37\u5236\u30ED\u30B0\u30A2\u30A6\u30C8\u3057\u307E\u3059\u3002\u3088\u308D\u3057\u3044\u3067\u3059\u304B\uFF1F"))
return;(await apiFetch("/api/sessions/revoke_all",{method:"POST"})).ok?location.href="/login":showToast(
"\u64CD\u4F5C\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",!0)})},"bindSessionButtons");if(ensureUserSettingsSnapshot().
then(m=>{m&&(currentVisionModel=m.default_vision_model||"gemini-3-flash-preview"),applyChatDefaults(
m);try{loadMcpServers()}catch{}m&&m.theme_color&&applyThemeColor(m.theme_color,!0),m&&Object.prototype.
hasOwnProperty.call(m,"minimal_prompt_mode")&&m.minimal_prompt_mode?setMinimalPromptMode(!0):m&&Object.
prototype.hasOwnProperty.call(m,"compact_prompt_mode")&&setCompactPromptMode(!!m.compact_prompt_mode),
get("set-server-diagnostic-log-retention-hours")&&(get("set-server-diagnostic-log-retention-hours").
value=m.server_diagnostic_log_retention_hours||1),get("set-server-diagnostic-log")&&(get("set-server\
-diagnostic-log").checked=m.enable_server_diagnostic_log===!0),get("set-client-debug-log")&&syncClientDebugLogToggle(
m.enable_client_debug_log===!0,"settings sync"),m&&Object.prototype.hasOwnProperty.call(m,"show_head\
er_feedback_button")&&(get("set-header-feedback-button")&&(get("set-header-feedback-button").checked=
m.show_header_feedback_button===!0),typeof syncHeaderFeedbackButtonVisibility=="function"&&syncHeaderFeedbackButtonVisibility(
m.show_header_feedback_button===!0));const f=get("enable-sys-prompt");f&&m&&m.system_prompt&&String(
m.system_prompt).trim()&&(!f.disabled&&!m.default_enable_system_prompt&&!m.use_last_chat_settings&&(f.
checked=!0),L())}).catch(()=>{}),installAdminSidebarDebugObserver(),isAdminSidebarDebugEnabled())try{
nativeConsoleInfo(ADMIN_SIDEBAR_DEBUG_PREFIX,"enabled. Open the browser DevTools Console (F12). Afte\
r reproducing, run copyAdminSidebarDebug() and paste the result.")}catch{}snapshotSidebarHistory("pa\
ge-init"),loadThreads(),loadSkills(),typeof window.loadProjects=="function"&&window.loadProjects(),get(
"send-btn").onclick=()=>{isStopMode?stopGeneration():sendMessage()},get("new-chat-btn").onclick=()=>startNewChat(),
bindUploadButton(),bindThinkingEffortSync(),bindMinimalOptionsEvents();const F=get("vision-model-cha\
nge-btn");F&&(F.onclick=()=>_openVisionModelSelector());const U=get("compression-format-only");U&&(U.
onchange=()=>{const m=U.checked,f=get("compression-max-size"),b=get("compression-max-dim");f&&(f.disabled=
m),b&&(b.disabled=m);const v=get("compression-size-wrap"),_=get("compression-dim-wrap");v&&(v.style.
opacity=m?"0.4":"1"),_&&(_.style.opacity=m?"0.4":"1")});const B=r(()=>{const m=get("enable-temporary\
-chat");!m||m.dataset.bound==="1"||(m.dataset.bound="1",m.checked=!!temporaryChatEnabled,m.onchange=
async()=>{const f=temporaryChatEnabled;await applyTemporaryChatSetting(m.checked)||(setTemporaryChatUiState(
f),ensureTemporaryChatHeartbeat(!1))})},"bindTemporaryChatToggle");B(),document.addEventListener("vi\
sibilitychange",()=>{document.visibilityState==="visible"&&ensureTemporaryChatHeartbeat(!0)}),window.
addEventListener("focus",()=>{ensureTemporaryChatHeartbeat(!0)}),window.addEventListener("beforeunlo\
ad",()=>{stopTemporaryChatHeartbeat(),stopCameraCaptureStream()});const q=get("storage-usage-refresh");
q&&(q.onclick=()=>loadStorageUsage());let te=null;const G=r(()=>{const m=new Uint8Array(16);return window.
crypto.getRandomValues(m),Array.from(m,f=>f.toString(16).padStart(2,"0")).join("")},"createAccountTr\
ansferId"),K=r((m={})=>{const f=get("account-transfer-progress"),b=get("account-transfer-progress-ba\
r"),v=get("account-transfer-progress-percent"),_=get("account-transfer-progress-text"),C=get("accoun\
t-transfer-progress-detail"),A=Math.max(0,Math.min(100,Number(m.progress)||0));if(f&&f.classList.remove(
"hidden"),b&&(b.style.width=`${A}%`),v&&(v.textContent=`${Math.round(A)}%`),_&&(_.textContent=m.message||
"\u51E6\u7406\u72B6\u6CC1\u3092\u78BA\u8A8D\u3057\u3066\u3044\u307E\u3059"),C){const O={queued:"\u9806\u756A\u5F85\u3061",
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
completed:"\u5B8C\u4E86",failed:"\u5931\u6557"};C.textContent=O[m.phase]||"\u51E6\u7406\u72B6\u6CC1\u3092\u78BA\u8A8D\u3057\u3066\u3044\u307E\u3059\u3002"}
const $=get("account-transfer-cancel-btn");$&&$.classList.toggle("hidden",["ready","completed","fail\
ed","cancelled","expired"].includes(m.phase))},"renderAccountTransferProgress"),le=r(m=>{xe&&(xe.disabled=
!!m);const f=get("account-import-btn");f&&(f.disabled=!!m);const b=get("account-transfer-cancel-btn");
b&&(b.disabled=!m)},"setAccountTransferControls"),ce=r((m={})=>{const f=get("account-export-ready"),
b=get("account-export-ready-text"),v=get("account-export-expiry"),_=get("account-export-download-btn"),
C=!!(m.available&&m.download_url);if(f&&f.classList.toggle("hidden",!C),!C){_&&_.removeAttribute("hr\
ef");return}const A=Math.max(0,Number(m.size_bytes)||0),$=A>=1024*1024*1024?`${(A/(1024*1024*1024)).
toFixed(2)} GB`:`${(A/(1024*1024)).toFixed(1)} MB`;if(b){const O=Number(m.unreadable_count)>0?`\uFF08\u8AAD\u53D6\u4E0D\u80FD\
 ${Number(m.unreadable_count)}\u4EF6\u3092\u5FA9\u65E7\u7528\u3068\u3057\u3066\u53CE\u9332\uFF09`:"";
b.textContent=`\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8ZIP\u3092\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9\u3067\u304D\u307E\u3059\uFF1A${$}${O}`}
if(v){const O=m.expires_at?new Date(m.expires_at):null;v.textContent=O&&!Number.isNaN(O.getTime())?`\
\u4FDD\u5B58\u671F\u9650\uFF1A${O.toLocaleString()}\uFF08\u671F\u9650\u5F8C\u306B\u81EA\u52D5\u524A\u9664\uFF09`:
"\u5B8C\u6210\u304B\u30891\u6642\u9593\u5F8C\u306B\u81EA\u52D5\u524A\u9664\u3055\u308C\u307E\u3059\u3002"}
_&&(_.href=m.download_url)},"renderAccountExportAvailability"),ee=r(async m=>{for(;te===m&&!m.stopped;){
try{const f=await apiFetch(`/api/account/transfer/${m.id}`,manualSpinnerRequestOptions({cache:"no-st\
ore"})),b=await f.json().catch(()=>({}));if(f.ok&&(b.state!=="pending"&&K(b),["ready","completed","f\
ailed","cancelled","expired"].includes(b.state)))return b}catch{}await new Promise(f=>setTimeout(f,700))}
return null},"pollAccountTransfer"),de=r((m,f,b=!0)=>{f&&(K(f),ce(f),b&&f.state==="ready"?showToast(
f.message||"\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8ZIP\u306E\u6E96\u5099\u304C\u5B8C\u4E86\u3057\u307E\u3057\u305F",
Number(f.unreadable_count)>0?"warning":"success",Number(f.unreadable_count)>0):b&&f.state==="failed"&&
showToast(f.message||"\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0),_e(m))},"handleFinishedAccountExport"),Y=r(async()=>{try{const m=await apiFetch("/api/ac\
count/export/latest",manualSpinnerRequestOptions({cache:"no-store"})),f=await m.json().catch(()=>({}));
if(!m.ok)return;if(ce(f),f.state==="ready"){K(f);return}if(["failed","cancelled","expired"].includes(
f.state)){K(f);return}if(!["queued","running","cancelling"].includes(f.state)||!f.job_id||te&&te.id===
f.job_id||te)return;const b={id:f.job_id,type:"export",stopped:!1,restored:!0};te=b,le(!0),K(f);const v=await ee(
b);v&&de(b,v,!0)}catch{}},"refreshLatestAccountExport"),_e=r(m=>{te===m&&(te=null),m.stopped=!0,le(!1)},
"finishAccountTransfer"),we=get("account-transfer-cancel-btn");we&&(we.onclick=async()=>{const m=te;
if(!(!m||m.stopped)){m.cancelRequested=!0,we.disabled=!0,K({progress:0,phase:"cancelling",message:"\u30AD\
\u30E3\u30F3\u30BB\u30EB\u3057\u3066\u3044\u307E\u3059"});try{await apiFetch(`/api/account/transfer/${m.
id}/cancel`,manualSpinnerRequestOptions({method:"POST"}))}catch{}m.controller&&m.controller.abort(),
K({progress:0,phase:"cancelled",message:"\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F"}),m.
type==="export"&&ce({available:!1}),_e(m),showToast("\u51E6\u7406\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F",
"info")}});const xe=get("account-export-btn");xe&&(xe.onclick=async()=>{if(te)return;const m={id:G(),
type:"export",stopped:!1};te=m,le(!0),ce({available:!1}),K({progress:0,phase:"queued",message:"\u30A8\u30AF\u30B9\u30DD\u30FC\
\u30C8\u3092\u53D7\u3051\u4ED8\u3051\u3066\u3044\u307E\u3059"});try{const f=await apiFetch("/api/acc\
ount/export",manualSpinnerRequestOptions({method:"POST",headers:{"Content-Type":"application/json"},
body:JSON.stringify({job_id:m.id}),keepalive:!0})),b=await f.json().catch(()=>({}));if(f.status===409&&
b.error==="export_in_progress"&&b.job_id)m.id=b.job_id;else if(!f.ok)throw new Error(b.error==="rate\
_limit"?"\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8\u56DE\u6570\u306E\u4E0A\u9650\u306B\u9054\u3057\u307E\u3057\u305F":
b.error||"\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8\u3092\u958B\u59CB\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F");
K({progress:0,phase:"queued",message:"\u30D0\u30C3\u30AF\u30B0\u30E9\u30A6\u30F3\u30C9\u3067\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8\u3057\u3066\u3044\u307E\u3059"});
const v=await ee(m);!m.cancelRequested&&v&&de(m,v,!0)}catch(f){const b=f&&f.message?f.message:"\u30A8\u30AF\u30B9\u30DD\u30FC\
\u30C8\u3092\u958B\u59CB\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F";K({progress:0,phase:"faile\
d",message:b}),showToast(b,"error",!0),_e(m)}});const Oe=get("account-export-download-btn");Oe&&Oe.addEventListener(
"click",async m=>{const f=Oe.getAttribute("href");if(!(!f||f==="#")){m.preventDefault();try{const b=await apiFetch(
"/api/account/export/latest",manualSpinnerRequestOptions({cache:"no-store"})),v=await b.json().catch(
()=>({}));b.ok&&v.available&&v.download_url?(Oe.href=v.download_url,window.location.assign(v.download_url)):
(ce(v),K(v),showToast("\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8ZIP\u3092\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9\u3067\u304D\u307E\u305B\u3093\u3002\u6700\u65B0\u306E\u72B6\u614B\u3092\u78BA\u8A8D\u3057\u3066\u304F\u3060\u3055\u3044\u3002",
"warning",!0),Y())}catch{window.location.assign(f)}}}),le(!1),Y();const Ce=get("import-files-grid"),
lt=get("import-files-info"),ge=get("import-files-summary"),ye=r(m=>{const f=Math.max(0,Number(m)||0);
return f>=1024*1024*1024?`${(f/(1024*1024*1024)).toFixed(2)} GB`:f>=1024*1024?`${(f/(1024*1024)).toFixed(
1)} MB`:f>=1024?`${Math.round(f/1024)} KB`:`${f} B`},"importFormatBytes");let pe=null;const ie=r(()=>{
if(!pe)return;const m=pe.files,f=pe.selection;let b=0;m.forEach(C=>{f.has(C.archive_path)&&(b+=Number(
C.size_bytes)||0)});const v=Number(pe.available_bytes)||0,_=b>v;ge&&(ge.textContent=`\u9078\u629E\u4E2D: ${ye(
b)} / \u5229\u7528\u53EF\u80FD: ${ye(v)}${_?" \uFF08\u5BB9\u91CF\u8D85\u904E\uFF09":""}`,ge.classList.
toggle("text-red-300",_)),lt&&(lt.textContent=`${m.length} files`)},"updateImportFileSelectionUi"),Ye=r(
()=>{if(!Ce||!pe)return;Ce.innerHTML="";const m=pe.files;if(!m.length){Ce.innerHTML='<div class="tex\
t-xs text-gray-500">\u30A4\u30F3\u30DD\u30FC\u30C8\u53EF\u80FD\u306A\u30D5\u30A1\u30A4\u30EB\u304C\u3042\u308A\u307E\u305B\u3093\u3002</div>',
ie();return}m.forEach(f=>{const b=document.createElement("label"),v=pe.selection.has(f.archive_path);
b.className=`relative bg-gray-800 border rounded flex items-center gap-2 p-2 cursor-pointer transiti\
on hover:border-blue-500 ${v?"border-blue-500":"border-gray-600"}`,b.innerHTML=`<input type="checkbo\
x" class="import-file-check accent-blue-500 w-4 h-4 shrink-0"${v?" checked":""}><div class="min-w-0 \
flex-1"><div class="text-xs text-gray-200 truncate" title="${escapeHtml(f.display_name)}">${escapeHtml(
f.display_name)}</div><div class="text-[10px] text-gray-500">${ye(f.size_bytes)}</div></div>`;const _=b.
querySelector(".import-file-check");_.addEventListener("change",()=>{_.checked?pe.selection.add(f.archive_path):
pe.selection.delete(f.archive_path),b.classList.toggle("border-blue-500",_.checked),b.classList.toggle(
"border-gray-600",!_.checked),ie()}),Ce.appendChild(b)}),ie()},"renderImportFileItems"),nt=r(m=>new Promise(
f=>{if(pe={files:m.files||[],selection:new Set((m.files||[]).map(b=>b.archive_path)),available_bytes:m.
available_bytes,resolve:f},Ye(),!get("import-files-modal")){f(null);return}showModal("import-files-m\
odal")}),"showImportFileSelection"),vt=r(m=>{if(hideModal("import-files-modal"),pe){const f=pe.resolve;
pe=null,f(m)}},"closeImportFileSelection"),Lt=get("import-files-close");Lt&&(Lt.onclick=()=>vt(null));
const He=get("import-files-cancel");He&&(He.onclick=()=>vt(null));const at=get("import-files-confirm");
at&&(at.onclick=()=>{if(!pe)return;const m=Array.from(pe.selection);vt(m.length?m.join(","):"__none_\
_")});const Ke=get("import-files-select-all");Ke&&(Ke.onclick=()=>{pe&&(pe.files.forEach(m=>pe.selection.
add(m.archive_path)),Ye())});const At=get("import-files-none");At&&(At.onclick=()=>{pe&&(pe.selection.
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
use_last_chat_settings:"\u76F4\u524D\u306E\u30C1\u30E3\u30C3\u30C8\u8A2D\u5B9A\u3092\u4F7F\u7528",voice_studio_ui:"\
\u97F3\u58F0\u30B9\u30BF\u30B8\u30AAUI",math_steps_enabled:"\u6570\u5B66\u30B9\u30C6\u30C3\u30D7\u89E3\u8AAC",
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
Et=r(m=>{if(m===!0)return"ON";if(m===!1)return"OFF";if(m==null||m==="")return"\u672A\u8A2D\u5B9A";const f=String(
m);return f.length>60?f.slice(0,60)+"\u2026":f},"formatAccountSettingValue");let qe=null;const ut=r(
m=>{if(qe){const f=qe;qe=null,hideModal("settings-confirmation-modal"),f(m)}},"resolveSettingsImport\
Confirmation"),Ve=r(m=>new Promise(f=>{if(!get("settings-confirmation-modal")){f(!0);return}qe=f;const v=Array.
isArray(m&&m.settings_changes)?m.settings_changes:[],_=get("settings-confirmation-list");_&&(v.length?
_.innerHTML=v.map(A=>{const $=Bt[A.field]||A.field,O=Et(A.current),W=Et(A.incoming);return`<div clas\
s="rounded border border-gray-700 bg-gray-800/60 p-2">
                                <div class="text-xs font-bold text-gray-100">${escapeHtml($)}</div>
                                <div class="text-[11px] text-gray-400 mt-1">\u73FE\u5728: ${escapeHtml(
O)}</div>
                                <div class="text-[11px] text-emerald-300">\u2192 ${escapeHtml(W)}</d\
iv>
                            </div>`}).join(""):_.innerHTML='<div class="text-xs text-gray-400">\u5909\u66F4\u3055\u308C\u308B\
\u8A2D\u5B9A\u306F\u3042\u308A\u307E\u305B\u3093\u3067\u3057\u305F\u3002</div>');const C=get("settin\
gs-confirmation-count");C&&(C.textContent=`${v.length}\u4EF6\u306E\u8A2D\u5B9A\u304C\u5909\u66F4\u3055\u308C\u307E\u3059`),
showModal("settings-confirmation-modal")}),"showSettingsImportConfirmation"),wt=get("settings-confir\
mation-modal");wt&&wt.addEventListener("click",m=>{m.target===wt&&ut(!1)});const it=get("settings-co\
nfirmation-close");it&&(it.onclick=()=>ut(!1));const pt=get("settings-confirmation-cancel");pt&&(pt.
onclick=()=>ut(!1));const Gt=get("settings-confirmation-confirm");Gt&&(Gt.onclick=()=>ut(!0));const Ft=get(
"account-import-btn"),$t=get("account-import-inplace"),zt=get("account-import-inplace-warning");if($t&&
zt){const m=r(()=>zt.classList.toggle("hidden",!$t.checked),"syncInplaceWarn");$t.addEventListener("\
change",m),m()}Ft&&(Ft.onclick=async()=>{const m=get("account-import-file"),f=m&&m.files?m.files[0]:
null,b=get("account-import-categories"),v=b?Array.from(b.querySelectorAll('input[type="checkbox"]:ch\
ecked')).map(fe=>fe.value):[],_=get("account-import-inplace"),C=!!(_&&_.checked),A=get("account-impo\
rt-settings-bypass"),$=!!(A&&A.checked);let O=!1;if(!f){showToast("\u30A4\u30F3\u30DD\u30FC\u30C8\u3059\u308BZIP\u30D5\u30A1\u30A4\u30EB\u3092\u9078\u629E\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}if(!v.length){showToast("\u30A4\u30F3\u30DD\u30FC\u30C8\u3059\u308B\u30C7\u30FC\u30BF\u30921\u3064\u4EE5\u4E0A\u9078\u629E\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}const W=b?Array.from(b.querySelectorAll('input[type="checkbox"]:checked')).map(fe=>(fe.
closest("label")&&fe.closest("label").textContent||fe.value).trim()):v;if(!confirm(`\u6B21\u306E\u30C7\u30FC\u30BF\u3092\u30A4\u30F3\u30DD\u30FC\u30C8\u3057\u307E\u3059\u3002\u65E2\
\u5B58\u30C7\u30FC\u30BF\u306F\u524A\u9664\u3055\u308C\u307E\u305B\u3093\u3002\u3059\u3067\u306B\u540C\u3058\u5185\u5BB9\u306E\u30C7\u30FC\u30BF\u304C\u3042\u308B\u5834\u5408\u306F\u30B9\u30AD\u30C3\u30D7\u3055\u308C\u307E\u3059\u3002

${W.join("\u3001")}${C?`
\u203B\u300C\u5143\u306E\u5834\u6240\u3078\u5FA9\u5143\u300D: \u3053\u306E\u30A2\u30AB\u30A6\u30F3\u30C8\u306E\u540C\u540D\u30D5\u30A1\u30A4\u30EB\u3092\u4E0A\u66F8\u304D\u3057\u307E\u3059`:
""}

\u7D9A\u884C\u3057\u307E\u3059\u304B\uFF1F`))return;const X={id:G(),type:"import",stopped:!1,controller:new AbortController};
te=X,le(!0),K({progress:0,phase:"uploading",message:"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u3092\u6E96\u5099\u3057\u3066\u3044\u307E\u3059"});
const se=get("account-import-result");let ue=Promise.resolve(null);try{const ne=Math.max(1,Math.ceil(
f.size/10485760)),he=await apiFetch("/api/account/import/upload/start",manualSpinnerRequestOptions({
method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({size:f.size}),signal:X.
controller.signal})),ae=await he.json().catch(()=>({}));if(!he.ok)throw new Error(ae.error||"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u3092\
\u958B\u59CB\u3067\u304D\u307E\u305B\u3093");X.uploadId=ae.upload_id;const Ee=ae.chunk_size||10485760;
let re=0,Te=0;const je=r(async()=>{for(;;){const Pe=Te++;if(Pe>=ne)return;const Me=f.slice(Pe*Ee,Math.
min(f.size,(Pe+1)*Ee)),Qe=new FormData;Qe.append("chunk",Me,f.name),Qe.append("index",String(Pe));const gt=await apiFetch(
`/api/account/import/upload/${encodeURIComponent(X.uploadId)}/chunk`,manualSpinnerRequestOptions({method:"\
POST",body:Qe,signal:X.controller.signal})),St=await gt.json().catch(()=>({}));if(!gt.ok)throw new Error(
St.error||"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u306B\u5931\u6557\u3057\u307E\u3057\u305F");re++,K({
progress:Math.min(35,Math.round(re/ne*35)),phase:"uploading",message:`ZIP\u3092\u4E26\u5217\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u3057\u3066\u3044\u307E\u3059\uFF08${re}\
/${ne}\uFF09`}),window.ConnectionMonitor&&window.ConnectionMonitor.reportActivity()}},"uploadWorker");
let me=!1;window.ConnectionMonitor&&(window.ConnectionMonitor.operationStarted(),me=!0);try{await Promise.
all([je(),je(),je()]);const Pe=await apiFetch(`/api/account/import/upload/${encodeURIComponent(X.uploadId)}\
/complete`,manualSpinnerRequestOptions({method:"POST",signal:X.controller.signal})),Me=await Pe.json().
catch(()=>({}));if(!Pe.ok)throw new Error(Me.error||"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u3092\u5B8C\u4E86\u3067\u304D\u307E\u305B\u3093");
K({progress:35,phase:"validating",message:"ZIP\u3092\u691C\u8A3C\u3057\u3066\u3044\u307E\u3059"})}finally{
me&&window.ConnectionMonitor&&window.ConnectionMonitor.operationEnded()}let ke="",Fe=!1,De=0;const _t=r(
async()=>{let Pe=!1;const Me=r(()=>{Pe||(Pe=!0,setTimeout(()=>{location.reload()},1100))},"scheduleR\
eload");try{const Qe=await apiFetch(CHAT_CONFIG.urls.handleSettingsQuery,{cache:"no-store"}),gt=await Qe.
json().catch(()=>null);if(!Qe.ok||!gt){Me();return}cacheUserSettings(gt);const St=get("settings-moda\
l");if(St&&St.classList.contains("modal-open"))try{kt(gt)}catch{}gt.theme_color&&applyThemeColor(gt.
theme_color,!0),Object.prototype.hasOwnProperty.call(gt,"minimal_prompt_mode")&&gt.minimal_prompt_mode?
setMinimalPromptMode(!0):Object.prototype.hasOwnProperty.call(gt,"compact_prompt_mode")&&setCompactPromptMode(
!!gt.compact_prompt_mode)}catch{}Me()},"refreshSettingsFormAfterImport"),ct=r(Pe=>{const Me=Pe&&Pe.message||
"\u30A4\u30F3\u30DD\u30FC\u30C8\u304C\u5B8C\u4E86\u3057\u307E\u3057\u305F";se&&(se.textContent=`\u5B8C\u4E86: ${Me}`,
se.classList.remove("hidden","text-red-300"),se.classList.add("text-emerald-300")),K({progress:100,phase:"\
completed",message:Me}),showToast("\u9078\u629E\u3057\u305F\u30A2\u30AB\u30A6\u30F3\u30C8\u30C7\u30FC\u30BF\u3092\u30A4\u30F3\u30DD\u30FC\u30C8\u3057\u307E\u3057\u305F",
"success"),v.includes("chats")&&loadThreads(),v.includes("skills")&&loadSkills(),v.includes("project\
s")&&typeof window.loadProjects=="function"&&window.loadProjects(),v.includes("files")&&loadStorageUsage(),
(v.includes("settings")||v.includes("api_credentials"))&&_t()},"finishImportSuccess"),It=r(async()=>{
try{const Me=await(await apiFetch(`/api/account/transfer/${X.id}`,manualSpinnerRequestOptions({cache:"\
no-store"}))).json().catch(()=>null);return Me&&Me.state?Me:null}catch{return null}},"fetchImportSta\
tus"),Xt=r(async()=>{const Pe=await It();if(!Pe)return{status:"unknown"};if(Pe.state==="completed")return ct(
Pe),{status:"done"};if(["failed","cancelled","expired"].includes(Pe.state))throw new Error(Pe.message||
"\u30A4\u30F3\u30DD\u30FC\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F");if(Pe.state==="needs_sel\
ection"&&Array.isArray(Pe.files)){const Me=await nt({files:Pe.files,available_bytes:Pe.available_bytes});
return Me===null?(K({progress:0,phase:"cancelled",message:"\u30D5\u30A1\u30A4\u30EB\u9078\u629E\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F"}),
X.uploadId&&apiFetch(`/api/account/import/upload/${encodeURIComponent(X.uploadId)}`,manualSpinnerRequestOptions(
{method:"DELETE"})).catch(()=>null),{status:"cancelled"}):(ke=Me,{status:"reselect"})}if(Pe.state===
"needs_settings_confirmation"&&Array.isArray(Pe.settings_changes))return await Ve({settings_changes:Pe.
settings_changes})?(O=!0,{status:"reselect"}):(K({progress:0,phase:"cancelled",message:"\u8A2D\u5B9A\u306E\u30A4\u30F3\u30DD\u30FC\u30C8\u3092\u30AD\u30E3\u30F3\
\u30BB\u30EB\u3057\u307E\u3057\u305F"}),X.uploadId&&apiFetch(`/api/account/import/upload/${encodeURIComponent(
X.uploadId)}`,manualSpinnerRequestOptions({method:"DELETE"})).catch(()=>null),{status:"cancelled"});
if(Pe.state==="running"){const Me=await Promise.race([ue.catch(()=>null),new Promise(Qe=>setTimeout(
()=>Qe(null),6e4))]);if(Me&&Me.state==="completed")return ct(Me),{status:"done"};throw Me&&["failed",
"cancelled","expired"].includes(Me.state)?new Error(Me.message||"\u30A4\u30F3\u30DD\u30FC\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F"):
new Error("\u30A4\u30F3\u30DD\u30FC\u30C8\u51E6\u7406\u304C\u30B5\u30FC\u30D0\u30FC\u5074\u3067\u7D99\u7D9A\u4E2D\u3067\u3059\u3002\u3057\u3070\u3089\u304F\u3057\u3066\u304B\u3089\u30DA\u30FC\u30B8\u3092\u518D\u8AAD\u307F\u8FBC\u307F\u3057\u3066\u78BA\u8A8D\u3057\u3066\u304F\u3060\u3055\u3044")}
return{status:"unknown"}},"settleUnreadableImport");for(;!Fe;){X.stopped=!0,await ue.catch(()=>null),
X.stopped=!1,ue=ee(X);let Pe;try{Pe=await apiFetch("/api/account/import",manualSpinnerRequestOptions(
{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({upload_id:X.uploadId,
categories:v.join(","),job_id:X.id,selected_files:ke,restore_inplace:C,confirm_settings:O||$}),signal:X.
controller.signal}))}catch(ze){if(X.cancelRequested||ze&&ze.name==="AbortError")throw ze;const Ze=await Xt();
if(Ze.status==="done"){Fe=!0;break}if(Ze.status==="cancelled")return;if(Ze.status==="reselect")continue;
if(De<2){De++;continue}throw new Error("\u30A4\u30F3\u30DD\u30FC\u30C8\u5FDC\u7B54\u3092\u53D6\u5F97\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\u3002\u901A\u4FE1\u74B0\u5883\u3092\u3054\u78BA\u8A8D\u306E\u3046\u3048\u3001\u3082\u3046\u4E00\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044")}
let Me=null;try{Me=await Pe.json()}catch{Me=null}if(Me===null){const ze=await Xt();if(ze.status==="d\
one"){Fe=!0;break}if(ze.status==="cancelled")return;if(ze.status==="reselect")continue;if(Pe.ok)throw new Error(
"\u30A4\u30F3\u30DD\u30FC\u30C8\u7D50\u679C\u3092\u78BA\u8A8D\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\u3002\u30DA\u30FC\u30B8\u3092\u518D\u8AAD\u307F\u8FBC\u307F\u3057\u3066\u78BA\u8A8D\u3057\u3066\u304F\u3060\u3055\u3044");
if(De<2){De++;continue}throw new Error("\u30A4\u30F3\u30DD\u30FC\u30C8\u5FDC\u7B54\u3092\u53D6\u5F97\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\u3002\u901A\u4FE1\u74B0\u5883\u3092\u3054\u78BA\u8A8D\u306E\u3046\u3048\u3001\u3082\u3046\u4E00\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044")}
if(!Pe.ok&&Me.error==="storage_limit_files"&&Me.files){const ze=await nt(Me);if(ze===null){K({progress:0,
phase:"cancelled",message:"\u30D5\u30A1\u30A4\u30EB\u9078\u629E\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F"}),
X.uploadId&&apiFetch(`/api/account/import/upload/${encodeURIComponent(X.uploadId)}`,manualSpinnerRequestOptions(
{method:"DELETE"})).catch(()=>null);return}ke=ze;continue}if(Me&&Me.status==="settings_confirmation"&&
Array.isArray(Me.settings_changes)){if(!await Ve(Me)){K({progress:0,phase:"cancelled",message:"\u8A2D\u5B9A\u306E\u30A4\u30F3\
\u30DD\u30FC\u30C8\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F"}),X.uploadId&&apiFetch(
`/api/account/import/upload/${encodeURIComponent(X.uploadId)}`,manualSpinnerRequestOptions({method:"\
DELETE"})).catch(()=>null);return}O=!0;continue}if(!Pe.ok)throw new Error(Me.error||"\u30A4\u30F3\u30DD\u30FC\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
const Qe=Me.imported||{},gt=[`\u8A2D\u5B9A ${Qe.settings||0}\u4EF6`,`API\u8A8D\u8A3C ${Qe.api_credentials||
0}\u4EF6`,`\u30C1\u30E3\u30C3\u30C8 ${Qe.chats||0}\u4EF6`,`Skill ${Qe.skills||0}\u4EF6`,`\u30D5\u30A1\u30A4\u30EB ${Qe.
files||0}\u4EF6`,`\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF ${Qe.feedback||0}\u4EF6`,`\u8A3A\u65AD\u30C7\u30FC\u30BF ${Qe.
diagnostics||0}\u4EF6`].join(" / "),St=Me.duplicates||{},Yt={chats:"\u30C1\u30E3\u30C3\u30C8",skills:"\
Skill",files:"\u30D5\u30A1\u30A4\u30EB",feedback:"\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF",diagnostics:"\
\u8A3A\u65AD\u30C7\u30FC\u30BF"},Ae=[];for(const ze of Object.keys(Yt)){const Ze=Number(St[ze])||0;Ze>
0&&Ae.push(`${Yt[ze]} ${Ze}\u4EF6`)}const Je=Ae.length?`\uFF08\u91CD\u8907\u3092\u30B9\u30AD\u30C3\u30D7: ${Ae.
join("\u3001")}\uFF09`:"";se&&(se.textContent=`\u5B8C\u4E86: ${gt}${Je}`,se.classList.remove("hidden",
"text-red-300"),se.classList.add("text-emerald-300")),K({progress:100,phase:"completed",message:"\u30A4\u30F3\u30DD\
\u30FC\u30C8\u304C\u5B8C\u4E86\u3057\u307E\u3057\u305F"}),showToast("\u9078\u629E\u3057\u305F\u30A2\u30AB\u30A6\u30F3\u30C8\u30C7\u30FC\u30BF\u3092\u30A4\u30F3\u30DD\u30FC\u30C8\u3057\u307E\u3057\u305F",
"success"),v.includes("chats")&&loadThreads(),v.includes("skills")&&loadSkills(),v.includes("project\
s")&&typeof window.loadProjects=="function"&&window.loadProjects(),v.includes("files")&&loadStorageUsage(),
(v.includes("settings")||v.includes("api_credentials"))&&_t(),Fe=!0}}catch(fe){if(X.uploadId&&apiFetch(
`/api/account/import/upload/${encodeURIComponent(X.uploadId)}`,manualSpinnerRequestOptions({method:"\
DELETE"})).catch(()=>null),X.cancelRequested||fe&&fe.name==="AbortError")return;const ne=fe&&fe.message?
fe.message:"",he=ne==="storage_limit_exceeded"?"\u30B9\u30C8\u30EC\u30FC\u30B8\u4E0A\u9650\u3092\u8D85\u3048\u308B\u305F\u3081\u30A4\u30F3\u30DD\u30FC\u30C8\u3067\u304D\u307E\u305B\u3093":
ne||"\u30A4\u30F3\u30DD\u30FC\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F";K({progress:0,phase:"\
failed",message:he}),se&&(se.textContent=he,se.classList.remove("hidden","text-emerald-300"),se.classList.
add("text-red-300")),showToast(he,"error",!0)}finally{X.stopped=!0,await ue.catch(()=>null),_e(X)}});
const Ot=get("account-dedupe-btn"),Nt=get("account-dedupe-result"),Dt=r((m,f=!1)=>{Nt&&(Nt.textContent=
m,Nt.classList.remove("hidden"),Nt.classList.toggle("text-red-300",!!f),Nt.classList.toggle("text-em\
erald-300",!f))},"showDedupeResult");Ot&&(Ot.onclick=async()=>{const m=r(async()=>{const f=await apiFetch(
"/api/account/dedupe/preview",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(
{})}),b=await f.json().catch(()=>null);if(!f.ok||!b)throw new Error(b&&b.error||"\u91CD\u8907\u30C7\u30FC\u30BF\u3092\u78BA\u8A8D\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F");
if(!b.has_duplicates){Dt("\u91CD\u8907\u30C7\u30FC\u30BF\u306F\u898B\u3064\u304B\u308A\u307E\u305B\u3093\u3067\u3057\u305F");
return}const v=[],_={chats:"\u30C1\u30E3\u30C3\u30C8",skills:"Skill",files:"\u30D5\u30A1\u30A4\u30EB",
feedback:"\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF",diagnostics:"\u8A3A\u65AD\u30C7\u30FC\u30BF"};
for(const X of["chats","skills","files","feedback","diagnostics"]){const se=Number(b.duplicates&&b.duplicates[X])||
0;se>0&&v.push(`${_[X]} ${se}\u4EF6`)}const C=Number(b.kept_referenced_files)>0?`
\u203B\u30C1\u30E3\u30C3\u30C8\u304B\u3089\u53C2\u7167\u3055\u308C\u3066\u3044\u308B\u305F\u3081\u3001\u30D5\u30A1\u30A4\u30EB ${b.
kept_referenced_files}\u4EF6\u306F\u524A\u9664\u305B\u305A\u6B8B\u3057\u307E\u3059\u3002`:"";if(!confirm(
`\u91CD\u8907\u30C7\u30FC\u30BF\u304C ${b.total}\u4EF6 \u898B\u3064\u304B\u308A\u307E\u3057\u305F\u3002

${v.join("\u3001")}${C}

\u540C\u3058\u5185\u5BB9\u306E\u30C7\u30FC\u30BF\u306F\u6700\u3082\u53E4\u30441\u4EF6\u3092\u6B8B\u3057\u3066\u524A\u9664\u3057\u307E\u3059\u3002\u7D9A\u884C\u3057\u307E\u3059\u304B\uFF1F`))
return;const A=await apiFetch("/api/account/dedupe/execute",{method:"POST",headers:{"Content-Type":"\
application/json"},body:JSON.stringify({})}),$=await A.json().catch(()=>null);if(!A.ok||!$)throw new Error(
$&&$.error||"\u91CD\u8907\u30C7\u30FC\u30BF\u306E\u4FEE\u5FA9\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
const O=[];for(const X of["chats","skills","files","feedback","diagnostics"]){const se=Number($.removed&&
$.removed[X])||0;se>0&&O.push(`${_[X]} ${se}\u4EF6`)}const W=Number($.kept_referenced_files)>0?`\uFF08\u53C2\u7167\u306E\
\u305F\u3081\u6B8B\u3057\u305F\u30D5\u30A1\u30A4\u30EB ${$.kept_referenced_files}\u4EF6\uFF09`:"";Dt(
`\u91CD\u8907\u30C7\u30FC\u30BF\u3092\u4FEE\u5FA9\u3057\u307E\u3057\u305F: ${O.join("\u3001")||"0\u4EF6"}${W}`),
loadThreads(),loadSkills(),loadStorageUsage()},"run");if(!Ot.disabled){Ot.disabled=!0,Dt("\u91CD\u8907\u30C7\u30FC\u30BF\u3092\u78BA\u8A8D\u3057\u3066\
\u3044\u307E\u3059...");try{await m()}catch(f){Dt(f&&f.message||"\u91CD\u8907\u30C7\u30FC\u30BF\u306E\u4FEE\u5FA9\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
!0)}finally{Ot.disabled=!1}}});const Vt=get("site-cache-usage-refresh");Vt&&(Vt.onclick=()=>loadSiteCacheUsage());
const Ht=get("clear-site-cache-btn");Ht&&(Ht.onclick=async()=>{confirm(`\u30B5\u30A4\u30C8\u30AD\u30E3\u30C3\u30B7\u30E5\u3092\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F
Cookie \u306F\u524A\u9664\u3055\u308C\u307E\u305B\u3093\u3002`)&&await clearSiteCacheAndReload(Ht)});
const Z=get("enc-scan-result"),ve=r(async(m=null)=>{Z&&(Z.textContent="\u30B9\u30AD\u30E3\u30F3\u4E2D...");
let f="/api/encryption_scan";m&&(f+=`?thread_id=${encodeURIComponent(m)}`);try{const b=await apiFetch(
f,{cache:"no-store"}),v=await b.json();if(!b.ok){Z&&(Z.textContent=v.error||"\u5931\u6557\u3057\u307E\u3057\u305F");
return}const _=v.total||0,C=v.encrypted||0,A=v.unencrypted||0;let $=`Total: ${_} / Encrypted: ${C} /\
 Plain: ${A}`;if(v.samples&&v.samples.length){const O=v.samples.slice(0,8).map(W=>{const X=W.timestamp?
new Date(W.timestamp).toLocaleString():"";return`#${W.id} (${W.role||""}) ${X}`}).join(" / ");$+=`<d\
iv class="text-[10px] text-gray-400 mt-1">\u4F8B: ${O}</div>`}Z&&(Z.innerHTML=$)}catch{Z&&(Z.textContent=
"\u5931\u6557\u3057\u307E\u3057\u305F")}},"runEncScan"),Re=get("enc-scan-all");Re&&(Re.onclick=()=>ve(
null));const Ue=get("enc-scan-thread");Ue&&(Ue.onclick=()=>currentThreadId?ve(currentThreadId):showToast(
"\u30B9\u30EC\u30C3\u30C9\u304C\u3042\u308A\u307E\u305B\u3093","error",!0));const tt=get("admin-enc-\
list");let mt=null,ft=!1;const ot=r(m=>!m||!m.length?null:m.some(f=>!!f.is_encrypted),"computeThread\
EncryptedFromMessages"),Le=r(()=>{mt=ot(allMessages)},"refreshCurrentThreadEncStateFromMessages"),$e=r(
async(m,f,{confirmPrompt:b=!0,reloadCurrent:v=!0}={})=>{if(!m)return showToast("\u30C1\u30E3\u30C3\u30C8\u304C\u3042\u308A\u307E\u305B\u3093",
"error",!0),!1;const _=f?"\u518D\u6697\u53F7\u5316":"\u5FA9\u53F7\u5316";if(b&&!confirm(`\u3053\u306E\u30C1\u30E3\u30C3\u30C8\u3092${_}\
\u3057\u307E\u3059\u304B\uFF1F`))return!1;ft=!0;try{const C=await apiFetch(`/api/admin/threads/${encodeURIComponent(
m)}/encryption`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({enable:f})}),
A=await C.json().catch(()=>({}));return C.ok?(showToast(`${_}\u3057\u307E\u3057\u305F\uFF08${A.changed||
0}\u4EF6\u3092\u5909\u63DB\uFF09`,"success"),mt=!!f,v&&currentThreadId&&String(currentThreadId)===String(
m)&&await loadMessages(currentThreadId,{preserveDraft:!0,silent:!0,skipHistory:!0}),tt&&await st(),!0):
(showToast(A.error||`${_}\u306B\u5931\u6557\u3057\u307E\u3057\u305F`,"error",!0),!1)}catch{return showToast(
`${_}\u306B\u5931\u6557\u3057\u307E\u3057\u305F`,"error",!0),!1}finally{ft=!1}},"setAdminThreadEncry\
ption"),We=r(m=>{if(!tt)return;const f=m.threads||[];if(!f.length){tt.innerHTML='<div class="text-[1\
1px] text-gray-400">\u30C1\u30E3\u30C3\u30C8\u304C\u3042\u308A\u307E\u305B\u3093\u3002</div>';return}
tt.innerHTML=f.map(b=>{const v=b.encrypted_count>0?"enc":"plain",_=v==="enc"?"\u5FA9\u53F7\u5316":"\u518D\
\u6697\u53F7\u5316",C=v==="enc"?"bg-amber-600 hover:bg-amber-500":"bg-cyan-700 hover:bg-cyan-600",A=b.
updated_at?new Date(b.updated_at).toLocaleString():"",$=escapeHtml(String(b.thread_id)),O=currentThreadId&&
String(currentThreadId)===String(b.thread_id);return`<div class="flex items-center gap-2 bg-gray-800\
/60 border border-gray-700 rounded p-2">
                        <div class="flex-1 min-w-0">
                            <div class="font-bold text-gray-200 truncate" title="${escapeHtml(b.title||
"")}">${escapeHtml(b.title||"(\u7121\u984C)")}${O?' <span class="text-[10px] text-cyan-300 font-norm\
al">\uFF08\u8868\u793A\u4E2D\uFF09</span>':""}</div>
                            <div class="text-[10px] text-gray-500">${A} / \u30E1\u30C3\u30BB\u30FC\u30B8: ${b.
message_count} / \u6697\u53F7\u5316: ${b.encrypted_count}</div>
                        </div>
                        <button type="button" class="admin-enc-open bg-gray-700 hover:bg-gray-600 te\
xt-white px-2 py-1 rounded shrink-0" data-id="${$}" title="\u3053\u306E\u30C1\u30E3\u30C3\u30C8\u3092\u958B\u304F"><i class="fas fa-external-link\
-alt mr-1"></i>\u958B\u304F</button>
                        <button type="button" class="admin-enc-toggle ${C} text-white px-2 py-1 roun\
ded shrink-0" data-id="${$}" data-enable="${v==="enc"?"0":"1"}" data-progress-expected-slow="true">${_}\
</button>
                    </div>`}).join("")},"renderAdminEncThreads"),st=r(async()=>{if(tt){tt.innerHTML=
'<div class="text-[11px] text-gray-400"><i class="fas fa-spinner fa-spin mr-1"></i>\u8AAD\u307F\u8FBC\u307F\u4E2D...</div>';
try{const m=await apiFetch("/api/admin/threads",{cache:"no-store"}),f=await m.json().catch(()=>({}));
if(!m.ok){tt.innerHTML=`<div class="text-[11px] text-red-400">${escapeHtml(f.error||"\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F")}\
</div>`;return}if(We(f),currentThreadId&&Array.isArray(f.threads)){const b=f.threads.find(v=>String(
v.thread_id)===String(currentThreadId));b&&(mt=!!b.encrypted)}}catch{tt.innerHTML='<div class="text-\
[11px] text-red-400">\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F</div>'}}},"l\
oadAdminEncThreads");get("admin-enc-load")&&(get("admin-enc-load").onclick=()=>st()),window.__loadAdminEncThreads=
st,window.__refreshAdminThreadEncState=Le,window.__setAdminThreadEncryption=$e;const Ct=get("encrypt\
ion-status-admin-toggle");Ct&&Ct.addEventListener("click",m=>{m.preventDefault(),typeof toggleThreadEncryptionFromModal==
"function"&&toggleThreadEncryptionFromModal()}),tt&&(tt.onclick=async m=>{const f=m.target.closest("\
.admin-enc-open");if(f){m.preventDefault();const $=f.getAttribute("data-id");if(!$)return;typeof Tt==
"function"?Tt():typeof hideModal=="function"&&hideModal("settings-modal");try{await loadMessages($)}catch{
showToast("\u30C1\u30E3\u30C3\u30C8\u3092\u958B\u3051\u307E\u305B\u3093\u3067\u3057\u305F","error",!0)}
return}const b=m.target.closest(".admin-enc-toggle");if(!b||ft)return;const v=b.getAttribute("data-i\
d"),_=b.getAttribute("data-enable")==="1";if(!confirm(`\u3053\u306E\u30C1\u30E3\u30C3\u30C8\u3092${_?
"\u518D\u6697\u53F7\u5316":"\u5FA9\u53F7\u5316"}\u3057\u307E\u3059\u304B\uFF1F`))return;b.disabled=!0;
const A=b.textContent;b.textContent="\u51E6\u7406\u4E2D...";try{await $e(v,_,{confirmPrompt:!1,reloadCurrent:!0})}finally{
b.disabled=!1,b.textContent=A,await st()}}),get("file-input").onchange=m=>{const f=Array.from(m.target.
files||[]);m.target.value="",f.length&&handleFiles(f)},get("photo-input")&&(get("photo-input").onchange=
m=>{const f=Array.from(m.target.files||[]);m.target.value="",f.length&&handleFiles(f)});const Pt=r(m=>{
const f=get("ban-appeal-list");if(f){if(!m||!m.length){f.innerHTML='<div class="text-[11px] text-gra\
y-500">\u73FE\u5728\u3001\u7533\u3057\u7ACB\u3066\u306F\u3042\u308A\u307E\u305B\u3093\u3002</div>';return}
f.innerHTML=m.map(b=>{const v=b.status||"new",_=b.admin_read_at?'<span class="text-[10px] text-gray-\
500 ml-2">\u65E2\u8AAD</span>':'<span class="text-[10px] text-yellow-300 ml-2">\u672A\u8AAD</span>',
C=b.created_at?new Date(b.created_at).toLocaleString():"",A=b.replied_at?new Date(b.replied_at).toLocaleString():
"",$=b.admin_reply||"";return`
                        <div class="border border-gray-700/70 rounded p-2 bg-gray-900/60" data-appea\
l-id="${b.id}">
                            <div class="flex items-center justify-between">
                                <div class="text-xs text-blue-200 font-bold">${escapeHtml(b.username||
"")}${_}</div>
                                <div class="text-[10px] text-gray-500">${escapeHtml(C)}</div>
                            </div>
                            <div class="text-[11px] text-gray-400 mt-1">Status: ${escapeHtml(v)}</di\
v>
                            <div class="text-xs text-gray-200 mt-2 whitespace-pre-wrap">${escapeHtml(
b.message||"")}</div>
                            <div class="text-[10px] text-gray-500 mt-2">BAN\u7406\u7531: ${escapeHtml(
b.ban_reason||"N/A")}</div>
                            ${b.evidence?`<details class="mt-2"><summary class="text-[10px] text-cya\
n-300 cursor-pointer">\u4E0D\u5BE9\u306A\u5C65\u6B74\uFF08\u8A18\u9332\uFF09\u3092\u8868\u793A</summary><pre class="mt-1 text-[10px] text-gray-300 whitespace-pr\
e-wrap bg-gray-950/70 border border-gray-700 rounded p-2 max-h-60 overflow-auto">${escapeHtml(b.evidence)}\
</pre></details>`:""}
                            <div class="mt-3">
                                <label class="text-[10px] text-gray-400">\u7BA1\u7406\u8005\u8FD4\u4FE1</label>
                                <textarea class="ban-appeal-reply w-full mt-1 bg-gray-800 border bor\
der-gray-700 rounded px-2 py-1 text-[11px] text-gray-100" rows="3" placeholder="\u8FD4\u4FE1\u5185\u5BB9">${escapeHtml(
$)}</textarea>
                                ${$?`<div class="text-[10px] text-gray-500 mt-1">\u8FD4\u4FE1\u65E5\u6642: ${escapeHtml(
A)}</div>`:""}
                            </div>
                            <div class="mt-2 flex flex-wrap gap-2">
                                <button class="ban-appeal-mark text-[10px] px-2 py-1 bg-gray-700 hov\
er:bg-gray-600 rounded" data-id="${b.id}">\u65E2\u8AAD</button>
                                <button class="ban-appeal-status text-[10px] px-2 py-1 bg-blue-700 h\
over:bg-blue-600 rounded" data-id="${b.id}" data-status="in_review">\u5BFE\u5FDC\u4E2D</button>
                                <button class="ban-appeal-status text-[10px] px-2 py-1 bg-green-700 \
hover:bg-green-600 rounded" data-id="${b.id}" data-status="resolved">\u5B8C\u4E86</button>
                                <button class="ban-appeal-status text-[10px] px-2 py-1 bg-red-700 ho\
ver:bg-red-600 rounded" data-id="${b.id}" data-status="rejected">\u5374\u4E0B</button>
                                <button class="ban-appeal-reply-send text-[10px] px-2 py-1 bg-sky-70\
0 hover:bg-sky-600 rounded" data-id="${b.id}">\u8FD4\u4FE1\u9001\u4FE1</button>
                                <button class="ban-appeal-block text-[10px] px-2 py-1 bg-rose-700 ho\
ver:bg-rose-600 rounded" data-id="${b.id}">\u7533\u3057\u7ACB\u3066\u30D6\u30ED\u30C3\u30AF</button>
                            </div>
                        </div>
                    `}).join("")}},"renderBanAppeals"),Rt=r(async(m=!1)=>{if(!isAdminUser)return;const f=get(
"ban-appeal-count");if(f)try{const b=await apiFetch("/api/ban/appeals/summary",{cache:"no-store"});if(!b.
ok)return;const _=(await b.json()).unread_count||0;f.textContent=String(_),m&&_>0&&showToast(`BAN\u7570\u8B70\u7533\
\u3057\u7ACB\u3066\u304C${_}\u4EF6\u3042\u308A\u307E\u3059\u3002`,"success")}catch{}},"refreshBanApp\
ealSummary"),xt=r(async()=>{if(!isAdminUser)return;const m=get("ban-appeal-list");if(m){m.innerHTML=
'<div class="text-[11px] text-gray-500">\u8AAD\u307F\u8FBC\u307F\u4E2D...</div>';try{const f=await apiFetch(
"/api/ban/appeals?limit=80",{cache:"no-store"});if(!f.ok)return;const b=await f.json();Pt(b.items||[]),
await Rt(!1)}catch{}}},"loadBanAppeals"),Ge=r(async(m=null)=>{if(!isAdminUser)return;const f=m?{ids:m}:
{all:!0};try{(await apiFetch("/api/ban/appeals/mark_read",{method:"POST",headers:{"Content-Type":"ap\
plication/json"},body:JSON.stringify(f)})).ok&&await xt()}catch{}},"markBanAppealsRead"),Xe=r(async m=>{
if(isAdminUser)try{(await apiFetch("/api/ban/appeals/update",{method:"POST",headers:{"Content-Type":"\
application/json"},body:JSON.stringify(m)})).ok&&await xt()}catch{}},"updateBanAppealStatus"),Qt=r(()=>{
const m=get("tab-general");if(!m||get("temp-chat-settings-card"))return;const f=document.createElement(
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
                `,m.appendChild(f)},"ensureTemporaryChatSettingsCard"),qt=r(()=>{const m=get("set-st\
t-model");if(!m||get("set-llm-transcribe-prompt"))return;const f=m.closest(".space-y-2");if(!f)return;
const b=document.createElement("div");b.className="pt-2 border-t border-gray-700/60",b.innerHTML=`
                    <label class="text-xs text-gray-500 block">LLM\u6587\u5B57\u8D77\u3053\u3057\u30D7\u30ED\u30F3\u30D7\u30C8\uFF08LLM\u65B9\u5F0F\uFF09</label>
                    <textarea id="set-llm-transcribe-prompt" class="w-full h-24 bg-gray-800 border b\
order-gray-600 rounded px-2 py-2 text-xs text-white mt-1" placeholder=""></textarea>
                    <div class="flex items-center gap-2 mt-2">
                        <button type="button" id="reset-llm-transcribe-prompt" class="bg-gray-700 ho\
ver:bg-gray-600 text-white px-2 py-1 rounded text-[10px] font-bold btn-hover">\u65E2\u5B9A\u306B\u623B\u3059</button>
                        <div class="text-[10px] text-gray-500">LLM\u65B9\u5F0F\u306E\u30DE\u30A4\u30AF\u6587\u5B57\u8D77\u3053\u3057\u6642\u306E\u307F\u4F7F\u7528\u3002\u7A7A\u6B04\u3067\u4FDD\u5B58\u3059\u308B\u3068\u65E2\u5B9A\u6587\u9762\u3092\u4F7F\u3044\u307E\u3059\
\uFF08\u7121\u97F3\u6642\u306E\u5B89\u5168\u30AC\u30FC\u30C9\u306F\u5225\u9014\u81EA\u52D5\u4ED8\u4E0E\uFF09\u3002</div>
                    </div>
                `,f.appendChild(b);const v=get("reset-llm-transcribe-prompt");v&&(v.onclick=()=>{const _=get(
"set-llm-transcribe-prompt");_&&(_.value=""),showToast("LLM\u6587\u5B57\u8D77\u3053\u3057\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u65E2\u5B9A\u5024\u306B\u623B\u3057\u307E\u3057\u305F\uFF08\u4FDD\u5B58\u3057\u3066\u304F\u3060\u3055\u3044\uFF09",
"success")})},"ensureLlmTranscribePromptSettingsUi"),Zt=[{key:"python",label:"Python \u5B9F\u884C\u6848\u5185"},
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
window.buildAutoSystemPromptRows=(m,f=!1)=>{const b=f?"w-full h-14 bg-gray-950 border border-gray-70\
0 rounded p-2 text-[11px] text-gray-200":"w-full h-20 bg-gray-950 border border-gray-700 rounded p-2\
 text-xs text-gray-200";return Zt.map(v=>{const _=v.barLocked===!0,C=v.barLabel||"MCP",A=_?`<div cla\
ss="text-[10px] text-cyan-300/70 mt-1">\u3053\u306E\u9805\u76EE\u306E\u30AA\u30F3\u30FB\u30AA\u30D5\u306F\u30D7\u30ED\u30F3\u30D7\u30C8\u30D0\u30FC\u306E${C}\
\u30B9\u30A4\u30C3\u30C1\u306B\u9023\u52D5\u3057\u307E\u3059\uFF08\u30AA\u30D5\u6642\u306F\u6848\u5185\u6587\u306E\u6CE8\u5165\u3068\u30C4\u30FC\u30EB\u4ED8\u4E0E\u81EA\u4F53\u304C\u7121\u52B9\uFF09\u3002\u6587\u9762\u306F\u7DE8\u96C6\u3067\u304D\u307E\u3059\u3002</div>`:
"",$=_?`<input type="checkbox" id="${m}-auto-sys-${v.key}-enabled" class="accent-yellow-500 w-3 h-3"\
 disabled>`:`<input type="checkbox" id="${m}-auto-sys-${v.key}-enabled" class="accent-yellow-500 w-3\
 h-3">`;return`
                    <div class="rounded border border-gray-700 p-2 bg-gray-950/40">
                        <div class="flex items-center justify-between mb-1">
                            <div class="text-[11px] text-gray-300">${v.label}</div>
                            <label class="flex items-center gap-1 text-[10px] text-gray-500" ${_?`ti\
tle="\u30D7\u30ED\u30F3\u30D7\u30C8\u30D0\u30FC\u306E${C}\u30B9\u30A4\u30C3\u30C1\u306B\u9023\u52D5\u3057\u307E\u3059"`:
""}>
                                ${$}
                                <span>\u9069\u7528</span>
                            </label>
                        </div>
                        <textarea id="${m}-auto-sys-${v.key}-text" class="${b}" placeholder="\u81EA\u52D5\u6CE8\u5165\u6587\u8A00"\
></textarea>
                        ${v.hint?`<div class="text-[10px] text-gray-500 mt-1">${v.hint}</div>`:""}
                        ${A}
                    </div>
                `}).join("")},window.applyAutoSystemPromptConfigToForm=(m,f={})=>{Zt.forEach(b=>{const v=f&&
typeof f=="object"?f[b.key]||{}:{},_=get(`${m}-auto-sys-${b.key}-enabled`),C=get(`${m}-auto-sys-${b.
key}-text`);_&&(b.barLocked===!0?_.disabled=!0:_.checked=v.enabled!==!1),C&&(C.value=v.text||"",C.placeholder=
v.default_text||"\u81EA\u52D5\u6CE8\u5165\u6587\u8A00")}),typeof syncMcpAutoSysRows=="function"&&syncMcpAutoSysRows()};
const Wt=r((m,f=null)=>{if(f){const b=get(f);b&&(b.checked=!0)}Zt.forEach(b=>{const v=get(`${m}-auto\
-sys-${b.key}-enabled`),_=get(`${m}-auto-sys-${b.key}-text`);if(v&&(b.barLocked!==!0?v.checked=!0:v.
disabled=!0),_){const C=_.placeholder||"";_.value=C}}),typeof syncMcpAutoSysRows=="function"&&syncMcpAutoSysRows()},
"resetAutoSystemPromptConfigToCodeDefaults"),Se=r(m=>{const f={};return Zt.forEach(b=>{const v=get(`${m}\
-auto-sys-${b.key}-enabled`),_=get(`${m}-auto-sys-${b.key}-text`);f[b.key]={enabled:b.barLocked===!0?
!0:v?v.checked:!0,text:_?_.value:""}}),f},"collectAutoSystemPromptConfigFromForm");window.collectAutoSystemPromptConfigFromForm=
Se,window.ensureAutoSystemPromptSettingsCard=()=>{const m=get("set-global-sys-prompt-enabled"),f=m?m.
closest(".space-y-4"):null;if(!f||get("auto-sys-prompt-settings"))return;const b=document.createElement(
"div");b.id="auto-sys-prompt-settings",b.className="border-t border-gray-700 pt-3",b.innerHTML=`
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
                `,f.appendChild(b)},window.ensureThreadAutoSystemPromptCard=()=>{const m=get("thread\
-global-sys-prompt"),f=m?m.closest(".space-y-3"):null;if(!f||get("thread-auto-sys-prompt-settings"))
return;const b=document.createElement("div");b.id="thread-auto-sys-prompt-settings",b.className="bor\
der-t border-gray-700 pt-3",b.innerHTML=`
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
                `,f.appendChild(b)},Qt(),qt(),B();const Be=r(()=>{const m=get("set-default-model");if(!m)
return;const f=m.value;m.innerHTML="",MODELS.forEach(v=>{const _=document.createElement("optgroup");
_.label=v.category,(v.items||[]).forEach(C=>{const A=document.createElement("option");A.value=C.id,A.
textContent=C.name,_.appendChild(A)}),m.appendChild(_)});const b=userSettingsSnapshot&&userSettingsSnapshot.
default_model||f||"gemini-3.6-flash";b&&Array.from(m.options).some(v=>v.value===b)&&(m.value=b),syncSettingsModelPickerLabels()},
"populateDefaultModelOptions"),bt=r(()=>{const m=get("set-default-vision-model");if(!m)return;const f=m.
value;m.innerHTML="",MODELS.forEach(v=>{const _=(v.items||[]).filter(A=>{const $=(A.id||"").toLowerCase();
return $.startsWith("gemini-")||$.startsWith("gpt-4o")||$.startsWith("claude-")||$.startsWith("grok-\
3")||["glm-5.3-flash","glm-5.3-flashx","glm-4.6v","glm-4.6v-flashx","glm-4.6v-flash","glm-4.5v"].includes(
$)});if(_.length===0)return;const C=document.createElement("optgroup");C.label=v.category,_.forEach(
A=>{const $=document.createElement("option");$.value=A.id,$.textContent=A.name+" \u2605",C.appendChild(
$)}),m.appendChild(C)});const b=userSettingsSnapshot&&userSettingsSnapshot.default_vision_model||f||
"gemini-3-flash-preview";b&&Array.from(m.options).some(v=>v.value===b)&&(m.value=b),syncSettingsModelPickerLabels()},
"populateDefaultVisionModelOptions"),kt=r(m=>{if(!m)return;cacheUserSettings(m);const f=get("app-glo\
bal-sys-prompt-preview");f&&(f.value=m.global_system_prompt_effective||"");const b=get("app-global-s\
ys-prompt-preview-status");b&&(m.global_system_prompt_enabled===!1?b.textContent="\u73FE\u5728\u306F\u7121\u52B9\u5316\u3055\u308C\u3066\u3044\u307E\u3059\u3002":
m.global_system_prompt_uses_time_fallback?b.textContent="\u7BA1\u7406\u8005\u8A2D\u5B9A\u304C\u7A7A\u6B04\u306E\u305F\u3081\u3001\u6642\u523B\u306E\u65E2\u5B9A\u30D7\u30ED\u30F3\u30D7\u30C8\u304C\u9069\u7528\u3055\u308C\u3066\u3044\u307E\u3059\u3002":
b.textContent="\u7BA1\u7406\u8005\u304C\u8A2D\u5B9A\u3057\u305F\u5168\u4F53\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\u304C\u9069\u7528\u3055\u308C\u3066\u3044\u307E\u3059\u3002"),
get("sys-prompt-text")&&(get("sys-prompt-text").value=m.system_prompt||""),get("set-global-sys-promp\
t-enabled")&&(get("set-global-sys-prompt-enabled").checked=m.system_prompt_enabled!==!1),window.ensureAutoSystemPromptSettingsCard(),
get("set-apply-global-sys-prompt")&&(get("set-apply-global-sys-prompt").checked=m.apply_global_system_prompt!==
!1),get("set-apply-auto-sys-prompt-notices")&&(get("set-apply-auto-sys-prompt-notices").checked=m.apply_auto_system_prompt_notices!==
!1),window.applyAutoSystemPromptConfigToForm("set",m.auto_system_prompt_notices_config||{}),get("set\
-latency-metrics")&&(get("set-latency-metrics").checked=m.enable_latency_metrics===!0),get("set-clie\
nt-debug-log")&&syncClientDebugLogToggle(m.enable_client_debug_log===!0,"settings modal sync"),get("\
set-header-feedback-button")&&(get("set-header-feedback-button").checked=m.show_header_feedback_button===
!0),syncHeaderFeedbackButtonVisibility(m.show_header_feedback_button===!0),get("set-openai")&&(get("\
set-openai").value=m.openai_key||""),get("set-gemini")&&(get("set-gemini").value=m.gemini_key||""),get(
"set-gemini-free")&&(get("set-gemini-free").value=m.gemini_free_key||""),get("set-deepseek")&&(get("\
set-deepseek").value=m.deepseek_key||""),get("set-zai")&&(get("set-zai").value=m.zai_key||""),get("s\
et-kimi")&&(get("set-kimi").value=m.kimi_key||""),get("set-mistral")&&(get("set-mistral").value=m.mistral_key||
""),get("set-ideogram")&&(get("set-ideogram").value=m.ideogram_key||""),get("set-anthropic")&&(get("\
set-anthropic").value=m.anthropic_key||""),get("set-gemini-backend")&&(get("set-gemini-backend").value=
normalizeGeminiBackend(m.gemini_backend||"gemini_api")),get("set-gemini-vertex-project")&&(get("set-\
gemini-vertex-project").value=m.gemini_vertex_project||""),get("set-gemini-vertex-location")&&(get("\
set-gemini-vertex-location").value=m.gemini_vertex_location||"global"),ensureGeminiVertexCredentialsField(),
get("set-gemini-vertex-credentials-json")&&(get("set-gemini-vertex-credentials-json").value=m.gemini_vertex_credentials_json||
""),syncGeminiBackendUi(),typeof window.toggleOptions=="function"&&window.toggleOptions(),get("set-a\
dmin-api-key-mode")&&(get("set-admin-api-key-mode").value=normalizeAdminApiKeyMode(m.admin_api_key_mode||
"env_fallback")),syncAdminApiKeyModeUi(),get("set-xai")&&(get("set-xai").value=m.xai_key||""),get("s\
et-google-key")&&(get("set-google-key").value=m.google_key||""),get("set-google-project")&&(get("set\
-google-project").value=m.google_project||""),modelApiKeyMap=normalizeModelApiKeyMap(m.model_api_keys||
{}),syncModelApiKeyModelOptions(),renderModelApiKeyList(),setModelApiKeyPanelOpen(!1),get("set-mic-t\
ranscribe-mode")&&(get("set-mic-transcribe-mode").value=m.mic_transcribe_mode||"stt_api"),get("set-s\
tt-model")&&(get("set-stt-model").value=m.stt_model||"gpt-4o-mini-transcribe"),get("set-llm-transcri\
be-prompt")&&(get("set-llm-transcribe-prompt").value=m.llm_transcribe_prompt||"",get("set-llm-transc\
ribe-prompt").placeholder=m.llm_transcribe_prompt_default||""),syncRichPastePromptPreferencesUi(m),updateGoogleLinkUI(
m),updateMinashinLinkUI(m),get("set-enter-to-send")&&(get("set-enter-to-send").checked=!!m.enter_to_send),
typeof window.applyMathStepsSettings=="function"&&window.applyMathStepsSettings(m),get("set-math-ste\
ps-enabled")&&(get("set-math-steps-enabled").checked=m.math_steps_enabled===!0),get("set-default-mat\
h-steps")&&(get("set-default-math-steps").checked=m.default_math_steps===!0),writePromptBarModeToForm(
!!m.compact_prompt_mode,!!m.minimal_prompt_mode),get("set-use-sw-cache")&&(get("set-use-sw-cache").checked=
!!m.use_sw_cache),get("set-clear-cache-on-version-update")&&(get("set-clear-cache-on-version-update").
checked=!!m.clear_cache_on_version_update),get("set-liquid-glass")&&(get("set-liquid-glass").checked=
!!m.liquid_glass_enabled),get("set-light-mode")&&(get("set-light-mode").checked=!!m.light_mode_enabled),
get("set-auto-search-links")&&(get("set-auto-search-links").checked=m.auto_search_on_links!==!1),get(
"set-use-last-settings")&&(get("set-use-last-settings").checked=!!m.use_last_chat_settings),get("set\
-default-model")&&(get("set-default-model").value=m.default_model||"gemini-3.6-flash"),get("set-defa\
ult-vision-model")&&(get("set-default-vision-model").value=m.default_vision_model||"gemini-3-flash-p\
review"),syncSettingsModelPickerLabels(),applyTemporaryChatTimeoutSeconds(m.temp_chat_timeout_seconds),
get("set-default-search")&&(get("set-default-search").checked=!!m.default_enable_search),get("set-de\
fault-gemini-free-tier")&&(get("set-default-gemini-free-tier").checked=!!m.default_gemini_free_tier),
get("set-default-gemini-flex")&&(get("set-default-gemini-flex").checked=!!m.default_gemini_flex),get(
"set-default-url-context")&&(get("set-default-url-context").checked=!!m.default_enable_url_context),
get("set-default-maps")&&(get("set-default-maps").checked=!!m.default_enable_maps),get("set-default-\
python")&&(get("set-default-python").checked=!!m.default_enable_python),get("set-default-file-creati\
on")&&(get("set-default-file-creation").checked=!!m.default_enable_file_creation),get("set-default-t\
hinking")&&(get("set-default-thinking").checked=!!m.default_enable_thinking),get("set-default-sys-pr\
ompt")&&(get("set-default-sys-prompt").checked=!!m.default_enable_system_prompt),get("set-default-mc\
p")&&(get("set-default-mcp").checked=m.default_enable_mcp!==!1),get("set-default-thinking-level")&&(get(
"set-default-thinking-level").value=m.default_thinking_level||"high"),get("set-default-thinking-budg\
et")&&(get("set-default-thinking-budget").value=m.default_thinking_budget||4096),get("set-default-re\
asoning-effort")&&(get("set-default-reasoning-effort").value=m.default_reasoning_effort||"medium"),get(
"set-default-safety")&&(get("set-default-safety").value=m.default_safety_setting||"default"),get("se\
t-e2ee").checked=m.enable_e2ee,get("set-bot-detect")&&(get("set-bot-detect").checked=m.bot_detection_enabled!==
!1),get("set-bot-detect-global")&&(get("set-bot-detect-global").checked=m.bot_detection_global_enabled!==
!1);const v=get("bot-status");v&&(m.is_bot_banned?(v.textContent=`BAN\u4E2D: ${m.bot_ban_reason||"Bo\
t detection"}`,v.classList.remove("hidden"),v.classList.add("text-red-400")):v.classList.add("hidden")),
m&&m.theme_color?(applyThemeColor(m.theme_color,!0),syncThemeInputs(m.theme_color)):syncThemeInputs(
localStorage.getItem(THEME_STORAGE_KEY)||INITIAL_THEME_COLOR||THEME_DEFAULT),snapshotSidebarHistory(
"settings-theme-synced"),syncGeminiLocalPyDialogSetting(),syncCompressionSettingsUi(),get("set-usern\
ame")&&(get("set-username").value=m.username);const _=get("2fa-badge"),C=get("disable-2fa-btn");m.is_2fa_enabled?
(_.innerText="ENABLED",_.classList.replace("bg-gray-700","bg-green-600"),_.classList.replace("text-g\
ray-400","text-white"),C.classList.remove("hidden")):(_.innerText="DISABLED",_.classList.replace("bg\
-green-600","bg-gray-700"),_.classList.replace("text-white","text-gray-400"),C.classList.add("hidden")),
get("set-skip-2fa-google")&&(get("set-skip-2fa-google").checked=!!m.skip_2fa_on_google_login),get("s\
et-default-2fa-method")&&(get("set-default-2fa-method").value=m.default_2fa_method||"totp");const A=get(
"set-passkey-only-login"),$=get("passkey-only-note"),O=Array.isArray(m.passkey_credentials)?m.passkey_credentials:
[];if(R(O),A){A.checked=!!m.passkey_only_login;const fe=O.length>0||!!m.has_webauthn;A.disabled=!fe,
fe||(A.checked=!1),$&&(fe?$.classList.add("hidden"):$.classList.remove("hidden"))}const W=get("mig-s\
tatus-box"),X=get("mig-progress-text"),se=get("mig-progress-bar");if((m.migration_status||"idle")===
"processing"){W.classList.remove("hidden");const fe=(m.migration_progress||"").split("/");if(fe.length===
2){const ne=parseInt(fe[0]||"0",10),he=parseInt(fe[1]||"0",10);X&&(X.innerText=`${ne} / ${he}`),se&&
he>0&&(se.style.width=`${Math.min(100,Math.floor(ne/he*100))}%`)}}else W.classList.add("hidden"),se&&
(se.style.width="0%"),X&&(X.innerText="");settingsModalLoaded=!0,setSettingsSaveEnabled(!0)},"popula\
teSettingsFormFromData");let dt=null;window.openSettingsModal=async(m={})=>{var A;const f=!!(m&&m.feedbackOnly);
f&&!((A=get("settings-modal"))!=null&&A.classList.contains("is-feedback-only"))?dt=activeSettingsTab||
"general":f||(dt=null),settingsModalLoaded=!1,setSettingsSaveEnabled(!1),setSettingsModalFeedbackOnly(
f),f&&activateSettingsTabImmediate("feedback"),snapshotSidebarHistory("settings-open-before");const b=await ensureUserSettingsSnapshot();
b&&kt(b);const v=get("search-box"),_=v?v.value:"";clearTimeout(searchTimeout);const C=get("settings-\
search");if(C&&(C.value=""),filterSettings(),f&&activateSettingsTabImmediate("feedback"),Be(),bt(),showModal(
"settings-modal"),refreshSettingsTabsScroll(),requestAnimationFrame(()=>refreshSettingsTabsScroll()),
restoreThreadSearchValue(_,"restored-search-box-open"),revealPersistentSidebarLists(),snapshotSidebarHistory(
"settings-open-after"),[50,200,400,800].forEach($=>{setTimeout(()=>{restoreThreadSearchValue(_,"rest\
ored-search-box-"+$+"ms"),snapshotSidebarHistory("settings-open-later-"+$+"ms")},$)}),syncAdaptiveBlurSettingsUi(),
loadStorageUsage(),loadSiteCacheUsage(),Y(),qt(),typeof window.__loadAdminEncThreads=="function")try{
window.__loadAdminEncThreads()}catch{}location.pathname!=="/settings"&&history.pushState({modal:"set\
tings",from:location.pathname},"","/settings"),Rt(!0),xt(),b||(settingsModalLoaded=!1,setSettingsSaveEnabled(
!1),showToast("\u8A2D\u5B9A\u306E\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002\u9589\u3058\u3066\u518D\u5EA6\u958B\u3044\u3066\u304F\u3060\u3055\u3044",
"error",!0)),hn(),E(),V();try{loadMcpServers()}catch{}},window.openFeedbackOnlyModal=async()=>window.
openSettingsModal({feedbackOnly:!0});const Tt=r((m=!1)=>{if(settingsModelPickerTarget&&window.closeModelModal(
!0),snapshotSidebarHistory("settings-close-before"),hideModal("settings-modal"),setSettingsModalFeedbackOnly(
!1),dt){const f=dt;dt=null,activateSettingsTabImmediate(f)}revealPersistentSidebarLists(),snapshotSidebarHistory(
"settings-close-after"),setTimeout(()=>snapshotSidebarHistory("settings-close-later-300ms"),300),!m&&
location.pathname==="/settings"&&history.back()},"closeSettingsModal"),en=r(()=>{const m=get("set-th\
eme-color"),f=get("set-theme-color-text"),b=get("theme-reset-btn"),v=document.querySelectorAll("#the\
me-presets .theme-swatch"),_=r((C,A=!0)=>{const $=normalizeHex(C);$&&(applyThemeColor($,A),syncThemeInputs(
$))},"applyFromValue");m&&m.addEventListener("input",()=>_(m.value,!0)),f&&(f.addEventListener("chan\
ge",()=>{const C=normalizeHex(f.value);if(!C){syncThemeInputs(localStorage.getItem(THEME_STORAGE_KEY)||
THEME_DEFAULT);return}_(C,!0)}),f.addEventListener("keydown",C=>{C.key==="Enter"&&(C.preventDefault(),
f.blur())})),b&&(b.onclick=()=>_(THEME_DEFAULT,!0)),v.forEach(C=>{C.addEventListener("click",()=>_(C.
getAttribute("data-color"),!0))})},"bindThemeControls"),wi=r(()=>{const m=get("reset-global-sys-prom\
pt");m&&(m.onclick=()=>{get("sys-prompt-text")&&(get("sys-prompt-text").value=""),get("set-global-sy\
s-prompt-enabled")&&(get("set-global-sys-prompt-enabled").checked=!1),showToast("\u30E6\u30FC\u30B6\u30FC\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u30EA\u30BB\u30C3\u30C8\u3057\
\u307E\u3057\u305F\uFF08\u4FDD\u5B58\u3057\u3066\u304F\u3060\u3055\u3044\uFF09","success")});const f=get(
"reset-thread-sys-prompt");f&&(f.onclick=()=>{get("thread-global-sys-prompt")&&(get("thread-global-s\
ys-prompt").value=""),get("thread-global-sys-prompt-enabled")&&(get("thread-global-sys-prompt-enable\
d").checked=!1),showToast("\u30E6\u30FC\u30B6\u30FC\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u30EA\u30BB\u30C3\u30C8\u3057\u307E\u3057\u305F\uFF08\u4FDD\u5B58\u3057\u3066\u304F\u3060\u3055\u3044\uFF09",
"success")});const b=get("reset-set-auto-sys-prompt-defaults");b&&(b.onclick=()=>{Wt("set","set-appl\
y-auto-sys-prompt-notices"),showToast("\u81EA\u52D5\u6CE8\u5165\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u65E2\u5B9A\u5024\u306B\u623B\u3057\u307E\u3057\u305F\uFF08\u4FDD\u5B58\u3057\u3066\u304F\u3060\u3055\u3044\uFF09",
"success")});const v=get("reset-thread-auto-sys-prompt-defaults");v&&(v.onclick=()=>{Wt("thread","th\
read-apply-auto-sys-prompt-notices"),showToast("\u81EA\u52D5\u6CE8\u5165\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u65E2\u5B9A\u5024\u306B\u623B\u3057\u307E\u3057\u305F\uFF08\u4FDD\u5B58\u3057\u3066\u304F\u3060\u3055\u3044\uFF09",
"success")})},"bindSystemPromptControls");get("settings-btn").onclick=()=>{openSettingsModal()},get(
"close-settings-btn").onclick=()=>Tt();const Jn=get("settings-header-close");Jn&&(Jn.onclick=()=>Tt());
const ln=get("settings-search");ln&&(ln.addEventListener("input",filterSettings),ln.addEventListener(
"keydown",m=>{if(m.key==="Enter"){const f=get("tab-"+activeSettingsTab);if(!f)return;const b=f.querySelector(
":scope > .settings-match");b&&b.scrollIntoView({behavior:"smooth",block:"start"})}}));const Kn=get(
"settings-search-clear");Kn&&Kn.addEventListener("click",()=>{ln&&(ln.value="",filterSettings(),ln.focus())}),
en(),wi(),bindModelApiKeySettingsControls(),syncGeminiLocalPyDialogSetting(),syncCompressionSettingsUi();
const On=get("set-gemini-local-python-dialog");On&&(On.onchange=()=>setGeminiLocalPyDialogEnabled(On.
checked));const Xn=get("set-gemini-backend");Xn&&(Xn.onchange=()=>{syncGeminiBackendUi(),typeof window.
toggleOptions=="function"&&window.toggleOptions()});const Yn=get("set-admin-api-key-mode");Yn&&(Yn.onchange=
()=>syncAdminApiKeyModeUi());const Nn=get("set-temp-chat-timeout-seconds");Nn&&(Nn.onchange=()=>{applyTemporaryChatTimeoutSeconds(
Nn.value)});const Qn=get("slash-command-cancel-btn");Qn&&(Qn.onclick=()=>{hidePendingSlashCommandIndicator();
const m=get("prompt-input");m&&m.focus()}),syncGeminiBackendUi(),syncAdminApiKeyModeUi(),get("save-s\
ettings-btn").onclick=async()=>{var $;if(!settingsModalLoaded){showToast("\u8A2D\u5B9A\u3092\u8AAD\u307F\u8FBC\u307F\u4E2D\u3067\u3059\u3002\u5B8C\u4E86\u3059\u308B\u307E\u3067\u304A\u5F85\u3061\u304F\u3060\u3055\u3044",
"error",!0);return}const m=get("set-username"),f=get("set-password"),b=readPromptBarModeFromForm(),v={
system_prompt:get("sys-prompt-text")?get("sys-prompt-text").value:"",system_prompt_enabled:get("set-\
global-sys-prompt-enabled")?get("set-global-sys-prompt-enabled").checked:!0,apply_global_system_prompt:get(
"set-apply-global-sys-prompt")?get("set-apply-global-sys-prompt").checked:!0,apply_auto_system_prompt_notices:get(
"set-apply-auto-sys-prompt-notices")?get("set-apply-auto-sys-prompt-notices").checked:!0,auto_system_prompt_notices_config:Se(
"set"),theme_color:normalizeHex(get("set-theme-color-text")?get("set-theme-color-text").value:"")||THEME_DEFAULT,
light_mode_enabled:get("set-light-mode")?get("set-light-mode").checked:!1,mic_transcribe_mode:get("s\
et-mic-transcribe-mode")?get("set-mic-transcribe-mode").value:"stt_api",stt_model:get("set-stt-model")?
get("set-stt-model").value:null,llm_transcribe_prompt:get("set-llm-transcribe-prompt")?get("set-llm-\
transcribe-prompt").value:"",enter_to_send:get("set-enter-to-send")?get("set-enter-to-send").checked:
!1,math_steps_enabled:get("set-math-steps-enabled")?get("set-math-steps-enabled").checked:!1,default_math_steps:get(
"set-default-math-steps")?get("set-default-math-steps").checked:!1,compact_prompt_mode:b.compact_prompt_mode,
minimal_prompt_mode:b.minimal_prompt_mode,use_sw_cache:get("set-use-sw-cache")?get("set-use-sw-cache").
checked:!1,clear_cache_on_version_update:get("set-clear-cache-on-version-update")?get("set-clear-cac\
he-on-version-update").checked:!1,liquid_glass_enabled:get("set-liquid-glass")?get("set-liquid-glass").
checked:!1,auto_search_on_links:get("set-auto-search-links")?get("set-auto-search-links").checked:!0,
use_last_chat_settings:get("set-use-last-settings")?get("set-use-last-settings").checked:!1,voice_studio_ui:get(
"set-voice-studio-ui")?get("set-voice-studio-ui").checked:!0,default_model:get("set-default-model")?
get("set-default-model").value:null,default_vision_model:get("set-default-vision-model")?get("set-de\
fault-vision-model").value:null,temp_chat_timeout_seconds:normalizeTemporaryChatTimeoutSeconds(get("\
set-temp-chat-timeout-seconds")?get("set-temp-chat-timeout-seconds").value:temporaryChatTimeoutSeconds),
default_enable_search:get("set-default-search")?get("set-default-search").checked:!1,default_gemini_free_tier:get(
"set-default-gemini-free-tier")?get("set-default-gemini-free-tier").checked:!1,default_gemini_flex:get(
"set-default-gemini-flex")?get("set-default-gemini-flex").checked:!1,default_enable_url_context:get(
"set-default-url-context")?get("set-default-url-context").checked:!1,default_enable_maps:get("set-de\
fault-maps")?get("set-default-maps").checked:!1,default_enable_python:get("set-default-python")?get(
"set-default-python").checked:!1,default_enable_file_creation:get("set-default-file-creation")?get("\
set-default-file-creation").checked:!1,default_enable_thinking:get("set-default-thinking")?get("set-\
default-thinking").checked:!1,default_enable_mcp:get("set-default-mcp")?get("set-default-mcp").checked:
!0,default_thinking_level:get("set-default-thinking-level")?get("set-default-thinking-level").value:
null,default_thinking_budget:get("set-default-thinking-budget")?get("set-default-thinking-budget").value:
null,default_reasoning_effort:get("set-default-reasoning-effort")?get("set-default-reasoning-effort").
value:null,default_enable_system_prompt:get("set-default-sys-prompt")?get("set-default-sys-prompt").
checked:!1,default_safety_setting:get("set-default-safety")?get("set-default-safety").value:null,enable_latency_metrics:get(
"set-latency-metrics")?get("set-latency-metrics").checked:!1,server_diagnostic_log_retention_hours:Number(
(($=get("set-server-diagnostic-log-retention-hours"))==null?void 0:$.value)||1),enable_server_diagnostic_log:get(
"set-server-diagnostic-log")?get("set-server-diagnostic-log").checked:!1,enable_client_debug_log:get(
"set-client-debug-log")?get("set-client-debug-log").checked:!1,show_header_feedback_button:get("set-\
header-feedback-button")?get("set-header-feedback-button").checked:!1,passkey_only_login:get("set-pa\
sskey-only-login")?get("set-passkey-only-login").checked:!1,skip_2fa_on_google_login:get("set-skip-2\
fa-google")?get("set-skip-2fa-google").checked:!1,default_2fa_method:get("set-default-2fa-method")?get(
"set-default-2fa-method").value:"totp",new_username:m?m.value:null,new_password:f?f.value:null},_=get(
"set-e2ee")?get("set-e2ee").checked:!1,C=userSettingsSnapshot&&Object.prototype.hasOwnProperty.call(
userSettingsSnapshot,"enable_e2ee")?!!userSettingsSnapshot.enable_e2ee:!!(window.CHAT_CONFIG&&window.
CHAT_CONFIG.enableE2EE);_!==C&&(v.enable_e2ee=_),get("set-openai")&&(v.openai_key=get("set-openai").
value),get("set-gemini")&&(v.gemini_key=get("set-gemini").value),get("set-gemini-free")&&(v.gemini_free_key=
get("set-gemini-free").value),get("set-deepseek")&&(v.deepseek_key=get("set-deepseek").value),get("s\
et-zai")&&(v.zai_key=get("set-zai").value),get("set-kimi")&&(v.kimi_key=get("set-kimi").value),get("\
set-mistral")&&(v.mistral_key=get("set-mistral").value),get("set-ideogram")&&(v.ideogram_key=get("se\
t-ideogram").value),get("set-anthropic")&&(v.anthropic_key=get("set-anthropic").value),v.model_api_keys=
normalizeModelApiKeyMap(modelApiKeyMap),get("set-gemini-backend")&&(v.gemini_backend=normalizeGeminiBackend(
get("set-gemini-backend").value)),get("set-gemini-vertex-project")&&(v.gemini_vertex_project=get("se\
t-gemini-vertex-project").value),get("set-gemini-vertex-location")&&(v.gemini_vertex_location=get("s\
et-gemini-vertex-location").value),get("set-gemini-vertex-credentials-json")&&(v.gemini_vertex_credentials_json=
get("set-gemini-vertex-credentials-json").value),get("set-xai")&&(v.xai_key=get("set-xai").value),get(
"set-google-key")&&(v.google_key=get("set-google-key").value),get("set-google-project")&&(v.google_project=
get("set-google-project").value),get("set-admin-api-key-mode")&&(v.admin_api_key_mode=normalizeAdminApiKeyMode(
get("set-admin-api-key-mode").value)),get("set-bot-detect")&&(v.bot_detection_enabled=get("set-bot-d\
etect").checked),get("set-bot-detect-global")&&(v.bot_detection_global_enabled=get("set-bot-detect-g\
lobal").checked);const A=await apiFetch(CHAT_CONFIG.urls.handleSettings,{method:"POST",headers:{"Con\
tent-Type":"application/json"},body:JSON.stringify(v)});if(A.ok){let O="\u8A2D\u5B9A\u3092\u4FDD\u5B58\u3057\u307E\u3057\u305F";
try{const ue=await A.json();ue&&ue.message&&(O=ue.message)}catch{}cacheUserSettings(Object.assign({},
userSettingsSnapshot||{},{light_mode_enabled:!!v.light_mode_enabled,liquid_glass_enabled:!!v.liquid_glass_enabled,
math_steps_enabled:!!v.math_steps_enabled,default_math_steps:!!v.default_math_steps})),typeof window.
applyMathStepsSettings=="function"&&(window.applyMathStepsSettings({math_steps_enabled:!!v.math_steps_enabled}),
v.math_steps_enabled||setMathStepsEnabled(!1,{persist:!1})),window.applySavedUserSystemPromptSettings(
{system_prompt:v.system_prompt,system_prompt_enabled:v.system_prompt_enabled,apply_global_system_prompt:v.
apply_global_system_prompt,apply_auto_system_prompt_notices:v.apply_auto_system_prompt_notices,auto_system_prompt_notices_config:v.
auto_system_prompt_notices_config}),Tt();const W=currentUsername,X=CHAT_CONFIG.enableE2EE;enterToSend=
v.enter_to_send,autoSearchOnLinks=v.auto_search_on_links;const se=useSwCache;useSwCache=v.use_sw_cache,
window.CHAT_CONFIG&&(window.CHAT_CONFIG.clearCacheOnVersionUpdate=!!v.clear_cache_on_version_update),
compactPromptMode=v.compact_prompt_mode,minimalPromptMode=v.minimal_prompt_mode,voiceStudioUiEnabled=
v.voice_studio_ui!==!1,temporaryChatTimeoutSeconds=v.temp_chat_timeout_seconds,applyThemeColor(v.theme_color,
!0),syncThemeInputs(v.theme_color),applyLightMode(v.light_mode_enabled),applyLiquidGlassMode(v.liquid_glass_enabled),
applyAdaptiveBlurPreference(get("set-background-blur-mode")?get("set-background-blur-mode").value:adaptiveBlurPreferenceMode),
minimalPromptMode?setMinimalPromptMode(!0):setCompactPromptMode(compactPromptMode),updateStsUi(),se!==
useSwCache&&applyCacheMode(useSwCache,{forceCleanup:!useSwCache}),showToast(O,"success"),syncClientDebugLogToggle(
v.enable_client_debug_log,"settings saved"),syncHeaderFeedbackButtonVisibility(v.show_header_feedback_button),
v.new_username&&v.new_username!==W?setTimeout(()=>location.reload(),1e3):v.new_password&&showToast("\
\u30D1\u30B9\u30EF\u30FC\u30C9\u3092\u5909\u66F4\u3057\u307E\u3057\u305F\u3002\u6B21\u56DE\u30ED\u30B0\u30A4\u30F3\u6642\u304B\u3089\u6709\u52B9\u3067\u3059\u3002",
"info")}else{let O={};try{O=await A.json()}catch{}showToast(O.error||"\u8A2D\u5B9A\u306E\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}},get("disable-2fa-btn").onclick=async()=>{if(confirm("Disable 2FA?"))if((await apiFetch(
CHAT_CONFIG.urls.handleSettings,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.
stringify({disable_2fa:!0})})).ok){showToast("2FA\u3092\u7121\u52B9\u5316\u3057\u307E\u3057\u305F","\
success"),get("disable-2fa-btn").classList.add("hidden");const f=get("2fa-badge");f&&(f.innerText="D\
ISABLED",f.className="px-2 py-0.5 rounded text-xs font-bold bg-gray-700 text-gray-400")}else showToast(
"2FA\u306E\u7121\u52B9\u5316\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",!0)},get("bot-unban-\
btn")&&(get("bot-unban-btn").onclick=async()=>{const m=get("bot-unban-username"),f=m?m.value.trim():
"";if(!f){showToast("\u30E6\u30FC\u30B6\u30FC\u540D\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}if(!confirm(`\u30E6\u30FC\u30B6\u30FC ${f} \u306EBAN\u3092\u89E3\u9664\u3057\u307E\u3059\u304B\uFF1F`))
return;const b=await apiFetch("/api/bot/unban",{method:"POST",headers:{"Content-Type":"application/j\
son"},body:JSON.stringify({username:f,mode:"single"})}),v=await b.json(),_=get("bot-unban-result");if(b.
ok&&v&&v.status==="ok")_&&(_.textContent=`${f} \u306EBAN\u3092\u5358\u72EC\u89E3\u9664\u3057\u307E\u3057\u305F`,
_.classList.remove("hidden")),m&&(m.value="");else{const C=v&&v.error?v.error:"\u89E3\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F";
showToast(C,"error",!0)}}),get("bot-unban-linked-btn")&&(get("bot-unban-linked-btn").onclick=async()=>{
const m=get("bot-unban-username"),f=m?m.value.trim():"";if(!f){showToast("\u30E6\u30FC\u30B6\u30FC\u540D\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}if(!confirm(`\u30E6\u30FC\u30B6\u30FC ${f} \u306E\u9023\u9396BAN\u3092\u89E3\u9664\u3057\u307E\u3059\u304B\uFF1F`))
return;const b=await apiFetch("/api/bot/unban",{method:"POST",headers:{"Content-Type":"application/j\
son"},body:JSON.stringify({username:f,mode:"linked"})}),v=await b.json(),_=get("bot-unban-result");if(b.
ok&&v&&v.status==="ok")_&&(_.textContent=`${f} \u306E\u9023\u9396BAN\u3092\u89E3\u9664\u3057\u307E\u3057\u305F`,
_.classList.remove("hidden")),m&&(m.value="");else{const C=v&&v.error?v.error:"\u89E3\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F";
showToast(C,"error",!0)}}),get("bot-speed-test-btn")&&(get("bot-speed-test-btn").onclick=async()=>{const m=get(
"bot-speed-test-btn"),f=get("bot-speed-test-result");m&&(m.disabled=!0),m&&m.classList.add("opacity-\
60","cursor-not-allowed"),f&&(f.classList.remove("hidden"),f.textContent="\u5B9F\u884C\u4E2D...");try{
const b=r(re=>{f&&(f.textContent=re)},"setBox"),v=r(()=>`${Date.now()}_${Math.random().toString(36).
slice(2)}`,"cacheBust"),_=r((re,Te)=>!re||!Te||Te<=0?0:re*8/(Te/1e3)/1e3/1e3,"toMbps"),C=r(re=>Number.
isFinite(re)?`${re.toFixed(0)} ms`:"-","fmtMs"),A=r(re=>Number.isFinite(re)?`${re.toFixed(re>=100?0:
1)} Mbps`:"-","fmtMbps"),$=r(async(re,Te)=>{const je=await re.json().catch(()=>({}));return je&&je.error?
je.error:Te},"parseErr"),O=[];b("\u6E2C\u5B9A\u4E2D... ping");for(let re=0;re<4;re++){const Te=performance.
now(),je=await apiFetch(`/api/speedtest/ping?_=${v()}`,{cache:"no-store"}),me=performance.now();if(!je.
ok)throw new Error(await $(je,"ping_failed"));await je.json().catch(()=>({})),O.push(me-Te)}const W=O.
reduce((re,Te)=>re+Te,0)/Math.max(1,O.length),X=Math.min(...O),se=r(async re=>{const Te=performance.
now(),je=await apiFetch(`/api/speedtest/download?bytes=${re}&_=${v()}`,{cache:"no-store"});if(!je.ok)
throw new Error(await $(je,"download_failed"));const me=await je.arrayBuffer(),ke=performance.now();
return{bytes:me.byteLength||re,ms:ke-Te,mbps:_(me.byteLength||re,ke-Te)}},"runDownload");b(`\u6E2C\u5B9A\u4E2D... p\
ing ${C(W)}
\u6E2C\u5B9A\u4E2D... download`);const ue=[];for(const re of[2*1024*1024,8*1024*1024])ue.push(await se(
re)),b(`\u6E2C\u5B9A\u4E2D... ping ${C(W)}
download ${A(Math.max(...ue.map(Te=>Te.mbps)))}
\u6E2C\u5B9A\u4E2D... upload`);const fe=Math.max(...ue.map(re=>re.mbps)),ne=r(async re=>{const Te=new Uint8Array(
re),je=performance.now(),me=await apiFetch(`/api/speedtest/upload?_=${v()}`,{method:"POST",headers:{
"Content-Type":"application/octet-stream"},body:Te,cache:"no-store"}),ke=performance.now();if(!me.ok)
throw new Error(await $(me,"upload_failed"));const Fe=await me.json().catch(()=>({})),De=Number(Fe.bytes_received||
re)||re;return{bytes:De,ms:ke-je,mbps:_(De,ke-je),serverMs:Number(Fe.server_elapsed_ms||0)||0}},"run\
Upload"),he=[];for(const re of[1*1024*1024,4*1024*1024])he.push(await ne(re));const ae=Math.max(...he.
map(re=>re.mbps)),Ee=["\u7D50\u679C (\u30D6\u30E9\u30A6\u30B6\u21D4\u3053\u306E\u30B5\u30FC\u30D0\u30FC)",
`Ping (avg/min): ${C(W)} / ${C(X)}`,`Download (best): ${A(fe)}`,`Upload (best): ${A(ae)}`,`Download \
runs: ${ue.map(re=>`${Math.round(re.bytes/1024/1024)}MB=${A(re.mbps)}`).join(", ")}`,`Upload runs: ${he.
map(re=>`${Math.round(re.bytes/1024/1024)}MB=${A(re.mbps)}`).join(", ")}`,"\u6CE8\u8A18: fast.com \u306E\u3088\u3046\u306A\u30A4\u30F3\u30BF\u30FC\u30CD\u30C3\u30C8\u5168\
\u4F53\u306E\u901F\u5EA6\u3067\u306F\u306A\u304F\u3001\u3053\u306E\u30A2\u30D7\u30EA\u30B5\u30FC\u30D0\u30FC\u307E\u3067\u306E\u56DE\u7DDA\u901F\u5EA6\u306E\u76EE\u5B89\u3067\u3059\u3002"];
b(Ee.join(`
`)),showToast("\u56DE\u7DDA\u901F\u5EA6\u30C6\u30B9\u30C8\u3092\u5B9F\u884C\u3057\u307E\u3057\u305F",
"success")}catch(b){f&&(f.textContent=`\u30A8\u30E9\u30FC: ${b&&b.message?b.message:"\u56DE\u7DDA\u901F\u5EA6\u30C6\u30B9\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F"}`),
showToast("\u56DE\u7DDA\u901F\u5EA6\u30C6\u30B9\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F","er\
ror",!0)}finally{m&&(m.disabled=!1,m.classList.remove("opacity-60","cursor-not-allowed"))}}),get("ba\
n-appeal-refresh")&&(get("ban-appeal-refresh").onclick=()=>xt()),get("ban-appeal-mark-read")&&(get("\
ban-appeal-mark-read").onclick=()=>Ge()),get("ban-appeal-list")&&get("ban-appeal-list").addEventListener(
"click",async m=>{const f=m.target.closest("button");if(!f)return;const b=f.getAttribute("data-id");
if(f.classList.contains("ban-appeal-mark")){b&&await Ge([Number(b)]);return}if(f.classList.contains(
"ban-appeal-status")){const v=f.getAttribute("data-status");b&&v&&await Xe({id:Number(b),status:v});
return}if(f.classList.contains("ban-appeal-reply-send")){const v=f.closest("[data-appeal-id]"),_=v?v.
querySelector(".ban-appeal-reply"):null,C=_?_.value:"";b&&await Xe({id:Number(b),admin_reply:C});return}
if(f.classList.contains("ban-appeal-block")){if(!confirm("\u3053\u306E\u30E6\u30FC\u30B6\u30FC\u306E\u7570\u8B70\u7533\u3057\u7ACB\u3066\u3092\u30D6\u30ED\u30C3\u30AF\u3057\u307E\u3059\u304B\uFF1F"))
return;const v=prompt("\u30D6\u30ED\u30C3\u30AF\u7406\u7531 (\u4EFB\u610F)")||"";b&&await Xe({id:Number(
b),block_user:!0,block_reason:v});return}}),get("upload-modal-close")&&(get("upload-modal-close").onclick=
()=>closeUploadModal()),get("upload-select-btn")&&(get("upload-select-btn").onclick=()=>get("file-in\
put").click()),get("upload-camera-btn")&&(get("upload-camera-btn").onclick=()=>openCameraCaptureModal()),
get("upload-photo-btn")&&(get("upload-photo-btn").onclick=()=>get("photo-input").click()),get("camer\
a-modal-close")&&(get("camera-modal-close").onclick=()=>closeCameraCaptureModal()),get("camera-captu\
re-btn")&&(get("camera-capture-btn").onclick=()=>captureCameraShot()),get("camera-attach-btn")&&(get(
"camera-attach-btn").onclick=()=>attachCameraCapturedFiles()),get("camera-switch-btn")&&(get("camera\
-switch-btn").onclick=()=>toggleCameraCaptureFacing()),get("camera-clear-btn")&&(get("camera-clear-b\
tn").onclick=()=>resetCameraCapturePending()),get("camera-fallback-btn")&&(get("camera-fallback-btn").
onclick=()=>{closeCameraCaptureModal();const m=get(get("camera-split-enabled").checked?"image-split-\
input":"photo-input");m&&m.click()}),get("upload-clear-btn")&&(get("upload-clear-btn").onclick=()=>{
resetUploadState()}),get("marker-modal-close")&&(get("marker-modal-close").onclick=()=>{closeMarkerModal(),
markerState.row=null}),get("marker-tool-draw")&&(get("marker-tool-draw").onclick=()=>setMarkerMode("\
draw")),get("marker-tool-auto")&&(get("marker-tool-auto").onclick=()=>setMarkerMode("auto")),get("ma\
rker-tool-mosaic")&&(get("marker-tool-mosaic").onclick=()=>setMarkerMode("mosaic")),get("marker-tool\
-crop")&&(get("marker-tool-crop").onclick=()=>setMarkerMode("crop")),get("marker-auto-tolerance")&&(get(
"marker-auto-tolerance").oninput=m=>{const f=get("marker-auto-tolerance-value");f&&(f.textContent=String(
m.target.value))});const Rn=get("marker-color-picker");Rn&&(Rn.oninput=m=>setMarkerColor(m.target.value),
Rn.onchange=m=>setMarkerColor(m.target.value));const Bn=get("marker-opacity");Bn&&(Bn.oninput=m=>setMarkerOpacity(
m.target.value),Bn.onchange=m=>setMarkerOpacity(m.target.value));const Tn=get("marker-opacity-number");
Tn&&(Tn.onchange=m=>setMarkerOpacity(m.target.value),Tn.onblur=m=>setMarkerOpacity(m.target.value),Tn.
onkeydown=m=>{m.key==="Enter"&&(setMarkerOpacity(m.target.value),m.target.blur())}),document.querySelectorAll(
"#marker-toolbar .marker-color-chip[data-marker-color]").forEach(m=>{m.onclick=()=>setMarkerColor(m.
getAttribute("data-marker-color"))}),get("marker-view-reset")&&(get("marker-view-reset").onclick=()=>resetMarkerTransform()),
get("marker-crop-reset")&&(get("marker-crop-reset").onclick=()=>clearCropRect()),get("marker-undo")&&
(get("marker-undo").onclick=()=>undoMarkerCanvas()),get("marker-clear")&&(get("marker-clear").onclick=
()=>clearMarkerCanvas()),get("marker-save")&&(get("marker-save").onclick=()=>saveMarkerToRow()),syncMarkerColorControls(),
initMarkerCanvas(),initCropCanvas(),window.addEventListener("resize",()=>{const m=get("marker-modal");
!m||m.classList.contains("hidden")||(applyMarkerTransform(),renderCropOverlay())});const xi=r(()=>{const m=get(
"upload-modal");return!!(m&&!m.classList.contains("hidden"))},"isUploadModalOpen"),cn=get("drop-over\
lay");let mn=0;const ki=r(()=>{xi()||cn&&(cn.classList.remove("hidden"),cn.classList.add("flex"))},"\
showDropOverlay"),fn=r(()=>{mn=0,cn&&(cn.classList.add("hidden"),cn.classList.remove("flex"))},"hide\
DropOverlay");window.hideDropOverlay=fn;const Ut=get("upload-dropzone");Ut&&(Ut.addEventListener("dr\
agover",m=>{m.preventDefault(),Ut.classList.add("dragover")}),Ut.addEventListener("dragleave",()=>{Ut.
classList.remove("dragover")}),Ut.addEventListener("drop",m=>{m.preventDefault(),m.stopPropagation(),
Ut.classList.remove("dragover"),fn();const f=m.dataTransfer?m.dataTransfer.files:null;f&&f.length&&handleFiles(
f)})),window.addEventListener("dragenter",m=>{!m.dataTransfer||!m.dataTransfer.types||!m.dataTransfer.
types.includes("Files")||(mn+=1,ki())}),window.addEventListener("dragover",m=>{!m.dataTransfer||!m.dataTransfer.
types||!m.dataTransfer.types.includes("Files")||m.preventDefault()}),window.addEventListener("dragle\
ave",m=>{!m.dataTransfer||!m.dataTransfer.types||!m.dataTransfer.types.includes("Files")||(mn=Math.max(
0,mn-1),(mn===0||!m.relatedTarget||m.clientY<=0||m.clientX<=0||m.clientX>=window.innerWidth||m.clientY>=
window.innerHeight)&&fn())}),window.addEventListener("dragend",()=>{fn()}),window.addEventListener("\
drop",m=>{fn(),!(!m.dataTransfer||!m.dataTransfer.files||m.dataTransfer.files.length===0)&&(m.preventDefault(),
!(Ut&&Ut.contains(m.target))&&handleFiles(m.dataTransfer.files))});const Zn=get("bot-admin-modal"),_i=r(
m=>{const f=get("bot-admin-list");if(f){if(f.innerHTML="",!m||!m.length){f.innerHTML='<div class="te\
xt-xs text-gray-400">\u8A72\u5F53\u30E6\u30FC\u30B6\u30FC\u304C\u3044\u307E\u305B\u3093\u3002</div>';
return}m.forEach((b,v)=>{const _=!!b.is_bot_banned,C=b.bot_detection_enabled!==!1,A=Number(b.lock_remaining_seconds)||
0,$=document.createElement("div");$.className="flex flex-wrap items-center gap-2 bg-gray-900 border \
border-gray-700 rounded p-2 text-xs model-list-animate",$.style.animationDelay=`${Math.min(v,12)*.02}\
s`,$.innerHTML=`
                        <div class="flex-1 min-w-0">
                            <div class="text-gray-200 font-bold bot-log-wrap">${escapeHtml(b.username)}\
</div>
                            <div class="text-[10px] text-gray-500">${_?"BAN\u4E2D":"\u6B63\u5E38"}${A?
`\u30FB\u30ED\u30C3\u30AF\u4E2D\uFF08\u6B8B\u308A${Math.ceil(A/60)}\u5206\uFF09`:""} ${b.bot_ban_reason?
" / "+escapeHtml(b.bot_ban_reason):""}</div>
                        </div>
                        <button class="bot-toggle-detect bg-gray-700 hover:bg-gray-600 text-white px\
-2 py-1 rounded" data-user="${escapeHtml(b.username)}" data-enabled="${C?"1":"0"}">${C?"\u691C\u51FAON":
"\u691C\u51FAOFF"}</button>
                        <button class="bot-toggle-ban ${_?"bg-green-600 hover:bg-green-500":"bg-red-\
600 hover:bg-red-500"} text-white px-2 py-1 rounded" data-user="${escapeHtml(b.username)}" data-bann\
ed="${_?"1":"0"}">${_?"\u5358\u72EC\u89E3\u9664":"BAN"}</button>                        ${_?`<button\
 class="bot-toggle-unban-linked bg-rose-600 hover:bg-rose-500 text-white px-2 py-1 rounded" data-use\
r="${escapeHtml(b.username)}">\u9023\u9396\u89E3\u9664</button>`:""}
                        ${b.is_admin?"":`<button class="bot-delete-account bg-red-800 hover:bg-red-7\
00 text-white px-2 py-1 rounded" data-progress-expected-slow="true" data-user="${escapeHtml(b.username)}\
">\u524A\u9664</button>`}
                    `,f.appendChild($)})}},"renderBotUsers"),gn=r(async(m="")=>{const f=get("bot-adm\
in-list");f&&(f.innerHTML='<div class="text-xs text-gray-400 py-2"><i class="fas fa-spinner fa-spin \
mr-1"></i>\u8AAD\u307F\u8FBC\u307F\u4E2D...</div>');try{const b=await apiFetch(`/api/bot/users?q=${encodeURIComponent(
m)}`),v=await b.json();b.ok&&v&&v.users?_i(v.users):(f&&(f.innerHTML='<div class="text-xs text-red-4\
00">\u30E6\u30FC\u30B6\u30FC\u4E00\u89A7\u306E\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002</div>'),
showToast("\u30E6\u30FC\u30B6\u30FC\u4E00\u89A7\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0))}catch{f&&(f.innerHTML='<div class="text-xs text-red-400">\u30E6\u30FC\u30B6\u30FC\u4E00\u89A7\u306E\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002</div>'),
showToast("\u30E6\u30FC\u30B6\u30FC\u4E00\u89A7\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}},"loadBotUsers"),Fn=r(async()=>{if(!isAdminUser||!(get("bot-admin-modal")||Zn))return;const f=get(
"settings-modal");f&&(f.classList.contains("modal-open")||f.classList.contains("modal-prep"))&&hideModal(
"settings-modal"),showModal("bot-admin-modal"),location.pathname!=="/admin-bots"&&history.pushState(
{modal:"admin-bots"},"","/admin-bots"),await gn(get("bot-admin-search")?get("bot-admin-search").value.
trim():"")},"openBotAdminModal");window.openBotAdminModal=Fn;const Dn=r(async()=>{if(!isAdminUser||!get(
"bot-log-modal")||!window.BotAdminLog)return;const m=get("settings-modal");m&&(m.classList.contains(
"modal-open")||m.classList.contains("modal-prep"))&&hideModal("settings-modal"),showModal("bot-log-m\
odal"),location.pathname!=="/admin-bot-logs"&&history.pushState({modal:"admin-bot-logs"},"","/admin-\
bot-logs"),window.BotAdminLog.bind(),await window.BotAdminLog.openList()},"openBotLogModal");window.
openBotLogModal=Dn,window.closeBotLogModal=(m=!1)=>{get("bot-log-modal")&&hideModal("bot-log-modal"),
!m&&location.pathname==="/admin-bot-logs"&&history.back()},get("bot-log-open")&&(get("bot-log-open").
onclick=()=>{Dn()}),get("bot-log-close")&&(get("bot-log-close").onclick=()=>window.closeBotLogModal()),
window.closeBotAdminModal=(m=!1)=>{(get("bot-admin-modal")||Zn)&&hideModal("bot-admin-modal"),!m&&location.
pathname==="/admin-bots"&&history.back()},get("bot-admin-open")&&(get("bot-admin-open").onclick=()=>{
Fn()}),get("bot-admin-close")&&(get("bot-admin-close").onclick=()=>closeBotAdminModal()),get("bot-ad\
min-search-btn")&&(get("bot-admin-search-btn").onclick=async()=>{await gn(get("bot-admin-search")?get(
"bot-admin-search").value.trim():"")}),get("bot-admin-refresh-btn")&&(get("bot-admin-refresh-btn").onclick=
async()=>{await gn("")}),get("bot-admin-search")&&get("bot-admin-search").addEventListener("keydown",
async m=>{m.key==="Enter"&&await gn(get("bot-admin-search").value.trim())}),get("bot-admin-list")&&(get(
"bot-admin-list").onclick=async m=>{const f=m.target.closest("button");if(!f)return;const b=f.getAttribute(
"data-user");if(!b)return;let v;if(f.classList.contains("bot-toggle-detect")){const _=f.getAttribute(
"data-enabled")!=="1";v=await apiFetch("/api/bot/update",{method:"POST",headers:{"Content-Type":"app\
lication/json"},body:JSON.stringify({username:b,action:"toggle_detection",enabled:_})})}else if(f.classList.
contains("bot-toggle-ban"))if(f.getAttribute("data-banned")==="1")v=await apiFetch("/api/bot/update",
{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({username:b,action:"u\
nban"})});else{if(!confirm(`\u30E6\u30FC\u30B6\u30FC ${b} \u3092BAN\u3057\u307E\u3059\u304B\uFF1F`))
return;v=await apiFetch("/api/bot/update",{method:"POST",headers:{"Content-Type":"application/json"},
body:JSON.stringify({username:b,action:"ban",reason:"Admin ban"})})}else if(f.classList.contains("bo\
t-toggle-unban-linked")){if(!confirm(`\u30E6\u30FC\u30B6\u30FC ${b} \u306E\u9023\u9396BAN\u3092\u89E3\u9664\u3057\u307E\u3059\u304B\uFF1F`))
return;v=await apiFetch("/api/bot/update",{method:"POST",headers:{"Content-Type":"application/json"},
body:JSON.stringify({username:b,action:"unban_linked"})})}else if(f.classList.contains("bot-delete-a\
ccount")){if(!confirm(`\u30E6\u30FC\u30B6\u30FC ${b} \u306E\u30A2\u30AB\u30A6\u30F3\u30C8\u3092\u5B8C\u5168\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F
\u95A2\u9023\u30C7\u30FC\u30BF\u3082\u5373\u6642\u524A\u9664\u3055\u308C\u3001\u3053\u306E\u64CD\u4F5C\u306F\u53D6\u308A\u6D88\u305B\u307E\u305B\u3093\u3002`))
return;v=await apiFetch("/api/bot/update",{method:"POST",headers:{"Content-Type":"application/json"},
body:JSON.stringify({username:b,action:"delete_account"})})}if(v){if(v.status===404)showToast(`\u30E6\u30FC\u30B6\u30FC ${b}\
 \u306F\u65E2\u306B\u898B\u3064\u304B\u308A\u307E\u305B\u3093\uFF08\u524A\u9664\u3055\u308C\u305F\u53EF\u80FD\u6027\u304C\u3042\u308A\u307E\u3059\uFF09`,
"error",!0);else if(v.ok){if(f.classList.contains("bot-delete-account")&&(showToast(`\u30E6\u30FC\u30B6\u30FC ${b}\
 \u3092\u524A\u9664\u3057\u307E\u3057\u305F`,"success"),b===currentUsername)){location.href="/";return}}else{
let _={};try{_=await v.json()}catch{}showToast(_.error==="admin_account"?"\u7BA1\u7406\u8005\u30A2\u30AB\u30A6\u30F3\u30C8\u306F\u524A\u9664\u3067\u304D\u307E\u305B\u3093":
_.error||"\u30A8\u30E9\u30FC\u304C\u767A\u751F\u3057\u307E\u3057\u305F","error",!0)}await gn(get("bo\
t-admin-search")?get("bot-admin-search").value.trim():"")}});const Jt={"/settings":{id:"settings-mod\
al",open:r(()=>window.openSettingsModal(),"open")},"/upload":{id:"upload-modal",open:r(()=>openUploadModal(),
"open")},"/library":{id:"lib-modal",open:r(()=>{gi(!1),showModal("lib-modal"),loadLibraryFiles()},"o\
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
l",open:r(()=>window.openMathStepsModal(),"open")},"/admin-bots":{id:"bot-admin-modal",open:r(()=>Fn(),
"open")},"/admin-bot-logs":{id:"bot-log-modal",open:r(()=>Dn(),"open")}};Jt["/gem"]=Jt["/skill"];const ei=r(
(m,f=!1)=>{switch(m){case"settings-modal":Tt(f);break;case"upload-modal":closeUploadModal(f);break;case"\
image-split-modal":closeImageSplit();break;case"image-split-compression-modal":hideModal(m);break;case"\
camera-capture-modal":closeCameraCaptureModal(f?{skipHistory:!0}:{});break;case"history-modal":window.
closeHistoryModal&&window.closeHistoryModal(f);break;case"lib-modal":window.closeLibModal&&window.closeLibModal(
f);break;case"branch-modal":window.closeBranchModal&&window.closeBranchModal(f);break;case"batch-mod\
al":window.closeBatchModal&&window.closeBatchModal(f);break;case"rich-paste-modal":window.closeRichPasteModal&&
window.closeRichPasteModal(f);break;case"marker-modal":window.closeMarkerModal&&window.closeMarkerModal(
f);break;case"thread-modal":window.closeThreadModal&&window.closeThreadModal(f);break;case"model-mod\
al":window.closeModelModal&&window.closeModelModal(f);break;case"token-detail-modal":closeTokenDetail(
f);break;case"encryption-status-modal":closeEncryptionModal(f);break;case"python-exec-modal":closePythonExecDetail(
f);break;case"skill-modal":window.closeSkillModal&&window.closeSkillModal(f);break;case"project-moda\
l":window.closeProjectModal?window.closeProjectModal(f):hideModal(m);break;case"move-thread-project-\
modal":window.closeMoveThreadProjectModal?window.closeMoveThreadProjectModal():hideModal(m);break;case"\
compression-modal":window.closeCompressionModal&&window.closeCompressionModal(f);break;case"math-ste\
ps-config-modal":window.closeMathStepsModal?window.closeMathStepsModal(f):hideModal(m);break;case"bo\
t-admin-modal":window.closeBotAdminModal&&window.closeBotAdminModal(f);break;case"bot-log-modal":window.
closeBotLogModal&&window.closeBotLogModal(f);break;case"mcp-decision-modal":typeof submitMcpDecision==
"function"?submitMcpDecision("deny"):hideModal(m);break;case"api-key-required-modal":{const v=get("a\
pi-key-modal-cancel-btn");v&&typeof v.onclick=="function"?v.click():hideModal(m);break}case"lyria-st\
udio-modal":window.closeLyriaStudio?window.closeLyriaStudio():hideModal(m);break;case"voice-studio-m\
odal":window.VoiceStudio?window.VoiceStudio.close():hideModal(m);break;case"version-update-modal":const b=localStorage.
getItem("app_version")||"";b&&localStorage.setItem("version_notified",b),hideModal(m);break;default:
hideModal(m);break}},"closeModalById");window.addEventListener("popstate",m=>{var A,$;const f=(A=m.state)==
null?void 0:A.settingsModelPicker;if(location.pathname==="/settings"&&settingsModelPickerTargets.includes(
f)){const O=r(()=>openSettingsModelPicker(f,!0),"restorePicker");($=get("settings-modal"))!=null&&$.
classList.contains("modal-open")?O():window.openSettingsModal().then(()=>{var W;location.pathname===
"/settings"&&((W=history.state)==null?void 0:W.settingsModelPicker)===f&&O()});return}settingsModelPickerTarget&&
window.closeModelModal(!0);let b=!1;Object.values(Jt).forEach(O=>{const W=get(O.id);W&&W.classList.contains(
"modal-open")&&location.pathname!==Object.keys(Jt).find(X=>Jt[X].id===O.id)&&(ei(O.id,!0),b=!0)});const v=location.
pathname.match(/^\/c\/(.+)$/),_=location.pathname.match(/^\/p\/(.+)$/);if(v){const O=decodeURIComponent(
v[1]);String(currentThreadId)!==String(O)&&loadMessages(O,{skipHistory:!0})}else if(_){const O=decodeURIComponent(
_[1]);typeof window.openProjectView=="function"&&window.openProjectView(O,{skipHistory:!0})}else location.
pathname==="/"&&(typeof window.closeProjectView=="function"&&window.closeProjectView({skipHistory:!0}),
currentThreadId&&startNewChat({skipHistory:!0}));const C=Jt[location.pathname];if(C){const O=get(C.id);
O&&!O.classList.contains("modal-open")&&C.open()}}),document.addEventListener("keydown",m=>{m.key===
"Escape"&&settingsModelPickerTarget&&(m.preventDefault(),window.closeModelModal())});const ti=location.
pathname;Jt[ti]&&(history.replaceState({},"","/"),setTimeout(()=>Jt[ti].open(),500)),get("easy-login\
-generate")&&(get("easy-login-generate").onclick=async()=>{const m=get("easy-login-mins"),f=m?parseInt(
m.value||"5",10):5;if(!confirm(`\u7C21\u6613\u30ED\u30B0\u30A4\u30F3\u3092${f}\u5206\u9593\u6709\u52B9\u306B\u3057\u307E\u3059\u304B\uFF1F`))
return;const v=await(await apiFetch("/api/easy_login",{method:"POST",headers:{"Content-Type":"applic\
ation/json"},body:JSON.stringify({minutes:f})})).json();v&&v.temp_password?(get("easy-login-code").textContent=
v.temp_password,get("easy-login-exp").textContent=v.expires_at||"",get("easy-login-result").classList.
remove("hidden")):showToast("\u7C21\u6613\u30ED\u30B0\u30A4\u30F3\u306E\u767A\u884C\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}),get("easy-login-cancel")&&(get("easy-login-cancel").onclick=async()=>{if(!confirm("\u73FE\u5728\u306E\
\u4E00\u6642\u30D1\u30B9\u30EF\u30FC\u30C9\u767A\u884C\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3059\u304B\uFF1F"))
return;const f=await(await apiFetch("/api/easy_login",{method:"POST",headers:{"Content-Type":"applic\
ation/json"},body:JSON.stringify({cancel:!0})})).json();if(f&&f.cancelled){const b=get("easy-login-r\
esult");b&&b.classList.add("hidden"),showToast("\u7C21\u6613\u30ED\u30B0\u30A4\u30F3\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F",
"success")}else showToast("\u30AD\u30E3\u30F3\u30BB\u30EB\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)});const Si=4,Ci=5*1024*1024;function ni(m,f,b){let v=[];const _=r(()=>{b&&(b.innerHTML="",
v.forEach((C,A)=>{const $=document.createElement("div");$.className="relative w-16 h-16 rounded bord\
er border-gray-600 overflow-hidden";const O=document.createElement("img");O.src=C.url,O.alt=C.file.name,
O.className="w-full h-full object-cover";const W=document.createElement("button");W.type="button",W.
className="absolute top-0 right-0 bg-black/70 text-white text-[10px] leading-none px-1 py-0.5",W.textContent=
"\xD7",W.onclick=()=>{URL.revokeObjectURL(C.url),v.splice(A,1),_()},$.appendChild(O),$.appendChild(W),
b.appendChild($)}))},"render");return m&&f&&(m.onclick=()=>f.click(),f.onchange=C=>{for(const A of Array.
from(C.target.files||[])){if(!/^image\/(png|jpeg|webp|gif)$/.test(A.type)){showToast("PNG\u30FBJPEG\u30FBWebP\u30FB\
GIF \u306E\u753B\u50CF\u3092\u9078\u629E\u3057\u3066\u304F\u3060\u3055\u3044","error",!0);continue}if(A.
size>Ci){showToast("\u753B\u50CF\u306F1\u679A5MB\u307E\u3067\u3067\u3059","error",!0);continue}if(v.
length>=Si){showToast("\u6DFB\u4ED8\u3067\u304D\u308B\u753B\u50CF\u306F4\u679A\u307E\u3067\u3067\u3059",
"error",!0);break}v.push({file:A,url:URL.createObjectURL(A)})}C.target.value="",_()}),{files:r(()=>v.
map(C=>C.file),"files"),clear:r(()=>{v.forEach(C=>URL.revokeObjectURL(C.url)),v=[],_()},"clear")}}r(
ni,"createFbImagePicker");async function ii(m,f){try{const b=new FormData;return f.forEach(v=>b.append(
"images",v,v.name)),(await apiFetch(m,{method:"POST",body:b})).ok}catch{return!1}}r(ii,"uploadFbImag\
es");const si=ni(get("fb-images-add"),get("fb-images-input"),get("fb-images-list"));function Ti(m){const f=String(
m||"");if(!f)return;const b=`[data-feedback-id="${f.replace(/["\\]/g,"\\$&")}"]`,v=r(()=>document.querySelector(
b),"findRow"),_=r(()=>{const W=v();return W?(typeof jumpToSetting=="function"?jumpToSetting("feedbac\
k",W):(W.scrollIntoView({behavior:"smooth",block:"center"}),W.classList.add("settings-jump-highlight"),
setTimeout(()=>W.classList.remove("settings-jump-highlight"),2e3)),!0):!1},"reveal");if(_())return;const C=get(
"settings-modal");!(C&&(C.classList.contains("modal-open")||C.classList.contains("modal-prep")))&&typeof window.
openSettingsModal=="function"&&window.openSettingsModal();let $=0;const O=setInterval(()=>{$++,(_()||
$>=40)&&clearInterval(O)},150)}r(Ti,"openFeedbackById"),get("fb-submit").onclick=async()=>{const m=get(
"fb-title").value.trim(),f=get("fb-message").value.trim();if(!f){showToast("\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u5185\u5BB9\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}const b=r(W=>{try{window.ActivityLog&&window.ActivityLog.log("change",{tab:"feedb\
ack",state:W})}catch{}},"logFeedback"),v={title:m,message:f,client:"web",version:window.CHAT_CONFIG&&
window.CHAT_CONFIG.appVersion||""},_=get("fb-attach-logs"),C=_&&_.checked&&window.ActivityLog?window.
ActivityLog.feedbackPayload():null;C&&(v.client_logs=C);const A=get("fb-attach-chat"),$=!!(A&&A.checked);
if($&&!currentThreadId){showToast("\u30B3\u30D4\u30FC\u3092\u9001\u4FE1\u3059\u308B\u30C1\u30E3\u30C3\u30C8\u304C\u958B\u304B\u308C\u3066\u3044\u307E\u305B\u3093",
"error",!0);return}$&&(v.chat_copy=window.ActivityLog?window.ActivityLog.chatCopyPayload(currentThreadId):
{client:"web",thread_id:String(currentThreadId)});const O=typeof window.showTopProgress=="function"?
window.showTopProgress("\u9001\u4FE1\u5185\u5BB9\u3092\u6E96\u5099\u3057\u3066\u3044\u307E\u3059"):null;
O==null||O.set(8,"\u9001\u4FE1\u5185\u5BB9\u3092\u6E96\u5099\u3057\u3066\u3044\u307E\u3059"),b("star\
t");try{O==null||O.set(22,"\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u3092\u9001\u4FE1\u3057\u3066\u3044\u307E\u3059"),
O==null||O.ramp(58,"\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u3092\u9001\u4FE1\u3057\u3066\u3044\u307E\u3059");
const W=await apiFetch("/api/feedback",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.
stringify(v)}),X=W.ok?await W.clone().json().catch(()=>({})):{};O==null||O.set(W.ok?62:92,W.ok?"\u30D5\u30A3\u30FC\u30C9\
\u30D0\u30C3\u30AF\u3092\u53D7\u3051\u4ED8\u3051\u307E\u3057\u305F":"\u9001\u4FE1\u7D50\u679C\u3092\u78BA\u8A8D\u3057\u3066\u3044\u307E\u3059");
const se=si.files(),ue={count:se.length,saved:!0};W.ok&&ue.count&&(O==null||O.set(68,`\u753B\u50CF\u3092\u9001\u4FE1\u3057\u3066\u3044\u307E\u3059\uFF08${ue.
count}\u679A\uFF09`),O==null||O.ramp(90,`\u753B\u50CF\u3092\u9001\u4FE1\u3057\u3066\u3044\u307E\u3059\uFF08${ue.
count}\u679A\uFF09`),ue.saved=await ii(`/api/feedback/${X.public_id}/images`,se)),O==null||O.set(92,
"\u9001\u4FE1\u7D50\u679C\u3092\u78BA\u8A8D\u3057\u3066\u3044\u307E\u3059");const fe=W.ok&&X.public_id?
X:null;if(!(window.ActivityLog?await window.ActivityLog.reportFeedback(W,C,$,ue,fe?()=>Ti(fe.public_id):
null):W.ok)){b("error"),O==null||O.fail("\u9001\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F");return}
b("done"),O==null||O.done("\u9001\u4FE1\u3057\u307E\u3057\u305F"),get("fb-title").value="",get("fb-m\
essage").value="",si.clear(),A&&(A.checked=!1),_&&(_.checked=!0),hn()}catch{b("error"),O==null||O.fail(
"\u9001\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F"),showToast("\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u306E\u9001\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}};async function ai(m){if(!confirm(`\u3053\u306E\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u3092\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F
\u4E00\u7DD2\u306B\u9001\u4FE1\u3057\u305F\u64CD\u4F5C\u30ED\u30B0\u3068\u30C1\u30E3\u30C3\u30C8\u306E\u30B3\u30D4\u30FC\u3082\u524A\u9664\u3055\u308C\u307E\u3059\u3002`))
return;if(!(await apiFetch(`/api/feedback/${m}`,{method:"DELETE"})).ok){showToast("\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u3092\u524A\u9664\u3067\u304D\u307E\u305B\u3093\u3067\u3057\
\u305F","error",!0);return}showToast("\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u3092\u524A\u9664\u3057\u307E\u3057\u305F",
"success"),hn()}r(ai,"deleteFeedback");const Mi="\u4FDD\u5B58\u671F\u9593\u5185\u306E\u64CD\u4F5C\u30ED\u30B0\u3092\u4E00\u7DD2\u306B\u9001\u4FE1\u3059\u308B";
let Hn=[];function oi(m,f){const b=m.replies||[];return b.length?`<div class="fb-replies mt-2 space-\
y-2 border-l-2 border-gray-700 pl-2">${b.map(v=>{const _=v.role==="admin"?f&&v.author?`\u7BA1\u7406\u8005 (${v.
author})`:"\u7BA1\u7406\u8005":f?"\u9001\u4FE1\u8005":"\u3042\u306A\u305F",C=f?[v.log_file&&`\u64CD\u4F5C\u30ED\u30B0: ${v.
log_file}`,v.chat_file&&`\u30C1\u30E3\u30C3\u30C8\u306E\u30B3\u30D4\u30FC: ${v.chat_file}`,v.image_dir&&
`\u6DFB\u4ED8\u753B\u50CF\uFF08${v.image_count}\u679A\uFF09: ${v.image_dir}`]:[v.image_count&&`\u6DFB\u4ED8\u753B\u50CF:\
 ${v.image_count}\u679A`];return`<div class="text-[11px]"><div class="text-gray-400">${escapeHtml(_)}\
 / ${escapeHtml(v.created_at||"")}</div><div class="text-sm whitespace-pre-wrap ${v.role==="admin"?"\
text-green-300":"text-gray-200"}">${escapeHtml(v.message)}</div>${C.filter(Boolean).map(A=>`<div cla\
ss="${f?"text-amber-300":"text-gray-400"}">${escapeHtml(A)}</div>`).join("")}</div>`}).join("")}</di\
v>`:""}r(oi,"feedbackRepliesHtml");function ri(){return`<div class="fb-reply-form mt-2 space-y-2">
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
                            <span class="block text-xs font-bold text-white">${Mi}</span>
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
                </div>`}r(ri,"feedbackReplyFormHtml");function li(m,f){const b=f.querySelector(".fb-\
reply-form");if(!b)return;const v=b.querySelector(".fb-reply-logs"),_=b.querySelector(".fb-reply-log\
s-note"),C=!!(window.ActivityLog&&window.ActivityLog.canAttach());v.disabled=!C,_.textContent=C?"\u30C1\u30A7\u30C3\
\u30AF\u3057\u305F\u3068\u304D\u3060\u3051\u3001\u300C\u30ED\u30B0\u306E\u53CE\u96C6\u3092\u5F37\u5316\u300D\u3067\u8A18\u9332\u3057\u305F\u4FDD\u5B58\u671F\u9593\u5185\u306E\u30ED\u30B0\u3092\u8FD4\u4FE1\u3068\u4E00\u7DD2\u306B\u9001\u4FE1\u3057\u307E\u3059\u3002":
"\u300C\u30ED\u30B0\u306E\u53CE\u96C6\u3092\u5F37\u5316\u300D\u304C\u30AA\u30D5\u306E\u305F\u3081\u3001\u30ED\u30B0\u306F\u9001\u4FE1\u3067\u304D\u307E\u305B\u3093\u3002";
const A=ni(b.querySelector(".fb-reply-images-add"),b.querySelector(".fb-reply-images-input"),b.querySelector(
".fb-reply-images-list"));Hn.push(A);const $=b.querySelector(".fb-reply-send");$.onclick=async()=>{const O=b.
querySelector(".fb-reply-message").value.trim();if(!O){showToast("\u8FD4\u4FE1\u5185\u5BB9\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}const W={message:O,client:"web",version:window.CHAT_CONFIG&&window.CHAT_CONFIG.appVersion||
""},X=v.checked&&window.ActivityLog?window.ActivityLog.feedbackPayload():null;X&&(W.client_logs=X);const se=b.
querySelector(".fb-reply-chat").checked;if(se&&!currentThreadId){showToast("\u30B3\u30D4\u30FC\u3092\u9001\u4FE1\u3059\u308B\u30C1\u30E3\u30C3\u30C8\u304C\u958B\u304B\u308C\u3066\u3044\u307E\u305B\u3093",
"error",!0);return}se&&(W.chat_copy=window.ActivityLog?window.ActivityLog.chatCopyPayload(currentThreadId):
{client:"web",thread_id:String(currentThreadId)});const ue=A.files();$.disabled=!0;try{const fe=await apiFetch(
`/api/feedback/${m.public_id}/replies`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.
stringify(W)}),ne=await fe.json().catch(()=>({}));if(!fe.ok){showToast(ne.error||"\u8FD4\u4FE1\u3092\u9001\u4FE1\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F",
"error",!0);return}const he=!ue.length||await ii(`/api/feedback/${m.public_id}/replies/${ne.reply_id}\
/images`,ue),ae=[];if(X&&ne.logs_saved===!1&&ae.push("\u30ED\u30B0"),he||ae.push("\u753B\u50CF"),se&&
ne.chat_copy_saved!==!0&&ae.push("\u30C1\u30E3\u30C3\u30C8\u306E\u30B3\u30D4\u30FC"),ae.length)showToast(
`\u8FD4\u4FE1\u3092\u9001\u4FE1\u3057\u307E\u3057\u305F\uFF08${ae.join("\u3068")}\u306F\u4FDD\u5B58\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\uFF09`,
"error",!0);else{const Ee=["\u8FD4\u4FE1"];se&&Ee.push("\u30C1\u30E3\u30C3\u30C8\u306E\u30B3\u30D4\u30FC"),
X&&Ee.push(`\u4FDD\u5B58\u671F\u9593\u5185\u306E\u30ED\u30B0\uFF08${typeof ne.logs_count=="number"?ne.
logs_count:X.entries.length}\u4EF6\uFF09`),ue.length&&Ee.push(`\u753B\u50CF\uFF08${ue.length}\u679A\uFF09`),
showToast(Ee.join(Ee.length>2?"\u3001":"\u3068")+"\u3092\u9001\u4FE1\u3057\u307E\u3057\u305F","succe\
ss")}hn()}finally{$.disabled=!1}}}r(li,"bindFeedbackReply");function ci(){const m=get("fb-admin-stat\
us-filter").value;let f=0;get("fb-admin-list").querySelectorAll("[data-feedback-status]").forEach(b=>{
const v=m==="all"||(m==="unresolved"?["new","in_review","replied"].includes(b.dataset.feedbackStatus):
b.dataset.feedbackStatus===m);b.hidden=!v,v&&f++}),get("fb-admin-empty").classList.toggle("hidden",f!==
0)}r(ci,"filterAdminFeedback"),get("fb-admin-status-filter").onchange=ci;async function hn(){Hn.forEach(
C=>C.clear()),Hn=[];const f=await(await apiFetch("/api/feedback?all=1")).json(),b=get("fb-list");b.innerHTML=
"",(f.items||[]).filter(C=>!f.is_admin||C.user_id===void 0||C.user_id===null||!0).forEach(C=>{if(f.is_admin)
return;const A=document.createElement("div");A.className="p-2 rounded border border-gray-700 bg-gray\
-800/50",C.public_id&&(A.dataset.feedbackId=String(C.public_id)),A.innerHTML=`<div class="text-[11px\
] text-gray-400">ID: <span class="select-all font-mono">${escapeHtml(C.public_id||"")}</span> / ${C.
created_at}</div><div class="font-bold text-sm">${escapeHtml(C.title||"No Title")}</div><div class="\
text-sm whitespace-pre-wrap">${escapeHtml(C.message)}</div><div class="text-[11px] text-gray-400 mt-\
1">Status: ${escapeHtml(C.status==="resolved_unreleased"?"resolved\uFF08non-released\uFF09":C.status)}\
</div>${C.image_count?`<div class="text-[11px] text-gray-400 mt-1">\u6DFB\u4ED8\u753B\u50CF: ${C.image_count}\
\u679A</div>`:""}${oi(C,!1)}${ri()}<div class="mt-2"><button type="button" class="fb-delete bg-red-7\
00 hover:bg-red-600 text-white px-2 py-1 rounded text-[10px]">\u524A\u9664</button></div>`,A.querySelector(
".fb-delete").onclick=()=>ai(C.public_id),li(C,A),b.appendChild(A)});const v=get("fb-admin-panel"),_=get(
"fb-admin-list");f.is_admin?(v.classList.remove("hidden"),_.innerHTML="",(f.items||[]).forEach(C=>{const A=document.
createElement("div");A.className="p-2 rounded border border-gray-700 bg-gray-800/50 space-y-2",A.dataset.
feedbackStatus=C.status||"new",C.public_id&&(A.dataset.feedbackId=String(C.public_id)),A.innerHTML=`\

                            <div class="text-[11px] text-gray-400">ID: <span class="select-all font-\
mono">${escapeHtml(C.public_id||"")}</span> / ${C.agent_name?`agent:${escapeHtml(C.agent_name)}`:`us\
er:${C.user_id}`} / ${C.created_at}${C.handled_by?` / \u5BFE\u5FDC: ${escapeHtml(C.handled_by)}`:""}\
</div>
                            <div class="font-bold text-sm">${escapeHtml(C.title||"No Title")}</div>
                            <div class="text-sm whitespace-pre-wrap">${escapeHtml(C.message)}</div>
                            ${[C.log_file&&`\u64CD\u4F5C\u30ED\u30B0: ${C.log_file}`,C.chat_file&&`\u30C1\
\u30E3\u30C3\u30C8\u306E\u30B3\u30D4\u30FC: ${C.chat_file}`,C.image_dir&&`\u6DFB\u4ED8\u753B\u50CF\uFF08${C.
image_count}\u679A\uFF09: ${C.image_dir}`].filter(Boolean).map($=>`<div class="text-[11px] text-ambe\
r-300">${escapeHtml($)}</div>`).join("")}
                            <div class="flex items-center gap-2">
                                <select class="fb-status bg-gray-900 border border-gray-700 rounded \
px-2 py-1 text-xs text-white">
                                    <option value="new">new</option>
                                    <option value="in_review">in_review</option>
                                    <option value="replied">replied</option>
                                    <option value="rejected">rejected</option>
                                    <option value="resolved">resolved</option>
                                    <option value="resolved_unreleased">resolved\uFF08non-released\uFF09</opti\
on>
                                </select>
                                <button class="fb-save bg-blue-600 hover:bg-blue-500 text-white px-3\
 py-1 rounded text-xs">\u72B6\u614B\u3092\u4FDD\u5B58</button>
                                <button type="button" class="fb-delete bg-red-700 hover:bg-red-600 t\
ext-white px-3 py-1 rounded text-xs">\u524A\u9664</button>
                            </div>
                            ${oi(C,!0)}
                            ${ri()}
                        `,A.querySelector(".fb-status").value=C.status||"new",A.querySelector(".fb-s\
ave").onclick=async()=>{const $=A.querySelector(".fb-status").value;await apiFetch(`/api/feedback/${C.
public_id}/update`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({status:$})}),
hn()},A.querySelector(".fb-delete").onclick=()=>ai(C.public_id),li(C,A),_.appendChild(A)}),ci()):v.classList.
add("hidden")}if(r(hn,"loadFeedback"),window.setupTOTP=async()=>{const f=await(await apiFetch("/api/\
2fa/totp/setup",{method:"POST"})).json();get("totp-qr").src=f.qr_image,get("totp-secret-disp").innerText=
f.secret,get("totp-setup-area").classList.remove("hidden")},window.enableTOTP=async()=>{const m=get(
"totp-verify-code").value;if(!m)return;(await apiFetch("/api/2fa/totp/enable",{method:"POST",headers:{
"Content-Type":"application/json"},body:JSON.stringify({code:m})})).ok?(showToast("TOTP\u304C\u6709\u52B9\u306B\u306A\u308A\u307E\u3057\u305F",
"success"),get("totp-setup-area").classList.add("hidden"),get("totp-verify-code").value="",openSettingsModal()):
showToast("\u8A8D\u8A3C\u30B3\u30FC\u30C9\u304C\u6B63\u3057\u304F\u3042\u308A\u307E\u305B\u3093","er\
ror",!0)},window.registerWebAuthn=async()=>{const m=get("register-webauthn-btn"),f=get("webauthn-nam\
e"),b=f?String(f.value||"").trim():"";try{m&&(m.disabled=!0);const v=await apiFetch("/api/2fa/webaut\
hn/register/options",{method:"POST"}),_=await v.json();if(!v.ok){showToast(_.error||"\u30D1\u30B9\u30AD\u30FC\u767B\u9332\u306E\u6E96\u5099\u306B\u5931\u6557\u3057\u307E\u3057\
\u305F","error",!0);return}const A=await(await ensureWebAuthnJson()).create({publicKey:_}),$=await apiFetch(
"/api/2fa/webauthn/register/verify",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.
stringify(Object.assign({},A,{name:b}))}),O=await $.json().catch(()=>({}));$.ok?(f&&(f.value=""),showToast(
"\u30D1\u30B9\u30AD\u30FC\u3092\u767B\u9332\u3057\u307E\u3057\u305F","success"),openSettingsModal()):
showToast(O.error||"\u30D1\u30B9\u30AD\u30FC\u767B\u9332\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}catch(v){showToast(`WebAuthn Error: ${v}`,"error",!0)}finally{m&&(m.disabled=!1)}},window.
removeWebAuthnCredential=async m=>{if(!m||!confirm("\u3053\u306E\u30D1\u30B9\u30AD\u30FC\u3092\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F"))
return;const f=await apiFetch("/api/2fa/webauthn/remove",{method:"POST",headers:{"Content-Type":"app\
lication/json"},body:JSON.stringify({id:m})}),b=await f.json().catch(()=>({}));if(f.ok){showToast("\u30D1\
\u30B9\u30AD\u30FC\u3092\u524A\u9664\u3057\u307E\u3057\u305F","success"),openSettingsModal();return}
showToast(b.error||"\u30D1\u30B9\u30AD\u30FC\u524A\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)},get("delete-account-btn")&&(get("delete-account-btn").onclick=async()=>{if(!confirm(`\u672C\u5F53\
\u306B\u30A2\u30AB\u30A6\u30F3\u30C8\u3092\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F
\u3053\u306E\u64CD\u4F5C\u306F\u53D6\u308A\u6D88\u305B\u307E\u305B\u3093\u3002`))return;let m;try{m=
await apiFetch(CHAT_CONFIG.urls.deleteAccount,{method:"POST"})}catch{showToast("\u901A\u4FE1\u30A8\u30E9\u30FC\u304C\u767A\u751F\u3057\u307E\u3057\u305F\u3002\u6642\u9593\u3092\u304A\u3044\u3066\u518D\
\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044\u3002","error",!0);return}if(m.ok){location.href="/";
return}let f={};try{f=await m.json()}catch{}if(f&&f.error==="turnstile_required"){showToast("\u30A2\u30AB\u30A6\u30F3\u30C8\u3092\u524A\
\u9664\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\u3002\u3057\u3070\u3089\u304F\u5F85\u3063\u3066\u304B\u3089\u518D\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044\u3002",
"error",!0);return}showToast(f.error||"\u30A2\u30AB\u30A6\u30F3\u30C8\u3092\u524A\u9664\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\u3002\u6642\u9593\u3092\u304A\u3044\u3066\u518D\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044\u3002",
"error",!0)}),get("prompt-input").onkeydown=m=>{if(m.isComposing)return;const f=get("prompt-input");
if(slashSuggestionsVisible){const b=get("slash-command-suggestions");if(m.key==="ArrowDown"){m.preventDefault(),
slashSelectedIndex=Math.min(slashSelectedIndex+1,visibleSlashCommands(lastSlashFilter||"").length-1),
showSlashCommandSuggestions(slashCommandSuggestionFilter(extractSlashCommandToken(f.value),f.value));
return}if(m.key==="ArrowUp"){m.preventDefault(),slashSelectedIndex=Math.max(slashSelectedIndex-1,0),
showSlashCommandSuggestions(slashCommandSuggestionFilter(extractSlashCommandToken(f.value),f.value));
return}if(m.key==="Enter"){m.preventDefault();const v=visibleSlashCommands(slashCommandSuggestionFilter(
extractSlashCommandToken(f.value),f.value));v[slashSelectedIndex]?selectSlashCommand(v[slashSelectedIndex].
id):v.length>0&&selectSlashCommand(v[0].id);return}if(m.key==="Escape"){m.preventDefault(),hideSlashCommandSuggestions();
return}}if(skillSuggestionsVisible){const b=f.value.trim();if(m.key==="ArrowDown"){m.preventDefault(),
skillSelectedIndex=skillSelectedIndex+1,showSkillSuggestions(b.substring(1));return}if(m.key==="Arro\
wUp"){m.preventDefault(),skillSelectedIndex=Math.max(skillSelectedIndex-1,0),showSkillSuggestions(b.
substring(1));return}if(m.key==="Enter"){m.preventDefault();const v=b.substring(1).toLowerCase(),_=loadedSkills.
filter(C=>C.name.toLowerCase().includes(v)||C.description&&C.description.toLowerCase().includes(v));
_[skillSelectedIndex]?selectSkillSuggestion(_[skillSelectedIndex]):_.length>0&&selectSkillSuggestion(
_[0]);return}if(m.key==="Escape"){m.preventDefault(),hideSkillSuggestions();return}}if(m.key==="Esca\
pe"&&pendingSlashCommand){m.preventDefault(),hidePendingSlashCommandIndicator();return}m.key==="Arro\
wUp"&&(f.selectionStart===0||m.ctrlKey)?promptHistory.length>0&&(historyIndex===-1&&(tempPrompt=f.value),
historyIndex<promptHistory.length-1&&(m.preventDefault(),historyIndex++,f.value=promptHistory[historyIndex],
f.dispatchEvent(new Event("input")))):m.key==="ArrowDown"&&(f.selectionEnd===f.value.length||m.ctrlKey)&&
historyIndex>-1&&(m.preventDefault(),historyIndex--,historyIndex===-1?f.value=tempPrompt:f.value=promptHistory[historyIndex],
f.dispatchEvent(new Event("input"))),enterToSend?m.key==="Enter"&&!m.shiftKey&&(m.preventDefault(),sendMessage()):
(m.metaKey||m.ctrlKey)&&m.key==="Enter"&&(m.preventDefault(),sendMessage())},get("prompt-input")&&(get(
"prompt-input").addEventListener("input",function(){this.style.height="auto",this.style.height=this.
scrollHeight+"px",schedulePromptTokenEstimate(),codingModeEnabled&&syncCodingModeUi(!0,{persist:!1});
const m=this.value.trim();if(pendingSlashCommand)skillSuggestionsVisible&&hideSkillSuggestions(),slashSuggestionsVisible&&
hideSlashCommandSuggestions(),lastSlashFilter=null;else if(m.startsWith("@")){const f=m.substring(1);
showSkillSuggestions(f),slashSuggestionsVisible&&hideSlashCommandSuggestions(),lastSlashFilter=null}else if(m.
startsWith("/")){const f=slashCommandSuggestionFilter(extractSlashCommandToken(m),this.value);(!slashSuggestionsVisible||
f!==lastSlashFilter)&&(lastSlashFilter=f,showSlashCommandSuggestions(f)),skillSuggestionsVisible&&hideSkillSuggestions()}else
skillSuggestionsVisible&&hideSkillSuggestions(),slashSuggestionsVisible&&hideSlashCommandSuggestions(),
lastSlashFilter=null}),get("prompt-input").addEventListener("blur",()=>{setTimeout(()=>{slashSuggestionsVisible&&
hideSlashCommandSuggestions(),skillSuggestionsVisible&&hideSkillSuggestions()},150)})),get("cancel-e\
dit-btn")&&(get("cancel-edit-btn").onclick=cancelEdit),updatePromptPlaceholder(),aiSettingsConversation.
length>0&&(pendingSlashCommand="settings",showPendingSlashCommandIndicator("settings")),get("search-\
box")&&(get("search-box").addEventListener("input",m=>{const f=get("search-box");if(f&&isUserInitiatedSearchInput(
m))markThreadSearchUserEdited(f);else if(f&&!f.dataset.userEdited){discardAutofilledThreadSearch("cl\
eared-autofill-search-box-input");return}if(isSettingsModalOpen()){snapshotSidebarHistory("ignore-se\
arch-input-settings-open");return}clearTimeout(searchTimeout),searchTimeout=setTimeout(()=>{loadThreads(
!1)},300)}),hardenThreadSearchInputs()),get("mobile-new-chat-btn")&&(get("mobile-new-chat-btn").onclick=
()=>startNewChat()),get("sts-mic-btn")&&(get("sts-mic-btn").onclick=()=>{isStsModel()&&get("mic-btn").
click()}),get("sts-cancel-btn")&&(get("sts-cancel-btn").onclick=()=>{isStsModel()&&ji()}),get("promp\
t-input")&&get("prompt-input").addEventListener("paste",async m=>{const f=(m.clipboardData||window.clipboardData).
items,b=[];for(let v=0;v<f.length;v++)if(f[v].kind==="file"){const _=f[v].getAsFile();_&&b.push(_)}b.
length>0&&(m.preventDefault(),await handleFiles(b,{openModal:!1}))}),get("rich-paste-btn")&&(get("ri\
ch-paste-btn").onclick=()=>openRichPasteModal()),get("rich-paste-modal-close")&&(get("rich-paste-mod\
al-close").onclick=()=>closeRichPasteModal()),get("rich-paste-close-btn")&&(get("rich-paste-close-bt\
n").onclick=()=>closeRichPasteModal()),get("rich-paste-focus-btn")&&(get("rich-paste-focus-btn").onclick=
()=>focusRichPasteEditor()),get("rich-paste-clear-btn")&&(get("rich-paste-clear-btn").onclick=()=>clearRichPasteEditor(
!0)),get("rich-paste-preview-btn")&&(get("rich-paste-preview-btn").onclick=()=>openRichPastePreviewTab()),
get("rich-paste-send-btn")&&(get("rich-paste-send-btn").onclick=()=>sendRichPasteToModel()),get("ric\
h-paste-send-server-btn")&&(get("rich-paste-send-server-btn").onclick=()=>sendRichPasteToModel({serverSide:!0})),
get("rich-paste-import-btn")&&(get("rich-paste-import-btn").onclick=async()=>{try{await readClipboardRichContent()||
showToast("\u30AF\u30EA\u30C3\u30D7\u30DC\u30FC\u30C9\u306B\u30EA\u30C3\u30C1\u30C6\u30AD\u30B9\u30C8\u304C\u898B\u3064\u304B\u308A\u307E\u305B\u3093\u3067\u3057\u305F\u3002Ctrl+V \u3067\u8CBC\u308A\u4ED8\u3051\u3066\u304F\u3060\u3055\u3044\u3002",
"warning",!0)}catch(m){const f=m&&m.message?m.message:"\u30AF\u30EA\u30C3\u30D7\u30DC\u30FC\u30C9\u306E\u53D6\u308A\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F";
showToast(f,"error",!0)}}),get("rich-paste-prompt")&&get("rich-paste-prompt").addEventListener("inpu\
t",()=>{richPastePromptPreferenceSyncing||queueRichPastePromptPreferenceSave()}),get("rich-paste-use\
-default")&&get("rich-paste-use-default").addEventListener("change",()=>{richPastePromptPreferenceSyncing||
queueRichPastePromptPreferenceSave()}),get("rich-paste-capture")){const m=get("rich-paste-capture");
m.addEventListener("paste",async f=>{const b=f.clipboardData||window.clipboardData;if(b){f.preventDefault();
try{await ingestRichPasteClipboardData(b)||showToast("\u30AF\u30EA\u30C3\u30D7\u30DC\u30FC\u30C9\u306B\u8CBC\u308A\u4ED8\u3051\u53EF\u80FD\u306A\u5185\u5BB9\u304C\u3042\u308A\u307E\u305B\u3093\u3067\u3057\u305F",
"warning",!0),updateRichPasteStatus()}catch{showToast("\u8CBC\u308A\u4ED8\u3051\u306E\u53D6\u308A\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}}}),m.addEventListener("input",()=>{m.value=""})}get("chat-container").addEventListener(
"click",m=>{const f=m.target.closest("img.chat-image"),b=f?f.dataset.viewerSrc||f.currentSrc||f.src:
"";f&&b&&(m.preventDefault(),openImageViewer(b,".chat-image",f))});const bn=document.querySelector("\
.viewer-content");bn&&(bn.addEventListener("touchstart",onViewerTouchStart,{passive:!1}),bn.addEventListener(
"touchmove",onViewerTouchMove,{passive:!1}),bn.addEventListener("touchend",onViewerTouchEnd),bn.addEventListener(
"touchcancel",onViewerTouchEnd)),get("image-viewer").addEventListener("click",m=>{if(suppressViewerCloseClick){
suppressViewerCloseClick=!1;return}(m.target.id==="image-viewer"||m.target.classList.contains("viewe\
r-content"))&&closeImageViewer()}),get("file-viewer").addEventListener("click",m=>{m.target.id==="fi\
le-viewer"&&closeFileViewer()}),document.addEventListener("keydown",m=>{m.key==="Escape"&&closeImageViewer()});
let Mt,Mn=[],qn=!1,Ln=null,dn=null,tn=null,yn=null,Un=0,An=!1,vn=null,un=null,Kt=null,wn=null,En=null,
nn=null,$n=null,Pn=null;function di(){const m=get("mic-waveform");if(!m)return[];if(Array.isArray($n)&&
$n.length)return $n;m.innerHTML="";const f=[];for(let b=0;b<24;b++){const v=document.createElement("\
span");v.className="block rounded-full",v.style.background="rgba(252, 165, 165, 0.92)",v.style.width=
"2px",v.style.transition="height 75ms linear, opacity 75ms linear",v.style.height="2px",v.style.opacity=
"0.4",f.push(v),m.appendChild(v)}return $n=f,f}r(di,"ensureMicWaveformBars");function sn(m,f="hidden"){
const b=get("mic-recording-indicator"),v=get("mic-recording-text");if(b){if(Pn&&(clearTimeout(Pn),Pn=
null),f==="hidden"){b.classList.add("hidden");return}v&&m&&(v.innerText=m),b.classList.remove("hidde\
n"),f==="recording"?b.style.color="rgb(252 165 165)":f==="processing"?b.style.color="rgb(253 224 71)":
b.style.color="rgb(209 213 219)"}}r(sn,"setMicRecordingIndicator");function ui(){di().forEach(f=>{f.
style.height="2px",f.style.opacity="0.35"})}r(ui,"resetMicWaveformBars");function pn(){if(En&&(cancelAnimationFrame(
En),En=null),wn){try{wn.disconnect()}catch{}wn=null}if(un){try{un.close()}catch{}un=null}Kt=null,nn=
null,ui()}r(pn,"stopMicWaveform");function Li(m){pn();const f=di();if(!f.length)return;const b=window.
AudioContext||window.webkitAudioContext;if(!b)return;try{un=new b,Kt=un.createAnalyser(),Kt.fftSize=
256,Kt.smoothingTimeConstant=0,wn=un.createMediaStreamSource(m),wn.connect(Kt),nn=new Uint8Array(Kt.
frequencyBinCount)}catch{pn();return}const v=r(()=>{if(!Kt||!nn)return;Kt.getByteFrequencyData(nn);const _=Math.
max(1,Math.floor(nn.length/f.length));for(let C=0;C<f.length;C++){const $=(nn[Math.min(nn.length-1,C*
_)]||0)/255,O=Math.max(2,Math.round(2+$*10));f[C].style.height=`${O}px`,f[C].style.opacity=`${.35+$*
.65}`}En=requestAnimationFrame(v)},"render");v()}r(Li,"startMicWaveform");function In(){if(Ln&&(clearInterval(
Ln),Ln=null),yn){try{yn.disconnect()}catch{}yn=null}if(dn){try{dn.close()}catch{}dn=null}tn=null}r(In,
"stopSilenceMonitor");function Ai(m){if(!isStsModel()||!stsOpt("sts-auto-send"))return;In();const f=window.
AudioContext||window.webkitAudioContext;if(!f)return;dn=new f,tn=dn.createAnalyser(),tn.fftSize=2048,
yn=dn.createMediaStreamSource(m),yn.connect(tn);const b=new Uint8Array(tn.fftSize),v=getStsSilenceMs(),
_=.02;Un=0,An=!1,Ln=setInterval(()=>{if(!tn)return;tn.getByteTimeDomainData(b);let C=0;for(let $=0;$<
b.length;$++){const O=(b[$]-128)/128;C+=O*O}if(Math.sqrt(C/b.length)>_){An||(An=!0),Un=Date.now();return}
An&&Date.now()-Un>v&&Mt&&Mt.state==="recording"&&Mt.stop()},200)}r(Ai,"startSilenceMonitor");const zn=class zn{constructor(f=24e3){
const b=window.AudioContext||window.webkitAudioContext;this.ctx=new b({sampleRate:f}),this.nextStartTime=
0,this.bufferDelay=.1,this.started=!1}async addChunk(f){if(!this.ctx)return;const b=atob(f),v=new Uint8Array(
b.length);for(let W=0;W<b.length;W++)v[W]=b.charCodeAt(W);const _=new Int16Array(v.buffer),C=new Float32Array(
_.length);for(let W=0;W<_.length;W++)C[W]=_[W]/32768;const A=this.ctx.createBuffer(1,C.length,this.ctx.
sampleRate);A.getChannelData(0).set(C),this.ctx.state==="suspended"&&await this.ctx.resume();const $=this.
ctx.createBufferSource();$.buffer=A,$.connect(this.ctx.destination),this.started||(this.nextStartTime=
this.ctx.currentTime+this.bufferDelay,this.started=!0);const O=Math.max(this.ctx.currentTime,this.nextStartTime);
$.start(O),this.nextStartTime=O+A.duration}stop(){this.ctx&&(this.ctx.close(),this.ctx=null)}};r(zn,
"RealTimeAudioPlayer");let xn=zn;const Vn=class Vn{constructor(){this.active=!1,this.capturing=!1,this.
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
"warning",!0);return}if(!currentThreadId)try{const C=await(await apiFetch(CHAT_CONFIG.urls.handleThreads,
{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({is_temporary:temporaryChatEnabled})})).
json();currentThreadId=C.id!==null&&C.id!==void 0?String(C.id):C.id,setTemporaryChatUiState(!!(C&&C.
is_temporary)),setCurrentChatHeaderTitle(C&&C.title),applyTemporaryChatRuntimeMeta(C||{}),ensureTemporaryChatHeartbeat(
!0),history.pushState({},"","/c/"+C.id),get("welcome-screen").classList.add("hidden")}catch(_){showToast(
"\u30B9\u30EC\u30C3\u30C9\u306E\u4F5C\u6210\u306B\u5931\u6557\u3057\u307E\u3057\u305F: "+_.message,"\
error",!0);return}const b={model:f,thread_id:currentThreadId,voice:get("sts-voice")?get("sts-voice").
value:"",speed:get("sts-speed")?get("sts-speed").value:"",rate_in:get("sts-rate-in")?get("sts-rate-i\
n").value:"",rate_out:get("sts-rate-out")?get("sts-rate-out").value:"",thinking_level:get("sts-think\
ing-level")?get("sts-thinking-level").value:"",include_thoughts:get("sts-include-thoughts")?get("sts\
-include-thoughts").checked:!1,reasoning_effort:get("sts-reasoning-effort")?get("sts-reasoning-effor\
t").value:"",target_lang:(isGeminiLiveTranslateModel()||f==="gpt-realtime-translate")&&get("sts-targ\
et-lang")?get("sts-target-lang").value:""};isXaiLiveTranscribeModel()&&get("sts-custom-vocab")&&(b.custom_vocabulary=
get("sts-custom-vocab").value.split(/[,、\n]/)),isGeminiLiveTranscribeModel()&&(b.transcription_mode=
get("sts-transcribe-mode")?get("sts-transcribe-mode").value:"VERBATIM",b.custom_vocabulary=get("sts-\
custom-vocab")?get("sts-custom-vocab").value.split(/[,、\n]/).map(_=>_.trim()).filter(Boolean).slice(
0,1e3):[]),this.saved=!1,this.userTranscript="",this.assistantTranscript="",this.assistantThought="",
this.responseDoneCount=0,this.lastAudioAt=0,this.streamError=null,this.rtPlayer=null,this.audioQueue=
[],this.audioFlush=null,this.assistantAudioChunks=[],this.assistantAudioBytes=0,this.userAudioChunks=
[],this.userTurnBreak=!1,this.assistantTurnBreak=!1,setStsStatus("\u63A5\u7D9A\u4E2D...",!0);let v=!1;
if(isGeminiLiveModel()&&(v=await this._tryStartDirect(b)),!v){try{const _=await apiFetch("/api/realt\
ime/start",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(b)}),C=await _.
json().catch(()=>({}));if(!_.ok)throw new Error(C.error||"\u30BB\u30C3\u30B7\u30E7\u30F3\u958B\u59CB\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
this.sessionId=C.session_id,this.rateIn=C.rate_in||this.rateIn,this.rateOut=C.rate_out||this.rateOut}catch(_){
setStsStatus("\u63A5\u7D9A\u30A8\u30E9\u30FC",!1),showToast("\u30EA\u30A2\u30EB\u30BF\u30A4\u30E0\u30BB\u30C3\u30B7\u30E7\u30F3\u3092\u958B\u59CB\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F: "+
_.message,"error",!0);return}this.abortCtrl=new AbortController,this._openStream()}this.active=!0,this.
capturing=!0;try{await this._startCapture()}catch(_){setStsStatus("\u30DE\u30A4\u30AF\u30A8\u30E9\u30FC",
!1),showToast("\u30DE\u30A4\u30AF\u3092\u5229\u7528\u3067\u304D\u307E\u305B\u3093: "+_.message,"erro\
r",!0),this._cancel();return}get("mic-btn").classList.remove("bg-gray-700"),get("mic-btn").classList.
add("bg-red-600","animate-pulse"),setStsStatus("\u8A71\u3057\u3066\u304F\u3060\u3055\u3044...",!0)}_buildDirectSetup(f){
const b=f.model,v=this.directTranscribe,_=this.directTranslate,C={responseModalities:v?["TEXT"]:["AU\
DIO"]},A={model:"models/"+b,generationConfig:C,sessionResumption:{}};return v?(A.inputAudioTranscription=
{mode:f.transcription_mode||"VERBATIM",languageCodes:[]},f.custom_vocabulary&&f.custom_vocabulary.length&&
(A.inputAudioTranscription.customVocabulary=f.custom_vocabulary)):(A.inputAudioTranscription={},A.outputAudioTranscription=
{},_?C.translationConfig={targetLanguageCode:normalizeGeminiTargetLang(f.target_lang),echoTargetLanguage:!1}:
f.voice&&(C.speechConfig={voiceConfig:{prebuiltVoiceConfig:{voiceName:f.voice}}}),this.directThinking&&
f.thinking_level&&(C.thinkingConfig={thinkingLevel:f.thinking_level,includeThoughts:!!f.include_thoughts})),
{setup:A}}async _tryStartDirect(f){let b=null;this.directModel=f.model,this.directTranscribe=isGeminiLiveTranscribeModel(),
this.directTranslate=isGeminiLiveTranslateModel(),this.directThinking=isGeminiLiveThinkingModel();const v={
model:f.model};this.directTranscribe?(v.transcription_mode=f.transcription_mode||"VERBATIM",v.custom_vocabulary=
f.custom_vocabulary||[]):(v.voice=f.voice,v.thinking_level=f.thinking_level,v.include_thoughts=f.include_thoughts,
v.target_lang=f.target_lang);try{const _=await apiFetch("/api/gemini/session",{method:"POST",headers:{
"Content-Type":"application/json"},body:JSON.stringify(v)}),C=await _.json().catch(()=>({}));if(!_.ok||
!C.direct||!C.token)return C.reason!=="vertex_ai"&&console.warn("Gemini Live: browser-direct unavail\
able, using the server session",C.reason||C.error||_.status),!1;b=C}catch(_){return console.warn("Ge\
mini Live: token request failed, using the server session",_),!1}this.rateIn=b.rate_in||16e3,this.rateOut=
b.rate_out||24e3,this.directUrl=b.url,this.directToken=b.token,this.directExpiresAt=Date.parse(b.expires_at||
"")||0,this.directSetup=this._buildDirectSetup(f),this.transcriptionMode=(f.transcription_mode||"VER\
BATIM").toUpperCase(),this.resumeHandle=null,this.directResumes=0,this.goAwayNotified=!1,this.usageMetadata=
null,this.directStartedAt=Date.now();try{return await this._connectDirect(),!0}catch(_){if(console.warn(
"Gemini Live: direct connection failed, using the server session",_),this.direct=!1,this.directSetup=
null,this.ws){try{this.ws.close()}catch{}this.ws=null}return this.rateIn=24e3,this.rateOut=24e3,!1}}_connectDirect(){
return new Promise((f,b)=>{let v=!1;const _=r($=>{v||(v=!0,clearTimeout(C),$?b($):f())},"finish"),C=setTimeout(
()=>_(new Error("\u63A5\u7D9A\u304C\u30BF\u30A4\u30E0\u30A2\u30A6\u30C8\u3057\u307E\u3057\u305F")),12e3);
let A;try{A=new WebSocket(this.directUrl+"?access_token="+encodeURIComponent(this.directToken))}catch($){
_($);return}this.ws=A,this.direct=!0,this.directReady=_,A.binaryType="arraybuffer",A.onopen=()=>{if(this.
ws!==A)return;const $=JSON.parse(JSON.stringify(this.directSetup));this.resumeHandle&&($.setup.sessionResumption=
{handle:this.resumeHandle});try{A.send(JSON.stringify($))}catch(O){_(O)}},A.onmessage=$=>{this.ws===
A&&this._handleDirectMessage($)},A.onerror=()=>_(new Error("\u63A5\u7D9A\u306B\u5931\u6557\u3057\u307E\u3057\u305F")),
A.onclose=$=>{this.ws===A&&this._directClosed($)}})}_handleDirectMessage(f){let b=null;try{b=JSON.parse(
typeof f.data=="string"?f.data:new TextDecoder().decode(f.data))}catch{return}if(b.setupComplete!==void 0){
const $=this.directReady;this.directReady=null,$&&$()}const v=b.usageMetadata||b.usage_metadata;v&&typeof v==
"object"&&(this.usageMetadata=v);const _=b.serverContent;if(_){if(_.modelTurn&&(_.modelTurn.parts||[]).
forEach($=>{const O=$.inlineData||{};O.data&&this._playDirectAudio(O.data),$.text&&($.thought?this.assistantThought+=
$.text:this.directTranscribe||this._appendDirectAssistant($.text))}),_.outputTranscription&&_.outputTranscription.
text&&this._appendDirectAssistant(_.outputTranscription.text),_.inputTranscription&&_.inputTranscription.
text){const $=String(_.inputTranscription.text);this.directTranscribe&&this.transcriptionMode==="SMA\
RT"?this.userTranscript=$:this.userTranscript+=(this.userTurnBreak&&this.userTranscript?`
`:"")+$,this.userTurnBreak=!1,window.VoiceStudio&&window.VoiceStudio.log("user",this.userTranscript)}
_.turnComplete&&(this.userTurnBreak=!0,this.assistantTurnBreak=!0,this.responseDoneCount+=1)}const C=b.
interactionStatus||b.serverContent&&b.serverContent.interactionStatus;if(C){const $=String(C).toUpperCase();
setStsStatus($==="IN_PROGRESS"?"\u8003\u3048\u4E2D...":"\u8A71\u3057\u3066\u304F\u3060\u3055\u3044...",
!0),$==="IDLE"&&(this.responseDoneCount+=1)}const A=b.sessionResumptionUpdate;A&&A.resumable&&A.newHandle&&
(this.resumeHandle=A.newHandle),b.goAway&&!this.goAwayNotified&&(this.goAwayNotified=!0,showToast("G\
emini Live\u306E\u30BB\u30C3\u30B7\u30E7\u30F3\u4E0A\u9650\u304C\u8FD1\u3065\u3044\u3066\u3044\u307E\u3059\u3002\u307E\u3082\u306A\u304F\u81EA\u52D5\u3067\u7D42\u4E86\u3057\u307E\u3059\u3002",
"warning",!0)),b.error&&(this.streamError=b.error&&b.error.message||"Gemini Live \u30A8\u30E9\u30FC",
setStsStatus("\u30A8\u30E9\u30FC",!1))}_appendDirectAssistant(f){f&&(this.assistantTurnBreak&&this.assistantTranscript&&
!this.assistantTranscript.endsWith(`
`)&&(f=`
`+f),this.assistantTurnBreak=!1,this.assistantTranscript+=f,window.VoiceStudio&&window.VoiceStudio.log(
"assistant",this.assistantTranscript))}_playDirectAudio(f){this.lastAudioAt=Date.now();const b=atob(
f),v=new Uint8Array(b.length);for(let _=0;_<b.length;_++)v[_]=b.charCodeAt(_);this.assistantAudioBytes+
v.length<=20*1024*1024&&(this.assistantAudioChunks.push(v),this.assistantAudioBytes+=v.length),stsOpt(
"sts-auto-play")&&(this.rtPlayer||(this.rtPlayer=new xn(this.rateOut||24e3),an=this.rtPlayer),setStsStatus(
"\u518D\u751F\u4E2D...",!0),this.rtPlayer.addChunk(f))}_directClosed(f){const b=this.directReady;if(this.
directReady=null,b&&b(new Error("\u63A5\u7D9A\u304C\u7D42\u4E86\u3057\u307E\u3057\u305F")),this.ws=null,
!(!this.direct||!this.active||this.saved||this.stopping)){if(this.resumeHandle&&(!this.directExpiresAt||
Date.now()<this.directExpiresAt)&&this.directResumes<3){this.directResumes+=1,setStsStatus("\u518D\u63A5\u7D9A\u4E2D...",
!0),this._connectDirect().catch(()=>{this.streamError="Gemini Live \u306E\u518D\u63A5\u7D9A\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
this.stop()});return}f&&f.code&&f.code!==1e3&&(this.streamError="Gemini Live \u306E\u63A5\u7D9A\u304C\u7D42\u4E86\u3057\u307E\u3057\u305F"+
(f.reason?": "+f.reason:" (code "+f.code+")")),this.stop()}}_openStream(){const f="/api/realtime/str\
eam?session_id="+encodeURIComponent(this.sessionId),b=window.ProgressSpinner&&typeof window.ProgressSpinner.
manualRequestOptions=="function"?window.ProgressSpinner.manualRequestOptions({credentials:"include",
signal:this.abortCtrl.signal}):{credentials:"include",signal:this.abortCtrl.signal};fetch(f,b).then(
v=>{if(!v.ok)throw new Error("SSE stream failed ("+v.status+")");this.reader=v.body.getReader(),this.
_readLoop()}).catch(v=>{v&&v.name==="AbortError"||(this.streamError=v&&v.message?v.message:"\u30B9\u30C8\u30EA\u30FC\u30E0\u30A8\u30E9\u30FC",
this.active&&(setStsStatus("\u30B9\u30C8\u30EA\u30FC\u30E0\u30A8\u30E9\u30FC",!1),showToast("\u30EA\u30A2\u30EB\u30BF\u30A4\u30E0\u63A5\
\u7D9A\u304C\u5207\u65AD\u3055\u308C\u307E\u3057\u305F","error",!0)))})}async _readLoop(){const f=new TextDecoder;
let b="";try{for(;this.reader;){const{done:v,value:_}=await this.reader.read();if(v)break;b+=f.decode(
_,{stream:!0});let C;for(;(C=b.indexOf(`

`))>=0;){const A=b.slice(0,C);b=b.slice(C+2);for(const $ of A.split(`
`)){if(!$.startsWith("data: "))continue;let O=null;try{O=JSON.parse($.slice(6))}catch{continue}this.
_handleEvent(O)}}}}catch(v){if(v&&v.name==="AbortError")return;this.active&&(this.streamError=v&&v.message?
v.message:"\u30B9\u30C8\u30EA\u30FC\u30E0\u30A8\u30E9\u30FC")}finally{this.reader=null}}_handleEvent(f){
if(f)switch(f.type){case"audio":this.lastAudioAt=Date.now(),stsOpt("sts-auto-play")&&(this.rtPlayer||
(this.rtPlayer=new xn(this.rateOut||24e3),an=this.rtPlayer),setStsStatus("\u518D\u751F\u4E2D...",!0),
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
if(this.rtPlayer){try{this.rtPlayer.stop()}catch{}this.rtPlayer=null}an=null}_startCapture(){return navigator.
mediaDevices.getUserMedia(fi()).then(f=>{if(this.stream=f,this.direct&&window.MediaRecorder)try{this.
userAudioChunks=[];try{this.userRecorder=new MediaRecorder(f,{audioBitsPerSecond:32e3})}catch{this.userRecorder=
new MediaRecorder(f)}this.userRecorder.ondataavailable=$=>{$.data&&$.data.size&&this.userAudioChunks.
push($.data)},this.userRecorder.start(500)}catch{this.userRecorder=null}const b=this.rateIn||24e3,v=Ei(
f,b);this.audioCtx=v.ctx;const _=v.source,C=this.audioCtx.sampleRate,A=4096;this.processor=this.audioCtx.
createScriptProcessor(A,1,1),this.processor.onaudioprocess=$=>{if(!this.active||!this.capturing)return;
const O=$.inputBuffer.getChannelData(0),W=$i(O,C,b);!W||!W.byteLength||this._sendAudio(W)},_.connect(
this.processor),this.processor.connect(this.audioCtx.destination)})}_sendAudio(f){if(this.active){if(this.
direct){if(!this.ws||this.ws.readyState!==WebSocket.OPEN)return;try{this.ws.send(JSON.stringify({realtimeInput:{
audio:{data:pi(new Uint8Array(f)),mimeType:"audio/pcm;rate="+(this.rateIn||16e3)}}}))}catch{}return}
this.sessionId&&(this.audioQueue.push(new Uint8Array(f)),this.audioFlush||(this.audioFlush=this._flushAudio()))}}async _flushAudio(){
try{for(;this.audioQueue.length&&this.sessionId;){const f=this.audioQueue.splice(0,this.audioQueue.length),
b=f.reduce((O,W)=>O+W.byteLength,0),v=new Uint8Array(b);let _=0;f.forEach(O=>{v.set(O,_),_+=O.byteLength});
const C="/api/realtime/audio?session_id="+encodeURIComponent(this.sessionId),A={method:"POST",credentials:"\
include",headers:{"X-CSRF-Token":csrfToken,"Content-Type":"application/octet-stream"},body:v.buffer},
$=window.ProgressSpinner&&typeof window.ProgressSpinner.manualRequestOptions=="function"?window.ProgressSpinner.
manualRequestOptions(A):A;try{await fetch(C,$)}catch{}}}finally{this.audioFlush=null}}_stopCapture(){
if(this.capturing=!1,this.processor){try{this.processor.disconnect()}catch{}this.processor=null}if(this.
userRecorder){const f=this.userRecorder;this.userRecorder=null,this.userRecorderDone=new Promise(b=>{
let v=!1;const _=r(()=>{v||(v=!0,b())},"finish");f.addEventListener("stop",_,{once:!0});try{f.stop()}catch{
_()}setTimeout(_,1500)})}if(this.stream){try{this.stream.getTracks().forEach(f=>f.stop())}catch{}this.
stream=null}if(this.audioCtx){try{this.audioCtx.close()}catch{}this.audioCtx=null}In(),pn()}async stop(){
if(!this.active)return;if(this.active=!1,this.stopping=!0,this._stopCapture(),setStsStatus("\u5FDC\u7B54\u3092\u5F85\u3063\u3066\u3044\u307E\
\u3059...",!0),this.audioFlush)try{await this.audioFlush}catch{}if(this.direct){if(this.ws&&this.ws.
readyState===WebSocket.OPEN)try{this.ws.send(JSON.stringify({realtimeInput:{audioStreamEnd:!0}}))}catch{}}else
try{await apiFetch("/api/realtime/commit",{method:"POST",headers:{"Content-Type":"application/json"},
body:JSON.stringify({session_id:this.sessionId})})}catch{}const f=Date.now(),b=this.responseDoneCount;
let v=this.lastAudioAt;for(;Date.now()-f<2e4&&!(this.responseDoneCount>b||(this.lastAudioAt>v&&(v=this.
lastAudioAt),!this.speechActive&&Date.now()-f>2e3&&Date.now()-v>2500));)await new Promise(_=>setTimeout(
_,250));await this._save()}async _save(){if(!this.saved){this.saved=!0,this.saving=!0;try{if(this.direct)
await this._postDirectSave();else{const f=await apiFetch("/api/realtime/save",{method:"POST",headers:{
"Content-Type":"application/json"},body:JSON.stringify({session_id:this.sessionId,thread_id:currentThreadId})}),
b=await f.json().catch(()=>({}));if(!f.ok)throw new Error(b.error||"\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
b.thread_id&&!currentThreadId&&(currentThreadId=String(b.thread_id))}if(this.streamError)setStsStatus(
"\u30A8\u30E9\u30FC",!1),showToast("\u30EA\u30A2\u30EB\u30BF\u30A4\u30E0\u4F1A\u8A71\u3067\u30A8\u30E9\u30FC\u304C\u767A\u751F\u3057\u307E\u3057\u305F: "+
this.streamError,"error",!0);else{setStsStatus("\u4FDD\u5B58\u3057\u307E\u3057\u305F",!1),setTimeout(
()=>setStsStatus("Tap to speak",!1),1200);try{await loadMessages(currentThreadId)}catch{}}}catch(f){
setStsStatus("\u4FDD\u5B58\u30A8\u30E9\u30FC",!1),showToast("\u97F3\u58F0\u4F1A\u8A71\u306E\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F: "+
(f&&f.message?f.message:f),"error",!0)}finally{this.saving=!1,this.stopping=!1,this._cleanup()}}}async _postDirectSave(){
let f="";if(this.assistantAudioChunks.length){const C=this.assistantAudioChunks.reduce((O,W)=>O+W.byteLength,
0),A=new Uint8Array(C);let $=0;this.assistantAudioChunks.forEach(O=>{A.set(O,$),$+=O.byteLength}),f=
pi(A)}if(this.userRecorderDone)try{await this.userRecorderDone}catch{}const b=this.userAudioChunks.length?
await Pi(new Blob(this.userAudioChunks)):"",v=await apiFetch("/api/gemini/save_sts",{method:"POST",headers:{
"Content-Type":"application/json"},body:JSON.stringify({thread_id:currentThreadId,model:this.directModel||
get("model-select").value,user_text:this.userTranscript,assistant_text:this.assistantTranscript,assistant_thought:this.
assistantThought,audio_base64:f,user_audio_base64:b,usage_metadata:this.usageMetadata||null,duration_ms:this.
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
Vn,"RealtimeVoiceSession");let Gn=Vn;function Ei(m,f){const b=window.AudioContext||window.webkitAudioContext;
if(!b)throw new Error("AudioContext not supported");let v=null;try{return v=new b({sampleRate:f}),{ctx:v,
source:v.createMediaStreamSource(m)}}catch{if(v)try{v.close()}catch{}return v=new b,{ctx:v,source:v.
createMediaStreamSource(m)}}}r(Ei,"openMicAudioSource");function $i(m,f,b){let v=m;if(f!==b&&f>0&&b>
0){const C=f/b,A=Math.floor(v.length/C),$=new Float32Array(A);for(let O=0;O<A;O++)$[O]=v[Math.min(Math.
floor(O*C),v.length-1)];v=$}const _=new Int16Array(v.length);for(let C=0;C<v.length;C++){const A=Math.
max(-1,Math.min(1,v[C]));_[C]=A<0?A*32768:A*32767}return _.buffer}r($i,"pcm16FromFloat32");function pi(m){
let f="";for(let v=0;v<m.length;v+=32768)f+=String.fromCharCode.apply(null,m.subarray(v,v+32768));return btoa(
f)}r(pi,"bytesToBase64");function Pi(m){return new Promise((f,b)=>{const v=new FileReader;v.onload=()=>f(
String(v.result||"").split(",")[1]||""),v.onerror=()=>b(v.error||new Error("\u97F3\u58F0\u306E\u8AAD\u307F\u53D6\u308A\u306B\u5931\u6557\u3057\u307E\u3057\u305F")),
v.readAsDataURL(m)})}r(Pi,"blobToBase64");const kn=new Gn,mi=(()=>{const b={idle:"bg-gray-600",connecting:"\
bg-amber-500 animate-pulse",streaming:"bg-emerald-600 animate-pulse",paused:"bg-amber-500",stopped:"\
bg-gray-600",error:"bg-red-600",closed:"bg-gray-600"};let v=null,_=null,C=!1,A=null,$=!1,O=0,W=0,X=null,
se="idle",ue=!1,fe=null;const ne=r(Q=>document.getElementById(Q),"$"),he=r(Q=>{const oe=Object.assign(
{},Q||{});return window.ProgressSpinner&&typeof window.ProgressSpinner.manualRequestOptions=="functi\
on"?window.ProgressSpinner.manualRequestOptions(oe):(oe.progressSpinner=!1,oe)},"noSpinner");function ae(Q,oe){
se=oe;const Ie=ne("lyria-status-text"),be=ne("lyria-status-dot");Ie&&(Ie.textContent=Q),be&&(be.className=
"w-2 h-2 rounded-full inline-block "+(b[oe]||b.idle)),je(),me()}r(ae,"setStatus");function Ee(){const Q=W?
Math.floor((Date.now()-W)/1e3):0,oe=String(Math.floor(Q/60)).padStart(2,"0"),Ie=String(Q%60).padStart(
2,"0");return`${oe}:${Ie}`}r(Ee,"formatElapsed");function re(){W||(W=Date.now());const Q=ne("lyria-e\
lapsed");Q&&(Q.textContent=Ee()),X||(X=window.setInterval(()=>{const oe=ne("lyria-elapsed");oe&&(oe.
textContent=Ee())},1e3))}r(re,"startElapsedTimer");function Te(){X&&(window.clearInterval(X),X=null)}
r(Te,"stopElapsedTimer");function je(){const Q=ne("lyria-play-btn"),oe=ne("lyria-pause-btn"),Ie=ne("\
lyria-stop-btn"),be=ne("lyria-reset-btn"),Ne=!!v,et=se==="streaming"||se==="connecting";if(Q){Q.disabled=
ue;const ht=Q.querySelector("i");ht&&(ht.className="fas fa-play")}oe&&(oe.disabled=ue||!et),Ie&&(Ie.
disabled=ue||!Ne||!et),be&&(be.disabled=ue||!Ne||!et)}r(je,"updateTransportButtons");function me(){const Q=ne(
"lyria-save-btn");if(!Q)return;const oe=!!v&&se!=="idle"&&se!=="connecting"&&se!=="error";Q.classList.
toggle("hidden",!oe)}r(me,"updateSaveButton");function ke(Q,oe){const Ie=ne("lyria-prompt-rows");if(!Ie)
return;const be=document.createElement("div");be.className="flex items-center gap-2",be.innerHTML=`
                        <input type="text" value="${escapeHtml(Q||"")}" placeholder="\u4F8B: minimal tech\
no / warm acoustic guitar" class="flex-1 bg-gray-700 border border-gray-600 rounded px-2 py-1.5 text\
-[11px] text-white outline-none min-w-0" maxlength="4000">
                        <label class="flex items-center gap-1 text-[10px] text-gray-400 shrink-0">
                            <span>w</span>
                            <input type="range" min="0.1" max="5" step="0.1" value="${typeof oe=="nu\
mber"?oe:1}" class="accent-purple-400 w-16">
                            <span class="lyria-weight-label font-mono text-purple-300 w-8 text-right\
">${(typeof oe=="number"?oe:1).toFixed(1)}</span>
                        </label>
                        <button type="button" data-progress-no-spinner="true" class="lyria-prompt-re\
move shrink-0 w-6 h-6 rounded-full bg-gray-800 hover:bg-red-600 text-gray-400 hover:text-white text-\
[10px] flex items-center justify-center transition btn-hover"><i class="fas fa-times"></i></button>
                    `;const Ne=be.querySelector('input[type="range"]'),et=be.querySelector(".lyria-w\
eight-label");Ne&&et&&Ne.addEventListener("input",()=>{et.textContent=parseFloat(Ne.value).toFixed(1)});
const ht=be.querySelector(".lyria-prompt-remove");ht&&ht.addEventListener("click",()=>{Ie.querySelectorAll(
".lyria-prompt-row-wrap").length<=1||be.remove()}),be.classList.add("lyria-prompt-row-wrap"),Ie.appendChild(
be)}r(ke,"addPromptRow");function Fe(){const Q=document.querySelectorAll("#lyria-prompt-rows .lyria-\
prompt-row-wrap"),oe=[];return Q.forEach(Ie=>{const be=Ie.querySelector('input[type="text"]'),Ne=Ie.
querySelector('input[type="range"]'),et=(be?be.value:"").trim();et&&oe.push({text:et,weight:parseFloat(
Ne?Ne.value:1)||1})}),oe}r(Fe,"collectPrompts");function De(){const Q={},oe=r(Ni=>{const Wn=ne(Ni);return Wn&&
Wn.value!==""?parseFloat(Wn.value):void 0},"num"),Ie=oe("lyria-bpm");Ie!==void 0&&(Q.bpm=Math.round(
Ie));const be=oe("lyria-guidance");be!==void 0&&(Q.guidance=be);const Ne=oe("lyria-density");Ne!==void 0&&
(Q.density=Ne);const et=oe("lyria-brightness");et!==void 0&&(Q.brightness=et);const ht=oe("lyria-tem\
perature");ht!==void 0&&(Q.temperature=ht);const rt=ne("lyria-scale");rt&&rt.value&&(Q.scale=rt.value);
const yt=ne("lyria-mode");yt&&yt.value&&(Q.music_generation_mode=yt.value);const jt=ne("lyria-mute-b\
ass"),rn=ne("lyria-mute-drums"),vi=ne("lyria-only-bass-drums");return jt&&(Q.mute_bass=jt.checked),rn&&
(Q.mute_drums=rn.checked),vi&&(Q.only_bass_and_drums=vi.checked),Q}r(De,"collectConfig");function _t(){
[["lyria-bpm","lyria-bpm-label"],["lyria-guidance","lyria-guidance-label"],["lyria-density","lyria-d\
ensity-label"],["lyria-brightness","lyria-brightness-label"],["lyria-temperature","lyria-temperature\
-label"]].forEach(([oe,Ie])=>{const be=ne(oe),Ne=ne(Ie);!be||!Ne||be.addEventListener("input",()=>{const et=parseFloat(
be.value);Ne.textContent=oe==="lyria-bpm"?String(Math.round(et)):et.toFixed(1)})})}r(_t,"bindRangeLa\
bels");function ct(){if(A){try{A.close()}catch{}A=null}$=!1,O=0}r(ct,"resetPlayback");function It(){
if(C=!1,_&&typeof _.abort=="function")try{_.abort()}catch{}_=null}r(It,"closeStream");async function Xt(){
It(),_=new AbortController,C=!0;try{const Q=await fetch(`/api/gemini/music/stream?session_id=${encodeURIComponent(
v)}`,he({method:"GET",signal:_.signal,headers:{Accept:"text/event-stream"},cache:"no-store"}));if(!Q.
ok){const Ne=await Q.json().catch(()=>({}));throw new Error(Ne.error||"\u30B9\u30C8\u30EA\u30FC\u30E0\u63A5\u7D9A\u306B\u5931\u6557\u3057\u307E\u3057\u305F")}
const oe=Q.body.getReader(),Ie=new TextDecoder;let be="";for(;C;){const{done:Ne,value:et}=await oe.read();
if(Ne)break;be+=Ie.decode(et,{stream:!0});const ht=be.split(`

`);be=ht.pop();for(const rt of ht){const yt=rt.split(`
`).find(rn=>rn.startsWith("data: "));if(!yt)continue;const jt=yt.slice(6);try{const rn=JSON.parse(jt);
Pe(rn)}catch{}}}}catch(Q){if(Q&&Q.name==="AbortError")return;C&&(ae("\u30B9\u30C8\u30EA\u30FC\u30E0\u5207\u65AD\u3002\u518D\u63A5\u7D9A\u3057\u307E\u3059\u2026",
"connecting"),window.setTimeout(()=>{C&&v&&Xt()},1200))}finally{C=!1}}r(Xt,"openStream");function Pe(Q){
if(Q&&Q.snapshot){const oe=Q.status;if(oe==="error"){ae("\u30A8\u30E9\u30FC","error"),Te();return}if(oe===
"closed"||oe==="stopped"){ae("\u7D42\u4E86","closed"),Te();return}ae(oe==="paused"?"\u4E00\u6642\u505C\u6B62\u4E2D":
"\u63A5\u7D9A\u4E2D...",oe==="paused"?"paused":"connecting");return}if(Q&&Q.audio){ae("\u518D\u751F\u4E2D...",
"streaming"),re(),Me(Q.audio);return}if(Q&&Q.error){ae("\u30A8\u30E9\u30FC: "+Q.error,"error"),Te();
return}if(Q&&Q.final){ae("\u7D42\u4E86","closed"),Te(),je();return}}r(Pe,"handleStreamMessage");function Me(Q){
if(!Q)return;if(!A){const rt=window.AudioContext||window.webkitAudioContext;if(!rt)return;A=new rt({
sampleRate:48e3}),$=!1,O=0}let oe;try{const rt=atob(Q);oe=new Uint8Array(rt.length);for(let yt=0;yt<
rt.length;yt++)oe[yt]=rt.charCodeAt(yt)}catch{return}const Ie=new Int16Array(oe.buffer),be=Math.floor(
Ie.length/2);if(be<1)return;const Ne=A.createBuffer(2,be,48e3);for(let rt=0;rt<2;rt++){const yt=Ne.getChannelData(
rt);for(let jt=0;jt<be;jt++)yt[jt]=Ie[jt*2+rt]/32768}A.state==="suspended"&&A.resume();const et=A.createBufferSource();
et.buffer=Ne,et.connect(A.destination),$||(O=A.currentTime+.08,$=!0);const ht=Math.max(A.currentTime,
O);et.start(ht),O=ht+Ne.duration}r(Me,"playChunk");async function Qe(Q,oe){const Ie=await fetch("/ap\
i/gemini/music/command",he({method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(
Object.assign({session_id:v,type:Q},oe||{}))})),be=await Ie.json().catch(()=>({}));if(!Ie.ok)throw new Error(
be.error||"\u30B3\u30DE\u30F3\u30C9\u9001\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F");return be}
r(Qe,"apiCommand");async function gt(){if(ue)return;const Q=Fe();if(!Q.length){showToast("\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u5165\u529B\u3057\u3066\
\u304F\u3060\u3055\u3044","warning",!0);return}ue=!0,je(),ae("\u63A5\u7D9A\u4E2D...","connecting");try{
const oe=await fetch("/api/gemini/music/start",he({method:"POST",headers:{"Content-Type":"applicatio\
n/json"},body:JSON.stringify({weighted_prompts:Q,config:De()})})),Ie=await oe.json().catch(()=>({}));
if(!oe.ok)throw new Error(Ie.error||"\u30BB\u30C3\u30B7\u30E7\u30F3\u958B\u59CB\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
v=Ie.session_id,fe=De(),ae("\u63A5\u7D9A\u4E2D...","connecting"),Xt()}catch(oe){ae("\u30A8\u30E9\u30FC: "+
oe.message,"error"),showToast("Lyria RealTime: "+oe.message,"error",!0)}finally{ue=!1,je()}}r(gt,"st\
artSession");async function St(Q){if(v){ue=!0,je();try{await Qe("control",{action:Q}),Q==="PLAY"?ae(
"\u518D\u751F\u4E2D...","streaming"):Q==="PAUSE"?ae("\u4E00\u6642\u505C\u6B62\u4E2D","paused"):Q==="\
STOP"?ae("\u505C\u6B62\u4E2D","stopped"):Q==="RESET_CONTEXT"&&ae("\u30B3\u30F3\u30C6\u30AD\u30B9\u30C8\u3092\u30EA\u30BB\u30C3\u30C8...",
"connecting")}catch(oe){showToast("Lyria RealTime: "+oe.message,"error",!0),ae("\u30A8\u30E9\u30FC: "+
oe.message,"error")}finally{ue=!1,je()}}}r(St,"control");async function Yt(){if(!v)return;const Q=Fe();
if(!Q.length){showToast("\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"warning",!0);return}ue=!0;try{await Qe("prompts",{weighted_prompts:Q}),ae("\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u9069\u7528\u3057\u307E\u3057\u305F",
se==="paused"?"paused":"streaming"),showToast("\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u9069\u7528\u3057\u307E\u3057\u305F",
"success")}catch(oe){showToast("Lyria RealTime: "+oe.message,"error",!0)}finally{ue=!1,je()}}r(Yt,"a\
pplyPrompts");async function Ae(){if(!v)return;const Q=De(),oe=fe||{},Ie=Q.bpm!==void 0&&Q.bpm!==oe.
bpm,be=Q.scale!==void 0&&Q.scale!==oe.scale,Ne=Ie||be;ue=!0;try{await Qe("config",{config:Q,reset_context:Ne}),
fe=Q,ae(Ne?"\u8A2D\u5B9A\u3092\u9069\u7528\u3057\u307E\u3057\u305F\uFF08\u30B3\u30F3\u30C6\u30AD\u30B9\u30C8\u3092\u30EA\u30BB\u30C3\u30C8\uFF09":
"\u8A2D\u5B9A\u3092\u9069\u7528\u3057\u307E\u3057\u305F",se==="paused"?"paused":"streaming"),showToast(
Ne?"\u8A2D\u5B9A\u3092\u9069\u7528\u3057\u307E\u3057\u305F\uFF08\u30B3\u30F3\u30C6\u30AD\u30B9\u30C8\u3092\u30EA\u30BB\u30C3\u30C8\uFF09":
"\u8A2D\u5B9A\u3092\u9069\u7528\u3057\u307E\u3057\u305F","success")}catch(et){showToast("Lyria RealT\
ime: "+et.message,"error",!0)}finally{ue=!1,je()}}r(Ae,"applyConfig");async function Je(){if(v){ue=!0,
ae("\u4FDD\u5B58\u4E2D...","connecting"),je();try{const Q=await fetch("/api/gemini/music/save",he({method:"\
POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({session_id:v,thread_id:currentThreadId||
null})})),oe=await Q.json().catch(()=>({}));if(!Q.ok)throw new Error(oe.error||"\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
ae("\u4FDD\u5B58\u3057\u307E\u3057\u305F","closed"),Te(),showToast("\u30C1\u30E3\u30C3\u30C8\u306B\u4FDD\u5B58\u3057\u307E\u3057\u305F",
"success"),oe.thread_id&&(currentThreadId=String(oe.thread_id),history.pushState({},"","/c/"+oe.thread_id),
get("welcome-screen").classList.add("hidden")),await loadMessages(oe.thread_id||currentThreadId),on(
!0)}catch(Q){ae("\u30A8\u30E9\u30FC: "+Q.message,"error"),showToast("Lyria RealTime: "+Q.message,"er\
ror",!0)}finally{ue=!1,je()}}}r(Je,"saveSession");async function ze(){if(It(),v)try{await fetch("/ap\
i/gemini/music/cancel",he({method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(
{session_id:v})}))}catch{}v=null,Te(),ct(),ae("\u6E96\u5099\u5B8C\u4E86","idle")}r(ze,"cancelSession");
function Ze(){const Q=ne("lyria-prompt-rows");Q&&(Q.innerHTML=""),ke("",1),fe=null,W=0,["lyria-bpm",
"lyria-guidance","lyria-density","lyria-brightness","lyria-temperature"].forEach(be=>{const Ne=ne(be);
Ne&&(Ne.value=be==="lyria-bpm"?"120":be==="lyria-guidance"?"4":be==="lyria-temperature"?"1.1":"0.5")});
const oe=ne("lyria-scale");oe&&(oe.value="");const Ie=ne("lyria-mode");Ie&&(Ie.value="QUALITY"),["ly\
ria-mute-bass","lyria-mute-drums","lyria-only-bass-drums"].forEach(be=>{const Ne=ne(be);Ne&&(Ne.checked=
!1)}),_t()}r(Ze,"resetControls");function on(Q){It(),v&&fetch("/api/gemini/music/cancel",he({method:"\
POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({session_id:v})})).catch(()=>{}),
v=null,C=!1,Te(),ct(),hideModal("lyria-studio-modal")}r(on,"closeAndCleanup");function Sn(Q){if(!isLyriaRealtimeModel()){
showToast("Lyria RealTime \u30E2\u30C7\u30EB\u3092\u9078\u629E\u3057\u3066\u304B\u3089\u958B\u3044\u3066\u304F\u3060\u3055\u3044",
"warning",!0);return}const oe=ne("lyria-studio-modal");if(oe&&oe.classList.contains("modal-open")&&v){
if(Q&&typeof Q=="string"){const be=ne("lyria-prompt-rows");be&&(be.innerHTML=""),ke(Q,1)}return}if(v&&
ze(),Ze(),Q&&typeof Q=="string"){const be=ne("lyria-prompt-rows");be&&(be.innerHTML=""),ke(Q,1)}v=null,
C=!1,Te(),ct(),ae("\u6E96\u5099\u5B8C\u4E86","idle"),showModal("lyria-studio-modal")}r(Sn,"open");function jn(){
const Q=ne("lyria-open-studio-btn");Q&&Q.addEventListener("click",()=>Sn(""));const oe=ne("lyria-stu\
dio-close");oe&&oe.addEventListener("click",()=>on(!1));const Ie=ne("lyria-play-btn");Ie&&Ie.addEventListener(
"click",()=>{if(!v){gt();return}St("PLAY")});const be=ne("lyria-pause-btn");be&&be.addEventListener(
"click",()=>St("PAUSE"));const Ne=ne("lyria-stop-btn");Ne&&Ne.addEventListener("click",()=>St("STOP"));
const et=ne("lyria-reset-btn");et&&et.addEventListener("click",()=>St("RESET_CONTEXT"));const ht=ne(
"lyria-add-prompt-btn");ht&&ht.addEventListener("click",()=>ke("",1));const rt=ne("lyria-apply-promp\
ts-btn");rt&&rt.addEventListener("click",Yt);const yt=ne("lyria-apply-config-btn");yt&&yt.addEventListener(
"click",Ae);const jt=ne("lyria-save-btn");jt&&jt.addEventListener("click",Je),_t(),Ze(),window.openLyriaStudio=
Sn}r(jn,"init");function Cn(){ue||on(!1)}return r(Cn,"requestClose"),{init:jn,open:Sn,requestClose:Cn}})();
mi.init(),window.closeLyriaStudio=()=>mi.requestClose(),(()=>{let m=null,f=null,b=null;const v="voic\
eDockSettingsOpen",_="\u4F1A\u8A71\u306E\u6587\u5B57\u8D77\u3053\u3057\u304C\u3053\u3053\u306B\u8868\u793A\u3055\u308C\u307E\u3059\u3002",
C=r(me=>document.getElementById(me),"$");function A(){return isStsModel()&&voiceStudioUiEnabled!==!1}
r(A,"isStudioMode");function $(){const me=get("model-select")?get("model-select").value:"",ke=C("voi\
ce-studio-title");ke&&(me==="gpt-transcribe"||me==="gpt-live-transcribe"||me==="grok-voice-transcrib\
e-2.0-file"?ke.textContent="\u97F3\u58F0\u6587\u5B57\u8D77\u3053\u3057\u30B9\u30BF\u30B8\u30AA":me===
"gemini-3.5-live-translate-preview"?ke.textContent="\u30EA\u30A2\u30EB\u30BF\u30A4\u30E0\u97F3\u58F0\u7FFB\u8A33\u30B9\u30BF\u30B8\u30AA":
ke.textContent="\u97F3\u58F0\u30B9\u30BF\u30B8\u30AA")}r($,"updateTitle");function O(){const me=C("v\
oice-studio-transcript");me&&(me.innerHTML=`<div class="voice-studio-placeholder text-[10px] text-gr\
ay-500">${_}</div>`);const ke=C("sts-live-transcript");ke&&(ke.innerHTML="",ke.classList.add("hidden"))}
r(O,"resetTranscript");function W(me,ke,Fe){const De=me.querySelectorAll(".voice-studio-line");let _t=null;
for(let ct=De.length-1;ct>=0;ct--)if(De[ct].dataset.role===ke){_t=De[ct];break}if(_t)_t.innerHTML=Fe;else{
const ct=me.querySelector(".voice-studio-placeholder");ct&&ct.remove();const It=document.createElement(
"div");It.className="voice-studio-line",It.dataset.role=ke,It.innerHTML=Fe,me.appendChild(It)}me.classList.
remove("hidden"),me.scrollTop=me.scrollHeight}r(W,"writeLine");function X(me,ke){if(!ke||!String(ke).
trim()||!A())return;const _t=`<span class="${me==="user"?"text-cyan-300":"text-gray-100"} font-bold"\
>${escapeHtml(me==="user"?"\u3042\u306A\u305F":"AI")}:</span> <span class="text-gray-200">${escapeHtml(
ke)}</span>`;[C("voice-studio-transcript"),C("sts-live-transcript")].filter(Boolean).forEach(ct=>W(ct,
me,_t))}r(X,"log");function se(me,ke=!0){const Fe=C("sts-panel"),De=C("sts-settings-toggle");if(Fe&&
Fe.classList.toggle("settings-open",!!me),De&&De.setAttribute("aria-expanded",me?"true":"false"),ke)
try{localStorage.setItem(v,me?"1":"0")}catch{}}r(se,"setSettingsOpen");function ue(){try{return localStorage.
getItem(v)==="1"}catch{return!1}}r(ue,"readSettingsOpen");let fe=null;function ne(){const me=get("mo\
del-select")?get("model-select").value:"";me!==fe&&(fe=me,O()),se(ue(),!1),$()}r(ne,"syncDock");function he(){
const me=C("sts-panel"),ke=C("voice-studio-panel-host");me&&ke&&me.parentNode!==ke&&(m=me.parentNode,
f=me.nextSibling,ke.appendChild(me));const Fe=C("file-preview"),De=C("voice-studio-file-host");Fe&&De&&
Fe.parentNode!==De&&(b=Fe.parentNode,De.appendChild(Fe),De.classList.remove("hidden"))}r(he,"movePan\
elIntoModal");function ae(){const me=C("sts-panel");me&&m&&me.parentNode!==m&&(f&&f.parentNode===m?m.
insertBefore(me,f):m.appendChild(me));const ke=C("file-preview");ke&&b&&ke.parentNode!==b&&b.appendChild(
ke);const Fe=C("voice-studio-file-host");Fe&&Fe.classList.add("hidden"),m=null,f=null,b=null}r(ae,"m\
ovePanelBack");function Ee(){if(!A())return;he();const me=C("sts-panel");me&&me.classList.remove("hi\
dden"),$(),window.VoiceStudioOpen=!0,showModal("voice-studio-modal")}r(Ee,"open");function re(){window.
VoiceStudioOpen=!1,ae(),hideModal("voice-studio-modal")}r(re,"close");function Te(){window.VoiceStudioOpen&&
re()}r(Te,"closeIfOpen");function je(){window.VoiceStudioOpen=!1;const me=C("voice-studio-open-btn");
me&&me.addEventListener("click",()=>Ee());const ke=C("voice-studio-close");ke&&ke.addEventListener("\
click",()=>re());const Fe=C("sts-settings-toggle");Fe&&Fe.addEventListener("click",()=>{const De=C("\
sts-panel");se(!(De&&De.classList.contains("settings-open")))}),window.VoiceStudio={open:Ee,close:re,
closeIfOpen:Te,log:X,isStudioMode:A,syncDock:ne},ne()}return r(je,"init"),{init:je}})().init();let an=null;
function Ii(){if(an&&(an.stop(),an=null),vn){try{vn.pause()}catch{}try{vn.src=""}catch{}vn=null}}r(Ii,
"stopStsPlayback");async function Fi(m){Ii();const f=new Audio;return f.src=m,f.preload="auto",f.autoplay=
!0,f.playsInline=!0,vn=f,await f.play(),new Promise(b=>{f.onended=()=>b("ended"),f.onerror=()=>b("er\
ror")})}r(Fi,"playStsAudio");function ji(){if(kn.isActive()){kn._cancel();return}Mt&&Mt.state==="rec\
ording"&&(qn=!0,Mt.stop())}r(ji,"cancelRecording");function fi(){if(isStsModel())return{audio:!0};const f=navigator.
mediaDevices&&navigator.mediaDevices.getSupportedConstraints?navigator.mediaDevices.getSupportedConstraints():
{},b={channelCount:1};return f.echoCancellation&&(b.echoCancellation=!1),f.noiseSuppression&&(b.noiseSuppression=
!1),f.autoGainControl&&(b.autoGainControl=!1),{audio:b}}r(fi,"getMicCaptureConstraints"),get("mic-bt\
n").onclick=async()=>{if(abortController){showToast("\u56DE\u7B54\u751F\u6210\u4E2D\u3067\u3059\u3002\u5B8C\u4E86\u307E\u3067\u304A\u5F85\u3061\u3044\u305F\u3060\u304F\u304B\u3001\u505C\u6B62\u3057\u3066\u304F\u3060\u3055\u3044\u3002",
"warning",!0);return}if(uploadProgressState.active>0){showToast("\u30D5\u30A1\u30A4\u30EB\u306E\u9001\u4FE1\u30FB\u51E6\u7406\u4E2D\u3067\u3059\u3002\u3057\u3070\u3089\u304F\u304A\u5F85\u3061\u304F\u3060\u3055\u3044\u3002",
"warning",!0);return}if(kn.isActive()){get("mic-btn").classList.remove("bg-red-600","animate-pulse"),
get("mic-btn").classList.add("bg-gray-700"),kn.stop();return}if(Mt&&Mt.state==="recording"){Mt.stop(),
get("mic-btn").classList.remove("bg-red-600","animate-pulse"),get("mic-btn").classList.add("bg-gray-\
700"),isStsModel()||sn("\u9332\u97F3\u3092\u51E6\u7406\u4E2D\u2026","processing"),isStsModel()&&setStsStatus(
"Processing...",!0);return}try{if(isStsModel())try{const b=new Audio;b.src="data:audio/wav;base64,Uk\
lGRiQAAABXQVZFRm10IBAAAAABAAEARKwAAIhYAQACABAAZGF0YQAAAAA=",b.play().catch(()=>{})}catch{}if(isRealtimeSessionModel()){
await kn.start();return}isStsModel()||(ui(),sn("\u9332\u97F3\u6E96\u5099\u4E2D\u2026","processing"));
const m=await navigator.mediaDevices.getUserMedia(fi());Mt=new MediaRecorder(m),Mn=[],qn=!1;const f=isStsModel();
Mt.ondataavailable=b=>Mn.push(b.data),Mt.onstop=async()=>{if(qn){Mn=[],get("file-preview").classList.
add("hidden"),m.getTracks().forEach(A=>A.stop()),In(),pn(),f||(sn("\u9332\u97F3\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F",
"idle"),Pn=setTimeout(()=>sn("","hidden"),900)),isStsModel()&&setStsStatus("Canceled",!1),setTimeout(
()=>{isStsModel()&&setStsStatus("Tap to speak",!1)},800);return}const b=new Blob(Mn,{type:"audio/web\
m"}),v=new File([b],"recording.webm",{type:"audio/webm"}),_=new FormData;_.append("file",v),get("fil\
e-preview").classList.remove("hidden");const C=f;get("file-name").innerText=C?"Processing voice...":
"Transcribing...";try{if(C){if(!currentThreadId){const ae=await(await apiFetch(CHAT_CONFIG.urls.handleThreads,
{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({is_temporary:temporaryChatEnabled})})).
json();currentThreadId=ae.id!==null&&ae.id!==void 0?String(ae.id):ae.id,setTemporaryChatUiState(!!(ae&&
ae.is_temporary)),setCurrentChatHeaderTitle(ae&&ae.title),applyTemporaryChatRuntimeMeta(ae||{}),ensureTemporaryChatHeartbeat(
!0),history.pushState({},"","/c/"+ae.id),get("welcome-screen").classList.add("hidden")}currentThreadId&&
activeSkill&&(threadSkillMap[currentThreadId]=activeSkill,pendingSkillForNewThread=null),_.append("m\
odel",get("model-select").value),_.append("thread_id",currentThreadId),get("sts-voice")&&_.append("s\
ts_voice",get("sts-voice").value||""),get("sts-reasoning-effort")&&_.append("sts_reasoning_effort",get(
"sts-reasoning-effort").value||""),get("sts-speed")&&_.append("sts_speed",get("sts-speed").value||""),
get("sts-rate-in")&&_.append("sts_rate_in",get("sts-rate-in").value||""),get("sts-rate-out")&&_.append(
"sts_rate_out",get("sts-rate-out").value||""),get("sts-thinking-level")&&_.append("sts_thinking_leve\
l",get("sts-thinking-level").value||""),get("sts-include-thoughts")&&_.append("sts_include_thoughts",
get("sts-include-thoughts").checked?"true":""),setStsStatus("Sending audio...",!0);const A=await apiFetch(
"/sts",{method:"POST",body:_});if(!A.ok){const he=await A.json().catch(()=>({}));throw new Error(he.
error||"Speech-to-speech failed")}const $=A.body.getReader(),O=new TextDecoder;let W="",X=null,se=null;
stsOpt("sts-auto-play")&&(se=new xn,an=se),setStsStatus(isTranscriptionModel()?"Transcribing...":"Pr\
ocessing audio...",!0);let ue=!0,fe="",ne="";for(;;){const{done:he,value:ae}=await $.read();if(he)break;
W+=O.decode(ae,{stream:!0});const Ee=W.split(`
`);W=Ee.pop();for(const re of Ee){if(!re.trim())continue;const Te=JSON.parse(re);if(Te.error)throw new Error(
Te.error);Te.audio_delta&&se&&(ue&&(setStsStatus("Playing response...",!1),ue=!1),await se.addChunk(
Te.audio_delta)),Te.input_delta&&(fe+=Te.input_delta,window.VoiceStudio&&window.VoiceStudio.log("use\
r",fe)),Te.transcript_delta&&(ne+=Te.transcript_delta,window.VoiceStudio&&window.VoiceStudio.log("as\
sistant",ne)),(Te.final||Te.audio_url)&&(X=Te)}}window.VoiceStudio&&!fe.trim()&&window.VoiceStudio.log(
"user","\uFF08\u97F3\u58F0\u30E1\u30C3\u30BB\u30FC\u30B8\uFF09"),X&&(X.audio_url||X.transcription_only)&&
(stsOpt("sts-auto-restart")&&isStsModel()?setTimeout(()=>{setStsStatus("Listening...",!0),get("mic-b\
tn").click()},500):setStsStatus("Tap to speak",!1),await loadMessages(currentThreadId))}else{const A=get(
"set-mic-transcribe-mode");if(!!(A&&A.value==="llm")&&!supportsAudioInputModel()){showToast("\u73FE\u5728\u306E\u30E2\u30C7\u30EB\u306F\
LLM\u97F3\u58F0\u6587\u5B57\u8D77\u3053\u3057\uFF08\u97F3\u58F0\u5165\u529B\uFF09\u306B\u5BFE\u5FDC\u3057\u3066\u3044\u307E\u305B\u3093",
"error",!0);return}_.append("llm_model",get("model-select")&&get("model-select").value||"");const W=await(await apiFetch(
CHAT_CONFIG.urls.transcribe,{method:"POST",body:_})).json();if(W.transcript){const X=get("prompt-inp\
ut");X.value+=(X.value?" ":"")+W.transcript,X.style.height="auto",X.style.height=X.scrollHeight+"px"}else
showToast(W.error||"Transcription failed","error",!0)}}catch(A){showToast("Audio processing error: "+
A.message,"error",!0)}finally{get("file-preview").classList.add("hidden"),m.getTracks().forEach(A=>A.
stop()),In(),pn(),C||sn("","hidden"),C&&setStsStatus("Tap to speak",!1)}},Mt.start(),get("mic-btn").
classList.remove("bg-gray-700"),get("mic-btn").classList.add("bg-red-600","animate-pulse"),isStsModel()||
(sn("\u9332\u97F3\u4E2D\u2026","recording"),Li(m)),Ai(m),isStsModel()&&setStsStatus("Recording... Ta\
p to stop",!0)}catch{pn(),isStsModel()||sn("","hidden"),alert("Microphone access denied or not avail\
able.")}};const _n=r((m,f)=>{if(!m)return;const b=m.querySelector("span");b?b.textContent=f:m.textContent=
f},"setLibBtnLabel");window.updateLibSelectionUi=function(){lib.selected||(lib.selected=new Set);const m=lib.
selected.size,f=get("lib-del-btn"),b=get("lib-download-btn"),v=get("lib-attach-btn"),_=get("lib-rena\
me-btn"),C=get("lib-usage-btn");if(f&&(f.disabled=m===0,_n(f,m?`\u524A\u9664 (${m})`:"\u524A\u9664")),
b&&(b.disabled=m===0,_n(b,m?`\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9 (${m})`:"\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9")),
v&&(v.disabled=m===0,_n(v,m?`\u6DFB\u4ED8 (${m})`:"\u6DFB\u4ED8")),_&&(_.disabled=m!==1,_n(_,"\u540D\u524D\u5909\u66F4")),
C&&(C.disabled=m!==1,_n(C,"\u4F7F\u7528\u30C1\u30E3\u30C3\u30C8")),lib.modal){const A=window.matchMedia(
"(max-width: 768px)").matches;lib.modal.classList.toggle("lib-selecting",A&&m>0)}};function gi(m){lib.
attachMode=!!m}r(gi,"setLibAttachMode");const hi=r((m=!1)=>{gi(m),showModal("lib-modal"),loadLibraryFiles(),
location.pathname!=="/library"&&history.pushState({modal:"library"},"","/library")},"openLibModal");
if(window.closeLibModal=(m=!1)=>{window.__libProjectAttachCallback=null,hideModal("lib-modal"),!m&&location.
pathname==="/library"&&history.back()},get("lib-btn").onclick=()=>hi(!1),get("lib-del-btn").onclick=
deleteSelectedFiles,get("lib-download-btn")&&(get("lib-download-btn").onclick=()=>downloadSelectedLibraryFiles()),
get("lib-attach-btn")&&(get("lib-attach-btn").onclick=()=>{if(typeof window.__libProjectAttachCallback==
"function"){const m=window.__libProjectAttachCallback;window.__libProjectAttachCallback=null,m(Array.
from(lib.selected||[]));return}attachSelectedLibraryFiles()}),get("lib-rename-btn")&&(get("lib-renam\
e-btn").onclick=()=>renameSelectedLibraryFile()),get("lib-usage-btn")&&(get("lib-usage-btn").onclick=
()=>showSelectedFileUsage()),get("upload-lib-btn")&&(get("upload-lib-btn").onclick=()=>hi(!0)),get("\
lib-search")){let m=null;get("lib-search").oninput=()=>{lib.searchQuery=(get("lib-search").value||"").
trim(),m&&clearTimeout(m),m=setTimeout(()=>loadLibraryFiles(),250)}}if(get("lib-sort")){const m=localStorage.
getItem(LIB_SORT_KEY)||"newest";get("lib-sort").value=m,get("lib-sort").onchange=()=>{const f=get("l\
ib-sort").value||"newest";localStorage.setItem(LIB_SORT_KEY,f),loadLibraryFiles()}}get("lib-favorite\
-filter-btn")&&(lib.favoritesOnly=localStorage.getItem(LIB_FAVORITES_ONLY_KEY)==="true",get("lib-fav\
orite-filter-btn").onclick=()=>{lib.favoritesOnly=!lib.favoritesOnly,localStorage.setItem(LIB_FAVORITES_ONLY_KEY,
String(lib.favoritesOnly)),loadLibraryFiles()}),get("lib-load-more-btn")&&(get("lib-load-more-btn").
onclick=()=>loadLibraryFiles(!0));const Oi=r(()=>{editingSkillUuid=null,get("skill-modal-title").textContent=
"Create New Skill",get("save-skill-btn").innerText="Create Skill",showModal("skill-modal"),get("skil\
l-name").value="",get("skill-desc").value="",get("skill-inst").value="",location.pathname!=="/skill"&&
history.pushState({modal:"skill"},"","/skill")},"openSkillModal");window.closeSkillModal=(m=!1)=>{hideModal(
"skill-modal"),!m&&location.pathname==="/skill"&&history.back()},get("add-skill-btn").onclick=()=>Oi(),
get("save-skill-btn").onclick=async()=>{const m=get("skill-name").value,f=get("skill-desc").value,b=get(
"skill-inst").value;if(m&&b){const v=editingSkillUuid?"PUT":"POST",_=editingSkillUuid?`/api/skills/${editingSkillUuid}`:
CHAT_CONFIG.urls.handleSkills;await apiFetch(_,{method:v,headers:{"Content-Type":"application/json"},
body:JSON.stringify({name:m,description:f,instruction:b})}),window.closeSkillModal(),loadSkills(),editingSkillUuid&&
activeSkill&&activeSkill.uuid===editingSkillUuid&&(activeSkill.name=m,activeSkill.instruction=b,applyActiveSkill(
activeSkill))}else alert("Name and Instruction are required.")},document.addEventListener("click",function(m){
if(m.target.closest(".edit-btn")){const b=m.target.closest(".edit-btn").getAttribute("data-id");beginEditMessage(
b)}if(m.target.closest(".code-toggle")){const f=m.target.closest(".code-toggle"),b=f.closest(".code-\
wrapper");if(!b)return;const v=b.classList.toggle("collapsed");b.setAttribute("data-collapsed",v?"tr\
ue":"false"),f.setAttribute("aria-expanded",v?"false":"true"),f.innerHTML=v?'<i class="fas fa-chevro\
n-down"></i>':'<i class="fas fa-chevron-up"></i>',f.title=v?"\u5C55\u958B":"\u6298\u308A\u305F\u305F\u3080",
f.setAttribute("aria-label",v?"\u5C55\u958B":"\u6298\u308A\u305F\u305F\u3080")}if(m.target.closest("\
.download-btn")){const f=m.target.closest(".download-btn"),b=f.getAttribute("data-code"),v=(f.getAttribute(
"data-lang")||"txt").toLowerCase();if(b)try{const _=decodeURIComponent(b),C=new Blob([_],{type:"text\
/plain"}),A=URL.createObjectURL(C),$=document.createElement("a");$.href=A;let W={python:"py",javascript:"\
js",typescript:"ts",markdown:"md",html:"html",css:"css",json:"json",xml:"xml",sql:"sql",bash:"sh",sh:"\
sh",shell:"sh",zsh:"sh",c:"c",cpp:"cpp",csharp:"cs",cs:"cs",java:"java",kotlin:"kt",swift:"swift",go:"\
go",rust:"rs",ruby:"rb",php:"php",perl:"pl",lua:"lua",r:"r",matlab:"m",yaml:"yaml",yml:"yaml",toml:"\
toml",ini:"ini",plaintext:"txt",text:"txt"}[v]||v;(v.length>8||/[^a-z0-9]/.test(v))&&(W="txt");let X=`\
code.${W}`;v==="dockerfile"&&(X="Dockerfile"),v==="makefile"&&(X="Makefile"),$.download=X,document.body.
appendChild($),$.click(),document.body.removeChild($),URL.revokeObjectURL(A)}catch(_){console.error(
"Download failed",_)}}if(m.target.closest(".coding-target-btn")&&selectCodingTargetFromButton(m.target.
closest(".coding-target-btn")),m.target.closest(".copy-btn")){const f=m.target.closest(".copy-btn"),
b=f.getAttribute("data-code");b&&window.copyCode(f,b)}if(m.target.closest(".html-preview-btn")){const b=m.
target.closest(".html-preview-btn").getAttribute("data-code");b&&openHtmlCodePreview(b)}if(m.target.
closest(".canvas-preview-btn")){const f=m.target.closest(".canvas-preview-btn");previewCanvasCodeFromButton(
f)}}),document.querySelectorAll(".modal-overlay").forEach(m=>{m.addEventListener("click",f=>{f.target===
m&&ei(m.id)})}),currentThreadId?loadMessages(currentThreadId):schedulePromptTokenEstimate(!0)});function updateFilePreview(){
const e=get("file-preview"),t=get("file-name"),n=get("upload-total-progress"),i=get("upload-total-pr\
ogress-bar"),a=get("file-preview-thumbs"),o=get("upload-modal-status-text"),l=get("upload-modal-tota\
l-progress"),c=get("upload-modal-total-progress-bar");if(!e||!t)return;if(a){const T=document.querySelectorAll(
"#upload-list .upload-row");a.innerHTML="",T.forEach((L,j)=>{const D=L.getAttribute("data-local-url"),
J=L.getAttribute("data-filename"),H=L.querySelector("img.upload-preview")!==null;let I;if(H){let M=D;
if(!M&&J){const P=J.replace(/^\d+\//,"");M=buildAttachmentPreviewUrl(P)}M&&(I=document.createElement(
"img"),I.src=M,I.className="thumb-item shadow-sm",I.dataset.viewerSrc=M,I.dataset.viewerFilename=J||
M.split("/").pop(),I.uploadRow=L,I.onclick=function(P){P.preventDefault(),openImageViewer(this.dataset.
viewerSrc,".thumb-item",this)},I.onerror=function(){this.parentElement.replaceChild(d("ERR"),this)})}
I||(I=d("FILE")),I.style.animationDelay=`${j*32}ms`,a.appendChild(I)}),T.length>0?a.classList.remove(
"hidden"):a.classList.add("hidden")}function d(T){const L=document.createElement("div");return L.className=
"thumb-item bg-gray-800 flex items-center justify-center text-gray-500 text-[9px] shadow-sm font-bol\
d",L.innerText=T,L}r(d,"createFileThumb");const u=collectImageUrlsForSend(),g=uploadProgressState.total,
y=uploadProgressState.completed,h=uploadProgressState.active;g===0&&(e.classList.add("hidden"),n&&n.
classList.add("hidden"),l&&l.classList.add("hidden"),a&&a.classList.add("hidden"));const w=get("send\
-btn"),x=get("mic-btn"),k=get("mask-btn"),S=isStopMode;if(h>0?(w&&(w.disabled=!0),x&&(x.disabled=!0),
k&&(k.disabled=!0)):S||(w&&(w.disabled=!1),x&&(x.disabled=!1),k&&(k.disabled=!1)),h>0){const T=`Prep\
aring... (${y}/${g})`;e.classList.remove("hidden"),t.innerText=T,o&&(o.innerText=`(${y}/${g})`);let L=y*
100,j=0;for(let H in uploadProgressState.perFilePct)L+=uploadProgressState.perFilePct[H],j++;const D=g>
0?L/(g*100)*100:0,J=`${Math.min(100,D)}%`;n&&i&&(n.classList.remove("hidden"),i.style.width=J),l&&c&&
(l.classList.remove("hidden"),c.style.width=J)}else o&&(o.innerText=""),l&&l.classList.add("hidden"),
u.length>0?(e.classList.remove("hidden"),t.innerText=`${u.length} files ready`,n&&n.classList.add("h\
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
rker-color]").forEach(u=>{const g=normalizeMarkerHexColor(u.getAttribute("data-marker-color"));u.classList.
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
document.querySelectorAll(".marker-edit-only").forEach(T=>T.classList.toggle("hidden",markerState.maskMode));
const l=get("marker-tool-mosaic"),c=get("marker-tool-crop");l&&l.classList.toggle("hidden",markerState.
maskMode),c&&c.classList.toggle("hidden",markerState.maskMode);const d=get("marker-tool-draw"),u=get(
"marker-tool-auto");d&&(d.textContent=markerState.maskMode?"\u30D6\u30E9\u30B7":"\u30DE\u30FC\u30AB\u30FC"),
u&&(u.classList.toggle("hidden",!markerState.maskMode),u.classList.toggle("active",e==="auto")),d&&d.
classList.toggle("active",e==="draw");const g=get("marker-brush-control");g&&g.classList.toggle("hid\
den",markerState.maskMode&&e==="auto");const y=get("marker-auto-tolerance-control");y&&y.classList.toggle(
"hidden",!markerState.maskMode||e!=="auto");const h=get("marker-modal-title"),w=get("marker-modal-de\
scription"),x=get("marker-save");h&&(h.textContent=markerState.maskMode?"\u30DE\u30B9\u30AF\u4F5C\u6210":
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
o<=1)return;const l=(n-a)/2,c=(i-o)/2,d=a*markerView.scale,u=o*markerView.scale,g=Math.min(n*.45,Math.
max(24,n*.12)),y=Math.min(i*.45,Math.max(24,i*.12)),h=g-l-d,w=n-g-l,x=y-c-u,k=i-y-c,S=r((T,L,j)=>Number.
isFinite(T)?L>j?(L+j)/2:Math.min(j,Math.max(L,T)):0,"clampOffset");markerView.offsetX=S(markerView.offsetX,
h,w),markerView.offsetY=S(markerView.offsetY,x,k)}r(clampMarkerViewOffset,"clampMarkerViewOffset");function applyMarkerTransform(){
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
height);const n=r((l,c,d=null,u=!1)=>{if(!l)return;const g=Math.max(0,l.x),y=Math.max(0,l.y),h=Math.
max(1,l.w),w=Math.max(1,l.h);d&&(t.fillStyle=d,t.fillRect(g,y,h,w)),t.save(),u&&t.setLineDash([6,4]),
t.strokeStyle=c,t.lineWidth=2,t.strokeRect(g+.5,y+.5,Math.max(1,h-1),Math.max(1,w-1)),t.restore()},"\
drawRect"),i=markerState.cropRect,a=i&&i.x===0&&i.y===0&&Math.abs(i.w-e.width)<1&&Math.abs(i.h-e.height)<
1;if(i&&(markerState.mode==="crop"||!a)){t.fillStyle="rgba(0,0,0,0.35)",t.fillRect(0,0,e.width,e.height);
const l=Math.max(0,i.x),c=Math.max(0,i.y),d=Math.max(1,i.w),u=Math.max(1,i.h);t.clearRect(l,c,d,u),markerState.
mode==="crop"?n(i,"rgba(250,204,21,0.9)"):n(i,"rgba(250,204,21,0.4)")}if(markerState.mode==="crop"||
markerState.mode!=="mosaic")return;(Array.isArray(markerState.mosaicRects)?markerState.mosaicRects:[]).
forEach(l=>n(l,"rgba(250,204,21,0.9)","rgba(250,204,21,0.10)")),markerState.mosaicPreviewRect&&n(markerState.
mosaicPreviewRect,"rgba(56,189,248,0.95)","rgba(56,189,248,0.14)",!0)}r(renderCropOverlay,"renderCro\
pOverlay");function collectImageUrlsForSend(){return collectAttachmentItemsForSend().map(e=>e.path)}
r(collectImageUrlsForSend,"collectImageUrlsForSend");function collectAttachmentItemsForSend(){const e=[],
t=new Map,n=r((a,o,l)=>{const c=normalizeAttachmentPath(a);if(!c)return;const d=normalizeAttachmentSource(
o),u=normalizeAttachmentDisplayName(l)||getAttachmentNameForPath(c),g=t.get(c);if(g===void 0){const w=e.
length;t.set(c,w),e.push({path:c,source:d,name:u});return}const y=e[g];if(!y)return;const h=normalizeAttachmentSource(
y.source);(h==="unknown"&&d!=="unknown"||h==="library"&&d==="upload")&&(y.source=d),!normalizeAttachmentDisplayName(
y.name)&&u&&(y.name=u)},"pushItem"),i=get("upload-list");return i&&i.querySelectorAll("[data-filenam\
e]").forEach(a=>{const o=a.getAttribute("data-filename");n(o,getRowAttachmentSource(a),getRowAttachmentName(
a));const l=a.getAttribute("data-original-filename");a.dataset.attachOriginal==="1"&&n(l,getRowOriginalAttachmentSource(
a),getAttachmentNameForPath(l))}),currentImageUrls&&currentImageUrls.length&&currentImageUrls.forEach(
a=>{n(a,getAttachmentSourceForPath(a),getAttachmentNameForPath(a))}),e}r(collectAttachmentItemsForSend,
"collectAttachmentItemsForSend");function collectUploadedImageUrlsForSend(){return collectAttachmentItemsForSend().
filter(e=>normalizeAttachmentSource(e.source)==="upload").map(e=>e.path)}r(collectUploadedImageUrlsForSend,
"collectUploadedImageUrlsForSend");function purgeUnsupportedAttachments(e=!0){const t=getModelMediaSupport(
get("model-select").value);let n=0,i=0;if(Array.isArray(currentImageUrls)&&currentImageUrls.length){
const o=[];currentImageUrls.forEach(l=>{const c=normalizeAttachmentPath(l);if(!c)return;const d=isAudioPath(
c),u=isVideoPath(c);if(d&&!t.audio||u&&!t.video){d&&(n+=1),u&&(i+=1);return}o.push(c)}),o.length!==currentImageUrls.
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
{modal:"marker"},"","/edit-image"),o&&(o.onload=()=>{if(!get("marker-stage")||!l)return;const u=Math.
max(1,Math.floor(o.clientWidth)),g=Math.max(1,Math.floor(o.clientHeight));l.width=u,l.height=g,l.style.
width=`${u}px`,l.style.height=`${g}px`,l.style.left="0px",l.style.top="0px",c&&(c.width=u,c.height=g,
c.style.width=`${u}px`,c.style.height=`${g}px`,c.style.left="0px",c.style.top="0px"),markerState.naturalWidth=
o.naturalWidth||u,markerState.naturalHeight=o.naturalHeight||g;const y=l.getContext("2d");y&&y.clearRect(
0,0,l.width,l.height),prepareMarkerBaseCanvas(o,u,g),saveMarkerHistory(),markerState.mode==="crop"&&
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
u=String(d.facingMode||"").toLowerCase();u==="user"||u==="environment"?cameraCaptureFacingMode=u:cameraCaptureFacingMode=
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
const l=await new Promise((d,u)=>{t.toBlob(g=>{g?d(g):u(new Error("\u753B\u50CF\u306E\u751F\u6210\u306B\u5931\u6557\u3057\u307E\u3057\u305F"))},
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
"gif"].includes(l),d=buildFileUrl(e),u=c?buildAttachmentPreviewUrl(e):d,g=`lib_${Date.now()}_${Math.
random().toString(36).slice(2,8)}`,y=document.createElement("div");y.className="upload-row ui-enter \
bg-gray-900/60 rounded p-2",y.dataset.uploadId=g,y.setAttribute("data-filename",e),y.dataset.fileSource=
n,y.dataset.displayName=o,y.dataset.defaultDisplayName=o,y.dataset.sendNameCustomized="";const h=escapeHtml(
o),w=c&&!browserFastModeEnabled?'<button class="upload-marker text-[10px] border rounded px-2 py-1">\
\u753B\u50CF\u7DE8\u96C6</button>':"",x=c?`<img src="${u}" loading="lazy" decoding="async" class="up\
load-preview w-12 h-12 object-cover rounded border border-gray-700 cursor-pointer" alt="${h}">`:'<di\
v class="upload-preview w-12 h-12 bg-gray-800 rounded border border-gray-700 flex items-center justi\
fy-center text-gray-400 text-sm cursor-pointer">FILE</div>';y.innerHTML=`
                <div class="flex items-center gap-3">
                    ${x}
                    <div class="flex-1 min-w-0">
                        <div class="truncate text-xs text-gray-200">${h}</div>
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
            `;const k=y.querySelector(".upload-preview");k&&(k.onclick=()=>openFileViewer(d,getRowAttachmentName(
y)||o));const S=y.querySelector(".upload-send-name");S&&(S.onclick=()=>promptRowAttachmentName(y));const T=y.
querySelector(".upload-remove");T&&(T.onclick=()=>{uploadCancelTokens.add(g),browserFastLocalFiles.delete(
g),decrementUploadTotal(g);const j=y.getAttribute("data-filename");j&&(currentImageUrls=currentImageUrls.
filter(D=>D!==j)),setRowMarkerState(y,!1),y.remove(),updateFilePreview(),i.children.length===0&&(i.innerHTML=
'<div class="text-xs text-gray-500">\u307E\u3060\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u304C\u3042\u308A\u307E\u305B\u3093\u3002</div>')});
const L=y.querySelector(".upload-marker");return L&&(L.onclick=()=>openMarkerModalForRow(y)),setAttachmentSourceForPath(
e,n),setAttachmentNameForPath(e,o),i.prepend(y),{row:y,bar:y.querySelector(".upload-progress > div"),
status:y.querySelector(".upload-status"),uploadId:g}}r(addStoredUploadRow,"addStoredUploadRow");function addUploadRow(e){
const t=get("upload-list");if(!t)return null;t.children.length===1&&t.children[0].classList.contains(
"text-gray-500")&&(t.innerHTML="");const n=`up_${Date.now()}_${Math.random().toString(36).slice(2,8)}`,
i=document.createElement("div");i.className="upload-row ui-enter bg-gray-900/60 rounded p-2",i.dataset.
uploadId=n,i.dataset.fileSource="upload";const a=normalizeAttachmentDisplayName(e.name||"file")||"fi\
le";i.dataset.displayName=a,i.dataset.defaultDisplayName=a,i.dataset.sendNameCustomized="";const o=escapeHtml(
a),l=e&&e.type&&e.type.startsWith("image/");let c='<div class="upload-preview w-12 h-12 bg-gray-800 \
rounded border border-gray-700 flex items-center justify-center text-gray-400 text-sm">FILE</div>';const d=l&&
!browserFastModeEnabled?'<button class="upload-marker text-[10px] border rounded px-2 py-1">\u753B\u50CF\u7DE8\u96C6</bu\
tton>':"";let u="";l?(u=URL.createObjectURL(e),c=`<img src="${u}" class="upload-preview w-12 h-12 ob\
ject-cover rounded border border-gray-700 cursor-pointer" alt="${o}">`):(u=URL.createObjectURL(e),c=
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
            `,u&&i.setAttribute("data-local-url",u);const g=i.querySelector(".upload-preview");g&&(g.
onclick=()=>{const x=i.getAttribute("data-filename"),k=x?buildFileUrl(x):i.getAttribute("data-local-\
url"),S=normalizeAttachmentDisplayName(i.dataset.displayName)||e.name||x||"";openFileViewer(k,S)});const y=i.
querySelector(".upload-remove");y&&(y.onclick=()=>{uploadCancelTokens.add(n),browserFastLocalFiles.delete(
n),decrementUploadTotal(n);const x=i.getAttribute("data-local-url");x&&URL.revokeObjectURL(x);const k=i.
getAttribute("data-filename");k&&(currentImageUrls=currentImageUrls.filter(S=>S!==k)),setRowMarkerState(
i,!1),i.remove(),updateFilePreview(),t.children.length===0&&(t.innerHTML='<div class="text-xs text-g\
ray-500">\u307E\u3060\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u304C\u3042\u308A\u307E\u305B\u3093\u3002</div>')});
const h=i.querySelector(".upload-marker");h&&(h.onclick=()=>openMarkerModalForRow(i));const w=i.querySelector(
".upload-send-name");return w&&(w.onclick=()=>promptRowAttachmentName(i)),t.prepend(i),{uploadId:n,row:i,
status:i.querySelector(".upload-status"),bar:i.querySelector(".upload-progress > div")}}r(addUploadRow,
"addUploadRow");const CHUNK_THRESHOLD_BYTES=20*1024*1024;async function uploadFileChunked(e,t){if(isUploadCancelled(
t)||!e)return!1;let n=!1;window.ConnectionMonitor&&(window.ConnectionMonitor.operationStarted(),n=!0);
try{const i=await apiFetch("/upload/init",{method:"POST",headers:{"Content-Type":"application/json",
"X-CSRF-Token":csrfToken},body:JSON.stringify({filename:e.name,size:e.size})}),a=await i.json();if(!i.
ok){const y=a&&a.error?a.error:"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u306B\u5931\u6557\u3057\u307E\u3057\u305F";
return t&&t.status&&(t.status.textContent="\u5931\u6557"),showToast(y,"error",!0),!1}const o=a.upload_id,
l=a.chunk_size||10*1024*1024,c=Math.ceil(e.size/l);for(let y=0;y<c;y++){const h=y*l,w=Math.min(e.size,
h+l),x=e.slice(h,w);if(!await new Promise(S=>{const T=new XMLHttpRequest;T.open("POST","/upload/chun\
k",!0),T.setRequestHeader("X-CSRF-Token",csrfToken),T.upload.onprogress=j=>{if(j.lengthComputable&&t&&
t.bar){const D=h+j.loaded,J=Math.min(100,Math.floor(D/e.size*100));t.bar.style.width=`${J}%`,t.status&&
(t.status.textContent=`${J}%`),t.uploadId&&updateGlobalUploadProgress(t.uploadId,J)}window.ConnectionMonitor&&
window.ConnectionMonitor.reportActivity()},T.onload=()=>{T.status>=200&&T.status<300?S(!0):S(!1)},T.
onerror=()=>S(!1);const L=new FormData;L.append("upload_id",o),L.append("index",String(y)),L.append(
"total",String(c)),L.append("chunk",x,e.name),T.send(L)}))return t&&t.status&&(t.status.textContent=
"\u5931\u6557"),showToast("\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0),!1}t&&t.status&&(t.status.textContent="\u51E6\u7406\u4E2D...");const d=await apiFetch("/\
upload/complete",{method:"POST",headers:{"Content-Type":"application/json","X-CSRF-Token":csrfToken},
body:JSON.stringify({upload_id:o})}),u=await d.json();if(d.ok&&u&&u.filename){if(isUploadCancelled(t))
return t.row&&t.row.parentNode&&t.row.remove(),!1;if(t&&t.row){const w=t.row.getAttribute("data-loca\
l-url");w&&URL.revokeObjectURL(w),t.row.removeAttribute("data-local-url");const x=t.row.querySelector(
"img.upload-preview");if(x){const k=u.filename.replace(/^\d+\//,"");x.src=buildAttachmentPreviewUrl(
k)}}const y=normalizeAttachmentPath(u.filename);if(y&&currentImageUrls.push(y),t&&t.row&&(t.row.setAttribute(
"data-filename",y||u.filename),setRowAttachmentSource(t.row,"upload"),y)){const w=isRowAttachmentNameCustomized(
t.row),x=defaultAttachmentDisplayName(y),k=w&&normalizeAttachmentDisplayName(t.row.dataset.displayName)||
x;t.row.dataset.defaultDisplayName=x,setRowAttachmentName(t.row,k)}return y&&setAttachmentSourceForPath(
y,"upload"),t&&t.status&&(t.status.textContent="\u5B8C\u4E86"),updateFilePreview(),(Array.isArray(u.
filenames)&&u.filenames.length?u.filenames:[u.filename]).forEach(w=>addLibraryFileFromPath(w)),!0}const g=u&&
u.error?u.error:"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u306B\u5931\u6557\u3057\u307E\u3057\u305F";return t&&
t.status&&(t.status.textContent="\u5931\u6557"),showToast(g,"error",!0),!1}catch{return t&&t.status&&
(t.status.textContent="\u5931\u6557"),showToast("\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u4E2D\u306B\u30A8\u30E9\u30FC\u304C\u767A\u751F\u3057\u307E\u3057\u305F",
"error",!0),!1}finally{n&&window.ConnectionMonitor&&window.ConnectionMonitor.operationEnded()}}r(uploadFileChunked,
"uploadFileChunked");function uploadFileWithProgress(e,t,n={}){return new Promise(i=>{if(e&&e.size>CHUNK_THRESHOLD_BYTES){
uploadFileChunked(e,t).then(i);return}if(isUploadCancelled(t)){i(!1);return}let a=!1;window.ConnectionMonitor&&
(window.ConnectionMonitor.operationStarted(),a=!0);const o=r(()=>{a&&window.ConnectionMonitor&&(window.
ConnectionMonitor.operationEnded(),a=!1)},"finishUploadOp"),l=new XMLHttpRequest;l.open("POST",CHAT_CONFIG.
urls.upload,!0),l.setRequestHeader("X-CSRF-Token",csrfToken),l.upload.onprogress=d=>{if(d.lengthComputable&&
t&&t.bar){const u=Math.min(100,Math.floor(d.loaded/d.total*100));t.bar.style.width=`${u}%`,t.status&&
(t.status.textContent=`${u}%`),t.uploadId&&updateGlobalUploadProgress(t.uploadId,u)}window.ConnectionMonitor&&
window.ConnectionMonitor.reportActivity()},l.onload=()=>{let d={};try{d=JSON.parse(l.responseText||"\
{}")}catch{}if(l.status>=200&&l.status<300&&d&&d.filename){if(isUploadCancelled(t)){t.row&&t.row.parentNode&&
t.row.remove(),o(),i(!1);return}if(t&&t.row){const y=t.row.getAttribute("data-local-url");y&&URL.revokeObjectURL(
y),t.row.removeAttribute("data-local-url");const h=t.row.querySelector("img.upload-preview");if(h){const w=d.
filename.replace(/^\d+\//,"");h.src=buildAttachmentPreviewUrl(w)}}const u=normalizeAttachmentPath(d.
filename);if(u&&currentImageUrls.push(u),t&&t.row&&(t.row.setAttribute("data-filename",u||d.filename),
setRowAttachmentSource(t.row,"upload"),u)){const y=isRowAttachmentNameCustomized(t.row),h=defaultAttachmentDisplayName(
u),w=y&&normalizeAttachmentDisplayName(t.row.dataset.displayName)||h;t.row.dataset.defaultDisplayName=
h,setRowAttachmentName(t.row,w)}u&&setAttachmentSourceForPath(u,"upload"),t&&t.status&&(t.status.textContent=
"\u5B8C\u4E86"),updateFilePreview(),(Array.isArray(d.filenames)&&d.filenames.length?d.filenames:[d.filename]).
forEach(y=>addLibraryFileFromPath(y)),o(),i(!0)}else{const u=[502,503,504].includes(l.status)||l.status>=
520&&l.status<=527;if(n.cameraCapture&&u&&!d.error&&!isUploadCancelled(t)){t&&t.status&&(t.status.textContent=
"\u5206\u5272\u3057\u3066\u518D\u9001\u4E2D..."),o(),uploadFileChunked(e,t).then(i);return}const g=d&&
d.error?d.error:"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u306B\u5931\u6557\u3057\u307E\u3057\u305F";t&&
t.status&&(t.status.textContent="\u5931\u6557"),showToast(g,"error",!0),o(),i(!1)}},l.onerror=()=>{t&&
t.status&&(t.status.textContent="\u5931\u6557"),showToast("\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u4E2D\u306B\u30A8\u30E9\u30FC\u304C\u767A\u751F\u3057\u307E\u3057\u305F",
"error",!0),o(),i(!1)};const c=new FormData;c.append("file",e),l.send(c)})}r(uploadFileWithProgress,
"uploadFileWithProgress");function isVideoFile(e){return e?e.type&&e.type.startsWith("video/")?!0:VIDEO_EXTS.
includes(getFileExt(e.name||"")):!1}r(isVideoFile,"isVideoFile");function isAudioFile(e){return e?e.
type&&e.type.startsWith("audio/")?!0:AUDIO_EXTS.includes(getFileExt(e.name||"")):!1}r(isAudioFile,"i\
sAudioFile");function encodeWav(e,t){let n=0;e.forEach(u=>{n+=u.length});const i=new Float32Array(n);
let a=0;e.forEach(u=>{i.set(u,a),a+=u.length});const o=new ArrayBuffer(44+i.length*2),l=new DataView(
o),c=r((u,g)=>{for(let y=0;y<g.length;y++)l.setUint8(u+y,g.charCodeAt(y))},"writeString");c(0,"RIFF"),
l.setUint32(4,36+i.length*2,!0),c(8,"WAVE"),c(12,"fmt "),l.setUint32(16,16,!0),l.setUint16(20,1,!0),
l.setUint16(22,1,!0),l.setUint32(24,t,!0),l.setUint32(28,t*2,!0),l.setUint16(32,2,!0),l.setUint16(34,
16,!0),c(36,"data"),l.setUint32(40,i.length*2,!0);let d=44;for(let u=0;u<i.length;u++){const g=Math.
max(-1,Math.min(1,i[u]));l.setInt16(d,g<0?g*32768:g*32767,!0),d+=2}return new Blob([l],{type:"audio/\
wav"})}r(encodeWav,"encodeWav");function pickAudioRecorderType(){if(typeof MediaRecorder=="undefined")
return"";const e=["audio/webm;codecs=opus","audio/webm","audio/ogg;codecs=opus","audio/ogg"];for(const t of e)
if(MediaRecorder.isTypeSupported(t))return t;return""}r(pickAudioRecorderType,"pickAudioRecorderType");
function updateUploadRowFile(e,t){if(!e||!e.row||!t)return;const n=e.row.querySelector(".truncate"),
i=isRowAttachmentNameCustomized(e.row),a=i?normalizeAttachmentDisplayName(e.row.dataset.displayName)||
"file":normalizeAttachmentDisplayName(t.name||"file")||"file";n&&(n.textContent=a),e.row.dataset.displayName=
a,i||(e.row.dataset.defaultDisplayName=a);const o=e.row.getAttribute("data-local-url");o&&URL.revokeObjectURL(
o);const l=URL.createObjectURL(t);e.row.setAttribute("data-local-url",l);const c=t.type&&t.type.startsWith(
"image/"),d=escapeHtml(a),u=c?`<img src="${l}" class="upload-preview w-12 h-12 object-cover rounded \
border border-gray-700 cursor-pointer" alt="${d}">`:'<div class="upload-preview w-12 h-12 bg-gray-80\
0 rounded border border-gray-700 flex items-center justify-center text-gray-400 text-sm cursor-point\
er">FILE</div>',g=e.row.querySelector(".upload-preview");g&&(g.outerHTML=u);const y=e.row.querySelector(
".upload-preview");y&&(y.onclick=()=>{const w=e.row.getAttribute("data-filename"),x=w?buildFileUrl(w):
e.row.getAttribute("data-local-url");openFileViewer(x,getRowAttachmentName(e.row)||a||w||"")});const h=e.
row.querySelector(".upload-marker");h&&h.classList.toggle("hidden",!c),c||(setRowMarkerState(e.row,!1),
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
l=markerView.scale,c={x:0,y:0},d={x:0,y:0},u=[],g=16,y="",h=null,w=null,x=null,k=null,S=null,T=!1,L=null;
const j=r(G=>{const K=e.getBoundingClientRect(),le=(G.clientX-K.left)*(e.width/K.width),ce=(G.clientY-
K.top)*(e.height/K.height);return{x:le,y:ce}},"getPoint"),D=r((G,K)=>({x:(G.x+K.x)/2,y:(G.y+K.y)/2}),
"getMid"),J=r((G,K)=>Math.hypot(G.x-K.x,G.y-K.y),"getDist");let H=!1;const I=r(()=>{w||(w=document.createElement(
"canvas"),x=w.getContext("2d")),k||(k=document.createElement("canvas"),S=k.getContext("2d")),(w.width!==
e.width||w.height!==e.height)&&(w.width=e.width,w.height=e.height),(k.width!==e.width||k.height!==e.
height)&&(k.width=e.width,k.height=e.height)},"ensureDrawBuffers"),M=r(()=>{if(!t||!w||!k)return;const G=markerState.
maskMode?1:Math.max(MARKER_OPACITY_MIN_ALPHA,Math.min(1,Number(markerState.opacity)||.6));t.clearRect(
0,0,e.width,e.height),t.drawImage(w,0,0),t.save(),t.globalAlpha=G,t.drawImage(k,0,0),t.restore()},"r\
enderDrawPreview"),P=r(()=>{S&&(S.strokeStyle=y,S.fillStyle=y,S.lineWidth=g,S.lineCap="round",S.lineJoin=
"round")},"applyMarkerBrush"),R=r(G=>{if(!G)return!1;if(u.length===0)return u.push(G),!0;const K=u[u.
length-1],le=G.x-K.x,ce=G.y-K.y,ee=Math.hypot(le,ce),de=Math.max(.35,g*.04);if(ee<de)return!1;const Y=Math.
max(1,g*.25),_e=Math.max(1,Math.ceil(ee/Y));for(let we=1;we<=_e;we++){const xe=we/_e;u.push({x:K.x+le*
xe,y:K.y+ce*xe})}return!0},"appendStrokePoint"),N=r(()=>{if(S&&(S.clearRect(0,0,k.width,k.height),u.
length!==0)){if(P(),u.length===1){const G=u[0];S.beginPath(),S.arc(G.x,G.y,g/2,0,Math.PI*2),S.fill();
return}if(S.beginPath(),S.moveTo(u[0].x,u[0].y),u.length===2)S.lineTo(u[1].x,u[1].y);else{for(let le=1;le<
u.length-2;le++){const ce=u[le],ee=u[le+1],de=D(ce,ee);S.quadraticCurveTo(ce.x,ce.y,de.x,de.y)}const G=u[u.
length-2],K=u[u.length-1];S.quadraticCurveTo(G.x,G.y,K.x,K.y)}S.stroke()}},"renderStrokeLayer"),V=r(
(G,K)=>{if(!G||!K)return null;const le=Math.min(G.x,K.x),ce=Math.min(G.y,K.y),ee=Math.abs(G.x-K.x),de=Math.
abs(G.y-K.y);return{x:le,y:ce,w:ee,h:de}},"normalizeMosaicRect"),E=r(G=>{const K=n?Number(n.value||16):
16,le=Math.max(6,Math.floor(K)),ce=Math.floor(le/2);return{x:G.x-ce,y:G.y-ce,w:le,h:le}},"buildMosai\
cRectFromPoint"),F=r(()=>{const G=document.createElement("canvas");G.width=e.width,G.height=e.height;
const K=G.getContext("2d");if(!K)return null;markerState.baseCanvas&&K.drawImage(markerState.baseCanvas,
0,0),K.drawImage(e,0,0);try{return K.getImageData(0,0,e.width,e.height)}catch{return null}},"getMosa\
icSourceImageData"),U=r(G=>{if(!t||!G)return!1;const K=F();if(!K)return!1;const le=n?Number(n.value||
16):16,ce=Math.max(4,Math.floor(le/2)),ee=Math.max(0,Math.floor(G.x)),de=Math.max(0,Math.floor(G.y)),
Y=Math.min(e.width,Math.ceil(G.x+G.w)),_e=Math.min(e.height,Math.ceil(G.y+G.h));if(Y<=ee||_e<=de)return!1;
for(let we=de;we<_e;we+=ce)for(let xe=ee;xe<Y;xe+=ce){const Oe=Math.min(ce,Y-xe),Ce=Math.min(ce,_e-we),
lt=Math.min(e.width-1,Math.max(0,xe+Math.floor(Oe/2))),ye=(Math.min(e.height-1,Math.max(0,we+Math.floor(
Ce/2)))*e.width+lt)*4,pe=K.data[ye],ie=K.data[ye+1],Ye=K.data[ye+2];t.fillStyle=`rgb(${pe},${ie},${Ye}\
)`,t.fillRect(xe,we,Oe,Ce)}return!0},"applyMosaicRect"),B=r(G=>{if(!t)return;if(i.set(G.pointerId,{x:G.
clientX,y:G.clientY}),i.size>=2){const le=Array.from(i.values()),ce=le[0],ee=le[1];a=!0,H=!1,u=[],T=
!1,L=null,h=null,markerState.mosaicPreviewRect=null,o=J(ce,ee)||1,l=markerView.scale,c={x:markerView.
offsetX,y:markerView.offsetY},d=D(ce,ee),renderCropOverlay(),e.setPointerCapture&&e.setPointerCapture(
G.pointerId),G.preventDefault();return}if(a||markerState.mode==="crop")return;H=!0;const K=j(G);if(markerState.
mode==="auto"&&markerState.maskMode)h=K;else if(markerState.mode==="mosaic")T=!0,L=K,markerState.mosaicPreviewRect=
E(K),renderCropOverlay();else{if(I(),!x||!S)return;x.clearRect(0,0,w.width,w.height),x.drawImage(e,0,
0),S.clearRect(0,0,k.width,k.height),g=n?Number(n.value||16):16,y=markerState.maskMode?"#ffffff":normalizeMarkerHexColor(
markerState.colorHex),u=[],R(K),N(),markerState.hasStroke=!0,M()}e.setPointerCapture&&e.setPointerCapture(
G.pointerId),G.preventDefault()},"start"),q=r(G=>{if(i.has(G.pointerId)&&i.set(G.pointerId,{x:G.clientX,
y:G.clientY}),a&&i.size>=2){const le=Array.from(i.values()),ce=le[0],ee=le[1],de=D(ce,ee),Y=J(ce,ee)||
1,_e=l*(Y/o);markerView.scale=Math.min(markerView.maxScale,Math.max(markerView.minScale,_e)),markerView.
offsetX=c.x+(de.x-d.x),markerView.offsetY=c.y+(de.y-d.y),applyMarkerTransform(),G.preventDefault();return}
if(!H||!t)return;if(markerState.mode==="auto"&&markerState.maskMode){G.preventDefault();return}const K=j(
G);if(markerState.mode==="mosaic"){if(!T||!L)return;markerState.mosaicPreviewRect=V(L,K)||E(K),renderCropOverlay()}else
R(K)&&(N(),M());G.preventDefault()},"move"),te=r(G=>{const K=H;if(i.delete(G.pointerId),i.size<2&&(a=
!1),i.size===0){H=!1;const le=K&&G.type!=="pointercancel"&&markerState.mode==="auto"&&markerState.maskMode&&
h?fillMaskSimilarRegion(h):!1;if(h=null,K&&t&&markerState.mode==="draw"&&u.length>0&&(N(),M()),K&&markerState.
mode==="mosaic"&&L){const ce=j(G);let ee=V(L,ce);(!ee||ee.w<2||ee.h<2)&&(ee=E(L)),U(ee)&&(markerState.
hasStroke=!0,markerState.mosaicRects.push(ee))}u=[],T=!1,L=null,markerState.mosaicPreviewRect=null,renderCropOverlay(),
K&&(markerState.mode!=="auto"||le)&&saveMarkerHistory()}e.releasePointerCapture&&e.releasePointerCapture(
G.pointerId),G.preventDefault()},"end");e.addEventListener("pointerdown",B),e.addEventListener("poin\
termove",q),e.addEventListener("pointerup",te),e.addEventListener("pointercancel",te)}r(initMarkerCanvas,
"initMarkerCanvas");function fillMaskSimilarRegion(e){var H;const t=get("marker-canvas"),n=markerState.
baseImageData;if(!t||!n)return showToast("\u753B\u50CF\u306E\u8272\u3092\u8AAD\u307F\u53D6\u308C\u307E\u305B\u3093\u3067\u3057\u305F",
"error",!0),!1;const i=n.width,a=n.height,o=Math.floor(e.x),l=Math.floor(e.y);if(o<0||l<0||o>=i||l>=
a)return!1;const c=n.data,d=l*i+o,u=d*4;if(c[u+3]<16)return!1;const g=c[u],y=c[u+1],h=c[u+2],w=Number(
((H=get("marker-auto-tolerance"))==null?void 0:H.value)||32),x=new Uint8Array(i*a),k=[d],S=[],T=25e4,
L=r(I=>{const M=I*4;return c[M+3]>=16&&Math.max(Math.abs(c[M]-g),Math.abs(c[M+1]-y),Math.abs(c[M+2]-
h))<=w},"matches");for(x[d]=1;k.length;){const I=k.pop();if(x[I]===2||!L(I))continue;const M=Math.floor(
I/i);let P=I%i,R=P;for(;P>0&&x[M*i+P-1]!==2&&L(M*i+P-1);)P--;for(;R+1<i&&x[M*i+R+1]!==2&&L(M*i+R+1);)
R++;for(let N=P;N<=R;N++)x[M*i+N]=2;if(S.push(M,P,R+1),S.length/3>T)return showToast("\u7BC4\u56F2\u304C\u8907\u96D1\u3067\u3059\u3002\u8A31\u5BB9\u5DEE\u3092\u4E0B\u3052\
\u3066\u304F\u3060\u3055\u3044","error",!0),!1;for(const N of[M-1,M+1]){if(N<0||N>=a)continue;let V=P;
for(;V<=R;){const E=N*i+V;if(x[E]===0&&L(E))for(x[E]=1,k.push(E);V+1<=R&&x[N*i+V+1]===0&&L(N*i+V+1);)
V++,x[N*i+V]=1;V++}}}if(!S.length)return!1;const j=t.getContext("2d");if(!j)return!1;const D=j.getImageData(
0,0,i,a),J=D.data;for(let I=0;I<S.length;I+=3){const M=S[I]*i+S[I+1],P=S[I]*i+S[I+2];for(let R=M;R<P;R++){
const N=R*4;J[N]=J[N+1]=J[N+2]=J[N+3]=255}}return j.putImageData(D,0,0),markerState.hasStroke=!0,!0}
r(fillMaskSimilarRegion,"fillMaskSimilarRegion");function initCropCanvas(){const e=get("marker-crop-\
canvas");if(!e)return;const t=e.getContext("2d"),n=new Map;let i=!1,a=null,o=null,l=null,c=!1,d=0,u=markerView.
scale,g={x:0,y:0},y={x:0,y:0};const h=8,w=14,x=r((I,M,P)=>Math.min(P,Math.max(M,I)),"clamp"),k=r(I=>{
const M=e.getBoundingClientRect(),P=(I.clientX-M.left)*(e.width/M.width),R=(I.clientY-M.top)*(e.height/
M.height);return{x:P,y:R}},"getPoint"),S=r((I,M)=>({x:(I.x+M.x)/2,y:(I.y+M.y)/2}),"getMid"),T=r((I,M)=>Math.
hypot(I.x-M.x,I.y-M.y),"getDist"),L=r(()=>(markerState.cropRect||resetCropRectToFull(),markerState.cropRect),
"ensureCropRect"),j=r((I,M)=>{if(!M)return"move";const P=M.x,R=M.y,N=M.x+M.w,V=M.y+M.h,E=Math.abs(I.
x-P)<=w,F=Math.abs(I.x-N)<=w,U=Math.abs(I.y-R)<=w,B=Math.abs(I.y-V)<=w;if(E&&U)return"nw";if(F&&U)return"\
ne";if(E&&B)return"sw";if(F&&B)return"se";if(U)return"n";if(B)return"s";if(E)return"w";if(F)return"e";
if(I.x>P+w&&I.x<N-w&&I.y>R+w&&I.y<V-w)return"move";const te=I.x<P?"left":I.x>N?"right":null,G=I.y<R?
"top":I.y>V?"bottom":null;if(te&&G){if(te==="left"&&G==="top")return"nw";if(te==="right"&&G==="top")
return"ne";if(te==="left"&&G==="bottom")return"sw";if(te==="right"&&G==="bottom")return"se"}return te?
te==="left"?"w":"e":G?G==="top"?"n":"s":"move"},"hitTest"),D=r(I=>{if(markerState.mode!=="crop")return;
if(n.set(I.pointerId,{x:I.clientX,y:I.clientY}),n.size>=2){const R=Array.from(n.values()),N=R[0],V=R[1];
c=!0,i=!1,d=T(N,V)||1,u=markerView.scale,g={x:markerView.offsetX,y:markerView.offsetY},y=S(N,V),e.setPointerCapture&&
e.setPointerCapture(I.pointerId),I.preventDefault();return}if(c)return;i=!0;const M=k(I),P=L();o=j(M,
P),a=M,l=P?{x:P.x,y:P.y,w:P.w,h:P.h}:null,renderCropOverlay(),e.setPointerCapture&&e.setPointerCapture(
I.pointerId),I.preventDefault()},"start"),J=r(I=>{if(markerState.mode!=="crop")return;if(n.has(I.pointerId)&&
n.set(I.pointerId,{x:I.clientX,y:I.clientY}),c&&n.size>=2){const te=Array.from(n.values()),G=te[0],K=te[1],
le=S(G,K),ce=T(G,K)||1,ee=u*(ce/d);markerView.scale=Math.min(markerView.maxScale,Math.max(markerView.
minScale,ee)),markerView.offsetX=g.x+(le.x-y.x),markerView.offsetY=g.y+(le.y-y.y),applyMarkerTransform(),
renderCropOverlay(),I.preventDefault();return}if(!i||!a||!l)return;const M=k(I),P=e.width,R=e.height,
N={x:l.x,y:l.y,w:l.w,h:l.h},V=l.x+l.w,E=l.y+l.h,F=r(()=>{const te=x(M.x,0,V-h);N.x=te,N.w=V-te},"app\
lyW"),U=r(()=>{N.w=x(M.x-l.x,h,P-l.x)},"applyE"),B=r(()=>{const te=x(M.y,0,E-h);N.y=te,N.h=E-te},"ap\
plyN"),q=r(()=>{N.h=x(M.y-l.y,h,R-l.y)},"applyS");switch(o){case"move":{const te=M.x-a.x,G=M.y-a.y;N.
x=x(l.x+te,0,P-l.w),N.y=x(l.y+G,0,R-l.h);break}case"w":F();break;case"e":U();break;case"n":B();break;case"\
s":q();break;case"nw":B(),F();break;case"ne":B(),U();break;case"sw":q(),F();break;case"se":q(),U();break;default:
break}N.x=x(N.x,0,P-N.w),N.y=x(N.y,0,R-N.h),markerState.cropRect=N,renderCropOverlay(),I.preventDefault()},
"move"),H=r(I=>{n.delete(I.pointerId),n.size<2&&(c=!1),n.size===0&&(renderCropOverlay(),i=!1,a=null,
o=null,l=null),e.releasePointerCapture&&e.releasePointerCapture(I.pointerId),I.preventDefault()},"en\
d");e.addEventListener("pointerdown",D),e.addEventListener("pointermove",J),e.addEventListener("poin\
terup",H),e.addEventListener("pointercancel",H),e.addEventListener("pointerleave",H)}r(initCropCanvas,
"initCropCanvas");async function saveMarkerToRow(){const e=markerState.row,t=get("marker-image"),n=get(
"marker-canvas");if(!e||!t||!n)return;const i=get("marker-attach-original");i&&(e.dataset.attachOriginal=
i.checked?"1":"");let a=document.createElement("canvas");const o=markerState.naturalWidth||t.naturalWidth||
n.width,l=markerState.naturalHeight||t.naturalHeight||n.height;if(markerState.maskMode){if(!markerState.
hasStroke){showToast("\u524A\u9664\u3059\u308B\u7BC4\u56F2\u3092\u767D\u304F\u5857\u3063\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}const S=document.createElement("canvas");S.width=o,S.height=l;const T=S.getContext(
"2d");if(!T)return;T.fillStyle="#000000",T.fillRect(0,0,o,l),T.drawImage(n,0,0,o,l);const L=await new Promise(
J=>S.toBlob(J,"image/png"));if(!L){showToast("\u30DE\u30B9\u30AF\u753B\u50CF\u306E\u751F\u6210\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0);return}const j=(markerState.filename||"image").replace(/\.[^/.]+$/,"");await uploadMaskFile(
new File([L],`${j}_mask.png`,{type:"image/png"}))&&(window.closeMarkerModal(),markerState.row=null,markerState.
maskMode=!1);return}a.width=o,a.height=l;const c=a.getContext("2d");if(!c)return;if(c.drawImage(t,0,
0,o,l),c.drawImage(n,0,0,o,l),markerState.cropRect){const S=o/n.width,T=l/n.height,L=Math.max(0,Math.
floor(markerState.cropRect.x*S)),j=Math.max(0,Math.floor(markerState.cropRect.y*T)),D=Math.min(o,Math.
max(1,Math.floor(markerState.cropRect.w*S))),J=Math.min(l,Math.max(1,Math.floor(markerState.cropRect.
h*T))),H=document.createElement("canvas");H.width=D,H.height=J;const I=H.getContext("2d");I&&(I.drawImage(
a,L,j,D,J,0,0,D,J),a=H)}const d=await new Promise(S=>a.toBlob(S,"image/png",.92));if(!d){showToast("\
\u7DE8\u96C6\u753B\u50CF\u306E\u751F\u6210\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",!0);return}
const g=(markerState.filename||"marked.png").replace(/\.[^/.]+$/,""),y=new File([d],`${g}_marked.png`,
{type:"image/png"}),h={row:e,uploadId:e.dataset.uploadId,status:e.querySelector(".upload-status"),bar:e.
querySelector(".upload-progress > div")};h.status&&(h.status.textContent="\u7DE8\u96C6\u53CD\u6620\u4E2D..."),
updateUploadRowFile(h,y);const w=e.getAttribute("data-filename"),x=getRowAttachmentSource(e);w&&!e.dataset.
originalFilename&&(e.dataset.originalFilename=w,e.dataset.originalSource=x,setAttachmentSourceForPath(
w,x)),await uploadFileWithProgress(y,h)?(w&&(currentImageUrls=currentImageUrls.filter(S=>S!==w)),setRowAttachmentSource(
e,"upload"),setRowMarkerState(e,!0)):showToast("\u7DE8\u96C6\u753B\u50CF\u306E\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0),updateFilePreview(),window.closeMarkerModal(),markerState.row=null,markerState.maskMode=
!1}r(saveMarkerToRow,"saveMarkerToRow");async function extractAudioFromVideo(e,t){return!isVideoFile(
e)||!HTMLMediaElement.prototype.captureStream?null:(t&&t.status&&(t.status.textContent="\u97F3\u58F0\u62BD\u51FA\u4E2D..."),
new Promise(n=>{const i=document.createElement("video");i.preload="auto",i.muted=!0,i.playsInline=!0,
i.src=URL.createObjectURL(e);let a=null,o=null,l=null,c=null,d=[],u=null;const g=r(()=>{u&&clearTimeout(
u);try{URL.revokeObjectURL(i.src)}catch{}try{i.remove()}catch{}if(a&&a.getTracks().forEach(h=>h.stop()),
l)try{l.disconnect()}catch{}if(c)try{c.disconnect()}catch{}if(o)try{o.close()}catch{}},"cleanup"),y=r(
()=>{g(),n(null)},"fail");i.onloadedmetadata=async()=>{try{a=i.captureStream();const h=a.getAudioTracks();
if(!h||!h.length)return y();o=new(window.AudioContext||window.webkitAudioContext)({sampleRate:16e3}),
c=o.createMediaStreamSource(new MediaStream(h)),l=o.createScriptProcessor(4096,1,1),l.onaudioprocess=
x=>{const k=x.inputBuffer.getChannelData(0);d.push(new Float32Array(k))},c.connect(l),l.connect(o.destination);
const w=isFinite(i.duration)?Math.max(1,Math.ceil(i.duration*1e3)):0;w>0&&(u=setTimeout(()=>{const x=(e.
name||"video").replace(/\.[^/.]+$/,""),k=encodeWav(d,o.sampleRate),S=new File([k],`${x}.audio.wav`,{
type:"audio/wav"});g(),n(S)},w+250)),await i.play(),i.onended=()=>{const x=(e.name||"video").replace(
/\.[^/.]+$/,""),k=encodeWav(d,o.sampleRate),S=new File([k],`${x}.audio.wav`,{type:"audio/wav"});g(),
n(S)}}catch{y()}},i.onerror=()=>y()}))}r(extractAudioFromVideo,"extractAudioFromVideo");async function handleFiles(e,t={}){
if(!e||!e.length)return;const n=Array.from(e).filter(Boolean);if(!n.length)return;const i=n,a=uploadGeneration;
t.openModal!==!1?openUploadModal():syncUploadRowsFromCurrent(),uploadProgressState.total+=i.length,uploadProgressState.
active+=i.length,updateFilePreview();const o=!!(get("upload-audio-only")&&get("upload-audio-only").checked),
l=getModelMediaSupport(get("model-select").value),c=r(async h=>{let w=null;if(a!==uploadGeneration)return!1;
try{if(isAudioFile(h)&&!l.audio)return showToast("\u3053\u306E\u30E2\u30C7\u30EB\u306F\u97F3\u58F0\u5165\u529B\u306B\u5BFE\u5FDC\u3057\u3066\u3044\u307E\u305B\u3093",
"error",!0),uploadProgressState.total>0&&uploadProgressState.total--,uploadProgressState.active>0&&uploadProgressState.
active--,!1;if(isVideoFile(h)&&!l.video)return showToast("\u3053\u306E\u30E2\u30C7\u30EB\u306F\u52D5\u753B\u5165\u529B\u306B\u5BFE\u5FDC\u3057\u3066\u3044\u307E\u305B\u3093",
"error",!0),uploadProgressState.total>0&&uploadProgressState.total--,uploadProgressState.active>0&&uploadProgressState.
active--,!1;if(browserFastModeEnabled&&(!h.type||!h.type.startsWith("image/")))return showToast("\u9AD8\u901F\u30E2\
\u30FC\u30C9\u3067\u306F\u753B\u50CF\u30D5\u30A1\u30A4\u30EB\u3060\u3051\u3092\u6DFB\u4ED8\u3067\u304D\u307E\u3059",
"error",!0),uploadProgressState.total>0&&uploadProgressState.total--,uploadProgressState.active>0&&uploadProgressState.
active--,!1;const x=addUploadRow(h);x.generation=a,updateFilePreview(),w=x.uploadId,uploadProgressState.
perFilePct[w]=0;let k=h;if(o&&isVideoFile(h)){const T=await extractAudioFromVideo(h,x);T?(k=T,updateUploadRowFile(
x,T),x&&x.status&&(x.status.textContent="\u97F3\u58F0\u306E\u307F")):(x&&x.status&&(x.status.textContent=
"\u62BD\u51FA\u5931\u6557: \u52D5\u753B\u9001\u4FE1"),showToast("\u97F3\u58F0\u62BD\u51FA\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002\u52D5\u753B\u306E\u307E\u307E\u9001\u4FE1\u3057\u307E\u3059\u3002",
"error",!0))}if(!t.skipCompression&&h.type.startsWith("image/"))try{k=await applyImageCompression(h,
readComposerCompression()),k!==h&&updateUploadRowFile(x,k)}catch{}if(isUploadCancelled(x))return!1;if(browserFastModeEnabled){
const T=Array.from(browserFastLocalFiles.values()).reduce((L,j)=>L+Number(j.file&&j.file.size||0),0);
return browserFastLocalFiles.size>=BROWSER_FAST_MAX_IMAGES||T+k.size>BROWSER_FAST_MAX_BYTES?(x&&x.status&&
(x.status.textContent="\u4E0A\u9650\u8D85\u904E"),x&&x.row&&x.row.remove(),showToast("\u9AD8\u901F\u30E2\u30FC\u30C9\u306E\u753B\u50CF\u306F4\u679A\u30FB\u5408\u8A08\
12MB\u307E\u3067\u3067\u3059","error",!0),!1):(browserFastLocalFiles.set(x.uploadId,{file:k,rowObj:x}),
x.status&&(x.status.textContent="\u30ED\u30FC\u30AB\u30EB\u4FDD\u6301\uFF08\u672A\u4FDD\u5B58\uFF09"),
x.bar&&(x.bar.style.width="100%"),x.row&&(x.row.dataset.browserFastLocal="1"),!0)}const S=await uploadFileWithProgress(
k,x,t);if(!S&&t.cameraCapture&&!isUploadCancelled(x)){const T=document.createElement("button");T.className=
"text-xs border border-gray-700 rounded px-2 py-1",T.textContent="\u518D\u8A66\u884C",T.onclick=()=>{
if(isUploadCancelled(x))return;T.disabled=!0;const L=x.row.getAttribute("data-local-url");L&&URL.revokeObjectURL(
L),x.row.remove(),handleFiles([k],{...t,openModal:!0,skipCompression:!0})},x.row.appendChild(T)}return S}finally{
a===uploadGeneration&&(w&&uploadProgressState.perFilePct.hasOwnProperty(w)&&(delete uploadProgressState.
perFilePct[w],uploadProgressState.completed++,uploadProgressState.active--),uploadProgressState.active<=
0&&(uploadProgressState.total=0,uploadProgressState.completed=0,uploadProgressState.active=0,uploadProgressState.
perFilePct={}),updateFilePreview())}},"processOne"),d=new Array(i.length).fill(!1);let u=0;const g=Math.
min(UPLOAD_CONCURRENCY,i.length),y=Array.from({length:g}).map(async()=>{for(;;){const h=u++;if(h>=i.
length)break;d[h]=await c(i[h])}});return await Promise.all(y),d}r(handleFiles,"handleFiles"),get("c\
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
e||""),n=t.split(/\r?\n/),i=[],a=[],o=/^(\s*)(`{3,}|~{3,})(.*)$/;let l=null,c="",d=[];for(const y of n){
if(!l){const x=y.match(o);if(x){l=x[2],c=String(x[3]||"").trim(),d=[],i.push({lang:c,code:"",open:!0}),
a.push('<div class="canvas-code-placeholder">Canvas\u3067\u8868\u793A\u4E2D</div>');continue}a.push(
y);continue}const h=String(y||"").trim();if(h&&h.replace(/\s+/g,"")===l){const x=i[i.length-1];x&&(x.
code=d.join(`
`),x.open=!1),l=null,c="",d=[];continue}d.push(y);const w=i[i.length-1];w&&(w.code=d.join(`
`))}if(l&&i.length){const y=i[i.length-1];y&&(y.code=d.join(`
`),y.open=!0)}const u=i.map((y,h)=>normalizeCanvasBlock(y,h)),g=selectCanvasPreviewBlock(u,t);return{
renderText:a.join(`
`),blocks:u,primaryBlock:g?g.block:null,primaryIndex:g?g.index:-1,rawText:t}}r(parseCanvasMarkdown,"\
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
n.panelTabs.querySelectorAll("[data-canvas-panel-view]")):[]).forEach(d=>{const u=d.getAttribute("da\
ta-canvas-panel-view")===i;d.classList.toggle("active",u),d.setAttribute("aria-pressed",u?"true":"fa\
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
"\u7A7A\u306E\u30B3\u30FC\u30C9\u30D6\u30ED\u30C3\u30AF").trim().replace(/\s+/g," ").slice(0,120),y=`${l?
"\u73FE\u5728\u8868\u793A\u4E2D":"\u5207\u308A\u66FF\u3048"}: ${o}`,h=`${y}\u3001${g}`;return`<butto\
n type="button" class="canvas-block-chip${l?" active":""}" data-canvas-block-index="${a}" title="${escapeHtml(
y)}" aria-label="${escapeHtml(h)}" aria-pressed="${l?"true":"false"}"><span class="canvas-block-chip\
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
null?i.code:""),d=o?isCanvasHtmlPreviewCandidate(l,c):!1,u=o?d?"HTML \u3092\u30EA\u30A2\u30EB\u30BF\u30A4\u30E0\u3067\u30D7\u30EC\u30D3\u30E5\u30FC\u3057\u3066\u3044\u307E\u3059":
i&&i.open?"\u30B3\u30FC\u30C9\u30D6\u30ED\u30C3\u30AF\u3092\u751F\u6210\u4E2D":"\u30B3\u30FC\u30C9\u30D6\u30ED\u30C3\u30AF\u3092\u30D7\u30EC\u30D3\u30E5\u30FC\u3057\u3066\u3044\u307E\u3059":
"\u30B3\u30FC\u30C9\u30D6\u30ED\u30C3\u30AF\u3092\u5F85\u6A5F\u4E2D",g=o?d?`HTML Canvas Preview${t.length>
1&&a>=0?` #${a+1}/${t.length}`:""}`:`Canvas Preview: ${l||"text"}${t.length>1&&a>=0?` #${a+1}/${t.length}`:
""}`:"Canvas\u3067\u8868\u793A\u4E2D";e.title&&(e.title.textContent=g),e.status&&(e.status.textContent=
u),e.previewLang&&(e.previewLang.textContent=o?l||"text":"idle");const y=e.sourceScroll?e.sourceScroll.
scrollTop:canvasPreviewState.sourceScrollTop,h=e.sourceScroll?e.sourceScroll.scrollLeft:canvasPreviewState.
sourceScrollLeft;if(e.code&&(e.code.textContent=c),e.sourceScroll&&(e.sourceScroll.scrollTop=y,e.sourceScroll.
scrollLeft=h,canvasPreviewState.sourceScrollTop=e.sourceScroll.scrollTop,canvasPreviewState.sourceScrollLeft=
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
(c,d)=>{const u=decodeCanvasPreviewButtonCode(c);if(!u)return;const g=normalizeCanvasBlock({lang:u.lang,
code:u.code,open:!1},d);a.push(g),o===-1&&u.codeKey===t.codeKey&&(o=a.length-1)}),!a.length)return null;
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
"`","~"])for(let c=3;c<=10;c++){const d=l.repeat(c);for(const u of o){const g=`${d}${u}
`,y=`
${d}`,h=g+a+y;i.includes(h)&&(i=i.split(h).join(""))}}return i}r(stripExactFencedBlock,"stripExactFe\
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
let o=t.replace(a,(h,w,x,k)=>{i.push(k);const S=String(x||"").trim();try{const T=JSON.parse(S);n.push(
{code:T&&T.code!=null?String(T.code):"",output:T&&T.output!=null?String(T.output):"",images:T&&Array.
isArray(T.images)?T.images.filter(L=>typeof L=="string"):[]})}catch{n.push({code:S,output:""})}return`\

`});const l=/!\[Agentic View\]\(([^)]+)\)/g;if(!n.length&&/!\[Agentic View\]\(/.test(t)&&(o=t.replace(
/(?:^|\n)```python\n([\s\S]*?)\n```(?:\n+\*\*Output:\*\*\n```\n([\s\S]*?)\n```)?/g,(h,w,x,k)=>(i.push(
k),n.push({code:w,output:x||"",images:[]}),`
`))),n.length){const h=new Set(n.flatMap(w=>w.images||[]));for(const w of t.matchAll(l)){if(h.has(w[1]))
continue;let x=i.length-1;for(;x>0&&i[x]>w.index;)x--;const k=n[x];k.images=Array.from(new Set([...k.
images||[],w[1]]))}o=o.replace(l,"")}n.forEach(h=>{h.code&&(o=stripExactFencedBlock(o,"python",h.code),
o=stripExactFencedBlock(o,"py",h.code)),o=stripVisiblePythonOutputBlock(o,h.output)});const c=new Set(
n.flatMap(h=>h.images||[]));o=o.replace(/(`{3,}[\s\S]*?`{3,}|~{3,}[\s\S]*?~{3,}|`[^`\n]*`)|(?<!!)\[([^\]\n]*)\]\(([^)\s]+)\)/g,
(h,w,x,k)=>!w&&c.has(k)&&/\.(?:png|jpe?g|webp|gif|bmp)(?:[?#].*)?$/i.test(k)?`![${x}](${k})`:h);const d=n.
slice().reverse().find(h=>h.images&&h.images.length),u=o.replace(/`{3,}[\s\S]*?`{3,}|~{3,}[\s\S]*?~{3,}|`[^`\n]*`/g,
""),g=new Set(Array.from(u.matchAll(/!\[[^\]\n]*\]\(([^)\s]+)\)/g),h=>h[1])),y=(d?d.images:[]).filter(
h=>/^\/files\/[A-Za-z0-9_./%-]+$/.test(h)&&!g.has(h));return y.length&&(o+=`

**Python\u306E\u6700\u5F8C\u306E\u5B9F\u884C\u753B\u50CF**

`+y.map(h=>`![Python\u306E\u6700\u5F8C\u306E\u5B9F\u884C\u753B\u50CF](${h})`).join(`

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
parse(l))}</div>`:"",d=escapeHtml(a),u=encodeURIComponent(i).replace(/'/g,"%27"),g=encodeURIComponent(
a).replace(/'/g,"%27"),y=hashString(`pyexec-detail
${i}
${a}
${t}`),h=n>1?`Python Execution ${t+1}/${n}`:"Python Execution",w=`<button class="download-btn" data-\
code="${u}" data-lang="python" title="\u30B3\u30FC\u30C9\u3092\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9" aria-label="\u30B3\u30FC\u30C9\u3092\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9"><i class="fas fa-download"\
></i></button>`,x=`<button class="coding-target-btn" data-code="${u}" data-code-key="${y}" data-codi\
ng-lang="python" aria-pressed="false" title="Coding Mode\u306E\u7DE8\u96C6\u5BFE\u8C61\u306B\u6307\u5B9A" aria-label="\u7DE8\u96C6\u5BFE\u8C61\u306B\u6307\u5B9A"><i class="fas\
 fa-quote-right"></i></button>`;return`<div class="code-wrapper python-box" data-collapsed="false" d\
ata-code-key="${y}"><div class="code-header"><span class="code-lang"><i class="fas fa-terminal"></i>\
 ${escapeHtml(h)}</span><div class="code-actions">${x}${w}<button class="copy-btn" data-copy="code" \
data-code="${u}" title="\u30B3\u30FC\u30C9\u3092\u30B3\u30D4\u30FC" aria-label="\u30B3\u30FC\u30C9\u3092\u30B3\u30D4\u30FC"><i class="fas fa-copy"></i></button><button cl\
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
e.querySelectorAll(".stream-math-segment[data-stream-math-key]").forEach(g=>{const y=g.getAttribute(
"data-stream-math-key");y&&d.set(y,g)});const u=[];c.content.querySelectorAll(".stream-math-segment[\
data-stream-math-key]").forEach(g=>{const y=d.get(g.getAttribute("data-stream-math-key"));y?g.replaceWith(
y):u.push(g)}),restoreSvgCodeRenders(c.content,collectSvgCodeRenders(e)),e.replaceChildren(c.content),
wrapRenderedSvgBoxes(e),queueHighlight(e,o.renderText),queueIncrementalMathTypeset(u);return}const l=collectSvgCodeRenders(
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
k-circle text-green-400"></i> Search complete</div>';
