var ds=Object.defineProperty;var l=(e,t)=>ds(e,"name",{value:t,configurable:!0});const get=l(e=>document.getElementById(e),"get"),nativeConsoleLog=typeof console.log=="function"?console.
log.bind(console):function(){},nativeConsoleInfo=typeof console.info=="function"?console.info.bind(console):
nativeConsoleLog;let settingsModalLoaded=!1;const setSettingsSaveEnabled=l(e=>{["set-default-model-p\
icker","set-default-vision-model-picker"].forEach(n=>{const i=get(n);i&&(i.disabled=!e)});const t=get(
"save-settings-btn");t&&(t.disabled=!e,t.classList.toggle("opacity-60",!e),t.classList.toggle("curso\
r-not-allowed",!e),t.setAttribute("title",e?"":"\u8A2D\u5B9A\u306E\u8AAD\u307F\u8FBC\u307F\u5B8C\u4E86\u5F8C\u306B\u4FDD\u5B58\u3067\u304D\u307E\u3059"))},
"setSettingsSaveEnabled");(function(){const t=l(r=>/(\/files\/thumb\/|\/files\/)/.test(String(r||"")),
"isFileUrl"),n=l(r=>fetch(r,{method:"GET",headers:{Range:"bytes=0-0"},cache:"no-store"}).then(c=>c.status).
catch(()=>-1),"fileUrlStatus");document.addEventListener("load",r=>{const c=r.target;if(!c||c.tagName!==
"IMG"||!c.classList.contains("chat-image"))return;const d=c.closest(".chat-image-frame");d&&(d.dataset.
chatImageState="loaded",d.removeAttribute("aria-busy"))},!0);const i=l((r,c)=>{const d=document.createElement(
"div");return d.style.cssText="display:flex;flex-direction:column;align-items:center;justify-content\
:center;width:100%;height:100%;min-height:80px;text-align:center;padding:8px;gap:4px;",c?d.innerHTML=
'<i class="fas fa-key" style="font-size:16px;color:#fbbf24"></i><div style="font-size:9px;color:#fcd\
34d;font-weight:700;line-height:1.3">\u6697\u53F7\u30AD\u30FC\u304C\u4E00\u81F4\u3057\u306A\u3044\u305F\u3081<br>\u95B2\u89A7\u3067\u304D\u307E\u305B\u3093</div>':
d.innerHTML='<i class="fas fa-file" style="font-size:16px;color:#6b7280"></i><div style="font-size:9\
px;color:#9ca3af;font-weight:700">\u30D5\u30A1\u30A4\u30EB\u304C\u3042\u308A\u307E\u305B\u3093</div>',
r&&d.setAttribute("data-file-name",String(r)),d},"buildWarning"),a=l(r=>{const c=document.createElement(
"div");return c.style.cssText="display:flex;flex-direction:column;align-items:center;justify-content\
:center;width:100%;height:100%;min-height:80px;text-align:center;padding:8px;gap:4px;",c.innerHTML='\
<i class="fas fa-hourglass-half" style="font-size:16px;color:#93c5fd"></i><div style="font-size:9px;\
color:#bfdbfe;font-weight:700;line-height:1.3">\u4E00\u6642\u7684\u306B\u6DF7\u96D1\u3057\u3066\u3044\u307E\u3059<br>\u6642\u9593\u3092\u304A\u3044\u3066\u518D\u8AAD\u307F\u8FBC\u307F\u3057\u3066\u304F\u3060\u3055\u3044</div>',
r&&c.setAttribute("data-file-name",String(r)),c},"buildBusyWarning"),o=l(r=>String(r||"").split("?")[0].
replace("/files/thumb/","/files/"),"fullFileUrl");document.addEventListener("error",r=>{const c=r.target;
if(!c||c.tagName!=="IMG")return;const d=c.currentSrc||c.src||"";if(!t(d)){const k=c.closest&&c.closest(
".svg-code-render");if(k){k.dataset.svgState="error";return}const C=c.closest&&c.closest(".chat-imag\
e-frame");if(C){C.dataset.chatImageState="error",C.removeAttribute("aria-busy");const S=C.querySelector(
".chat-image-loading"),$=S&&S.querySelector("span");$&&($.textContent="\u753B\u50CF\u3092\u8AAD\u307F\u8FBC\u3081\u307E\u305B\u3093\u3067\u3057\u305F");
const R=S&&S.querySelector("i");R&&(R.className="fas fa-image")}return}r.stopImmediatePropagation(),
r.preventDefault();const m=String(d).split("?")[0],g=c.getAttribute("data-viewer-filename")||m.split(
"/").pop(),b=l(k=>{const C=c.closest&&c.closest(".chat-image-frame");C&&(C.dataset.chatImageState="f\
ailed",C.removeAttribute("aria-busy"));const S=i(g,!!k);try{c.replaceWith(S)}catch{}},"showWarning"),
y=l(()=>{const k=c.closest&&c.closest(".chat-image-frame");k&&(k.dataset.chatImageState="busy",k.removeAttribute(
"aria-busy"));const C=a(g);try{c.replaceWith(C)}catch{}},"showBusyWarning"),w=l((k,C)=>{const S=c.cloneNode(
!1);S.setAttribute("data-file-retry",String(C));const $=k+(k.includes("?")?"&":"?")+"retry="+Date.now()+
"_"+C;S.setAttribute("src",$);try{c.replaceWith(S)}catch{}},"retryLoad"),x=l(k=>{if(k===429||k===503){
y();return}if(k===409){b(!0);return}if(k===404||k===410||k===403){b(!1);return}const C=parseInt(c.getAttribute&&
c.getAttribute("data-file-retry")||"0",10);if(C<2){w(d,C+1);return}if(d.includes("/files/thumb/")&&!c.
getAttribute("data-file-fallback")){c.setAttribute("data-file-fallback","1"),w(o(d),0);return}b(!1)},
"handleStatus");n(d).then(x).catch(()=>{const k=parseInt(c.getAttribute&&c.getAttribute("data-file-r\
etry")||"0",10);if(k<2){w(d,k+1);return}if(d.includes("/files/thumb/")){y();return}b(!1)})},!0)})();
function buildChatImageHtml(e,t={}){const n=String(e||""),i=String(t.alt||""),a=String(t.title||""),
o=String(t.viewerSrc||n),r=String(t.filename||"");if(n.startsWith("sandbox:"))return`<span class="te\
xt-xs text-gray-500" title="${escapeHtml(n)}">${escapeHtml(i)||"\uFF08\u753B\u50CF\u30C7\u30FC\u30BF\u306F\u53D6\u5F97\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\uFF09"}\
</span>`;const c=a?` title="${escapeHtml(a)}"`:"",d=r?` data-viewer-filename="${escapeHtml(r)}"`:"";
return`<span class="chat-image-frame" data-chat-image-state="loading" aria-busy="true"><span class="\
chat-image-loading" role="status" aria-label="\u753B\u50CF\u3092\u8AAD\u307F\u8FBC\u307F\u4E2D"><i class="fas fa-spinner fa-spin" aria-hidde\
n="true"></i><span>\u753B\u50CF\u3092\u8AAD\u307F\u8FBC\u307F\u4E2D\u2026</span></span><img src="${escapeHtml(
n)}" data-viewer-src="${escapeHtml(o)}" alt="${escapeHtml(i)}"${c}${d} class="chat-image" loading="l\
azy" decoding="async" width="320" height="320"></span>`}l(buildChatImageHtml,"buildChatImageHtml");let animeDenoiseLoadPromise=null;
function ensureAnimeDenoiseLoaded(){if(window.AnimeDenoise)return Promise.resolve(window.AnimeDenoise);
if(animeDenoiseLoadPromise)return animeDenoiseLoadPromise;const t=(window.CHAT_CONFIG&&window.CHAT_CONFIG.
urls?window.CHAT_CONFIG.urls:{}).animeDenoiseScript||"/static/js/anime_denoise.min.js";return animeDenoiseLoadPromise=
new Promise((n,i)=>{const a=document.createElement("script");a.src=t,a.async=!0,a.onload=()=>{window.
AnimeDenoise?n(window.AnimeDenoise):(animeDenoiseLoadPromise=null,i(new Error("\u30CE\u30A4\u30BA\u9664\u53BB\u30B9\u30AF\u30EA\u30D7\u30C8\u306E\u521D\u671F\u5316\u306B\u5931\u6557\u3057\u307E\u3057\u305F")))},
a.onerror=()=>{animeDenoiseLoadPromise=null,i(new Error("\u30CE\u30A4\u30BA\u9664\u53BB\u30B9\u30AF\u30EA\u30D7\u30C8\u3092\u8AAD\u307F\u8FBC\u3081\u307E\u305B\u3093\u3067\u3057\u305F"))},
document.head.appendChild(a)}),animeDenoiseLoadPromise}l(ensureAnimeDenoiseLoaded,"ensureAnimeDenois\
eLoaded");let waifu2xLoadPromise=null;function ensureWaifu2xLoaded(){if(window.Waifu2x)return Promise.
resolve(window.Waifu2x);if(waifu2xLoadPromise)return waifu2xLoadPromise;const t=(window.CHAT_CONFIG&&
window.CHAT_CONFIG.urls?window.CHAT_CONFIG.urls:{}).waifu2xScript||"/static/js/waifu2x.min.js";return waifu2xLoadPromise=
new Promise((n,i)=>{const a=document.createElement("script");a.src=t,a.async=!0,a.onload=()=>{window.
Waifu2x?n(window.Waifu2x):(waifu2xLoadPromise=null,i(new Error("Waifu2x \u30B9\u30AF\u30EA\u30D7\u30C8\u306E\u521D\u671F\u5316\u306B\u5931\u6557\u3057\u307E\u3057\u305F")))},
a.onerror=()=>{waifu2xLoadPromise=null,i(new Error("Waifu2x \u30B9\u30AF\u30EA\u30D7\u30C8\u3092\u8AAD\u307F\u8FBC\u3081\u307E\u305B\u3093\u3067\u3057\u305F"))},
document.head.appendChild(a)}),waifu2xLoadPromise}l(ensureWaifu2xLoaded,"ensureWaifu2xLoaded");let realEsrganLoadPromise=null;
function ensureRealEsrganLoaded(){if(window.RealEsrgan)return Promise.resolve(window.RealEsrgan);if(realEsrganLoadPromise)
return realEsrganLoadPromise;const t=(window.CHAT_CONFIG&&window.CHAT_CONFIG.urls?window.CHAT_CONFIG.
urls:{}).realesrganScript||"/static/js/realesrgan.min.js";return realEsrganLoadPromise=new Promise((n,i)=>{
const a=document.createElement("script");a.src=t,a.async=!0,a.onload=()=>{window.RealEsrgan?n(window.
RealEsrgan):(realEsrganLoadPromise=null,i(new Error("Real-ESRGAN \u30B9\u30AF\u30EA\u30D7\u30C8\u306E\u521D\u671F\u5316\u306B\u5931\u6557\u3057\u307E\u3057\u305F")))},
a.onerror=()=>{realEsrganLoadPromise=null,i(new Error("Real-ESRGAN \u30B9\u30AF\u30EA\u30D7\u30C8\u3092\u8AAD\u307F\u8FBC\u3081\u307E\u305B\u3093\u3067\u3057\u305F"))},
document.head.appendChild(a)}),realEsrganLoadPromise}l(ensureRealEsrganLoaded,"ensureRealEsrganLoade\
d");let localImageSyncLoadPromise=null;function ensureLocalImageSyncLoaded(){if(window.LocalImageSync)
return Promise.resolve(window.LocalImageSync);if(localImageSyncLoadPromise)return localImageSyncLoadPromise;
const t=(window.CHAT_CONFIG&&window.CHAT_CONFIG.urls?window.CHAT_CONFIG.urls:{}).localImageSyncScript||
"/static/js/local_image_sync.min.js";return localImageSyncLoadPromise=new Promise((n,i)=>{const a=document.
createElement("script");a.src=t,a.async=!0,a.onload=()=>{window.LocalImageSync?n(window.LocalImageSync):
(localImageSyncLoadPromise=null,i(new Error("\u540C\u671F\u30B9\u30AF\u30EA\u30D7\u30C8\u306E\u521D\u671F\u5316\u306B\u5931\u6557\u3057\u307E\u3057\u305F")))},
a.onerror=()=>{localImageSyncLoadPromise=null,i(new Error("\u540C\u671F\u30B9\u30AF\u30EA\u30D7\u30C8\u3092\u8AAD\u307F\u8FBC\u3081\u307E\u305B\u3093\u3067\u3057\u305F"))},
document.head.appendChild(a)}),localImageSyncLoadPromise}l(ensureLocalImageSyncLoaded,"ensureLocalIm\
ageSyncLoaded");function isDenoisableStaticImageUrl(e,t=""){const n=String(e||"").trim();if(!n||n.startsWith(
"sandbox:"))return!1;const i=String(t||n).split("?")[0].split("#")[0].toLowerCase();return!(i.endsWith(
".gif")||i.endsWith(".svg"))}l(isDenoisableStaticImageUrl,"isDenoisableStaticImageUrl");function isGptGeneratedImageContext(e,t="",n=""){
return String(e||"").toLowerCase().includes("gpt-image")?!0:String(n||t||"").split("?")[0].split("/").
pop().toLowerCase().startsWith("gen_gpt_")}l(isGptGeneratedImageContext,"isGptGeneratedImageContext");
async function openAnimeDenoiseForMessageImage(e,t,n){try{await(await ensureAnimeDenoiseLoaded()).openForMessageImage(
{imgEl:e,url:t,filename:n,onReuseFile:l(async a=>{await handleFiles([a],{skipCompression:!0}),showToast(
"\u30CE\u30A4\u30BA\u9664\u53BB\u5F8C\u306E\u753B\u50CF\u3092\u6DFB\u4ED8\u3057\u307E\u3057\u305F","\
success")},"onReuseFile")})}catch(i){showToast(i&&i.message||"\u30CE\u30A4\u30BA\u9664\u53BB\u3092\u8D77\u52D5\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F",
"error",!0)}}l(openAnimeDenoiseForMessageImage,"openAnimeDenoiseForMessageImage");const isAdminSidebarDebugEnabled=l(
()=>{try{const e=window.CHAT_CONFIG||{};return!!(e.botConfig&&e.botConfig.isAdmin)}catch{return!1}},
"isAdminSidebarDebugEnabled"),ADMIN_SIDEBAR_DEBUG_PREFIX="[admin-sidebar]",adminSidebarDebugEntries=[],
snapshotSidebarHistory=l(e=>{if(!isAdminSidebarDebugEnabled())return null;const t=get("thread-list"),
n=get("sidebar"),i=get("settings-modal"),a=get("history-modal"),o=t?window.getComputedStyle(t):null,
r=n?window.getComputedStyle(n):null,c=t?Array.from(t.querySelectorAll("[data-thread-id]")):[],d=c[0]||
null,m=d?window.getComputedStyle(d):null;let g=null;try{g=typeof threadLoading=="boolean"?threadLoading:
null}catch{g=null}const b={t:Date.now(),reason:String(e||""),path:location.pathname,vw:window.innerWidth,
liteHtml:document.documentElement.classList.contains("performance-lite-mode"),blurHtml:document.documentElement.
classList.contains("performance-blur-disabled"),liquidBody:!!(document.body&&document.body.classList.
contains("liquid-glass-mode")),blurMode:adaptiveBlurPreferenceMode,liteEnabled:adaptiveBlurLiteEnabled,
sidebarClass:n?n.className:null,sidebarDisplay:r?r.display:null,sidebarOpacity:r?r.opacity:null,sidebarVisibility:r?
r.visibility:null,compact:!!(n&&n.classList.contains("compact")),sidebarOpen:!!(n&&n.classList.contains(
"open")),listExists:!!t,listParent:t&&t.parentElement?t.parentElement.id||t.parentElement.className:
null,listClass:t?t.className:null,listChildCount:t?t.children.length:0,listItemCount:c.length,listDisplay:o?
o.display:null,listOpacity:o?o.opacity:null,listVisibility:o?o.visibility:null,listHeight:o?o.height:
null,hideCompact:!!(t&&t.classList.contains("hide-compact")),searchLen:(()=>{const y=get("search-box");
return y?String(y.value||"").length:0})(),firstItemText:d&&d.textContent?d.textContent.trim().slice(
0,40):null,firstItemOpacity:m?m.opacity:null,firstItemDisplay:m?m.display:null,firstItemVisibility:m?
m.visibility:null,firstItemClass:d?d.className:null,settingsHidden:i?i.classList.contains("hidden"):
null,settingsOpen:i?i.classList.contains("modal-open"):null,settingsDisplay:i&&i.style.display||null,
historyHidden:a?a.classList.contains("hidden"):null,threadLoading:g};adminSidebarDebugEntries.push(b),
adminSidebarDebugEntries.length>80&&adminSidebarDebugEntries.shift();try{nativeConsoleLog(ADMIN_SIDEBAR_DEBUG_PREFIX,
e,b)}catch{}return b},"snapshotSidebarHistory"),installAdminSidebarDebugObserver=l(()=>{if(!isAdminSidebarDebugEnabled())
return;const e=get("thread-list");if(!(!e||e.dataset.adminSidebarDebugObserved==="1")){e.dataset.adminSidebarDebugObserved=
"1";try{new MutationObserver(n=>{const i=n.reduce((o,r)=>o+Array.from(r.removedNodes||[]).filter(c=>c&&
c.nodeType===1&&c.getAttribute&&c.getAttribute("data-thread-id")).length,0),a=n.reduce((o,r)=>o+Array.
from(r.addedNodes||[]).filter(c=>c&&c.nodeType===1&&c.getAttribute&&c.getAttribute("data-thread-id")).
length,0);snapshotSidebarHistory(`thread-list-mutated added=${a} removed=${i}`)}).observe(e,{childList:!0,
attributes:!0,attributeFilter:["class","style"]})}catch{}}},"installAdminSidebarDebugObserver");window.
__adminSidebarDebugDump=()=>{if(!isAdminSidebarDebugEnabled())return[];const e=adminSidebarDebugEntries.
slice();try{nativeConsoleLog(ADMIN_SIDEBAR_DEBUG_PREFIX,"dump",e)}catch{}return e},window.copyAdminSidebarDebug=
async()=>{if(!isAdminSidebarDebugEnabled())return!1;const e=JSON.stringify(adminSidebarDebugEntries,
null,2);try{return navigator.clipboard&&navigator.clipboard.writeText&&await navigator.clipboard.writeText(
e),nativeConsoleLog(ADMIN_SIDEBAR_DEBUG_PREFIX,"copied",adminSidebarDebugEntries.length,"entries"),!0}catch{
try{nativeConsoleLog(ADMIN_SIDEBAR_DEBUG_PREFIX,"copy-failed",e)}catch{}return!1}};const ADAPTIVE_BLUR_COOKIE="\
adaptive_blur_disabled",ADAPTIVE_LITE_COOKIE="adaptive_lite_mode",ADAPTIVE_BLUR_MODE_COOKIE="adaptiv\
e_blur_mode",readCookieValue=l(e=>{try{const t=document.cookie.split(";").map(n=>n.trim()).find(n=>n.
startsWith(`${e}=`));return t?decodeURIComponent(t.slice(e.length+1)):""}catch{return""}},"readCooki\
eValue"),normalizeAdaptiveBlurMode=l(e=>["enabled","disabled","lite"].includes(e)?e:"auto","normaliz\
eAdaptiveBlurMode"),writeAdaptiveBlurCookie=l((e,t,n=31536e3)=>{try{const i=window.location.protocol===
"https:"?"; Secure":"";document.cookie=`${e}=${encodeURIComponent(t)}; Path=/; Max-Age=${n}; SameSit\
e=Lax${i}`}catch{}},"writeAdaptiveBlurCookie"),adaptiveBlurInteractionCooldownMs=3e3;let adaptiveBlurPreferenceMode=normalizeAdaptiveBlurMode(
readCookieValue(ADAPTIVE_BLUR_MODE_COOKIE)),adaptiveBlurMeasurementActive=!1,adaptiveBlurMeasurementLastAt=0,
adaptiveBlurFallbackEnabled=document.documentElement.classList.contains("performance-blur-disabled"),
adaptiveBlurLiteEnabled=document.documentElement.classList.contains("performance-lite-mode");const syncAdaptiveBlurSettingsUi=l(
()=>{const e=get("set-background-blur-mode"),t=get("background-blur-mode-status");e&&(e.value=adaptiveBlurPreferenceMode),
t&&(adaptiveBlurPreferenceMode==="lite"?t.textContent="\u624B\u52D5\u8A2D\u5B9A\u306B\u3088\u308A\u3001\u73FE\u5728\u306F\u6700\u5C0F\u8CA0\u8377\u306E\u8EFD\u91CF\u8868\u793A\u3092\u9069\u7528\u3057\u3066\u3044\u307E\u3059\u3002":
adaptiveBlurPreferenceMode==="enabled"?t.textContent="\u624B\u52D5\u8A2D\u5B9A\u306B\u3088\u308A\u3001\u80CC\u666F\u307C\u304B\u3057\u3092\u5E38\u306B\u6709\u52B9\u306B\u3057\u3066\u3044\u307E\u3059\u3002":
adaptiveBlurPreferenceMode==="disabled"?t.textContent="\u624B\u52D5\u8A2D\u5B9A\u306B\u3088\u308A\u3001\u80CC\u666F\u307C\u304B\u3057\u3092\u7121\u52B9\u306B\u3057\u3066\u3044\u307E\u3059\u3002":
adaptiveBlurLiteEnabled?t.textContent="\u81EA\u52D5\u5224\u5B9A\u3067\u8CA0\u8377\u304C\u975E\u5E38\u306B\u9AD8\u3044\u305F\u3081\u3001\u73FE\u5728\u306F\u6700\u5C0F\u8CA0\u8377\u306E\u8EFD\u91CF\u8868\u793A\u3092\u9069\u7528\u3057\u3066\u3044\u307E\u3059\u3002":
adaptiveBlurFallbackEnabled?t.textContent="\u81EA\u52D5\u5224\u5B9A\u3067\u63CF\u753B\u8CA0\u8377\u3092\u691C\u51FA\u3057\u305F\u305F\u3081\u3001\u73FE\u5728\u306F\u80CC\u666F\u307C\u304B\u3057\u3092\u7121\u52B9\u306B\u3057\u3066\u3044\u307E\u3059\u3002":
t.textContent="\u73FE\u5728\u306F\u80CC\u666F\u307C\u304B\u3057\u304C\u6709\u52B9\u3067\u3059\u3002\u64CD\u4F5C\u6642\u306E\u63CF\u753B\u304C\u91CD\u3044\u5834\u5408\u306F\u81EA\u52D5\u3067\u7121\u52B9\u5316\u3057\u307E\u3059\u3002")},
"syncAdaptiveBlurSettingsUi"),enableAdaptiveBlurFallback=l(()=>{adaptiveBlurPreferenceMode!=="auto"||
adaptiveBlurFallbackEnabled||(adaptiveBlurFallbackEnabled=!0,document.documentElement.classList.add(
"performance-blur-disabled"),writeAdaptiveBlurCookie(ADAPTIVE_BLUR_COOKIE,"1"),syncAdaptiveBlurSettingsUi())},
"enableAdaptiveBlurFallback"),enableAdaptiveBlurLite=l(()=>{adaptiveBlurPreferenceMode!=="auto"||adaptiveBlurLiteEnabled||
(adaptiveBlurLiteEnabled=!0,adaptiveBlurFallbackEnabled||(adaptiveBlurFallbackEnabled=!0,document.documentElement.
classList.add("performance-blur-disabled"),writeAdaptiveBlurCookie(ADAPTIVE_BLUR_COOKIE,"1")),document.
documentElement.classList.add("performance-lite-mode"),revealPersistentSidebarLists(),snapshotSidebarHistory(
"lite-auto-enabled"),syncAdaptiveBlurSettingsUi(),showToast("\u63CF\u753B\u8CA0\u8377\u304C\u9AD8\u3044\u305F\u3081\u3001\u8EFD\u91CF\u8868\u793A\uFF08\u6700\u5C0F\u8CA0\u8377\uFF09\u3092\u81EA\u52D5\u9069\u7528\u3057\u307E\u3057\u305F\u3002\u30BF\u30C3\u30D7\u3067\u8A2D\u5B9A\u3092\u958B\u304F",
"info",!1,openAdaptiveBlurSettingsFromToast),writeAdaptiveBlurCookie(ADAPTIVE_LITE_COOKIE,"1"))},"en\
ableAdaptiveBlurLite"),openAdaptiveBlurSettingsFromToast=l(()=>{typeof window.openSettingsModal=="fu\
nction"&&window.openSettingsModal();const e=get("set-background-blur-mode"),t=get("tab-display")||get(
"tab-general");if(!(!e||!t)){for(const n of t.children)if(n.contains(e)){jumpToSetting(t.id==="tab-d\
isplay"?"display":"general",n);return}}},"openAdaptiveBlurSettingsFromToast"),applyAdaptiveBlurPreference=l(
e=>{const t=normalizeAdaptiveBlurMode(e);t!==adaptiveBlurPreferenceMode&&(adaptiveBlurPreferenceMode=
t,adaptiveBlurMeasurementActive=!1,adaptiveBlurLiteEnabled=!1,writeAdaptiveBlurCookie(ADAPTIVE_BLUR_COOKIE,
"",0),writeAdaptiveBlurCookie(ADAPTIVE_LITE_COOKIE,"",0),t==="auto"?writeAdaptiveBlurCookie(ADAPTIVE_BLUR_MODE_COOKIE,
"",0):writeAdaptiveBlurCookie(ADAPTIVE_BLUR_MODE_COOKIE,t),adaptiveBlurFallbackEnabled=t==="disabled"||
t==="lite",adaptiveBlurLiteEnabled=t==="lite",document.documentElement.classList.toggle("performance\
-blur-disabled",adaptiveBlurFallbackEnabled),document.documentElement.classList.toggle("performance-\
lite-mode",adaptiveBlurLiteEnabled),revealPersistentSidebarLists(),snapshotSidebarHistory("blur-pref\
erence-applied:"+t),syncAdaptiveBlurSettingsUi())},"applyAdaptiveBlurPreference"),isSettingsModalOpen=l(
()=>{const e=get("settings-modal");return e?e.classList.contains("modal-open")||e.classList.contains(
"modal-prep")?!0:e.classList.contains("hidden")?!1:e.style.display&&e.style.display!=="none":!1},"is\
SettingsModalOpen"),restoreThreadSearchValue=l((e,t)=>{const n=get("search-box");n&&n.value!==e&&(n.
value=e,clearTimeout(searchTimeout),snapshotSidebarHistory(t||"restored-search-box"))},"restoreThrea\
dSearchValue"),THREAD_SEARCH_INPUT_IDS=["search-box","history-search-box"],isUserInitiatedSearchInput=l(
e=>!!(e&&e.inputType),"isUserInitiatedSearchInput"),unlockThreadSearchInput=l(e=>{e&&e.hasAttribute(
"readonly")&&e.removeAttribute("readonly")},"unlockThreadSearchInput"),markThreadSearchUserEdited=l(
e=>{e&&(e.dataset.userEdited="1")},"markThreadSearchUserEdited"),discardAutofilledThreadSearch=l(e=>{
const t=get("search-box");if(!t||t.dataset.userEdited||!t.value)return;restoreThreadSearchValue("",e||
"cleared-autofill-search-box");const n=get("history-search-box");n&&!n.dataset.userEdited&&(n.value=
"")},"discardAutofilledThreadSearch"),hardenThreadSearchInputs=l(()=>{THREAD_SEARCH_INPUT_IDS.forEach(
e=>{const t=get(e);if(!t)return;const n=l(()=>unlockThreadSearchInput(t),"unlock");t.addEventListener(
"pointerdown",n),t.addEventListener("touchstart",n,{passive:!0}),t.addEventListener("keydown",n),t.addEventListener(
"focus",n)}),discardAutofilledThreadSearch("cleared-autofill-search-box-init"),[0,50,250,1e3].forEach(
e=>{setTimeout(()=>discardAutofilledThreadSearch("cleared-autofill-search-box-"+e+"ms"),e)})},"harde\
nThreadSearchInputs"),revealPersistentSidebarLists=l(()=>{document.querySelectorAll("#thread-list > \
[data-thread-id], #skill-list > .skill-item").forEach(e=>{e.classList.remove("model-list-animate","s\
lide-in-animate","fade-in","opacity-0"),e.style.removeProperty("opacity"),e.style.removeProperty("tr\
ansform"),e.style.removeProperty("animation"),e.style.removeProperty("animation-delay"),e.style.removeProperty(
"visibility")}),["thread-list","skill-list"].forEach(e=>{const t=get(e);t&&(t.style.removeProperty("\
opacity"),t.style.removeProperty("visibility"))}),snapshotSidebarHistory("reveal-sidebar-lists")},"r\
evealPersistentSidebarLists"),adaptiveBlurIsBusy=l(()=>!!(activeStreamingBubbleId||document.querySelector(
".modal-overlay.modal-open, .modal-overlay.modal-prep, .modal-overlay.modal-close")),"adaptiveBlurIs\
Busy"),measureInteractionFrames=l((e=!1)=>{if(adaptiveBlurPreferenceMode!=="auto"||adaptiveBlurLiteEnabled||
adaptiveBlurMeasurementActive||document.visibilityState!=="visible")return;if(e)adaptiveBlurMeasurementLastAt=
Date.now();else{const a=Date.now();if(a-adaptiveBlurMeasurementLastAt<adaptiveBlurInteractionCooldownMs||
adaptiveBlurIsBusy())return;adaptiveBlurMeasurementLastAt=a}adaptiveBlurMeasurementActive=!0;const t=[];
let n=0;const i=l(a=>{if(document.visibilityState!=="visible"){adaptiveBlurMeasurementActive=!1;return}
if(n){const b=a-n;b<=200&&t.push(b)}if(n=a,t.length<30){requestAnimationFrame(i);return}adaptiveBlurMeasurementActive=
!1;const o=[...t].sort((b,y)=>b-y),r=Math.min(17.5,Math.max(7,o[Math.floor(o.length*.2)])),c=Math.max(
28,r*1.75),d=Math.max(44,r*2.7),m=t.filter(b=>b>=c).length,g=t.filter(b=>b>=d).length;(m>=5||m>=4&&g>=
2)&&(adaptiveBlurFallbackEnabled?enableAdaptiveBlurLite():enableAdaptiveBlurFallback())},"sampleFram\
e");requestAnimationFrame(i)},"measureInteractionFrames"),measureAdaptiveBlurAfterInteraction=l(()=>{
document.readyState!=="complete"||adaptiveBlurLiteEnabled||requestAnimationFrame(()=>{adaptiveBlurLiteEnabled||
measureInteractionFrames()})},"measureAdaptiveBlurAfterInteraction");document.addEventListener("clic\
k",e=>{const t=e.target instanceof Element?e.target:null;t&&t.closest('button, a, input, select, tex\
tarea, [role="button"], [tabindex]')&&measureAdaptiveBlurAfterInteraction()},!0);const externalScriptLoads=new Map,
loadExternalScript=l((e,t)=>{if(typeof t=="function"&&t())return Promise.resolve();if(externalScriptLoads.
has(e))return externalScriptLoads.get(e);const n=new Promise((i,a)=>{const o=document.createElement(
"script");o.src=e,o.async=!0,o.crossOrigin="anonymous",o.referrerPolicy="no-referrer",o.onload=()=>i(),
o.onerror=()=>a(new Error(`\u30E9\u30A4\u30D6\u30E9\u30EA\u3092\u8AAD\u307F\u8FBC\u3081\u307E\u305B\u3093\u3067\u3057\u305F: ${e}`)),
document.head.appendChild(o)});return externalScriptLoads.set(e,n),n.catch(()=>externalScriptLoads.delete(
e)),n},"loadExternalScript"),ensurePdfLibraries=l(()=>Promise.all([loadExternalScript("/static/vendo\
r/html2canvas-pro-2.3.2.min.js",()=>typeof window.html2canvas=="function"),loadExternalScript("/stat\
ic/vendor/jspdf-2.5.1.umd.min.js",()=>!!(window.jspdf&&window.jspdf.jsPDF))]),"ensurePdfLibraries"),
ensureImageCompression=l(()=>loadExternalScript("https://cdn.jsdelivr.net/npm/browser-image-compress\
ion@2.0.2/dist/browser-image-compression.js",()=>typeof window.imageCompression=="function"),"ensure\
ImageCompression");let webauthnJsonLoad=null;const ensureWebAuthnJson=l(async()=>(window.webauthnJSON||
(webauthnJsonLoad||(webauthnJsonLoad=import("https://esm.sh/@github/webauthn-json@2.1.1").then(({create:e,
get:t})=>({create:e,get:t}))),window.webauthnJSON=await webauthnJsonLoad),window.webauthnJSON),"ensu\
reWebAuthnJson");window.DOMPurify&&window.DOMPurify.setConfig(window.CHAT_DOMPURIFY_CONFIG||{ADD_TAGS:[
"video","source"],ADD_ATTR:["controls","src","class","autoplay","loop","muted","poster","width","hei\
ght","start","type","reversed"],FORBID_TAGS:["iframe","object","embed"]});const AUDIO_PLAYER_SPEEDS=[
1,1.25,1.5,2,.75],formatAudioPlayerTime=l(e=>{const t=Number.isFinite(e)&&e>0?Math.floor(e):0;return`${Math.
floor(t/60)}:${String(t%60).padStart(2,"0")}`},"formatAudioPlayerTime"),upgradeAudioPlayer=l(e=>{if(!e||
e.dataset.aipReady==="1"||!e.hasAttribute("controls"))return;const t=e.parentNode;if(!t)return;e.dataset.
aipReady="1",e.removeAttribute("controls"),e.getAttribute("preload")||(e.preload="metadata");const n=document.
createElement("div");n.className="aip",n.setAttribute("role","group"),n.setAttribute("aria-label","\u97F3\
\u58F0\u30D7\u30EC\u30A4\u30E4\u30FC");const i=document.createElement("button");i.type="button",i.className=
"aip-toggle";const a=document.createElement("i");i.appendChild(a);const o=document.createElement("sp\
an");o.className="aip-time";const r=document.createElement("input");r.type="range",r.className="aip-\
seek",r.min="0",r.max="1000",r.step="1",r.value="0",r.setAttribute("aria-label","\u518D\u751F\u4F4D\u7F6E");
const c=document.createElement("button");c.type="button",c.className="aip-speed",c.setAttribute("ari\
a-label","\u518D\u751F\u901F\u5EA6");const d=document.createElement("span");d.className="aip-failed",
d.textContent="\u97F3\u58F0\u3092\u518D\u751F\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\u3002",
n.append(i,o,r,c,d),t.insertBefore(n,e),n.appendChild(e);let m=!1;const g=l(()=>Number.isFinite(e.duration)&&
e.duration>0?e.duration:0,"duration"),b=l(()=>{const x=g(),k=m?Number(r.value)/1e3*x:e.currentTime;o.
textContent=`${formatAudioPlayerTime(k)} / ${formatAudioPlayerTime(x)}`,m||(r.value=x?String(Math.min(
1e3,e.currentTime/x*1e3)):"0"),r.disabled=!x,r.style.setProperty("--aip-progress",`${Number(r.value)/
10}%`)},"refresh"),y=l(()=>{const x=!e.paused&&!e.ended;a.className=n.classList.contains("is-loading")?
"fas fa-spinner fa-spin":x?"fas fa-pause":"fas fa-play";const k=x?"\u4E00\u6642\u505C\u6B62":"\u518D\u751F";
i.setAttribute("aria-label",k),i.title=k,c.textContent=`${e.playbackRate}x`},"syncState"),w=l(x=>{n.
classList.toggle("is-loading",x),y()},"setLoading");i.addEventListener("click",()=>{if(n.classList.contains(
"is-failed")&&(n.classList.remove("is-failed"),e.load()),e.paused||e.ended){e.readyState<3&&w(!0);const x=e.
play();x&&typeof x.catch=="function"&&x.catch(()=>{w(!1)})}else e.pause()}),c.addEventListener("clic\
k",()=>{const x=AUDIO_PLAYER_SPEEDS.indexOf(e.playbackRate);e.playbackRate=AUDIO_PLAYER_SPEEDS[(x+1)%
AUDIO_PLAYER_SPEEDS.length]}),r.addEventListener("input",()=>{m=!0,b()}),r.addEventListener("change",
()=>{const x=g();x&&(e.currentTime=Number(r.value)/1e3*x),m=!1,b()}),["timeupdate","durationchange",
"loadedmetadata","seeked","emptied"].forEach(x=>e.addEventListener(x,b)),["play","pause","ended","ra\
techange"].forEach(x=>e.addEventListener(x,y)),e.addEventListener("waiting",()=>w(!0)),["playing","p\
ause","canplay","ended"].forEach(x=>e.addEventListener(x,()=>w(!1))),e.addEventListener("loadeddata",
()=>n.classList.remove("is-failed")),e.addEventListener("error",()=>{n.classList.add("is-failed"),w(
!1)}),b(),y()},"upgradeAudioPlayer"),scanAudioPlayers=l(e=>{!e||e.nodeType!==1||(e.tagName==="AUDIO"?
upgradeAudioPlayer(e):e.querySelectorAll&&e.querySelectorAll("audio[controls]").forEach(upgradeAudioPlayer))},
"scanAudioPlayers"),initAudioPlayers=l(()=>{try{scanAudioPlayers(document.body),new MutationObserver(
e=>{e.forEach(t=>t.addedNodes.forEach(scanAudioPlayers))}).observe(document.body,{childList:!0,subtree:!0})}catch{}},
"initAudioPlayers");document.readyState==="loading"?document.addEventListener("DOMContentLoaded",initAudioPlayers,
{once:!0}):initAudioPlayers();const THEME_DEFAULT="#0dd4bf",THEME_STORAGE_KEY="theme_color",INITIAL_THEME_COLOR=window.
CHAT_CONFIG&&window.CHAT_CONFIG.initialThemeColor||null,INITIAL_LIGHT_MODE_ENABLED=!!(window.CHAT_CONFIG&&
window.CHAT_CONFIG.initialLightModeEnabled),INITIAL_LIQUID_GLASS_ENABLED=!!(window.CHAT_CONFIG&&window.
CHAT_CONFIG.initialLiquidGlassEnabled),RICH_PASTE_DEFAULT_PROMPT="\u3053\u306EPDF\u3092Markdown\u5F62\u5F0F\u306B\u5909\u63DB\u3057\u3001\u30B3\u30FC\u30C9\u30D6\u30ED\u30C3\u30AF\u306B\u66F8\u304D\u51FA\u3057\u3066\
\u304F\u3060\u3055\u3044\u3002",GEMINI_LOCAL_PY_DIALOG_KEY="gemini_local_py_dialog_enabled",COMPRESSION_SIZE_KEY="\
compression_max_size_mb",COMPRESSION_DIM_KEY="compression_max_dim",COMPRESSION_TYPE_KEY="compression\
_output_type",COMPRESSION_FORMAT_ONLY_KEY="compression_format_only",getCompressionMaxSizeMB=l(()=>parseFloat(
localStorage.getItem(COMPRESSION_SIZE_KEY)||"1.0"),"getCompressionMaxSizeMB"),getCompressionMaxDim=l(
()=>parseInt(localStorage.getItem(COMPRESSION_DIM_KEY)||"1920"),"getCompressionMaxDim"),getCompressionOutputType=l(
()=>localStorage.getItem(COMPRESSION_TYPE_KEY)||"original","getCompressionOutputType"),getCompressionFormatOnly=l(
()=>localStorage.getItem(COMPRESSION_FORMAT_ONLY_KEY)==="true","getCompressionFormatOnly"),IMAGE_EXTENSION_BY_MIME={
"image/jpeg":".jpg","image/png":".png","image/webp":".webp"},imageFilenameForMime=l((e,t)=>{const n=IMAGE_EXTENSION_BY_MIME[String(
t||"").toLowerCase()];return n?`${String(e||"image").replace(/\.[^./\\]+$/,"")||"image"}${n}`:e||"im\
age"},"imageFilenameForMime"),convertImageFormatOnly=l(async(e,t)=>{if(!e||!t||t==="original"||t===e.
type)return e;await ensureImageCompression();const n=await window.imageCompression.drawFileInCanvas(
e,{fileType:t}),i=n&&n[0],a=n&&n[1];if(!a)throw new Error("Image conversion canvas is unavailable");
let o;try{typeof a.convertToBlob=="function"?o=await a.convertToBlob({type:t,quality:1}):o=await new Promise(
(r,c)=>{a.toBlob(d=>d?r(d):c(new Error("Image conversion failed")),t,1)})}finally{try{window.imageCompression.
cleanupCanvasMemory(a)}catch{}try{i&&typeof i.close=="function"&&i.close()}catch{}}return new File([
o],imageFilenameForMime(e.name,t),{type:t,lastModified:e.lastModified||Date.now()})},"convertImageFo\
rmatOnly"),readComposerCompression=l(()=>({enabled:!!get("enable-compression").checked,maxSizeMB:getCompressionMaxSizeMB(),
maxDimension:getCompressionMaxDim(),outputType:getCompressionOutputType(),formatOnly:getCompressionFormatOnly()}),
"readComposerCompression");async function applyImageCompression(e,t){if(!t.enabled||!e.type.startsWith(
"image/"))return e;if(t.formatOnly)return convertImageFormatOnly(e,t.outputType);await ensureImageCompression();
const n={maxSizeMB:t.maxSizeMB,maxWidthOrHeight:t.maxDimension,useWebWorker:!0};t.outputType!=="orig\
inal"&&(n.fileType=t.outputType);const i=await window.imageCompression(e,n),a=new File([i],imageFilenameForMime(
e.name,i.type||e.type),{type:i.type||e.type,lastModified:e.lastModified||Date.now()});return a.size>
e.size?(showToast(`\u5727\u7E2E\u5F8C\u306B\u30B5\u30A4\u30BA\u304C\u5897\u52A0\u3057\u307E\u3057\u305F: ${formatBytes(
e.size)} -> ${formatBytes(a.size)}\uFF08\u5143\u30D5\u30A1\u30A4\u30EB\u3092\u4F7F\u7528\uFF09`,"war\
ning",!0),e):a}l(applyImageCompression,"applyImageCompression");const setCompressionSettings=l((e,t,n,i)=>{
localStorage.setItem(COMPRESSION_SIZE_KEY,e),localStorage.setItem(COMPRESSION_DIM_KEY,t),localStorage.
setItem(COMPRESSION_TYPE_KEY,n),localStorage.setItem(COMPRESSION_FORMAT_ONLY_KEY,i)},"setCompression\
Settings"),syncCompressionSettingsUi=l(()=>{const e=get("compression-max-size"),t=get("compression-m\
ax-dim"),n=get("compression-output-type"),i=get("compression-format-only");if(e&&(e.value=getCompressionMaxSizeMB()),
t&&(t.value=getCompressionMaxDim()),n&&(n.value=getCompressionOutputType()),i){i.checked=getCompressionFormatOnly();
const b=i.checked;e&&(e.disabled=b),t&&(t.disabled=b);const y=get("compression-size-wrap"),w=get("co\
mpression-dim-wrap");y&&(y.style.opacity=b?"0.4":"1"),w&&(w.style.opacity=b?"0.4":"1")}const a=l((b,y)=>{
get(b)&&get(y)&&(get(y).value=get(b).value)},"sync");a("gpt-image-size","modal-gpt-image-size"),a("g\
pt-image-quality","modal-gpt-image-quality"),a("gpt-image-complexity","modal-gpt-image-complexity"),
a("gpt-image-format","modal-gpt-image-format"),a("gpt-image-compression","modal-gpt-image-compressio\
n"),a("gpt-image-frame-count","modal-gpt-image-frame-count"),a("gpt-image-frame-duration","modal-gpt\
-image-frame-duration"),a("gemini-image-task","modal-gemini-image-task"),a("gemini-image-aspect","mo\
dal-gemini-image-aspect"),a("gemini-image-size","modal-gemini-image-size"),a("gemini-image-backgroun\
d","modal-gemini-image-background"),a("gemini-image-format","modal-gemini-image-format"),a("gemini-i\
mage-custom-size","modal-gemini-image-custom-size"),a("gemini-image-person-generation","modal-gemini\
-image-person-generation"),a("grok-image-aspect","modal-grok-image-aspect"),a("grok-image-resolution",
"modal-grok-image-resolution"),a("grok-image-quality","modal-grok-image-quality"),IDEOGRAM_IMAGE_FIELDS.
forEach(b=>a(`ideogram-image-${b}`,`modal-ideogram-image-${b}`)),a("ocr-table-format","modal-ocr-tab\
le-format"),a("ocr-pages","modal-ocr-pages");const o=l((b,y)=>{get(b)&&get(y)&&(get(y).checked=get(b).
checked)},"syncChk");o("ocr-extract-header","modal-ocr-extract-header"),o("ocr-extract-footer","moda\
l-ocr-extract-footer"),o("ocr-include-blocks","modal-ocr-include-blocks"),o("ocr-include-images","mo\
dal-ocr-include-images"),o("gemini-image-search","modal-gemini-image-search");const r=get("model-sel\
ect").value,c=isGptImageModel(r),d=isGeminiImageModel(r),m=isGrokImageModel(r);get("modal-gpt-image-\
options")&&get("modal-gpt-image-options").classList.toggle("hidden",!c);const g=c&&String(r).toLowerCase().
includes("gpt-image-2.6");get("modal-gpt-image-complexity-wrap")&&get("modal-gpt-image-complexity-wr\
ap").classList.toggle("hidden",!g),get("modal-gpt-image-format")&&Array.from(get("modal-gpt-image-fo\
rmat").options).forEach(b=>{b.hasAttribute("data-gpt-image-26")&&(b.hidden=!g)}),get("modal-gpt-imag\
e-gif-wrap")&&get("modal-gpt-image-gif-wrap").classList.toggle("hidden",!(g&&get("modal-gpt-image-fo\
rmat")&&get("modal-gpt-image-format").value==="gif")),get("modal-gpt-image-frame-duration-wrap")&&get(
"modal-gpt-image-frame-duration-wrap").classList.toggle("hidden",!(g&&get("modal-gpt-image-format")&&
get("modal-gpt-image-format").value==="gif")),get("modal-gemini-image-options")&&get("modal-gemini-i\
mage-options").classList.toggle("hidden",!d),typeof updateGeminiImageUi=="function"&&updateGeminiImageUi(),
get("modal-grok-image-options")&&get("modal-grok-image-options").classList.toggle("hidden",!m),get("\
modal-ideogram-image-options")&&get("modal-ideogram-image-options").classList.toggle("hidden",!isIdeogramModel(
r)),typeof updateIdeogramImageUi=="function"&&updateIdeogramImageUi(),get("modal-mistral-ocr-options")&&
get("modal-mistral-ocr-options").classList.toggle("hidden",!isMistralOcrModel(r))},"syncCompressionS\
ettingsUi"),isGeminiLocalPyDialogEnabled=l(()=>{const e=localStorage.getItem(GEMINI_LOCAL_PY_DIALOG_KEY);
return e===null?!0:e==="1"||e==="true"},"isGeminiLocalPyDialogEnabled"),setGeminiLocalPyDialogEnabled=l(
e=>{localStorage.setItem(GEMINI_LOCAL_PY_DIALOG_KEY,e?"1":"0")},"setGeminiLocalPyDialogEnabled"),syncGeminiLocalPyDialogSetting=l(
()=>{const e=get("set-gemini-local-python-dialog");e&&(e.checked=isGeminiLocalPyDialogEnabled())},"s\
yncGeminiLocalPyDialogSetting"),normalizeGeminiBackend=l(e=>{const t=String(e||"").trim().toLowerCase().
replace("-","_");return t==="vertex_ai"||t==="vertex"||t==="vertexai"?"vertex_ai":"gemini_api"},"nor\
malizeGeminiBackend"),normalizeAdminApiKeyMode=l(e=>{const t=String(e||"").trim().toLowerCase().replace(
"-","_");return t==="user_only"||t==="user"||t==="settings"||t==="user_settings"?"user_only":"env_fa\
llback"},"normalizeAdminApiKeyMode"),syncToggleButtons=l((e,t,n)=>{(e||[]).forEach(i=>{const a=i.getAttribute(
n)===t;i.classList.toggle("border-cyan-400",a),i.classList.toggle("bg-cyan-900/30",a),i.classList.toggle(
"text-white",a),i.classList.toggle("border-gray-600",!a),i.classList.toggle("bg-gray-800/70",!a)})},
"syncToggleButtons"),syncAdminApiKeyModeUi=l(()=>{const e=get("set-admin-api-key-mode"),t=get("admin\
-api-key-mode-note"),n=get("admin-api-key-mode-status"),i=get("admin-api-key-mode-toggle");if(!e)return;
const a=normalizeAdminApiKeyMode(e.value);e.value=a,i&&!i.dataset.bound&&(i.dataset.bound="1",i.querySelectorAll(
"[data-admin-api-key-mode]").forEach(o=>{o.addEventListener("click",()=>{e.value=normalizeAdminApiKeyMode(
o.getAttribute("data-admin-api-key-mode")),syncAdminApiKeyModeUi()})})),syncToggleButtons(i?i.querySelectorAll(
"[data-admin-api-key-mode]"):[],a,"data-admin-api-key-mode"),t&&(t.textContent=a==="user_only"?"\u901A\u5E38\u30E6\u30FC\
\u30B6\u30FC\u3068\u540C\u3058\u304F\u3001\u3053\u306E\u753B\u9762\u3067\u4FDD\u5B58\u3057\u305FAPI\u30AD\u30FC/Vertex\u8A2D\u5B9A\u306E\u307F\u3092\u4F7F\u7528\u3057\u307E\u3059\u3002":
"\u7BA1\u7406\u8005\u8A2D\u5B9A\u304C\u7A7A\u6B04\u306E\u3068\u304D\u3060\u3051 .env \u3092\u30D5\u30A9\u30FC\u30EB\u30D0\u30C3\u30AF\u5229\u7528\u3057\u307E\u3059\uFF08\u65E2\u5B9A\uFF09\u3002"),
n&&(n.textContent=a==="user_only"?"\u73FE\u5728: \u30E6\u30FC\u30B6\u30FC\u8A2D\u5B9A\u306E\u307F\uFF08\u63A8\u5968: \u8A2D\u5B9A\u5024\u3092\u660E\u793A\u7BA1\u7406\uFF09":
"\u73FE\u5728: .env \u30D5\u30A9\u30FC\u30EB\u30D0\u30C3\u30AF\u6709\u52B9\uFF08\u7BA1\u7406\u8005\u8A2D\u5B9A\u304C\u7A7A\u6B04\u306A\u3089 .env\uFF09")},
"syncAdminApiKeyModeUi"),ensureGeminiVertexCredentialsField=l(()=>{const e=get("gemini-vertex-settin\
gs");if(!e||get("set-gemini-vertex-credentials-json"))return;const t=document.createElement("div");t.
innerHTML=`
                <label class="text-xs text-gray-500 block">Vertex Service Account JSON (\u4EFB\u610F)</label>
                <textarea id="set-gemini-vertex-credentials-json" class="w-full h-28 bg-gray-800 bor\
der border-gray-600 rounded px-2 py-1 text-[11px] text-white font-mono" placeholder='{"type":"servic\
e_account", ...}'></textarea>
                <div class="text-[10px] text-gray-500 mt-1">\u672A\u5165\u529B\u6642\u306F\u30B5\u30FC\u30D0\u30FC\u5074ADC\u3092\u4F7F\u7528\u3057\u307E\u3059\u3002\u5165\u529B\u3059\u308B\u3068\u3053\u306E\u30E6\u30FC\u30B6\u30FC\u306E\u8A2D\u5B9A\u3060\u3051\u3067Ver\
tex\u8A8D\u8A3C\u3067\u304D\u307E\u3059\u3002</div>
            `,e.appendChild(t)},"ensureGeminiVertexCredentialsField"),syncGeminiBackendUi=l(()=>{const e=get(
"set-gemini-backend"),t=get("gemini-vertex-settings"),n=get("gemini-backend-note"),i=get("gemini-bac\
kend-status"),a=get("gemini-backend-toggle");if(!e)return;ensureGeminiVertexCredentialsField();const o=normalizeGeminiBackend(
e.value);e.value=o,a&&!a.dataset.bound&&(a.dataset.bound="1",a.querySelectorAll("[data-gemini-backen\
d]").forEach(r=>{r.addEventListener("click",()=>{e.value=normalizeGeminiBackend(r.getAttribute("data\
-gemini-backend")),syncGeminiBackendUi()})})),syncToggleButtons(a?a.querySelectorAll("[data-gemini-b\
ackend]"):[],o,"data-gemini-backend"),t&&t.classList.toggle("hidden",o!=="vertex_ai"),n&&(n.textContent=
o==="vertex_ai"?"Vertex AI \u3092\u5229\u7528\u3057\u307E\u3059\u3002Project ID / Location \u3092\u8A2D\u5B9A\u3057\u3001ADC \u307E\u305F\u306F Vertex Service Account JSON \u3092\u7528\u610F\
\u3057\u3066\u304F\u3060\u3055\u3044\u3002":"Gemini API \u3092\u5229\u7528\u3057\u307E\u3059\u3002API Key \u3092\u8A2D\u5B9A\u3057\u3066\u304F\u3060\u3055\u3044\u3002"),
i&&(i.textContent=o==="vertex_ai"?"\u73FE\u5728: Vertex AI\uFF08Project ID / Location / \u8A8D\u8A3C\u60C5\u5831\u304C\u5FC5\u8981\uFF09":
"\u73FE\u5728: Gemini API\uFF08Gemini API Key \u3092\u4F7F\u7528\uFF09")},"syncGeminiBackendUi"),normalizeHex=l(
e=>{if(!e)return null;let t=String(e).trim();return!t||(t.startsWith("#")||(t=`#${t}`),t.length===4&&
(t=`#${t[1]}${t[1]}${t[2]}${t[2]}${t[3]}${t[3]}`),!/^#[0-9a-fA-F]{6}$/.test(t))?null:t.toLowerCase()},
"normalizeHex"),hexToRgb=l(e=>{const t=e.replace("#",""),n=parseInt(t.slice(0,2),16),i=parseInt(t.slice(
2,4),16),a=parseInt(t.slice(4,6),16);return[n,i,a]},"hexToRgb"),mix=l((e,t,n)=>Math.round(e+(t-e)*n),
"mix"),rgbToHex=l((e,t,n)=>`#${[e,t,n].map(i=>i.toString(16).padStart(2,"0")).join("")}`,"rgbToHex"),
deriveTheme=l(e=>{const[t,n,i]=hexToRgb(e),a=Math.round((t*299+n*587+i*114)/1e3),o=a<135,r=o?(135-a)/
135:0,c=o?.45+r*.35:.45,d=o?.7+r*.22:.7,m=rgbToHex(mix(t,255,c),mix(n,255,c),mix(i,255,c)),g=rgbToHex(
mix(t,255,d),mix(n,255,d),mix(i,255,d)),b=o?rgbToHex(mix(t,255,r*.12),mix(n,255,r*.12),mix(n,255,r*.12)):
rgbToHex(mix(t,0,.18),mix(n,0,.18),mix(i,0,.18)),y=o?rgbToHex(mix(t,255,r*.22),mix(n,255,r*.22),mix(
i,255,r*.22)):rgbToHex(mix(t,0,.32),mix(n,0,.32),mix(i,0,.32)),w=o?"#ffffff":"#031413",x=o?"rgba(255\
, 255, 255, 0.18)":`rgba(${t}, ${n}, ${i}, 0.28)`,k=o?"rgba(255, 255, 255, 0.28)":`rgba(${t}, ${n}, ${i}\
, 0.4)`,C=o?rgbToHex(mix(t,255,r*.18),mix(n,255,r*.18),mix(i,255,r*.18)):e,S=o?rgbToHex(mix(t,255,r*
.28),mix(n,255,r*.28),mix(n,255,r*.28)):b,$=`linear-gradient(135deg, ${C}, ${S})`,R=o?"rgba(255, 255\
, 255, 0.09)":`rgba(${t}, ${n}, ${i}, 0.14)`,D=o?"rgba(255, 255, 255, 0.20)":`rgba(${t}, ${n}, ${i},\
 0.28)`;return{base:e,light:m,lighter:g,dark:b,darker:y,rgb:`${t}, ${n}, ${i}`,textInverse:w,bubbleBorder:x,
btnBorder:k,btnBg:$,btnBgStart:C,btnBgEnd:S,tabActiveBg:R,tabActiveBorder:D}},"deriveTheme"),applyThemeColor=l(
(e,t=!1)=>{const n=normalizeHex(e)||THEME_DEFAULT,i=deriveTheme(n),a=document.documentElement;[["--t\
heme-500",i.base],["--theme-600",i.dark],["--theme-700",i.darker],["--theme-300",i.light],["--theme-\
200",i.lighter],["--theme-rgb",i.rgb],["--text-inverse",i.textInverse],["--theme-bubble-border",i.bubbleBorder],
["--theme-btn-border",i.btnBorder],["--theme-btn-bg",i.btnBg],["--theme-tab-active-bg",i.tabActiveBg],
["--theme-tab-active-border",i.tabActiveBorder]].forEach(([r,c])=>{a.style.getPropertyValue(r).trim()!==
String(c).trim()&&a.style.setProperty(r,c)}),t&&localStorage.setItem(THEME_STORAGE_KEY,n)},"applyThe\
meColor"),applyLightMode=l(e=>{const t=!!e;let n=get("manual-theme-light-css");if(t&&!n){const i=window.
CHAT_CONFIG&&window.CHAT_CONFIG.urls&&window.CHAT_CONFIG.urls.manualLightTheme;if(!i)return;n=document.
createElement("link"),n.id="manual-theme-light-css",n.rel="stylesheet",n.href=i,document.head.appendChild(
n)}else!t&&n&&n.remove()},"applyLightMode"),syncThemeInputs=l(e=>{const t=normalizeHex(e)||THEME_DEFAULT,
n=get("set-theme-color"),i=get("set-theme-color-text");n&&(n.value=t),i&&(i.value=t),document.querySelectorAll(
"#theme-presets .theme-swatch").forEach(o=>{const r=normalizeHex(o.getAttribute("data-color"));o.classList.
toggle("active",r===t)})},"syncThemeInputs"),initThemeFromServer=l(()=>{INITIAL_LIGHT_MODE_ENABLED&&
applyLightMode(!0);const e=normalizeHex(INITIAL_THEME_COLOR);if(e){applyThemeColor(e,!1);return}const t=normalizeHex(
localStorage.getItem(THEME_STORAGE_KEY));applyThemeColor(t||THEME_DEFAULT,!1)},"initThemeFromServer"),
LIQUID_GLASS_SURFACE_SELECTOR=["#sidebar",".composer-dock","body > .flex-1 > header","#top-model-bar",
".modal-panel",".modal-glass-panel",".viewer-toolbar",".viewer-meta","#quote-bar","#slash-command-su\
ggestions","#skill-suggestions","#total-token-bar"].join(","),refreshLiquidGlassSurfaces=l(()=>{document.
querySelectorAll(LIQUID_GLASS_SURFACE_SELECTOR).forEach(e=>{e.classList.add("liquid-glass-surface"),
e.matches(".viewer-toolbar, .viewer-meta")&&e.classList.add("liquid-glass-clear");const t=e.matches(
'[data-liquid-glass-background="none"]')||!!e.closest(".liquid-glass-no-backdrop");e.classList.toggle(
"liquid-glass-no-background",t)})},"refreshLiquidGlassSurfaces"),applyLiquidGlassMode=l(e=>{document.
body&&(document.body.classList.toggle("liquid-glass-mode",!!e),e&&refreshLiquidGlassSurfaces())},"ap\
plyLiquidGlassMode");let pendingLiquidGlassPointer=null,liquidGlassPointerFrame=0,liquidGlassPointerPaintAt=0,
liquidGlassPointerSurface=null,liquidGlassPointerRect=null;const paintLiquidGlassPointer=l(e=>{if(!pendingLiquidGlassPointer||
!document.body||!document.body.classList.contains("liquid-glass-mode")){liquidGlassPointerFrame=0;return}
if(e-liquidGlassPointerPaintAt<30){liquidGlassPointerFrame=requestAnimationFrame(paintLiquidGlassPointer);
return}const t=pendingLiquidGlassPointer;pendingLiquidGlassPointer=null;const n=t.target&&t.target.closest?
t.target.closest(LIQUID_GLASS_SURFACE_SELECTOR):null;if(!n){liquidGlassPointerFrame=0;return}(n!==liquidGlassPointerSurface||
!liquidGlassPointerRect)&&(liquidGlassPointerSurface=n,liquidGlassPointerRect=n.getBoundingClientRect());
const i=liquidGlassPointerRect;if(i.width&&i.height){const a=Math.max(0,Math.min(100,(t.clientX-i.left)/
i.width*100)),o=Math.max(0,Math.min(100,(t.clientY-i.top)/i.height*100));n.style.setProperty("--glas\
s-light-x",`${a.toFixed(1)}%`),n.style.setProperty("--glass-light-y",`${o.toFixed(1)}%`),liquidGlassPointerPaintAt=
e}liquidGlassPointerFrame=pendingLiquidGlassPointer?requestAnimationFrame(paintLiquidGlassPointer):0},
"paintLiquidGlassPointer");document.addEventListener("pointermove",e=>{!document.body||!document.body.
classList.contains("liquid-glass-mode")||(pendingLiquidGlassPointer={target:e.target,clientX:e.clientX,
clientY:e.clientY},liquidGlassPointerFrame||(liquidGlassPointerFrame=requestAnimationFrame(paintLiquidGlassPointer)))},
{passive:!0}),document.addEventListener("pointerout",e=>{const t=e.target.closest?e.target.closest(LIQUID_GLASS_SURFACE_SELECTOR):
null;!t||e.relatedTarget&&t.contains(e.relatedTarget)||(pendingLiquidGlassPointer=null,t.style.removeProperty(
"--glass-light-x"),t.style.removeProperty("--glass-light-y"),t.classList.remove("liquid-glass-presse\
d"),t===liquidGlassPointerSurface&&(liquidGlassPointerSurface=null,liquidGlassPointerRect=null))},{passive:!0}),
document.addEventListener("pointerdown",e=>{if(!document.body||!document.body.classList.contains("li\
quid-glass-mode"))return;const t=e.target.closest?e.target.closest(LIQUID_GLASS_SURFACE_SELECTOR):null;
t&&t.classList.add("liquid-glass-pressed")},{passive:!0});const releaseLiquidGlassPress=l(e=>{const t=e.
target.closest?e.target.closest(LIQUID_GLASS_SURFACE_SELECTOR):null;t&&t.classList.remove("liquid-gl\
ass-pressed")},"releaseLiquidGlassPress");document.addEventListener("pointerup",releaseLiquidGlassPress,
{passive:!0}),document.addEventListener("pointercancel",releaseLiquidGlassPress,{passive:!0});let liquidGlassScrollTimer=0;
document.addEventListener("scroll",()=>{!document.body||!document.body.classList.contains("liquid-gl\
ass-mode")||(liquidGlassPointerRect=null,document.body.classList.add("liquid-glass-scrolling"),window.
clearTimeout(liquidGlassScrollTimer),liquidGlassScrollTimer=window.setTimeout(()=>{document.body&&document.
body.classList.remove("liquid-glass-scrolling")},140))},{passive:!0,capture:!0}),window.addEventListener(
"resize",()=>{liquidGlassPointerRect=null},{passive:!0});const MODAL_ANIM_MS=280,formatBytes=l(e=>{if(e==
null)return"0MB";const t=e/(1024*1024);return t<1024?`${t.toFixed(1)}MB`:`${(t/1024).toFixed(2)}GB`},
"formatBytes"),inspectSiteCacheStorage=l(async()=>{const e={cacheCount:0,entryCount:0,totalBytes:0,storageUsageBytes:null,
storageQuotaBytes:null};if("caches"in window)try{const t=await caches.keys();e.cacheCount=t.length;for(const n of t){
const i=await caches.open(n),a=await i.keys();e.entryCount+=a.length;for(const o of a)try{const r=await i.
match(o);if(!r)continue;const c=parseInt(r.headers.get("content-length")||"",10);if(Number.isFinite(
c)&&c>=0)e.totalBytes+=c;else{const d=await r.clone().blob();e.totalBytes+=d.size||0}}catch{}}}catch{}
if(navigator.storage&&navigator.storage.estimate)try{const t=await navigator.storage.estimate();e.storageUsageBytes=
Number(t.usage||0),e.storageQuotaBytes=Number(t.quota||0)}catch{}return e},"inspectSiteCacheStorage"),
loadSiteCacheUsage=l(async()=>{const e=get("site-cache-usage-text"),t=get("site-cache-usage-detail");
if(!(!e&&!t)){e&&(e.innerText="\u8AAD\u307F\u8FBC\u307F\u4E2D..."),t&&(t.innerText="");try{const n=await inspectSiteCacheStorage(),
i=`\u30AD\u30E3\u30C3\u30B7\u30E5\u4F7F\u7528\u91CF: ${formatBytes(n.totalBytes)} (${n.cacheCount}\u30AD\u30E3\
\u30C3\u30B7\u30E5 / ${n.entryCount}\u4EF6)`;if(n.storageQuotaBytes){const a=Math.min(100,Math.round(
n.totalBytes/n.storageQuotaBytes*100));if(e&&(e.innerText=`${i} / \u4FDD\u5B58\u9818\u57DF\u4E0A\u9650 ${formatBytes(
n.storageQuotaBytes)} (${a}%)`),t){const o=n.storageUsageBytes!==null?`\u4FDD\u5B58\u9818\u57DF\u4F7F\u7528\u91CF: ${formatBytes(
n.storageUsageBytes)}`:"\u4FDD\u5B58\u9818\u57DF\u4F7F\u7528\u91CF: \u53D6\u5F97\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F";
t.innerText=`${o} / \u30D6\u30E9\u30A6\u30B6\u306E\u5B9F\u6E2C\u5024\u3067\u3059`}}else e&&(e.innerText=
i),t&&(t.innerText=n.storageUsageBytes!==null?`\u4FDD\u5B58\u9818\u57DF\u4F7F\u7528\u91CF: ${formatBytes(
n.storageUsageBytes)}`:"\u4FDD\u5B58\u9818\u57DF\u4E0A\u9650\u306F\u3053\u306E\u30D6\u30E9\u30A6\u30B6\u3067\u306F\u53D6\u5F97\u3067\u304D\u307E\u305B\u3093")}catch{
e&&(e.innerText="\u30AD\u30E3\u30C3\u30B7\u30E5\u5BB9\u91CF\u306E\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F"),
t&&(t.innerText="")}}},"loadSiteCacheUsage");let versionUpdateCachePreferenceSavePromise=Promise.resolve();
const loadStorageUsage=l(async()=>{const e=get("storage-usage-text"),t=get("storage-usage-bar");if(!(!e||
!t)){e.innerText="\u8AAD\u307F\u8FBC\u307F\u4E2D...";try{const n=await apiFetch("/api/storage",{cache:"\
no-store"});if(!n.ok)throw new Error("HTTP "+n.status);const i=await n.json(),a=Number(i.used_bytes||
0),o=Number(i.limit_bytes||0);if(i.is_unlimited||!o)e.innerText=`\u4F7F\u7528\u91CF: ${formatBytes(a)}\
 (\u7121\u5236\u9650)`,t.style.width="0%",t.style.opacity="0.5";else{const r=Math.min(100,Math.round(
a/o*100));e.innerText=`\u4F7F\u7528\u91CF: ${formatBytes(a)} / ${formatBytes(o)} (${r}%)`,t.style.width=
`${r}%`,t.style.opacity="1"}}catch{e.innerText="\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
t.style.width="0%",t.style.opacity="0.5"}}},"loadStorageUsage"),clearSiteCacheAndReload=l(async(e,t={})=>{
const{scanFirst:n=!0}=t||{},i=e?e.innerText:"";e&&(e.disabled=!0,e.innerText="\u524A\u9664\u4E2D...");
try{const a=n?await inspectSiteCacheStorage():null;await purgeCaches();const o=a?`\u30ED\u30FC\u30AB\u30EB\u30AD\u30E3\u30C3\u30B7\u30E5 ${formatBytes(
a.totalBytes)} \u3092\u524A\u9664\u3057\u307E\u3057\u305F\u3002`:"\u30ED\u30FC\u30AB\u30EB\u30AD\u30E3\u30C3\u30B7\u30E5\u3092\u524A\u9664\u3057\u307E\u3057\u305F\u3002";
showToast(`${o} \u518D\u8AAD\u307F\u8FBC\u307F\u3057\u307E\u3059\u3002`,"success"),window.setTimeout(
()=>location.reload(),900)}catch{showToast("\u30ED\u30FC\u30AB\u30EB\u30AD\u30E3\u30C3\u30B7\u30E5\u306E\u524A\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}finally{e&&(e.disabled=!1,e.innerText=i||"\u30B5\u30A4\u30C8\u30AD\u30E3\u30C3\u30B7\u30E5\u3092\u524A\u9664")}},
"clearSiteCacheAndReload"),syncVersionUpdateCachePreferenceUi=l(()=>{const e=get("version-update-cle\
ar-cache");e&&(e.checked=!!(window.CHAT_CONFIG&&window.CHAT_CONFIG.clearCacheOnVersionUpdate))},"syn\
cVersionUpdateCachePreferenceUi"),saveVersionUpdateCachePreference=l(async e=>{window.CHAT_CONFIG&&(window.
CHAT_CONFIG.clearCacheOnVersionUpdate=!!e);try{await apiFetch(CHAT_CONFIG.urls.handleSettings,{method:"\
POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({clear_cache_on_version_update:!!e})})}catch{}},
"saveVersionUpdateCachePreference");initThemeFromServer(),applyLiquidGlassMode(INITIAL_LIQUID_GLASS_ENABLED),
measureInteractionFrames(!0);const modalCloseTimers=new WeakMap,modalOpenFrames=new WeakMap,cancelModalTransitions=l(
e=>{const t=modalCloseTimers.get(e);t&&(clearTimeout(t),modalCloseTimers.delete(e));const n=modalOpenFrames.
get(e);n&&(cancelAnimationFrame(n.first),n.second&&cancelAnimationFrame(n.second),modalOpenFrames.delete(
e))},"cancelModalTransitions"),showModal=l(e=>{const t=get(e);if(!t||t.classList.contains("modal-ope\
n"))return;const n=get("quote-popover");n&&(n.style.display="none",n.classList.remove("show"));const i=get(
"quote-math-explain-popover");i&&(i.style.display="none",i.classList.remove("show")),cancelModalTransitions(
t),t.classList.remove("hidden"),t.style.display="flex",t.classList.remove("modal-close"),t.classList.
remove("modal-open"),t.classList.add("modal-prep");const a={first:0,second:0};a.first=requestAnimationFrame(
()=>{a.second=requestAnimationFrame(()=>{modalOpenFrames.delete(t),t.classList.remove("modal-prep"),
t.classList.add("modal-open")})}),modalOpenFrames.set(t,a)},"showModal");window.showModal=showModal;
const hideModal=l((e,t={})=>{var r;e==="token-detail-modal"&&typeof cancelPromptTokenDetail=="functi\
on"&&(cancelPromptTokenDetail(),get("token-detail-estimate")&&!get("token-detail-estimate").classList.
contains("hidden")&&((r=get("prompt-token-estimate"))==null||r.focus()));const n=get(e);if(!n)return;
cancelModalTransitions(n);const i=!!(t&&t.skipConfirm),a=!!(t&&t.skipReset);if(e==="camera-capture-m\
odal"&&cameraCapturePendingFiles.length>0&&!i&&!cameraCaptureBusy){attachCameraCapturedFiles();return}
if(e==="rich-paste-modal"&&!i&&hasRichPasteContent()&&!confirm("\u8CBC\u308A\u4ED8\u3051\u305F\u5185\u5BB9\u3092\u7834\u68C4\u3057\u3066\u9589\u3058\u307E\u3059\u304B\uFF1F"))
return;if(e==="marker-modal"&&(markerState.row=null),e==="camera-capture-modal"&&(a||resetCameraCapturePending(),
stopCameraCaptureStream()),!n.classList.contains("modal-open")){n.style.display="none",n.classList.remove(
"modal-close"),n.classList.remove("modal-prep"),n.classList.add("hidden");return}n.classList.remove(
"modal-open"),n.classList.add("modal-close");const o=setTimeout(()=>{n.style.display="none",n.classList.
remove("modal-close"),n.classList.remove("modal-prep"),n.classList.add("hidden"),modalCloseTimers.delete(
n)},MODAL_ANIM_MS);modalCloseTimers.set(n,o)},"hideModal");window.hideModal=hideModal;const RICH_PASTE_ALLOWED_TAGS=[
"a","abbr","address","article","b","blockquote","br","caption","cite","code","col","colgroup","dd","\
del","details","div","dl","dt","em","figcaption","figure","h1","h2","h3","h4","h5","h6","hr","i","im\
g","kbd","li","main","mark","ol","p","pre","q","s","samp","section","small","span","strong","sub","s\
ummary","sup","table","tbody","td","th","thead","tfoot","time","tr","u","ul","var"],RICH_PASTE_ALLOWED_ATTR=[
"align","alt","cellpadding","cellspacing","class","colspan","datetime","dir","headers","height","hre\
f","lang","open","rel","reversed","rowspan","scope","src","start","style","target","title","type","v\
alue","width"],RICH_PASTE_SAFE_STYLE_PROPS=new Set(["align-items","align-self","background","backgro\
und-color","background-image","border","border-block-color","border-block-style","border-block-width",
"border-bottom","border-bottom-color","border-bottom-left-radius","border-bottom-right-radius","bord\
er-bottom-style","border-bottom-width","border-collapse","border-color","border-image","border-inlin\
e-color","border-inline-style","border-inline-width","border-left","border-left-color","border-left-\
style","border-left-width","border-radius","border-right","border-right-color","border-right-style",
"border-right-width","border-spacing","border-style","border-top","border-top-color","border-top-lef\
t-radius","border-top-right-radius","border-top-style","border-top-width","border-width","box-shadow",
"box-sizing","break-after","break-before","break-inside","clear","clip-path","color","column-gap","d\
irection","display","flex","flex-basis","flex-direction","flex-grow","flex-shrink","flex-wrap","floa\
t","font","font-family","font-feature-settings","font-kerning","font-language-override","font-optica\
l-sizing","font-size","font-size-adjust","font-stretch","font-style","font-variant","font-variant-ca\
ps","font-variant-ligatures","font-variation-settings","font-weight","gap","grid","grid-auto-columns",
"grid-auto-flow","grid-auto-rows","grid-column","grid-column-end","grid-column-start","grid-row","gr\
id-row-end","grid-row-start","grid-template","grid-template-areas","grid-template-columns","grid-tem\
plate-rows","height","hyphens","justify-content","justify-items","justify-self","letter-spacing","li\
ne-break","line-height","list-style","list-style-position","list-style-type","margin","margin-block",
"margin-block-end","margin-block-start","margin-bottom","margin-inline","margin-inline-end","margin-\
inline-start","margin-left","margin-right","margin-top","max-height","max-width","min-height","min-w\
idth","object-fit","object-position","opacity","order","orphans","outline","outline-color","outline-\
offset","outline-style","outline-width","overflow","overflow-wrap","overflow-x","overflow-y","paddin\
g","padding-block","padding-block-end","padding-block-start","padding-bottom","padding-inline","padd\
ing-inline-end","padding-inline-start","padding-left","padding-right","padding-top","page-break-afte\
r","page-break-before","page-break-inside","row-gap","table-layout","text-align","text-decoration","\
text-decoration-color","text-decoration-line","text-decoration-style","text-decoration-thickness","t\
ext-indent","text-overflow","text-shadow","text-transform","text-underline-offset","vertical-align",
"visibility","white-space","widows","width","word-break","word-spacing","writing-mode","-webkit-text\
-stroke","-webkit-text-stroke-color","-webkit-text-stroke-width"]),RICH_PASTE_NOISE_TAGS=new Set(["s\
cript","style","link","meta","noscript","iframe","canvas","svg","object","embed"]);let userSettingsSnapshot=null,
userSettingsSnapshotPromise=null,richPastePromptSaveTimer=null,richPastePromptPreferenceSyncing=!1;const getRichPasteEditor=l(
()=>get("rich-paste-storage"),"getRichPasteEditor"),getRichPasteCapture=l(()=>get("rich-paste-captur\
e"),"getRichPasteCapture"),getRichPastePrompt=l(()=>get("rich-paste-prompt"),"getRichPastePrompt"),getRichPasteUseDefaultCheckbox=l(
()=>get("rich-paste-use-default"),"getRichPasteUseDefaultCheckbox"),getRichPasteStatus=l(()=>get("ri\
ch-paste-status"),"getRichPasteStatus"),downloadBlob=l((e,t)=>{const n=URL.createObjectURL(e),i=document.
createElement("a");i.href=n,i.download=t,document.body.appendChild(i),i.click(),setTimeout(()=>{document.
body.removeChild(i),URL.revokeObjectURL(n)},100)},"downloadBlob"),getRichPasteEffectivePrompt=l((e=null)=>{
if(e&&e.rich_paste_prompt_use_custom_default){const t=String(e.rich_paste_prompt_default||"").trim();
if(t)return t}return RICH_PASTE_DEFAULT_PROMPT},"getRichPasteEffectivePrompt"),syncRichPastePromptPreferencesUi=l(
(e=null,t={})=>{const n=!!t.preservePrompt,i=getRichPastePrompt(),a=getRichPasteUseDefaultCheckbox();
a&&(a.checked=!!(e&&e.rich_paste_prompt_use_custom_default)),i&&!richPastePromptPreferenceSyncing&&!n&&
(i.value=getRichPasteEffectivePrompt(e))},"syncRichPastePromptPreferencesUi"),cacheUserSettings=l((e,t={})=>(userSettingsSnapshot=
e||null,syncRichPastePromptPreferencesUi(userSettingsSnapshot,t),userSettingsSnapshot),"cacheUserSet\
tings"),SETTINGS_LOAD_TIMEOUT_MS=15e3,fetchSettingsSnapshot=l(async()=>{const e=new AbortController,
t=setTimeout(()=>e.abort(),SETTINGS_LOAD_TIMEOUT_MS);try{const n=await apiFetch(CHAT_CONFIG.urls.handleSettingsQuery,
{cache:"no-store",signal:e.signal});if(!n.ok){const a=new Error("HTTP "+n.status);throw a.retryable=
n.status>=500||n.status===429,a}const i=await n.json();if(!i||typeof i!="object")throw new Error("In\
valid settings response");return cacheUserSettings(i)}finally{clearTimeout(t)}},"fetchSettingsSnapsh\
ot"),ensureUserSettingsSnapshot=l(async()=>userSettingsSnapshot||(userSettingsSnapshotPromise||(userSettingsSnapshotPromise=
(async()=>{for(let e=0;e<2;e++)try{return await fetchSettingsSnapshot()}catch(t){if(t.retryable===!1||
e===1)return null;await new Promise(n=>setTimeout(n,500))}return null})().finally(()=>{userSettingsSnapshotPromise=
null})),await userSettingsSnapshotPromise),"ensureUserSettingsSnapshot"),isUserSystemPromptActive=l(
e=>!!(e&&String(e.system_prompt||"").trim()&&e.system_prompt_enabled!==!1),"isUserSystemPromptActive");
window.applySavedUserSystemPromptSettings=e=>{if(!e)return;const t=userSettingsSnapshot||null,n=Object.
assign({},t||{},e);cacheUserSettings(n);try{const i=document.getElementById("enable-sys-prompt"),a=!t||
String(t.system_prompt||"")!==String(n.system_prompt||"")||t.system_prompt_enabled!==!1!=(n.system_prompt_enabled!==
!1);if(i&&a){const o=isUserSystemPromptActive(n);i.disabled?o?i.dataset.restoreChecked="1":delete i.
dataset.restoreChecked:i.checked!==o&&(i.checked=o,i.dispatchEvent(new Event("change",{bubbles:!0})))}}catch{}
fetchSettingsSnapshot().catch(()=>{})};const saveRichPastePromptPreferences=l(async()=>{const e=getRichPastePrompt(),
t=getRichPasteUseDefaultCheckbox();if(!e||!t)return;const n={rich_paste_prompt_default:e.value||"",rich_paste_prompt_use_custom_default:!!t.
checked};try{await apiFetch(CHAT_CONFIG.urls.handleSettings,{method:"POST",headers:{"Content-Type":"\
application/json"},body:JSON.stringify(n)}),cacheUserSettings(Object.assign({},userSettingsSnapshot||
{},n),{preservePrompt:!0})}catch{}},"saveRichPastePromptPreferences"),queueRichPastePromptPreferenceSave=l(
()=>{richPastePromptSaveTimer&&clearTimeout(richPastePromptSaveTimer),richPastePromptSaveTimer=setTimeout(
()=>{richPastePromptSaveTimer=null,saveRichPastePromptPreferences()},500)},"queueRichPastePromptPref\
erenceSave"),hasRichPasteContent=l(()=>{const e=getRichPasteEditor();return e?(e.textContent||"").trim()?
!0:!!e.querySelector("img,table,ul,ol,blockquote,h1,h2,h3,h4,h5,h6,pre,code"):!1},"hasRichPasteConte\
nt"),updateRichPasteStatus=l(()=>{const e=getRichPasteEditor(),t=getRichPasteStatus();if(!t||!e)return;
const n=(e.innerText||"").trim();if(!n){t.textContent="\u307E\u3060\u5185\u5BB9\u304C\u3042\u308A\u307E\u305B\u3093\u3002";
return}const i=e.querySelectorAll("img").length,a=e.querySelectorAll("table").length,o=e.querySelectorAll(
"a").length,r=e.querySelectorAll("h1,h2,h3,h4,h5,h6").length;t.textContent=`${n.length} \u6587\u5B57 / \u753B\u50CF ${i}\
 / \u8868 ${a} / \u30EA\u30F3\u30AF ${o} / \u898B\u51FA\u3057 ${r}`},"updateRichPasteStatus"),focusRichPasteEditor=l(
()=>{const e=getRichPasteCapture();if(!e)return;e.focus(),e.value=e.value||"",window.getSelection&&window.
getSelection()&&e.select&&e.select()},"focusRichPasteEditor"),clearRichPasteEditor=l((e=!0)=>{const t=getRichPasteEditor();
t&&(t.innerHTML="");const n=getRichPasteCapture();if(n&&(n.value=""),!e){const i=getRichPastePrompt();
i&&(i.value=RICH_PASTE_DEFAULT_PROMPT)}updateRichPasteStatus()},"clearRichPasteEditor"),sanitizeRichPasteStyle=l(
e=>{if(!e)return"";const t=[];return String(e).split(";").forEach(n=>{const i=n.trim();if(!i)return;
const a=i.indexOf(":");if(a<=0)return;const o=i.slice(0,a).trim().toLowerCase(),r=i.slice(a+1).trim();
if(!RICH_PASTE_SAFE_STYLE_PROPS.has(o)||!r||r.length>1e3)return;const c=r.toLowerCase();c.includes("\
url(")||c.includes("expression(")||c.includes("javascript:")||c.includes("@import")||c.includes("beh\
avior:")||c.includes("-moz-binding")||c.includes("var(")||c.includes("env(")||t.push(`${o}: ${r}`)}),
t.join("; ")},"sanitizeRichPasteStyle");let richPasteColorCanvasContext=null;const parseRichPasteCssColor=l(
e=>{const t=String(e||"").trim();if(!t||t==="inherit"||t==="currentcolor"||t==="transparent"||window.
CSS&&typeof window.CSS.supports=="function"&&!window.CSS.supports("color",t))return null;try{if(!richPasteColorCanvasContext){
const a=document.createElement("canvas");a.width=1,a.height=1,richPasteColorCanvasContext=a.getContext(
"2d",{willReadFrequently:!0})}const n=richPasteColorCanvasContext;if(!n)return null;n.clearRect(0,0,
1,1),n.fillStyle="rgba(1, 2, 3, 0.004)",n.fillStyle=t,n.fillRect(0,0,1,1);const i=n.getImageData(0,0,
1,1).data;return!i||i[3]===0?null:{r:i[0],g:i[1],b:i[2],a:i[3]/255}}catch{return null}},"parseRichPa\
steCssColor"),richPasteColorLuminance=l(e=>{if(!e)return 0;const t=l(n=>{const i=Math.max(0,Math.min(
255,Number(n)||0))/255;return i<=.04045?i/12.92:Math.pow((i+.055)/1.055,2.4)},"channel");return .2126*
t(e.r)+.7152*t(e.g)+.0722*t(e.b)},"richPasteColorLuminance"),richPasteColorContrast=l((e,t)=>{const n=richPasteColorLuminance(
e),i=richPasteColorLuminance(t);return(Math.max(n,i)+.05)/(Math.min(n,i)+.05)},"richPasteColorContra\
st"),richPasteColorCss=l(e=>e?`rgb(${Math.round(e.r)}, ${Math.round(e.g)}, ${Math.round(e.b)})`:"","\
richPasteColorCss"),makeRichPasteTheme=l((e,t)=>{const n=richPasteColorLuminance(e)<.32;let i=t;return(!i||
richPasteColorContrast(e,i)<3)&&(i=n?{r:244,g:244,b:245,a:1}:{r:17,g:24,b:39,a:1}),{mode:n?"dark":"l\
ight",background:richPasteColorCss(e),foreground:richPasteColorCss(i),muted:n?"rgb(161, 161, 170)":"\
rgb(100, 116, 139)",border:n?"rgb(63, 63, 70)":"rgb(203, 213, 225)",surface:n?"rgb(33, 33, 33)":"rgb\
(248, 250, 252)",quote:n?"rgb(39, 39, 42)":"rgb(255, 249, 235)",link:n?"rgb(125, 211, 252)":"rgb(15,\
 118, 110)"}},"makeRichPasteTheme"),detectRichPasteTheme=l(e=>{const t={r:255,g:255,b:255,a:1},n={r:17,
g:24,b:39,a:1},i=document.createElement("template");if(i.innerHTML=String(e||""),!i.content.querySelector(
"*"))return makeRichPasteTheme(t,n);const a=document.createElement("div");a.setAttribute("aria-hidde\
n","true"),a.style.position="fixed",a.style.left="-100000px",a.style.top="0",a.style.width="794px",a.
style.visibility="hidden",a.style.pointerEvents="none",a.style.color="#111827",a.style.background="t\
ransparent",a.appendChild(i.content.cloneNode(!0)),document.body.appendChild(a);try{const o=[a,...Array.
from(a.querySelectorAll("*")).slice(0,5e3)],r=[],c=new Map;let d=0;const m=l(x=>Array.from(x.childNodes||
[]).reduce((k,C)=>C&&C.nodeType===Node.TEXT_NODE?k+String(C.textContent||"").replace(/\s+/g," ").trim().
length:k,0),"directTextLength");o.forEach(x=>{if(!x||x===a||!x.style)return;const k=window.getComputedStyle(
x),C=m(x);if(C>0){const $=parseRichPasteCssColor(k.color);if($&&$.a>=.5){const R=richPasteColorCss($),
D=c.get(R)||{color:$,weight:0};D.weight+=C,c.set(R,D),d+=C}}if(!!(String(x.style.backgroundColor||"").
trim()||String(x.style.background||"").trim())){const $=parseRichPasteCssColor(k.backgroundColor);if($&&
$.a>=.72){const R=String(x.textContent||"").replace(/\s+/g," ").trim().length;r.push({color:$,weight:Math.
max(1,R)})}}});const g=Array.from(c.values()).sort((x,k)=>k.weight-x.weight),b=g.length?g[0].color:null,
y=g.reduce((x,k)=>x+(richPasteColorLuminance(k.color)>=.6?k.weight:0),0);r.sort((x,k)=>k.weight-x.weight);
let w=r.length?r[0].color:null;return w||(w=d>0&&y/d>=.55?{r:11,g:11,b:12,a:1}:t),makeRichPasteTheme(
w,b||n)}catch{return makeRichPasteTheme(t,n)}finally{a.parentNode&&a.parentNode.removeChild(a)}},"de\
tectRichPasteTheme"),prepareRichPastePdfClone=l((e,t)=>{if(!e)return;const n=e.head||e.querySelector(
"head");n&&Array.from(n.querySelectorAll('link[rel="stylesheet"]')).forEach(i=>{try{i.remove()}catch{}}),
e.body&&(e.body.style.margin="0",e.body.style.background=t.background,e.body.style.color=t.foreground)},
"prepareRichPastePdfClone"),normalizeRichPasteTree=l(e=>{!e||typeof e.querySelectorAll!="function"||
e.querySelectorAll("*").forEach(t=>{if(!t||!t.getAttribute||!t.parentNode)return;const n=String(t.tagName||
"").toLowerCase();if(RICH_PASTE_NOISE_TAGS.has(n)){t.remove();return}t.removeAttribute("class"),t.removeAttribute(
"id"),t.removeAttribute("role"),t.removeAttribute("aria-label"),n==="img"&&(t.setAttribute("loading",
"eager"),t.setAttribute("decoding","sync"),t.removeAttribute("srcset"),t.removeAttribute("sizes"));const i=t.
getAttribute("style");if(i){const a=sanitizeRichPasteStyle(i);a?t.setAttribute("style",a):t.removeAttribute(
"style")}})},"normalizeRichPasteTree"),extractRichPasteArticleHtml=l(e=>{const n=new DOMParser().parseFromString(
String(e||""),"text/html");if(!n.body)return"";const i=(n.body.textContent||"").replace(/\s+/g," ").
trim().length,a=n.body.querySelectorAll("*").length;if(i<1e3||a<120)return n.body.innerHTML;const r=[
...Array.from(n.body.querySelectorAll("article")),...Array.from(n.body.querySelectorAll("main")),...Array.
from(n.body.querySelectorAll('[role="main"],[role="article"]'))].filter(d=>(d.textContent||"").replace(
/\s+/g," ").trim().length>=i*.65);r.sort((d,m)=>{const g=+!!m.querySelector("h1")-+!!d.querySelector(
"h1");return g||d.querySelectorAll("*").length-m.querySelectorAll("*").length});const c=r[0]||null;return c?
c.outerHTML:n.body.innerHTML},"extractRichPasteArticleHtml"),sanitizeRichPasteHtml=l(e=>{if(!window.
DOMPurify||typeof window.DOMPurify.sanitize!="function"){const a=new DOMParser().parseFromString(String(
e||""),"text/html");return escapeHtml(a.body?a.body.textContent:"")}let t=extractRichPasteArticleHtml(
e),n=window.DOMPurify.sanitize(t||"",{ALLOWED_TAGS:RICH_PASTE_ALLOWED_TAGS,ALLOWED_ATTR:RICH_PASTE_ALLOWED_ATTR,
KEEP_CONTENT:!0});if((!n||n.trim()==="")&&e&&e.trim()!==""&&(n=window.DOMPurify.sanitize(e,{ALLOWED_TAGS:RICH_PASTE_ALLOWED_TAGS,
ALLOWED_ATTR:RICH_PASTE_ALLOWED_ATTR,KEEP_CONTENT:!0})),!n)return"";const i=document.createElement("\
template");return i.innerHTML=n,normalizeRichPasteTree(i.content),i.innerHTML},"sanitizeRichPasteHtm\
l"),normalizeRichPastePrintHtml=l(e=>{const t=document.createElement("template");t.innerHTML=String(
e||"");const n=Array.from(t.content.querySelectorAll("*")),i=n.reduce((d,m)=>{const g=String(m.style&&
m.style.display||"").trim().toLowerCase();return d+(["flex","inline-flex","grid","inline-grid"].includes(
g)?1:0)},0),a=n.reduce((d,m)=>{if(!m||!m.style||!["article","div","main","section"].includes(String(
m.tagName||"").toLowerCase()))return d;const g=String(m.getAttribute("style")||""),b=Array.from(g.matchAll(
/(?:^|;)\s*padding(?:-left|-right|-inline|-inline-start|-inline-end)?\s*:\s*([^;]+)/gi)).some(w=>Array.
from(w[1].matchAll(/(-?\d+(?:\.\d+)?)px/gi)).some(x=>Math.abs(Number(x[1])||0)>=96)),y=Array.from(g.
matchAll(/(?:^|;)\s*(?:width|min-width)\s*:\s*(-?\d+(?:\.\d+)?)px/gi)).some(w=>Math.abs(Number(w[1])||
0)>720);return d+(b||y?1:0)},0);if(n.length<=500&&i<=24&&a===0)return t.innerHTML;const o=new Set(["\
align-items","align-self","column-gap","flex","flex-basis","flex-direction","flex-grow","flex-shrink",
"flex-wrap","gap","grid","grid-auto-columns","grid-auto-flow","grid-auto-rows","grid-column","grid-c\
olumn-end","grid-column-start","grid-row","grid-row-end","grid-row-start","grid-template","grid-temp\
late-areas","grid-template-columns","grid-template-rows","justify-content","justify-items","justify-\
self","order","row-gap"]),r=new Set(["article","div","main","section"]),c=new Set(["padding","paddin\
g-left","padding-right","padding-inline","padding-inline-start","padding-inline-end"]);return n.forEach(
d=>{if(!d||!d.style)return;const m=String(d.tagName||"").toLowerCase(),g=[];String(d.getAttribute("s\
tyle")||"").split(";").forEach(b=>{if(!b||b.indexOf(":")<0)return;const y=b.indexOf(":"),w=b.slice(0,
y).trim().toLowerCase();let x=b.slice(y+1).trim();if(!(!w||!x||o.has(w))&&!["height","max-height","m\
in-height","overflow","overflow-x","overflow-y"].includes(w)&&!(["width","min-width"].includes(w)&&r.
has(m))){if(c.has(w)&&r.has(m)&&Array.from(x.matchAll(/(-?\d+(?:\.\d+)?)px/gi)).map(C=>Math.abs(Number(
C[1])||0)).some(C=>C>=96)&&(x="0px"),w==="display"){const k=x.toLowerCase();["flex","grid"].includes(
k)?x="block":["inline-flex","inline-grid"].includes(k)&&(x="inline-block")}g.push(`${w}: ${x}`)}}),g.
length?d.setAttribute("style",g.join("; ")):d.removeAttribute("style")}),t.innerHTML},"normalizeRich\
PastePrintHtml"),getRichPasteSelectionRange=l(e=>{const t=window.getSelection&&window.getSelection();
if(!t||!t.rangeCount)return null;const n=t.getRangeAt(0);if(e&&e.contains(n.commonAncestorContainer))
return n;const i=document.createRange();return i.selectNodeContents(e),i.collapse(!1),i},"getRichPas\
teSelectionRange"),insertNodeIntoRichPasteEditor=l(e=>{const t=getRichPasteEditor();!t||!e||(t.appendChild(
e),updateRichPasteStatus())},"insertNodeIntoRichPasteEditor"),insertHtmlIntoRichPasteEditor=l(e=>{const t=sanitizeRichPasteHtml(
e);if(!t||t.trim()==="")return!1;const n=document.createElement("template");n.innerHTML=t;const i=n.
content.cloneNode(!0);return insertNodeIntoRichPasteEditor(i),!0},"insertHtmlIntoRichPasteEditor"),insertTextIntoRichPasteEditor=l(
e=>{if(e==null)return;const t=document.createTextNode(String(e));insertNodeIntoRichPasteEditor(t)},"\
insertTextIntoRichPasteEditor"),blobToDataUrl=l(e=>new Promise((t,n)=>{const i=new FileReader;i.onload=
()=>t(String(i.result||"")),i.onerror=()=>n(i.error||new Error("clipboard_image_read_failed")),i.readAsDataURL(
e)}),"blobToDataUrl"),insertClipboardImageBlob=l(async(e,t="clipboard-image")=>{if(!e)return!1;const n=await blobToDataUrl(
e);return n?(insertHtmlIntoRichPasteEditor(`<p><img src="${escapeHtml(n)}" alt="${escapeHtml(t)}"></\
p>`),!0):!1},"insertClipboardImageBlob"),readClipboardRichContent=l(async()=>{if(!navigator.clipboard||
!navigator.clipboard.read)throw new Error("\u3053\u306E\u30D6\u30E9\u30A6\u30B6\u306F\u30EA\u30C3\u30C1\u30AF\u30EA\u30C3\u30D7\u30DC\u30FC\u30C9\u8AAD\u307F\u53D6\u308A\u306B\u5BFE\u5FDC\u3057\u3066\u3044\u307E\u305B\u3093");
const e=getRichPasteCapture();e&&(e.value="");const t=await navigator.clipboard.read();if(!t||!t.length)
return!1;let n=!1;for(const i of t){if(!i)continue;const a=Array.from(i.types||[]);let o=!1;if(a.includes(
"text/html")){const d=await(await i.getType("text/html")).text();d&&insertHtmlIntoRichPasteEditor(d)&&
(n=!0,o=!0)}if(!o&&a.includes("text/plain")){const d=await(await i.getType("text/plain")).text();d&&
(insertTextIntoRichPasteEditor(d),n=!0)}const r=a.find(c=>c&&c.startsWith("image/"));if(!o&&r){const c=await i.
getType(r);await insertClipboardImageBlob(c,"clipboard-image")&&(n=!0)}}return n},"readClipboardRich\
Content"),ingestRichPasteClipboardData=l(async e=>{if(!e)return!1;let t=!1;const n=e.getData&&e.getData(
"text/html"),i=e.getData&&e.getData("text/plain");let a=!1;n&&insertHtmlIntoRichPasteEditor(n)&&(t=!0,
a=!0),!a&&i&&(insertTextIntoRichPasteEditor(i),t=!0);const r=Array.from(e.items||[]).filter(c=>c&&c.
kind==="file").map(c=>c.getAsFile()).filter(c=>c&&c.type&&c.type.startsWith("image/"));if(!a&&r.length)
for(const c of r)try{await insertClipboardImageBlob(c,c.name||"clipboard-image")&&(t=!0)}catch{}return t},
"ingestRichPasteClipboardData"),buildRichPastePdfFilename=l(()=>{const e=new Date,t=l(n=>String(n).padStart(
2,"0"),"pad");return`clipboard_rich_${e.getFullYear()}${t(e.getMonth()+1)}${t(e.getDate())}_${t(e.getHours())}${t(
e.getMinutes())}${t(e.getSeconds())}.pdf`},"buildRichPastePdfFilename"),getRichPasteProgressElements=l(
()=>({container:get("rich-paste-progress-container"),bar:get("rich-paste-progress-bar"),text:get("ri\
ch-paste-progress-text")}),"getRichPasteProgressElements"),setRichPasteProgress=l((e,t=null)=>{const{
container:n,bar:i,text:a}=getRichPasteProgressElements(),o=Math.max(0,Math.min(100,Number(e)||0));if(n&&
(n.classList.remove("hidden"),n.style.setProperty("display","block","important")),i&&(i.style.width=
`${o}%`,i.style.transform="none"),a&&(a.textContent=`${Math.round(o)}%`),t&&n){const r=n.querySelector(
".text-amber-400");r&&(r.innerHTML=`<i class="fas fa-spinner fa-spin"></i> ${escapeHtml(t)}`)}},"set\
RichPasteProgress"),hideRichPasteProgress=l(()=>{const{container:e,bar:t}=getRichPasteProgressElements();
t&&(t.style.transform="scaleX(0)"),e&&(e.classList.add("hidden"),e.style.display="none")},"hideRichP\
asteProgress"),inferRichPasteTitle=l(()=>{const e=getRichPasteEditor();if(!e)return"Clipboard Export";
const t=e.querySelector("h1, h2, h3, h4, h5, h6");if(t&&t.textContent&&t.textContent.trim())return t.
textContent.trim().slice(0,48);const n=(e.innerText||"").trim().replace(/\s+/g," ");return n?n.slice(
0,48):"Clipboard Export"},"inferRichPasteTitle"),waitForRichPasteMedia=l(async(e,t=2500)=>{if(!e)return;
const n=new Promise(a=>setTimeout(a,Math.max(0,t))),i=Promise.all(Array.from(e.querySelectorAll("img")||
[]).map(a=>!a||a.complete?Promise.resolve():new Promise(o=>{let r=!1;const c=l(()=>{r||(r=!0,o())},"\
finish");a.addEventListener("load",c,{once:!0}),a.addEventListener("error",c,{once:!0}),setTimeout(c,
Math.max(250,Math.min(t,2e3)))})));if(await Promise.race([i,n]),document.fonts&&document.fonts.ready)
try{await Promise.race([document.fonts.ready,n])}catch{}},"waitForRichPasteMedia"),normalizeRichPastePdfText=l(
e=>String(e||"").replace(/\u00a0/g," ").replace(/\r\n?/g,`
`).replace(/[ \t\f\v]+/g," ").replace(/\n[ \t]+/g,`
`).replace(/[ \t]+\n/g,`
`).replace(/\n{3,}/g,`

`).trim(),"normalizeRichPastePdfText"),normalizeRichPastePdfCodeText=l(e=>String(e||"").replace(/\u00a0/g,
" ").replace(/\r\n?/g,`
`),"normalizeRichPastePdfCodeText"),collectRichPasteInlineSegments=l((e,t={})=>{if(!e)return[];const n=t.
allowLinks!==!1,i=[],a=l((o,r)=>{if(!o)return;if(o.nodeType===Node.TEXT_NODE){const m=o.textContent||
"";m&&i.push(Object.assign({},r,{text:m}));return}if(o.nodeType!==Node.ELEMENT_NODE)return;const c=String(
o.tagName||"").toLowerCase();if(RICH_PASTE_NOISE_TAGS.has(c))return;if(c==="br"){i.push({text:`
`});return}const d=Object.assign({},r);["b","strong"].includes(c)&&(d.bold=!0),["i","em"].includes(c)&&
(d.italic=!0),c==="a"&&n&&(d.link=String(o.getAttribute("href")||"").trim()),c==="code"&&(d.monospace=
!0),Array.from(o.childNodes||[]).forEach(m=>a(m,d))},"walk");return a(e,{bold:!!t.bold,italic:!!t.italic}),
i},"collectRichPasteInlineSegments"),collectRichPasteInlineText=l((e,t={})=>collectRichPasteInlineSegments(
e,t).map(i=>i.text).join(""),"collectRichPasteInlineText"),collectRichPasteTableRows=l(e=>{const t=[];
return Array.from(e.querySelectorAll("tr")||[]).forEach(n=>{n&&n.closest&&n.closest("table")===e&&t.
push(n)}),t},"collectRichPasteTableRows"),makeRichPasteTableMarkdown=l(e=>{const t=e&&e.querySelector?
e.querySelector("caption"):null,n=t?normalizeRichPastePdfText(collectRichPasteInlineText(t)):"",i=collectRichPasteTableRows(
e).map(d=>Array.from(d.children||[]).filter(g=>{const b=String(g.tagName||"").toLowerCase();return b===
"th"||b==="td"}).map(g=>normalizeRichPastePdfText(collectRichPasteInlineText(g))||" ")).filter(d=>d.
length);if(!i.length)return n||"[table]";const a=i.reduce((d,m)=>Math.max(d,m.length),0),o=i.map(d=>{
const m=d.slice(0,a);for(;m.length<a;)m.push(" ");return m}),r=`| ${Array(a).fill("---").join(" | ")}\
 |`,c=[];n&&(c.push(`Table: ${n}`),c.push("")),c.push(`| ${o[0].join(" | ")} |`),c.push(r);for(let d=1;d<
o.length;d+=1)c.push(`| ${o[d].join(" | ")} |`);return c.join(`
`)},"makeRichPasteTableMarkdown"),collectRichPasteListBlocks=l((e,t=!1,n=0)=>{const i=[],a=Array.from(
e.children||[]).filter(r=>String(r.tagName||"").toLowerCase()==="li");let o=1;return a.forEach(r=>{const c=r.
cloneNode(!0);Array.from(c.querySelectorAll("ul,ol")||[]).forEach(m=>{try{m.remove()}catch{}});const d=collectRichPasteInlineSegments(
c);d.length>0&&i.push({type:"list_item",ordered:t,depth:n,index:o,segments:d}),Array.from(r.children||
[]).forEach(m=>{const g=String(m.tagName||"").toLowerCase();(g==="ul"||g==="ol")&&i.push(...collectRichPasteListBlocks(
m,g==="ol",n+1))}),o+=1}),i},"collectRichPasteListBlocks"),collectRichPastePdfBlocks=l((e,t=0)=>{const n=[];
if(!e)return n;let i=[];const a=l(()=>{i.length!==0&&(n.push({type:"paragraph",segments:[...i]}),i=[])},
"flushBuffer");return Array.from(e.childNodes||[]).forEach(o=>{if(!o)return;if(o.nodeType===Node.TEXT_NODE){
const m=(o.textContent||"").replace(/\u00a0/g," ");m&&i.push({text:m});return}if(o.nodeType!==Node.ELEMENT_NODE)
return;const r=String(o.tagName||"").toLowerCase();if(RICH_PASTE_NOISE_TAGS.has(r))return;if(r==="br"){
i.push({text:`
`});return}if(/^h[1-6]$/.test(r)){a();const m=collectRichPasteInlineSegments(o);m.length>0&&n.push({
type:"heading",level:Number(r.slice(1))||1,segments:m});return}if(r==="p"){a();const m=collectRichPasteInlineSegments(
o);m.length>0&&n.push({type:"paragraph",segments:m});return}if(r==="blockquote"){a();const m=collectRichPasteInlineSegments(
o,{italic:!0});m.length>0&&n.push({type:"blockquote",segments:m});return}if(r==="pre"){a();const m=normalizeRichPastePdfCodeText(
o.innerText||o.textContent||"");m.trim()&&n.push({type:"code",text:m});return}if(r==="table"){a();const m=makeRichPasteTableMarkdown(
o);m&&n.push({type:"table",text:m});return}if(r==="ul"||r==="ol"){a(),n.push(...collectRichPasteListBlocks(
o,r==="ol",t));return}if(r==="hr"){a(),n.push({type:"hr"});return}if(r==="figure"){a();const m=o.querySelector(
"img");m&&n.push({type:"image",src:String(m.getAttribute("src")||"").trim(),alt:String(m.getAttribute(
"alt")||m.getAttribute("title")||"").trim(),title:String(m.getAttribute("title")||"").trim()});const g=o.
querySelector("figcaption");if(g){const b=collectRichPasteInlineSegments(g);b.length>0&&n.push({type:"\
paragraph",segments:b})}return}if(r==="img"){a(),n.push({type:"image",src:String(o.getAttribute("src")||
"").trim(),alt:String(o.getAttribute("alt")||o.getAttribute("title")||"").trim(),title:String(o.getAttribute(
"title")||"").trim()});return}if(r==="li"){a(),n.push(...collectRichPasteListBlocks(o,!1,t));return}
if(Array.from(o.children||[]).some(m=>{const g=String(m.tagName||"").toLowerCase();return/^h[1-6]$/.
test(g)||["p","div","section","article","main","blockquote","pre","table","ul","ol","hr","figure","i\
mg","li"].includes(g)})&&["div","section","article","main","figure"].includes(r)){a(),n.push(...collectRichPastePdfBlocks(
o,t+1));return}const d=collectRichPasteInlineSegments(o);d.length>0&&i.push(...d)}),a(),n},"collectR\
ichPastePdfBlocks"),detectImageMimeType=l(e=>{const t=String(e||"").match(/^data:(image\/[a-z0-9.+-]+);/i);
return t?t[1].toLowerCase():"image/png"},"detectImageMimeType"),loadRichPasteImageData=l(async(e,t=3e3)=>{
const n=String(e||"").trim();if(!n)return null;if(n.startsWith("data:image/"))return{dataUrl:n,mimeType:detectImageMimeType(
n)};let i=null;try{i=new URL(n,window.location.href)}catch{return null}if(!(i.origin===window.location.
origin))return null;const o=(async()=>{try{const r=await fetch(i.toString(),{credentials:"same-origi\
n",cache:"force-cache"});if(!r.ok)return null;const c=await r.blob(),d=await blobToDataUrl(c);return{
dataUrl:d,mimeType:c.type||detectImageMimeType(d)}}catch{return null}})();return await Promise.race(
[o,new Promise(r=>setTimeout(()=>r(null),Math.max(250,t)))])},"loadRichPasteImageData"),buildRichPastePreviewHtml=l(
(e="preview")=>{const t=getRichPasteEditor();if(!t)return"";const n=inferRichPasteTitle(),i=new Date().
toLocaleString("ja-JP"),a=sanitizeRichPasteHtml(t.innerHTML||""),o=detectRichPasteTheme(a),r=normalizeRichPastePrintHtml(
a),c=e==="pdf";return`<!DOCTYPE html>
<html lang="ja">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>${escapeHtml(n)} - Preview</title>
  <style>
        :root {
          color-scheme: ${o.mode};
          --rp-background: ${o.background};
          --rp-foreground: ${o.foreground};
          --rp-muted: ${o.muted};
          --rp-border: ${o.border};
          --rp-surface: ${o.surface};
          --rp-quote: ${o.quote};
          --rp-link: ${o.link};
        }
	    body { margin: 0; background: ${c?"var(--rp-background)":"#eef2f7"}; color: var(--rp-foreground\
); font-family: "Noto Sans JP", system-ui, sans-serif; }
	    .page { max-width: ${c?"794px":"920px"}; margin: 0 auto; padding: ${c?"28px 30px 36px":"24px"};\
 }
	    .card { background: var(--rp-background); color: var(--rp-foreground); border: 1px solid var(--\
rp-border); border-radius: 18px; padding: 20px; box-shadow: ${c?"none":"0 18px 45px rgba(15,23,42,0.\
14)"}; }
	    .title { margin: 0; font-size: ${c?"22px":"24px"}; line-height: 1.35; color: var(--rp-foregroun\
d); }
	    .meta { margin-top: 8px; color: var(--rp-muted); font-size: 12px; }
	    .content { margin-top: 18px; color: var(--rp-foreground); font-size: 15px; line-height: 1.7; wo\
rd-break: break-word; overflow-wrap: anywhere; }
	    .content img, .content video, .content iframe, .content table, .content pre, .content blockquot\
e { max-width: 100%; }
	    .content table { display: block; overflow-x: auto; border-collapse: collapse; }
	    .content th, .content td { border: 1px solid var(--rp-border); padding: 8px 10px; }
	    .content th { background: var(--rp-surface); }
	    .content pre { padding: 14px 16px; border: 1px solid var(--rp-border); border-radius: 14px; bac\
kground: var(--rp-surface); color: var(--rp-foreground); overflow: auto; }
	    .content code { background: var(--rp-surface); color: var(--rp-foreground); }
	    .content pre code { background: transparent; }
	    .content blockquote { margin: 1em 0; padding: 12px 16px; border-left: 4px solid #f59e0b; backgr\
ound: var(--rp-quote); color: var(--rp-foreground); border-radius: 12px; }
	    .content a { color: var(--rp-link); }
    .toolbar { display:${c?"none":"flex"}; gap:10px; margin-top: 16px; flex-wrap: wrap; }
    .toolbar button { border: 1px solid var(--rp-border); background: var(--rp-surface); color: var(\
--rp-foreground); border-radius: 999px; padding: 8px 12px; cursor: pointer; }
    ${c?".card { border-radius: 0; } .page { max-width: none; padding: 0; }":""}
  </style>
</head>
<body>
  <div class="page">
    <div class="card">
      <h1 class="title">${escapeHtml(n)}</h1>
      <div class="meta">Clipboard import | ${escapeHtml(i)} | \u672C\u6587\u78BA\u8A8D\u7528\u30D7\u30EC\u30D3\u30E5\u30FC</div>
      <div class="toolbar">
        <button onclick="window.close()">\u9589\u3058\u308B</button>
      </div>
      <div class="content">${r||"<p>\u5185\u5BB9\u304C\u3042\u308A\u307E\u305B\u3093\u3002</p>"}</di\
v>
    </div>
  </div>
</body>
</html>`},"buildRichPastePreviewHtml"),openSandboxedHtmlTab=l(e=>{const n=`<!doctype html><html><hea\
d><meta charset="utf-8"><meta name="referrer" content="no-referrer"><style>html,body,iframe{width:10\
0%;height:100%;margin:0;border:0;background:#fff}body{overflow:hidden}</style></head><body><iframe i\
d="preview" sandbox="allow-scripts allow-forms allow-modals allow-popups" referrerpolicy="no-referre\
r"></iframe><script>document.getElementById('preview').srcdoc=${JSON.stringify(String(e||"")).replace(
/</g,"\\u003c").replace(/\u2028/g,"\\u2028").replace(/\u2029/g,"\\u2029")};<\/script></body></html>`,
i=new Blob([n],{type:"text/html;charset=utf-8"}),a=URL.createObjectURL(i);return window.open(a,"_bla\
nk","noopener,noreferrer"),setTimeout(()=>URL.revokeObjectURL(a),6e4),!0},"openSandboxedHtmlTab"),openRichPastePreviewTab=l(
()=>{const e=buildRichPastePreviewHtml("preview");if(!e){showToast("\u78BA\u8A8D\u3059\u308B\u5185\u5BB9\u304C\u3042\u308A\u307E\u305B\u3093",
"warning",!0);return}openSandboxedHtmlTab(e)||showToast("\u5225\u30BF\u30D6\u306E\u8868\u793A\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)},"openRichPastePreviewTab"),renderRichPastePdfBlob=l(async()=>{const e=get("rich-paste-p\
rogress-container"),t=get("rich-paste-progress-bar"),n=get("rich-paste-progress-text"),i=l(y=>{const w=Math.
max(0,Math.min(100,Number(y)||0));t&&(t.style.width="100%",t.style.transformOrigin="left center",(!t.
style.transition||t.style.transition.indexOf("transform")===-1)&&(t.style.transition="transform 0.45\
s cubic-bezier(0.22, 1, 0.36, 1)"),t.style.transform=`scaleX(${w/100})`,t.style.willChange="transfor\
m"),n&&(n.innerText=`${Math.round(w)}%`)},"updateProgress");e&&(e.classList.remove("hidden"),e.style.
setProperty("display","block","important")),t&&(t.style.transition="none",t.style.width="100%",t.style.
transformOrigin="left center",t.style.transform="scaleX(0)",t.offsetHeight,t.style.transition="trans\
form 0.45s cubic-bezier(0.22, 1, 0.36, 1)"),i(0),await new Promise(y=>requestAnimationFrame(()=>setTimeout(
y,150)));const a=getRichPasteEditor();if(!a)throw new Error("PDF\u5316\u3059\u308B\u5185\u5BB9\u304C\u3042\u308A\u307E\u305B\u3093");
const o=inferRichPasteTitle(),r=sanitizeRichPasteHtml(a.innerHTML||""),c=detectRichPasteTheme(r),d=normalizeRichPastePrintHtml(
r);await ensurePdfLibraries();const m=window.jspdf&&window.jspdf.jsPDF?window.jspdf.jsPDF:null;if(!m)
throw new Error("jsPDF \u30E9\u30A4\u30D6\u30E9\u30EA\u304C\u8AAD\u307F\u8FBC\u307E\u308C\u3066\u3044\u307E\u305B\u3093");
const g=window.html2canvas;if(typeof g!="function")throw new Error("html2canvas \u30E9\u30A4\u30D6\u30E9\u30EA\u304C\u8AAD\u307F\u8FBC\u307E\u308C\u3066\u3044\u307E\u305B\u3093");
i(5);const b=document.createElement("div");b.style.position="absolute",b.style.left="-10000px",b.style.
top="0",b.style.width="794px",b.style.background=c.background,b.style.color=c.foreground,b.style.boxSizing=
"border-box",b.style.fontFamily='"Noto Sans JP", "Segoe UI", "Helvetica Neue", Arial, sans-serif',b.
innerHTML=`
                <style>
                        :root {
                            color-scheme: ${c.mode};
                            --rp-background: ${c.background};
                            --rp-foreground: ${c.foreground};
                            --rp-muted: ${c.muted};
                            --rp-border: ${c.border};
                            --rp-surface: ${c.surface};
                            --rp-quote: ${c.quote};
                            --rp-link: ${c.link};
                        }
	                    .pdf-root-wrapper {
	                        background-color: var(--rp-background);
	                        color: var(--rp-foreground);
	                        padding: 40px;
	                        width: 794px;
	                        min-height: 1123px;
	                        box-sizing: border-box;
	                        color-scheme: ${c.mode};
	                        line-height: 1.6;
	                        font-size: 15px;
	                    }
	                    .pdf-root-wrapper * {
	                        box-sizing: border-box;
	                    }
                    .pdf-root-wrapper h1,
                    .pdf-root-wrapper h2,
                    .pdf-root-wrapper h3,
                    .pdf-root-wrapper h4,
                    .pdf-root-wrapper h5,
                    .pdf-root-wrapper h6 {
	                        line-height: 1.25;
	                        margin: 1.1em 0 0.55em 0;
	                    }
	                    .pdf-title {
	                        font-size: 26px;
	                        font-weight: bold;
	                        margin: 0 0 15px 0;
	                        border-bottom: 2px solid var(--rp-border);
	                        padding-bottom: 10px;
	                        line-height: 1.2;
                            color: var(--rp-foreground);
	                    }
	                    .pdf-meta {
	                        font-size: 12px;
	                        color: var(--rp-muted);
	                        margin-bottom: 30px;
	                    }
	                    .pdf-content {
	                        font-size: 15px;
	                        line-height: 1.6;
	                        color: inherit;
	                        overflow-wrap: anywhere;
	                    }
	                    .pdf-content p { margin: 0 0 1em 0; }
	                    .pdf-content img { max-width: 100%; height: auto; }
	                    .pdf-content video,
	                    .pdf-content iframe {
	                        max-width: 100%;
	                    }
	                    .pdf-content table { max-width: 100%; border-collapse: collapse; margin: 20px 0\
; border: 1px solid var(--rp-border); }
	                    .pdf-content th, .pdf-content td { border: 1px solid var(--rp-border); padding:\
 10px; text-align: left; word-break: break-word; vertical-align: top; }
	                    .pdf-content th { background-color: var(--rp-surface); color: var(--rp-foregrou\
nd); font-weight: bold; }
	                    .pdf-content pre {
	                        background-color: var(--rp-surface);
	                        color: var(--rp-foreground);
	                        border: 1px solid var(--rp-border);
	                        padding: 15px;
	                        border-radius: 5px;
	                        white-space: pre-wrap;
	                        word-break: break-word;
	                        font-family: "Noto Sans Mono", monospace;
	                        font-size: 13px;
	                        margin: 1.2em 0;
	                        line-height: 1.4;
	                        display: block;
	                        width: 100%;
	                        overflow-wrap: anywhere;
	                    }
	                    .pdf-content code {
	                        font-family: "Noto Sans Mono", monospace;
	                        background-color: var(--rp-surface);
	                        color: var(--rp-foreground);
	                        padding: 1px 4px;
	                        border-radius: 3px;
	                        font-size: 0.9em;
	                    }
	                    .pdf-content pre code {
	                        display: block;
	                        padding: 0;
	                        margin: 0;
	                        border-radius: 0;
	                        background: transparent;
	                        color: inherit;
	                        font-size: inherit;
	                        line-height: inherit;
	                        white-space: pre-wrap;
	                    }
	                    .pdf-content pre code * {
	                        background: transparent;
	                        color: inherit;
	                    }
	                    .pdf-content blockquote {
	                        border-left: 5px solid #f59e0b;
                            background: var(--rp-quote);
                            color: var(--rp-foreground);
	                        padding: 5px 0 5px 20px;
	                        margin: 1em 0;
	                        font-style: italic;
	                    }
	                    .pdf-content a {
	                        color: var(--rp-link);
	                        text-decoration: underline;
	                    }
	                    .pdf-content ul,
	                    .pdf-content ol {
	                        margin: 0 0 1em 0;
	                        padding-left: 1.5em;
	                    }
	                    .pdf-content li { margin-bottom: 0.4em; }
                </style>
                <div class="pdf-root-wrapper">
                    <div class="pdf-title">${escapeHtml(o)}</div>
                    <div class="pdf-meta">Created at: ${new Date().toLocaleString("ja-JP")}</div>
                    <div class="pdf-content">${d}</div>
                </div>
            `,document.body.appendChild(b),await waitForRichPasteMedia(b,4e3),i(15);try{const y=new m(
{unit:"mm",format:"a4",orientation:"portrait",compress:!0}),w=y.internal.pageSize.getWidth(),x=y.internal.
pageSize.getHeight(),k=794,C=Math.floor(x/w*k),S=b.scrollHeight||b.offsetHeight;let $=0,R=!0;const D=Math.
ceil(S/C);let V=0;for(;$<S;){if(richPasteAbortController&&richPasteAbortController.signal.aborted)throw new DOMException(
"Aborted","AbortError");const O=Math.min(C,S-$),P=(await new Promise((I,G)=>{const Y=setTimeout(()=>G(
new Error("PDF chunk rendering timed out")),12e4);g(b,{scale:1,useCORS:!0,allowTaint:!1,backgroundColor:c.
background,logging:!1,imageTimeout:5e3,x:0,y:$,width:k,height:O,windowWidth:k,scrollX:0,scrollY:0,signal:richPasteAbortController?
richPasteAbortController.signal:void 0,onclone:l(U=>{prepareRichPastePdfClone(U,c);const J=U.querySelector(
".pdf-root-wrapper");J&&(J.style.position="relative",J.style.left="0",J.style.top="0")},"onclone")}).
then(U=>{clearTimeout(Y),I(U)}).catch(U=>{clearTimeout(Y),G(U)})})).toDataURL("image/jpeg",.95),B=y.
getImageProperties(P),H=Math.min(x,B.height*w/B.width);R||y.addPage(),y.addImage(P,"JPEG",0,0,w,H),R=
!1,$+=O,V++;const q=Math.min(100,15+Math.round(V/D*85));i(q),await new Promise(I=>setTimeout(I,100))}
return i(100),{blob:y.output("blob"),fileName:buildRichPastePdfFilename()}}finally{e&&(e.classList.add(
"hidden"),e.style.display="none"),b&&b.parentNode&&document.body.removeChild(b)}},"renderRichPastePd\
fBlob"),createRichPastePdfBlob=l(async()=>await renderRichPastePdfBlob(),"createRichPastePdfBlob"),buildRichPasteServerPayload=l(
()=>{const e=getRichPasteEditor();if(!e)throw new Error("PDF\u5316\u3059\u308B\u5185\u5BB9\u304C\u3042\u308A\u307E\u305B\u3093");
const t=String(e.innerHTML||"").trim(),n=String(e.textContent||"").trim(),i=t||(n?`<p>${escapeHtml(n).
replace(/\n/g,"<br/>")}</p>`:"");return{title:inferRichPasteTitle(),html:i,created_at:new Date().toLocaleString(
"ja-JP"),theme:detectRichPasteTheme(sanitizeRichPasteHtml(i))}},"buildRichPasteServerPayload"),attachRichPastePdfAndSend=l(
async(e,t,n,i)=>{const a=new Set(collectAttachmentItemsForSend().map(g=>g.path)),o=new File([e],t,{type:"\
application/pdf",lastModified:Date.now()}),r=get("prompt-input");if(r&&(r.value=n),await handleFiles(
[o],{openModal:!1}),!collectAttachmentItemsForSend().map(g=>g.path).some(g=>!a.has(g)))throw r&&(r.value=
i),new Error("PDF\u306E\u6DFB\u4ED8\u306B\u5931\u6557\u3057\u307E\u3057\u305F");const m=sendMessage();
clearRichPasteEditor(!0),window.closeRichPasteModal(),showToast("PDF\u3092\u6DFB\u4ED8\u3057\u3066\u9001\u4FE1\u3092\u958B\u59CB\u3057\u307E\u3057\u305F",
"success"),m&&typeof m.catch=="function"&&m.catch(()=>{})},"attachRichPastePdfAndSend"),openRichPasteModal=l(
async()=>{await ensureUserSettingsSnapshot(),showModal("rich-paste-modal"),location.pathname!=="/pas\
te"&&history.pushState({modal:"paste"},"","/paste");const e=getRichPastePrompt();e&&(richPastePromptPreferenceSyncing=
!0,e.value=getRichPasteEffectivePrompt(userSettingsSnapshot),richPastePromptPreferenceSyncing=!1),updateRichPasteStatus(),
setTimeout(()=>focusRichPasteEditor(),80)},"openRichPasteModal");window.closeRichPasteModal=(e=!1)=>{
hasRichPasteContent()&&!confirm("\u8CBC\u308A\u4ED8\u3051\u305F\u5185\u5BB9\u3092\u7834\u68C4\u3057\u3066\u9589\u3058\u307E\u3059\u304B\uFF1F")||
(hideModal("rich-paste-modal",{skipConfirm:!0}),!e&&location.pathname==="/paste"&&history.back())};const sendRichPasteToModel=l(
async(e={})=>{const t=!!(e&&e.serverSide);if(abortController||richPasteAbortController){showToast("\u56DE\
\u7B54\u751F\u6210\u4E2D\u307E\u305F\u306FPDF\u5909\u63DB\u4E2D\u3067\u3059\u3002\u5B8C\u4E86\u307E\u3067\u304A\u5F85\u3061\u3044\u305F\u3060\u304F\u304B\u3001\u505C\u6B62\u3057\u3066\u304F\u3060\u3055\u3044\u3002",
"warning",!0);return}const n=getRichPasteEditor(),i=getRichPastePrompt(),a=get(t?"rich-paste-send-se\
rver-btn":"rich-paste-send-btn"),o=get("rich-paste-cancel-btn");if(!n||!n.innerText||!n.innerText.trim()){
showToast("\u8CBC\u308A\u4ED8\u3051\u308B\u5185\u5BB9\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"warning",!0);return}richPasteAbortController=new AbortController,o&&(o.onclick=()=>{richPasteAbortController&&
(richPasteAbortController.abort(),showToast("PDF\u5909\u63DB\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F",
"info"))});const r=i&&i.value&&i.value.trim()?i.value.trim():RICH_PASTE_DEFAULT_PROMPT,c=get("prompt\
-input")?get("prompt-input").value:"";a&&(a.disabled=!0);try{const d=get("toast-stack");if(d&&d.querySelectorAll(
".toast").forEach(m=>{(m.innerText.includes("PDF\u3092\u751F\u6210\u3057\u3066\u3044\u307E\u3059")||
m.innerText.includes("\u30B5\u30FC\u30D0\u30FC\u5074\u3067PDF\u3092\u751F\u6210\u3057\u3066\u3044\u307E\u3059"))&&
m.remove()}),t?(showToast("\u30B5\u30FC\u30D0\u30FC\u5074\u3067PDF\u3092\u751F\u6210\u3057\u3066\u3044\u307E\u3059...",
"info",!0),setRichPasteProgress(2,"\u30B5\u30FC\u30D0\u30FC\u5074\u3067PDF\u3092\u751F\u6210\u3057\u3066\u3044\u307E\u3059...")):
showToast("PDF\u3092\u751F\u6210\u3057\u3066\u3044\u307E\u3059...","info",!0),t){if(!RICH_PASTE_PDF_SERVER_ROUTE)
throw new Error("\u30B5\u30FC\u30D0\u30FC\u5074PDF\u751F\u6210\u306EURL\u304C\u898B\u3064\u304B\u308A\u307E\u305B\u3093");
const m=buildRichPasteServerPayload();setRichPasteProgress(10,"\u30B5\u30FC\u30D0\u30FC\u3078\u9001\u4FE1\u4E2D...");
const g=await apiFetch(RICH_PASTE_PDF_SERVER_ROUTE,{method:"POST",headers:{"Content-Type":"applicati\
on/json"},body:JSON.stringify(m),signal:richPasteAbortController.signal});if(setRichPasteProgress(60,
"PDF\u3092\u53D7\u4FE1\u4E2D..."),!g.ok){let x="";try{const k=await g.json();x=k&&(k.message||k.error)?
String(k.message||k.error):""}catch{try{x=await g.text()}catch{x=""}}throw x==="missing_html"?new Error(
"\u30B5\u30FC\u30D0\u30FC\u3078\u9001\u308BHTML\u304C\u7A7A\u3067\u3059\u3002\u30AF\u30EA\u30C3\u30D7\u30DC\u30FC\u30C9\u5185\u5BB9\u306E\u53D6\u308A\u8FBC\u307F\u3092\u5148\u306B\u884C\u3063\u3066\u304F\u3060\u3055\u3044"):
new Error(x?`\u30B5\u30FC\u30D0\u30FCPDF\u751F\u6210\u306B\u5931\u6557\u3057\u307E\u3057\u305F: ${x}`:
"\u30B5\u30FC\u30D0\u30FCPDF\u751F\u6210\u306B\u5931\u6557\u3057\u307E\u3057\u305F")}setRichPasteProgress(
75,"PDF\u3092\u6DFB\u4ED8\u4E2D...");const b=await g.blob(),y=g.headers.get("X-Rich-Paste-Filename")||
buildRichPastePdfFilename();!!(get("rich-paste-download-only")&&get("rich-paste-download-only").checked)?
(setRichPasteProgress(90,"\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9\u4E2D..."),downloadBlob(b,y),showToast(
"PDF\u3092\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9\u3057\u307E\u3057\u305F","success"),hideModal("rich-p\
aste-modal",{skipConfirm:!0})):await attachRichPastePdfAndSend(b,y,r,c),setRichPasteProgress(100,"\u5B8C\u4E86"),
setTimeout(()=>hideRichPasteProgress(),400)}else{const m=await createRichPastePdfBlob();!!(get("rich\
-paste-download-only")&&get("rich-paste-download-only").checked)?(downloadBlob(m.blob,m.fileName),showToast(
"PDF\u3092\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9\u3057\u307E\u3057\u305F","success"),hideModal("rich-p\
aste-modal",{skipConfirm:!0})):await attachRichPastePdfAndSend(m.blob,m.fileName,r,c)}}catch(d){if(d.
name==="AbortError"){console.log("PDF generation aborted by user"),t&&(setRichPasteProgress(0,"\u30AD\u30E3\u30F3\u30BB\u30EB\
\u3055\u308C\u307E\u3057\u305F"),setTimeout(()=>hideRichPasteProgress(),800));return}get("prompt-inp\
ut")&&(get("prompt-input").value=c);const m=d&&d.message?d.message:"PDF\u5316\u3057\u3066\u9001\u4FE1\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F";
showToast(m,"error",!0),t&&(setRichPasteProgress(0,"\u5931\u6557\u3057\u307E\u3057\u305F"),setTimeout(
()=>hideRichPasteProgress(),1200))}finally{a&&(a.disabled=!1),richPasteAbortController=null}},"sendR\
ichPasteToModel");let csrfToken=document.querySelector('meta[name="csrf-token"]').content,csrfRefreshPromise=null;
const refreshCsrfToken=l(async()=>csrfRefreshPromise||(csrfRefreshPromise=(async()=>{const e=await fetch(
"/api/csrf_token",{method:"GET",credentials:"include",cache:"no-store",headers:{Accept:"application/\
json"}});if(!e.ok)return!1;const t=await e.json().catch(()=>({})),n=t&&typeof t.csrf_token=="string"?
t.csrf_token:"";if(!n)return!1;csrfToken=n;const i=document.querySelector('meta[name="csrf-token"]');
return i&&i.setAttribute("content",n),!0})().catch(()=>!1).finally(()=>{csrfRefreshPromise=null}),csrfRefreshPromise),
"refreshCsrfToken"),apiFetch=l(async(e,t={})=>{const n=(t.method||"GET").toUpperCase(),i=Object.assign(
{},t.headers||{}),a=!["GET","HEAD","OPTIONS"].includes(n);a&&(i["X-CSRF-Token"]=csrfToken);const o=t.
credentials||"include";let r=await fetch(e,Object.assign({},t,{headers:i,credentials:o}));if(a&&(r.status===
403||r.status===404)){let c=null;try{c=await r.clone().json()}catch{}const d=c&&c.error;if(d==="acco\
unt_locked")return!isAdminUser&&!document.getElementById("bot-lock-overlay")&&showBotLockOverlay(c.message||
"\u30A2\u30AB\u30A6\u30F3\u30C8\u304C\u4E00\u6642\u7684\u306B\u30ED\u30C3\u30AF\u3055\u308C\u3066\u3044\u307E\u3059\u3002",
c.remaining_seconds),r;if(d==="banned"||d==="turnstile_failed"||d==="rate_limit")return r;if(d==="tu\
rnstile_required"&&isBotDetectionActive())return botDetectionVerified=!1,await Promise.race([runBotDetectionGate(),
new Promise(b=>setTimeout(()=>b(!1),3e4))])&&(i["X-CSRF-Token"]=csrfToken,r=await fetch(e,Object.assign(
{},t,{headers:i,credentials:o}))),r;await refreshCsrfToken()&&(i["X-CSRF-Token"]=csrfToken,r=await fetch(
e,Object.assign({},t,{headers:i,credentials:o})))}return r},"apiFetch"),manualSpinnerRequestOptions=l(
e=>window.ProgressSpinner?window.ProgressSpinner.manualRequestOptions(e):e,"manualSpinnerRequestOpti\
ons");window.updateGoogleLinkUI=e=>{const t=get("google-link-text"),n=get("google-email-text"),i=get(
"google-action-area"),a=get("google-link-icon");!t||!i||(e.google_id?(t.innerText="\u9023\u643A\u6E08\u307F",
t.classList.replace("text-gray-200","text-green-400"),n.innerText=e.google_email||"\u9023\u643A\u4E2D\u306E Google \u30A2\u30AB\u30A6\u30F3\u30C8",
a.classList.replace("bg-gray-800","bg-green-900/30"),a.classList.add("text-green-400"),i.innerHTML='\
<button onclick="unlinkGoogleAccount()" class="px-4 py-2 bg-red-900/20 hover:bg-red-900/40 text-red-\
400 border border-red-800 rounded text-xs font-bold transition btn-hover">\u9023\u643A\u3092\u89E3\u9664</button>'):
(t.innerText="\u672A\u9023\u643A",t.classList.replace("text-green-400","text-gray-200"),n.innerText=
"Google \u30A2\u30AB\u30A6\u30F3\u30C8\u3067\u30ED\u30B0\u30A4\u30F3\u3067\u304D\u308B\u3088\u3046\u306B\u306A\u308A\u307E\u3059\u3002",
a.classList.replace("bg-green-900/30","bg-gray-800"),a.classList.remove("text-green-400"),i.innerHTML=
'<a href="/login/google" class="inline-block px-4 py-2 bg-blue-600 hover:bg-blue-500 text-white roun\
ded text-xs font-bold transition btn-hover">Google \u3068\u9023\u643A\u3059\u308B</a>'))},window.unlinkGoogleAccount=
async()=>{if(confirm(`Google \u9023\u643A\u3092\u89E3\u9664\u3057\u307E\u3059\u304B\uFF1F
\u89E3\u9664\u5F8C\u306F Google \u30ED\u30B0\u30A4\u30F3\u304C\u5229\u7528\u3067\u304D\u306A\u304F\u306A\u308A\u307E\u3059\uFF08\u30D1\u30B9\u30EF\u30FC\u30C9\u304C\u8A2D\u5B9A\u3055\u308C\u3066\u3044\u306A\u3044\u5834\u5408\u306F\u30ED\u30B0\u30A4\u30F3\u3067\u304D\u306A\u304F\u306A\u308B\u53EF\u80FD\u6027\u304C\u3042\u308A\u307E\u3059\uFF09\u3002`))
try{const e=await apiFetch(CHAT_CONFIG.urls.unlinkGoogleAccount,{method:"POST"});if(e.ok)showToast("\
Google \u9023\u643A\u3092\u89E3\u9664\u3057\u307E\u3057\u305F"),apiFetch(CHAT_CONFIG.urls.handleSettingsQuery).
then(t=>t.json()).then(t=>updateGoogleLinkUI(t));else{const t=await e.json();showToast(t.error||"\u89E3\u9664\u306B\
\u5931\u6557\u3057\u307E\u3057\u305F","error",!0)}}catch{showToast("\u30CD\u30C3\u30C8\u30EF\u30FC\u30AF\u30A8\u30E9\u30FC\u304C\u767A\u751F\u3057\u307E\u3057\u305F",
"error",!0)}},window.updateMinashinLinkUI=e=>{const t=get("minashin-link-text"),n=get("minashin-emai\
l-text"),i=get("minashin-action-area"),a=get("minashin-link-icon");!t||!i||(e.minashin_sub?(t.innerText=
"\u9023\u643A\u6E08\u307F",t.classList.replace("text-gray-200","text-green-400"),n.innerText=e.minashin_email||
"\u9023\u643A\u4E2D\u306E Minashin \u30A2\u30AB\u30A6\u30F3\u30C8",a.classList.replace("bg-gray-800",
"bg-green-900/30"),i.innerHTML='<button onclick="unlinkMinashinAccount()" class="px-4 py-2 bg-red-90\
0/20 hover:bg-red-900/40 text-red-400 border border-red-800 rounded text-xs font-bold transition btn\
-hover">\u9023\u643A\u3092\u89E3\u9664</button>'):(t.innerText="\u672A\u9023\u643A",t.classList.replace(
"text-green-400","text-gray-200"),n.innerText="Minashin \u30A2\u30AB\u30A6\u30F3\u30C8\u3067\u30ED\u30B0\u30A4\u30F3\u3067\u304D\u308B\u3088\u3046\u306B\u306A\u308A\u307E\u3059\u3002",
a.classList.replace("bg-green-900/30","bg-gray-800"),i.innerHTML='<a href="/login/minashin" class="i\
nline-block px-4 py-2 bg-blue-600 hover:bg-blue-500 text-white rounded text-xs font-bold transition \
btn-hover">Minashin \u3068\u9023\u643A\u3059\u308B</a>'))},window.unlinkMinashinAccount=async()=>{if(confirm(
`Minashin \u9023\u643A\u3092\u89E3\u9664\u3057\u307E\u3059\u304B\uFF1F
\u89E3\u9664\u5F8C\u306F Minashin \u30ED\u30B0\u30A4\u30F3\u304C\u5229\u7528\u3067\u304D\u306A\u304F\u306A\u308A\u307E\u3059\uFF08\u30D1\u30B9\u30EF\u30FC\u30C9\u304C\u8A2D\u5B9A\u3055\u308C\u3066\u3044\u306A\u3044\u5834\u5408\u306F\u30ED\u30B0\u30A4\u30F3\u3067\u304D\u306A\u304F\u306A\u308B\u53EF\u80FD\u6027\u304C\u3042\u308A\u307E\u3059\uFF09\u3002`))
try{const e=await apiFetch(CHAT_CONFIG.urls.unlinkMinashinAccount,{method:"POST"});if(e.ok)showToast(
"Minashin \u9023\u643A\u3092\u89E3\u9664\u3057\u307E\u3057\u305F"),apiFetch(CHAT_CONFIG.urls.handleSettingsQuery).
then(t=>t.json()).then(t=>updateMinashinLinkUI(t));else{const t=await e.json();showToast(t.error||"\u89E3\
\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",!0)}}catch{showToast("\u30CD\u30C3\u30C8\u30EF\u30FC\u30AF\u30A8\u30E9\u30FC\u304C\u767A\u751F\u3057\u307E\u3057\u305F",
"error",!0)}};let lastClientDebugEnabled=null;const isClientDebugLogEnabled=l(()=>{const e=get("set-\
client-debug-log");return!!(e&&e.checked)},"isClientDebugLogEnabled"),sendClientDebugLog=l((e,t)=>{if(!isClientDebugLogEnabled())
return;apiFetch("/api/debug/client_log",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.
stringify({ev:"server.client_log"})}).catch(()=>{})},"sendClientDebugLog"),syncClientDebugLogToggle=l(
(e,t)=>{const n=get("set-client-debug-log");n&&(n.checked=!!e);const i=!!e;i&&lastClientDebugEnabled!==
!0&&sendClientDebugLog("info",`Client debug logging enabled (${t}).`),lastClientDebugEnabled=i},"syn\
cClientDebugLogToggle"),nowPerfMs=l(()=>window.performance&&typeof window.performance.now=="function"?
window.performance.now():Date.now(),"nowPerfMs"),reportFirstTokenLatency=l(e=>{if(enableLatencyMetrics)
try{if(!e||typeof e!="object")return;const t=Number(e.latency_seconds);if(!Number.isFinite(t)||t<0||
t>600)return;const n=Number(e.latency_ms),i={latency_seconds:Number(t.toFixed(6)),latency_ms:Number.
isFinite(n)?Math.max(0,Math.round(n)):Math.round(t*1e3),thread_id:e.thread_id?String(e.thread_id):null,
job_id:e.job_id?String(e.job_id):null,model:e.model?String(e.model):null,first_event_type:e.first_event_type?
String(e.first_event_type):"content",client_sent_at_ms:Number.isFinite(Number(e.client_sent_at_ms))?
Math.round(Number(e.client_sent_at_ms)):Date.now(),is_total:!!e.is_total,client_done_at_ms:Number.isFinite(
Number(e.client_done_at_ms))?Math.round(Number(e.client_done_at_ms)):null};apiFetch("/api/metrics/fi\
rst_token",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(i)}).catch(
()=>{})}catch{}},"reportFirstTokenLatency");let currentThreadId=CHAT_CONFIG.initialThreadId;currentThreadId!=
null&&(currentThreadId=String(currentThreadId));const UPLOAD_CONCURRENCY=Math.max(1,Number(CHAT_CONFIG.
uploadConcurrency)||3),TEMP_CHAT_TIMEOUT_MIN_SECONDS=10,TEMP_CHAT_TIMEOUT_MAX_SECONDS=3600,TEMP_CHAT_DEFAULT_TIMEOUT_SECONDS=90,
TEMP_CHAT_HEARTBEAT_MIN_MS=4e3,TEMP_CHAT_HEARTBEAT_MAX_MS=15e3;let activeSkill=null,editingSkillUuid=null,
currentImageUrls=[],currentMaskImage=null,abortController=null,richPasteAbortController=null,userAutoScroll=!0,
searchTimeout,promptHistory=[],historyIndex=-1,tempPrompt="";const markerAppliedUploads=new Set,attachmentSourceByPath=new Map,
attachmentNameByPath=new Map,BROWSER_FAST_IGNORE_WARNING_STORAGE="browser_fast_mode_ignore_warning",
BROWSER_FAST_MAX_IMAGES=4,BROWSER_FAST_MAX_BYTES=12*1024*1024,browserFastLocalFiles=new Map,waifu2xLocalFiles=new Map;
let browserFastModeEnabled=!1,browserFastApiKey="",browserFastApiKeyModel="",browserFastBootstrap=null,
browserFastPreviousOptions=null,cameraCaptureStream=null,cameraCaptureFacingMode="environment",cameraCaptureBusy=!1,
cameraCaptureSequence=0;const cameraCapturePendingFiles=[],cameraCapturePendingPreviewUrls=[];let modalThreadId=null;
const MARKER_HINT_TEXT="\u7DE8\u96C6\u6E08\u307F\u306E\u753B\u50CF\u3092\u898B\u3066\u304F\u3060\u3055\u3044\u3002",
MARKER_OPACITY_MIN_PCT=.1,MARKER_OPACITY_MAX_PCT=100,MARKER_OPACITY_MIN_ALPHA=MARKER_OPACITY_MIN_PCT/
100,markerState={row:null,filename:"",maskMode:!1,hasStroke:!1,naturalWidth:0,naturalHeight:0,colorHex:"\
#facc15",opacity:.6,history:[],mode:"draw",cropRect:null,mosaicRects:[],mosaicPreviewRect:null,baseCanvas:null,
baseImageData:null},markerView={scale:1,offsetX:0,offsetY:0,minScale:1,maxScale:4},threadSkillMap={};
let pendingSkillForNewThread=null,loadedSkills=[],currentJobId=null,currentThreadPending=null,currentVisionModel=null,
activeStreamingBubbleId=null,manualStopContext=null,manualStopSeq=0,isStopMode=!1;const suppressedPendingJobIds=new Set,
pendingStreamReconnectJobs=new Set;let editingMessageId=null,modelChosenManually=!1;const messageStore={},
lib={modal:get("lib-modal"),grid:get("lib-grid"),files:[],selected:new Set,attachMode:!1,searchQuery:"",
favoritesOnly:!1,totalCount:0,hasMore:!1,loading:!1,nextOffset:0},LIBRARY_PAGE_SIZE=40,LIB_SORT_KEY="\
lib_sort_order",LIB_FAVORITES_ONLY_KEY="lib_favorites_only";let threadPage=1,threadLoading=!1,hasMoreThreads=!0,
threadObserver=null,currentQuote="",currentQuoteMessageId=null,currentThreadTitle=null,temporaryChatEnabled=!1,
temporaryChatTimeoutSeconds=TEMP_CHAT_DEFAULT_TIMEOUT_SECONDS,tempChatExpiresAtMs=null,tempChatHeartbeatTimer=null,
tempChatHeartbeatIntervalMs=0,tempChatHeartbeatInFlight=!1,tempChatHeaderTicker=null,enterToSend=CHAT_CONFIG.
enterToSend,autoSearchOnLinks=CHAT_CONFIG.autoSearchOnLinks,useSwCache=CHAT_CONFIG.useSwCache,compactPromptMode=CHAT_CONFIG.
compactPromptMode,minimalPromptMode=!!CHAT_CONFIG.minimalPromptMode,voiceStudioUiEnabled=!0;const CANVAS_MODE_STORAGE_KEY="\
canvas_mode_enabled_v1",CODING_MODE_STORAGE_KEY="coding_mode_enabled_v1";let canvasModeEnabled=!1,codingModeEnabled=!1,
codingModeEffective=!1,codingTargetSelection=null;const canvasPreviewState={blocks:[],rawText:"",renderText:"",
selectedIndex:-1,selectedKey:"",selectionMode:"auto",mobileView:"preview",sourceScrollTop:0,sourceScrollLeft:0,
frameScrollX:0,frameScrollY:0,frameRenderToken:0,panelAnimationToken:0,panelHideTimer:null,viewAnimationToken:0,
viewAnimationTimer:null,lastCanvasData:null};try{canvasModeEnabled=localStorage.getItem(CANVAS_MODE_STORAGE_KEY)===
"true"}catch{canvasModeEnabled=!1}try{codingModeEnabled=localStorage.getItem(CODING_MODE_STORAGE_KEY)===
"true"}catch{codingModeEnabled=!1}let enableLatencyMetrics=CHAT_CONFIG.enableLatencyMetrics,promptControlsExpanded=!1;
const appVersion=CHAT_CONFIG.appVersion,botConfig=CHAT_CONFIG.botConfig,isAdminUser=botConfig&&botConfig.
isAdmin,currentUsername=CHAT_CONFIG.currentUsername;let turnstileWidgetId=null,turnstileToken=null,turnstilePending=!1,
botDetectionVerified=!1,botDetectionGatePromise=null,botDetectionOverlayShown=!1,botDetectionDialogWidgetId=null,
sendButtonSpamTimestamps=[],chatDefaultsLoaded=!1,modelApiKeyMap={};const THREAD_INITIAL_MESSAGE_LIMIT=50,
THREAD_OLDER_PAGE_SIZE=50,LOW_BANDWIDTH_INITIAL_MESSAGE_LIMIT=40,LOW_BANDWIDTH_OLDER_PAGE_SIZE=60,LOW_BANDWIDTH_MODE_STORAGE_KEY="\
low_bandwidth_mode_pref_v1",LOW_BANDWIDTH_DECORATION_VISIBILITY_THRESHOLD=.02,MATHJAX_SRC="https://c\
dn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js",HLJS_JS_SRC="https://cdnjs.cloudflare.com/ajax/libs/\
highlight.js/11.9.0/highlight.min.js",HLJS_CSS_SRC="https://cdnjs.cloudflare.com/ajax/libs/highlight\
.js/11.9.0/styles/atom-one-dark.min.css";let mathJaxLoadPromise=null,incrementalMathTypesetChain=Promise.
resolve(),highlightLoadPromise=null,lowBandwidthModePreference="auto",lowBandwidthModeAuto=!1,lowBandwidthMode=!1,
lowBandwidthModeReason="",lowBandwidthConnectionListenerAttached=!1,deferredDecorationObserver=null;
const deferredDecorationTextMap=new WeakMap;let threadHasOlderMessages=!1,oldestLoadedMessageId=null,
loadingOlderMessages=!1,threadLoadSequence=0,allMessages=[],currentLeafId=null,currentParentId=null;
function loadScriptOnce(e,t){const n=t?document.getElementById(t):null;return n?n.dataset.loaded==="\
1"?Promise.resolve(n):new Promise((i,a)=>{n.addEventListener("load",()=>i(n),{once:!0}),n.addEventListener(
"error",a,{once:!0})}):new Promise((i,a)=>{const o=document.createElement("script");t&&(o.id=t),o.src=
e,o.async=!0,o.onload=()=>{o.dataset.loaded="1",i(o)},o.onerror=a,document.head.appendChild(o)})}l(loadScriptOnce,
"loadScriptOnce");function loadStylesheetOnce(e,t){const n=t?document.getElementById(t):null;if(n)return Promise.
resolve(n);const i=Array.from(document.querySelectorAll('link[rel="stylesheet"]')).find(a=>a.href===
e);return i?Promise.resolve(i):new Promise((a,o)=>{const r=document.createElement("link");t&&(r.id=t),
r.rel="stylesheet",r.href=e,r.onload=()=>a(r),r.onerror=o,document.head.appendChild(r)})}l(loadStylesheetOnce,
"loadStylesheetOnce");async function ensureMathJaxLoaded(){return window.MathJax&&typeof window.MathJax.
typesetPromise=="function"?window.MathJax:(mathJaxLoadPromise||(window.MathJax=window.MathJax||{tex:{
inlineMath:[["\\(","\\)"],["$","$"]],displayMath:[["$$","$$"],["\\[","\\]"]],processEscapes:!0},options:{
ignoreHtmlClass:"tex2jax_ignore|mathjax_ignore",processHtmlClass:"tex2jax_process|mathjax_process"},
startup:{typeset:!1}},mathJaxLoadPromise=loadScriptOnce(MATHJAX_SRC,"MathJax-script").catch(e=>{throw mathJaxLoadPromise=
null,e})),await mathJaxLoadPromise,window.MathJax||null)}l(ensureMathJaxLoaded,"ensureMathJaxLoaded");
async function ensureHighlightLoaded(){return window.hljs?window.hljs:(highlightLoadPromise||(highlightLoadPromise=
Promise.all([loadStylesheetOnce(HLJS_CSS_SRC,"hljs-theme-chat"),loadScriptOnce(HLJS_JS_SRC,"hljs-scr\
ipt")]).then(()=>window.hljs||null).catch(e=>{throw highlightLoadPromise=null,e})),await highlightLoadPromise)}
l(ensureHighlightLoaded,"ensureHighlightLoaded");function maybeNeedsMathJax(e){const t=String(e||"");
return t.includes("$$")||t.includes("\\(")||t.includes("\\\uFF08")||t.includes("\\[")||t.includes("\\\
begin{")?!0:/(?<!\$)\$(?!\$)(?=[\s\S]*?[A-Za-z\\^_{}])(?:[^$\n\\]|\\.)+?\$(?!\$)/.test(t)}l(maybeNeedsMathJax,
"maybeNeedsMathJax");function protectMathSegments(e){const t=String(e||""),n=[],i=l(m=>{const g=`@@M\
ATHJAX_BLOCK_${n.length}@@`;return n.push(m),g},"stash"),a=[],o=/(^|\n)([ \t]*)(`{3,}|~{3,})[^\n]*\n[\s\S]*?(?:\n\2\3[ \t]*(?:\n|$)|$)/g;
let r=0,c;for(;(c=o.exec(t))!==null;){const m=c.index;m>r&&a.push({type:"text",value:t.slice(r,m)}),
a.push({type:"code",value:c[0]}),r=m+c[0].length}return r<t.length&&a.push({type:"text",value:t.slice(
r)}),a.length||a.push({type:"text",value:t}),{text:a.map(m=>{if(m.type==="code")return m.value;let g=m.
value;return g=g.replace(/\$\$([\s\S]+?)\$\$/g,i),g=g.replace(/\\[(（]([\s\S]+?)\\[)）]/g,(b,y)=>i(
`\\(${y}\\)`)),g=g.replace(/\\\[([\s\S]+?)\\\]/g,i),g=g.replace(/\\begin\{([a-zA-Z*]+)\}([\s\S]+?)\\end\{\1\}/g,
i),g=g.replace(/(?<!\$)\$(?!\$)([^\s$](?:(?:[^$\n\\]|\\.)*?[^\s$])?)\$(?!\$)/g,i),g}).join(""),blocks:n}}
l(protectMathSegments,"protectMathSegments");function getStreamMathSegmentKey(e,t){const n=String(t||
"");let i=2166136261;for(let a=0;a<n.length;a++)i^=n.charCodeAt(a),i=Math.imul(i,16777619);return`${e}\
-${n.length}-${(i>>>0).toString(16)}`}l(getStreamMathSegmentKey,"getStreamMathSegmentKey");function restoreMathSegments(e,t,n={}){
return!t||!t.length?String(e||""):String(e||"").replace(/@@MATHJAX_BLOCK_(\d+)@@/g,(i,a)=>{const o=t[Number(
a)];if(o==null)return"";const r=String(o).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&\
gt;");return n.streamMathSegments?`<span class="stream-math-segment mathjax_process" data-stream-mat\
h-key="${getStreamMathSegmentKey(Number(a),o)}">${r}</span>`:r})}l(restoreMathSegments,"restoreMathS\
egments");function maybeNeedsHighlight(e,t=null){return String(e||"").includes("```")?!0:!t||typeof t.
querySelector!="function"?!1:!!t.querySelector("pre code")}l(maybeNeedsHighlight,"maybeNeedsHighligh\
t");function queueMathTypeset(e,t="",n={}){if(!(lowBandwidthMode&&!n.force)&&!(!e||!maybeNeedsMathJax(
t)))return ensureMathJaxLoaded().then(()=>{if(!(!window.MathJax||typeof window.MathJax.typesetPromise!=
"function")){try{typeof window.MathJax.typesetClear=="function"&&window.MathJax.typesetClear([e])}catch{}
return window.MathJax.typesetPromise([e]).catch(()=>{console.warn("Math typesetting failed")})}}).catch(
()=>{console.warn("Math renderer loading failed")})}l(queueMathTypeset,"queueMathTypeset");function queueIncrementalMathTypeset(e){
const t=Array.from(e||[]).filter(n=>n&&n.isConnected&&!n.getAttribute("data-stream-math-state"));!t.
length||lowBandwidthMode||(t.forEach(n=>n.setAttribute("data-stream-math-state","queued")),incrementalMathTypesetChain=
incrementalMathTypesetChain.catch(()=>{}).then(async()=>{await ensureMathJaxLoaded();const n=t.filter(
i=>i.isConnected&&i.getAttribute("data-stream-math-state")==="queued");if(!(!n.length||!window.MathJax||
typeof window.MathJax.typesetPromise!="function")){n.forEach(i=>i.setAttribute("data-stream-math-sta\
te","rendering"));try{await window.MathJax.typesetPromise(n),n.forEach(i=>{i.isConnected&&i.setAttribute(
"data-stream-math-state","rendered")})}catch{n.forEach(a=>a.removeAttribute("data-stream-math-state"))}}}).
catch(()=>{t.forEach(n=>n.removeAttribute("data-stream-math-state"))}))}l(queueIncrementalMathTypeset,
"queueIncrementalMathTypeset");function queueHighlight(e,t="",n={}){lowBandwidthMode&&!n.force||!e||
!maybeNeedsHighlight(t,e)||activeStreamingBubbleId&&e.closest(`#${activeStreamingBubbleId}`)||ensureHighlightLoaded().
then(()=>{window.hljs&&e.querySelectorAll("pre code").forEach(i=>{if(!(i.getAttribute("data-highligh\
ted")==="true"&&!n.force))try{window.hljs.highlightElement(i)}catch{}})}).catch(()=>{})}l(queueHighlight,
"queueHighlight");function getNetworkConnectionInfo(){return navigator.connection||navigator.mozConnection||
navigator.webkitConnection||null}l(getNetworkConnectionInfo,"getNetworkConnectionInfo");function detectLowBandwidthModeAuto(){
const e=getNetworkConnectionInfo();if(!e)return{enabled:!1,reason:""};const t=!!e.saveData,n=String(
e.effectiveType||"").toLowerCase(),i=Number(e.downlink||0),a=n==="slow-2g"||n==="2g"||n==="3g",o=Number.
isFinite(i)&&i>0&&i<1.3,r=t||a||o,c=[];return t&&c.push("\u30C7\u30FC\u30BF\u7BC0\u7D04"),n&&c.push(
`\u56DE\u7DDA:${n}`),o&&c.push(`\u4E0B\u308A:${i}Mbps`),{enabled:r,reason:c.join(" / ")}}l(detectLowBandwidthModeAuto,
"detectLowBandwidthModeAuto");function normalizeLowBandwidthModePreference(e){const t=String(e||"").
trim().toLowerCase();return t==="on"||t==="off"||t==="auto"?t:"auto"}l(normalizeLowBandwidthModePreference,
"normalizeLowBandwidthModePreference");function readLowBandwidthModePreference(){try{return normalizeLowBandwidthModePreference(
localStorage.getItem(LOW_BANDWIDTH_MODE_STORAGE_KEY)||"auto")}catch{return"auto"}}l(readLowBandwidthModePreference,
"readLowBandwidthModePreference");function persistLowBandwidthModePreference(e){const t=normalizeLowBandwidthModePreference(
e);lowBandwidthModePreference=t;try{t==="auto"?localStorage.removeItem(LOW_BANDWIDTH_MODE_STORAGE_KEY):
localStorage.setItem(LOW_BANDWIDTH_MODE_STORAGE_KEY,t)}catch{}}l(persistLowBandwidthModePreference,"\
persistLowBandwidthModePreference");function getEffectiveThreadInitialMessageLimit(){return lowBandwidthMode?
LOW_BANDWIDTH_INITIAL_MESSAGE_LIMIT:THREAD_INITIAL_MESSAGE_LIMIT}l(getEffectiveThreadInitialMessageLimit,
"getEffectiveThreadInitialMessageLimit");function getEffectiveThreadOlderPageSize(){return lowBandwidthMode?
LOW_BANDWIDTH_OLDER_PAGE_SIZE:THREAD_OLDER_PAGE_SIZE}l(getEffectiveThreadOlderPageSize,"getEffective\
ThreadOlderPageSize");function mergeBtnClasses(e,t=[],n=[]){e&&(n.forEach(i=>e.classList.remove(i)),
t.forEach(i=>e.classList.add(i)))}l(mergeBtnClasses,"mergeBtnClasses");function updateLowBandwidthModeUi(){
const e=get("low-bandwidth-toggle-btn"),t=get("low-bandwidth-status-pill"),n=lowBandwidthModePreference===
"auto"?"\u81EA\u52D5":lowBandwidthModePreference==="on"?"\u56FA\u5B9AON":"\u56FA\u5B9AOFF",i=lowBandwidthMode?
"ON":"OFF",a=lowBandwidthModeReason?` (${lowBandwidthModeReason})`:"";if(e&&(e.setAttribute("title",
`\u4F4E\u901F\u56DE\u7DDA\u30E2\u30FC\u30C9 ${i} / ${n}${a}`),e.setAttribute("aria-pressed",lowBandwidthMode?
"true":"false"),lowBandwidthMode?mergeBtnClasses(e,["text-amber-200","bg-amber-900/30","border","bor\
der-amber-600/40"],["text-gray-400"]):mergeBtnClasses(e,["text-gray-400"],["text-amber-200","bg-ambe\
r-900/30","border","border-amber-600/40"])),t)if(lowBandwidthMode){t.classList.remove("hidden");const o=lowBandwidthModePreference===
"auto"?" (\u81EA\u52D5)":" (\u624B\u52D5)";t.innerHTML=`<i class="fas fa-wifi mr-1"></i>\u4F4E\u901F\u56DE\u7DDA\u30E2\u30FC\u30C9${o}${lowBandwidthModeReason?
`: ${escapeHtml(lowBandwidthModeReason)}`:""}`}else t.classList.add("hidden"),t.innerHTML='<i class=\
"fas fa-wifi mr-1"></i>\u4F4E\u901F\u56DE\u7DDA\u30E2\u30FC\u30C9'}l(updateLowBandwidthModeUi,"updat\
eLowBandwidthModeUi");function refreshDecorationsForVisibleChat(){const e=get("chat-container");e&&(queueHighlight(
e,e.textContent||"",{force:!0}),queueMathTypeset(e,e.textContent||"",{force:!0}))}l(refreshDecorationsForVisibleChat,
"refreshDecorationsForVisibleChat");function applyLowBandwidthModeState(e,t={}){const n=lowBandwidthMode;
if(lowBandwidthMode=!!e,updateLowBandwidthModeUi(),n&&!lowBandwidthMode&&refreshDecorationsForVisibleChat(),
t.notify){const i=lowBandwidthModePreference==="auto"?"\u81EA\u52D5":"\u624B\u52D5",a=lowBandwidthModeReason?
` (${lowBandwidthModeReason})`:"";showToast(`\u4F4E\u901F\u56DE\u7DDA\u30E2\u30FC\u30C9\u3092${lowBandwidthMode?
"ON":"OFF"}\u306B\u3057\u307E\u3057\u305F [${i}]${a}`,"info",!1)}}l(applyLowBandwidthModeState,"appl\
yLowBandwidthModeState");function recomputeLowBandwidthMode(e={}){const t=detectLowBandwidthModeAuto();
lowBandwidthModeAuto=!!t.enabled,lowBandwidthModeReason=t.reason||"",applyLowBandwidthModeState(lowBandwidthModePreference===
"on"?!0:lowBandwidthModePreference==="off"?!1:lowBandwidthModeAuto,e)}l(recomputeLowBandwidthMode,"r\
ecomputeLowBandwidthMode");function cycleLowBandwidthModePreference(){const e=normalizeLowBandwidthModePreference(
lowBandwidthModePreference);persistLowBandwidthModePreference(e==="auto"?"on":e==="on"?"off":"auto"),
recomputeLowBandwidthMode({notify:!0})}l(cycleLowBandwidthModePreference,"cycleLowBandwidthModePrefe\
rence");function ensureDeferredDecorationObserver(){if(deferredDecorationObserver||typeof IntersectionObserver==
"undefined")return deferredDecorationObserver;const e=get("chat-container")||null;return deferredDecorationObserver=
new IntersectionObserver(t=>{t.forEach(n=>{!n.isIntersecting||!n.target||runDeferredDecorations(n.target)})},
{root:e,threshold:LOW_BANDWIDTH_DECORATION_VISIBILITY_THRESHOLD}),deferredDecorationObserver}l(ensureDeferredDecorationObserver,
"ensureDeferredDecorationObserver");function runDeferredDecorations(e){if(!e)return;if(deferredDecorationObserver)
try{deferredDecorationObserver.unobserve(e)}catch{}const t=deferredDecorationTextMap.get(e)||"";queueHighlight(
e,t,{force:!0}),queueMathTypeset(e,t,{force:!0})}l(runDeferredDecorations,"runDeferredDecorations");
function queueMessageDecorations(e,t=""){if(!e)return;if(!lowBandwidthMode){queueHighlight(e,t),queueMathTypeset(
e,t);return}if(!maybeNeedsHighlight(t,e)&&!maybeNeedsMathJax(t))return;deferredDecorationTextMap.set(
e,String(t||""));const n=get("chat-container");if(n&&e===n){window.setTimeout(()=>runDeferredDecorations(
e),250);return}if(!e.isConnected)return;const i=ensureDeferredDecorationObserver();if(i){i.observe(e);
return}window.setTimeout(()=>runDeferredDecorations(e),250)}l(queueMessageDecorations,"queueMessageD\
ecorations");function initLowBandwidthMode(){lowBandwidthModePreference=readLowBandwidthModePreference(),
recomputeLowBandwidthMode({notify:!1});const e=get("low-bandwidth-toggle-btn");e&&!e.__lowBandwidthBound&&
(e.__lowBandwidthBound=!0,e.addEventListener("click",n=>{n&&n.preventDefault(),cycleLowBandwidthModePreference()}));
const t=getNetworkConnectionInfo();t&&typeof t.addEventListener=="function"&&!lowBandwidthConnectionListenerAttached&&
(lowBandwidthConnectionListenerAttached=!0,t.addEventListener("change",()=>{if(lowBandwidthModePreference===
"auto")recomputeLowBandwidthMode({notify:!0});else{const n=detectLowBandwidthModeAuto();lowBandwidthModeAuto=
!!n.enabled,lowBandwidthModeReason=n.reason||"",updateLowBandwidthModeUi()}}))}l(initLowBandwidthMode,
"initLowBandwidthMode");function escapeHtml(e){return e==null?"":String(e).replace(/&/g,"&amp;").replace(
/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;").replace(/'/g,"&#039;")}l(escapeHtml,"escape\
Html");const BLOCKED_SCRIPT_HOSTS=["polyfill.io","cdn.polyfill.io"];function isBlockedScriptSrc(e){if(!e)
return!1;const t=String(e).trim();if(!t)return!1;let n=t;t.startsWith("//")?n="https:"+t:!/^https?:\/\//i.
test(t)&&!t.startsWith("data:")&&!t.startsWith("blob:")&&(n="https://"+t);try{const a=(new URL(n,"ht\
tps://example.com").hostname||"").toLowerCase();return BLOCKED_SCRIPT_HOSTS.some(o=>a===o||a.endsWith(
"."+o))}catch{return/polyfill\.io/i.test(t)}}l(isBlockedScriptSrc,"isBlockedScriptSrc");function isPasswordPromptingScript(e){
if(!e)return!1;const t=String(e),n=t.toLowerCase();return!!(/prompt\s*\(\s*(['"`]).{0,40}(pass|pwd|password|secret|credential|認証|パスワード|login|pin|暗証)/i.
test(t)||/confirm\s*\(\s*(['"`]).{0,40}(pass|password|削除|重要|delete all|全削除)/i.test(t)||
/(type\s*=\s*['"]?password|name\s*=\s*['"]?password|password.*input|input.*password|getPassword|promptForPass)/i.
test(n)||/prompt\s*\(/.test(t)&&/(fetch\(|XMLHttpRequest|\.send\(|navigator\.sendBeacon|location\s*\.\s*(href|replace)|document\.cookie\s*=)/i.
test(t))}l(isPasswordPromptingScript,"isPasswordPromptingScript");function detectBlockedScriptsInCode(e){
if(!e)return!1;const t=String(e),n=/<script\b[^>]*\bsrc\s*=\s*["']?([^"'\s>]+)/gi;let i;for(;(i=n.exec(
t))!==null;)if(isBlockedScriptSrc(i[1]))return!0;const a=/<script\b(?![^>]*\bsrc\s*=)[^>]*>([\s\S]*?)<\/script>/gi;
for(;(i=a.exec(t))!==null;)if(isPasswordPromptingScript(i[1]))return!0;return!!(/["'`]https?:\/\/[^"'`\s]*polyfill\.io/i.
test(t)||/src\s*=\s*["'`][^"'`]*polyfill\.io/i.test(t))}l(detectBlockedScriptsInCode,"detectBlockedS\
criptsInCode");function sanitizeHtmlForPreview(e){if(!e)return"";const t=detectBlockedScriptsInCode(
e);let n=String(e);try{const a=new DOMParser().parseFromString(n,"text/html");let o=!1;a.querySelectorAll(
"script").forEach(c=>{const d=c.getAttribute("src")||"";let m=!1;if(d&&isBlockedScriptSrc(d)){const g=a.
createElement("div");g.setAttribute("data-blocked-script","true"),g.style.cssText="background:#fee2e\
2;border:1px solid #ef4444;color:#991b1b;padding:6px 10px;border-radius:6px;font-size:12px;margin:6p\
x 0;font-family:system-ui;";const b=d.length>70?d.slice(0,67)+"...":d;g.textContent="\u26A0 \u30D6\u30ED\u30C3\u30AF\u6E08\u307F: "+
b+" \uFF08polyfill.io \u306A\u3069\u306E\u5371\u967A\u30C9\u30E1\u30A4\u30F3\u306F\u30D7\u30EC\u30D3\u30E5\u30FC\u3067\u7121\u52B9\u5316\u3055\u308C\u307E\u3059\uFF09",
c.parentNode&&c.parentNode.replaceChild(g,c),o=!0,m=!0}else if(!d){const g=c.textContent||"";if(isPasswordPromptingScript(
g)){const b=a.createElement("div");b.setAttribute("data-blocked-script","true"),b.style.cssText="bac\
kground:#fef3c7;border:1px solid #f59e0b;color:#92400e;padding:6px 10px;border-radius:6px;font-size:\
12px;margin:6px 0;font-family:system-ui;",b.textContent="\u26A0 \u30D6\u30ED\u30C3\u30AF\u6E08\u307F: \u30D1\u30B9\u30EF\u30FC\u30C9\u5165\u529B\u8981\u6C42\u306A\u3069\u306E\u7591\u308F\u3057\u3044\u30A4\u30F3\u30E9\u30A4\u30F3\u30B9\u30AF\u30EA\u30D7\u30C8\u3092\u7121\u52B9\u5316\u3057\u307E\u3057\
\u305F",c.parentNode&&c.parentNode.replaceChild(b,c),o=!0,m=!0}}}),a.querySelectorAll('a[href^="java\
script:" i], area[href^="javascript:" i]').forEach(c=>{c.setAttribute("href","#"),c.setAttribute("ti\
tle",(c.getAttribute("title")||"")+" [javascript: disabled in preview]")});const r=a.head||a.querySelector(
"head");if(r&&!r.querySelector("base")){const c=a.createElement("base");c.setAttribute("href",`${window.
location.origin}/`),r.insertBefore(c,r.firstChild)}if(t||o){const c=a.body||a.documentElement;if(c){
const d=a.createElement("div");d.style.cssText="position:sticky;top:0;left:0;right:0;z-index:2147483\
647;background:#7f1d1d;color:#fff;padding:8px 12px;text-align:center;font-size:12px;font-family:syst\
em-ui;border-bottom:1px solid #b91c1c;",d.innerHTML="\u26A0 <strong>\u5B89\u5168\u30D7\u30EC\u30D3\u30E5\u30FC</strong>: polyfill.io \u306A\u3069\u306E\u5371\u967A\u306A\u30B9\
\u30AF\u30EA\u30D7\u30C8\u3092\u30D6\u30ED\u30C3\u30AF\u3057\u3066\u3044\u307E\u3059\u3002\u5B9F\u884C\u306F\u81EA\u5DF1\u8CAC\u4EFB\u3067\u3002",
c.firstChild?c.insertBefore(d,c.firstChild):c.appendChild(d)}}n=`<!DOCTYPE html>
`+(a.documentElement?a.documentElement.outerHTML:n)}catch{n=n.replace(/<script\b([^>]*\bsrc\s*=\s*["']?[^"'\s>]*polyfill\.io[^"'\s>]*)["']?[^>]*>[\s\S]*?<\/script>/gi,
"<!-- blocked polyfill.io script for safety -->")}return n}l(sanitizeHtmlForPreview,"sanitizeHtmlFor\
Preview");function getPendingSkeletonKind(e){let t=String(e||"").toLowerCase();if(!t)try{t=String(get(
"model-select")&&get("model-select").value||"").toLowerCase()}catch{t=""}return t.includes("video")?
"video":t.includes("tts")||t.includes("transcribe")||t.includes("realtime")||t.includes("voice")||t.
includes("native-audio")||t.includes("live")&&t.includes("gemini")?"audio":t.includes("gpt-image")||
t.includes("imagine-image")||t.startsWith("ideogram-")||t.includes("image")&&!t.includes("vision")||
t.includes("gemini")&&(t.includes("image")||t.includes("nano"))?"image":t.includes("ocr")||t.includes(
"mistral-ocr")?"text":t.includes("build")||t.includes("code-fast")||t.includes("coding")?"code":"tex\
t"}l(getPendingSkeletonKind,"getPendingSkeletonKind");function buildPendingSkeletonBody(e){return e===
"image"?'<div class="skeleton-media skeleton-image" aria-hidden="true"><div class="skeleton-media-ic\
on"><i class="fas fa-image"></i></div></div>':e==="video"?'<div class="skeleton-media skeleton-video\
" aria-hidden="true"><div class="skeleton-media-icon"><i class="fas fa-play"></i></div><div class="s\
keleton-video-progress"></div></div>':e==="audio"?'<div class="skeleton-audio" aria-hidden="true"><d\
iv class="skeleton-audio-disc"><i class="fas fa-volume-up"></i></div><div class="skeleton-wave"><spa\
n></span><span></span><span></span><span></span><span></span><span></span><span></span><span></span>\
</div></div>':e==="code"?'<div class="skeleton-code" aria-hidden="true"><div class="skeleton-code-he\
ader"><span class="skeleton-code-dot"></span><span class="skeleton-code-dot"></span><span class="ske\
leton-code-dot"></span><div class="skeleton-code-title"></div></div><div class="skeleton-lines skele\
ton-code-lines"><div class="skeleton-line" style="width:72%"></div><div class="skeleton-line" style=\
"width:88%"></div><div class="skeleton-line" style="width:54%"></div><div class="skeleton-line" styl\
e="width:76%"></div><div class="skeleton-line" style="width:41%"></div></div></div>':'<div class="sk\
eleton-lines" aria-hidden="true"><div class="skeleton-line" style="width:92%"></div><div class="skel\
eton-line" style="width:78%"></div><div class="skeleton-line" style="width:86%"></div><div class="sk\
eleton-line" style="width:64%"></div><div class="skeleton-line" style="width:48%"></div></div>'}l(buildPendingSkeletonBody,
"buildPendingSkeletonBody");function buildPendingSkeletonHtml(e,t){const n=getPendingSkeletonKind(e),
i=t==null||t===""?"\u56DE\u7B54\u3092\u751F\u6210\u4E2D...":String(t);return`<div class="content-are\
a pending-shimmer skeleton-pending" data-skeleton-kind="${escapeHtml(n)}">${buildPendingSkeletonBody(
n)}<div class="skeleton-status">${escapeHtml(i)}</div></div>`}l(buildPendingSkeletonHtml,"buildPendi\
ngSkeletonHtml");function startPendingElapsed(e,t){if(!e||!Number.isFinite(t))return;const n=l(()=>{
const a=e.querySelector(".content-area.skeleton-pending");if(!e.isConnected||!a){clearInterval(i);return}
let o=a.querySelector(".pending-elapsed");o||(o=document.createElement("div"),o.className="skeleton-\
status-sub pending-elapsed",a.appendChild(o));const r=Math.max(0,Math.floor((performance.now()-t)/1e3));
o.textContent=`\u7D4C\u904E\u6642\u9593: ${Math.floor(r/60)}\u5206${r%60}\u79D2`},"tick"),i=setInterval(
n,1e3);return n(),()=>clearInterval(i)}l(startPendingElapsed,"startPendingElapsed");function updatePendingSkeletonStatus(e,t,n){
if(!e)return!1;const i=e.querySelector(".content-area.skeleton-pending");if(!i)return!1;let a=i.querySelector(
".skeleton-status");a||(a=document.createElement("div"),a.className="skeleton-status",i.appendChild(
a));const o=t==null?"":String(t),r=n==null||n===""?"":String(n);return r?a.innerHTML=`${escapeHtml(o)}\
<span class="skeleton-status-sub">${escapeHtml(r)}</span>`:a.textContent=o,!0}l(updatePendingSkeletonStatus,
"updatePendingSkeletonStatus");function buildChatLoadingSkeletonHtml(){return`<div class="chat-load-\
skeleton" role="status" aria-live="polite" aria-label="\u30C1\u30E3\u30C3\u30C8\u3092\u8AAD\u307F\u8FBC\u307F\u4E2D">${[
{role:"user",widths:["62%","44%"]},{role:"ai",widths:["88%","76%","92%","58%"]},{role:"user",widths:[
"48%"]},{role:"ai",widths:["82%","70%","54%"]}].map((n,i)=>{const a=n.role==="user",o=a?"justify-end":
"justify-start",r=a?"message-bubble chat-load-skeleton-bubble chat-load-skeleton-user text-white p-4\
 rounded-2xl rounded-tr-none shadow-md relative":"message-bubble chat-load-skeleton-bubble chat-load\
-skeleton-ai bg-gray-700 text-white p-4 rounded-2xl rounded-tl-none shadow-md relative",c=n.widths.map(
(d,m)=>`<div class="skeleton-line" style="width:${d};animation-delay:${(i*.08+m*.06).toFixed(2)}s"><\
/div>`).join("");return`<div class="flex ${o} mb-4 chat-load-skeleton-row" style="animation-delay:${(i*
.07).toFixed(2)}s" aria-hidden="true"><div class="${r}"><div class="content-area pending-shimmer ske\
leton-pending chat-load-skeleton-body" data-skeleton-kind="text"><div class="skeleton-lines">${c}</d\
iv></div></div></div>`}).join("")}<div class="chat-load-skeleton-caption"><span class="chat-load-ske\
leton-caption-dot"></span>\u30C1\u30E3\u30C3\u30C8\u3092\u8AAD\u307F\u8FBC\u307F\u4E2D...</div></div>`}
l(buildChatLoadingSkeletonHtml,"buildChatLoadingSkeletonHtml");function showChatLoadError(e){const t=get(
"chat-container");if(!t)return;t.innerHTML='<div class="min-h-[45vh] flex items-center justify-cente\
r px-4"><div class="max-w-md w-full rounded-2xl border border-red-500/40 bg-red-950/30 p-5 text-cent\
er" role="alert"><i class="fas fa-triangle-exclamation text-red-300 text-xl mb-3"></i><p class="text\
-sm font-semibold text-red-100">\u30C1\u30E3\u30C3\u30C8\u3092\u8AAD\u307F\u8FBC\u3081\u307E\u305B\u3093\u3067\u3057\u305F</p><p class="mt-2 text-xs text-red-200/80">\u901A\u4FE1\u72B6\u614B\u3092\u78BA\u8A8D\u3057\u3066\
\u3001\u3082\u3046\u4E00\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044\u3002</p><button type="button" data-chat-load-retry class="mt-4 rounded-lg border border-red\
-300/40 px-4 py-2 text-sm text-red-100 hover:bg-red-500/20"><i class="fas fa-rotate-right mr-1"></i>\
\u518D\u8A66\u884C</button></div></div>';const n=t.querySelector("[data-chat-load-retry]");n&&n.addEventListener(
"click",()=>loadMessages(e))}l(showChatLoadError,"showChatLoadError");function hashString(e){let t=0;
if(!e)return"0";for(let n=0;n<e.length;n++)t=(t<<5)-t+e.charCodeAt(n),t|=0;return Math.abs(t).toString(
36)}l(hashString,"hashString");function decodeCodeButtonValue(e){if(!e)return"";try{return decodeURIComponent(
e)}catch{return""}}l(decodeCodeButtonValue,"decodeCodeButtonValue");function getCodingTargetFromButton(e){
if(!e)return null;const t=decodeCodeButtonValue(e.getAttribute("data-code")||"");if(!t)return null;const n=e.
closest(".code-wrapper"),i=e.closest(".message-group");return{code:t,language:String(e.getAttribute(
"data-coding-lang")||"text").trim().slice(0,40)||"text",key:String(e.getAttribute("data-code-key")||
(n==null?void 0:n.getAttribute("data-code-key"))||hashString(t)),message_id:i!=null&&i.id?i.id.replace(
/^msg-/,""):null,thread_id:currentThreadId?String(currentThreadId):null}}l(getCodingTargetFromButton,
"getCodingTargetFromButton");function codingBranchAllowsTarget(e){if(editingMessageId==null)return!0;
const t=new Map(allMessages.map(a=>[String(a.id),a])),n=new Set;let i=currentParentId;for(;i!=null&&
!n.has(String(i));){const a=String(i);if(e&&String(e.message_id)===a)return!0;n.add(a);const o=t.get(
a)||messageMeta[a];if(!o)break;i=o.parent_id}return!1}l(codingBranchAllowsTarget,"codingBranchAllows\
Target");function findLatestCodingTarget(){const e=get("chat-container");if(!e)return null;const t=Array.
from(e.querySelectorAll(".message-group .coding-target-btn"));for(let n=t.length-1;n>=0;n--){const i=getCodingTargetFromButton(
t[n]);if(i&&codingBranchAllowsTarget(i))return i}return null}l(findLatestCodingTarget,"findLatestCod\
ingTarget");function extractPromptCodingTargets(e){const t=String(e||"").replace(/\r\n?/g,`
`).split(`
`),n=[];let i=null;for(const a of t){if(!i){const c=a.match(/^\s*(`{3,}|~{3,})(.*)$/);if(!c)continue;
const d=String(c[2]||"").trim();i={markerChar:c[1][0],markerLength:c[1].length,language:(d.split(/\s+/)[0]||
"text").replace(/^\{?\.?/,"").replace(/\}$/,"")||"text",buffer:[]};continue}const o=String(a||"").trim();
if(new RegExp(`^\\${i.markerChar}{${i.markerLength},}\\s*$`).test(o)){const c=i.buffer.join(`
`);c.trim()&&n.push({code:c,language:i.language,key:hashString(`prompt\\n${i.language}\\n${c}`),candidate_id:`\
prompt-${n.length+1}`,prompt_index:n.length,message_id:null,thread_id:currentThreadId?String(currentThreadId):
null,prompt_source:!0}),i=null;continue}i.buffer.push(a)}return n}l(extractPromptCodingTargets,"extr\
actPromptCodingTargets");function extractLatestPromptCodingTarget(e){const t=extractPromptCodingTargets(
e);return t.length?t[t.length-1]:null}l(extractLatestPromptCodingTarget,"extractLatestPromptCodingTa\
rget");function collectCodingCandidates(e){if(codingTargetSelection){const o=codingTargetSelection.thread_id;
if((!o||!currentThreadId||String(o)===String(currentThreadId))&&codingBranchAllowsTarget(codingTargetSelection))
return[{...codingTargetSelection,candidate_id:"selected-1",source:"history",explicit:!0}];codingTargetSelection=
null}const t=extractPromptCodingTargets(e),n=new Set(t.map(o=>`${o.language}
${o.code}`)),i=get("chat-container"),a=[];return i&&Array.from(i.querySelectorAll(".message-group .c\
oding-target-btn")).forEach(o=>{const r=getCodingTargetFromButton(o);if(!r||!codingBranchAllowsTarget(
r))return;const c=`${r.language}
${r.code}`;n.has(c)||(n.add(c),a.push(r))}),a.slice(-20).forEach((o,r)=>{t.push({...o,candidate_id:`\
history-${r+1}`,source:"history",explicit:!1})}),t}l(collectCodingCandidates,"collectCodingCandidate\
s");function resolveCodingTarget(e=null){var a;const t=String(e===null?((a=get("prompt-input"))==null?
void 0:a.value)||"":e||"");if(codingTargetSelection){const o=codingTargetSelection.thread_id;if((!o||
!currentThreadId||String(o)===String(currentThreadId))&&codingBranchAllowsTarget(codingTargetSelection))
return{...codingTargetSelection,explicit:!0};codingTargetSelection=null}const n=extractLatestPromptCodingTarget(
t);if(n)return{...n,explicit:!1};const i=findLatestCodingTarget();return i?{...i,explicit:!1}:null}l(
resolveCodingTarget,"resolveCodingTarget");function syncCodingTargetButtons(e=document){if(!e||typeof e.
querySelectorAll!="function")return;const t=codingTargetSelection?String(codingTargetSelection.key||
""):"";e.querySelectorAll(".coding-target-btn").forEach(n=>{const i=!!t&&String(n.getAttribute("data\
-code-key")||"")===t;n.classList.toggle("coding-target-active",i),n.setAttribute("aria-pressed",i?"t\
rue":"false"),n.innerHTML=i?'<i class="fas fa-thumbtack"></i>':'<i class="fas fa-quote-right"></i>',
n.title=i?"\u7DE8\u96C6\u5BFE\u8C61\u306B\u8A2D\u5B9A\u6E08\u307F":"Coding Mode\u306E\u7DE8\u96C6\u5BFE\u8C61\u306B\u6307\u5B9A",
n.setAttribute("aria-label",i?"\u7DE8\u96C6\u5BFE\u8C61\u306B\u8A2D\u5B9A\u6E08\u307F":"\u7DE8\u96C6\u5BFE\u8C61\u306B\u6307\u5B9A")})}
l(syncCodingTargetButtons,"syncCodingTargetButtons");function syncCodingModeUi(e=codingModeEnabled,t={}){
var d;if(codingModeEnabled=!!e,t.persist!==!1)try{localStorage.setItem(CODING_MODE_STORAGE_KEY,codingModeEnabled?
"true":"false")}catch{}const n=get("enable-coding-mode");n&&n.checked!==codingModeEnabled&&(n.checked=
codingModeEnabled);const i=get("coding-target-bar"),a=get("coding-target-text"),o=get("clear-coding-\
target-btn");i&&i.classList.toggle("visible",codingModeEnabled);const r=resolveCodingTarget(),c=codingTargetSelection?
[r].filter(Boolean):collectCodingCandidates(String(((d=get("prompt-input"))==null?void 0:d.value)||""));
if(codingModeEffective=codingModeEnabled&&c.length>0,a)if(codingTargetSelection&&r)a.textContent=`\u7DE8\u96C6\
\u5BFE\u8C61: ${r.language||"text"} \u30B3\u30FC\u30C9\u30D6\u30ED\u30C3\u30AF`;else if(c.length>1){
const m=c.filter(b=>b.prompt_source).length,g=c.length-m;a.textContent=`\u30E2\u30C7\u30EB\u304C\u7DE8\u96C6\u5BFE\u8C61\u3092\u5224\u65AD: \u5165\u529B${m}\
\u4EF6 / \u5C65\u6B74${g}\u4EF6`}else r&&r.prompt_source?a.textContent=`\u5165\u529B\u4E2D: ${r.language||
"text"} \u30B3\u30FC\u30C9\u30D6\u30ED\u30C3\u30AF`:r?a.textContent=`\u81EA\u52D5\u9078\u629E: \u6700\u65B0\u306E ${r.
language||"text"} \u30B3\u30FC\u30C9\u30D6\u30ED\u30C3\u30AF`:a.textContent="\u30B3\u30FC\u30C9\u30D6\u30ED\u30C3\u30AF\u751F\u6210\u5F8C\u306B\u81EA\u52D5\u6709\u52B9\u5316";
o&&o.classList.toggle("hidden",!codingTargetSelection),syncCodingTargetButtons()}l(syncCodingModeUi,
"syncCodingModeUi");function activateDeferredCodingModeFromStream(e){if(!codingModeEnabled||codingModeEffective||
extractPromptCodingTargets(e).length===0)return!1;codingModeEffective=!0;const t=get("coding-target-\
text");return t&&(t.textContent="\u30B3\u30FC\u30C9\u30D6\u30ED\u30C3\u30AF\u3092\u691C\u51FA: \u6B21\u306E\u9001\u4FE1\u304B\u3089\u6709\u52B9"),
!0}l(activateDeferredCodingModeFromStream,"activateDeferredCodingModeFromStream");function selectCodingTargetFromButton(e){
const t=getCodingTargetFromButton(e);if(!t){showToast("\u3053\u306E\u30B3\u30FC\u30C9\u30D6\u30ED\u30C3\u30AF\u3092\u7DE8\u96C6\u5BFE\u8C61\u306B\u3067\u304D\u307E\u305B\u3093",
"error",!0);return}codingTargetSelection=t,syncCodingModeUi(codingModeEnabled,{persist:!1}),codingModeEnabled?
showToast("Coding Mode\u306E\u7DE8\u96C6\u5BFE\u8C61\u306B\u8A2D\u5B9A\u3057\u307E\u3057\u305F","suc\
cess"):showToast("\u7DE8\u96C6\u5BFE\u8C61\u3092\u9078\u629E\u3057\u307E\u3057\u305F\u3002\u30D7\u30ED\u30F3\u30D7\u30C8\u30D0\u30FC\u306ECoding\u3092\u30AA\u30F3\u306B\u3059\u308B\u3068\u4F7F\u7528\u3057\u307E\u3059",
"info")}l(selectCodingTargetFromButton,"selectCodingTargetFromButton");function renderCodingDiffLines(e){
return String(e||"").split(`
`).map(t=>{let n="coding-diff-context";return t.startsWith("+++")||t.startsWith("---")?n="coding-dif\
f-file":t.startsWith("@@")?n="coding-diff-hunk":t.startsWith("+")?n="coding-diff-added":t.startsWith(
"-")&&(n="coding-diff-removed"),`<span class="${n}">${escapeHtml(t||" ")}</span>`}).join(`
`)}l(renderCodingDiffLines,"renderCodingDiffLines");function appendCodingLiveDiff(e,t){if(!e||!t||!t.
diff)return;let n=e.querySelector(".coding-live-diff");n||(n=document.createElement("div"),n.className=
"coding-live-diff",n.innerHTML='<div class="coding-live-diff-header"><span><i class="fas fa-code-bra\
nch"></i> Live Code Changes</span><span class="coding-live-diff-count">0 edits</span></div><div clas\
s="coding-live-diff-list"></div>',e.appendChild(n));const i=Math.max(0,Number(t.edit_index||0));if(i&&
n.querySelector(`[data-coding-edit-index="${i}"]`))return;const a=n.querySelector(".coding-live-diff\
-list"),o=document.createElement("div");o.className="coding-live-diff-edit",i&&o.setAttribute("data-\
coding-edit-index",String(i));const r=Number(t.repair_attempt||0)>0?` \xB7 Auto repair ${Number(t.repair_attempt)}`:
"";o.innerHTML=`<div class="coding-live-diff-meta">Edit ${i} \xB7 ${escapeHtml(t.language||"text")}${r}\
</div><pre>${renderCodingDiffLines(t.diff)}</pre>`,a&&a.appendChild(o);const c=n.querySelector(".cod\
ing-live-diff-count"),d=n.querySelectorAll(".coding-live-diff-edit").length;c&&(c.textContent=`${d} \
edit${d===1?"":"s"}`),n.scrollIntoView({block:"nearest",behavior:"smooth"})}l(appendCodingLiveDiff,"\
appendCodingLiveDiff");function isHtmlPreviewCandidate(e,t){const n=String(e||"").trim().toLowerCase();
return n==="html"||n==="htm"||n==="xhtml"?!0:n?!1:/<!doctype\s+html/i.test(t||"")}l(isHtmlPreviewCandidate,
"isHtmlPreviewCandidate");function openHtmlCodePreview(e){if(!e)return;let t="";try{t=decodeURIComponent(
e)}catch{showToast("HTML\u30D7\u30EC\u30D3\u30E5\u30FC\u306E\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0);return}detectBlockedScriptsInCode(t)&&showToast("\u26A0 \u5371\u967A\u306A\u5916\u90E8\u30B9\u30AF\u30EA\u30D7\u30C8\u3092\u691C\u77E5 (polyfill.io \u306A\u3069)\u3002\u30D7\u30EC\u30D3\u30E5\u30FC\u3067\
\u306F\u30D6\u30ED\u30C3\u30AF\u3057\u3066\u958B\u304D\u307E\u3059\u3002","warning",!0);const i=sanitizeHtmlForPreview(
t);openSandboxedHtmlTab(i)}l(openHtmlCodePreview,"openHtmlCodePreview");function snapshotCodeCollapse(e){
if(!e)return[];const t=[];return e.querySelectorAll(".code-wrapper").forEach((n,i)=>{const a=String(
i),o=n.classList.contains("collapsed")||n.getAttribute("data-collapsed")==="true";t.push({key:a,collapsed:o})}),
t}l(snapshotCodeCollapse,"snapshotCodeCollapse");function applyCodeCollapse(e,t=[],n=!1){if(!e)return;
const i=new Map;t.forEach(a=>i.set(a.key,a.collapsed)),e.querySelectorAll(".code-wrapper").forEach((a,o)=>{
const r=String(o),c=i.has(r)?i.get(r):n;a.setAttribute("data-collapsed",c?"true":"false"),a.classList.
toggle("collapsed",!!c);const d=a.querySelector(".code-toggle");d&&(d.setAttribute("aria-expanded",c?
"false":"true"),d.innerHTML=c?'<i class="fas fa-chevron-down"></i>':'<i class="fas fa-chevron-up"></\
i>',d.title=c?"\u5C55\u958B":"\u6298\u308A\u305F\u305F\u3080",d.setAttribute("aria-label",c?"\u5C55\u958B":
"\u6298\u308A\u305F\u305F\u3080"))})}l(applyCodeCollapse,"applyCodeCollapse");function snapshotCodeCollapseByMessage(e){
if(!e)return new Map;const t=new Map;return e.querySelectorAll(".message-group").forEach(n=>{const i=n.
getAttribute("id")||"";n.querySelectorAll(".code-wrapper").forEach((a,o)=>{const r=a.getAttribute("d\
ata-code-key")||String(o),c=a.classList.contains("collapsed")||a.getAttribute("data-collapsed")==="t\
rue";t.set(`${i}:${r}`,c)})}),t}l(snapshotCodeCollapseByMessage,"snapshotCodeCollapseByMessage");function applyCodeCollapseByMessage(e,t,n=!1){
e&&e.querySelectorAll(".message-group").forEach(i=>{const a=i.getAttribute("id")||"";i.querySelectorAll(
".code-wrapper").forEach((o,r)=>{const c=o.getAttribute("data-code-key")||String(r),d=`${a}:${c}`,m=t&&
t.has(d)?t.get(d):n;o.setAttribute("data-collapsed",m?"true":"false"),o.classList.toggle("collapsed",
!!m);const g=o.querySelector(".code-toggle");g&&(g.setAttribute("aria-expanded",m?"false":"true"),g.
innerHTML=m?'<i class="fas fa-chevron-down"></i>':'<i class="fas fa-chevron-up"></i>',g.title=m?"\u5C55\u958B":
"\u6298\u308A\u305F\u305F\u3080",g.setAttribute("aria-label",m?"\u5C55\u958B":"\u6298\u308A\u305F\u305F\u3080"))})})}
l(applyCodeCollapseByMessage,"applyCodeCollapseByMessage");function buildTokenTotals(e){const t={tokens_total:0,
tokens_in:0,tokens_out:0,tokens_content:0,tokens_thought:0,cache_read_tokens:0,cache_write_tokens:0,
cache_write_ttls:{}};let n=!1,i=!1,a=!1,o=!1,r=!1,c=!1;return(e||[]).forEach(d=>{if(!d)return;if(d.__cacheUsageSource!==
d.thought_data&&(d.__cacheUsage=costCacheUsage(d.thought_data),d.__cacheUsageSource=d.thought_data),
d.__cacheUsage){t.cache_read_tokens+=d.__cacheUsage.read,t.cache_write_tokens+=d.__cacheUsage.write;
for(const[g,b]of Object.entries(d.__cacheUsage.ttls||{}))t.cache_write_ttls[g]=(t.cache_write_ttls[g]||
0)+b;c=!0}let m=null;d.tokens!==null&&d.tokens!==void 0?m=Number(d.tokens||0):(d.tokens_in!==null&&d.
tokens_in!==void 0||d.tokens_out!==null&&d.tokens_out!==void 0)&&(m=Number(d.tokens_in||0)+Number(d.
tokens_out||0)),m!==null&&(t.tokens_total+=m,n=!0),d.tokens_in!==null&&d.tokens_in!==void 0&&(t.tokens_in+=
Number(d.tokens_in||0),i=!0),d.tokens_out!==null&&d.tokens_out!==void 0&&(t.tokens_out+=Number(d.tokens_out||
0),a=!0),d.tokens_content!==null&&d.tokens_content!==void 0&&(t.tokens_content+=Number(d.tokens_content||
0),o=!0),d.tokens_thought!==null&&d.tokens_thought!==void 0&&(t.tokens_thought+=Number(d.tokens_thought||
0),r=!0)}),{cost_messages:e||[],tokens_total:n?t.tokens_total:0,tokens_in:i?t.tokens_in:null,tokens_out:a?
t.tokens_out:null,tokens_content:o?t.tokens_content:null,tokens_thought:r?t.tokens_thought:null,cache_read_tokens:c?
t.cache_read_tokens:null,cache_write_tokens:c?t.cache_write_tokens:null,cache_write_ttls:c?t.cache_write_ttls:
null}}l(buildTokenTotals,"buildTokenTotals");function syncTokenBarVisibility(){const e=get("total-to\
ken-bar"),t=get("prompt-token-estimate");e&&e.classList.toggle("hidden",e.dataset.hasTotals!=="true"&&
(!t||t.classList.contains("hidden")))}l(syncTokenBarVisibility,"syncTokenBarVisibility");function updateTotalTokenBar(e,t=null){
const n=get("total-token-bar"),i=get("total-token-count");if(!n||!i)return;const a=Number(e||0);a>0?
(n.dataset.hasTotals="true",i.innerText=`Total: ${a} tokens`,t?(i.classList.add("cursor-pointer","un\
derline","decoration-dotted"),messageMeta.__total__={tokens_total:a,tokens_in:t.tokens_in,tokens_out:t.
tokens_out,tokens_content:t.tokens_content,tokens_thought:t.tokens_thought,cache_read_tokens:t.cache_read_tokens,
cache_write_tokens:t.cache_write_tokens,cache_write_ttls:t.cache_write_ttls,is_encrypted:null,role:"\
total",model:"Conversation"},i.onclick=()=>openTokenDetail("__total__")):(i.classList.remove("cursor\
-pointer","underline","decoration-dotted"),i.onclick=null,delete messageMeta.__total__)):(n.dataset.
hasTotals="false",i.innerText="Total: 0 tokens",i.classList.remove("cursor-pointer","underline","dec\
oration-dotted"),i.onclick=null,delete messageMeta.__total__),refreshCostBar((t==null?void 0:t.cost_messages)||
[]),syncTokenBarVisibility()}l(updateTotalTokenBar,"updateTotalTokenBar");const PROMPT_TOKEN_ESTIMATE_DEBOUNCE_MS=700;
let promptTokenEstimateTimer=null,promptTokenEstimateAbort=null,promptTokenEstimateSeq=0,promptTokenEstimateLastKey="",
promptTokenEstimateLastData=null,promptTokenEstimateVisible=null,promptTokenDetailAbort=null,promptTokenDetailSeq=0,
promptTokenDetailSnapshot=null;function cancelPromptTokenDetail(){++promptTokenDetailSeq,promptTokenDetailAbort&&
promptTokenDetailAbort.abort(),promptTokenDetailAbort=null}l(cancelPromptTokenDetail,"cancelPromptTo\
kenDetail");function setPromptTokenEstimateText(e,t="text-gray-400"){const n=get("prompt-token-estim\
ate");if(n){if(n.disabled=!0,promptTokenEstimateVisible=null,!e){n.classList.add("hidden"),n.innerText=
"",syncTokenBarVisibility();return}n.className=`text-left text-xs rounded ${t}`,n.classList.remove("\
hidden"),n.innerText=e,syncTokenBarVisibility()}}l(setPromptTokenEstimateText,"setPromptTokenEstimat\
eText");function buildPromptTokenEstimatePayload(){return{model:get("model-select")&&get("model-sele\
ct").value?get("model-select").value:"",message:get("prompt-input")&&get("prompt-input").value?get("\
prompt-input").value:"",quote_text:currentQuote||"",image_urls:collectImageUrlsForSend(),gemini_free_tier:!!(get(
"enable-gemini-free-tier")&&get("enable-gemini-free-tier").checked)}}l(buildPromptTokenEstimatePayload,
"buildPromptTokenEstimatePayload");function renderPromptTokenEstimate(e,t=null){const n=t||buildPromptTokenEstimatePayload(),
i=!!((n.message||"").trim()||(n.quote_text||"").trim()),a=Array.isArray(n.image_urls)&&n.image_urls.
length>0;if(!i&&!a){setPromptTokenEstimateText("");return}if(e&&e.pending){setPromptTokenEstimateText(
"\u5165\u529B\u30C8\u30FC\u30AF\u30F3\u3092\u8A08\u7B97\u4E2D...","text-gray-500");return}if(!e){setPromptTokenEstimateText(
"\u5165\u529B\u30C8\u30FC\u30AF\u30F3\u3092\u8A08\u7B97\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F",
"text-red-300");return}if(!e.countable){setPromptTokenEstimateText("\u3053\u306E\u30E2\u30C7\u30EB\u306F\u5165\u529B\u30C8\u30FC\u30AF\u30F3\u8868\u793A\u5BFE\u8C61\u5916\u3067\u3059",
"text-gray-500");return}const o=Number(e.tokens_total||0),r=Number(e.files_non_text||0)+Number(e.files_missing||
0)+Number(e.files_error||0)>0;setPromptTokenEstimateText(`\u5165\u529B\u898B\u7A4D: ${r?"\u4E00\u90E8\u306E\u307F ":
""}${o.toLocaleString("en-US")} tokens \xB7 \u8A73\u7D30`,"text-cyan-300"),promptTokenEstimateVisible=
{data:e,payload:n};const c=get("prompt-token-estimate");c&&(c.disabled=!1,c.setAttribute("aria-label",
`\u5165\u529B\u30C8\u30FC\u30AF\u30F3\u898B\u7A4D\u306E\u8A73\u7D30: ${r?"\u4E00\u90E8\u306E\u307F ":
""}${o} tokens`))}l(renderPromptTokenEstimate,"renderPromptTokenEstimate");function renderPromptTokenDetail(e,t,n=!1,i=!1){
const a=get("token-detail-estimate");if(!a)return;promptTokenDetailSnapshot={data:e,payload:t},a.replaceChildren();
const o=l((d,m="text-gray-400")=>{const g=document.createElement("p");g.className=m,g.textContent=d,
a.appendChild(g)},"text"),r=l((d,m)=>{const g=document.createElement("div");g.className="flex justif\
y-between gap-3 items-start";const b=document.createElement("span");b.className="min-w-0 break-words",
b.textContent=d;const y=document.createElement("span");y.className="font-mono shrink-0",y.textContent=
m==null?"\u672A\u8A08\u6E2C":`${m} tokens`,g.append(b,y),a.appendChild(g)},"row");o(t.model||"","tex\
t-blue-300 break-all"),o("\u958B\u3044\u305F\u6642\u70B9\u306E\u5165\u529B"),r("\u5408\u8A08",e.tokens_total),
r("\u672C\u6587\u30FB\u5F15\u7528",e.tokens_prompt),r("\u6DFB\u4ED8\u30D5\u30A1\u30A4\u30EB\u5408\u8A08",
e.tokens_files),o(`\u8A08\u6E2C\u65B9\u6CD5: ${e.estimate_method==="provider"?"\u30D7\u30ED\u30D0\u30A4\u30C0\u30FC\u8A08\u6E2C":
"\u6982\u7B97"}`),o("\u5BFE\u8C61: \u5165\u529B\u6B04\u306E\u672C\u6587\u30FB\u5F15\u7528\u30FB\u6DFB\u4ED8\uFF08\u5C65\u6B74\u30FBSysPrompt\u30FB\u30C4\u30FC\u30EB\u9664\u5916\uFF09"),
o(`\u6DFB\u4ED8 ${e.files_total||0}\u4EF6 / \u8A08\u6E2C\u6E08\u307F ${e.files_counted||0}\u4EF6 / \u672A\u8A08\u6E2C ${e.
files_non_text||0}\u4EF6 / \u672A\u691C\u51FA ${e.files_missing||0}\u4EF6 / \u5931\u6557 ${e.files_error||
0}\u4EF6`);const c=e.breakdown;if(c){o("\u5185\u8A33","font-bold text-gray-200 pt-2"),r("\u672C\u6587\uFF08\u5F62\u5F0F\u60C5\u5831\u3092\u542B\u3080\u5834\
\u5408\u3042\u308A\uFF09",c.message_tokens),r("\u5F15\u7528\uFF08\u533A\u5207\u308A\u3092\u542B\u3080\uFF09",
c.quote_tokens);const d={missing:"\u672A\u691C\u51FA",error:"\u8A08\u6E2C\u5931\u6557",read_error:"\u8AAD\
\u307F\u8FBC\u307F\u5931\u6557",unseparated:"\u5206\u5272\u672A\u8A08\u6E2C",non_text:"\u672A\u8A08\u6E2C",
no_text:"\u30C6\u30AD\u30B9\u30C8\u306A\u3057"};(c.files||[]).forEach((m,g)=>{r(`\u6DFB\u4ED8 ${g+1}\
: ${m.name||"\u30D5\u30A1\u30A4\u30EB"}`,m.tokens),o(`${m.method==="provider"?"\u30D7\u30ED\u30D0\u30A4\u30C0\u30FC\u8A08\u6E2C":
"\u6982\u7B97"} / ${m.reason==="ok"?"\u8A08\u6E2C\u6E08\u307F":d[m.reason]||"\u672A\u8A08\u6E2C"}`)}),
r("\u7D50\u5408\u6642\u306E\u5DEE\u30FB\u5206\u5272\u672A\u8A08\u6E2C\u5206",c.adjustment_tokens),o(
"\u5185\u8A33\u306F\u672C\u6587\u3001\u5F15\u7528\u3001\u6DFB\u4ED8\u3092\u9806\u306B\u52A0\u3048\u305F\u3068\u304D\u306E\u5897\u5206\u3067\u3059\u3002\u7D50\u5408\u6642\u306E\u5DEE\u3084\u5206\u5272\u3067\u304D\u306A\u3044\u5206\u306F\u5225\u306B\u8868\u793A\u3057\u307E\u3059\u3002")}
if(n&&o("\u8A73\u7D30\u306A\u5185\u8A33\u3092\u8A08\u7B97\u4E2D..."),i&&o("\u8A73\u7D30\u306A\u5185\u8A33\u3092\u53D6\u5F97\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\u3002",
"text-red-300"),!n&&!c&&!i&&o("\u3053\u306E\u63A5\u7D9A\u5148\u3067\u306F\u8A73\u7D30\u306A\u5185\u8A33\u3092\u53D6\u5F97\u3067\u304D\u307E\u305B\u3093\u3002"),
i){const d=document.createElement("button");d.type="button",d.className="text-blue-300 underline",d.
textContent="\u518D\u8A66\u884C",d.onclick=()=>loadPromptTokenDetail(e,t),a.appendChild(d)}o("\u9001\u4FE1\u5F8C\u306B\u8FD4\u308B\
\u4F7F\u7528\u91CF\u3084\u8ACB\u6C42\u984D\u306E\u78BA\u5B9A\u5024\u3068\u306F\u7570\u306A\u308A\u307E\u3059\u3002")}
l(renderPromptTokenDetail,"renderPromptTokenDetail");async function loadPromptTokenDetail(e,t){cancelPromptTokenDetail();
const n=promptTokenDetailSeq;promptTokenDetailAbort=new AbortController,renderPromptTokenDetail(e,t,
!0);try{const i=await apiFetch(CHAT_CONFIG.urls.estimatePromptTokensApi,{method:"POST",headers:{"Con\
tent-Type":"application/json"},body:JSON.stringify({...t,include_details:!0}),signal:promptTokenDetailAbort.
signal});if(!i.ok)throw new Error(`HTTP ${i.status}`);const a=await i.json();if(n!==promptTokenDetailSeq||
get("token-detail-modal").classList.contains("hidden"))return;if(!a.countable||e.estimate_method==="\
provider"&&a.estimate_method!=="provider")throw new Error("Unavailable");renderPromptTokenDetail(a,t)}catch(i){
if(n!==promptTokenDetailSeq||i.name==="AbortError"||get("token-detail-modal").classList.contains("hi\
dden"))return;renderPromptTokenDetail(e,t,!1,!0)}}l(loadPromptTokenDetail,"loadPromptTokenDetail");function openPromptTokenDetail(){
var n;const e=promptTokenEstimateVisible;if(!e||!e.data.countable)return;const t=JSON.parse(JSON.stringify(
e.payload));get("token-detail-title").textContent="\u5165\u529B\u30C8\u30FC\u30AF\u30F3\u898B\u7A4D\u306E\u8A73\u7D30",
get("token-detail-usage").classList.add("hidden"),get("token-detail-estimate").classList.remove("hid\
den"),showTokenDetailModal(null,!0),(n=get("token-detail-modal").querySelector("button"))==null||n.focus(),
loadPromptTokenDetail(e.data,t)}l(openPromptTokenDetail,"openPromptTokenDetail");function restorePromptTokenDetail(){
const e=promptTokenDetailSnapshot;if(!e){showTokenDetailModal();return}get("token-detail-title").textContent=
"\u5165\u529B\u30C8\u30FC\u30AF\u30F3\u898B\u7A4D\u306E\u8A73\u7D30",get("token-detail-usage").classList.
add("hidden"),get("token-detail-estimate").classList.remove("hidden"),showTokenDetailModal(null,!0),
e.data.breakdown?renderPromptTokenDetail(e.data,e.payload):loadPromptTokenDetail(e.data,e.payload)}l(
restorePromptTokenDetail,"restorePromptTokenDetail");function schedulePromptTokenEstimate(e=!1){const t=buildPromptTokenEstimatePayload();
++promptTokenEstimateSeq,promptTokenEstimateTimer&&(clearTimeout(promptTokenEstimateTimer),promptTokenEstimateTimer=
null),promptTokenEstimateAbort&&(promptTokenEstimateAbort.abort(),promptTokenEstimateAbort=null);const n=!!((t.
message||"").trim()||(t.quote_text||"").trim()),i=Array.isArray(t.image_urls)&&t.image_urls.length>0;
if(!n&&!i){promptTokenEstimateLastKey="",promptTokenEstimateLastData=null,promptTokenEstimateTimer&&
(clearTimeout(promptTokenEstimateTimer),promptTokenEstimateTimer=null),promptTokenEstimateAbort&&(promptTokenEstimateAbort.
abort(),promptTokenEstimateAbort=null),renderPromptTokenEstimate(null,t);return}const a=JSON.stringify(
[t.model||"",t.message||"",t.quote_text||"",t.image_urls||[],!!t.gemini_free_tier]);if(a===promptTokenEstimateLastKey&&
promptTokenEstimateLastData){renderPromptTokenEstimate(promptTokenEstimateLastData,t);return}renderPromptTokenEstimate(
{pending:!0},t),promptTokenEstimateTimer&&(clearTimeout(promptTokenEstimateTimer),promptTokenEstimateTimer=
null);const o=l(async()=>{promptTokenEstimateAbort&&promptTokenEstimateAbort.abort(),promptTokenEstimateAbort=
new AbortController;const r=++promptTokenEstimateSeq;renderPromptTokenEstimate({pending:!0},t);try{const c=await apiFetch(
CHAT_CONFIG.urls.estimatePromptTokensApi,{method:"POST",headers:{"Content-Type":"application/json"},
body:JSON.stringify(t),signal:promptTokenEstimateAbort.signal});if(!c.ok)throw new Error(`HTTP ${c.status}`);
const d=await c.json();if(r!==promptTokenEstimateSeq)return;promptTokenEstimateLastKey=a,promptTokenEstimateLastData=
d,renderPromptTokenEstimate(d,t)}catch(c){if(c&&c.name==="AbortError"||r!==promptTokenEstimateSeq)return;
promptTokenEstimateLastKey="",promptTokenEstimateLastData=null,renderPromptTokenEstimate(null,t)}},"\
run");e?o():promptTokenEstimateTimer=setTimeout(o,PROMPT_TOKEN_ESTIMATE_DEBOUNCE_MS)}l(schedulePromptTokenEstimate,
"schedulePromptTokenEstimate");function updatePromptPlaceholder(){const e=get("prompt-input");e&&(editingMessageId?
e.placeholder="\u7DE8\u96C6\u4E2D... (Enter\u9001\u4FE1\u306F\u8A2D\u5B9A\u306B\u5F93\u3044\u307E\u3059)":
enterToSend?e.placeholder="Enter \u3067\u9001\u4FE1 (Shift+Enter \u3067\u6539\u884C)":e.placeholder=
"Ctrl + Enter \u3067\u9001\u4FE1...")}l(updatePromptPlaceholder,"updatePromptPlaceholder");function readPromptBarModeFromForm(){
return get("set-minimal-prompt-mode")&&get("set-minimal-prompt-mode").checked?{compact_prompt_mode:!1,
minimal_prompt_mode:!0}:get("set-compact-prompt-mode")&&get("set-compact-prompt-mode").checked?{compact_prompt_mode:!0,
minimal_prompt_mode:!1}:{compact_prompt_mode:!1,minimal_prompt_mode:!1}}l(readPromptBarModeFromForm,
"readPromptBarModeFromForm");function writePromptBarModeToForm(e,t){const n=get("set-prompt-bar-mode\
-normal"),i=get("set-compact-prompt-mode"),a=get("set-minimal-prompt-mode");t&&a?a.checked=!0:e&&i?i.
checked=!0:n&&(n.checked=!0)}l(writePromptBarModeToForm,"writePromptBarModeToForm");function placeModelSelectorButton(){
const e=get("model-selector-btn"),t=get("top-model-bar"),n=get("prompt-primary-controls"),i=get("mod\
el-select");if(!(!e||!t||!n)){if(minimalPromptMode){e.parentElement!==t&&t.appendChild(e);return}if(i&&
i.parentElement===n){e.previousElementSibling!==i&&i.insertAdjacentElement("afterend",e);return}e.parentElement!==
n&&n.insertBefore(e,n.firstChild)}}l(placeModelSelectorButton,"placeModelSelectorButton");function applyMinimalPromptMode(){
const e=!!minimalPromptMode;document.body.classList.toggle("minimal-prompt-mode",e);const t=get("top\
-model-bar");t&&(t.classList.toggle("hidden",!e),t.classList.toggle("flex",e));const n=get("upload-b\
tn"),i=n?n.querySelector("i"):null;i&&(i.className=e?"fas fa-plus":"fas fa-paperclip"),n&&(n.title=e?
"\u30AA\u30D7\u30B7\u30E7\u30F3":"Upload"),e||(closeMinimalOptions(),hideThinkingSlider()),placeModelSelectorButton()}
l(applyMinimalPromptMode,"applyMinimalPromptMode");function applyPromptControlMode(){const e=get("pr\
ompt-details-controls"),t=get("prompt-controls-toggle-btn"),n=get("prompt-controls-toggle-text"),i=get(
"prompt-controls-toggle-icon"),a=get("prompt-controls-row");if(applyMinimalPromptMode(),!e||!t)return;
const o=compactPromptMode&&!minimalPromptMode,r=!o||promptControlsExpanded;a&&a.classList.toggle("co\
mpact-collapsed",o&&!r),o?r?(e.classList.remove("collapsed"),e.classList.add("expanded"),e.classList.
remove("hidden")):(e.classList.remove("expanded"),e.classList.add("collapsed")):(e.classList.remove(
"hidden"),e.classList.remove("collapsed"),e.classList.remove("expanded")),o?(t.classList.remove("hid\
den"),t.classList.add("inline-flex"),t.setAttribute("aria-expanded",r?"true":"false"),n&&(n.textContent=
r?"\u6298\u308A\u305F\u305F\u3080":"\u8A73\u7D30"),i&&(i.className=r?"fas fa-chevron-up text-[10px]":
"fas fa-chevron-down text-[10px]")):(t.classList.add("hidden"),t.classList.remove("inline-flex"),t.setAttribute(
"aria-expanded","true"),n&&(n.textContent="\u8A73\u7D30"),i&&(i.className="fas fa-chevron-down text-\
[10px]"))}l(applyPromptControlMode,"applyPromptControlMode");function setCompactPromptMode(e,t=!1){compactPromptMode=
!!e,compactPromptMode&&(minimalPromptMode=!1),compactPromptMode?t||(promptControlsExpanded=!1):promptControlsExpanded=
!0,applyPromptControlMode()}l(setCompactPromptMode,"setCompactPromptMode");function setMinimalPromptMode(e){
minimalPromptMode=!!e,minimalPromptMode&&(compactPromptMode=!1,promptControlsExpanded=!1),applyPromptControlMode()}
l(setMinimalPromptMode,"setMinimalPromptMode");function togglePromptControlDetails(){compactPromptMode&&
(promptControlsExpanded=!promptControlsExpanded,applyPromptControlMode())}l(togglePromptControlDetails,
"togglePromptControlDetails");const MINIMAL_MODEL_PANEL_IDS=["gpt-image-options","gemini-image-optio\
ns","grok-image-options","ideogram-image-options","waifu2x-options","realesrgan-options","xai-chat-o\
ptions","grok-video-options","mistral-ocr-options","image-input-limits"],THINKING_LEVELS=[{value:"mi\
nimal",label:"Min"},{value:"low",label:"Low"},{value:"medium",label:"Mid"},{value:"high",label:"High"},
{value:"xhigh",label:"XHigh"}],MINIMAL_POPUP_ITEMS=[{key:"attach",icon:"fa-paperclip",label:"\u30D5\u30A1\u30A4\u30EB\u3092\u6DFB\u4ED8",
action:"upload"},{key:"mask",icon:"fa-mask",label:"\u30DE\u30B9\u30AF\u3092\u4F5C\u6210",action:"but\
ton",buttonId:"mask-btn",requiresMask:!0},{key:"voice-input",icon:"fa-microphone",label:"Voice Input",
action:"button",buttonId:"mic-btn"},{key:"rich-paste",icon:"fa-paste",label:"\u30EA\u30C3\u30C1\u8CBC\u308A\u4ED8\u3051",
action:"button",buttonId:"rich-paste-btn"},{key:"canvas",icon:"fa-window-restore",label:"Canvas",checkboxId:"\
enable-canvas-mode",containerId:"canvas-mode-container"},{key:"coding",icon:"fa-code-branch",label:"\
Coding",checkboxId:"enable-coding-mode",containerId:"coding-mode-container"},{key:"mathsteps",icon:"\
fa-graduation-cap",label:"\u6570\u5B66\u30B9\u30C6\u30C3\u30D7",checkboxId:"enable-math-steps",containerId:"\
math-steps-container",gear:!0,gearAction:l(()=>{window.openMathStepsModal&&window.openMathStepsModal()},
"gearAction")},{key:"fast",icon:"fa-bolt",label:"\u9AD8\u901F",checkboxId:"enable-browser-fast-mode",
containerId:"browser-fast-mode-container"},{key:"batch",icon:"fa-layer-group",label:"Batch",checkboxId:"\
enable-batch-mode",containerId:"batch-mode-container"},{key:"gemini-free",icon:"fa-tag",label:"\u7121\u6599\u67A0",
checkboxId:"enable-gemini-free-tier",containerId:"gemini-free-tier-container"},{key:"gemini-flex",icon:"\
fa-gauge-simple-high",label:"Flex",checkboxId:"enable-gemini-flex",containerId:"gemini-flex-containe\
r"},{key:"search",icon:"fa-search",label:"Search",checkboxId:"enable-search",containerId:"search-con\
tainer"},{key:"urls",icon:"fa-link",label:"URLs",checkboxId:"enable-url-context",containerId:"url-co\
ntext-container"},{key:"maps",icon:"fa-map-location-dot",label:"Maps",checkboxId:"enable-maps",containerId:"\
maps-grounding-container"},{key:"python",icon:"fa-code",label:"Python",checkboxId:"enable-python",containerId:"\
python-container"},{key:"file",icon:"fa-file-lines",label:"File",checkboxId:"enable-file-creation",containerId:"\
file-creation-container"},{key:"mcp",icon:"fa-plug",label:"MCP",checkboxId:"enable-mcp",containerId:"\
mcp-container"},{key:"skills",icon:"fa-wand-magic-sparkles",label:"Skills",checkboxId:"enable-skills",
containerId:"skills-container"},{key:"sysprompt",icon:"fa-terminal",label:"SysPrompt",checkboxId:"en\
able-sys-prompt",containerId:"sys-prompt-option",gear:!0,gearAction:l(()=>{window.openThreadModal&&window.
openThreadModal()},"gearAction")},{key:"thinking",icon:"fa-brain",label:"Thinking",checkboxId:"enabl\
e-thinking",containerId:"thinking-options",special:"thinking"},{key:"safety",icon:"fa-shield-halved",
label:"Safety",selectId:"safety-setting"},{key:"promptcache",icon:"fa-database",label:"PromptCache",
checkboxId:"enable-prompt-cache",containerId:"prompt-cache-container"},{key:"compress",icon:"fa-comp\
ress-alt",label:"Compress",checkboxId:"enable-compression",containerId:"compression-option",gear:!0,
gearAction:l(()=>{window.openCompressionModal&&window.openCompressionModal()},"gearAction")},{key:"t\
empchat",icon:"fa-hourglass-half",label:"\u4E00\u6642\u30C1\u30E3\u30C3\u30C8",checkboxId:"enable-te\
mporary-chat",containerId:"temporary-chat-container",gear:!0,gearAction:l(()=>openTemporaryChatSettings(),
"gearAction")}];let minimalOptionsOpen=!1,thinkingSliderOpen=!1,thinkingSliderTimer=null,thinkingSliderStartY=0,
thinkingSliderStartX=0,thinkingSliderDragging=!1,thinkingSliderAxis=null,popupSwipeStartY=0,popupSwipeStartX=0,
popupSwipeDragging=!1,popupSwipeAtTop=!1,popupSwipeAxis=null;const minimalPanelOrigins=new Map;function minimalOptionVisible(e){
if(e.requiresMask){const t=get(e.buttonId);if(!t||t.classList.contains("hidden"))return!1}if(e.containerId){
const t=get(e.containerId);if(!t||t.classList.contains("hidden"))return!1}return!0}l(minimalOptionVisible,
"minimalOptionVisible");function minimalOptionDisabled(e){if(e.special==="thinking"){const t=get(e.containerId);
return!!(t&&t.classList.contains("pointer-events-none"))}if(e.checkboxId){const t=get(e.checkboxId);
if(t&&t.disabled)return!0}if(e.containerId){const t=get(e.containerId);if(t&&t.classList.contains("p\
ointer-events-none"))return!0}return!1}l(minimalOptionDisabled,"minimalOptionDisabled");function minimalOptionChecked(e){
if(!e.checkboxId)return!1;if(e.special==="thinking"){const n=get("thinking-options");if(n&&n.dataset.
thinkingMode==="effort"){const i=get("reasoning-effort");return!!i&&String(i.value||"").toLowerCase()!==
"none"}}const t=get(e.checkboxId);return!!t&&t.checked}l(minimalOptionChecked,"minimalOptionChecked");
function activeThinkingSelect(){const e=get("thinking-options");return e&&e.dataset.thinkingMode==="\
effort"?get("reasoning-effort"):get("thinking-level")}l(activeThinkingSelect,"activeThinkingSelect");
function thinkingUsesLevelSlider(){var e,t;return((e=get("thinking-options"))==null?void 0:e.dataset.
thinkingMode)==="effort"?!0:!!((t=get("thinking-budget"))!=null&&t.disabled)&&thinkingOptionsList().
length>0}l(thinkingUsesLevelSlider,"thinkingUsesLevelSlider");function thinkingSliderOptions(){var n;
const e=thinkingOptionsList(),t=get("enable-thinking");return((n=get("thinking-options"))==null?void 0:
n.dataset.thinkingMode)!=="effort"&&t&&!t.disabled?[{value:"off",textContent:"Off"},...e]:e}l(thinkingSliderOptions,
"thinkingSliderOptions");function thinkingSliderValue(){var t,n;const e=get("enable-thinking");return((t=
get("thinking-options"))==null?void 0:t.dataset.thinkingMode)!=="effort"&&e&&!e.checked?"off":(n=activeThinkingSelect())==
null?void 0:n.value}l(thinkingSliderValue,"thinkingSliderValue");function thinkingOptionsList(){const e=activeThinkingSelect();
return e?Array.from(e.options).filter(t=>!t.disabled&&!t.classList.contains("hidden")):[]}l(thinkingOptionsList,
"thinkingOptionsList");function currentThinkingLevelLabel(){const e=activeThinkingSelect();if(thinkingSliderValue()===
"off")return"Off";if(!e)return THINKING_LEVELS[3].label;if(e.selectedOptions&&e.selectedOptions[0])return e.
selectedOptions[0].textContent.trim();const t=THINKING_LEVELS.find(n=>n.value===e.value);return t?t.
label:THINKING_LEVELS[3].label}l(currentThinkingLevelLabel,"currentThinkingLevelLabel");function buildMinimalOptionItem(e){
const t=document.createElement("div");t.className="minimal-option-item",t.dataset.key=e.key,e.action&&
t.classList.add("action-"+e.action),minimalOptionChecked(e)?t.classList.add("on"):t.classList.add("o\
ff"),minimalOptionDisabled(e)&&t.classList.add("disabled");const n=document.createElement("i");n.className=
"fas "+e.icon+" minimal-option-icon",t.appendChild(n);const i=document.createElement("span");if(i.className=
"minimal-option-label",i.textContent=e.label,t.appendChild(i),e.special==="thinking"){const a=document.
createElement("span");a.className="thinking-slide-value minimal-option-thinking-level",a.textContent=
currentThinkingLevelLabel(),t.appendChild(a)}if(e.selectId){const a=get(e.selectId);if(a){const o=a.
cloneNode(!0);o.removeAttribute("id"),o.className="minimal-option-select",o.addEventListener("change",
()=>{a.value=o.value,a.dispatchEvent(new Event("change",{bubbles:!0})),refreshMinimalOptionItems()}),
t.appendChild(o)}}if(e.gear){const a=document.createElement("button");a.type="button",a.className="m\
inimal-option-gear",a.title=e.label+"\u8A2D\u5B9A";const o=document.createElement("i");o.className="\
fas fa-cog",a.appendChild(o),a.addEventListener("click",r=>{r.stopPropagation(),closeMinimalOptions(),
typeof e.gearAction=="function"&&e.gearAction()}),t.appendChild(a)}return t.addEventListener("click",
()=>handleMinimalOptionClick(e)),t}l(buildMinimalOptionItem,"buildMinimalOptionItem");function renderMinimalOptionItems(){
const e=get("minimal-options-items");if(!e)return;const t=document.createDocumentFragment();MINIMAL_POPUP_ITEMS.
forEach(n=>{minimalOptionVisible(n)&&t.appendChild(buildMinimalOptionItem(n))}),e.innerHTML="",e.appendChild(
t)}l(renderMinimalOptionItems,"renderMinimalOptionItems");function refreshMinimalOptionItems(){const e=get(
"minimal-options-items");if(!e||!minimalOptionsOpen)return;const t=e.querySelectorAll(".minimal-opti\
on-item"),n={};t.forEach(i=>{n[i.dataset.key]=i}),MINIMAL_POPUP_ITEMS.forEach(i=>{const a=n[i.key];if(a){
if(!minimalOptionVisible(i)){a.classList.add("hidden");return}if(a.classList.remove("hidden"),a.classList.
toggle("on",minimalOptionChecked(i)),a.classList.toggle("off",!minimalOptionChecked(i)),a.classList.
toggle("disabled",minimalOptionDisabled(i)),i.special==="thinking"){const o=a.querySelector(".minima\
l-option-thinking-level");o&&(o.textContent=currentThinkingLevelLabel())}if(i.selectId){const o=get(
i.selectId),r=a.querySelector(".minimal-option-select");o&&r&&document.activeElement!==r&&r.value!==
o.value&&(r.value=o.value)}}})}l(refreshMinimalOptionItems,"refreshMinimalOptionItems");function handleMinimalOptionClick(e){
if(e.action==="upload"){closeMinimalOptions(),openUploadModal();return}if(e.action==="button"){const n=get(
e.buttonId);closeMinimalOptions(),n&&n.click();return}if(e.special==="thinking"){if(thinkingUsesLevelSlider()){
closeMinimalOptions(),showThinkingSlider();return}const n=get(e.checkboxId);if(n&&!n.disabled){const i=!n.
checked;n.checked=i,n.dispatchEvent(new Event("change",{bubbles:!0})),i&&thinkingOptionsList().length?
(closeMinimalOptions(),showThinkingSlider()):hideThinkingSlider(),refreshMinimalOptionItems()}else closeMinimalOptions(),
showThinkingSlider();return}if(minimalOptionDisabled(e)||e.selectId)return;const t=get(e.checkboxId);
t&&(t.disabled||(t.checked=!t.checked,t.dispatchEvent(new Event("change",{bubbles:!0})),refreshMinimalOptionItems(),
e.key==="fast"?(closeMinimalOptions(),setTimeout(()=>refreshMinimalOptionItems(),350)):e.key==="temp\
chat"&&setTimeout(()=>refreshMinimalOptionItems(),350)))}l(handleMinimalOptionClick,"handleMinimalOp\
tionClick");function moveModelPanelsIntoPopup(){const e=get("minimal-options-model-body");if(!e)return;
let t=!1;MINIMAL_MODEL_PANEL_IDS.forEach(n=>{const i=get(n);if(i){if(i.parentElement===e){i.classList.
contains("hidden")||(t=!0);return}minimalPanelOrigins.has(i)||(minimalPanelOrigins.set(i,{parent:i.parentElement,
next:i.nextSibling}),e.appendChild(i),i.classList.contains("hidden")||(t=!0))}}),refreshMinimalModelSection()}
l(moveModelPanelsIntoPopup,"moveModelPanelsIntoPopup");function restoreModelPanelsFromPopup(){get("m\
inimal-options-model-body")&&(minimalPanelOrigins.forEach((t,n)=>{t.parent&&t.parent.contains(n)&&(t.
next&&t.next.parentNode===t.parent?t.parent.insertBefore(n,t.next):t.parent.appendChild(n))}),minimalPanelOrigins.
clear())}l(restoreModelPanelsFromPopup,"restoreModelPanelsFromPopup");function refreshMinimalModelSection(){
const e=get("minimal-options-model-body"),t=get("minimal-options-model-section");if(!e||!t)return;let n=!1;
Array.from(e.children).forEach(i=>{i.classList.contains("hidden")||(n=!0)}),t.classList.toggle("hidd\
en",!n)}l(refreshMinimalModelSection,"refreshMinimalModelSection");function openMinimalOptions(){if(minimalOptionsOpen||
!minimalPromptMode)return;window.AudioSettingsPopover&&window.AudioSettingsPopover.close(),hideThinkingSlider(),
minimalOptionsOpen=!0,renderMinimalOptionItems(),moveModelPanelsIntoPopup();const e=get("minimal-opt\
ions-popup");if(!e)return;const t=get("minimal-options-panel");t&&(t.style.cssText=""),e.classList.remove(
"minimal-options-closing","minimal-options-open"),e.classList.remove("hidden"),e.setAttribute("aria-\
hidden","false"),e.offsetWidth,e.classList.add("minimal-options-open")}l(openMinimalOptions,"openMin\
imalOptions");function closeMinimalOptions(){if(!minimalOptionsOpen)return;minimalOptionsOpen=!1;const e=get(
"minimal-options-popup");e&&(e.classList.add("minimal-options-closing"),e.setAttribute("aria-hidden",
"true"),setTimeout(()=>{minimalOptionsOpen||(e.classList.remove("minimal-options-open","minimal-opti\
ons-closing"),e.classList.add("hidden"))},560)),restoreModelPanelsFromPopup(),hideThinkingSlider()}l(
closeMinimalOptions,"closeMinimalOptions");function toggleMinimalOptions(){minimalOptionsOpen?closeMinimalOptions():
openMinimalOptions()}l(toggleMinimalOptions,"toggleMinimalOptions");function refreshMinimalOptionsIfOpen(){
minimalOptionsOpen&&(renderMinimalOptionItems(),refreshMinimalModelSection())}l(refreshMinimalOptionsIfOpen,
"refreshMinimalOptionsIfOpen");function allowedThinkingValues(){return thinkingSliderOptions().map(e=>e.
value)}l(allowedThinkingValues,"allowedThinkingValues");function thinkingIndexFromValue(e){const t=allowedThinkingValues(),
n=t.indexOf(String(e));return n<0?Math.max(0,t.length-1):n}l(thinkingIndexFromValue,"thinkingIndexFr\
omValue");function syncThinkingSliderUi(){const e=get("thinking-slider"),t=get("thinking-slide-value"),
n=get("thinking-slide-scale"),i=thinkingSliderOptions();let a=i.findIndex(o=>o.value===thinkingSliderValue());
a<0&&(a=Math.max(0,i.length-1)),e&&(e.min="0",e.max=String(Math.max(0,i.length-1)),e.value=String(a)),
t&&(t.textContent=i[a]?i[a].textContent.trim():THINKING_LEVELS[Math.min(a,THINKING_LEVELS.length-1)].
label),n&&(n.innerHTML="",i.forEach(o=>{const r=document.createElement("span");r.textContent=o.textContent.
trim(),n.appendChild(r)}))}l(syncThinkingSliderUi,"syncThinkingSliderUi");function scheduleThinkingSliderHide(){
thinkingSliderTimer&&clearTimeout(thinkingSliderTimer),thinkingSliderTimer=setTimeout(()=>{thinkingSliderTimer=
null,hideThinkingSlider()},2500)}l(scheduleThinkingSliderHide,"scheduleThinkingSliderHide");function showThinkingSlider(){
if(thinkingSliderOpen){scheduleThinkingSliderHide();return}const e=get("thinking-slide-bar");if(!e)return;
const t=get("thinking-slide-inner");t&&(t.style.transform=""),thinkingSliderOpen=!0,e.classList.remove(
"hidden"),e.setAttribute("aria-hidden","false"),syncThinkingSliderUi(),e.offsetWidth,e.classList.add(
"thinking-slide-open"),scheduleThinkingSliderHide()}l(showThinkingSlider,"showThinkingSlider");function hideThinkingSlider(){
thinkingSliderTimer&&(clearTimeout(thinkingSliderTimer),thinkingSliderTimer=null);const e=get("think\
ing-slide-bar");e&&(thinkingSliderOpen=!1,e.classList.remove("thinking-slide-open"),e.setAttribute("\
aria-hidden","true"),setTimeout(()=>{thinkingSliderOpen||e.classList.add("hidden");const t=get("thin\
king-slide-inner");t&&(t.style.transform="")},360))}l(hideThinkingSlider,"hideThinkingSlider");function bindThinkingEffortSync(){
const e=get("reasoning-effort"),t=get("enable-thinking"),n=get("thinking-options"),i=l(()=>!!(n&&n.dataset.
thinkingMode==="effort"),"isEffortMode"),a=l(()=>{if(!e)return!1;const o=Array.from(e.options).find(
r=>r.value==="none");return!!(o&&!o.disabled&&!o.classList.contains("hidden"))},"noneAvailable");e&&
e.dataset.thinkingSyncBound!=="1"&&(e.dataset.thinkingSyncBound="1",e.addEventListener("change",()=>{
!i()||!t||(t.checked=a()?String(e.value||"").toLowerCase()!=="none":!0,t.disabled=!a(),refreshMinimalOptionItems())})),
t&&t.dataset.thinkingEffortBound!=="1"&&(t.dataset.thinkingEffortBound="1",t.addEventListener("chang\
e",()=>{if(!(!i()||!e)){if(!t.checked)e.value="none";else if(!a()||String(e.value||"").toLowerCase()===
"none"){const o=Array.from(e.options).filter(c=>!c.disabled&&!c.classList.contains("hidden")),r=o.find(
c=>c.value==="medium")||o.find(c=>c.value==="high")||o[0];r&&(e.value=r.value)}e.dispatchEvent(new Event(
"change",{bubbles:!0})),refreshMinimalOptionItems()}}))}l(bindThinkingEffortSync,"bindThinkingEffort\
Sync");function bindMinimalOptionsEvents(){const e=get("minimal-options-backdrop"),t=get("minimal-op\
tions-close-btn"),n=get("minimal-options-popup");n&&n.parentNode!==document.body&&document.body.appendChild(
n),e&&e.addEventListener("click",()=>closeMinimalOptions()),t&&t.addEventListener("click",()=>closeMinimalOptions()),
document.addEventListener("keydown",c=>{if(c.key==="Escape"){if(minimalOptionsOpen){closeMinimalOptions();
return}thinkingSliderOpen&&hideThinkingSlider()}});const i=get("thinking-slider");i&&i.addEventListener(
"input",()=>{var g;const c=Number(i.value),d=allowedThinkingValues(),m=activeThinkingSelect();if(d.length&&
m){const b=Math.max(0,Math.min(c,d.length-1)),y=d[b],w=get("enable-thinking");y==="off"?w&&(w.checked=
!1,w.dispatchEvent(new Event("change",{bubbles:!0}))):(((g=get("thinking-options"))==null?void 0:g.dataset.
thinkingMode)!=="effort"&&w&&!w.checked&&(w.checked=!0,w.dispatchEvent(new Event("change",{bubbles:!0}))),
m.value=y,m.dispatchEvent(new Event("change",{bubbles:!0})))}syncThinkingSliderUi(),scheduleThinkingSliderHide()});
const a=get("thinking-slide-close-btn");a&&a.addEventListener("click",c=>{c.stopPropagation(),hideThinkingSlider()});
const o=get("thinking-slide-bar");if(o){const c=get("thinking-slide-inner");o.addEventListener("touc\
hstart",d=>{thinkingSliderOpen&&(thinkingSliderDragging=!0,thinkingSliderStartY=d.touches[0].clientY,
thinkingSliderStartX=d.touches[0].clientX,thinkingSliderAxis=null,c&&c.classList.add("dragging"))},{
passive:!0}),o.addEventListener("touchmove",d=>{if(!thinkingSliderDragging)return;const m=d.touches[0].
clientX-thinkingSliderStartX,g=d.touches[0].clientY-thinkingSliderStartY;if(thinkingSliderAxis===null&&
(Math.abs(m)>8||Math.abs(g)>8)&&(thinkingSliderAxis=Math.abs(g)>Math.abs(m)?"v":"h"),thinkingSliderAxis===
"v")if(g>0){d.cancelable&&d.preventDefault();const b=Math.min((g-8)*.5,120);c&&(c.style.transform=b>
0?`translateY(${b}px)`:"")}else c&&(c.style.transform="")},{passive:!1}),o.addEventListener("touchen\
d",d=>{if(!thinkingSliderDragging)return;thinkingSliderDragging=!1;const m=d.changedTouches[0].clientY-
thinkingSliderStartY;c&&c.classList.remove("dragging"),thinkingSliderAxis==="v"&&m>100?(c&&(c.style.
transform=`translateY(${Math.max(m*.5,60)}px)`),hideThinkingSlider()):(c&&(c.style.transform=""),scheduleThinkingSliderHide())},
{passive:!0}),o.addEventListener("touchcancel",()=>{thinkingSliderDragging=!1,c&&(c.classList.remove(
"dragging"),c.style.transform=""),scheduleThinkingSliderHide()},{passive:!0})}const r=get("minimal-o\
ptions-panel");r&&(r.addEventListener("touchstart",c=>{if(!minimalOptionsOpen)return;popupSwipeDragging=
!0,popupSwipeStartY=c.touches[0].clientY,popupSwipeStartX=c.touches[0].clientX,popupSwipeAxis=null;let d=c.
target instanceof Element?c.target:null,m=!0;for(;d&&d!==r;){if(d.scrollTop>0){m=!1;break}d=d.parentElement}
popupSwipeAtTop=m,m&&r.classList.add("dragging")},{passive:!0}),r.addEventListener("touchmove",c=>{if(!popupSwipeDragging||
!popupSwipeAtTop||!minimalOptionsOpen)return;const d=c.touches[0].clientX-popupSwipeStartX,m=c.touches[0].
clientY-popupSwipeStartY;popupSwipeAxis===null&&(Math.abs(d)>8||Math.abs(m)>8)&&(popupSwipeAxis=Math.
abs(m)>Math.abs(d)?"v":"h"),popupSwipeAxis==="v"&&m>0&&(c.cancelable&&c.preventDefault(),r.style.transform=
`translateY(${Math.min(m*.6,140)}px)`)},{passive:!1}),r.addEventListener("touchend",c=>{if(!popupSwipeDragging)
return;popupSwipeDragging=!1;const d=c.changedTouches[0].clientY-popupSwipeStartY;r.classList.remove(
"dragging"),popupSwipeAtTop&&popupSwipeAxis!=="h"&&d>70?(r.style.transform=`translateY(${Math.max(d*
.6,100)}px)`,r.style.opacity="0",closeMinimalOptions()):r.style.transform=""},{passive:!0}),r.addEventListener(
"touchcancel",()=>{popupSwipeDragging=!1,r.classList.remove("dragging"),r.style.transform="",r.style.
opacity=""},{passive:!0}))}l(bindMinimalOptionsEvents,"bindMinimalOptionsEvents");function bindUploadButton(){
const e=get("upload-btn");e&&(e.onclick=()=>{minimalPromptMode?toggleMinimalOptions():openUploadModal()})}
l(bindUploadButton,"bindUploadButton");function applyChatDefaults(e){if(!e||(Object.prototype.hasOwnProperty.
call(e,"voice_studio_ui")&&(voiceStudioUiEnabled=e.voice_studio_ui!==!1),applyTemporaryChatTimeoutSeconds(
e.temp_chat_timeout_seconds),chatDefaultsLoaded))return;const t=!!e.use_last_chat_settings,n=t?{model:e.
last_model,enable_search:e.last_enable_search,gemini_free_tier:e.last_gemini_free_tier,gemini_flex:e.
last_gemini_flex,enable_url_context:e.last_enable_url_context,enable_maps:e.last_enable_maps,enable_python:e.
last_enable_python,enable_file_creation:e.last_enable_file_creation,enable_thinking:e.last_enable_thinking,
thinking_level:e.last_thinking_level,thinking_budget:e.last_thinking_budget,reasoning_effort:e.last_reasoning_effort,
enable_system_prompt:e.last_enable_system_prompt,enable_mcp:e.last_enable_mcp,safety_setting:e.last_safety_setting}:
{model:e.default_model,enable_search:e.default_enable_search,gemini_free_tier:e.default_gemini_free_tier,
gemini_flex:e.default_gemini_flex,enable_url_context:e.default_enable_url_context,enable_maps:e.default_enable_maps,
enable_python:e.default_enable_python,enable_file_creation:e.default_enable_file_creation,enable_thinking:e.
default_enable_thinking,thinking_level:e.default_thinking_level,thinking_budget:e.default_thinking_budget,
reasoning_effort:e.default_reasoning_effort,enable_system_prompt:e.default_enable_system_prompt,enable_mcp:e.
default_enable_mcp,safety_setting:e.default_safety_setting},i=l((a,o)=>a==null||a===""?o:a,"s");n.model&&
selectModelById(n.model),get("enable-search")&&(get("enable-search").checked=!!i(n.enable_search,get(
"enable-search").checked)),get("enable-gemini-free-tier")&&(get("enable-gemini-free-tier").checked=!!i(
n.gemini_free_tier,get("enable-gemini-free-tier").checked)),get("enable-gemini-flex")&&(get("enable-\
gemini-flex").checked=!!i(n.gemini_flex,get("enable-gemini-flex").checked)),get("enable-url-context")&&
(get("enable-url-context").checked=!!i(n.enable_url_context,get("enable-url-context").checked)),get(
"enable-maps")&&(get("enable-maps").checked=!!i(n.enable_maps,get("enable-maps").checked)),get("enab\
le-python")&&(get("enable-python").checked=!!i(n.enable_python,get("enable-python").checked)),get("e\
nable-file-creation")&&(get("enable-file-creation").checked=!!i(n.enable_file_creation,get("enable-f\
ile-creation").checked)),get("enable-thinking")&&(get("enable-thinking").checked=!!i(n.enable_thinking,
get("enable-thinking").checked)),get("thinking-level")&&(get("thinking-level").value=i(n.thinking_level,
get("thinking-level").value||"high")),get("thinking-budget")&&(get("thinking-budget").value=i(n.thinking_budget,
get("thinking-budget").value||4096)),get("reasoning-effort")&&(get("reasoning-effort").value=i(n.reasoning_effort,
get("reasoning-effort").value||"medium")),get("enable-sys-prompt")&&(get("enable-sys-prompt").checked=
!!i(n.enable_system_prompt,get("enable-sys-prompt").checked)),get("enable-mcp")&&(get("enable-mcp").
checked=!!i(n.enable_mcp,get("enable-mcp").checked)),get("safety-setting")&&(get("safety-setting").value=
i(n.safety_setting,get("safety-setting").value||"default")),chatDefaultsLoaded=!0,typeof window.toggleOptions==
"function"&&window.toggleOptions(),typeof window.applyMathStepsChatDefaults=="function"&&window.applyMathStepsChatDefaults(
e,t),applyMcpPromptChipUi()}l(applyChatDefaults,"applyChatDefaults");function setEditUi(e){const t=get(
"edit-bar");t&&(e?(t.classList.remove("hidden"),t.classList.add("flex")):(t.classList.add("hidden"),
t.classList.remove("flex")),updatePromptPlaceholder(),syncCodingModeUi(codingModeEnabled,{persist:!1}))}
l(setEditUi,"setEditUi");const PROMPT_OPTION_INPUT_IDS={enable_search:"enable-search",gemini_free_tier:"\
enable-gemini-free-tier",gemini_flex:"enable-gemini-flex",enable_url_context:"enable-url-context",enable_maps:"\
enable-maps",enable_python:"enable-python",enable_file_creation:"enable-file-creation",enable_mcp:"e\
nable-mcp",enable_skills:"enable-skills",enable_thinking:"enable-thinking",thinking_level:"thinking-\
level",thinking_budget:"thinking-budget",reasoning_effort:"reasoning-effort",safety_setting:"safety-\
setting",enable_prompt_caching:"enable-prompt-cache",image_vision_model:"image-vision-model",tts_voice:"\
tts-voice",tts_voice_custom:"tts-voice-custom",tts_language:"tts-language",tts_speed:"tts-speed",image_size:"\
gpt-image-size",image_quality:"gpt-image-quality",image_complexity:"gpt-image-complexity",image_format:"\
gpt-image-format",image_compression:"gpt-image-compression",image_frame_count:"gpt-image-frame-count",
image_frame_duration_ms:"gpt-image-frame-duration",gemini_image_aspect:"gemini-image-aspect",gemini_image_size:"\
gemini-image-size",gemini_image_background:"gemini-image-background",gemini_image_format:"gemini-ima\
ge-format",gemini_image_task:"gemini-image-task",gemini_image_custom_size:"gemini-image-custom-size",
gemini_image_search:"gemini-image-search",gemini_person_generation:"gemini-image-person-generation",
grok_image_aspect:"grok-image-aspect",grok_image_resolution:"grok-image-resolution",grok_image_quality:"\
grok-image-quality",grok_image_format:"grok-image-format",grok_image_count:"grok-image-count",ideogram_operation:"\
ideogram-image-operation",ideogram_aspect:"ideogram-image-aspect",ideogram_resolution:"ideogram-imag\
e-resolution",ideogram_quality:"ideogram-image-quality",ideogram_speed:"ideogram-image-speed",ideogram_magic_prompt:"\
ideogram-image-magic",ideogram_style_type:"ideogram-image-style",ideogram_count:"ideogram-image-coun\
t",ideogram_seed:"ideogram-image-seed",xai_temperature:"xai-temperature",xai_top_p:"xai-top-p",xai_max_completion_tokens:"\
xai-max-completion-tokens",xai_seed:"xai-seed",xai_presence_penalty:"xai-presence-penalty",xai_frequency_penalty:"\
xai-frequency-penalty",xai_response_format:"xai-response-format",xai_tool_choice:"xai-tool-choice",xai_parallel_tool_calls:"\
xai-parallel-tool-calls",xai_logprobs:"xai-logprobs",xai_top_logprobs:"xai-top-logprobs",grok_video_duration:"\
grok-video-duration",grok_video_aspect:"grok-video-aspect",grok_video_resolution:"grok-video-resolut\
ion",gemini_video_duration:"gemini-video-duration",gemini_video_aspect:"gemini-video-aspect",gemini_video_resolution:"\
gemini-video-resolution",music_instrumental:"music-instrumental",ocr_table_format:"ocr-table-format",
ocr_extract_header:"ocr-extract-header",ocr_extract_footer:"ocr-extract-footer",ocr_include_blocks:"\
ocr-include-blocks",ocr_include_image_base64:"ocr-include-images",ocr_pages:"ocr-pages",tts_style:"t\
ts-style",ideogram_negative_prompt:"ideogram-image-negative",xai_stop:"xai-stop"};let promptSettingsBeforeEdit=null;
function capturePromptSettingsBeforeEdit(){var n,i;const e={};for(const[a,o]of Object.entries(PROMPT_OPTION_INPUT_IDS)){
const r=get(o);r&&(e[a]=r.type==="checkbox"?!!r.checked:r.value)}Object.assign(e,{canvas_mode:!!canvasModeEnabled,
coding_mode:!!codingModeEnabled,browser_fast_mode:!!browserFastModeEnabled,batch_mode:!!((n=get("ena\
ble-batch-mode"))!=null&&n.checked),math_steps:typeof window.collectMathStepsSendOption=="function"?
window.collectMathStepsSendOption():!1});const t=get("enable-sys-prompt");return{model:(i=get("model\
-select"))==null?void 0:i.value,prompt_options:e,modelChosenManually,visionModel:currentVisionModel,
mask:currentMaskImage,codingTarget:codingTargetSelection,systemPrompt:t?{checked:t.checked,restoreChecked:t.
dataset.restoreChecked}:null}}l(capturePromptSettingsBeforeEdit,"capturePromptSettingsBeforeEdit");function restorePromptSettingsBeforeEdit(e){
modelChosenManually=!1;try{restorePromptOptionsForEdit(e)}finally{modelChosenManually=e.modelChosenManually}
currentVisionModel=e.visionModel,currentMaskImage=e.mask,codingTargetSelection=e.codingTarget;const t=get(
"enable-sys-prompt");t&&e.systemPrompt&&(t.checked=e.systemPrompt.checked,e.systemPrompt.restoreChecked===
void 0?delete t.dataset.restoreChecked:t.dataset.restoreChecked=e.systemPrompt.restoreChecked,t.dispatchEvent(
new Event("change",{bubbles:!0}))),updateMaskPreview(),syncCodingModeUi(codingModeEnabled,{persist:!1}),
schedulePromptTokenEstimate(!0)}l(restorePromptSettingsBeforeEdit,"restorePromptSettingsBeforeEdit");
function cancelEdit(){const e=!!editingMessageId,t=promptSettingsBeforeEdit;promptSettingsBeforeEdit=
null,editingMessageId=null,currentParentId=currentLeafId||null;const n=get("prompt-input");n&&(n.value=
"",n.style.height="auto"),currentImageUrls=[],get("file-preview").classList.add("hidden"),get("file-\
input").value="",clearQuote(),setEditUi(!1),e&&t&&restorePromptSettingsBeforeEdit(t)}l(cancelEdit,"c\
ancelEdit");function restoreLatestPromptOptions(){if(editingMessageId||!currentLeafId||!allMessages.
length)return;const e=new Map(allMessages.map(n=>[String(n.id),n]));let t=e.get(String(currentLeafId));
for(;t&&t.role!=="user";)t=e.get(String(t.parent_id));t&&t.prompt_options&&restorePromptOptionsForEdit(
t)}l(restoreLatestPromptOptions,"restoreLatestPromptOptions");function restorePromptOptionsForEdit(e){
const t=e&&e.prompt_options;if(!modelChosenManually&&e.model&&get("model-select")&&get("model-select").
value!==e.model){const i=get("enable-prompt-cache");i&&(i.checked=!1),selectModelById(e.model)}if(!t||
typeof t!="object"||Array.isArray(t))return;const n=PROMPT_OPTION_INPUT_IDS;for(const[i,a]of Object.
entries(n)){if(!Object.prototype.hasOwnProperty.call(t,i)||i==="enable_prompt_caching"&&modelChosenManually)
continue;const o=get(a);o&&(o.type==="checkbox"?o.checked=!!t[i]:o.value=String(t[i]),i==="enable_pr\
ompt_caching"?updatePromptCacheUi():o.dispatchEvent(new Event("change",{bubbles:!0})))}if(Object.prototype.
hasOwnProperty.call(t,"image_vision_model")&&(currentVisionModel=t.image_vision_model),Object.prototype.
hasOwnProperty.call(t,"canvas_mode")&&syncCanvasModeUi(!!t.canvas_mode,{persist:!1}),Object.prototype.
hasOwnProperty.call(t,"math_steps")&&typeof window.setMathStepsEnabled=="function"&&window.setMathStepsEnabled(
!!t.math_steps,{persist:!1}),Object.prototype.hasOwnProperty.call(t,"coding_mode")&&syncCodingModeUi(
!!t.coding_mode,{persist:!1}),Object.prototype.hasOwnProperty.call(t,"browser_fast_mode")&&setBrowserFastModeEnabled(
!!t.browser_fast_mode),Object.prototype.hasOwnProperty.call(t,"batch_mode")){const i=get("enable-bat\
ch-mode");i&&(i.checked=!!t.batch_mode,i.dispatchEvent(new Event("change",{bubbles:!0})))}typeof window.
toggleOptions=="function"&&window.toggleOptions(),applyMcpPromptChipUi()}l(restorePromptOptionsForEdit,
"restorePromptOptionsForEdit");function beginEditMessage(e,t=!1){const n=messageStore[e];if(n==null)
return;(!editingMessageId||!promptSettingsBeforeEdit)&&(promptSettingsBeforeEdit=capturePromptSettingsBeforeEdit());
const i=get("prompt-input");i.value=n||"",i.focus(),i.style.height="auto",i.style.height=i.scrollHeight+
"px";const a=allMessages.find(d=>d.id==e),o=messageMeta[e]||{};restorePromptOptionsForEdit(a),currentMaskImage=
a&&a.prompt_options&&a.prompt_options.image_mask||o.image_mask||null,updateMaskPreview(),a?currentParentId=
a.parent_id===void 0?null:a.parent_id:o.parent_id!==void 0&&(currentParentId=o.parent_id),editingMessageId=
e,setEditUi(!0);const r=a?a.image_url:o.image_url;if(r)try{const d=JSON.parse(r);Array.isArray(d)&&d.
length?(currentImageUrls=d.map(m=>{let g="unknown",b=m;m&&typeof m=="object"&&(g=normalizeAttachmentSource(
m.source),b=m.filepath||m.path||m.url||m.file||"");const y=normalizeAttachmentPath(b);return y&&setAttachmentSourceForPath(
y,g),y}).filter(Boolean),get("file-preview").classList.remove("hidden"),get("file-name").innerText=`${currentImageUrls.
length} files ready`):(currentImageUrls=[],get("file-preview").classList.add("hidden"),get("file-inp\
ut").value="")}catch{currentImageUrls=[],get("file-preview").classList.add("hidden"),get("file-input").
value=""}else currentImageUrls=[],get("file-preview").classList.add("hidden"),get("file-input").value=
"";const c=a?a.quote_text:o.quote_text;c?(currentQuote=c,currentQuoteMessageId=null,renderQuoteBarContent(
currentQuote),get("quote-bar").classList.add("visible")):clearQuote(),schedulePromptTokenEstimate(!0),
t&&sendMessage()}l(beginEditMessage,"beginEditMessage");function playSendAnimation(){const e=get("se\
nd-btn");e&&(e.classList.remove("fly"),e.offsetWidth,e.classList.add("fly"))}l(playSendAnimation,"pl\
aySendAnimation");function setSendBtnToStopMode(){const e=get("send-btn");if(!e)return;e.onclick=stopGeneration,
isStopMode=!0,e.disabled=!1;const t=l(()=>{!e||!isStopMode||(e.classList.add("stop-mode"),e.innerHTML=
'<span style="font-size:20px;line-height:1;color:#fff;">\u25A0</span>',e.classList.add("btn-swap"),setTimeout(
()=>e.classList.remove("btn-swap"),300))},"applyStopUi");if(e.classList.contains("fly")){const n=l(i=>{
i.animationName==="sendBtnPop"&&(e.removeEventListener("animationend",n),t())},"onEnd");e.addEventListener(
"animationend",n),setTimeout(t,700)}else t()}l(setSendBtnToStopMode,"setSendBtnToStopMode");function setSendBtnToSendMode(){
const e=get("send-btn");e&&(e.classList.remove("stop-mode","fly","btn-swap"),e.innerHTML='<i class="\
fas fa-paper-plane"></i>',e.classList.add("btn-swap"),setTimeout(()=>e.classList.remove("btn-swap"),
300),e.onclick=sendMessage,isStopMode=!1)}l(setSendBtnToSendMode,"setSendBtnToSendMode");async function stopGeneration(){
if(window.Waifu2x&&typeof window.Waifu2x.isRunning=="function"&&window.Waifu2x.isRunning()){window.Waifu2x.
cancel(),setSendBtnToSendMode(),updateFilePreview();return}if(window.RealEsrgan&&typeof window.RealEsrgan.
isRunning=="function"&&window.RealEsrgan.isRunning()){window.RealEsrgan.cancel(),setSendBtnToSendMode(),
updateFilePreview();return}const e=currentThreadId!=null&&currentThreadId!==""?String(currentThreadId):
null,t=normalizeJobIdForUi(currentJobId),n=++manualStopSeq,i=captureStoppedPartialBubbleSnapshot(getActiveStreamingBubbleElement());
manualStopContext={seq:n,threadId:e,jobId:t,partialSnapshot:i},t&&suppressPendingJob(t),abortController&&
abortController.abort();try{if(t||e){const a={};t&&(a.job_id=t),e&&(a.thread_id=e);const r=await(await apiFetch(
"/api/stop_chat",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(a)})).
json().catch(()=>({})),c=normalizeJobIdForUi(r&&r.job_id);c&&(suppressPendingJob(c),manualStopContext&&
manualStopContext.seq===n&&(manualStopContext.jobId=c))}manualStopContext&&manualStopContext.seq===n&&
await syncThreadAfterAbortedStream(e,{retries:2,retryDelayMs:180,notifyOnFailure:!0})&&manualStopContext.
partialSnapshot&&appendStoppedPartialBubbleSnapshot(manualStopContext.partialSnapshot,e)}finally{manualStopContext&&
manualStopContext.seq===n&&(manualStopContext=null),setSendBtnToSendMode(),updateFilePreview()}}l(stopGeneration,
"stopGeneration");async function purgeCaches(){if("caches"in window){const e=await caches.keys();await Promise.
all(e.map(t=>caches.delete(t)))}if(navigator.serviceWorker){const e=await navigator.serviceWorker.getRegistrations();
await Promise.all(e.map(t=>t.unregister()))}}l(purgeCaches,"purgeCaches");const SW_CACHE_MODE_STORAGE_KEY="\
ai_sw_cache_mode_v2";async function applyCacheMode(e,t={}){if("serviceWorker"in navigator)if(e)try{await navigator.
serviceWorker.register(`/sw.js?v=${encodeURIComponent(appVersion)}`),localStorage.setItem(SW_CACHE_MODE_STORAGE_KEY,
"enabled")}catch{}else{const n=localStorage.getItem(SW_CACHE_MODE_STORAGE_KEY);(!!t.forceCleanup||n!==
"disabled")&&await purgeCaches(),localStorage.setItem(SW_CACHE_MODE_STORAGE_KEY,"disabled")}}l(applyCacheMode,
"applyCacheMode");function checkAndNotifyVersion(e){!e||!appVersion||e===appVersion||(localStorage.getItem(
"version_notified")||"")===e||(localStorage.setItem("app_version",e),syncVersionUpdateCachePreferenceUi(),
showModal("version-update-modal"))}l(checkAndNotifyVersion,"checkAndNotifyVersion");async function checkVersion(){
try{const e=await fetch("/api/version",{cache:"no-store"});if(!e.ok)return;const n=(await e.json()).
version||"",i=localStorage.getItem("app_version")||"";n&&!i&&localStorage.setItem("app_version",n),n&&
i&&n!==i&&(await purgeCaches(),checkAndNotifyVersion(n))}catch{}}l(checkVersion,"checkVersion");async function fetchChatStreamWithUnavailableRetry(e,t,n){
let i=0;for(;;){if(t.signal&&t.signal.aborted)throw new DOMException("Aborted","AbortError");try{const a=await apiFetch(
e,t),o=window.ConnectionMonitor.retryModeForResponse(a);let r=!1;if(a.status===425&&(r=(await a.clone().
json().catch(()=>({}))).code==="submission_in_progress"),!o&&!r)return window.ConnectionMonitor.markReachable(),
a;i+=1,o&&window.ConnectionMonitor.setUnavailable(o),updatePendingSkeletonStatus(n,o==="maintenance"?
"\u30E1\u30F3\u30C6\u30CA\u30F3\u30B9\u7D42\u4E86\u3092\u5F85\u3063\u3066\u3044\u307E\u3059...":"\u30B5\u30FC\u30D0\
\u30FC\u306E\u5FA9\u5E30\u3092\u5F85\u3063\u3066\u3044\u307E\u3059...",`\u9001\u4FE1\u5185\u5BB9\u3092\u4FDD\u6301\u3057\u3066\u81EA\u52D5\u518D\u8A66\u884C\u4E2D\uFF08${i}\
\u56DE\u76EE\uFF09`)}catch(a){if(t.signal&&t.signal.aborted||a.name==="AbortError")throw a;i+=1,window.
ConnectionMonitor.setUnavailable("offline"),updatePendingSkeletonStatus(n,"\u30A4\u30F3\u30BF\u30FC\u30CD\u30C3\u30C8\u63A5\u7D9A\u306E\u5FA9\u5E30\u3092\u5F85\u3063\u3066\u3044\u307E\u3059...",
`\u9001\u4FE1\u5185\u5BB9\u3092\u4FDD\u6301\u3057\u3066\u81EA\u52D5\u518D\u8A66\u884C\u4E2D\uFF08${i}\
\u56DE\u76EE\uFF09`)}await window.ConnectionMonitor.waitForRetry(t.signal)}}l(fetchChatStreamWithUnavailableRetry,
"fetchChatStreamWithUnavailableRetry");function createClientRequestId(){return window.crypto&&typeof window.
crypto.randomUUID=="function"?window.crypto.randomUUID():`req-${window.crypto&&typeof window.crypto.
getRandomValues=="function"?Array.from(window.crypto.getRandomValues(new Uint32Array(4))).map(t=>t.toString(
16)).join(""):`${Date.now().toString(16)}${Math.random().toString(16).slice(2)}`}`.slice(0,64)}l(createClientRequestId,
"createClientRequestId");async function reconnectPendingStreamUntilAvailable(e,t){const n=t!=null?String(
t):"",i=normalizeJobIdForUi(e&&e.job_id),a=i||`thread:${n}`;if(!n||pendingStreamReconnectJobs.has(a))
return;pendingStreamReconnectJobs.add(a);const o=new AbortController;let r=!1;abortController=o,currentJobId=
i,setSendBtnToStopMode();try{for(;!o.signal.aborted;){if(String(currentThreadId||"")!==n||i&&isPendingJobSuppressed(
i))return;const c=getActiveStreamingBubbleElement();if(updatePendingSkeletonStatus(c,"\u30B5\u30FC\u30D0\u30FC\u3078\u306E\u518D\u63A5\u7D9A\u3092\u5F85\u3063\u3066\u3044\
\u307E\u3059...","\u56DE\u7B54\u51E6\u7406\u306F\u30D0\u30C3\u30AF\u30B0\u30E9\u30A6\u30F3\u30C9\u3067\u7D99\u7D9A\u3057\u3066\u3044\u307E\u3059"),
await window.ConnectionMonitor.waitForRetry(o.signal),!await loadMessages(n,{preserveDraft:!0,silent:!0,
skipHistory:!0})){window.ConnectionMonitor.probeNow();continue}const m=currentThreadPending;m&&m.job_id&&
!isPendingJobSuppressed(m.job_id)?(abortController===o&&(abortController=null),r=!0,m.pendingStartedAt=
e.pendingStartedAt,resumePendingStream(m)):window.ConnectionMonitor.markReachable();return}}catch(c){
c.name!=="AbortError"&&sendClientDebugLog("error",`Stream reconnect failed: ${c.message}`)}finally{pendingStreamReconnectJobs.
delete(a),abortController===o&&(abortController=null),r||(currentJobId=null,setSendBtnToSendMode(),updateFilePreview())}}
l(reconnectPendingStreamUntilAvailable,"reconnectPendingStreamUntilAvailable"),window.initTurnstileWidget=
()=>{if(!botConfig||!botConfig.turnstileSiteKey||!window.turnstile||turnstileWidgetId!==null)return;
const e=document.getElementById("turnstile-container");e&&(e.classList.remove("hidden"),turnstileWidgetId=
window.turnstile.render(e,{sitekey:botConfig.turnstileSiteKey,size:"compact",appearance:"interaction\
-only",callback:l(t=>{turnstileToken=t,turnstilePending=!1,verifyTurnstileOnServer(t)},"callback"),"\
expired-callback":l(()=>{turnstileToken=null,turnstilePending=!1},"expired-callback"),"error-callbac\
k":l(()=>{turnstileToken=null,turnstilePending=!1},"error-callback")}),isBotDetectionActive()&&runBotDetectionGate())};
async function getTurnstileToken(e=1500){if(!botConfig||!botConfig.turnstileSiteKey)return null;if(turnstileToken)
return turnstileToken;if(!window.turnstile)return null;if(botDetectionOverlayShown&&botDetectionDialogWidgetId!==
null)return turnstilePending=!0,await new Promise(n=>{const i=turnstileToken,a=setTimeout(()=>n(null),
Math.max(500,Number(e)||1500)),o=setInterval(()=>{turnstileToken&&turnstileToken!==i&&(clearTimeout(
a),clearInterval(o),n(turnstileToken))},50)});if(turnstileWidgetId===null)return null;const t=document.
getElementById("turnstile-container");return t&&t.classList.remove("hidden"),turnstilePending=!0,await new Promise(
n=>{const i=turnstileToken,a=setTimeout(()=>n(null),Math.max(500,Number(e)||1500));try{window.turnstile.
execute(turnstileWidgetId)}catch{clearTimeout(a),n(null);return}const o=setInterval(()=>{turnstileToken&&
turnstileToken!==i&&(clearTimeout(a),clearInterval(o),verifyTurnstileOnServer(turnstileToken),n(turnstileToken))},
50)})}l(getTurnstileToken,"getTurnstileToken");function resetTurnstileToken(){if(turnstileToken=null,
turnstilePending=!1,window.turnstile&&turnstileWidgetId!==null)try{window.turnstile.reset(turnstileWidgetId)}catch{}
if(window.turnstile&&botDetectionDialogWidgetId!==null)try{window.turnstile.reset(botDetectionDialogWidgetId)}catch{}}
l(resetTurnstileToken,"resetTurnstileToken");function isBotDetectionActive(){return!!(botConfig&&botConfig.
globalEnabled&&botConfig.accountEnabled&&!isAdminUser&&botConfig.turnstileSiteKey)}l(isBotDetectionActive,
"isBotDetectionActive");function renderBotDetectionDialogWidget(){if(botDetectionDialogWidgetId!==null||
!botConfig||!botConfig.turnstileSiteKey)return;const e=document.getElementById("bot-detection-widget\
-box");if(e){if(!window.turnstile){setTimeout(renderBotDetectionDialogWidget,250);return}try{botDetectionDialogWidgetId=
window.turnstile.render(e,{sitekey:botConfig.turnstileSiteKey,theme:"dark",size:"flexible",callback:l(
t=>{turnstileToken=t,turnstilePending=!1,verifyTurnstileOnServer(t,!0,!0)},"callback"),"expired-call\
back":l(()=>{if(turnstileToken=null,turnstilePending=!1,botDetectionDialogWidgetId!==null)try{window.
turnstile.reset(botDetectionDialogWidgetId)}catch{}},"expired-callback"),"error-callback":l(()=>{if(turnstileToken=
null,turnstilePending=!1,botDetectionDialogWidgetId!==null)try{window.turnstile.reset(botDetectionDialogWidgetId)}catch{}},
"error-callback")})}catch(t){console.error("bot-detection dialog widget error",t)}}}l(renderBotDetectionDialogWidget,
"renderBotDetectionDialogWidget");function showBotDetectionOverlay(e=""){let t=document.getElementById(
"bot-detection-overlay");if(t)t.style.display="flex";else{t=document.createElement("div"),t.id="bot-\
detection-overlay",t.style.cssText="position:fixed;inset:0;z-index:2147483000;background:rgba(3,7,18\
,0.92);display:flex;flex-direction:column;align-items:center;justify-content:center;padding:24px;";const i=document.
createElement("div");i.style.cssText="max-width:420px;width:100%;background:#0f172a;border:1px solid\
 #334155;border-radius:12px;padding:24px;text-align:center;box-shadow:0 10px 40px rgba(0,0,0,.5);dis\
play:flex;flex-direction:column;align-items:stretch;gap:12px;";const a=document.createElement("div");
a.id="bot-detection-overlay-title",a.style.cssText="font-weight:700;font-size:15px;color:#f1f5f9;",a.
textContent=e||"\u5B89\u5168\u6027\u306E\u78BA\u8A8D\u4E2D...";const o=document.createElement("div");
o.style.cssText="font-size:12px;color:#94a3b8;line-height:1.6;",o.textContent="\u81EA\u52D5\u30A2\u30AF\u30BB\u30B9\u9632\u6B62\u306E\u305F\u3081\u3001\u78BA\u8A8D\u3092\u5B8C\u4E86\u3057\u3066\u304F\u3060\
\u3055\u3044\u3002";const r=document.createElement("div");r.id="bot-detection-widget-box",r.style.cssText=
"margin-top:8px;min-height:65px;display:flex;justify-content:center;",i.appendChild(a),i.appendChild(
o),i.appendChild(r),t.appendChild(i),document.body.appendChild(t)}const n=document.getElementById("b\
ot-detection-overlay-title");e&&n&&(n.textContent=e),botDetectionOverlayShown=!0,renderBotDetectionDialogWidget()}
l(showBotDetectionOverlay,"showBotDetectionOverlay");function hideBotDetectionOverlay(){if(botDetectionOverlayShown=
!1,botDetectionDialogWidgetId!==null){try{window.turnstile.remove(botDetectionDialogWidgetId)}catch{}
botDetectionDialogWidgetId=null}const e=document.getElementById("bot-detection-widget-box");e&&e.replaceChildren();
const t=document.getElementById("bot-detection-overlay");t&&t.remove()}l(hideBotDetectionOverlay,"hi\
deBotDetectionOverlay");let botLockOverlay=null,botLockTimer=null;function showBotLockOverlay(e="\u9001\u4FE1\u64CD\
\u4F5C\u304C\u901F\u3059\u304E\u308B\u305F\u3081\u3001\u4E00\u6642\u7684\u306B\u30ED\u30C3\u30AF\u3057\u3066\u3044\u307E\u3059\u3002",t=600){
hideBotDetectionOverlay();let n=document.getElementById("bot-lock-overlay");if(n){n.style.display="f\
lex";const i=document.getElementById("bot-lock-overlay-message");i&&e&&(i.textContent=e)}else{n=document.
createElement("div"),n.id="bot-lock-overlay",n.style.cssText="position:fixed;inset:0;z-index:2147483\
000;background:rgba(3,7,18,0.94);display:flex;flex-direction:column;align-items:center;justify-conte\
nt:center;padding:24px;";const i=document.createElement("div");i.style.cssText="max-width:440px;widt\
h:100%;background:#0f172a;border:1px solid #f59e0b;border-radius:12px;padding:24px;text-align:center\
;box-shadow:0 10px 40px rgba(0,0,0,.5);display:flex;flex-direction:column;align-items:center;gap:12p\
x;";const a=document.createElement("div");a.style.cssText="font-size:26px;color:#fbbf24;",a.innerHTML=
'<i class="fas fa-lock"></i>';const o=document.createElement("div");o.id="bot-lock-overlay-title",o.
style.cssText="font-weight:700;font-size:16px;color:#fbbf24;",o.textContent="\u30A2\u30AB\u30A6\u30F3\u30C8\u304C\u4E00\u6642\u7684\u306B\u30ED\u30C3\u30AF\u3055\u308C\u307E\u3057\u305F";
const r=document.createElement("div");r.id="bot-lock-overlay-message",r.style.cssText="font-size:13p\
x;color:#f1f5f9;line-height:1.7;",r.textContent=e;const c=document.createElement("div");c.id="bot-lo\
ck-overlay-timer",c.style.cssText="font-size:12px;color:#94a3b8;margin-top:2px;";const d=document.createElement(
"div");d.style.cssText="font-size:11px;color:#94a3b8;line-height:1.6;",d.textContent="\u30ED\u30C3\u30AF\u89E3\u9664\u307E\u3067\u3057\u3070\u3089\u304F\u304A\u5F85\u3061\
\u304F\u3060\u3055\u3044\u3002\u540C\u3058\u64CD\u4F5C\u3092\u7E70\u308A\u8FD4\u3059\u3068BAN\u3055\u308C\u308B\u5834\u5408\u304C\u3042\u308A\u307E\u3059\u3002",
i.appendChild(a),i.appendChild(o),i.appendChild(r),i.appendChild(c),i.appendChild(d),n.appendChild(i),
document.body.appendChild(n)}return botLockOverlay=n,updateBotLockTimer(t),n}l(showBotLockOverlay,"s\
howBotLockOverlay");function updateBotLockTimer(e){botLockTimer&&(clearInterval(botLockTimer),botLockTimer=
null);const t=document.getElementById("bot-lock-overlay-timer");if(!t)return;const n=l(()=>{const i=Math.
max(0,Math.round(Number(e)||0)),a=Math.floor(i/60),o=String(i%60).padStart(2,"0");t.textContent=`\u30ED\u30C3\u30AF\
\u89E3\u9664\u307E\u3067: ${a}:${o}`},"render");n(),botLockTimer=setInterval(()=>{e-=1,n(),e<=0&&(botLockTimer&&
(clearInterval(botLockTimer),botLockTimer=null),location.reload())},1e3)}l(updateBotLockTimer,"updat\
eBotLockTimer");function hideBotLockOverlay(){botLockTimer&&(clearInterval(botLockTimer),botLockTimer=
null);const e=document.getElementById("bot-lock-overlay");e&&e.remove(),botLockOverlay=null}l(hideBotLockOverlay,
"hideBotLockOverlay");async function applyBotLockFromServer(e){if(isAdminUser)return!0;let t=600;try{
const n=await apiFetch("/api/bot/lock",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.
stringify({reason:e||""})});if(n.status===403){let a=null;try{a=await n.json()}catch{}if(a&&a.error===
"banned")return showToast("\u30ED\u30C3\u30AF\u304C\u7E70\u308A\u8FD4\u3055\u308C\u305F\u305F\u3081BAN\u3055\u308C\u307E\u3057\u305F\u3002",
"error",!0),setTimeout(()=>{location.href="/banned"},800),!1}const i=await n.json().catch(()=>({}));
if(i&&(i.status==="skipped"||i.skipped))return!0;i&&typeof i.remaining_seconds=="number"&&(t=i.remaining_seconds)}catch{}
return showBotLockOverlay(e||"\u9001\u4FE1\u64CD\u4F5C\u304C\u901F\u3059\u304E\u308B\u305F\u3081\u3001\u4E00\u6642\u7684\u306B\u30ED\u30C3\u30AF\u3057\u3066\u3044\u307E\u3059\u3002",
t),!1}l(applyBotLockFromServer,"applyBotLockFromServer");const runBotDetectionGate=l(()=>botDetectionVerified||
!isBotDetectionActive()?Promise.resolve(!0):botDetectionGatePromise||(botDetectionGatePromise=(async()=>{
let e=0;for(;!botDetectionVerified;){if(!botDetectionOverlayShown){if(!window.__turnstileApiLoaded||
turnstileWidgetId===null){await new Promise(a=>setTimeout(a,1e3));continue}const n=await getTurnstileToken(
8e3);if(n&&await verifyTurnstileOnServer(n,!0,!1))break;e+=1;let i=!1;try{i=!!(botTelemetry&&botTelemetry.
looksSuspicious&&botTelemetry.looksSuspicious())}catch{}(e>=2||i)&&showBotDetectionOverlay();continue}
const t=await getTurnstileToken(25e3);if(t&&await verifyTurnstileOnServer(t,!0,!0))break;try{botTelemetry.
send(!0,{forceReport:!0})}catch{}await new Promise(n=>setTimeout(n,5e3))}return hideBotDetectionOverlay(),
!0})().finally(()=>{botDetectionGatePromise=null}),botDetectionGatePromise),"runBotDetectionGate");function registerSendButtonSpam(){
const e=performance.now();return sendButtonSpamTimestamps.push(e),sendButtonSpamTimestamps=sendButtonSpamTimestamps.
filter(t=>e-t<=3e3),sendButtonSpamTimestamps.length}l(registerSendButtonSpam,"registerSendButtonSpam");
function resetSendButtonSpam(){sendButtonSpamTimestamps=[]}l(resetSendButtonSpam,"resetSendButtonSpa\
m");async function runSendSpamVerification(){return isBotDetectionActive()?await applyBotLockFromServer(
"\u9001\u4FE1\u64CD\u4F5C\u304C\u901F\u3059\u304E\u308B\u305F\u3081\u3001\u4E00\u6642\u7684\u306B\u30ED\u30C3\u30AF\u3057\u3066\u3044\u307E\u3059\u3002"):
!0}l(runSendSpamVerification,"runSendSpamVerification");let turnstileServerVerifiedAt=0,turnstileVerifyInFlight=null,
turnstileVerifyInFlightToken=null,turnstileLastSubmittedToken=null;async function verifyTurnstileOnServer(e,t=!1,n=null){
if(!e||!isBotDetectionActive()||botDetectionVerified)return!0;n===null&&(n=botDetectionOverlayShown);
const i=Date.now();if(!t&&i-turnstileServerVerifiedAt<60*1e3)return!0;if(turnstileVerifyInFlight&&turnstileVerifyInFlightToken===
e)return turnstileVerifyInFlight;if(turnstileLastSubmittedToken===e&&!t)return!!botDetectionVerified;
if(turnstileLastSubmittedToken===e)return turnstileVerifyInFlight&&turnstileVerifyInFlightToken===e?
turnstileVerifyInFlight:!!botDetectionVerified;turnstileLastSubmittedToken=e,turnstileVerifyInFlightToken=
e;const a=!!n;return turnstileVerifyInFlight=(async()=>{try{return(await apiFetch("/api/bot/turnstil\
e-verify",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({turnstile_token:e,
challenged:a})})).ok?(turnstileServerVerifiedAt=Date.now(),botDetectionVerified=!0,hideBotDetectionOverlay(),
!0):!1}catch{return!1}finally{turnstileVerifyInFlightToken===e&&(turnstileVerifyInFlight=null,turnstileVerifyInFlightToken=
null)}})(),turnstileVerifyInFlight}l(verifyTurnstileOnServer,"verifyTurnstileOnServer");function botTurnstileTokenForRequest(){
return isBotDetectionActive()?turnstileToken:null}l(botTurnstileTokenForRequest,"botTurnstileTokenFo\
rRequest");const botTelemetry=(()=>{const e={enabled:!1,windowStart:performance.now(),lastSend:0,clicks:0,
keys:0,moves:0,fastClicks:0,fastKeys:0,untrustedInput:!1,clickTimes:[],keyTimes:[],clickIntervals:[],
lastClickTs:0,lastKeyTs:0,lastMove:null,speedMax:0,speedSum:0,speedSamples:0,lastMoveSample:0},t=l(()=>{
e.enabled=!!(botConfig&&botConfig.globalEnabled&&botConfig.accountEnabled&&!isAdminUser)},"refreshEn\
abled"),n=l(()=>{e.windowStart=performance.now(),e.clicks=0,e.keys=0,e.moves=0,e.fastClicks=0,e.fastKeys=
0,e.untrustedInput=!1,e.clickTimes=[],e.keyTimes=[],e.clickIntervals=[],e.speedMax=0,e.speedSum=0,e.
speedSamples=0},"resetWindow"),i=l(y=>{const w=y&&y.target;return!w||typeof w.closest!="function"?!1:
!!w.closest("[data-bot-ignore-click], #new-chat-btn, #mobile-new-chat-btn, #bot-detection-overlay")},
"isControlClick"),a=l(y=>{if(i(y))return;if(y&&y.isTrusted===!1){e.untrustedInput=!0,m(!0);return}const w=performance.
now();if(e.clicks+=1,e.lastClickTs){const x=w-e.lastClickTs;e.clickIntervals.push(x),e.clickIntervals.
length>10&&e.clickIntervals.shift(),x<120&&(e.fastClicks+=1)}e.lastClickTs=w,e.clickTimes.push(w),e.
clickTimes=e.clickTimes.filter(x=>w-x<=2e3),e.fastClicks>=4&&m(!0)},"recordClick"),o=l(y=>{if(y&&y.isTrusted===
!1){e.untrustedInput=!0,m(!0);return}const w=performance.now();e.keys+=1,e.lastKeyTs&&w-e.lastKeyTs<
50&&(e.fastKeys+=1),e.lastKeyTs=w,e.keyTimes.push(w),e.keyTimes=e.keyTimes.filter(x=>w-x<=2e3)},"rec\
ordKey"),r=l(y=>{const w=performance.now();if(!(w-e.lastMoveSample<80)){if(e.lastMoveSample=w,e.moves+=
1,e.lastMove){const x=y.clientX-e.lastMove.x,k=y.clientY-e.lastMove.y,C=w-e.lastMove.t;if(C>0){const S=Math.
sqrt(x*x+k*k)/(C/1e3);e.speedMax=Math.max(e.speedMax,S),e.speedSum+=S,e.speedSamples+=1}}e.lastMove=
{x:y.clientX,y:y.clientY,t:w}}},"recordMove"),c=l(()=>{const y=Math.max(1,performance.now()-e.windowStart),
w=e.clickTimes.length,x=e.keyTimes.length,k=e.speedSamples?e.speedSum/e.speedSamples:0;let C=0,S=1;if(e.
clickIntervals.length>=3){const $=e.clickIntervals.reduce((D,V)=>D+V,0)/e.clickIntervals.length,R=e.
clickIntervals.reduce((D,V)=>D+Math.pow(V-$,2),0)/e.clickIntervals.length;C=$,S=$>0?Math.sqrt(R)/$:1}
return{window_ms:Math.round(y),clicks:e.clicks,keys:e.keys,moves:e.moves,fast_clicks:e.fastClicks,fast_keys:e.
fastKeys,untrusted_input:!!e.untrustedInput,click_burst:w,key_burst:x,avg_click_ms:C,click_cv:S,event_rate:(e.
clicks+e.keys+e.moves)/(y/1e3),pointer_speed_max:e.speedMax,pointer_speed_avg:k}},"computeStats"),d=l(
y=>y.fast_clicks>=4||y.fast_keys>=8||y.click_burst>=8||y.key_burst>=14||y.event_rate>=20||y.avg_click_ms>
0&&y.avg_click_ms<160&&y.click_cv<.08,"isSuspicious"),m=l(async(y=!1,w={})=>{if(!e.enabled)return;const x=performance.
now();if(!y&&x-e.lastSend<3e3)return;e.lastSend=x;const k=c();if(!(!w.forceReport&&k.clicks+k.keys+k.
moves===0&&!k.untrusted_input)&&!(!y&&!k.untrusted_input&&!d(k))){k.turnstile_token=await getTurnstileToken(),
botConfig&&botConfig.turnstileSiteKey&&!k.turnstile_token&&!botDetectionVerified&&botDetectionOverlayShown&&
(k.turnstile_failed=!0,k.challenged=!0);try{const C=await apiFetch("/api/bot-telemetry",{method:"POS\
T",headers:{"Content-Type":"application/json"},body:JSON.stringify(k)});if(C.status===403){let S=null;
try{S=await C.json()}catch{}if(S&&S.error==="banned"){showToast("\u30DC\u30C3\u30C8\u5224\u5B9A\u306B\u3088\u308ABAN\u3055\u308C\u307E\u3057\u305F\u3002",
"error",!0),setTimeout(()=>{location.href="/banned"},800);return}}}catch{}resetTurnstileToken(),n()}},
"send");return{start:l(()=>{t(),e.enabled&&(typeof window.PointerEvent!="undefined"?document.addEventListener(
"pointerdown",a,!0):document.addEventListener("click",a,!0),document.addEventListener("keydown",o,!0),
document.addEventListener("wheel",()=>{e.moves+=1},{passive:!0}),document.addEventListener("mousemov\
e",r,!0),setInterval(()=>m(!1),4e3))},"start"),refreshEnabled:t,send:m,looksSuspicious:l(()=>{if(!e.
enabled)return!1;const y=c();return d(y)},"looksSuspicious")}})();function openFileViewer(e,t=""){if(!e)
return;const n=(t||e).split(".").pop().toLowerCase(),i=["png","jpg","jpeg","webp","gif"],a=["mp4","m\
ov","mkv","avi","m4v","webm"],o=["mp3","wav","m4a","ogg","flac"],r=["pdf","txt","md","csv","log","js\
on","docx"];if(i.includes(n)){openImageViewer(e);return}const c=get("file-viewer"),d=get("file-viewe\
r-body"),m=get("file-viewer-title");if(!(!c||!d||!m)){if(m.textContent=t||"File Preview",d.replaceChildren(),
a.includes(n)){const g=document.createElement("video");g.src=String(e),g.controls=!0,g.playsInline=!0,
g.preload="metadata",d.appendChild(g)}else if(o.includes(n)){const g=document.createElement("audio");
g.src=String(e),g.controls=!0,d.appendChild(g)}else if(r.includes(n)){const g=document.createElement(
"iframe");g.src=String(e),g.setAttribute("sandbox",""),g.referrerPolicy="no-referrer",d.appendChild(
g)}else{const g=document.createElement("div");g.className="fallback",g.appendChild(document.createTextNode(
"\u3053\u306E\u5F62\u5F0F\u306F\u30D7\u30EC\u30D3\u30E5\u30FC\u3067\u304D\u307E\u305B\u3093\u3002"));
const b=document.createElement("div");b.className="mt-3 flex justify-center gap-2";const y=document.
createElement("a");y.href=String(e),y.download="",y.className="px-3 py-1 bg-gray-800 text-white roun\
ded text-xs border border-gray-700",y.textContent="\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9";const w=document.
createElement("a");w.href=String(e),w.target="_blank",w.rel="noopener noreferrer",w.className=y.className,
w.textContent="\u65B0\u3057\u3044\u30BF\u30D6\u3067\u958B\u304F",b.append(y,w),g.appendChild(b),d.appendChild(
g)}c.classList.add("visible")}}l(openFileViewer,"openFileViewer");function closeFileViewer(){const e=get(
"file-viewer"),t=get("file-viewer-body");!e||!t||(t.innerHTML="",e.classList.remove("visible"))}l(closeFileViewer,
"closeFileViewer"),window.showToast=showToast;function showToast(e,t="error",n=!1,i=null){const a=get(
"toast-stack");if(!a)return;for(;a.children.length>=3;)a.removeChild(a.firstChild);const o=document.
createElement("div");return o.className=`toast ${t}${i?" toast-clickable":""}`,o.innerHTML=`<i class\
="fas ${t==="error"?"fa-triangle-exclamation":"fa-circle-info"}"></i><span class="flex-1">${escapeHtml(
e)}</span><button aria-label="close"><i class="fas fa-times"></i></button>`,o.querySelector("button").
onclick=r=>{r.stopPropagation(),o.remove()},i&&o.addEventListener("click",i),a.appendChild(o),n||setTimeout(
()=>{o.parentNode&&o.remove()},7e3),o}l(showToast,"showToast");function showProgressToast(e,t="info"){
const n=get("toast-stack");if(!n)return null;for(;n.children.length>=3;)n.removeChild(n.firstChild);
const i=document.createElement("div");return i.className=`toast ${t} flex-col !items-start min-w-[24\
0px]`,i.innerHTML=`
                <div class="flex items-center gap-2 w-full">
                    <i class="fas ${t==="error"?"fa-triangle-exclamation":"fa-circle-info"}"></i>
                    <span class="flex-1 font-bold">${escapeHtml(e)}</span>
                    <button aria-label="close" class="ml-auto opacity-50 hover:opacity-100"><i class\
="fas fa-times"></i></button>
                </div>
                <div class="w-full bg-white/10 h-1.5 rounded-full mt-2.5 overflow-hidden">
                    <div class="progress-bar h-full bg-blue-500 transition-all duration-300 shadow-[\
0_0_8px_rgba(59,130,246,0.5)]" style="width: 0%"></div>
                </div>
                <div class="w-full text-[10px] text-right mt-1.5 opacity-70 font-mono progress-text"\
>0%</div>
            `,i.querySelector("button").onclick=()=>i.remove(),n.appendChild(i),{update:l(a=>{const o=i.
querySelector(".progress-bar"),r=i.querySelector(".progress-text");o&&(o.style.width=`${Math.min(100,
Math.max(0,a))}%`),r&&(r.innerText=`${Math.round(a)}%`)},"update"),remove:l(()=>{i.parentNode&&i.remove()},
"remove")}}l(showProgressToast,"showProgressToast"),window.showTopProgress=l(function(t=""){const n=get(
"global-top-progress");n&&n.parentNode&&n.parentNode.removeChild(n);const i=document.createElement("\
div");i.id="global-top-progress",i.setAttribute("role","progressbar"),i.setAttribute("aria-valuemin",
"0"),i.setAttribute("aria-valuemax","100"),i.style.cssText="position:fixed;top:0;left:0;right:0;z-in\
dex:10000;pointer-events:none;",i.innerHTML=`
                <div style="height:4px;width:100%;background:rgba(23,37,84,0.75);overflow:hidden">
                    <div class="top-progress-fill" style="height:100%;width:0%;background:#3b82f6;tr\
ansition:width 0.3s ease"></div>
                </div>
                <div style="display:flex;justify-content:center">
                    <div style="margin-top:4px;border-radius:0 0 4px 4px;background:rgba(17,24,39,0.\
92);border:1px solid rgba(59,130,246,0.4);border-top:0;padding:2px 8px;font-size:10px;line-height:1.\
4;color:#dbeafe;box-shadow:0 2px 6px rgba(0,0,0,0.35);display:flex;align-items:center;gap:6px">
                        <span class="top-progress-text"></span><span class="top-progress-percent" st\
yle="font-family:ui-monospace,monospace"></span>
                    </div>
                </div>`,document.body.appendChild(i);const a=i.querySelector(".top-progress-fill"),o=i.
querySelector(".top-progress-text"),r=i.querySelector(".top-progress-percent");let c=0,d=null;const m=l(
(y,w)=>{c=Math.max(0,Math.min(100,y)),a&&(a.style.width=`${c}%`),o&&typeof w=="string"&&(o.textContent=
w),r&&(r.textContent=`${Math.round(c)}%`),i.setAttribute("aria-valuenow",String(Math.round(c))),o&&i.
setAttribute("aria-valuetext",`${o.textContent} ${Math.round(c)}%`.trim())},"render"),g=l(()=>{d&&(clearInterval(
d),d=null)},"stop"),b=l(y=>{setTimeout(()=>{i.parentNode&&i.parentNode.removeChild(i)},y)},"removeLa\
ter");return m(0,t),{set(y,w){g(),m(y,w)},ramp(y,w){g(),typeof w=="string"&&o&&(o.textContent=w),d=setInterval(
()=>{if(c>=y){g();return}m(c+Math.max(.5,(y-c)*.08))},180)},done(y="\u5B8C\u4E86\u3057\u307E\u3057\u305F"){
g(),m(100,y),b(900)},fail(y="\u5931\u6557\u3057\u307E\u3057\u305F"){g(),m(100,y),a&&(a.style.background=
"#ef4444"),b(3200)}}},"showTopProgress");let activeSettingsTab="general";const TAB_LABELS={general:"\
\u4E00\u822C",api:"API\u30AD\u30FC",prompt:"\u30D7\u30ED\u30F3\u30D7\u30C8",display:"\u8868\u793A",data:"\
\u30C7\u30FC\u30BF",usage:"\u8CBB\u7528",account:"\u30A2\u30AB\u30A6\u30F3\u30C8",security:"\u30BB\u30AD\u30E5\u30EA\u30C6\u30A3",
"2fa":"2\u8981\u7D20\u8A8D\u8A3C",feedback:"\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF",mcp:"MCP"},ALL_TABS=[
"general","api","prompt","display","data","usage","account","security","2fa","feedback","mcp"];function getSectionHeading(e){
const t=e.querySelector("h3");if(t)return t.textContent.trim();const n=e.querySelector(".font-bold");
if(n&&!n.querySelector("input")&&!n.querySelector("select"))return n.textContent.trim();const i=e.querySelector(
"label");if(i){const a=i.textContent.trim().replace(/[：:].*$/,"").trim();if(a)return a}return""}l(
getSectionHeading,"getSectionHeading");function getSectionSnippet(e,t){const n=e.textContent,a=n.toLowerCase().
indexOf(t.toLowerCase());if(a===-1)return"";const o=Math.max(0,a-25),r=Math.min(n.length,a+t.length+
35);let c=n.substring(o,r).replace(/\s+/g," ").trim();return o>0&&(c="\u2026"+c),r<n.length&&(c=c+"\u2026"),
c}l(getSectionSnippet,"getSectionSnippet");function removeSearchOverlays(){ALL_TABS.forEach(e=>{const t=get(
"tab-"+e);if(!t)return;const n=t.querySelector(".settings-search-overlay");n&&n.remove(),Array.from(
t.children).forEach(i=>{i.classList.contains("settings-no-results")||(i.style.display="")})})}l(removeSearchOverlays,
"removeSearchOverlays");function filterSettings(){const e=get("settings-search");if(!e)return;const t=e.
value.trim().toLowerCase(),n=get("settings-search-clear");if(n&&n.classList.toggle("hidden",!t),removeSearchOverlays(),
!t){ALL_TABS.forEach(c=>{const d=get("btn-tab-"+c);if(d){const g=d.querySelector(".settings-search-b\
adge");g&&g.remove()}const m=get("tab-"+c);m&&m.classList.toggle("hidden",c!==activeSettingsTab)});return}
let i=[];ALL_TABS.forEach(c=>{const d=get("tab-"+c);d&&(d.classList.add("hidden"),Array.from(d.children).
forEach(m=>{if(!(m.classList.contains("settings-no-results")||m.classList.contains("settings-search-\
overlay"))&&m.textContent.toLowerCase().includes(t)){const g=getSectionHeading(m)||c,b=getSectionSnippet(
m,t);i.push({tabId:c,title:g,snippet:b,element:m})}}))});let a=activeSettingsTab;if(!i.some(c=>c.tabId===
a)){const c=i.find(d=>d.tabId);c&&(a=c.tabId)}const o=get("tab-"+a);if(!o)return;o.classList.remove(
"hidden"),Array.from(o.children).forEach(c=>{c.classList.contains("settings-no-results")||c.classList.
contains("settings-search-overlay")||(c.style.display="none")});const r=document.createElement("div");
if(r.className="settings-search-overlay",i.length===0){const c=document.createElement("div");c.className=
"settings-empty-state",c.innerHTML='<div class="settings-empty-icon"><i class="fas fa-search"></i></\
div><div class="settings-empty-title">\u4E00\u81F4\u3059\u308B\u8A2D\u5B9A\u306F\u3042\u308A\u307E\u305B\u3093</div>';
const d=document.createElement("div");d.className="settings-empty-sub",d.textContent="\u300C"+t+"\u300D\u306B\u4E00\
\u81F4\u3059\u308B\u8A2D\u5B9A\u9805\u76EE\u306F\u3042\u308A\u307E\u305B\u3093\u3002",c.appendChild(
d),r.appendChild(c)}else{const c=document.createElement("div");c.className="settings-search-count",c.
textContent=i.length+"\u4EF6\u306E\u4E00\u81F4",r.appendChild(c);let d=null;i.forEach((m,g)=>{if(m.tabId!==
d){if(d!==null){const C=document.createElement("div");C.className="border-t border-gray-700/50 my-1.\
5",r.appendChild(C)}if(m.tabId!==a){const C=document.createElement("div");C.className="text-[10px] t\
ext-gray-500 px-1 pb-1 font-bold",C.textContent="\u25BC "+(TAB_LABELS[m.tabId]||m.tabId),r.appendChild(
C)}d=m.tabId}const b=document.createElement("div");b.className="settings-search-result-item flex ite\
ms-start gap-2.5 px-3 py-2.5 rounded-lg cursor-pointer transition-all duration-150",b.style.animation=
"fadeIn 0.28s cubic-bezier(0.22, 1, 0.36, 1) both",b.style.animationDelay=g*30+"ms";const y=document.
createElement("span");y.className="settings-result-tab-badge shrink-0 mt-0.5",y.textContent=TAB_LABELS[m.
tabId]||m.tabId;const w=document.createElement("div");w.className="min-w-0 flex-1";const x=document.
createElement("div");x.className="text-sm font-bold text-white truncate",x.textContent=m.title;const k=document.
createElement("div");k.className="text-[11px] text-gray-400 truncate mt-0.5",k.textContent=m.snippet,
w.appendChild(x),w.appendChild(k),b.appendChild(y),b.appendChild(w),b.addEventListener("click",()=>jumpToSetting(
m.tabId,m.element)),r.appendChild(b)})}o.insertBefore(r,o.firstChild)}l(filterSettings,"filterSettin\
gs");function jumpToSetting(e,t){const n=get("settings-search");n&&(n.value=""),removeSearchOverlays(),
filterSettings(),e!==activeSettingsTab&&switchTab(e),setTimeout(()=>{t.scrollIntoView({behavior:"smo\
oth",block:"center"}),t.classList.add("settings-jump-highlight"),setTimeout(()=>t.classList.remove("\
settings-jump-highlight"),2e3)},260)}l(jumpToSetting,"jumpToSetting");function clickTab(e){const t=get(
"settings-search");t&&(t.value=""),switchTab(e)}l(clickTab,"clickTab");function syncHeaderFeedbackButtonVisibility(e){
const t=!!e,n=get("mobile-header-feedback-btn"),i=get("sidebar-header-feedback-btn");n&&n.classList.
toggle("hidden",!t),i&&i.classList.toggle("hidden",!t)}l(syncHeaderFeedbackButtonVisibility,"syncHea\
derFeedbackButtonVisibility");function setSettingsModalFeedbackOnly(e){const t=get("settings-modal");
if(!t)return;const n=!!e;t.classList.toggle("is-feedback-only",n);const i=t.querySelector(".settings\
-modal-title"),a=t.querySelector(".settings-modal-subtitle"),o=t.querySelector(".settings-title-icon\
 i");i&&(i.textContent=n?"\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF":"\u8A2D\u5B9A"),a&&(a.textContent=
n?"\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u306E\u9001\u4FE1\u30FB\u5C65\u6B74\u30FB\u30ED\u30B0\u8A18\u9332":
"\u30A2\u30D7\u30EA\u306E\u52D5\u4F5C\u30FB\u8868\u793A\u30FB\u30BB\u30AD\u30E5\u30EA\u30C6\u30A3\u3092\u7BA1\u7406"),
o&&(o.className=n?"fas fa-bug":"fas fa-cog")}l(setSettingsModalFeedbackOnly,"setSettingsModalFeedbac\
kOnly");function activateSettingsTabImmediate(e){ALL_TABS.includes(e)&&(ALL_TABS.forEach(t=>{const n=get(
"btn-tab-"+t),i=get("tab-"+t);i&&(i.classList.remove("tab-exit","tab-enter"),i.classList.toggle("hid\
den",t!==e)),n&&n.classList.toggle("is-active",t===e)}),activeSettingsTab=e)}l(activateSettingsTabImmediate,
"activateSettingsTabImmediate");function switchTab(e){if(e===activeSettingsTab||!ALL_TABS.includes(e))
return;const t=get("tab-"+activeSettingsTab);if(t&&(t.classList.remove("tab-enter"),t.classList.add(
"tab-exit"),setTimeout(()=>{t.classList.add("hidden"),t.classList.remove("tab-exit")},170)),ALL_TABS.
forEach(n=>{const i=get("btn-tab-"+n),a=get("tab-"+n);if(n===e){if(a&&(a.classList.remove("hidden"),
a.classList.remove("tab-exit"),a.classList.remove("tab-enter"),a.offsetWidth,a.classList.add("tab-en\
ter")),i){i.classList.add("is-active");try{i.scrollIntoView({inline:"nearest",block:"nearest",behavior:"\
smooth"})}catch{}}}else i&&i.classList.remove("is-active")}),activeSettingsTab=e,filterSettings(),refreshSettingsTabsScroll(),
e==="usage")try{loadUsageCostSummary()}catch(n){console.error("usage cost summary failed",n)}}l(switchTab,
"switchTab");function initSettingsSwipeNav(){try{const e=document.querySelector("#settings-modal .se\
ttings-main");if(!e||e.dataset.swipeBound==="1")return;e.dataset.swipeBound="1";let t=0,n=0,i=0,a=!1;
const o=l(r=>{for(let c=r;c&&c!==e;c=c.parentElement){if(c.id==="settings-tabs-wrap")return!0;const d=c.
tagName;if(d==="INPUT"||d==="TEXTAREA"||d==="SELECT"||d==="PRE"||d==="CODE")return!0;if(c.scrollWidth>
c.clientWidth+2){const m=getComputedStyle(c).overflowX;if(m==="auto"||m==="scroll")return!0}}return!1},
"blocked");e.addEventListener("touchstart",r=>{if(a=!1,r.touches.length!==1)return;const c=get("sett\
ings-modal");if(c&&c.classList.contains("is-feedback-only"))return;const d=get("settings-search");d&&
d.value.trim()||o(r.target)||(t=r.touches[0].clientX,n=r.touches[0].clientY,i=Date.now(),a=!0)},{passive:!0}),
e.addEventListener("touchend",r=>{if(!a)return;a=!1;const c=r.changedTouches[0];if(!c)return;const d=c.
clientX-t,m=c.clientY-n;if(Date.now()-i>600||Math.abs(d)<60||Math.abs(d)<Math.abs(m)*1.5)return;const g=ALL_TABS[ALL_TABS.
indexOf(activeSettingsTab)+(d<0?1:-1)];g&&switchTab(g)},{passive:!0})}catch{}}l(initSettingsSwipeNav,
"initSettingsSwipeNav");function getSettingsTabsMaxScroll(e){return e?Math.max(0,e.scrollWidth-e.clientWidth):
0}l(getSettingsTabsMaxScroll,"getSettingsTabsMaxScroll");function syncSettingsTabsOverflow(){const e=get(
"settings-tabs-wrap"),t=get("settings-tabs"),n=get("settings-tabs-arrow-left"),i=get("settings-tabs-\
arrow-right");if(!e||!t)return;const a=getSettingsTabsMaxScroll(t),o=t.scrollLeft,r=a>2&&o>2,c=a>2&&
o<a-2;e.classList.toggle("can-scroll",a>2),e.classList.toggle("can-scroll-left",r),e.classList.toggle(
"can-scroll-right",c),n&&(n.disabled=!r,n.setAttribute("aria-hidden",r?"false":"true")),i&&(i.disabled=
!c,i.setAttribute("aria-hidden",c?"false":"true"))}l(syncSettingsTabsOverflow,"syncSettingsTabsOverf\
low");function refreshSettingsTabsScroll(){initSettingsTabsScroll(),initSettingsSwipeNav(),syncSettingsTabsOverflow()}
l(refreshSettingsTabsScroll,"refreshSettingsTabsScroll");function initSettingsTabsScroll(){const e=get(
"settings-tabs-wrap"),t=get("settings-tabs"),n=get("settings-tabs-arrow-left"),i=get("settings-tabs-\
arrow-right");if(!e||!t||!n||!i)return;if(e.dataset.scrollBound==="1"){syncSettingsTabsOverflow();return}
e.dataset.scrollBound="1";const a=56;let o=0,r=0,c=0;const d=l(w=>{const x=e.getBoundingClientRect();
if(!x.width)return;const k=w-x.left;e.classList.toggle("is-edge-left",k>=0&&k<=a),e.classList.toggle(
"is-edge-right",k>=x.width-a&&k<=x.width)},"updateEdgeHover"),m=l(()=>{c||e.classList.remove("is-edg\
e-left","is-edge-right")},"clearEdgeHover"),g=l((w,x)=>{const k=getSettingsTabsMaxScroll(t);if(k<=0||
!w)return;const C=Math.max(0,Math.min(k,t.scrollLeft+w));x&&typeof t.scrollTo=="function"?t.scrollTo(
{left:C,behavior:"smooth"}):t.scrollLeft=C,syncSettingsTabsOverflow()},"scrollTabsBy"),b=l(()=>{c=0,
o&&(clearTimeout(o),o=0),r&&(cancelAnimationFrame(r),r=0)},"stopHold"),y=l(w=>{b(),c=w,e.classList.toggle(
"is-edge-left",w<0),e.classList.toggle("is-edge-right",w>0),g(w*Math.max(120,t.clientWidth*.55),!0),
o=setTimeout(()=>{const x=l(()=>{c&&(g(c*14,!1),r=requestAnimationFrame(x))},"step");r=requestAnimationFrame(
x)},280)},"startHold");if(e.addEventListener("pointermove",w=>{w.pointerType!=="touch"&&d(w.clientX)}),
e.addEventListener("pointerenter",w=>{w.pointerType!=="touch"&&d(w.clientX)}),e.addEventListener("po\
interleave",w=>{w.pointerType!=="touch"&&(b(),m())}),e.addEventListener("wheel",w=>{const x=getSettingsTabsMaxScroll(
t);if(x<=2)return;const C=Math.abs(w.deltaY)>=Math.abs(w.deltaX)?w.deltaY:w.deltaX;if(!C)return;const S=Math.
max(0,Math.min(x,t.scrollLeft+C));S!==t.scrollLeft&&(w.preventDefault(),t.scrollLeft=S,syncSettingsTabsOverflow())},
{passive:!1}),n.addEventListener("pointerdown",w=>{w.button!=null&&w.button!==0||(w.preventDefault(),
y(-1))}),i.addEventListener("pointerdown",w=>{w.button!=null&&w.button!==0||(w.preventDefault(),y(1))}),
n.addEventListener("click",w=>{w.preventDefault(),w.stopPropagation()}),i.addEventListener("click",w=>{
w.preventDefault(),w.stopPropagation()}),window.addEventListener("pointerup",b),window.addEventListener(
"pointercancel",b),window.addEventListener("blur",b),t.addEventListener("scroll",syncSettingsTabsOverflow,
{passive:!0}),window.addEventListener("resize",syncSettingsTabsOverflow),typeof ResizeObserver!="und\
efined")try{const w=new ResizeObserver(()=>syncSettingsTabsOverflow());w.observe(t),w.observe(e)}catch{}
syncSettingsTabsOverflow()}l(initSettingsTabsScroll,"initSettingsTabsScroll"),initSettingsTabsScroll();
const chatContainer=get("chat-container"),scrollToBottomBtn=get("scroll-to-bottom-btn"),CHAT_BOTTOM_THRESHOLD=64;
let chatAutoScrollFrame=0,chatTouchY=null,chatScrollbarDragging=!1,chatManualScrollPaused=!1,chatManualResumeArmed=!1,
chatManualPauseIntent=!1,chatPauseIntentTimer=0,chatLastScrollTop=chatContainer?chatContainer.scrollTop:
0;function isChatNearBottom(){return chatContainer?chatContainer.scrollHeight-chatContainer.scrollTop-
chatContainer.clientHeight<=CHAT_BOTTOM_THRESHOLD:!0}l(isChatNearBottom,"isChatNearBottom");function syncScrollToBottomButton(){
if(!scrollToBottomBtn)return;const e=!userAutoScroll&&!isChatNearBottom();scrollToBottomBtn.classList.
toggle("hidden",!e)}l(syncScrollToBottomButton,"syncScrollToBottomButton");function clearChatAutoScrollPauseIntent(){
chatManualPauseIntent=!1,chatPauseIntentTimer&&(clearTimeout(chatPauseIntentTimer),chatPauseIntentTimer=
0)}l(clearChatAutoScrollPauseIntent,"clearChatAutoScrollPauseIntent");function armChatAutoScrollPause(){
!chatContainer||chatManualScrollPaused||(chatManualPauseIntent=!0,chatPauseIntentTimer&&clearTimeout(
chatPauseIntentTimer),chatPauseIntentTimer=setTimeout(()=>{chatManualPauseIntent=!1,chatPauseIntentTimer=
0},500))}l(armChatAutoScrollPause,"armChatAutoScrollPause");function pauseChatAutoScroll(){chatContainer&&
(chatAutoScrollFrame&&(cancelAnimationFrame(chatAutoScrollFrame),chatAutoScrollFrame=0),clearChatAutoScrollPauseIntent(),
chatManualScrollPaused=!0,chatManualResumeArmed=!1,userAutoScroll=!1,syncScrollToBottomButton())}l(pauseChatAutoScroll,
"pauseChatAutoScroll");function resumeChatAutoScroll(e={}){clearChatAutoScrollPauseIntent(),chatManualScrollPaused=
!1,chatManualResumeArmed=!1,userAutoScroll=!0,chatContainer&&(e.scroll!==!1&&(chatContainer.scrollTop=
chatContainer.scrollHeight),chatLastScrollTop=chatContainer.scrollTop),e.scroll===!1?syncScrollToBottomButton():
scrollToBottom()}l(resumeChatAutoScroll,"resumeChatAutoScroll");function performChatAutoScroll(){chatAutoScrollFrame=
0,!(!chatContainer||!userAutoScroll)&&(chatContainer.scrollTop=chatContainer.scrollHeight,syncScrollToBottomButton())}
l(performChatAutoScroll,"performChatAutoScroll");function scrollToBottom(e=!1){if(chatContainer){if(e&&
(clearChatAutoScrollPauseIntent(),chatManualScrollPaused=!1,chatManualResumeArmed=!1,userAutoScroll=
!0),!userAutoScroll){syncScrollToBottomButton();return}chatAutoScrollFrame||(chatAutoScrollFrame=requestAnimationFrame(
performChatAutoScroll))}}if(l(scrollToBottom,"scrollToBottom"),chatContainer){chatContainer.addEventListener(
"scroll",()=>{const n=chatContainer.scrollTop;chatManualPauseIntent&&n<chatLastScrollTop-.5||chatScrollbarDragging&&
n<chatLastScrollTop-.5?pauseChatAutoScroll():chatScrollbarDragging&&chatManualScrollPaused&&n>chatLastScrollTop+
.5&&(chatManualResumeArmed=!0),chatManualScrollPaused?chatManualResumeArmed&&isChatNearBottom()?(chatManualScrollPaused=
!1,chatManualResumeArmed=!1,userAutoScroll=!0):userAutoScroll=!1:isChatNearBottom()&&(userAutoScroll=
!0),chatLastScrollTop=n,syncScrollToBottomButton()},{passive:!0}),chatContainer.addEventListener("wh\
eel",n=>{n.deltaY<0?armChatAutoScrollPause():n.deltaY>0&&chatManualScrollPaused&&(chatManualResumeArmed=
!0)},{passive:!0}),chatContainer.addEventListener("touchstart",n=>{chatTouchY=n.touches.length?n.touches[0].
clientY:null},{passive:!0}),chatContainer.addEventListener("touchmove",n=>{if(!n.touches.length)return;
const i=n.touches[0].clientY;chatTouchY!==null&&i>chatTouchY+2?armChatAutoScrollPause():chatTouchY!==
null&&i<chatTouchY-2&&chatManualScrollPaused&&(chatManualResumeArmed=!0),chatTouchY=i},{passive:!0}),
chatContainer.addEventListener("touchend",()=>{chatTouchY=null},{passive:!0}),chatContainer.addEventListener(
"pointerdown",n=>{const i=chatContainer.getBoundingClientRect().right-20;n.button===0&&n.clientX>=i&&
(chatScrollbarDragging=!0)},{passive:!0}),document.addEventListener("pointerup",()=>{chatScrollbarDragging=
!1},{passive:!0});const e=new ResizeObserver(()=>scrollToBottom());l(()=>{Array.from(chatContainer.children).
forEach(n=>e.observe(n))},"observeMessageSizes")(),new MutationObserver(n=>{n.forEach(i=>{i.addedNodes.
forEach(a=>{a.nodeType===Node.ELEMENT_NODE&&a.parentElement===chatContainer&&e.observe(a)})}),scrollToBottom()}).
observe(chatContainer,{childList:!0,subtree:!0,characterData:!0})}scrollToBottomBtn&&scrollToBottomBtn.
addEventListener("click",()=>scrollToBottom(!0)),document.addEventListener("keydown",e=>{const t=e.target,
n=t&&(t.matches("input, textarea, select")||t.isContentEditable);!n&&["ArrowUp","PageUp","Home"].includes(
e.key)?armChatAutoScrollPause():!n&&chatManualScrollPaused&&["ArrowDown","PageDown","End"].includes(
e.key)&&(chatManualResumeArmed=!0)});async function copyToClipboard(e,t,n){try{if(navigator.clipboard&&
navigator.clipboard.writeText)await navigator.clipboard.writeText(e),t&&t();else throw new Error("Cl\
ipboard API unavailable")}catch(i){try{const a=document.createElement("textarea");a.value=e,a.style.
position="fixed",a.style.left="-9999px",document.body.appendChild(a),a.focus(),a.select();const o=document.
execCommand("copy");document.body.removeChild(a),o?t&&t():n&&n(i)}catch(a){n&&n(a)}}}l(copyToClipboard,
"copyToClipboard");const isQuoteMobileLayout=l(()=>window.matchMedia("(max-width: 768px)").matches,"\
isQuoteMobileLayout"),MATH_STEPS_EXPLAIN_SELECTION_PROMPT="\u3053\u306E\u90E8\u5206\u304C\u308F\u304B\u308A\u307E\u305B\u3093\u3002\u308F\u304B\u308A\u3084\u3059\u304F\u8AAC\u660E\u3057\u3066\u304F\u3060\u3055\u3044\u3002";
let quotePreviewText="",quotePreviewMessageId=null,quotePreviewIsMathSteps=!1,lastPopoverSelectionText="",
lastPopoverSelectionMessageId=null;function getSelectionMessageId(){try{const e=window.getSelection();
let t=e&&e.anchorNode;for(t&&t.nodeType!==1&&(t=t.parentElement);t;){const n=/^msg-(\d+)$/.exec(t.id||
"");if(n)return Number(n[1]);t=t.parentElement}}catch{}return null}l(getSelectionMessageId,"getSelec\
tionMessageId");function findMathStepsSelectionRoot(e){let t=e;return t&&t.nodeType!==1&&(t=t.parentElement),
!t||typeof t.closest!="function"||t.closest(".math-steps-actions")?null:t.closest('.math-steps[data-\
math-steps-root="1"]')}l(findMathStepsSelectionRoot,"findMathStepsSelectionRoot");function isSelectionInsideMathSteps(e){
try{if(!e||e.rangeCount===0)return!1;const t=e.getRangeAt(0),n=findMathStepsSelectionRoot(t.startContainer),
i=findMathStepsSelectionRoot(t.endContainer);return!!(n&&i&&n===i)}catch{return!1}}l(isSelectionInsideMathSteps,
"isSelectionInsideMathSteps");function hideQuotePopovers(){const e=get("quote-popover");e&&(e.style.
display="none",e.classList.remove("show"));const t=get("quote-math-explain-popover");t&&(t.style.display=
"none",t.classList.remove("show"))}l(hideQuotePopovers,"hideQuotePopovers");function renderQuoteBarContent(e){
const t=get("quote-text-display");if(!t)return;const n=String(e||"");t.innerHTML=sanitizeMarkdownHtml(
n,{inline:!0}),t.querySelectorAll("a").forEach(i=>i.removeAttribute("href")),t.querySelectorAll("img").
forEach(i=>{i.replaceWith(document.createTextNode(i.getAttribute("alt")||""))}),t.querySelectorAll("\
.code-wrapper").forEach(i=>{i.replaceWith(document.createTextNode(i.textContent||""))}),t.querySelectorAll(
"button, svg, video, audio, pre").forEach(i=>i.remove()),maybeNeedsMathJax(n)&&queueMathTypeset(t,n)}
l(renderQuoteBarContent,"renderQuoteBarContent");function showQuotePreview(e){const t=get("quote-bar");
if(!t)return;const n=quotePreviewText!==e;quotePreviewText=e,quotePreviewMessageId=getSelectionMessageId(),
quotePreviewIsMathSteps=isSelectionInsideMathSteps(window.getSelection()),t.classList.contains("prev\
iew")||(currentQuote="",currentQuoteMessageId=null,t.classList.add("preview")),t.classList.toggle("m\
ath-steps-quote",quotePreviewIsMathSteps),(n||!t.classList.contains("visible"))&&renderQuoteBarContent(
e),t.classList.add("visible"),schedulePromptTokenEstimate()}l(showQuotePreview,"showQuotePreview");function handleQuotePopover(){
const e=window.getSelection(),t=get("quote-popover"),n=get("quote-math-explain-popover");if(!t)return;
const i=isQuoteMobileLayout();if(!e||e.rangeCount===0||document.querySelector(".modal-open, .modal-p\
rep")){hideQuotePopovers();return}const a=e.toString().trim(),o=get("chat-container");if(a.length>0&&
o&&o.contains(e.anchorNode)){if(lastPopoverSelectionText=a,lastPopoverSelectionMessageId=getSelectionMessageId(),
i){showQuotePreview(a);return}const c=e.getRangeAt(0).getBoundingClientRect(),d=isSelectionInsideMathSteps(
e),m=t.style.display==="none"||!t.style.display||getComputedStyle(t).display==="none",g=Math.max(8,c.
top-40);if(t.style.display="block",t.style.top=g+"px",t.style.left=c.left+"px",m&&(t.classList.remove(
"show"),t.offsetWidth,t.classList.add("show")),n)if(d){const b=n.style.display==="none"||!n.style.display||
getComputedStyle(n).display==="none";n.style.display="inline-flex",n.style.top=g+"px";const y=t.getBoundingClientRect(),
w=(y.width>0?y.right:c.left+72)+6,x=n.offsetWidth||104,k=Math.max(8,window.innerWidth-x-8);n.style.left=
Math.min(w,k)+"px",b&&(n.classList.remove("show"),n.offsetWidth,n.classList.add("show"))}else n.style.
display="none",n.classList.remove("show")}else hideQuotePopovers()}l(handleQuotePopover,"handleQuote\
Popover"),document.addEventListener("mouseup",handleQuotePopover),document.addEventListener("touchen\
d",()=>setTimeout(handleQuotePopover,0),{passive:!0}),document.addEventListener("selectionchange",()=>{
window.getSelection&&window.getSelection().type==="Range"&&handleQuotePopover()});function triggerMathStepsSelectionExplain(e,t){
const n=String(e||"").trim();if(!n)return;if(abortController){showToast("\u56DE\u7B54\u751F\u6210\u4E2D\u3067\u3059\u3002\u5B8C\u4E86\u307E\u3067\u304A\u5F85\u3061\u3044\u305F\u3060\u304F\u304B\u3001\u505C\u6B62\u3057\u3066\u304F\u3060\
\u3055\u3044\u3002","warning",!0);return}if(uploadProgressState.active>0){showToast("\u30D5\u30A1\u30A4\u30EB\u306E\u9001\u4FE1\u30FB\u51E6\u7406\u4E2D\u3067\u3059\u3002\u3057\
\u3070\u3089\u304F\u304A\u5F85\u3061\u304F\u3060\u3055\u3044\u3002","warning",!0);return}if(editingMessageId){
showToast("\u7DE8\u96C6\u4E2D\u306F\u9001\u4FE1\u3067\u304D\u307E\u305B\u3093\u3002\u5148\u306B\u7DE8\u96C6\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u3066\u304F\u3060\u3055\u3044\u3002",
"warning",!0);return}const i=get("prompt-input");if(!i)return;const a=i.value;hideQuotePopovers();try{
const r=window.getSelection();r&&r.removeAllRanges&&r.removeAllRanges()}catch{}quotePreviewText="",quotePreviewMessageId=
null,quotePreviewIsMathSteps=!1;const o=get("quote-bar");o&&(o.classList.remove("preview"),o.classList.
remove("math-steps-quote")),currentQuote=n,currentQuoteMessageId=t||null,renderQuoteBarContent(currentQuote),
o&&o.classList.add("visible"),typeof window.setMathStepsEnabled=="function"&&window.setMathStepsEnabled(
!0),i.value=MATH_STEPS_EXPLAIN_SELECTION_PROMPT,schedulePromptTokenEstimate(),typeof sendMessage=="f\
unction"&&Promise.resolve(sendMessage()).finally(()=>{a&&i.value===""&&(i.value=a,schedulePromptTokenEstimate())})}
l(triggerMathStepsSelectionExplain,"triggerMathStepsSelectionExplain");const quotePopoverEl=get("quo\
te-popover");quotePopoverEl&&(quotePopoverEl.addEventListener("mousedown",e=>e.preventDefault()),quotePopoverEl.
onclick=()=>{const e=window.getSelection?window.getSelection().toString().trim():"";if(currentQuote=
e||lastPopoverSelectionText,currentQuoteMessageId=currentQuote?e?getSelectionMessageId():lastPopoverSelectionMessageId:
null,currentQuote){const t=get("quote-bar");t&&(t.classList.remove("preview"),t.classList.remove("ma\
th-steps-quote")),renderQuoteBarContent(currentQuote),t&&t.classList.add("visible");const n=get("pro\
mpt-input");n&&n.focus()}schedulePromptTokenEstimate(),hideQuotePopovers()});const quoteMathExplainPopoverEl=get(
"quote-math-explain-popover");quoteMathExplainPopoverEl&&(quoteMathExplainPopoverEl.addEventListener(
"mousedown",e=>e.preventDefault()),quoteMathExplainPopoverEl.onclick=()=>{const e=window.getSelection?
window.getSelection().toString().trim():"",t=e||lastPopoverSelectionText,n=e?getSelectionMessageId():
lastPopoverSelectionMessageId;triggerMathStepsSelectionExplain(t,n)}),get("quote-confirm-btn").onclick=
()=>{if(!quotePreviewText)return;currentQuote=quotePreviewText,currentQuoteMessageId=quotePreviewMessageId,
quotePreviewText="",quotePreviewMessageId=null,quotePreviewIsMathSteps=!1;const e=get("quote-bar");e&&
(e.classList.remove("preview"),e.classList.remove("math-steps-quote"));const t=get("prompt-input");t&&
t.focus(),schedulePromptTokenEstimate()};const quoteMathExplainBarBtn=get("quote-math-explain-bar-bt\
n");quoteMathExplainBarBtn&&(quoteMathExplainBarBtn.onclick=()=>{!quotePreviewText||!quotePreviewIsMathSteps||
triggerMathStepsSelectionExplain(quotePreviewText,quotePreviewMessageId)}),window.clearQuote=()=>{currentQuote=
"",currentQuoteMessageId=null,quotePreviewText="",quotePreviewMessageId=null,quotePreviewIsMathSteps=
!1;const e=get("quote-bar");e&&(e.classList.remove("preview"),e.classList.remove("math-steps-quote"),
e.classList.remove("visible"));const t=get("quote-text-display");t&&(t.innerText=""),schedulePromptTokenEstimate()};
const MODELS=[{category:"Gemini 4 / 3.8 / 3.7 / 3.6 / 3.5",icon:"fas fa-star text-yellow-400",description:"\
Google's latest multimodal models",items:[{id:"gemini-4-neon",implementedAt:"2026-12-12",implementedRank:12371,
quickEmoji:"\u{1F303}",name:"Gemini 4 Neon",desc:"Frontier-level Gemini 4 model for complex coding, \
analytical reasoning, and high-frequency enterprise workflows, with a 1M-token context window, long \
decodes, and thinking levels up to xhigh.",price:"In $3.00/1M, Out $15.00/1M",agenticView:!0},{id:"g\
emini-4-hydrogen",implementedAt:"2026-11-13",implementedRank:11652,quickEmoji:"\u{1F4A7}",name:"Gemi\
ni 4 Hydrogen",desc:"Fast, efficient Gemini 4 model for everyday coding, agentic workflows, and mult\
imodal knowledge work, with a 1M-token context window, long decodes, and thinking levels up to xhigh\
.",price:"In $1.50/1M, Out $7.50/1M",agenticView:!0},{id:"gemini-4-carbon",implementedAt:"2026-11-13",
implementedRank:11651,quickEmoji:"\u{1F4A0}",name:"Gemini 4 Carbon",desc:"Strongest reasoning model \
for complex software engineering, multimodal knowledge work, scientific reasoning, and cybersecurity\
 defense, with a 1M-token context window and long decodes.",price:"In $2.00/1M, Out $10.00/1M (throu\
gh 2026-11-30)",agenticView:!0},{id:"gemini-4-argon",implementedAt:"2026-10-16",implementedRank:10921,
quickEmoji:"\u269B\uFE0F",name:"Gemini 4 Argon",desc:"Flagship reasoning model for complex coding, a\
gentic workflows, and multimodal tasks, with a 1M-token context window and long decodes.",price:"In \
$2.00/1M, Out $10.00/1M (through 2026-11-30)",agenticView:!0},{id:"gemini-3.8-flash",implementedAt:"\
2026-09-05",implementedRank:9160,quickEmoji:"\u26A1",name:"Gemini 3.8 Flash",desc:"Most intelligent \
Flash model for long-horizon software engineering, autonomous agents, and complex enterprise workflo\
ws.",price:"In $0.75/1M, Out $3.75/1M (through 2026-12-31)",agenticView:!0},{id:"gemini-3.8-flash-cy\
ber",implementedAt:"2026-09-20",implementedRank:9180,quickEmoji:"\u{1F6E1}\uFE0F",name:"Gemini 3.8 F\
lash Cyber",desc:"Gemini 3.8 Flash post-trained for cybersecurity workflows. Vertex AI only; access \
is allowlisted by Google.",price:"Google Cloud Standard PayGo / Flex PayGo / Priority PayGo",agenticView:!0},
{id:"gemini-3.7-flash",implementedAt:"2026-08-14",implementedRank:8e3,quickEmoji:"\u26A1",name:"Gemi\
ni 3.7 Flash",desc:"Most capable Flash model for complex coding, agentic workflows, and multimodal t\
asks.",price:"In $0.75/1M, Out $3.75/1M (introductory)",agenticView:!0},{id:"gemini-3.6-flash",implementedAt:"\
2026-07-30",implementedRank:6411,quickEmoji:"\u26A1",name:"Gemini 3.6 Flash",desc:"Latest Flash mode\
l for agentic, coding, and multimodal tasks.",price:"In $0.75/1M, Out $3.75/1M (through 2026-12-31)",
agenticView:!0},{id:"gemini-3.5-flash",implementedAt:"2026-06-13",implementedRank:5900,quickEmoji:"\u2728",
name:"Gemini 3.5 Flash",desc:"Most intelligent Gemini 3.5 model built for speed.",price:"In $1.50/1M\
, Out $9.00/1M",agenticView:!0},{id:"gemini-3.5-flash-lite",implementedAt:"2026-07-30",implementedRank:6410,
quickEmoji:"\u{1F680}",name:"Gemini 3.5 Flash-Lite",desc:"Fastest, lowest-cost Gemini 3.5 model for \
high-throughput execution.",price:"In $0.30/1M, Out $2.50/1M",agenticView:!0}]},{category:"Gemini 3.\
1 / Previous",icon:"fas fa-star text-yellow-400",description:"Previous Gemini 3.x generation models",
items:[{id:"gemini-3.1-flash-lite",implementedAt:"2026-07-30",implementedRank:6440,quickEmoji:"\u{1F4A8}",
name:"Gemini 3.1 Flash-Lite",desc:"Stable, cost-efficient model for high-volume lightweight tasks.",
price:"In $0.25/1M, Out $1.50/1M",agenticView:!0},{id:"gemini-3.1-pro-preview",implementedAt:"2026-0\
2-20",implementedRank:2430,name:"Gemini 3.1 Pro",desc:"Next-gen native multimodal model.",price:"In \
$2.00/1M, Out $12.00/1M (\u2264200k)"},{id:"gemini-3.1-flash-lite-preview",implementedAt:"2026-03-04",
implementedRank:3e3,name:"Gemini 3.1 Flash-Lite Preview",desc:"Retired preview model retained for ch\
at history compatibility.",price:"In $0.25/1M, Out $1.50/1M",deprecated:!0},{id:"gemini-3-flash-prev\
iew",implementedAt:"2026-06-13",implementedRank:5930,name:"Gemini 3.0 Flash",desc:"Fastest and most \
cost-efficient.",price:"In $0.50/1M, Out $3.00/1M"},{id:"gemini-3-pro-preview",implementedAt:"2026-0\
1-15",implementedRank:100,name:"Gemini 3.0 Pro",desc:"Shut down by Google (March 2026). Retained for\
 chat history compatibility.",price:"In $2.00/1M, Out $12.00/1M (\u2264200k)",deprecated:!0}]},{category:"\
Gemini 2.5",icon:"fas fa-history text-gray-400",description:"Gemini 2.5 generation models",items:[{id:"\
gemini-2.5-pro",implementedAt:"2026-08-25",implementedRank:8524,quickEmoji:"\u{1F9E0}",name:"Gemini \
2.5 Pro",desc:"Most advanced Gemini 2.5 model for complex reasoning, coding, and long-context analys\
is.",price:"In $1.25/1M (\u2264200k), Out $10.00/1M (\u2264200k)"},{id:"gemini-2.5-flash-lite",implementedAt:"\
2026-02-07",implementedRank:1530,name:"Gemini 2.5 Flash-Lite",desc:"Fastest and most cost-efficient \
Gemini 2.5 model.",price:"In $0.10/1M, Out $0.40/1M"},{id:"gemini-2.5-flash",implementedAt:"2026-02-\
07",implementedRank:1531,name:"Gemini 2.5 Flash",desc:"Balanced performance.",price:"In $0.30/1M, Ou\
t $2.50/1M"}]},{category:"Gemini Image (Banana)",icon:"fas fa-image text-pink-400",description:"Gemi\
ni image generation models",items:[{id:"gemini-nano-banana-3",implementedAt:"2026-12-10",implementedRank:12010,
quickEmoji:"\u{1F34C}",name:"Nano Banana 3",desc:"Image generation & editing with 1K/2K/4K/8K and cu\
stom WxH output, native alpha transparency, task presets for object cutout, layer decomposition, ins\
tance segmentation, depth and normal maps, direct upsampling, layered SVG, hard mask editing, video/\
PDF input, and Image Search grounding.",price:"In $1.50/1M; Text/Thinking Out $7.50/1M; Image Out $3\
0/1M ($0.0336/1K, $0.0504/2K, $0.113/4K, $0.3402/8K)"},{id:"gemini-2.5-flash-image",implementedAt:"2\
026-01-20",implementedRank:120,quickEmoji:"\u{1F34C}",name:"Nano Banana",desc:"Fast image generation\
.",price:"In $0.30/1M, Out $0.039/image"},{id:"gemini-nano-banana-2.1",implementedAt:"2026-10-06",implementedRank:9810,
quickEmoji:"\u{1F34C}",name:"Nano Banana 2.1",desc:"High-efficiency image generation and editing wit\
h 1K/2K/4K output, video input, and up to 14 reference images.",price:"In $1.50/1M; Text/Thinking Ou\
t $7.50/1M; Image Out $30/1M ($0.0336/1K, $0.0504/2K, $0.113/4K image)"},{id:"gemini-3.1-flash-image",
implementedAt:"2026-08-25",implementedRank:8526,quickEmoji:"\u{1F34C}",name:"Nano Banana 2",desc:"Hi\
gh-efficiency image generation and editing (stable).",price:"In $0.50/1M; Text/Thinking Out $3.00/1M\
; Image Out $60.00/1M ($0.067/1K image)"},{id:"gemini-3.1-flash-image-preview",implementedAt:"2026-0\
2-26",implementedRank:2860,name:"Nano Banana 2 (Preview)",desc:"Retired preview retained for chat hi\
story compatibility. Use gemini-3.1-flash-image.",price:"In $0.50/1M, Out $0.067/1K image ($60/1M im\
g tokens)",deprecated:!0},{id:"gemini-3.1-flash-lite-image",implementedAt:"2026-07-01",implementedRank:6020,
quickEmoji:"\u{1F34C}",name:"Nano Banana 2 Lite",desc:"Low-latency Gemini image generation and editi\
ng with 1K output.",price:"In $0.25/1M; Text/Thinking Out $1.50/1M; Image Out $30/1M ($0.0336/1K ima\
ge)"},{id:"gemini-3-pro-image",implementedAt:"2026-08-25",implementedRank:8525,quickEmoji:"\u{1F34C}",
name:"Nano Banana Pro",desc:"Professional image generation and editing with 4K output (stable).",price:"\
In $2.00/1M; Text/Thinking Out $12.00/1M; Image Out $120.00/1M ($0.134/1K-2K, $0.24/4K)"},{id:"gemin\
i-3-pro-image-preview",implementedAt:"2026-01-25",implementedRank:130,name:"Nano Banana Pro (Preview\
)",desc:"Retired preview retained for chat history compatibility. Use gemini-3-pro-image.",price:"In\
 $2.00/1M, Out $0.134 (1K/2K) or $0.24 (4K)",deprecated:!0}]},{category:"Gemini Video Generation",icon:"\
fas fa-clapperboard text-cyan-400",description:"Gemini video generation models (Veo 3.1 / Omni Flash\
)",items:[{id:"gemini-omni-1.1-flash",implementedAt:"2026-09-02",implementedRank:9010,quickEmoji:"\u{1F3AC}",
name:"Gemini Omni 1.1 Flash",desc:"Fastest multimodal video generation and conversational editing fr\
om text, images, video, and audio (native audio in output).",price:"In $1.50/1M (text/image/video/au\
dio); Text Out $9.00/1M; Video $17.50/1M (\u2248$0.10/sec)"},{id:"gemini-omni-flash",implementedAt:"\
2026-08-25",implementedRank:8522,quickEmoji:"\u{1F3AC}",name:"Gemini Omni Flash",desc:"Fast conversa\
tional video generation and editing from text and images.",price:"In $1.50/1M; Text Out $9.00/1M; Vi\
deo \u2248$0.10/sec"},{id:"veo-3.1-generate-preview",implementedAt:"2026-08-25",implementedRank:8521,
quickEmoji:"\u{1F3A5}",name:"Veo 3.1",desc:"Cinematic video generation with native audio and 4K outp\
ut.",price:"$0.40/sec (720p/1080p), $0.60/sec (4K)"},{id:"veo-3.1-fast-generate-preview",implementedAt:"\
2026-08-25",implementedRank:8520,name:"Veo 3.1 Fast",desc:"Low-cost, fast video generation from the \
Veo 3.1 family.",price:"$0.10/sec (720p), $0.12/sec (1080p)"},{id:"veo-3.1-lite-generate-preview",implementedAt:"\
2026-08-25",implementedRank:8519,name:"Veo 3.1 Lite",desc:"High-efficiency, developer-first video ge\
neration (no 4K).",price:"$0.05/sec (720p), $0.08/sec (1080p)"}]},{category:"Gemini Music Generation",
icon:"fas fa-music text-fuchsia-400",description:"Lyria music generation models",items:[{id:"lyria-3\
.5",implementedAt:"2026-09-05",implementedRank:9050,quickEmoji:"\u{1F3BC}",name:"Lyria 3.5",desc:"Fu\
ll-length song generation from text or images with vocals, lyrics, and structured arrangements.",price:"\
See Google AI pricing"},{id:"lyria-3-pro-preview",implementedAt:"2026-08-25",implementedRank:8518,quickEmoji:"\
\u{1F3B5}",name:"Lyria 3 Pro",desc:"Flagship music generation for full-length songs with structural \
coherence.",price:"$0.08 / song"},{id:"lyria-3-clip-preview",implementedAt:"2026-08-25",implementedRank:8517,
quickEmoji:"\u{1F3B6}",name:"Lyria 3 Clip",desc:"Short musical clips, loops, and previews (30 second\
s).",price:"$0.04 / song"},{id:"lyria-realtime-exp",implementedAt:"2026-08-25",implementedRank:8516,
name:"Lyria RealTime",desc:"Experimental realtime music generation with deep melodic control.",price:"\
Experimental (no vocals)"}]},{category:"Gemini Transcription",icon:"fas fa-microphone text-teal-400",
description:"Gemini speech-to-text transcription models",items:[{id:"gemini-3.5-transcribe",implementedAt:"\
2026-08-27",implementedRank:8621,quickEmoji:"\u{1F399}\uFE0F",name:"Gemini 3.5 Transcribe",desc:"Aud\
io-file speech-to-text with language detection, speaker diarization, word timestamps, and smart form\
atting (audio file up to 1 hour).",price:"In $2.00/1M (audio), Out $12.00/1M (text)"},{id:"gemini-3.\
5-transcribe-live",implementedAt:"2026-08-27",implementedRank:8622,quickEmoji:"\u{1F534}",name:"Gemi\
ni 3.5 Transcribe Live",desc:"Real-time low-latency streaming speech-to-text over the Live API (micr\
ophone input, sessions up to 10 minutes).",price:"In $3.50/1M (audio), Out $21.00/1M (text)"}]},{category:"\
OpenAI Image Gen",icon:"fas fa-paint-brush text-purple-400",description:"GPT Image models",items:[{id:"\
gpt-image-2.6-sunburst",implementedAt:"2026-11-07",implementedRank:11550,quickEmoji:"\u{1F305}",name:"\
GPT-Image-2.6 Sunburst",desc:"Detailed visual work with complexity control and animated GIF output.",
price:"Text In $5/1M; Image In $8/1M; Image Out $30/1M"},{id:"gpt-image-2.6-flare",implementedAt:"20\
26-11-07",implementedRank:11551,quickEmoji:"\u26A1",name:"GPT-Image-2.6 Flare",desc:"Fast iteration \
with complexity control and animated GIF output.",price:"Text In $5/1M; Image In $8/1M; Image Out $3\
0/1M"},{id:"gpt-image-2.5-sunburst",implementedAt:"2026-09-09",implementedRank:9320,quickEmoji:"\u{1F31E}",
name:"GPT-Image-2.5 Sunburst",desc:"Most capable image generation and editing with precision-focused\
 quality.",price:"Text In $5/1M; Image In $8/1M; Image Out $30/1M"},{id:"gpt-image-2.5-flare",implementedAt:"\
2026-09-09",implementedRank:9321,quickEmoji:"\u{1F525}",name:"GPT-Image-2.5 Flare",desc:"Fast, high-\
quality everyday image generation and editing.",price:"Text In $5/1M; Image In $8/1M; Image Out $30/\
1M"},{id:"gpt-image-2",implementedAt:"2026-04-30",implementedRank:4680,name:"GPT Image 2",desc:"Stat\
e-of-the-art image generation and editing.",price:"Text In $5/1M; Image In $8/1M; Image Out $30/1M"},
{id:"gpt-image-1.5",implementedAt:"2026-03-13",implementedRank:3410,name:"GPT Image 1.5",desc:"Previ\
ous-generation flagship image model.",price:"Text In $5/1M, Text Out $10/1M; Image Out $32/1M"},{id:"\
gpt-image-1",implementedAt:"2026-03-13",implementedRank:3411,name:"GPT Image 1",desc:"Standard quali\
ty.",price:"Text In $5/1M; Image Out $40/1M"},{id:"gpt-image-1-mini",implementedAt:"2026-03-13",implementedRank:3412,
name:"GPT Image 1 Mini",desc:"Faster, lower resolution.",price:"Text In $2/1M; Image In $2.50/1M; Im\
age Out $8/1M"}]},{category:"OpenAI GPT",icon:"fas fa-brain text-green-400",description:"OpenAI's fl\
agship models",items:[{id:"gpt-6-astra",implementedAt:"2026-10-02",implementedRank:10443,quickEmoji:"\
\u{1F31F}",name:"GPT-6 Astra",desc:"Most capable model for demanding reasoning, coding, and professi\
onal work with 1.05M context.",price:"In $10.00/1M, Cached $1.00/1M, Out $50.00/1M (over 272K: In $2\
0.00, Out $75.00)"},{id:"gpt-6.1-sol",implementedAt:"2026-10-02",implementedRank:10442,quickEmoji:"\u{1F506}",
name:"GPT-6.1 Sol",desc:"Near-Astra performance for complex work at a lower cost, with 1.05M context\
.",price:"In $2.00/1M, Cached $0.10/1M, Out $10.00/1M (over 272K: In $4.00, Out $15.00)"},{id:"gpt-6\
.1-terra",implementedAt:"2026-10-27",implementedRank:10444,quickEmoji:"\u{1F30D}",name:"GPT-6.1 Terr\
a",desc:"Fast, efficient visual reasoning, precise computer use, and clear, natural writing with 1.0\
5M context.",price:"In $1.00/1M, Cached $0.05/1M, Out $5.00/1M (over 272K: In $2.00, Out $7.50)"},{id:"\
gpt-6-luna",implementedAt:"2026-10-02",implementedRank:10441,quickEmoji:"\u{1F315}",name:"GPT-6 Luna",
desc:"Most efficient GPT-6 model for focused, high-volume tasks with 1.05M context.",price:"In $0.10\
/1M, Cached $0.01/1M, Out $0.50/1M (over 272K: In $0.20, Out $0.75)"},{id:"gpt-6-sol",implementedAt:"\
2026-10-02",implementedRank:10440,quickEmoji:"\u2600\uFE0F",name:"GPT-6 Sol",desc:"GPT-6 model for c\
omplex coding and agentic workflows with 1.05M context.",price:"In $2.00/1M, Cached $0.20/1M, Out $1\
0.00/1M (over 272K: In $4.00, Out $15.00)"},{id:"gpt-5.6-sol",implementedAt:"2026-07-31",implementedRank:6550,
quickEmoji:"\u2600\uFE0F",name:"GPT-5.6 Sol",desc:"Frontier reasoning model for complex professional\
 work with 1.05M context.",price:"In $4.00/1M, Cached $0.40/1M, Out $20.00/1M (through 2026-11-30; o\
ver 272K: In $8.00, Out $30.00)"},{id:"gpt-5.6-terra",implementedAt:"2026-07-31",implementedRank:6560,
quickEmoji:"\u{1F30D}",name:"GPT-5.6 Terra",desc:"Balanced intelligence and cost for everyday work w\
ith 1.05M context.",price:"In $2.00/1M, Cached $0.20/1M, Out $12.00/1M (over 272K: In $4.00, Out $18\
.00)"},{id:"gpt-5.6-luna",implementedAt:"2026-07-31",implementedRank:6561,quickEmoji:"\u{1F319}",name:"\
GPT-5.6 Luna",desc:"Cost-efficient model for high-volume workloads with 1.05M context.",price:"In $0\
.20/1M, Cached $0.02/1M, Out $1.20/1M (over 272K: In $0.40, Out $1.80)"},{id:"gpt-4o",implementedAt:"\
2026-06-04",implementedRank:5820,name:"GPT-4o",desc:"Multimodal flagship model.",price:"In $2.50/1M,\
 Out $10.00/1M"},{id:"gpt-4o-mini",implementedAt:"2026-06-04",implementedRank:5821,name:"GPT-4o mini",
desc:"Fast, low-cost model.",price:"In $0.15/1M, Out $0.60/1M"},{id:"gpt-5.5",implementedAt:"2026-04\
-26",implementedRank:4500,name:"GPT-5.5",desc:"Experimental OpenAI model ID for accounts with access\
.",price:"In $5.00/1M, Out $30.00/1M"},{id:"gpt-5.5-mini",implementedAt:"2026-04-26",implementedRank:4501,
name:"GPT-5.5 mini",desc:"Smaller and more cost-efficient GPT-5.5 tier.",price:"Pricing not publicly\
 listed"},{id:"gpt-5.5-nano",implementedAt:"2026-04-26",implementedRank:4502,name:"GPT-5.5 nano",desc:"\
Smallest and fastest GPT-5.5 tier.",price:"Pricing not publicly listed"},{id:"gpt-5.5-pro",implementedAt:"\
2026-04-26",implementedRank:4503,name:"GPT-5.5 Pro",desc:"Higher-capacity GPT-5.5 tier for accounts \
with access.",price:"In $30.00/1M, Out $180.00/1M"},{id:"gpt-5.4",implementedAt:"2026-03-08",implementedRank:3150,
name:"GPT-5.4",desc:"Experimental OpenAI model ID for accounts with access.",price:"In $2.50/1M, Out\
 $15.00/1M"},{id:"gpt-5.4-mini",implementedAt:"2026-03-08",implementedRank:3151,name:"GPT-5.4 mini",
desc:"Smaller and more cost-efficient GPT-5.4 tier.",price:"In $0.75/1M, Out $4.50/1M"},{id:"gpt-5.4\
-nano",implementedAt:"2026-03-08",implementedRank:3152,name:"GPT-5.4 nano",desc:"Smallest and fastes\
t GPT-5.4 tier.",price:"In $0.20/1M, Out $1.25/1M"},{id:"gpt-5.4-pro",implementedAt:"2026-03-08",implementedRank:3153,
name:"GPT-5.4 Pro",desc:"Higher-capacity GPT-5.4 tier for accounts with access.",price:"In $30.00/1M\
, Out $180.00/1M"},{id:"gpt-5.2",implementedAt:"2026-02-15",implementedRank:200,name:"GPT-5.2 (Respo\
nses API)",desc:"Most capable reasoning model.",price:"In $1.75/1M, Out $14.00/1M"},{id:"gpt-5-searc\
h-api",implementedAt:"2026-02-02",implementedRank:740,name:"GPT-5 Search (API)",desc:"Search-optimiz\
ed model (Chat Completions).",price:"Model rates + Web search $10/1k calls"},{id:"gpt-5.1",implementedAt:"\
2026-02-05",implementedRank:200,name:"GPT-5.1",desc:"High intelligence.",price:"In $1.25/1M, Out $10\
.00/1M"},{id:"gpt-5-mini",implementedAt:"2026-02-02",implementedRank:770,name:"GPT-5 mini",desc:"Sma\
ll and efficient.",price:"In $0.25/1M, Out $2.00/1M"}]},{category:"DeepSeek V4.1 / V4",icon:"fas fa-\
bolt text-cyan-400",description:"DeepSeek's OpenAI-compatible V4.1 Flash and V4 Pro models",items:[{
id:"deepseek-v4.1-flash",implementedAt:"2026-09-13",implementedRank:9600,quickEmoji:"\u26A1",apiId:"\
deepseek-flash",name:"DeepSeek V4.1 Flash",desc:"V4.1 Flash with Vision, 1M context, 384K output, th\
inking, tools, and JSON.",price:"In $0.003 hit/$0.15 miss, Out $0.60 off-peak"},{id:"deepseek-v4-fla\
sh-vision-exp",implementedAt:"2026-08-23",implementedRank:8260,name:"DeepSeek V4 Flash Vision Exp",desc:"\
Retired; retained for history.",price:"Retired",deprecated:!0},{id:"deepseek-v4-flash-0731",implementedAt:"\
2026-07-31",implementedRank:6610,name:"DeepSeek V4 Flash",desc:"Retired; retained for history.",price:"\
Retired",deprecated:!0},{id:"deepseek-v4-flash",implementedAt:"2026-04-26",implementedRank:4510,name:"\
DeepSeek V4 Flash Preview",desc:"Retired; retained for history.",price:"Retired",deprecated:!0},{id:"\
deepseek-v4-pro",implementedAt:"2026-04-26",implementedRank:4511,name:"DeepSeek V4 Pro",desc:"V4 Pro\
 with 1M context, 384K output, thinking, tools, and JSON.",price:"In $0.022 hit/$0.66 miss, Out $1.9\
8 off-peak"}]},{category:"Z.AI GLM",icon:"fas fa-brain text-emerald-400",description:"Z.AI chat and \
vision models (Chat Completions API)",items:[{id:"glm-5.3",implementedAt:"2026-09-29",implementedRank:10421,
quickEmoji:"\u{1F9E0}",name:"GLM-5.3",desc:"Flagship coding and agent model; 1M context.",price:"In \
$1.40/1M, Out $4.40/1M"},{id:"glm-5.3-flash",implementedAt:"2026-09-29",implementedRank:10422,name:"\
GLM-5.3-Flash",desc:"Fast multimodal model; image input, 1M context.",price:"In $0.15/1M, Out $0.50/\
1M"},{id:"glm-5.3-flashx",implementedAt:"2026-09-29",implementedRank:10423,name:"GLM-5.3-FlashX",desc:"\
Fast multimodal model; image input, 1M context.",price:"In $0.37/1M, Out $1.25/1M"},{id:"glm-5.2",implementedAt:"\
2026-09-29",implementedRank:10420,name:"GLM-5.2",desc:"Coding model; 1M context.",price:"In $1.40/1M\
, Out $4.40/1M"},{id:"glm-5.1",implementedAt:"2026-09-29",implementedRank:10419,name:"GLM-5.1",desc:"\
Long-running coding tasks; 200K context.",price:"In $1.40/1M, Out $4.40/1M"},{id:"glm-5",implementedAt:"\
2026-09-29",implementedRank:10418,name:"GLM-5",desc:"Reasoning and agentic coding; 200K context.",price:"\
In $1.00/1M, Out $3.20/1M"},{id:"glm-4.7",implementedAt:"2026-09-29",implementedRank:10417,name:"GLM\
-4.7",desc:"Agentic coding; 200K context.",price:"In $0.60/1M, Out $2.20/1M"},{id:"glm-4.7-flashx",implementedAt:"\
2026-09-29",implementedRank:10416,name:"GLM-4.7-FlashX",desc:"Fast agentic coding; 200K context.",price:"\
In $0.07/1M, Out $0.40/1M"},{id:"glm-4.7-flash",implementedAt:"2026-09-29",implementedRank:10415,name:"\
GLM-4.7-Flash",desc:"Free lightweight model; 200K context.",price:"Free"},{id:"glm-4.6",implementedAt:"\
2026-09-29",implementedRank:10414,name:"GLM-4.6",desc:"Coding and general use; 200K context.",price:"\
In $0.60/1M, Out $2.20/1M"},{id:"glm-4.5",implementedAt:"2026-09-29",implementedRank:10413,name:"GLM\
-4.5",desc:"Reasoning model; 128K context.",price:"In $0.60/1M, Out $2.20/1M"},{id:"glm-4.5-x",implementedAt:"\
2026-09-29",implementedRank:10412,name:"GLM-4.5-X",desc:"Fast reasoning model; 128K context.",price:"\
In $2.20/1M, Out $8.90/1M"},{id:"glm-4.5-air",implementedAt:"2026-09-29",implementedRank:10411,name:"\
GLM-4.5-Air",desc:"Cost-effective model; 128K context.",price:"In $0.20/1M, Out $1.10/1M"},{id:"glm-\
4.5-airx",implementedAt:"2026-09-29",implementedRank:10410,name:"GLM-4.5-AirX",desc:"Fast lightweigh\
t model; 128K context.",price:"In $1.10/1M, Out $4.50/1M"},{id:"glm-4.5-flash",implementedAt:"2026-0\
9-29",implementedRank:10409,name:"GLM-4.5-Flash",desc:"Free lightweight model; 200K context.",price:"\
Free"},{id:"glm-4-32b-0414-128k",implementedAt:"2026-09-29",implementedRank:10408,name:"GLM-4-32B-04\
14-128K",desc:"Compact general model; 128K context.",price:"In $0.10/1M, Out $0.10/1M"},{id:"glm-4.6\
v",implementedAt:"2026-09-29",implementedRank:10407,name:"GLM-4.6V",desc:"Image understanding with t\
ools; 128K context.",price:"In $0.30/1M, Out $0.90/1M"},{id:"glm-4.6v-flashx",implementedAt:"2026-09\
-29",implementedRank:10406,name:"GLM-4.6V-FlashX",desc:"Fast image understanding; 128K context.",price:"\
In $0.04/1M, Out $0.40/1M"},{id:"glm-4.6v-flash",implementedAt:"2026-09-29",implementedRank:10405,name:"\
GLM-4.6V-Flash",desc:"Free image understanding; 128K context.",price:"Free"},{id:"glm-4.5v",implementedAt:"\
2026-09-29",implementedRank:10404,name:"GLM-4.5V",desc:"Multimodal reasoning; 64K context.",price:"I\
n $0.60/1M, Out $1.80/1M"}]},{category:"Kimi K3",icon:"fas fa-brain text-violet-400",description:"Mo\
onshot AI's flagship 2.8T-parameter model with 1M context and always-on thinking",items:[{id:"kimi-k\
3",implementedAt:"2026-07-30",implementedRank:6340,quickEmoji:"\u{1F9E0}",name:"Kimi K3",desc:"Alway\
s-reasoning flagship model with 1M context, vision, tool calling.",price:"In $3.00/1M (miss), $0.30/\
1M (hit), Out $15.00/1M"}]},{category:"Mistral Document OCR",icon:"fas fa-file text-orange-300",description:"\
Document OCR (PDF / image / DOCX / PPTX). Not a chat completion model.",items:[{id:"mistral-ocr-4-0",
implementedAt:"2026-08-15",implementedRank:8130,quickEmoji:"\u{1F4C4}",name:"Mistral OCR 4",desc:"Do\
cument AI OCR with markdown, tables, headers/footers, and paragraph bounding boxes. Chat history is \
not sent.",price:"$4 / 1,000 pages ($5 / 1,000 annotated pages)"}]},{category:"Sarashina (SB Intuiti\
ons)",icon:"fas fa-globe text-sky-400",description:"SB Intuitions Sarashina3 / 3.2 (Chat, Vision, Gu\
ard, Embedding, Rerank, Translate, TTS, ASR).",items:[{id:"sarashina3.2-mini-thinking",implementedAt:"\
2026-12-03",implementedRank:11808,quickEmoji:"\u{1F9E0}",name:"Sarashina3.2 mini thinking",desc:"Thi\
nking (128k, effort, tools).",price:"Free Beta"},{id:"sarashina3.2v-nano-thinking",implementedAt:"20\
26-12-03",implementedRank:11807,quickEmoji:"\u{1F441}\uFE0F",name:"Sarashina3.2v nano thinking",desc:"\
Vision thinking (32k, 1 img).",price:"Free Beta"},{id:"sarashina3-nano",implementedAt:"2026-12-03",implementedRank:11806,
quickEmoji:"\u26A1",name:"Sarashina3 nano",desc:"Fast Japanese chat (128k).",price:"Free Beta"},{id:"\
sarashina3-guard",implementedAt:"2026-12-03",implementedRank:11805,quickEmoji:"\u{1F6E1}\uFE0F",name:"\
Sarashina3 guard",desc:"Safety guard (64k, T1\u2013T12).",price:"Free Beta"},{id:"sarashina3-embeddi\
ng",implementedAt:"2026-12-03",implementedRank:11804,quickEmoji:"\u{1F4D0}",name:"Sarashina3 embeddi\
ng",desc:"1536d embedding (8k).",price:"Free Beta"},{id:"sarashina3-rerank",implementedAt:"2026-12-0\
3",implementedRank:11803,quickEmoji:"\u{1F4CA}",name:"Sarashina3 rerank",desc:"Reranker (1\u201320 docs).",
price:"Free Beta"},{id:"sarashina3.2-translate",implementedAt:"2026-12-03",implementedRank:11802,quickEmoji:"\
\u{1F310}",name:"Sarashina3.2 translate",desc:"JA\u2194EN translate (5k chars).",price:"Free Beta"},
{id:"sarashina3.2-tts",implementedAt:"2026-12-03",implementedRank:11801,quickEmoji:"\u{1F50A}",name:"\
Sarashina3.2 TTS",desc:"Japanese TTS (2\u2013700 chars).",price:"Free Beta"},{id:"sarashina3.2-asr",
implementedAt:"2026-12-03",implementedRank:11800,quickEmoji:"\u{1F399}\uFE0F",name:"Sarashina3.2 ASR",
desc:"Japanese ASR (<=60s audio).",price:"Free Beta"}]},{category:"Anthropic Claude",icon:"fas fa-br\
ain text-orange-400",description:"Anthropic's latest deep reasoning models",items:[{id:"claude-opus-\
4-6",implementedAt:"2026-05-01",implementedRank:480,name:"Claude Opus 4.6",desc:"Most capable model \
for deep reasoning and complex tasks.",price:"In $5.00/1M, Out $25.00/1M"},{id:"claude-sonnet-4-6",implementedAt:"\
2026-05-01",implementedRank:481,name:"Claude Sonnet 4.6",desc:"Excellent balance of speed and intell\
igence with adaptive thinking.",price:"In $3.00/1M, Out $15.00/1M"}]},{category:"Audio (TTS)",icon:"\
fas fa-microphone text-red-400",description:"Text-to-Speech models",items:[{id:"gemini-3.8-flash-tts",
implementedAt:"2026-09-29",implementedRank:10423,quickEmoji:"\u{1F5E3}\uFE0F",name:"Gemini 3.8 Flash\
 TTS",desc:"Studio-grade expressive Google TTS with long-form multi-speaker stability.",price:"Text \
In $0.50/1M, Audio Out $9.00/1M"},{id:"gemini-3.8-flash-lite-tts",implementedAt:"2026-09-29",implementedRank:10424,
name:"Gemini 3.8 Flash-Lite TTS",desc:"Fast, cost-efficient Google TTS for high-volume speech.",price:"\
Text In $0.50/1M, Audio Out $6.00/1M"},{id:"gemini-3.1-flash-tts-preview",implementedAt:"2026-04-17",
implementedRank:4250,name:"Gemini 3.1 Flash TTS",desc:"Google TTS (Preview).",price:"Text In $1.00/1\
M, Audio Out $20.00/1M"},{id:"gpt-4o-mini-tts",implementedAt:"2026-03-01",implementedRank:250,name:"\
GPT-4o Mini TTS",desc:"OpenAI TTS.",price:"Text In $0.60/1M, Audio Out $12.00/1M"},{id:"gemini-2.5-f\
lash-preview-tts",implementedAt:"2026-02-10",implementedRank:160,name:"Gemini 2.5 Flash TTS",desc:"G\
oogle TTS (Preview).",price:"Text In $0.50/1M, Audio Out $10.00/1M"},{id:"gemini-2.5-pro-preview-tts",
implementedAt:"2026-02-10",implementedRank:161,name:"Gemini 2.5 Pro TTS",desc:"Google TTS Pro (Previ\
ew).",price:"Text In $1.00/1M, Audio Out $20.00/1M"},{id:"google-tts-studio",implementedAt:"2026-01-\
20",implementedRank:110,name:"Google TTS (Studio)",desc:"High fidelity studio voices.",price:"$160 /\
 1M chars"},{id:"google-tts-neural",implementedAt:"2026-01-20",implementedRank:111,name:"Google TTS \
(Neural2)",desc:"Standard neural voices.",price:"$16 / 1M chars"},{id:"grok-tts",implementedAt:"2026\
-05-27",implementedRank:5560,quickEmoji:"\u{1F50A}",name:"Grok TTS",desc:"xAI Text-to-Speech with ex\
pressive voices.",price:"$15.00 / 1M chars"}]},{category:"OpenAI Transcription",icon:"fas fa-closed-\
captioning text-emerald-400",description:"Speech-to-text models (audio in / text out)",items:[{id:"g\
pt-transcribe",implementedAt:"2026-07-29",implementedRank:6330,name:"GPT Transcribe",desc:"High-accu\
racy file and committed-turn transcription.",price:"$0.0045 / minute"},{id:"gpt-live-transcribe",implementedAt:"\
2026-07-29",implementedRank:6331,name:"GPT Live Transcribe",desc:"Low-latency realtime transcription\
.",price:"$0.017 / minute"}]},{category:"Realtime Audio (STS)",icon:"fas fa-headset text-cyan-400",description:"\
Realtime voice models (audio in / audio out)",items:[{id:"gpt-live-1",implementedAt:"2026-09-29",implementedRank:10425,
quickEmoji:"\u{1F4DE}",name:"GPT-Live 1",desc:"Full-duplex voice conversations with smooth interrupt\
ion handling; reasoning is delegated to GPT-5.6 Luna.",price:"$0.05 / minute + backend usage"},{id:"\
gpt-realtime-2.1",implementedAt:"2026-09-29",implementedRank:10421,quickEmoji:"\u{1F399}\uFE0F",name:"\
OpenAI Realtime 2.1",desc:"Speech-to-speech reasoning model with improved alphanumeric recognition, \
noise handling and interruptions.",price:"Audio In $32/1M, Audio Out $64/1M"},{id:"gpt-realtime-2.1-\
mini",implementedAt:"2026-09-29",implementedRank:10422,name:"OpenAI Realtime 2.1 Mini",desc:"Faster,\
 lower-cost realtime voice model.",price:"Audio In $10/1M, Audio Out $20/1M"},{id:"gpt-realtime-2",implementedAt:"\
2026-05-11",implementedRank:5080,name:"OpenAI Realtime 2",desc:"Previous-generation speech-to-speech\
 reasoning model.",price:"Audio In $32/1M, Audio Out $64/1M"},{id:"gpt-realtime-translate",implementedAt:"\
2026-05-11",implementedRank:5081,name:"OpenAI Realtime Translate",desc:"Streaming speech-to-speech t\
ranslation.",price:"$0.034 / minute"},{id:"gpt-realtime-whisper",implementedAt:"2026-05-11",implementedRank:5082,
name:"OpenAI Realtime Whisper",desc:"Streaming speech-to-text (transcription).",price:"$0.017 / minu\
te"},{id:"gpt-realtime-1.5",implementedAt:"2026-02-24",implementedRank:2530,name:"OpenAI Realtime 1.\
5",desc:"Latest OpenAI speech-to-speech flagship model.",price:"Audio In $32/1M, Audio Out $64/1M"},
{id:"gpt-realtime",implementedAt:"2026-02-24",implementedRank:2531,name:"OpenAI Realtime",desc:"Open\
AI realtime speech-to-speech model.",price:"Audio In $32/1M, Audio Out $64/1M"},{id:"gpt-realtime-mi\
ni",implementedAt:"2026-02-24",implementedRank:2532,name:"OpenAI Realtime Mini",desc:"Lower-latency,\
 smaller realtime model.",price:"Audio In $10/1M, Audio Out $20/1M"},{id:"gemini-2.5-flash-native-au\
dio-preview-12-2025",implementedAt:"2026-01-15",implementedRank:90,name:"Gemini 2.5 Flash Native Aud\
io (Live)",desc:"Google Live native audio model.",price:"Audio In $3.00/1M, Audio Out $12.00/1M"},{id:"\
gemini-3.1-flash-live-preview",implementedAt:"2026-03-29",implementedRank:3870,name:"Gemini 3.1 Flas\
h Live",desc:"Google Live native audio model.",price:"Audio In $3.00/1M (~$0.005/min), Out $12.00/1M"},
{id:"gemini-3.8-live",implementedAt:"2026-09-20",implementedRank:9181,quickEmoji:"\u{1F534}",name:"G\
emini 3.8 Flash Live",desc:"Low-latency audio-to-audio Live API model with interleaved reasoning and\
 asynchronous function calling.",price:"See Gemini API pricing"},{id:"gemini-3.8-live-extended-think\
ing",implementedAt:"2026-09-20",implementedRank:9182,quickEmoji:"\u{1F9E0}",name:"Gemini 3.8 Live Ex\
tended Thinking",desc:"Live audio-to-audio model with configurable background reasoning for complex \
multi-step interactions.",price:"See Gemini API pricing"},{id:"gemini-3.5-live-translate-preview",implementedAt:"\
2026-08-25",implementedRank:8523,quickEmoji:"\u{1F310}",name:"Gemini 3.5 Live Translate",desc:"Low-l\
atency real-time speech-to-speech translation supporting 70+ languages.",price:"Audio In $3.50/1M, A\
udio Out $21.00/1M"},{id:"grok-voice-3.0",implementedAt:"2026-10-15",implementedRank:10911,quickEmoji:"\
\u{1F3A4}",name:"Grok Voice 3.0",desc:"Current xAI speech-to-speech model.",price:"$0.08 / min ($4.8\
0 / hr) audio + $0.004 / text input"},{id:"grok-voice-think-fast-2.0",implementedAt:"2026-08-25",implementedRank:8502,
name:"Grok Voice Think Fast 2.0",desc:"Previous xAI speech-to-speech model.",price:"$0.08 / min ($4.\
80 / hr) audio + $0.004 / text input"},{id:"grok-voice-transcribe-2.0",implementedAt:"2026-09-24",implementedRank:10261,
name:"Grok Voice Transcribe 2.0 (Live)",desc:"xAI streaming speech-to-text.",price:"$0.20 / hr"},{id:"\
grok-voice-transcribe-2.0-file",implementedAt:"2026-10-09",implementedRank:10721,name:"Grok Voice Tr\
anscribe 2.0",desc:"xAI speech-to-text for recorded clips and files.",price:"$0.10 / hr"},{id:"grok-\
voice-latest",implementedAt:"2026-05-27",implementedRank:5550,name:"Grok Voice Latest",desc:"Alias f\
or Grok Voice 3.0.",price:"$0.08 / min ($4.80 / hr) audio + $0.004 / text input"},{id:"grok-voice-th\
ink-fast-1.0",implementedAt:"2026-05-11",implementedRank:5140,name:"Grok Voice Think Fast 1.0",desc:"\
Deprecated xAI realtime voice model retained for history compatibility.",price:"$0.05 / min ($3.00 /\
 hr)",deprecated:!0},{id:"grok-voice-fast-1.0",implementedAt:"2026-05-01",implementedRank:500,name:"\
Grok Voice Fast 1.0",desc:"Legacy xAI realtime voice model retained for history compatibility.",price:"\
$0.05 / min ($3.00 / hr)",deprecated:!0},{id:"grok-voice-agent",implementedAt:"2026-04-01",implementedRank:380,
name:"Grok Voice Agent",desc:"xAI realtime voice agent API.",price:"$0.05 / min (Realtime)",deprecated:!0}]},
{category:"Gemini Agent / Specialized",icon:"fas fa-robot text-indigo-400",description:"Gemini agent\
 and specialized models",items:[{id:"gemini-robotics-er-2-preview",implementedAt:"2026-08-25",implementedRank:8515,
name:"Gemini Robotics ER 2",desc:"Embodied reasoning model for robots with advanced video understand\
ing.",price:"In $2.00/1M, Out $8.00/1M"},{id:"deep-research-preview-04-2026",implementedAt:"2026-08-\
25",implementedRank:8514,quickEmoji:"\u{1F50E}",name:"Gemini Deep Research",desc:"Agentic multi-step\
 research producing comprehensive cited reports.",price:"Standard Gemini rates + tool usage fees"},{
id:"deep-research-max-preview-04-2026",implementedAt:"2026-08-25",implementedRank:8513,name:"Gemini \
Deep Research Max",desc:"Maximum-comprehension research agent over hundreds of sources.",price:"Stan\
dard Gemini rates + tool usage fees"},{id:"antigravity-preview-05-2026",implementedAt:"2026-08-25",implementedRank:8512,
name:"Antigravity Agent",desc:"Managed agent that plans, runs code, manages files, and browses the w\
eb in a sandbox.",price:"Standard Gemini rates (sandbox compute free during preview)"},{id:"gemini-2\
.5-computer-use-preview-10-2025",implementedAt:"2026-08-25",implementedRank:8511,name:"Gemini 2.5 Co\
mputer Use",desc:"Browser / desktop control agent model for UI automation.",price:"In $1.25/1M (\u2264200\
k), Out $10.00/1M (\u2264200k)"},{id:"gemini-embedding-2",implementedAt:"2026-08-25",implementedRank:8510,
name:"Gemini Embedding 2",desc:"Multimodal embedding model (text / image / audio / video / PDF).",price:"\
Text In $0.20/1M, Image $0.45/1M"}]},{category:"Ideogram",icon:"fas fa-paint-brush text-pink-400",description:"\
Ideogram image generation with strong text rendering. Ideogram 4.6 and 4.5 also support multi-turn p\
recise editing.",items:[{id:"ideogram-4.6",implementedAt:"2026-11-28",implementedRank:11700,quickEmoji:"\
\u{1F5BC}\uFE0F",name:"Ideogram 4.6",desc:"Newest Ideogram model: native up to 4K generation and mul\
ti-step precise editing that keeps unedited pixels intact.",price:"from $0.008 / image (up to 2K ver\
y low) to $0.60 / image (4K high edit)"},{id:"ideogram-4.5",implementedAt:"2026-10-03",implementedRank:10474,
quickEmoji:"\u{1F5BC}\uFE0F",name:"Ideogram 4.5",desc:"Latest Ideogram model: native 2K generation a\
nd precise multi-turn editing that keeps unedited pixels intact.",price:"from $0.008 / image (1K ver\
y low) to $0.22 / image (2K high)"},{id:"ideogram-4.0",implementedAt:"2026-10-03",implementedRank:10473,
name:"Ideogram 4.0",desc:"Previous-generation Ideogram model with up to 2K output and structured pro\
mpts. Text-to-image only.",price:"Priced per image by rendering speed"},{id:"ideogram-3.0",implementedAt:"\
2026-10-03",implementedRank:10472,name:"Ideogram 3.0",desc:"Text-to-image with style types and negat\
ive prompts. Text-to-image only.",price:"Priced per image by rendering speed"},{id:"ideogram-2a",implementedAt:"\
2026-10-03",implementedRank:10471,name:"Ideogram 2a",desc:"Fast, lower-cost Ideogram 2 model. Text-t\
o-image only.",price:"Priced per image by rendering speed"},{id:"ideogram-2.0",implementedAt:"2026-1\
0-03",implementedRank:10470,name:"Ideogram 2.0",desc:"Ideogram 2.0 with style types and negative pro\
mpts. Text-to-image only.",price:"Priced per image by rendering speed"}]},{category:"Local Image Ups\
caler",icon:"fas fa-wand-magic-sparkles text-sky-400",description:"100% on-device client-side image \
super-resolution & denoising (zero server processing, no API key required).",items:[{id:"waifu2x",implementedAt:"\
2026-12-09",implementedRank:12e3,quickEmoji:"\u2728",name:"Waifu2x (Local)",desc:"On-device Waifu2x \
super-resolution & denoising (SwinUNet / CUNet, art / art_scan / photo, 1x\u20134x, WebGPU/WASM). Zero se\
rver processing.",price:"Free (On-Device)"},{id:"realesrgan",implementedAt:"2026-12-09",implementedRank:12001,
quickEmoji:"\u{1F50D}",name:"Real-ESRGAN (Local)",desc:"On-device Real-ESRGAN super-resolution (Gene\
ral v3 with denoise strength, x4plus, x2plus, Anime 6B, AnimeVideo v3, 1x\u20134x, WebGPU/WASM). Zero ser\
ver processing.",price:"Free (On-Device)"}]},{category:"Grok Imagine",icon:"fas fa-magic text-blue-4\
00",description:"Grok generation models",items:[{id:"grok-imagine-image-2.0",implementedAt:"2026-08-\
22",implementedRank:8250,quickEmoji:"\u{1F3A8}",name:"Grok Imagine Image 2.0",desc:"Precise image ge\
neration and editing with 1K/2K output and low/medium quality control.",price:"from $0.04 / image"},
{id:"grok-imagine-image-quality",implementedAt:"2026-05-09",implementedRank:5020,name:"Grok Imagine \
Image Quality",desc:"Next-gen Grok image generation with 1K/2K support.",price:"$0.05 / image"},{id:"\
grok-imagine-image",implementedAt:"2026-01-30",implementedRank:520,name:"Grok Imagine Image",desc:"L\
atest Grok image generation.",price:"$0.02 / image"},{id:"grok-imagine-image-pro",implementedAt:"202\
6-02-01",implementedRank:530,name:"Grok Imagine Image Pro",desc:"Discontinued by xAI. Retained for c\
hat history compatibility.",price:"$0.07 / image",deprecated:!0},{id:"grok-imagine-video-1.5-lite",implementedAt:"\
2026-10-20",implementedRank:11061,quickEmoji:"\u{1F3AC}",name:"Grok Imagine Video 1.5 Lite",desc:"Lo\
w-cost text/image-to-video with lip-synced audio, 1\u201315 seconds. 1080p is upscaled from 720p. No refe\
rence images, voice references, or keyframes.",price:"480p $0.02/s, 720p $0.03/s, 1080p $0.14/s; ima\
ge input $0.01/image"},{id:"grok-imagine-video-1.5",implementedAt:"2026-08-25",implementedRank:8501,
quickEmoji:"\u{1F3AC}",name:"Grok Imagine Video 1.5",desc:"Current xAI video generation model with 1\
080p text/image-to-video support.",price:"$0.080 / second"},{id:"grok-imagine-video",implementedAt:"\
2026-01-30",implementedRank:530,name:"Grok Imagine Video",desc:"Legacy Grok video generation.",price:"\
$0.05 / second"}]},{category:"xAI Grok",icon:"fas fa-rocket text-white",description:"Models by xAI",
items:[{id:"grok-4.6",implementedAt:"2026-08-19",implementedRank:8161,name:"Grok 4.6",desc:"Frontier\
 model for coding, agentic tasks, and knowledge work.",price:"In $2.00/1M, Out $6.00/1M"},{id:"grok-\
4.5",implementedAt:"2026-08-19",implementedRank:8160,name:"Grok 4.5",desc:"Intelligent coding model \
for agentic software and engineering tasks.",price:"In $2.00/1M, Out $6.00/1M"},{id:"grok-4.3",implementedAt:"\
2026-05-27",implementedRank:5530,name:"Grok 4.3",desc:"Most intelligent and fastest flagship model.",
price:"In $1.25/1M, Out $2.50/1M"},{id:"grok-build-0.1",implementedAt:"2026-05-27",implementedRank:5520,
quickEmoji:"\u{1F6E0}\uFE0F",name:"Grok Build 0.1 (Coding)",desc:"Fast agentic coding model with vis\
ion and reasoning support.",price:"In $1.00/1M, Out $2.00/1M"},{id:"grok-4.20-0309-reasoning",implementedAt:"\
2026-08-25",implementedRank:8503,name:"Grok 4.20 (Reasoning, 0309)",desc:"Dated Grok 4.20 reasoning \
release.",price:"In $1.25/1M, Out $2.50/1M"},{id:"grok-4.20-0309-non-reasoning",implementedAt:"2026-\
08-25",implementedRank:8504,name:"Grok 4.20 (Non-Reasoning, 0309)",desc:"Dated Grok 4.20 standard re\
lease.",price:"In $1.25/1M, Out $2.50/1M"},{id:"grok-4.20-multi-agent-0309",implementedAt:"2026-08-2\
5",implementedRank:8505,name:"Grok 4.20 Multi-Agent (0309)",desc:"Dated Grok 4.20 multi-agent releas\
e.",price:"In $1.25/1M, Out $2.50/1M"},{id:"grok-4.20-reasoning",implementedAt:"2026-04-09",implementedRank:4e3,
name:"Grok 4.20 (Reasoning)",desc:"Flagship reasoning model.",price:"In $1.25/1M, Out $2.50/1M"},{id:"\
grok-4.20-non-reasoning",implementedAt:"2026-04-09",implementedRank:4001,name:"Grok 4.20 (Non-Reason\
ing)",desc:"Flagship standard model.",price:"In $1.25/1M, Out $2.50/1M"},{id:"grok-4.20-multi-agent",
implementedAt:"2026-04-09",implementedRank:4002,name:"Grok 4.20 Multi-Agent",desc:"Agentic flagship \
model.",price:"In $1.25/1M, Out $2.50/1M"},{id:"grok-4-1-fast-reasoning",implementedAt:"2026-03-01",
implementedRank:280,name:"Grok 4.1 Fast (Reasoning)",desc:"Fast with reasoning capabilities.",price:"\
In $0.20/1M, Out $0.50/1M",deprecated:!0},{id:"grok-4-1-fast-non-reasoning",implementedAt:"2026-03-0\
1",implementedRank:281,name:"Grok 4.1 Fast (Non-Reasoning)",desc:"Fast standard model.",price:"In $0\
.20/1M, Out $0.50/1M",deprecated:!0},{id:"grok-4-fast-reasoning",implementedAt:"2026-02-01",implementedRank:150,
name:"Grok 4 Fast (Reasoning)",desc:"Previous gen reasoning.",price:"In $0.20/1M, Out $0.50/1M",deprecated:!0},
{id:"grok-4-fast-non-reasoning",implementedAt:"2026-02-01",implementedRank:151,name:"Grok 4 Fast (No\
n-Reasoning)",desc:"Previous gen standard.",price:"In $0.20/1M, Out $0.50/1M",deprecated:!0}]}],WELCOME_QUICK_START_LIMIT=5,
listModelsFlat=l(()=>{const e=[];return MODELS.forEach(t=>{(t.items||[]).forEach(n=>{n&&n.id&&e.push(
n)})}),e},"listModelsFlat"),compareModelsByImplementedAt=l((e,t)=>{const n=String(e&&e.implementedAt||
""),i=String(t&&t.implementedAt||"");if(n!==i)return i.localeCompare(n);const a=Number(e&&e.implementedRank||
0),o=Number(t&&t.implementedRank||0);return a!==o?o-a:String(e&&e.id||"").localeCompare(String(t&&t.
id||""))},"compareModelsByImplementedAt"),getRecentModelsForQuickStart=l((e=WELCOME_QUICK_START_LIMIT)=>listModelsFlat().
filter(t=>t&&t.id&&!t.deprecated&&t.implementedAt).sort(compareModelsByImplementedAt).slice(0,Math.max(
0,Number(e)||0)),"getRecentModelsForQuickStart"),renderWelcomeQuickStart=l(()=>{const e=get("welcome\
-quick-start");if(!e)return;const t=getRecentModelsForQuickStart(WELCOME_QUICK_START_LIMIT),n=l(i=>{
const a=i.map((d,m)=>`<button type="button" class="welcome-btn p-3 rounded text-sm text-left transit\
ion btn-hover slide-in-animate" style="animation-delay:${(.1+m*.02).toFixed(2)}s" onclick="applyProm\
ptPreset('${String(d.id).replace(/'/g,"\\'")}')">\u2699 ${escapeHtml(d.name)}</button>`),o=Math.max(
0,WELCOME_QUICK_START_LIMIT-a.length),r=t.slice(0,o).map((d,m)=>{const g=(.1+m*.02).toFixed(2),b=d.quickEmoji?
`${escapeHtml(String(d.quickEmoji))} `:"",y=escapeHtml(String(d.name||d.id)),w=String(d.id).replace(
/\\/g,"\\\\").replace(/'/g,"\\'");return`<button type="button" class="welcome-btn p-3 rounded text-s\
m text-left transition btn-hover slide-in-animate" style="animation-delay: ${g}s" onclick="quickStar\
t('${w}')">${b}${y}</button>`}),c=`<button type="button" class="text-xs text-gray-400 hover:text-whi\
te" onclick="managePromptPresets()">${i.length?"\u30D7\u30EA\u30BB\u30C3\u30C8\u3092\u7BA1\u7406":"\u8A2D\
\u5B9A\u30D7\u30EA\u30BB\u30C3\u30C8\u3092\u4F5C\u6210"}</button>`;e.innerHTML=[...a,...r].join("")+
`<div class="col-span-full text-center pt-1">${c}</div>`},"render");fetch("/api/prompt-presets").then(
i=>i.ok?i.json():{presets:[]}).then(i=>n(Array.isArray(i.presets)?i.presets:[])).catch(()=>n([]))},"\
renderWelcomeQuickStart"),normalizeModelApiKeyMap=l(e=>{if(!e||typeof e!="object")return{};const t={};
return Object.entries(e).forEach(([n,i])=>{const a=String(n||"").trim(),o=String(i||"").trim();!a||!o||
(t[a]=o)}),t},"normalizeModelApiKeyMap"),MODEL_NAME_BY_ID=(()=>{const e=new Map;return MODELS.forEach(
t=>{(t.items||[]).forEach(n=>{const i=String(n.id||"").trim();!i||e.has(i)||e.set(i,String(n.name||i))})}),
e})(),getModelNameById=l(e=>{const t=String(e||"").trim();return t?MODEL_NAME_BY_ID.get(t)||t:""},"g\
etModelNameById"),maskApiKeyPreview=l(e=>{const t=String(e||"");return t?t.length<=8?"********":`${t.
slice(0,4)}...${t.slice(-4)}`:""},"maskApiKeyPreview"),isGeminiApiModel=l(e=>{const t=String(e||"").
toLowerCase().trim();return t.startsWith("gemini")||t.startsWith("veo-")||t.startsWith("lyria-")||t.
startsWith("deep-research-")||t.startsWith("antigravity-")},"isGeminiApiModel"),currentGeminiBackend=l(
()=>{const e=get("set-gemini-backend");return normalizeGeminiBackend(e?e.value:"gemini_api")},"curre\
ntGeminiBackend"),geminiFreeTierChecked=l(()=>{const e=get("enable-gemini-free-tier");return!!(e&&e.
checked)},"geminiFreeTierChecked"),getModelProviderInfo=l(e=>{const t=String(e||"").toLowerCase().trim();
return t?isGeminiApiModel(t)?geminiFreeTierChecked()&&currentGeminiBackend()!=="vertex_ai"?{provider:"\
gemini",keyField:"gemini_free_key",inputId:"set-gemini-free",label:"Gemini API Key\uFF08\u7121\u6599\u67A0\uFF09"}:
{provider:"gemini",keyField:"gemini_key",inputId:"set-gemini",label:"Gemini API Key\uFF08\u6709\u6599\u67A0\uFF09"}:
t.startsWith("gpt")||t.startsWith("o1")||t.startsWith("o3")?{provider:"openai",keyField:"openai_key",
inputId:"set-openai",label:"OpenAI API Key"}:t.startsWith("deepseek")?{provider:"deepseek",keyField:"\
deepseek_key",inputId:"set-deepseek",label:"DeepSeek API Key"}:t.startsWith("glm-")?{provider:"zai",
keyField:"zai_key",inputId:"set-zai",label:"Z.AI API Key"}:t.startsWith("kimi")?{provider:"kimi",keyField:"\
kimi_key",inputId:"set-kimi",label:"Kimi (Moonshot) API Key"}:t.startsWith("mistral")?{provider:"mis\
tral",keyField:"mistral_key",inputId:"set-mistral",label:"Mistral API Key"}:t.startsWith("ideogram")?
{provider:"ideogram",keyField:"ideogram_key",inputId:"set-ideogram",label:"Ideogram API Key"}:t.startsWith(
"sarashina")?{provider:"sarashina",keyField:"sarashina_key",inputId:"set-sarashina",label:"Sarashina\
 API Key"}:t.startsWith("claude")?{provider:"anthropic",keyField:"anthropic_key",inputId:"set-anthro\
pic",label:"Anthropic API Key"}:t.startsWith("grok")?{provider:"xai",keyField:"xai_key",inputId:"set\
-xai",label:"xAI (Grok) API Key"}:t.startsWith("google")?{provider:"google",keyField:"google_key",inputId:"\
set-google-key",label:"Google API Key (TTS)"}:{provider:"openai",keyField:"openai_key",inputId:"set-\
openai",label:"OpenAI API Key"}:null},"getModelProviderInfo"),setModelApiKeyPanelOpen=l(e=>{const t=get(
"model-api-keys-panel"),n=get("toggle-model-api-keys-btn");if(!t||!n)return;const i=!!e;t.classList.
toggle("hidden",!i),n.innerText=i?"\u30E2\u30C7\u30EB\u5225API\u30AD\u30FC\u8A2D\u5B9A\u3092\u9589\u3058\u308B":
"\u30E2\u30C7\u30EB\u5225\u306EAPI\u30AD\u30FC\u3092\u8A2D\u5B9A\u3059\u308B"},"setModelApiKeyPanelO\
pen"),syncModelApiKeyModelOptions=l(()=>{const e=get("model-api-key-model");if(!e)return;const t=e.value||
"";e.innerHTML="";const n=document.createElement("option");n.value="",n.textContent="\u30E2\u30C7\u30EB\u3092\u9078\u629E",
e.appendChild(n),MODELS.forEach(i=>{const a=Array.isArray(i.items)?i.items.filter(r=>!r.deprecated):
[];if(!a.length)return;const o=document.createElement("optgroup");o.label=String(i.category||"Models"),
a.forEach(r=>{const c=String(r.id||"").trim();if(!c)return;const d=document.createElement("option");
d.value=c,d.textContent=`${String(r.name||c)} (${c})`,o.appendChild(d)}),o.children.length>0&&e.appendChild(
o)}),t&&Array.from(e.options).some(a=>a.value===t)&&(e.value=t)},"syncModelApiKeyModelOptions"),renderModelApiKeyList=l(
()=>{const e=get("model-api-key-list");if(!e)return;modelApiKeyMap=normalizeModelApiKeyMap(modelApiKeyMap);
const t=Object.entries(modelApiKeyMap).sort((n,i)=>n[0].localeCompare(i[0]));if(e.innerHTML="",!t.length){
const n=document.createElement("div");n.className="text-[11px] text-gray-500",n.textContent="\u30E2\u30C7\u30EB\u5225\u30AD\u30FC\u306F\
\u672A\u8A2D\u5B9A\u3067\u3059\u3002",e.appendChild(n);return}t.forEach(([n,i])=>{const a=document.createElement(
"div");a.className="flex items-center justify-between gap-3 rounded border border-gray-700 bg-gray-9\
00/70 px-3 py-2";const o=document.createElement("div");o.className="min-w-0";const r=document.createElement(
"div");r.className="text-[11px] text-gray-200 truncate",r.textContent=`${getModelNameById(n)} (${n})`;
const c=document.createElement("div");c.className="text-[10px] text-cyan-300 font-mono",c.textContent=
maskApiKeyPreview(i),o.appendChild(r),o.appendChild(c);const d=document.createElement("button");d.type=
"button",d.className="text-[10px] bg-red-700/80 hover:bg-red-600 text-white px-2 py-1 rounded font-b\
old btn-hover shrink-0",d.textContent="\u524A\u9664",d.onclick=()=>{delete modelApiKeyMap[n],renderModelApiKeyList(),
showToast(`\u30E2\u30C7\u30EB\u5225API\u30AD\u30FC\u3092\u524A\u9664: ${n}`,"success")},a.appendChild(
o),a.appendChild(d),e.appendChild(a)})},"renderModelApiKeyList"),bindModelApiKeySettingsControls=l(()=>{
const e=get("toggle-model-api-keys-btn");e&&!e.dataset.bound&&(e.dataset.bound="1",e.addEventListener(
"click",()=>{const i=get("model-api-keys-panel");setModelApiKeyPanelOpen(i?i.classList.contains("hid\
den"):!0)}));const t=get("model-api-key-apply-btn");t&&!t.dataset.bound&&(t.dataset.bound="1",t.addEventListener(
"click",()=>{const i=get("model-api-key-model"),a=get("model-api-key-input"),o=i?String(i.value||"").
trim():"",r=a?String(a.value||"").trim():"";if(!o){showToast("\u30E2\u30C7\u30EB\u3092\u9078\u629E\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}if(!r){showToast("API\u30AD\u30FC\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}modelApiKeyMap=normalizeModelApiKeyMap(modelApiKeyMap),modelApiKeyMap[o]=r,a&&(a.
value=""),renderModelApiKeyList(),showToast(`\u30E2\u30C7\u30EB\u5225API\u30AD\u30FC\u3092\u8A2D\u5B9A: ${o}`,
"success")}));const n=get("model-api-key-input");n&&!n.dataset.bound&&(n.dataset.bound="1",n.addEventListener(
"keydown",i=>{if(i.key==="Enter"){i.preventDefault();const a=get("model-api-key-apply-btn");a&&a.click()}})),
syncModelApiKeyModelOptions(),renderModelApiKeyList(),setModelApiKeyPanelOpen(!1)},"bindModelApiKeyS\
ettingsControls");let activeModelTag="all";const MODEL_TAGS=["all","openai","gemini","anthropic","ki\
mi","deepseek","zai","mistral","ideogram","xai","image","video","audio","music","transcription","ocr",
"reasoning","fast","agent","agentic view"],MINIMAL_SLASH_COMMANDS=[{id:"options",label:"/options",description:"\
\uFF0B\u30E1\u30CB\u30E5\u30FC\u3092\u958B\u304F",icon:"fa-plus",kind:"minimal",action:"options"},{id:"\
attach",label:"/attach",description:"\u30D5\u30A1\u30A4\u30EB\u6DFB\u4ED8\u3092\u958B\u304F",icon:"f\
a-paperclip",kind:"minimal",itemKey:"attach"},{id:"voice",label:"/voice",description:"Voice Input\u3092\u958B\u59CB\
\u30FB\u505C\u6B62",icon:"fa-microphone",kind:"minimal",itemKey:"voice-input"},{id:"paste",label:"/p\
aste",description:"\u30EA\u30C3\u30C1\u8CBC\u308A\u4ED8\u3051\u3092\u958B\u304F",icon:"fa-paste",kind:"\
minimal",itemKey:"rich-paste"},{id:"canvas",label:"/canvas",description:"Canvas\u3092\u5207\u308A\u66FF\u3048\u308B\uFF08on / off\uFF09",
icon:"fa-window-restore",kind:"minimal",itemKey:"canvas"},{id:"coding",label:"/coding",description:"\
Coding\u3092\u5207\u308A\u66FF\u3048\u308B\uFF08on / off\uFF09",icon:"fa-code-branch",kind:"minimal",
itemKey:"coding"},{id:"fast",label:"/fast",description:"\u9AD8\u901F\u30E2\u30FC\u30C9\u3092\u5207\u308A\u66FF\u3048\u308B\uFF08on / off\uFF09",
icon:"fa-bolt",kind:"minimal",itemKey:"fast"},{id:"gemini-free",label:"/gemini-free",description:"Ge\
mini\u7121\u6599\u67A0API\u3092\u5207\u308A\u66FF\u3048\u308B\uFF08on / off\uFF09",icon:"fa-tag",kind:"\
minimal",itemKey:"gemini-free"},{id:"gemini-flex",label:"/gemini-flex",description:"Gemini Flex\u63A8\u8AD6\uFF08\u4F4E\u512A\
\u5148\u5EA6\u30FB50%\u6599\u91D1\uFF09\u3092\u5207\u308A\u66FF\u3048\u308B\uFF08on / off\uFF09",icon:"\
fa-gauge-simple-high",kind:"minimal",itemKey:"gemini-flex"},{id:"search",label:"/search",description:"\
Search\u3092\u5207\u308A\u66FF\u3048\u308B\uFF08on / off\uFF09",icon:"fa-search",kind:"minimal",itemKey:"\
search"},{id:"urls",label:"/urls",description:"URLs\u3092\u5207\u308A\u66FF\u3048\u308B\uFF08on / off\uFF09",
icon:"fa-link",kind:"minimal",itemKey:"urls"},{id:"maps",label:"/maps",description:"Maps\u3092\u5207\u308A\u66FF\u3048\u308B\uFF08on / \
off\uFF09",icon:"fa-map-location-dot",kind:"minimal",itemKey:"maps"},{id:"python",label:"/python",description:"\
Python\u3092\u5207\u308A\u66FF\u3048\u308B\uFF08on / off\uFF09",icon:"fa-code",kind:"minimal",itemKey:"\
python"},{id:"file",label:"/file",description:"File\u3092\u5207\u308A\u66FF\u3048\u308B\uFF08on / off\uFF09",
icon:"fa-file-lines",kind:"minimal",itemKey:"file"},{id:"mcp",label:"/mcp",description:"MCP\u3092\u5207\u308A\u66FF\u3048\u308B\uFF08on\
 / off\uFF09",icon:"fa-plug",kind:"minimal",itemKey:"mcp"},{id:"sysprompt",label:"/sysprompt",description:"\
SysPrompt\u3092\u5207\u308A\u66FF\u3048\u308B\uFF08on / off\uFF09",icon:"fa-terminal",kind:"minimal",
itemKey:"sysprompt"},{id:"thinking",label:"/thinking",description:"Thinking\u306E\u5024\u3092\u9078\u629E\uFF08off / min / low / m\
id / high / xhigh / max\uFF09",icon:"fa-brain",kind:"minimal",itemKey:"thinking",requiresArgument:!0,
autocompleteArgument:!0},{id:"thinking-off",label:"/thinking off",description:"Thinking\u3092OFF\u306B\u3059\u308B",
icon:"fa-brain",kind:"minimal",itemKey:"thinking",presetArgument:"off"},{id:"thinking-min",label:"/t\
hinking min",description:"Thinking\u3092Min\u306B\u3059\u308B",icon:"fa-brain",kind:"minimal",itemKey:"\
thinking",presetArgument:"min"},{id:"thinking-low",label:"/thinking low",description:"Thinking\u3092Low\u306B\u3059\
\u308B",icon:"fa-brain",kind:"minimal",itemKey:"thinking",presetArgument:"low"},{id:"thinking-mid",label:"\
/thinking mid",description:"Thinking\u3092Mid\u306B\u3059\u308B",icon:"fa-brain",kind:"minimal",itemKey:"\
thinking",presetArgument:"mid"},{id:"thinking-high",label:"/thinking high",description:"Thinking\u3092Hig\
h\u306B\u3059\u308B",icon:"fa-brain",kind:"minimal",itemKey:"thinking",presetArgument:"high"},{id:"s\
afety",label:"/safety",description:"Safety\u3092\u8ABF\u6574",icon:"fa-shield-halved",kind:"minimal",
itemKey:"safety",requiresArgument:!0,argumentHint:"Safety\u3092\u5165\u529B\uFF08default / none\uFF09..."},
{id:"promptcache",label:"/promptcache",description:"PromptCache\u3092\u5207\u308A\u66FF\u3048\u308B\uFF08on / off\uFF09",
icon:"fa-database",kind:"minimal",itemKey:"promptcache"},{id:"compress",label:"/compress",description:"\
Compress\u3092\u5207\u308A\u66FF\u3048\u308B\uFF08on / off\uFF09",icon:"fa-compress-alt",kind:"minim\
al",itemKey:"compress"},{id:"tempchat",label:"/tempchat",description:"\u4E00\u6642\u30C1\u30E3\u30C3\u30C8\u3092\u5207\u308A\u66FF\u3048\u308B\uFF08on / off\uFF09",
icon:"fa-hourglass-half",kind:"minimal",itemKey:"tempchat"}],SLASH_COMMANDS=[{id:"settings",label:"/\
settings",description:"AI\u3067\u81EA\u7136\u8A00\u8A9E\u3092\u4F7F\u3063\u3066\u8A2D\u5B9A\u3092\u5909\u66F4\uFF08\u73FE\u5728\u9078\u629E\u4E2D\u306E\u30E2\u30C7\u30EB\u3092\u4F7F\u7528\uFF09",
icon:"fa-cog",example:"\u30C7\u30D5\u30A9\u30EB\u30C8\u30E2\u30C7\u30EB\u3092 gemini-2.5-flash \u306B\u5909\u66F4\u3057\u3066 thinking \u3092\u30AA\u30F3\u306B"},
...MINIMAL_SLASH_COMMANDS];let slashSuggestionsVisible=!1,slashSelectedIndex=0,lastSlashFilter=null,
pendingSlashCommand=null;const AI_SETTINGS_CONVERSATION_KEY=`ai-settings-conversation:${typeof CHAT_CONFIG!=
"undefined"&&CHAT_CONFIG.currentUsername||"anonymous"}`;let aiSettingsConversation=[];function loadAiSettingsConversation(){
try{const e=sessionStorage.getItem(AI_SETTINGS_CONVERSATION_KEY),t=e?JSON.parse(e):[];return Array.isArray(
t)?t.filter(n=>n&&(n.role==="user"||n.role==="assistant")&&typeof n.content=="string").slice(-10).map(
n=>({role:n.role,content:n.content.slice(0,1600)})):[]}catch{return[]}}l(loadAiSettingsConversation,
"loadAiSettingsConversation");function persistAiSettingsConversation(){try{sessionStorage.setItem(AI_SETTINGS_CONVERSATION_KEY,
JSON.stringify(aiSettingsConversation.slice(-10)))}catch{}}l(persistAiSettingsConversation,"persistA\
iSettingsConversation");function clearAiSettingsConversation(){aiSettingsConversation=[];try{sessionStorage.
removeItem(AI_SETTINGS_CONVERSATION_KEY)}catch{}}l(clearAiSettingsConversation,"clearAiSettingsConve\
rsation");function appendAiSettingsConversation(e,t){const n=String(t||"").trim();n&&(aiSettingsConversation.
push({role:e,content:n.slice(0,1600)}),aiSettingsConversation=aiSettingsConversation.slice(-10),persistAiSettingsConversation())}
l(appendAiSettingsConversation,"appendAiSettingsConversation"),aiSettingsConversation=loadAiSettingsConversation();
function summarizeAiSettingsConversationValues(e,t){const n=Object.entries(e||{}),i=t==="inspect"?"\u73FE\
\u5728\u306E\u8A2D\u5B9A\u3092\u78BA\u8A8D\u3057\u307E\u3057\u305F\u3002":"\u8A2D\u5B9A\u3092\u66F4\u65B0\u3057\u307E\u3057\u305F\u3002",
a=n.map(([o,r])=>`${o}: ${formatAiSettingValue(r).slice(0,180)}`).join(`
`);return`${i}${a?`
${a}`:""}`.slice(0,1600)}l(summarizeAiSettingsConversationValues,"summarizeAiSettingsConversationVal\
ues");let skillSuggestionsVisible=!1,skillSelectedIndex=0;const STS_MODELS=new Set(["gpt-transcribe",
"gpt-live-transcribe","gpt-live-1","gpt-realtime-2.1","gpt-realtime-2.1-mini","gpt-realtime-2","gpt-\
realtime-translate","gpt-realtime-whisper","gpt-realtime-1.5","gpt-realtime","gpt-realtime-mini","ge\
mini-2.5-flash-native-audio-preview-12-2025","gemini-3.1-flash-live-preview","gemini-3.8-live","gemi\
ni-3.8-live-extended-thinking","gemini-3.5-live-translate-preview","gemini-3.5-transcribe-live","gro\
k-voice-3.0","grok-voice-think-fast-2.0","grok-voice-latest","grok-voice-think-fast-1.0","grok-voice\
-fast-1.0","grok-voice-agent","grok-voice-transcribe-2.0","grok-voice-transcribe-2.0-file"]),FILE_BASE_URL=CHAT_CONFIG.
urls.serveFileBase,FILE_THUMB_BASE_URL=CHAT_CONFIG.urls.serveFileThumbBase,RICH_PASTE_PDF_SERVER_ROUTE=CHAT_CONFIG.
urls.richPastePdfServer,IMAGE_EXTS=["png","jpg","jpeg","webp","gif","bmp","avif","heic","heif"],AUDIO_EXTS=[
"mp3","wav","aac","ogg","flac","aiff","aif","m4a","opus","oga","weba","webm"],VIDEO_EXTS=["mp4","mov",
"avi","mkv","m4v","webm","mpg","mpeg","wmv","3gp","3gpp","flv"],getFileExt=l(e=>{const t=typeof e=="\
string"?e:e==null?"":String(e);if(!t)return"";const n=t.lastIndexOf(".");return n===-1?"":t.slice(n+
1).toLowerCase()},"getFileExt"),normalizeAttachmentPath=l(e=>{if(!e)return"";let t="";if(typeof e=="\
string"?t=e:typeof e=="object"&&(t=String(e.path||e.url||e.name||e.filename||e.filepath||"")),!t)return"";
try{t.includes("://")&&(t=new URL(t,window.location.origin).pathname||"")}catch{}t.includes("?")&&(t=
t.split("?",1)[0]),t.includes("#")&&(t=t.split("#",1)[0]),t=t.replace(/^\/+/,""),t.startsWith("files\
/")&&(t=t.slice(6));try{t=decodeURIComponent(t)}catch{}return t},"normalizeAttachmentPath"),isGeminiImageModelKey=l(
e=>{const t=(e||"").toLowerCase();return t.includes("gemini")&&(t.includes("image")||t.includes("nan\
o"))},"isGeminiImageModelKey"),isClaudeModelKey=l(e=>(e||"").toLowerCase().includes("claude"),"isCla\
udeModelKey"),getModelApiProvider=l(e=>{const t=String(e||"").toLowerCase().trim();return t?t.includes(
"claude")?"anthropic":t.includes("deepseek")?"deepseek":t.startsWith("glm-")?"zai":t.includes("grok")&&
!t.includes("gpt")?"xai":t.includes("google-tts")?"google":t.includes("gemini")||t.startsWith("veo-")||
t.startsWith("lyria-")||t.startsWith("deep-research-")||t.startsWith("antigravity-")?"gemini":t==="w\
aifu2x"||t==="realesrgan"||t==="anime-denoise"?"local":"openai":null},"getModelApiProvider"),PROVIDER_LABELS={
openai:"OpenAI",gemini:"Gemini",anthropic:"Anthropic (Claude)",xai:"xAI (Grok)",deepseek:"DeepSeek",
zai:"Z.AI (GLM)",google:"Google Cloud",local:"Local (On-Device)"},isPromptCacheEnabled=l(()=>{const e=get(
"enable-prompt-cache");return!!(e&&e.checked)},"isPromptCacheEnabled"),getPromptCacheLockedProvider=l(
()=>{if(!isPromptCacheEnabled())return null;const e=get("model-select");return getModelApiProvider(e?
e.value:"")},"getPromptCacheLockedProvider"),updatePromptCacheUi=l(()=>{const e=get("prompt-cache-co\
ntainer"),t=get("enable-prompt-cache"),n=get("model-selector-btn");if(!t)return;const i=!!t.checked;
e&&(e.classList.toggle("ring-1",i),e.classList.toggle("ring-teal-500/50",i),e.classList.toggle("roun\
ded",i),e.classList.toggle("px-1",i)),n&&(i?(n.title="PromptCache\u6709\u52B9: \u540C\u4E00API\u30D7\u30ED\u30D0\u30A4\u30C0\u306E\u30E2\u30C7\u30EB\u306E\u307F\u9078\u629E\u53EF\u80FD",
n.classList.add("border-teal-500/60")):(n.title="",n.classList.remove("border-teal-500/60")))},"upda\
tePromptCacheUi"),clearPromptCache=l(async(e=!1)=>{const t=get("enable-prompt-cache"),n=e||!!(t&&t.checked);
if(t&&(t.checked=!1),updatePromptCacheUi(),typeof currentThreadId!="undefined"&&currentThreadId)try{
if(!(await apiFetch("/api/threads/"+encodeURIComponent(currentThreadId)+"/settings",{method:"PUT",headers:{
"Content-Type":"application/json"},body:JSON.stringify({enable_prompt_caching:!1})})).ok)throw new Error(
"failed")}catch{n&&t&&(t.checked=!0,updatePromptCacheUi()),showToast("\u30D7\u30ED\u30F3\u30D7\u30C8\u30AD\u30E3\u30C3\u30B7\u30E5\u3092\u89E3\u9664\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F",
"error",!0);return}showToast("\u30D7\u30ED\u30F3\u30D7\u30C8\u30AD\u30E3\u30C3\u30B7\u30E5\u3092\u89E3\u9664\u3057\u307E\u3057\u305F\u3002",
"info",!0)},"clearPromptCache"),bindPromptCacheControls=l(()=>{const e=get("enable-prompt-cache");e&&
e.dataset.bound!=="1"&&(e.dataset.bound="1",e.addEventListener("change",()=>{if(updatePromptCacheUi(),
e.checked){const n=getModelApiProvider(get("model-select")?get("model-select").value:""),i=PROVIDER_LABELS[n]||
n||"\u73FE\u5728\u306EAPI";showToast(`PromptCache \u3092\u6709\u52B9\u5316\u3057\u307E\u3057\u305F\u3002\u4EE5\u964D\u306F ${i}\
 \u4EE5\u5916\u306E\u30E2\u30C7\u30EB\u306B\u5909\u66F4\u3067\u304D\u307E\u305B\u3093\u3002`,"info",
!0)}else clearPromptCache(!0)}));const t=get("clear-prompt-cache-btn");t&&t.dataset.bound!=="1"&&(t.
dataset.bound="1",t.addEventListener("click",()=>{clearPromptCache()}))},"bindPromptCacheControls"),
getModelMediaSupport=l(e=>{const t=(e||"").toLowerCase();return t.includes("gemini")?t==="gemini-nan\
o-banana-3"||t==="gemini-nano-banana-2.1"?{audio:!1,video:!0}:t.includes("image")||t.includes("nano")||
t.includes("tts")||t.includes("native-audio")||t.includes("live")?{audio:!1,video:!1}:t.includes("em\
bedding")||t.startsWith("veo-")||t.includes("omni-flash")||t.includes("omni-1.1-flash")||t.startsWith(
"lyria-")?{audio:!1,video:!1}:{audio:!0,video:!0}:{audio:!1,video:!1}},"getModelMediaSupport"),supportsAudioInputModel=l(
()=>getModelMediaSupport(get("model-select").value).audio,"supportsAudioInputModel"),supportsVideoInputModel=l(
()=>getModelMediaSupport(get("model-select").value).video,"supportsVideoInputModel"),isImagePath=l(e=>IMAGE_EXTS.
includes(getFileExt(e||"")),"isImagePath"),isAudioPath=l(e=>AUDIO_EXTS.includes(getFileExt(e||"")),"\
isAudioPath"),isVideoPath=l(e=>VIDEO_EXTS.includes(getFileExt(e||"")),"isVideoPath"),OPENAI_TTS_VOICES=[
"alloy","ash","ballad","coral","echo","fable","nova","onyx","sage","shimmer","verse","marin","cedar"],
GEMINI_TTS_VOICES=["Zephyr","Puck","Charon","Kore","Fenrir","Leda","Orus","Aoede","Callirrhoe","Auto\
noe","Enceladus","Iapetus","Umbriel","Algieba","Despina","Erinome","Algenib","Rasalgethi","Laomedeia",
"Achernar","Alnilam","Schedar","Gacrux","Pulcherrima","Achird","Zubenelgenubi","Vindemiatrix","Sadac\
hbia","Sadaltager","Sulafat"],OPENAI_STS_VOICES=["alloy","ash","ballad","coral","echo","sage","shimm\
er","verse","marin","cedar"],OPENAI_LIVE_VOICES=[...OPENAI_STS_VOICES,"pearl","quartz","ripple","hal\
o","vesper","willow","stone","gleam","meridian","bossa","tempo","beacon","delta","cinder","calandria",
"compas","hornero","luciernaga","destello","nuri","juni","flitz","brise","sillage","nira","harema","\
shida","noeul"],OPENAI_LIVE_STS_MODELS=new Set(["gpt-live-1"]),OPENAI_REASONING_STS_MODELS=new Set([
"gpt-realtime-2","gpt-realtime-2.1","gpt-realtime-2.1-mini"]),GEMINI_INTERACTIONS_TTS_MODELS=new Set(
["gemini-3.8-flash-tts","gemini-3.8-flash-lite-tts"]),GROK_STS_VOICES=["Ara","Rex","Sal","Eve","Leo"],
GROK_TTS_VOICES=["Eve","Ara","Rex","Sal","Leo"],GEMINI_STS_VOICES=["Zephyr","Puck","Charon","Kore","\
Fenrir","Leda","Orus","Aoede","Callirrhoe","Autonoe","Enceladus","Iapetus","Umbriel","Algieba","Desp\
ina","Erinome","Algenib","Rasalgethi","Laomedeia","Achernar","Alnilam","Schedar","Gacrux","Pulcherri\
ma","Achird","Zubenelgenubi","Vindemiatrix","Sadachbia","Sadaltager","Sulafat"],GROK_PCM_RATES=[8e3,
16e3,22050,24e3,32e3,44100,48e3],isTtsModel=l(()=>get("model-select").value.includes("tts"),"isTtsMo\
del"),isGptImageModel=l(()=>(get("model-select").value||"").includes("gpt-image"),"isGptImageModel"),
isGeminiImageModel=l(()=>isGeminiImageModelKey(get("model-select").value),"isGeminiImageModel"),isMistralOcrModel=l(
e=>{const t=String(e!=null?e:get("model-select")&&get("model-select").value||"").toLowerCase();return t===
"mistral-ocr-4-0"||t==="mistral-ocr-latest"||t.startsWith("mistral-ocr")},"isMistralOcrModel"),_sarKey=l(
e=>String(e!=null?e:get("model-select")&&get("model-select").value||"").toLowerCase().trim(),"_sarKe\
y"),isSarashinaModelKey=l(e=>_sarKey(e).startsWith("sarashina"),"isSarashinaModelKey"),isSarashinaThinkingModel=l(
e=>["sarashina3.2-mini-thinking","sarashina3.2v-nano-thinking"].includes(_sarKey(e)),"isSarashinaThi\
nkingModel"),isSarashinaNonChatModel=l(e=>["sarashina3-embedding","sarashina3-rerank","sarashina3.2-\
translate","sarashina3.2-asr","sarashina3.2-tts"].includes(_sarKey(e)),"isSarashinaNonChatModel"),updateSarashinaTaskUi=l(
e=>{const t=get("sarashina-task-options"),n=_sarKey(e);if(!t)return;const i={"sarashina-emb-wrap":n===
"sarashina3-embedding","sarashina-rerank-wrap":n==="sarashina3-rerank","sarashina-translate-wrap":n===
"sarashina3.2-translate"};t.classList.toggle("hidden",!Object.values(i).some(Boolean)),Object.entries(
i).forEach(([r,c])=>{const d=get(r);d&&d.classList.toggle("hidden",!c)});const a=get("sarashina-rera\
nk-inst-wrap"),o=get("sarashina-rerank-task-type");a&&o&&a.classList.toggle("hidden",n!=="sarashina3\
-rerank"||o.value!=="CUSTOMIZE")},"updateSarashinaTaskUi"),applySarashinaToggleOptions=l((e,t,n)=>{isSarashinaModelKey(
e)&&([n.searchChk,n.pyChk].forEach(i=>{i&&(i.checked=!1,i.disabled=!0)}),[n.searchCont,n.pyCont].forEach(
i=>{i&&i.classList.add("opacity-50","pointer-events-none")}),isSarashinaThinkingModel(e)?(n.setMode(
"effort"),n.thinkOpts&&n.thinkOpts.classList.remove("hidden"),n.thinkChk&&(n.thinkChk.checked=!0,n.thinkChk.
disabled=!0)):(n.thinkOpts&&n.thinkOpts.classList.add("hidden"),n.reasonOpts&&n.reasonOpts.classList.
add("hidden")),(isSarashinaNonChatModel(e)||t==="sarashina3-guard")&&n.sysChk&&n.sysLbl&&(n.sysChk.checked=
!1,n.sysChk.disabled=!0,n.sysLbl.classList.add("opacity-50")),n.vmi&&n.vmi.classList.toggle("hidden",
t!=="sarashina3.2-mini-thinking"&&t!=="sarashina3-nano"))},"applySarashinaToggleOptions"),collectSarashinaPayload=l(
()=>{const e=_sarKey(),t={},n="sarashina";return[["3-embedding","_embedding_task_type","-emb-task-ty\
pe"],["3-rerank","_rerank_task_type","-rerank-task-type"],["3-rerank","_rerank_instruction","-rerank\
-instruction"],["3-rerank","_rerank_documents","-rerank-documents"],["3.2-translate","_translate_sou\
rce","-translate-source"],["3.2-translate","_translate_target","-translate-target"],["3.2-translate",
"_translate_style","-translate-style"],["3.2-tts","_tts_format","-tts-format"],["3.2-tts","_tts_seed",
"-tts-seed"],["3.2-asr","_asr_response_format","-asr-format"],["3.2-asr","_asr_keywords","-asr-keywo\
rds"],["3.2-asr","_asr_biasing_threshold","-asr-threshold"]].forEach(([i,a,o])=>{const r=get(n+o);t[n+
a]=e===n+i&&r?r.value:null}),t},"collectSarashinaPayload"),isLlmModel=l(()=>{const e=(get("model-sel\
ect").value||"").toLowerCase();return isMistralOcrModel(e)||isIdeogramModelKey(e)||isWaifu2xModelKey(
e)||isRealEsrganModelKey(e)||isSarashinaNonChatModel(e)||e.includes("tts")||e.includes("transcribe")||
e.includes("realtime")||e.includes("voice-agent")||e.includes("native-audio")||e.includes("live")||e.
includes("image")||e.includes("video")||isGeminiVideoModelKey(e)||isGeminiMusicModelKey(e)||isGeminiEmbeddingModelKey(
e)||e.includes("gemini")&&(e.includes("image")||e.includes("nano"))?!1:e.includes("gpt")||e.includes(
"gemini")||e.includes("grok")||e.includes("deepseek")||e.startsWith("glm-")||e.startsWith("deep-rese\
arch-")||e.startsWith("antigravity-")},"isLlmModel"),isGrokImageModel=l(()=>{const e=(get("model-sel\
ect").value||"").toLowerCase();return e.includes("grok")&&(e.includes("imagine")||e.includes("image"))&&
!e.includes("video")},"isGrokImageModel"),isIdeogramModelKey=l(e=>String(e||"").toLowerCase().startsWith(
"ideogram-"),"isIdeogramModelKey"),isIdeogramModel=l(e=>isIdeogramModelKey(e!=null?e:get("model-sele\
ct").value),"isIdeogramModel"),isWaifu2xModelKey=l(e=>String(e||"").toLowerCase().trim()==="waifu2x",
"isWaifu2xModelKey"),isWaifu2xModel=l(e=>isWaifu2xModelKey(e!=null?e:get("model-select")?get("model-\
select").value:""),"isWaifu2xModel"),isRealEsrganModelKey=l(e=>String(e||"").toLowerCase().trim()===
"realesrgan","isRealEsrganModelKey"),isRealEsrganModel=l(e=>isRealEsrganModelKey(e!=null?e:get("mode\
l-select")?get("model-select").value:""),"isRealEsrganModel"),isLocalUpscalerModel=l(e=>isWaifu2xModel(
e)||isRealEsrganModel(e),"isLocalUpscalerModel");function getRealEsrganOptions(){const e=get("reales\
rgan-model")?get("realesrgan-model").value:"realesr-general-x4v3",t=get("realesrgan-outscale")?get("\
realesrgan-outscale").value:"auto",n=Number(get("realesrgan-denoise")?get("realesrgan-denoise").value:
1),i=Number.isFinite(n)?Math.max(0,Math.min(1,n)):1;return{model:e,outscale:t,denoise:i}}l(getRealEsrganOptions,
"getRealEsrganOptions");function getWaifu2xOptions(){const e=get("waifu2x-arch")?get("waifu2x-arch").
value:"swin_unet";let t=get("waifu2x-style")?get("waifu2x-style").value:"art",n=Number(get("waifu2x-\
scale")?get("waifu2x-scale").value:2),i=Number(get("waifu2x-noise")?get("waifu2x-noise").value:1);return e===
"cunet"&&(t="art",n===4&&(n=2)),n===1&&i<0&&(i=1),{arch:e,style:t,scale:n,noise:i}}l(getWaifu2xOptions,
"getWaifu2xOptions");const isNanoBanana3Model=l(e=>String(e||get("model-select")&&get("model-select").
value||"").toLowerCase()==="gemini-nano-banana-3","isNanoBanana3Model"),isGeminiImageSearchModel=l(e=>{
const t=String(e||get("model-select")&&get("model-select").value||"").toLowerCase();return t==="gemi\
ni-nano-banana-3"||t==="gemini-nano-banana-2.1"||t.includes("gemini-3.1-flash-image")&&!t.includes("\
gemini-3.1-flash-lite-image")},"isGeminiImageSearchModel"),isNanoBanana3Upscale=l(e=>{var t;return isNanoBanana3Model(
e)&&((t=get("gemini-image-task"))==null?void 0:t.value)==="upscale"},"isNanoBanana3Upscale"),isNanoBanana3SvgLayering=l(
e=>{var t;return isNanoBanana3Model(e)&&((t=get("gemini-image-task"))==null?void 0:t.value)==="svg_l\
ayering"},"isNanoBanana3SvgLayering"),isNanoBanana3MaskEnabled=l(e=>isNanoBanana3Model(e)&&(!get("ge\
mini-image-task")||get("gemini-image-task").value==="auto"),"isNanoBanana3MaskEnabled"),isIdeogramBackgroundRemoval=l(
e=>{var t;return isIdeogramModel(e)&&((t=get("ideogram-image-operation"))==null?void 0:t.value)==="r\
emove_background"},"isIdeogramBackgroundRemoval"),isIdeogramObjectRemoval=l(e=>{var t;return isIdeogramModel(
e)&&((t=get("ideogram-image-operation"))==null?void 0:t.value)==="remove_object"},"isIdeogramObjectR\
emoval"),ideogramPromptForSend=l(e=>isIdeogramBackgroundRemoval()?"\u80CC\u666F\u3092\u524A\u9664":isIdeogramObjectRemoval()?
"\u30AA\u30D6\u30B8\u30A7\u30AF\u30C8\u3092\u524A\u9664":isNanoBanana3Upscale()?"\u753B\u50CF\u3092\u30A2\u30C3\u30D7\u30B9\u30B1\u30FC\u30EB":
e,"ideogramPromptForSend");let ideogramDisabledDraft=null;function updateIdeogramPromptInputUi(){const e=get(
"prompt-input");if(!e)return;const t=isIdeogramBackgroundRemoval()||isIdeogramObjectRemoval()||isNanoBanana3Upscale();
t&&ideogramDisabledDraft===null?(ideogramDisabledDraft={value:e.value,placeholder:e.placeholder},e.value=
""):!t&&ideogramDisabledDraft!==null&&(e.value=ideogramDisabledDraft.value,e.placeholder=ideogramDisabledDraft.
placeholder,ideogramDisabledDraft=null),e.disabled=t,e.classList.toggle("opacity-50",t),t&&(e.placeholder=
isIdeogramObjectRemoval()?"Object Remover \u306F\u753B\u50CF\u3068\u30DE\u30B9\u30AF\u304C\u5FC5\u8981\u3067\u3059\u3002\u9001\u4FE1\u30DC\u30BF\u30F3\u3067\u5B9F\u884C":
isNanoBanana3Upscale()?"Direct Upsampling \u306F\u6307\u793A\u6587\u4E0D\u8981\u3067\u3059\uFF081\u301C14\u679A\u306E\u753B\u50CF\u3092\u6DFB\u4ED8\u3057\u3066\u9001\u4FE1\uFF09":
"\u80CC\u666F\u524A\u9664\u306F\u6307\u793A\u6587\u4E0D\u8981\u3067\u3059\u3002\u9001\u4FE1\u30DC\u30BF\u30F3\u3067\u5B9F\u884C")}
l(updateIdeogramPromptInputUi,"updateIdeogramPromptInputUi");const IDEOGRAM_IMAGE_FIELDS=["operation",
"count","aspect","resolution","quality","speed","magic","style","negative","seed"],ideogramModelTraits=l(
e=>{const t=String(e||"").toLowerCase(),n=t==="ideogram-4.6",i=n||t==="ideogram-4.5";return{edit:i,quality:i,
speed:!i,resolution:i||t==="ideogram-4.0",resolution4k:n,style:t==="ideogram-3.0"||t==="ideogram-2a"||
t==="ideogram-2.0",negative:t==="ideogram-3.0"||t==="ideogram-2.0",styleOptions:t==="ideogram-3.0"?[
"auto","general","realistic","design","fiction","stylized"]:["auto","general","realistic","design","\
render_3d","anime"]}},"ideogramModelTraits"),isGrokVideoModel=l(()=>{const e=(get("model-select").value||
"").toLowerCase();return e.includes("grok")&&e.includes("video")},"isGrokVideoModel"),isGeminiVideoModelKey=l(
e=>{const t=(e||"").toLowerCase();return t.startsWith("veo-")||t.includes("omni-flash")||t.includes(
"omni-1.1-flash")},"isGeminiVideoModelKey"),isGeminiVideoModel=l(()=>isGeminiVideoModelKey(get("mode\
l-select").value),"isGeminiVideoModel"),isGeminiMusicModelKey=l(e=>(e||"").toLowerCase().startsWith(
"lyria-"),"isGeminiMusicModelKey"),isGeminiMusicModel=l(()=>isGeminiMusicModelKey(get("model-select").
value),"isGeminiMusicModel"),isGeminiEmbeddingModelKey=l(e=>(e||"").toLowerCase().includes("gemini-e\
mbedding"),"isGeminiEmbeddingModelKey"),isGeminiEmbeddingModel=l(()=>isGeminiEmbeddingModelKey(get("\
model-select").value),"isGeminiEmbeddingModel"),isStsModel=l(()=>STS_MODELS.has(get("model-select").
value),"isStsModel"),isTranscriptionModel=l(()=>{const e=get("model-select")?get("model-select").value:
"";return e==="gpt-transcribe"||e==="gpt-live-transcribe"||e==="gpt-realtime-whisper"||e==="grok-voi\
ce-transcribe-2.0-file"},"isTranscriptionModel"),isGeminiLiveModel=l(()=>{const e=get("model-select").
value;return e==="gemini-2.5-flash-native-audio-preview-12-2025"||e==="gemini-3.1-flash-live-preview"||
e==="gemini-3.8-live"||e==="gemini-3.8-live-extended-thinking"||e==="gemini-3.5-live-translate-previ\
ew"||e==="gemini-3.5-transcribe-live"},"isGeminiLiveModel"),isGeminiLiveExtendedThinkingModel=l(()=>get(
"model-select").value==="gemini-3.8-live-extended-thinking","isGeminiLiveExtendedThinkingModel"),isGeminiLiveTranslateModel=l(
()=>get("model-select").value==="gemini-3.5-live-translate-preview","isGeminiLiveTranslateModel"),isGeminiLiveTranscribeModel=l(
()=>get("model-select").value==="gemini-3.5-transcribe-live","isGeminiLiveTranscribeModel"),GEMINI_TARGET_LANG_ALIASES={
zh:"zh-Hans","zh-cn":"zh-Hans","zh-hans":"zh-Hans","zh-tw":"zh-Hant","zh-hant":"zh-Hant",pt:"pt-BR",
"pt-br":"pt-BR","pt-pt":"pt-PT"},normalizeGeminiTargetLang=l(e=>{const t=String(e||"ja").trim().toLowerCase();
return GEMINI_TARGET_LANG_ALIASES[t]?GEMINI_TARGET_LANG_ALIASES[t]:t.split("-")[0].split("_")[0]||"j\
a"},"normalizeGeminiTargetLang"),isGeminiLiveThinkingModel=l(()=>{const e=get("model-select").value;
return e==="gemini-3.1-flash-live-preview"||e==="gemini-3.8-live-extended-thinking"},"isGeminiLiveTh\
inkingModel"),isXaiLiveTranscribeModel=l(()=>!!get("model-select")&&get("model-select").value==="gro\
k-voice-transcribe-2.0","isXaiLiveTranscribeModel"),isGeminiRealtimeMusicModel=l(()=>(get("model-sel\
ect").value||"")==="lyria-realtime-exp","isGeminiRealtimeMusicModel"),isLyriaRealtimeModel=l(()=>isGeminiRealtimeMusicModel(),
"isLyriaRealtimeModel"),isRealtimeSessionModel=l(()=>!(!isStsModel()||isTranscriptionModel()||get("m\
odel-select")&&get("model-select").value==="gpt-realtime-whisper"),"isRealtimeSessionModel"),getStsProvider=l(
e=>{const t=(e||"").toLowerCase();return t.includes("gpt-realtime")||OPENAI_LIVE_STS_MODELS.has(t)||
t==="gpt-transcribe"||t==="gpt-live-transcribe"?"openai":t.includes("grok-voice")?"xai":t.includes("\
gemini")&&(t.includes("native-audio")||t.includes("live"))?"gemini":null},"getStsProvider"),supportsLiveTextInput=l(
e=>{const t=String(e!=null?e:get("model-select")&&get("model-select").value||"").trim();return!(!t||
!STS_MODELS.has(t)||t==="gpt-realtime-translate"||t==="gemini-3.5-live-translate-preview"||t==="gemi\
ni-3.5-transcribe-live"||t==="grok-voice-transcribe-2.0"||t==="gpt-transcribe"||t==="gpt-live-transc\
ribe"||t==="gpt-realtime-whisper"||t==="grok-voice-transcribe-2.0-file")},"supportsLiveTextInput"),getAudioUiMode=l(
e=>{const t=String(e!=null?e:get("model-select")&&get("model-select").value||"").trim();return t?STS_MODELS.
has(t)?supportsLiveTextInput(t)?"live-hybrid":"voice-only":t.toLowerCase().includes("tts")?"tts":t.toLowerCase()===
"sarashina3.2-asr"?"asr":t==="lyria-realtime-exp"?"lyria-realtime":t==="lyria-3.5"||t==="lyria-3-pro\
-preview"||t==="lyria-3-clip-preview"?"lyria":"none":"none"},"getAudioUiMode");function setStsStatus(e,t=!1){
const n=get("sts-status"),i=get("voice-only-status"),a=get("sts-mic-btn"),o=get("mic-btn"),r=get("au\
dio-live-status-bar"),c=get("sts-cancel-btn"),d=get("sts-stop-btn"),m=get("sts-mute-btn"),g=get("voi\
ce-only-cancel-btn"),b=getAudioUiMode();if(n&&e&&(n.innerText=e),i&&e&&(i.innerText=e),a&&(t?(a.classList.
add("bg-red-600","animate-pulse"),a.classList.remove("bg-cyan-600")):(a.classList.remove("bg-red-600",
"animate-pulse"),a.classList.add("bg-cyan-600"))),o&&b==="live-hybrid"&&(o.classList.toggle("is-live\
-active",!!t),t||(o.classList.remove("bg-red-600","animate-pulse"),o.classList.add("bg-gray-700"))),
r){const y=(b==="live-hybrid"||b==="voice-only")&&(t||e&&e!=="Tap to speak"&&e!=="\u30DE\u30A4\u30AF\u3092\u30BF\u30C3\u30D7\u3057\u3066\u958B\u59CB");
r.classList.toggle("hidden",!y)}m&&m.classList.toggle("hidden",!t||b!=="live-hybrid"),c&&c.classList.
toggle("hidden",!t),d&&d.classList.toggle("hidden",!t||b!=="live-hybrid"),g&&g.classList.toggle("hid\
den",!t)}l(setStsStatus,"setStsStatus");function updateStsUi(){const e=get("model-select")?get("mode\
l-select").value:"",t=getAudioUiMode(e),n=get("input-row"),i=get("prompt-input"),a=get("mic-btn"),o=get(
"audio-composer-wrap"),r=get("lyria-inline-controls"),c=get("audio-live-status-bar"),d=["composer-mo\
de-live-hybrid","composer-mode-voice-only","composer-mode-tts","composer-mode-asr","composer-mode-ly\
ria","composer-mode-lyria-realtime"];n&&(n.classList.remove("hidden",...d),t!=="none"&&n.classList.add(
`composer-mode-${t}`)),o&&o.classList.toggle("hidden",t==="none"),r&&r.classList.toggle("hidden",t!==
"lyria-realtime"),c&&t!=="live-hybrid"&&t!=="voice-only"&&c.classList.add("hidden"),Object.entries({
"audio-settings-section-sts":t==="live-hybrid"||t==="voice-only","audio-settings-section-tts":t==="t\
ts","audio-settings-section-asr":t==="asr","audio-settings-section-lyria":t==="lyria","audio-setting\
s-section-lyria-realtime":t==="lyria-realtime"}).forEach(([b,y])=>{const w=get(b);w&&w.classList.toggle(
"hidden",!y)});const g=get("audio-settings-popover-title");if(g){const b={"live-hybrid":"\u30E9\u30A4\u30D6\u97F3\u58F0\u8A2D\u5B9A",
"voice-only":isGeminiLiveTranslateModel()||e==="gpt-realtime-translate"?"\u30EA\u30A2\u30EB\u30BF\u30A4\u30E0\u7FFB\u8A33\u8A2D\u5B9A":
"\u97F3\u58F0\u6587\u5B57\u8D77\u3053\u3057\u8A2D\u5B9A",tts:"\u97F3\u58F0\u5408\u6210 (TTS) \u8A2D\u5B9A",
asr:"\u97F3\u58F0\u6587\u5B57\u8D77\u3053\u3057 (ASR) \u8A2D\u5B9A",lyria:"\u97F3\u697D\u751F\u6210\u8A2D\u5B9A",
"lyria-realtime":"Lyria RealTime \u97F3\u697D\u8A2D\u5B9A"};g.textContent=b[t]||"\u97F3\u58F0\u8A2D\u5B9A"}
i&&(t==="live-hybrid"?i.placeholder="\u30C6\u30AD\u30B9\u30C8\u3092\u5165\u529B\u3001\u307E\u305F\u306F\u30DE\u30A4\u30AF\u3067\u30E9\u30A4\u30D6\u4F1A\u8A71...":
t==="tts"?i.placeholder="\u8AAD\u307F\u4E0A\u3052\u308B\u30C6\u30AD\u30B9\u30C8\u3092\u5165\u529B...":
t==="asr"||e==="gemini-3.5-transcribe"?i.placeholder="\u97F3\u58F0\u30D5\u30A1\u30A4\u30EB\u3092\u6DFB\u4ED8\uFF08\u4EFB\u610F\u3067\u88DC\u8DB3\u6307\u793A\u3092\u5165\u529B\uFF09...":
t==="lyria-realtime"?i.placeholder="\u97F3\u697D\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u5165\u529B\u3057\u3066\u9001\u4FE1\uFF08\u518D\u751F\u4E2D\u3082\u30EA\u30A2\u30EB\u30BF\u30A4\u30E0\u5909\u66F4\uFF09...":
i.placeholder=enterToSend?"Enter \u3067\u9001\u4FE1 (Shift+Enter\u3067\u6539\u884C)...":"Ctrl + Ente\
r \u3067\u9001\u4FE1..."),a&&(a.title=t==="live-hybrid"?"\u30E9\u30A4\u30D6\u97F3\u58F0\u4F1A\u8A71\u3092\u958B\u59CB/\u505C\u6B62":
"Voice Input",t!=="live-hybrid"&&a.classList.remove("is-live-active")),t==="voice-only"?(window.setPromptExpanded&&
window.setPromptExpanded(!1),setStsStatus("\u30DE\u30A4\u30AF\u3092\u30BF\u30C3\u30D7\u3057\u3066\u958B\u59CB",
!1)):t==="live-hybrid"&&setStsStatus("Tap to speak",!1),window.AudioSettingsPopover&&window.AudioSettingsPopover.
syncModel(t),window.VoiceStudio&&window.VoiceStudio.syncDock&&window.VoiceStudio.syncDock()}l(updateStsUi,
"updateStsUi");function updateStsOptions(){if(!isStsModel())return;const e=get("model-select").value||
"",t=getStsProvider(e),n=get("sts-voice"),i=get("sts-speed-wrap"),a=get("sts-speed"),o=get("sts-spee\
d-label"),r=get("sts-rate-wrap"),c=get("sts-rate-in"),d=get("sts-rate-out"),m=get("sts-thinking-wrap"),
g=get("sts-note"),b=get("sts-voice-wrap"),y=get("sts-auto-play-wrap"),w=get("sts-mode-label"),x=isTranscriptionModel()||
isGeminiLiveTranscribeModel()||isXaiLiveTranscribeModel(),k=get("sts-lang-wrap"),C=get("sts-live-mod\
e-wrap"),S=get("sts-live-mode"),$=get("sts-reasoning-wrap");if($&&$.classList.toggle("hidden",!OPENAI_REASONING_STS_MODELS.
has(e)),C&&C.classList.toggle("hidden",!OPENAI_LIVE_STS_MODELS.has(e)),x){w&&(w.textContent="Realtim\
e Speech-to-Text"),b&&b.classList.add("hidden"),y&&y.classList.add("hidden"),i&&i.classList.add("hid\
den"),r&&r.classList.add("hidden"),m&&m.classList.add("hidden"),k&&k.classList.add("hidden");const R=get(
"sts-transcribe-wrap"),D=get("sts-custom-vocab-wrap");R&&R.classList.toggle("hidden",!isGeminiLiveTranscribeModel()),
D&&D.classList.toggle("hidden",!isGeminiLiveTranscribeModel()&&!isXaiLiveTranscribeModel()),g&&(g.textContent=
isGeminiLiveTranscribeModel()?"\u30EA\u30A2\u30EB\u30BF\u30A4\u30E0\u4F4E\u9045\u5EF6\u6587\u5B57\u8D77\u3053\u3057\uFF0816kHz PCM / \u6700\u592710\u5206\uFF09":
isXaiLiveTranscribeModel()?"xAI \u30B9\u30C8\u30EA\u30FC\u30DF\u30F3\u30B0\u6587\u5B57\u8D77\u3053\u3057\uFF0816kHz PCM\uFF09":
e==="grok-voice-transcribe-2.0-file"?"xAI \u97F3\u58F0\u30D5\u30A1\u30A4\u30EB\u6587\u5B57\u8D77\u3053\u3057\uFF08\u9332\u97F3\u5358\u4F4D\uFF09":
e==="gpt-live-transcribe"?"\u4F4E\u9045\u5EF6\u30E9\u30A4\u30D6\u6587\u5B57\u8D77\u3053\u3057\uFF0824kHz PCM\uFF09":
e==="gpt-realtime-whisper"?"\u30B9\u30C8\u30EA\u30FC\u30DF\u30F3\u30B0\u97F3\u58F0\u8A8D\u8B58\u30E2\u30C7\u30EB\u306B\u3088\u308B\u6587\u5B57\u8D77\u3053\u3057\uFF0824kHz PCM\uFF09":
"\u9AD8\u7CBE\u5EA6\u306A\u30B3\u30DF\u30C3\u30C8\u5358\u4F4D\u306E\u6587\u5B57\u8D77\u3053\u3057\uFF0824kHz PCM\uFF09")}else if(t===
"openai"){if(w&&(w.textContent="Speech-to-Speech Live"),b&&b.classList.remove("hidden"),y&&y.classList.
remove("hidden"),setSelectOptions(n,OPENAI_STS_VOICES,n.value||"alloy"),i&&i.classList.remove("hidde\
n"),a&&(a.min=.25,a.max=1.5,a.step=.05,a.value||(a.value=1),Number(a.value)<.25&&(a.value=.25),Number(
a.value)>1.5&&(a.value=1.5)),r&&r.classList.add("hidden"),m&&m.classList.add("hidden"),k&&k.classList.
add("hidden"),g&&(g.textContent="OpenAI Realtime\u306F24kHz PCM\u56FA\u5B9A"),OPENAI_REASONING_STS_MODELS.
has(e)&&g&&(g.textContent="OpenAI Realtime\u306F24kHz PCM\u56FA\u5B9A\uFF08Reasoning\u3067\u63A8\u8AD6\u306E\u5F37\u3055\u3092\u6307\u5B9A\uFF09"),
OPENAI_LIVE_STS_MODELS.has(e)){setSelectOptions(n,OPENAI_LIVE_VOICES,OPENAI_LIVE_VOICES.includes(n.value)?
n.value:"marin"),i&&i.classList.add("hidden");const R=!!(S&&S.value==="translate");k&&k.classList.toggle(
"hidden",!R),w&&(w.textContent=R?"Simultaneous Translation":"Speech-to-Speech Live"),g&&(g.textContent=
R?"GPT-Live \u540C\u6642\u901A\u8A33\u30E2\u30FC\u30C9\uFF08\u8A71\u3057\u306A\u304C\u3089\u9078\u629E\u8A00\u8A9E\u3078\u30EA\u30A2\u30EB\u30BF\u30A4\u30E0\u7FFB\u8A33\u30FB24kHz PCM\u30FB\u97F3\u58F0\u9078\u629E\u53EF\uFF09":
"GPT-Live\u306F\u5168\u4E8C\u91CD\u306E\u97F3\u58F0\u4F1A\u8A71\uFF0824kHz PCM\u30FB\u901F\u5EA6\u5909\u66F4\u975E\u5BFE\u5FDC\u30FB\u63A8\u8AD6\u306Fgpt-5.6-luna\u306B\u59D4\u4EFB\u30FBMode\u3067\u540C\u6642\u901A\u8A33\u306B\u5207\u66FF\u53EF\uFF09")}
e==="gpt-realtime-translate"&&(w&&(w.textContent="Realtime Translation"),b&&b.classList.add("hidden"),
i&&i.classList.add("hidden"),k&&k.classList.remove("hidden"),g&&(g.textContent="\u8A71\u3057\u305F\u5185\u5BB9\u3092\u9078\u629E\u3057\u305F\u8A00\u8A9E\u3078\u30EA\u30A2\u30EB\u30BF\u30A4\u30E0\u3067\
\u97F3\u58F0\u7FFB\u8A33\uFF0824kHz PCM\u30FB\u97F3\u58F0\u9078\u629E\u4E0D\u53EF\uFF09"))}else if(t===
"xai")w&&(w.textContent="Speech-to-Speech Live"),b&&b.classList.remove("hidden"),y&&y.classList.remove(
"hidden"),setSelectOptions(n,GROK_STS_VOICES,n.value||"Ara"),i&&i.classList.add("hidden"),r&&r.classList.
remove("hidden"),m&&m.classList.add("hidden"),k&&k.classList.add("hidden"),setSelectOptions(c,GROK_PCM_RATES,
Number(c.value||24e3)),setSelectOptions(d,GROK_PCM_RATES,Number(d.value||24e3)),g&&(g.textContent="x\
AI\u306FPCM\u30B5\u30F3\u30D7\u30EB\u30EC\u30FC\u30C8\u5909\u66F4\u53EF");else if(t==="gemini"){w&&(w.
textContent="Speech-to-Speech Live"),b&&b.classList.remove("hidden"),y&&y.classList.remove("hidden"),
setSelectOptions(n,GEMINI_STS_VOICES,n.value||"Kore"),i&&i.classList.add("hidden"),r&&r.classList.add(
"hidden"),m&&m.classList.remove("hidden"),k&&k.classList.add("hidden"),g&&(g.textContent="Gemini Liv\
e\u306F\u97F3\u58F0\u901F\u5EA6\u5909\u66F4\u975E\u5BFE\u5FDC");const R=get("sts-thinking-level");if(Array.
from(R&&R.options||[]).forEach(D=>{D.disabled=!1}),e==="gemini-2.5-flash-native-audio-preview-12-202\
5")m&&m.classList.add("hidden");else if(e==="gemini-3.8-live")m&&m.classList.add("hidden"),g&&(g.textContent=
"Gemini 3.8 Flash Live\u306F\u56FA\u5B9A\u30EC\u30A4\u30C6\u30F3\u30B7\u306ELive API\u30E2\u30C7\u30EB\uFF08Thinking level\u975E\u5BFE\u5FDC\uFF09");else if(e===
"gemini-3.8-live-extended-thinking"){g&&(g.textContent="Gemini 3.8 Live Extended Thinking\u306Flow / medi\
um / high\u306E\u30D0\u30C3\u30AF\u30B0\u30E9\u30A6\u30F3\u30C9\u63A8\u8AD6\u306B\u5BFE\u5FDC");const D=get(
"sts-thinking-level");Array.from(D&&D.options||[]).forEach(V=>{V.disabled=V.value==="minimal"}),D&&![
"low","medium","high"].includes(D.value)&&(D.value="medium")}e==="gemini-3.5-live-translate-preview"&&
(w&&(w.textContent="Realtime Translation"),m&&m.classList.add("hidden"),b&&b.classList.add("hidden"),
k&&k.classList.remove("hidden"),g&&(g.textContent="70\u4EE5\u4E0A\u306E\u8A00\u8A9E\u306B\u5BFE\u5FDC\u3059\u308B\u30EA\u30A2\u30EB\u30BF\u30A4\u30E0\u97F3\u58F0\u7FFB\u8A33\uFF08Think\u975E\u5BFE\u5FDC\u30FB\u97F3\u58F0\u9078\u629E\u4E0D\u53EF\uFF09"))}
i&&o&&a&&!i.classList.contains("hidden")&&(o.textContent=`${Number(a.value||1).toFixed(2)}x`)}l(updateStsOptions,
"updateStsOptions");function stsOpt(e){const t=get(e);return e==="sts-auto-play"||e==="sts-auto-rest\
art"?t?!!t.checked:!0:t?!!t.checked:!1}l(stsOpt,"stsOpt");function getStsSilenceMs(){const e=get("st\
s-silence-sec");let t=e?parseFloat(e.value):1.5;return(isNaN(t)||t<.5)&&(t=.5),t>10&&(t=10),Math.round(
t*1e3)}l(getStsSilenceMs,"getStsSilenceMs");function getTtsProvider(e){if(!e)return null;const t=e.toLowerCase();
return t.includes("google-tts")?"google":t.includes("gemini")&&t.includes("tts")?"gemini":t.includes(
"grok-tts")||t.includes("xai-tts")?"xai":t==="sarashina3.2-tts"||t.startsWith("sarashina")&&t.includes(
"tts")?"sarashina":t.includes("tts")?"openai":null}l(getTtsProvider,"getTtsProvider");function setSelectOptions(e,t,n){
e&&(e.innerHTML="",t.forEach(i=>{const a=document.createElement("option");a.value=i.value||i,a.textContent=
i.label||i,(i.value||i)===n&&(a.selected=!0),e.appendChild(a)}))}l(setSelectOptions,"setSelectOption\
s");function updateTtsUi(){const e=get("model-select").value||"",t=getTtsProvider(e),n=get("audio-ge\
n-options");if(!n)return;if(!t){n.classList.add("hidden");return}n.classList.remove("hidden");const i=get(
"tts-voice"),a=get("tts-voice-custom-wrap"),o=get("tts-voice-custom"),r=get("tts-language-wrap"),c=get(
"tts-language"),d=get("tts-speed-wrap"),m=get("tts-speed"),g=get("tts-speed-label"),b=get("tts-speed\
-note"),y=get("tts-style-wrap"),w=get("sarashina-tts-format-wrap"),x=get("sarashina-tts-seed-wrap");
w&&w.classList.toggle("hidden",t!=="sarashina"),x&&x.classList.toggle("hidden",t!=="sarashina");const k=t===
"gemini"&&GEMINI_INTERACTIONS_TTS_MODELS.has(e);y&&y.classList.toggle("hidden",!k),o&&(o.placeholder=
k?"voice_... / voicekey_...":"e.g. en-US-Wavenet-D"),t==="openai"?(setSelectOptions(i,OPENAI_TTS_VOICES,
i.value||"alloy"),a.classList.add("hidden"),r.classList.add("hidden"),m&&(m.min=.25,m.max=4,m.step=.05,
m.value||(m.value=1),Number(m.value)<.25&&(m.value=.25),Number(m.value)>4&&(m.value=4),m.disabled=!1),
b&&(b.textContent="")):t==="gemini"?(setSelectOptions(i,GEMINI_TTS_VOICES,i.value||"Kore"),a.classList.
toggle("hidden",!k),!k&&o&&(o.value=""),r.classList.add("hidden"),m&&(m.disabled=!0),b&&(b.textContent=
k?"(\u672C\u6587\u306F\u305D\u306E\u307E\u307E\u8AAD\u307F\u4E0A\u3052\u3002\u8A71\u3057\u65B9\u306FStyle\u3067\u6307\u5B9A\u30FB\u901F\u5EA6\u306FStyle\u3067\u8ABF\u6574)":
"(Gemini TTS\u306F\u901F\u5EA6\u5909\u66F4\u975E\u5BFE\u5FDC)")):t==="google"?(setSelectOptions(i,[{
value:"auto",label:"Auto (Studio/Neural2)"},{value:"custom",label:"Custom Voice Name"}],i.value||"au\
to"),i.value==="custom"?a.classList.remove("hidden"):(a.classList.add("hidden"),o&&(o.value="")),r.classList.
remove("hidden"),c&&!c.value&&(c.value="ja-JP"),m&&(m.min=.25,m.max=2,m.step=.05,m.value||(m.value=1),
Number(m.value)<.25&&(m.value=.25),Number(m.value)>2&&(m.value=2),m.disabled=!1),b&&(b.textContent="")):
t==="xai"?(setSelectOptions(i,GROK_TTS_VOICES,i.value||"Eve"),a.classList.remove("hidden"),r.classList.
remove("hidden"),c&&!c.value&&(c.value="ja"),m&&(m.min=.7,m.max=1.5,m.step=.05,m.value||(m.value=1),
Number(m.value)<.7&&(m.value=.7),Number(m.value)>1.5&&(m.value=1.5),m.disabled=!1),b&&(b.textContent=
"xAI TTS supports speed 0.7\u20131.5 and speech tags")):t==="sarashina"&&(setSelectOptions(i,[{value:"\
ja_f_1",label:"ja_f_1\uFF08\u65E5\u672C\u8A9E \u5973\u6027 1\uFF09"},{value:"ja_f_2",label:"ja_f_2\uFF08\u65E5\
\u672C\u8A9E \u5973\u6027 2\uFF09"},{value:"ja_m_1",label:"ja_m_1\uFF08\u65E5\u672C\u8A9E \u7537\u6027 1\uFF09"}],
["ja_f_1","ja_f_2","ja_m_1"].includes(i.value)?i.value:"ja_f_1"),a&&a.classList.add("hidden"),r&&r.classList.
add("hidden"),m&&(m.min=.25,m.max=4,m.step=.05,m.value||(m.value=1),Number(m.value)<.25&&(m.value=.25),
Number(m.value)>4&&(m.value=4),m.disabled=!1),b&&(b.textContent="2\u301C700\u6587\u5B57\uFF08\u65E5\u672C\u8A9E\uFF09")),
m&&g&&(g.textContent=`${Number(m.value||1).toFixed(2)}x`),window.AudioSettingsPopover&&window.AudioSettingsPopover.
updateSummary()}l(updateTtsUi,"updateTtsUi");let mcpServers=[],mcpLoaded=!1,mcpLoadPromise=null,mcpOauthPopups=[];
const MCP_URLS={servers:l(()=>"/api/mcp/servers","servers"),server:l(e=>`/api/mcp/servers/${encodeURIComponent(
e)}`,"server"),test:l(e=>`/api/mcp/servers/${encodeURIComponent(e)}/test`,"test"),authStart:l(e=>`/a\
pi/mcp/servers/${encodeURIComponent(e)}/auth/start`,"authStart"),authDisconnect:l(e=>`/api/mcp/serve\
rs/${encodeURIComponent(e)}/auth/disconnect`,"authDisconnect"),tools:l(e=>`/api/mcp/servers/${encodeURIComponent(
e)}/tools`,"tools"),oauthClient:l(()=>"/api/mcp/oauth-client","oauthClient"),permission:l((e,t)=>`/a\
pi/mcp/servers/${encodeURIComponent(e)}/tools/${encodeURIComponent(t)}/permission`,"permission")},mcpGoogleProviderKey="\
google_workspace",mcpEsc=l(e=>String(e==null?"":e).replace(/[&<>"']/g,t=>({"&":"&amp;","<":"&lt;",">":"\
&gt;",'"':"&quot;","'":"&#39;"})[t]),"mcpEsc"),mcpStatusMsg=l((e,t,n)=>{const i=get(e);i&&(i.textContent=
t||"",i.style.color=n?"#f87171":"#9ca3af")},"mcpStatusMsg");function mcpAuthStatusLabel(e){return e.
auth_type==="none"?"\u8A8D\u8A3C\u4E0D\u8981":e.auth_status==="connected"?"\u63A5\u7D9A\u6E08\u307F":
e.auth_status==="expired"?"\u671F\u9650\u5207\u308C\uFF08\u518D\u8A8D\u8A3C\uFF09":e.auth_status==="\
needs_auth"?"\u8A8D\u8A3C\u304C\u5FC5\u8981":"\u672A\u8A8D\u8A3C"}l(mcpAuthStatusLabel,"mcpAuthStatu\
sLabel");function mcpConnectionStateLabel(e){return e.connection_state==="error"?"\u30A8\u30E9\u30FC":
e.connection_state==="connected"?"\u63A5\u7D9AOK":e.connection_state==="needs_auth"?"\u8A8D\u8A3C\u5F85\u3061":
"\u672A\u63A5\u7D9A"}l(mcpConnectionStateLabel,"mcpConnectionStateLabel");function mcpBadgeClass(e){
return e==="ok"||e==="connected"?"bg-emerald-700/60 text-emerald-100":e==="error"||e==="expired"?"bg\
-red-700/60 text-red-100":e==="auth"?"bg-amber-600/50 text-amber-100":"bg-gray-700 text-gray-300"}l(
mcpBadgeClass,"mcpBadgeClass");function mcpStateBadge(e){const t=mcpAuthStatusLabel(e),n=e.auth_status===
"connected"?"ok":e.auth_status==="expired"?"expired":e.auth_status==="needs_auth"?"auth":"neutral";return`\
<span class="text-[9px] font-bold px-2 py-0.5 rounded-full ${mcpBadgeClass(n)}">${mcpEsc(t)}</span>`}
l(mcpStateBadge,"mcpStateBadge");function mcpOauthProviderLabel(e){return e==="google_workspace"?"Go\
ogle Workspace":e||"OAuth"}l(mcpOauthProviderLabel,"mcpOauthProviderLabel");async function loadMcpServers(e){
if(!get("mcp-server-list")||mcpLoadPromise&&(await mcpLoadPromise,!e))return;if(!e&&mcpLoaded){renderMcpServers();
return}mcpStatusMsg("mcp-status-msg","\u8AAD\u307F\u8FBC\u307F\u4E2D...",!1);let n;n=(async()=>{try{
const i=await apiFetch(MCP_URLS.servers());if(!i.ok){const o=await i.json().catch(()=>({}));mcpStatusMsg(
"mcp-status-msg",o.error||"MCP\u30B5\u30FC\u30D0\u30FC\u4E00\u89A7\u306E\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
!0);return}const a=await i.json();mcpServers=a&&Array.isArray(a.servers)?a.servers:[],mcpLoaded=!0,renderMcpServers(),
applyMcpPromptChipUi()}catch(i){mcpStatusMsg("mcp-status-msg","MCP\u30B5\u30FC\u30D0\u30FC\u4E00\u89A7\u306E\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F: "+
(i&&i.message?i.message:i),!0)}finally{mcpLoadPromise===n&&(mcpLoadPromise=null)}})(),mcpLoadPromise=
n,await n}l(loadMcpServers,"loadMcpServers");function mcpHasEnabledServer(){return(mcpServers||[]).some(
e=>!!e.enabled)}l(mcpHasEnabledServer,"mcpHasEnabledServer");function isMcpEnabledForSend(){const e=get(
"mcp-container");if(!e||e.classList.contains("hidden"))return!1;const t=get("enable-mcp");return!!t&&
t.checked}l(isMcpEnabledForSend,"isMcpEnabledForSend");function mcpModelSupported(){try{const e=String(
get("model-select")&&get("model-select").value||"").toLowerCase();return!e||e.startsWith("glm-")?!1:
!!(e.includes("claude")||e.startsWith("kimi")||typeof isLlmModel=="function"&&isLlmModel())}catch{return!1}}
l(mcpModelSupported,"mcpModelSupported");function applyMcpPromptChipUi(){const e=get("mcp-container");
if(!e)return;const t=mcpModelSupported()&&mcpHasEnabledServer();if(e.classList.toggle("hidden",!t),syncMcpAutoSysRows(),
typeof refreshMinimalOptionsIfOpen=="function")try{refreshMinimalOptionsIfOpen()}catch{}}l(applyMcpPromptChipUi,
"applyMcpPromptChipUi");function syncMcpAutoSysRows(){const e=get("enable-skills")?!!get("enable-ski\
lls").checked:!0;["set","thread"].forEach(t=>{const n=get(`${t}-auto-sys-mcp-enabled`);n&&(n.disabled=
!0,n.checked=isMcpEnabledForSend());const i=get(`${t}-auto-sys-skills-enabled`);i&&(i.disabled=!0,i.
checked=e)})}l(syncMcpAutoSysRows,"syncMcpAutoSysRows");function renderMcpServers(){const e=get("mcp\
-server-list"),t=get("mcp-server-count");if(!e)return;const n=mcpServers.length;if(t&&(t.textContent=
`${n}\u4EF6`),!n){e.innerHTML='<div class="text-[11px] text-gray-600 py-2">\u307E\u3060\u30B5\u30FC\u30D0\u30FC\u304C\u3042\u308A\u307E\u305B\u3093\u3002\u4E0A\u306E\u30AB\u30B9\u30BF\u30E0\u8FFD\u52A0\u30D5\u30A9\u30FC\u30E0\
\u304B\u3089\u767B\u9332\u3059\u308B\u304B\u3001Google Workspace \u306E\u8A8D\u8A3C\u3092\u3057\u3066\u304F\u3060\u3055\u3044\u3002</div>',
mcpStatusMsg("mcp-status-msg","");return}const i=mcpServers.map((a,o)=>mcpServerCard(a,o)).join("");
e.innerHTML=i,mcpStatusMsg("mcp-status-msg","")}l(renderMcpServers,"renderMcpServers");function mcpServerCard(e,t){
const n=!!e.is_preset,i=e.auth_type==="oauth",a=e.auth_type==="bearer",o=i||a,r=i&&!e.oauth_client_registered,
c=Number(e.tool_count||0),d=c>0?`${c}\u30C4\u30FC\u30EB`:"\u30C4\u30FC\u30EB\u672A\u53D6\u5F97",m=mcpStateBadge(
e),g=n?'<span class="text-[9px] font-bold px-1.5 py-0.5 rounded bg-blue-700/50 text-blue-100">\u30D7\u30EA\u30BB\u30C3\u30C8<\
/span>':'<span class="text-[9px] font-bold px-1.5 py-0.5 rounded bg-purple-700/50 text-purple-100">\u30AB\
\u30B9\u30BF\u30E0</span>',b=mcpAuthBlock(e),y=i?mcpOauthClientBlock(e):"";return`
<div class="rounded border border-gray-700 bg-gray-950/50 p-3" data-mcp-server="${mcpEsc(e.slug)}">
    <div class="flex items-center justify-between gap-2 flex-wrap">
        <div class="flex items-center gap-2 min-w-0">
            <i class="fas fa-plug ${e.enabled?"text-cyan-300":"text-gray-600"}"></i>
            <div class="min-w-0">
                <span class="text-xs font-bold text-white">${mcpEsc(e.name)}</span>
                ${g} ${m}
            </div>
        </div>
        <div class="flex items-center gap-1 shrink-0">
            ${o?mcpAuthActionButton(e):""}
            ${a&&e.auth_status!=="connected",""}
            ${n?"":`<button type="button" data-progress-no-spinner="true" class="mcp-mini-btn mcp-da\
nger-btn" data-act="delete" data-id="${e.id}">\u524A\u9664</button>`}
            <label class="relative inline-flex items-center cursor-pointer ml-1" title="${e.enabled?
"\u7121\u52B9\u5316":"\u6709\u52B9\u5316"}">
                <input type="checkbox" class="sr-only peer mcp-enable-toggle" data-id="${e.id}" ${e.
enabled?"checked":""}>
                <div class="w-9 h-5 bg-gray-700 peer-focus:outline-none rounded-full peer-checked:af\
ter:translate-x-full after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-whi\
te after:rounded-full after:h-4 after:w-4 after:transition-all peer-checked:bg-[var(--theme-600)]"><\
/div>
            </label>
        </div>
    </div>
    <div class="text-[10px] text-gray-500 mt-1 break-all">${mcpEsc(e.url)}</div>
    ${e.description?`<div class="text-[10px] text-gray-500 mt-0.5">${mcpEsc(e.description)}</div>`:""}\

    ${e.last_error?`<div class="text-[10px] text-red-400 mt-1">${mcpEsc(e.last_error)}</div>`:""}
    <div class="flex items-center justify-between gap-2 mt-2 flex-wrap">
        <div class="text-[10px] text-gray-500 flex items-center gap-2">
            <span class="${c>0?"text-emerald-300":"text-gray-500"}">${d}</span>
            <button type="button" data-progress-no-spinner="true" class="mcp-mini-btn" data-act="too\
ls" data-id="${e.id}">\u30C4\u30FC\u30EB\u4E00\u89A7</button>
        </div>
        <div class="flex items-center gap-1 flex-wrap">
            <button type="button" data-progress-no-spinner="true" class="mcp-mini-btn" data-act="tes\
t" data-id="${e.id}"><i class="fas fa-plug"></i> \u63A5\u7D9A\u30C6\u30B9\u30C8</button>
            <span class="text-[9px] text-gray-600">${mcpEsc(mcpConnectionStateLabel(e))}</span>
        </div>
    </div>
    ${c>0?`<div class="hidden mt-2" data-mcp-toolbox="${e.id}"></div>`:`<div class="hidden mt-2" dat\
a-mcp-toolbox="${e.id}"><div class="text-[10px] text-gray-600">\u63A5\u7D9A\u30C6\u30B9\u30C8\u5F8C\u306B\u30C4\u30FC\u30EB\u4E00\u89A7\u304C\u8868\u793A\u3055\u308C\u307E\u3059\u3002</div></div>`}\

    ${y}
    ${b}
</div>`}l(mcpServerCard,"mcpServerCard");function mcpAuthActionButton(e){return e.auth_type==="beare\
r"?"":e.auth_status==="connected"||e.auth_status==="expired"?`<button type="button" data-progress-no\
-spinner="true" class="mcp-mini-btn mcp-auth-btn" data-act="reconnect" data-id="${e.id}"><i class="f\
as fa-sync"></i> \u518D\u8A8D\u8A3C</button>
                        <button type="button" data-progress-no-spinner="true" class="mcp-mini-btn mc\
p-danger-btn" data-act="disconnect" data-id="${e.id}"><i class="fas fa-unlink"></i> \u63A5\u7D9A\u89E3\u9664</button>`:
`<button type="button" data-progress-no-spinner="true" class="mcp-mini-btn mcp-auth-btn" data-act="a\
uth" data-id="${e.id}"><i class="fas fa-key"></i> \u8A8D\u8A3C\u3059\u308B</button>`}l(mcpAuthActionButton,
"mcpAuthActionButton");function mcpOauthClientBlock(e){const t=e.oauth_provider_key||e.slug||"",n=mcpOauthProviderLabel(
t);return e.oauth_client_registered?`
<div class="mt-2 rounded border border-gray-800 bg-black/20 p-2">
    <div class="text-[10px] text-gray-400 flex items-center justify-between">
        <span>OAuth\u30AF\u30E9\u30A4\u30A2\u30F3\u30C8\uFF08${mcpEsc(n)}\uFF09: ${mcpEsc(e.oauth_client_id_masked||
"\u767B\u9332\u6E08\u307F")}</span>
        <button type="button" data-progress-no-spinner="true" class="mcp-mini-btn" data-act="edit-oa\
uth" data-id="${e.id}">\u5909\u66F4</button>
    </div>
</div>`:`
<div class="mt-2 rounded border border-amber-700/50 bg-amber-950/20 p-2">
    <div class="text-[10px] text-amber-300 mb-1">${mcpEsc(n)} \u306E OAuth \u30AF\u30E9\u30A4\u30A2\u30F3\u30C8\u60C5\u5831\uFF08Client ID / Secret\uFF09\u304C\u5FC5\
\u8981\u3067\u3059\u3002</div>
    <div class="grid grid-cols-1 md:grid-cols-2 gap-1">
        <input type="text" data-oauth-pk="${mcpEsc(t)}" data-oauth-role="cid" placeholder="Client ID\
" autocomplete="off" data-1p-ignore="true" class="w-full bg-gray-800 border border-gray-700 rounded \
px-2 py-1 text-xs text-white">
        <input type="password" data-oauth-pk="${mcpEsc(t)}" data-oauth-role="secret" placeholder="Cl\
ient Secret" autocomplete="off" data-1p-ignore="true" class="w-full bg-gray-800 border border-gray-7\
00 rounded px-2 py-1 text-xs text-white">
    </div>
    <div class="flex justify-end mt-1">
        <button type="button" data-progress-no-spinner="true" class="mcp-mini-btn" data-act="save-oa\
uth" data-id="${e.id}" data-pk="${mcpEsc(t)}">\u4FDD\u5B58</button>
    </div>
</div>`}l(mcpOauthClientBlock,"mcpOauthClientBlock");function mcpAuthBlock(e){if(e.auth_type==="bear\
er")return`
<div class="mt-2 rounded border border-gray-800 bg-black/20 p-2">
    <div class="text-[10px] text-gray-400 mb-1">Bearer \u30C8\u30FC\u30AF\u30F3 ${!!e.auth_has_token?
'<span class="text-emerald-300">\uFF08\u4FDD\u5B58\u6E08\u307F\u30FB********\uFF09</span>':'<span cl\
ass="text-amber-300">\uFF08\u672A\u8A2D\u5B9A\uFF09</span>'}</div>
    <div class="flex gap-1">
        <input type="password" data-bearer-id="${e.id}" placeholder="Bearer \u30C8\u30FC\u30AF\u30F3" autocomplete="off"\
 data-1p-ignore="true" class="flex-1 bg-gray-800 border border-gray-700 rounded px-2 py-1 text-xs te\
xt-white">
        <button type="button" data-progress-no-spinner="true" class="mcp-mini-btn mcp-auth-btn" data\
-act="save-bearer" data-id="${e.id}">\u4FDD\u5B58</button>
    </div>
</div>`;if(e.auth_type==="oauth"){const t=e.oauth_provider_key||e.slug||"";return`
<div class="text-[10px] text-gray-600 mt-1">${!e.oauth_client_registered?"OAuth\u30AF\u30E9\u30A4\u30A2\u30F3\u30C8\u60C5\u5831\u3092\u4FDD\u5B58\u3059\u308B\u3068\u300C\u8A8D\u8A3C\u3059\u308B\u300D\u304C\
\u4F7F\u3048\u307E\u3059\u3002":""}</div>`}return""}l(mcpAuthBlock,"mcpAuthBlock");async function mcpToggleEnabled(e,t){
mcpStatusMsg("mcp-status-msg",t?"\u6709\u52B9\u5316\u3057\u3066\u3044\u307E\u3059...":"\u7121\u52B9\u5316\u3057\u3066\u3044\u307E\u3059...",
!1);try{const n=await apiFetch(MCP_URLS.server(e),{method:"PUT",headers:{"Content-Type":"application\
/json"},body:JSON.stringify({enabled:t})});if(!n.ok){const a=await n.json().catch(()=>({}));mcpStatusMsg(
"mcp-status-msg",a.error||"\u66F4\u65B0\u306B\u5931\u6557\u3057\u307E\u3057\u305F",!0);return}const i=await n.
json();mcpStatusMsg("mcp-status-msg",t?"\u6709\u52B9\u306B\u3057\u307E\u3057\u305F\u3002\u30C1\u30E3\u30C3\u30C8\u306E\u30E2\u30C7\u30EB\u3078\u30C4\u30FC\u30EB\u304C\u516C\u958B\u3055\u308C\u307E\u3059\u3002":
"\u7121\u52B9\u306B\u3057\u307E\u3057\u305F\u3002",!1),loadMcpServers(!0)}catch(n){mcpStatusMsg("mcp\
-status-msg","\u66F4\u65B0\u306B\u5931\u6557\u3057\u307E\u3057\u305F: "+(n&&n.message?n.message:n),!0)}}
l(mcpToggleEnabled,"mcpToggleEnabled");async function mcpOpenAuth(e){mcpStatusMsg("mcp-status-msg","\
\u8A8D\u53EFURL\u3092\u6E96\u5099\u3057\u3066\u3044\u307E\u3059...",!1);try{const t=await apiFetch(MCP_URLS.
authStart(e),{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({})});if(!t.
ok){const a=await t.json().catch(()=>({}));a.requires_oauth_client?mcpStatusMsg("mcp-status-msg",a.error||
"OAuth\u30AF\u30E9\u30A4\u30A2\u30F3\u30C8\u60C5\u5831\u3092\u5148\u306B\u767B\u9332\u3057\u3066\u304F\u3060\u3055\u3044\u3002",
!0):mcpStatusMsg("mcp-status-msg",a.error||"\u8A8D\u53EFURL\u306E\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
!0);return}const n=await t.json();if(!n.url){mcpStatusMsg("mcp-status-msg","\u8A8D\u53EFURL\u304C\u8FD4\u308A\u307E\u305B\u3093\u3067\u3057\u305F",
!0);return}const i=window.open(n.url,"_blank","width=520,height=680");if(i){mcpOauthPopups.push(i),mcpStatusMsg(
"mcp-status-msg","Google\u306E\u753B\u9762\u3067\u8A31\u53EF\u3057\u3066\u304F\u3060\u3055\u3044\u3002\u5B8C\u4E86\u5F8C\u3053\u306E\u30BF\u30D6\u306B\u53CD\u6620\u3055\u308C\u307E\u3059\u3002",
!1);const a=window.setInterval(()=>{(!i||i.closed)&&(window.clearInterval(a),loadMcpServers(!0))},1200)}else
mcpStatusMsg("mcp-status-msg","\u30DD\u30C3\u30D7\u30A2\u30C3\u30D7\u304C\u30D6\u30ED\u30C3\u30AF\u3055\u308C\u307E\u3057\u305F\u3002",
!0)}catch(t){mcpStatusMsg("mcp-status-msg","\u8A8D\u53EFURL\u306E\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F: "+
(t&&t.message?t.message:t),!0)}}l(mcpOpenAuth,"mcpOpenAuth");async function mcpDisconnect(e){if(window.
confirm("\u3053\u306E\u30B5\u30FC\u30D0\u30FC\u306E\u8A8D\u8A3C\u60C5\u5831\uFF08\u30C8\u30FC\u30AF\u30F3\uFF09\u3092\u524A\u9664\u3057\u3066\u63A5\u7D9A\u3092\u89E3\u9664\u3057\u307E\u3059\u304B\uFF1F"))
try{const t=await apiFetch(MCP_URLS.authDisconnect(e),{method:"POST",headers:{"Content-Type":"applic\
ation/json"},body:"{}"});if(!t.ok){const n=await t.json().catch(()=>({}));mcpStatusMsg("mcp-status-m\
sg",n.error||"\u63A5\u7D9A\u89E3\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F",!0);return}mcpStatusMsg(
"mcp-status-msg","\u63A5\u7D9A\u3092\u89E3\u9664\u3057\u307E\u3057\u305F\u3002",!1),loadMcpServers(!0)}catch(t){
mcpStatusMsg("mcp-status-msg","\u63A5\u7D9A\u89E3\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F: "+
(t&&t.message?t.message:t),!0)}}l(mcpDisconnect,"mcpDisconnect");async function mcpDeleteServer(e){if(window.
confirm("\u3053\u306E\u30AB\u30B9\u30BF\u30E0MCP\u30B5\u30FC\u30D0\u30FC\u3092\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F"))
try{const t=await apiFetch(MCP_URLS.server(e),{method:"DELETE"});if(!t.ok){const n=await t.json().catch(
()=>({}));mcpStatusMsg("mcp-status-msg",n.error||"\u524A\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
!0);return}mcpStatusMsg("mcp-status-msg","\u524A\u9664\u3057\u307E\u3057\u305F\u3002",!1),loadMcpServers(
!0)}catch(t){mcpStatusMsg("mcp-status-msg","\u524A\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F: "+
(t&&t.message?t.message:t),!0)}}l(mcpDeleteServer,"mcpDeleteServer");async function mcpTestServer(e,t){
mcpStatusMsg("mcp-status-msg","\u63A5\u7D9A\u30C6\u30B9\u30C8\u4E2D...",!1);try{const n=await apiFetch(
MCP_URLS.test(e),{method:"POST",headers:{"Content-Type":"application/json"},body:"{}"}),i=await n.json().
catch(()=>({}));if(!n.ok){mcpStatusMsg("mcp-status-msg",i.error||"\u63A5\u7D9A\u30C6\u30B9\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
!0);return}i.probe&&i.probe.message&&mcpStatusMsg("mcp-status-msg",i.probe.message,!i.probe.ok),loadMcpServers(
!0)}catch(n){mcpStatusMsg("mcp-status-msg","\u63A5\u7D9A\u30C6\u30B9\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F: "+
(n&&n.message?n.message:n),!0)}}l(mcpTestServer,"mcpTestServer");async function mcpLoadTools(e){const t=document.
querySelector(`[data-mcp-toolbox="${e}"]`);if(t){t.classList.remove("hidden"),t.innerHTML='<div clas\
s="text-[10px] text-gray-500">\u8AAD\u307F\u8FBC\u307F\u4E2D...</div>';try{const n=await apiFetch(MCP_URLS.
tools(e)),i=await n.json().catch(()=>({}));if(!n.ok){t.innerHTML=`<div class="text-[10px] text-red-4\
00">${mcpEsc(i.error||"\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F")}</div>`;return}const a=i&&
Array.isArray(i.tools)?i.tools:[];if(!a.length){t.innerHTML='<div class="text-[10px] text-gray-600">\
\u30C4\u30FC\u30EB\u4E00\u89A7\u304C\u3042\u308A\u307E\u305B\u3093\u3002\u300C\u63A5\u7D9A\u30C6\u30B9\u30C8\u300D\u3067\u53D6\u5F97\u3057\u3066\u304F\u3060\u3055\u3044\u3002</div>';
return}const o=a.map((r,c)=>`
<div class="flex items-start justify-between gap-2 py-1 border-b border-gray-800 last:border-0">
    <div class="min-w-0">
        <div class="text-[11px] text-cyan-200 font-mono">${mcpEsc(r.name)}</div>
        <div class="text-[10px] text-gray-500 line-clamp-2">${mcpEsc(r.description||"")}</div>
    </div>
    <span class="text-[9px] shrink-0 px-1.5 py-0.5 rounded ${r.read_only?"bg-emerald-800/40 text-eme\
rald-200":"bg-amber-800/40 text-amber-200"}">${r.read_only?"\u8AAD\u307F\u53D6\u308A":"\u5909\u66F4"}\
</span>
</div>`).join("");t.innerHTML=`<div class="rounded border border-gray-800 bg-black/20 p-2">${o}</div\
>`}catch{t.innerHTML='<div class="text-[10px] text-red-400">\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F</div>'}}}
l(mcpLoadTools,"mcpLoadTools");async function mcpSaveOauthClient(e,t,n,i){mcpStatusMsg("mcp-status-m\
sg","\u4FDD\u5B58\u3057\u3066\u3044\u307E\u3059...",!1);const a={provider_key:e,client_id:t,client_secret:n};
try{const o=await apiFetch(MCP_URLS.oauthClient(),{method:"PUT",headers:{"Content-Type":"application\
/json"},body:JSON.stringify(a)}),r=await o.json().catch(()=>({}));if(!o.ok){mcpStatusMsg("mcp-status\
-msg",r.error||"\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F",!0);return}mcpStatusMsg("mcp\
-status-msg","OAuth\u30AF\u30E9\u30A4\u30A2\u30F3\u30C8\u60C5\u5831\u3092\u4FDD\u5B58\u3057\u307E\u3057\u305F\u3002",
!1),loadMcpServers(!0)}catch(o){mcpStatusMsg("mcp-status-msg","\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F: "+
(o&&o.message?o.message:o),!0)}}l(mcpSaveOauthClient,"mcpSaveOauthClient");async function mcpAddCustomServer(){
const e=get("mcp-custom-name"),t=get("mcp-custom-url"),n=get("mcp-custom-auth"),i=get("mcp-custom-de\
sc"),a=get("mcp-custom-bearer"),o=get("mcp-custom-status"),r=get("mcp-add-server-btn");if(!e||!t||!n)
return;const c=(e.value||"").trim(),d=(t.value||"").trim(),m=n.value||"none",g=i?(i.value||"").trim():
"",b=(a&&a.value||"").trim();if(!c||!d){o&&(o.textContent="\u8868\u793A\u540D\u3068URL\u306F\u5FC5\u9808\u3067\u3059",
o.style.color="#f87171");return}r&&(r.disabled=!0),o&&(o.textContent="\u63A5\u7D9A\u30C6\u30B9\u30C8\u4E2D...",
o.style.color="#9ca3af");const y={name:c,url:d,auth_type:m,description:g};m==="bearer"&&b&&(y.bearer_token=
b);try{const w=await apiFetch(MCP_URLS.servers(),{method:"POST",headers:{"Content-Type":"application\
/json"},body:JSON.stringify(y)}),x=await w.json().catch(()=>({}));if(!w.ok){o&&(o.textContent=x.error||
"\u8FFD\u52A0\u306B\u5931\u6557\u3057\u307E\u3057\u305F",o.style.color="#f87171");return}o&&(o.textContent=
x.probe&&x.probe.message||"\u8FFD\u52A0\u3057\u307E\u3057\u305F",o.style.color=x.probe&&x.probe.ok?"\
#34d399":"#fbbf24"),e.value="",t.value="",i&&(i.value=""),a&&(a.value=""),mcpLoaded=!1,loadMcpServers(
!0)}catch(w){o&&(o.textContent="\u8FFD\u52A0\u306B\u5931\u6557\u3057\u307E\u3057\u305F: "+(w&&w.message?
w.message:w),o.style.color="#f87171")}finally{r&&(r.disabled=!1)}}l(mcpAddCustomServer,"mcpAddCustom\
Server");function bindMcpSettingsUi(){const e=get("mcp-server-list");if(!e)return;const t=get("mcp-a\
dd-server-btn");t&&t.addEventListener("click",mcpAddCustomServer);const n=get("mcp-custom-auth"),i=get(
"mcp-custom-bearer-wrap");if(n&&i){const o=l(()=>{i.classList.toggle("hidden",n.value!=="bearer")},"\
syncBearer");n.addEventListener("change",o),o()}const a=get("mcp-save-google-client-btn");a&&a.addEventListener(
"click",async()=>{const o=get("mcp-google-client-id"),r=get("mcp-google-client-secret"),c=get("mcp-g\
oogle-client-state"),d=o?o.value:"",m=r?r.value:"";if(!d&&!m){c&&(c.textContent="Client ID \u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
c.style.color="#f87171");return}await mcpSaveOauthClient(mcpGoogleProviderKey,d||"********",m||"****\
****",null)}),e.addEventListener("click",async o=>{const r=o.target.closest("[data-act]");if(!r)return;
const c=r.getAttribute("data-act"),d=r.getAttribute("data-id");if(c==="test"){o.preventDefault(),mcpTestServer(
d);return}if(c==="tools"){o.preventDefault(),mcpLoadTools(d);return}if(c==="auth"||c==="reconnect"){
o.preventDefault(),mcpOpenAuth(d);return}if(c==="disconnect"){o.preventDefault(),mcpDisconnect(d);return}
if(c==="delete"){o.preventDefault(),mcpDeleteServer(d);return}if(c==="edit-oauth"){if(o.preventDefault(),
r.closest("[data-mcp-server]")){const g=r.getAttribute("data-oauth-pk")||"",b=mcpServers.find(x=>String(
x.id)===String(d)),y=document.createElement("div");y.className="mt-2 rounded border border-amber-700\
/50 bg-amber-950/20 p-2",y.innerHTML=`
    <div class="grid grid-cols-1 md:grid-cols-2 gap-1">
        <input type="text" placeholder="Client ID" autocomplete="off" data-1p-ignore="true" class="m\
cp-oauth-edit-cid w-full bg-gray-800 border border-gray-700 rounded px-2 py-1 text-xs text-white" va\
lue="">
        <input type="password" placeholder="Client Secret" autocomplete="off" data-1p-ignore="true" \
class="mcp-oauth-edit-sec w-full bg-gray-800 border border-gray-700 rounded px-2 py-1 text-xs text-w\
hite">
    </div>
    <div class="flex justify-end mt-1 gap-1">
        <button type="button" data-progress-no-spinner="true" class="mcp-mini-btn" data-act="save-oa\
uth" data-id="${d}" data-pk="${mcpEsc(b&&(b.oauth_provider_key||b.slug)||"")}">\u4FDD\u5B58</button>
    </div>`;const w=r.closest("div");w.parentNode.insertBefore(y,w.nextSibling),r.remove()}return}if(c===
"save-oauth"){o.preventDefault();const m=r.getAttribute("data-pk")||"",g=r.closest("[data-mcp-server\
]")||document,b=g.querySelectorAll('[data-oauth-role="cid"], .mcp-oauth-edit-cid'),y=g.querySelectorAll(
'[data-oauth-role="secret"], .mcp-oauth-edit-sec'),w=b.length?b[b.length-1].value:"",x=y.length?y[y.
length-1].value:"";if(!w&&!x){mcpStatusMsg("mcp-status-msg","Client ID \u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
!0);return}mcpSaveOauthClient(m,w||"********",x||"********",d);return}if(c==="save-bearer"){o.preventDefault();
const m=document.querySelector(`[data-bearer-id="${d}"]`),g=m?m.value:"";if(!g||g.trim()===""){mcpStatusMsg(
"mcp-status-msg","Bearer\u30C8\u30FC\u30AF\u30F3\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
!0);return}mcpStatusMsg("mcp-status-msg","\u4FDD\u5B58\u3057\u3066\u3044\u307E\u3059...",!1);try{const b=await apiFetch(
MCP_URLS.server(d),{method:"PUT",headers:{"Content-Type":"application/json"},body:JSON.stringify({bearer_token:g})}),
y=await b.json().catch(()=>({}));if(!b.ok){mcpStatusMsg("mcp-status-msg",y.error||"\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
!0);return}mcpStatusMsg("mcp-status-msg","Bearer\u30C8\u30FC\u30AF\u30F3\u3092\u4FDD\u5B58\u3057\u307E\u3057\u305F\u3002",
!1),loadMcpServers(!0)}catch{mcpStatusMsg("mcp-status-msg","\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
!0)}return}}),e.addEventListener("change",o=>{const r=o.target.closest(".mcp-enable-toggle");r&&mcpToggleEnabled(
r.getAttribute("data-id"),r.checked)})}l(bindMcpSettingsUi,"bindMcpSettingsUi");const initMcpUi=l(()=>{
try{bindMcpSettingsUi()}catch{}try{loadMcpServers()}catch{}},"initMcpUi");document.readyState==="loa\
ding"?document.addEventListener("DOMContentLoaded",initMcpUi,{once:!0}):initMcpUi();function bindMcpPromptToggle(){
const e=get("enable-mcp"),t=get("enable-skills"),n=l(()=>{if(syncMcpAutoSysRows(),typeof refreshMinimalOptionsIfOpen==
"function")try{refreshMinimalOptionsIfOpen()}catch{}},"refresh");e&&e.addEventListener("change",n),t&&
t.addEventListener("change",n)}if(l(bindMcpPromptToggle,"bindMcpPromptToggle"),document.readyState===
"loading")document.addEventListener("DOMContentLoaded",()=>{try{bindMcpPromptToggle()}catch{}});else
try{bindMcpPromptToggle()}catch{}function getModelTags(e,t){const n=[],i=(e.id||"").toLowerCase(),a=(e.
name||"").toLowerCase(),o=(e.desc||"").toLowerCase(),r=(t.category||"").toLowerCase();return(r.includes(
"gemini")||i.includes("gemini")||a.includes("gemini")||o.includes("gemini")||r.includes("banana")||a.
includes("banana"))&&n.push("gemini"),(r.includes("deepseek")||i.includes("deepseek")||a.includes("d\
eepseek")||o.includes("deepseek"))&&n.push("deepseek"),(i.startsWith("glm-")||r.includes("z.ai"))&&n.
push("zai"),(r.includes("mistral")||i.includes("mistral")||a.includes("mistral")||o.includes("mistra\
l")||i.includes("ocr")||r.includes("ocr"))&&n.push("mistral"),(r.includes("ideogram")||i.includes("i\
deogram")||a.includes("ideogram"))&&n.push("ideogram"),(r.includes("gpt")||r.includes("openai")||i.includes(
"gpt")||a.includes("gpt")||o.includes("openai"))&&n.push("openai"),(r.includes("xai")||r.includes("g\
rok")||i.includes("grok")||a.includes("grok")||o.includes("xai"))&&n.push("xai"),(r.includes("image")||
i.includes("image")||a.includes("image")||o.includes("image"))&&n.push("image"),(r.includes("audio")||
r.includes("music")||r.includes("transcription")||r.includes("speech")||i.includes("tts")||i.includes(
"transcri")||a.includes("tts")||a.includes("transcri")||a.includes("voice")||o.includes("tts")||i.includes(
"realtime")||i.includes("live")||i.includes("voice-agent")||i.includes("native-audio")||a.includes("\
audio")||o.includes("audio")||o.includes("speech-to-text"))&&n.push("audio"),(i.includes("reasoning")||
a.includes("reasoning")||o.includes("reasoning"))&&n.push("reasoning"),(r.includes("deepseek")||i.includes(
"deepseek")||a.includes("deepseek"))&&!n.includes("reasoning")&&n.push("reasoning"),(i.includes("fas\
t")||a.includes("fast")||o.includes("fast")||r.includes("fast"))&&n.push("fast"),(i.includes("deepse\
ek-v4-flash")||r.includes("deepseek")&&a.includes("flash"))&&!n.includes("fast")&&n.push("fast"),(r.
includes("anthropic")||i.includes("claude")||a.includes("claude")||o.includes("anthropic"))&&n.push(
"anthropic"),(r.includes("kimi")||i.includes("kimi")||a.includes("kimi")||o.includes("moonshot"))&&n.
push("kimi"),(r.includes("video")||i.includes("video")||i.startsWith("veo-")||i.includes("omni-")||a.
includes("video")||o.includes("video"))&&n.push("video"),(r.includes("music")||i.startsWith("lyria-")||
a.includes("music")||o.includes("music")||o.includes("song"))&&n.push("music"),(r.includes("transcri\
ption")||i.includes("transcri")||a.includes("transcri")||o.includes("transcription")||o.includes("sp\
eech-to-text"))&&n.push("transcription"),(r.includes("ocr")||i.includes("ocr")||a.includes("ocr")||o.
includes("ocr"))&&n.push("ocr"),(r.includes("agent")||i.includes("agent")||a.includes("agent")||o.includes(
"agentic")||o.includes("computer use")||o.includes("deep research"))&&n.push("agent"),e.agenticView&&
n.push("agentic view"),n}l(getModelTags,"getModelTags");function updateModelTagUi(){const e=get("mod\
el-tag-bar");if(!e)return;e.querySelectorAll(".model-tag-btn").forEach(n=>{const i=n.innerText.trim().
toLowerCase(),a=(i==="all"?"all":i)===activeModelTag;n.classList.toggle("is-active",a)})}l(updateModelTagUi,
"updateModelTagUi");function getModelCapabilitySearchTerms(e){const t=String(e.id||"").toLowerCase(),
n=[],i=t.includes("deepseek"),a=t.includes("tts"),o=t.startsWith("mistral-ocr"),r=a||o||t.startsWith(
"ideogram-")||t.includes("transcribe")||t.includes("realtime")||t.includes("voice-agent")||t.includes(
"native-audio")||t.includes("live")||t.includes("image")||t.includes("video")||t.includes("gemini")&&
t.includes("nano")||t.startsWith("veo-")||t.includes("omni-flash")||t.startsWith("lyria-")||t.includes(
"embedding"),c=!r&&(t.includes("gpt")||t.includes("gemini")||t.includes("grok")||i||t.startsWith("gl\
m-")||t.startsWith("deep-research-")||t.startsWith("antigravity-")),d=l((...g)=>g.forEach(b=>n.push(
b,b.replace(/-/g," "))),"add");if((t==="gemini-nano-banana-3"||t==="gemini-nano-banana-2.1"||t.includes(
"gemini-3.1-flash-image")||t.includes("gemini-3-pro-image")||t.includes("gemini-2.5-flash-image"))&&
d("image generation","image editing"),t==="gemini-nano-banana-3"?d("thinking","\u601D\u8003","minima\
l","medium","high","thinking level","video input","8k","alpha","transparent","\u900F\u904E","\u900F\u660E",
"layer decomposition","\u30EC\u30A4\u30E4\u30FC\u5206\u89E3","segmentation","\u30BB\u30B0\u30E1\u30F3\u30C6\u30FC\u30B7\u30E7\u30F3",
"object cutout","\u7269\u4F53\u5207\u308A\u629C\u304D","instance segmentation","\u30A4\u30F3\u30B9\u30BF\u30F3\u30B9\u5206\u5272",
"upscale","\u30A2\u30C3\u30D7\u30B9\u30B1\u30FC\u30EB","svg","layered svg","mask","\u30DE\u30B9\u30AF\u7DE8\u96C6",
"custom size","custom wxh","\u30AB\u30B9\u30BF\u30E0\u30B5\u30A4\u30BA","image search","\u753B\u50CF\u691C\u7D22",
"depth map","\u6DF1\u5EA6\u30DE\u30C3\u30D7","normal map","\u6CD5\u7DDA\u30DE\u30C3\u30D7","dense vi\
sual perception","\u77E5\u899A"):t==="gemini-nano-banana-2.1"?d("thinking","\u601D\u8003","minimal",
"medium","high","thinking level","video input"):t==="gemini-3.1-flash-lite-image"||t==="gemini-3.1-f\
lash-image"?d("thinking","\u601D\u8003","minimal","high","thinking level"):t.includes("gemini")&&!r&&
(d("thinking","\u601D\u8003","thinking level"),t==="gemini-4-hydrogen"||t==="gemini-4-neon"?d("low",
"medium","high","xhigh"):t==="gemini-4-carbon"||t==="gemini-4-argon"||t==="gemini-3.8-flash"||t==="g\
emini-3.7-flash"?d("low","medium","high"):t==="gemini-3.6-flash"?d("medium","high"):t==="gemini-3.5-\
flash-lite"?d("minimal","medium","high"):t.includes("flash")?d("minimal","low","medium","high"):d("l\
ow","high")),i&&(d("thinking","\u601D\u8003","reasoning","\u63A8\u8AD6","reasoning effort","high"),t!==
"deepseek-v4-pro"&&d("low"),t.includes("v4-flash")&&d("none","max")),c&&(t.includes("gpt-5")||t.includes(
"o1")||t.includes("o3")||t.includes("grok-4.3")||t.includes("grok-4.5")||t.includes("grok-4.6")||t.includes(
"grok-4.20-0309-reasoning")||t.includes("grok-build")||t.includes("multi-agent")||t.includes("gpt")&&
!a)){d("reasoning","\u63A8\u8AD6","reasoning effort","low","high");const g=t==="gpt-5.6"||t.startsWith(
"gpt-5.6-"),b=t.startsWith("gpt-6"),y=t.includes("grok-4.6"),w=t.includes("grok-4.3")||t.includes("g\
rok-4.5")||y||t.includes("grok-4.20-0309-reasoning")||t.includes("grok-build")||t.includes("multi-ag\
ent")||t.includes("gpt-5")||b||t.includes("o1")||t.includes("o3"),x=t.includes("grok-4.3")||t.includes(
"grok-build")||t.includes("gpt-5")||t==="gpt-6-sol"||t==="gpt-6-luna"||t==="gpt-6.1-terra"||i;w&&d("\
medium"),x&&d("none"),(g||b||i)&&d("max"),(y||t.includes("multi-agent")||g||b)&&d("xhigh")}return t.
includes("claude")&&d("thinking","\u601D\u8003","thinking budget","budget"),t==="waifu2x"&&d("waifu2\
x","upscale","super resolution","denoise","\u9AD8\u753B\u8CEA\u5316","\u8D85\u89E3\u50CF","\u62E1\u5927",
"\u30CE\u30A4\u30BA\u9664\u53BB","local","\u30ED\u30FC\u30AB\u30EB","swin_unet","cunet","webgpu","on\
nx"),t==="realesrgan"&&d("realesrgan","real-esrgan","esrgan","upscale","super resolution","denoise",
"\u9AD8\u753B\u8CEA\u5316","\u8D85\u89E3\u50CF","\u62E1\u5927","\u5199\u771F","\u30A2\u30CB\u30E1","\
local","\u30ED\u30FC\u30AB\u30EB","x4plus","x2plus","anime_6b","general-x4v3","animevideov3","webgpu",
"onnx"),e.agenticView&&d("agentic view"),[...new Set(n)]}l(getModelCapabilitySearchTerms,"getModelCa\
pabilitySearchTerms");let settingsModelPickerTarget=null;const settingsModelPickerTargets=["set-defa\
ult-model","set-default-vision-model"];function syncSettingsModelPickerLabels(){settingsModelPickerTargets.
forEach(e=>{var i;const t=get(e),n=get(e+"-label");t&&n&&(n.textContent=((i=t.selectedOptions[0])==null?
void 0:i.textContent)||t.value||"\u30E2\u30C7\u30EB\u3092\u9078\u629E")})}l(syncSettingsModelPickerLabels,
"syncSettingsModelPickerLabels");function modelPickerSelectedId(){var e;return((e=get(settingsModelPickerTarget||
"model-select"))==null?void 0:e.value)||""}l(modelPickerSelectedId,"modelPickerSelectedId");function settingsModelPickerAllows(e){
var t;return settingsModelPickerTarget?Array.from(((t=get(settingsModelPickerTarget))==null?void 0:t.
options)||[]).some(n=>n.value===e):!0}l(settingsModelPickerAllows,"settingsModelPickerAllows");function openSettingsModelPicker(e,t=!1){
const n=get("settings-modal");if(!settingsModalLoaded||!settingsModelPickerTargets.includes(e)||!(n!=
null&&n.classList.contains("modal-open")||n!=null&&n.classList.contains("modal-prep")))return;const i=get(
e);!i||i.disabled||!i.options.length||(settingsModelPickerTarget=e,window._visionPickerActive=!1,t||
history.pushState({...history.state,settingsModelPicker:e},"","/settings"),get("settings-modal").inert=
!0,activeModelTag="all",openModelModal())}l(openSettingsModelPicker,"openSettingsModelPicker"),window.
openSettingsModelPicker=openSettingsModelPicker;const modelListGroups=[];let modelListBanner=null,modelListEmpty=null,
modelListBuilt=!1,modelListAnimated=!1,modelListRenderFrame=0;function isLlmModelForDisplay(e){const t=String(
e&&e.id||"").toLowerCase();return!/(ocr|tts|transcri|realtime|voice-agent|native-audio|\blive\b|image|video|embedding|lyria|veo|omni-|ideogram|deep-research|antigravity|computer-use|robotics)/.
test(t)}l(isLlmModelForDisplay,"isLlmModelForDisplay");function buildModelList(){const e=get("model-\
list-container");if(!e||modelListBuilt)return;e.innerHTML="",modelListBanner=document.createElement(
"div"),modelListBanner.className="model-banner hidden",e.appendChild(modelListBanner);const t=new Map;
MODELS.forEach(n=>{n.items.filter(i=>!i.deprecated).forEach(i=>{const a=getModelApiProvider(i.id)||"\
other";t.has(a)||t.set(a,[]),t.get(a).push({model:i,category:n.category})})}),t.forEach((n,i)=>{const a=document.
createElement("section");a.className="model-list-group";const o=PROVIDER_LABELS[i]||i;a.innerHTML=`
                    <div class="model-group-header">
                        <i class="fas fa-brain text-green-400"></i>
                        <div>
                            <h3 class="model-group-title">${o}</h3>
                            <p class="model-group-desc">LLM models first</p>
                        </div>
                    </div>
                    <div class="model-group-grid"></div>
                `;const r=a.querySelector(".model-group-grid"),c=n.map(d=>({...d,provider:i})).sort(
(d,m)=>Number(isLlmModelForDisplay(m.model))-Number(isLlmModelForDisplay(d.model))).map(({model:d,category:m,
provider:g})=>{const b=document.createElement("button"),y=String(d.apiId||d.id||"").trim(),w=d.agenticView?
'<span class="inline-flex items-center gap-1 rounded-full border border-teal-500/40 bg-teal-900/20 p\
x-2 py-0.5 text-[9px] font-semibold text-teal-200 whitespace-nowrap" title="Agentic View\u5BFE\u5FDC\uFF1A\u753B\u50CF\u3092\u30AF\u30ED\u30C3\u30D7\u3057\u3066\
\u518D\u89B3\u5BDF\u3057\u306A\u304C\u3089\u63A8\u8AD6\u3092\u7D99\u7D9A\u3067\u304D\u307E\u3059"><i class="fas fa-eye" aria-hidden="true"></i>Agentic View</span>':
"",x=y?`<div class="text-[10px] text-cyan-300/90 mt-1.5 font-mono break-all"><span class="font-sans \
text-gray-500 mr-1">API model:</span>${escapeHtml(y)}</div>`:"",k=d.price?`<div class="text-[10px] t\
ext-amber-400/90 mt-1.5 font-mono flex items-start gap-1"><i class="fas fa-tag text-[9px] mt-0.5 opa\
city-70 shrink-0"></i><span>${d.price}</span></div>`:"";return b.type="button",b.className="model-ca\
rd",b.dataset.selected="0",b.onclick=()=>selectModelByUser(d.id,d.name),b.innerHTML=`
                            <div class="flex justify-between items-start gap-2 w-full mb-1">
                                <div class="flex flex-wrap items-center gap-2 min-w-0">
                                    <span class="model-name font-bold text-sm">${d.name}</span>
                                    ${w}
                                </div>
                                <i class="model-selected-icon fas fa-check-circle hidden shrink-0 mt\
-0.5"></i>
                            </div>
                            <span class="model-desc text-[10px]">${d.desc}</span>
                            ${x}
                            ${k}
                        `,r.appendChild(b),{model:d,button:b,searchText:`${d.name} ${d.id} ${y} ${d.
agenticView?"agentic view":""} ${m} ${getModelTags(d,{category:m}).join(" ")} ${getModelCapabilitySearchTerms(
d).join(" ")}`.toLowerCase(),provider:g,tags:new Set(getModelTags(d,{category:m}))}});modelListGroups.
push({element:a,entries:c}),e.appendChild(a)}),modelListEmpty=document.createElement("div"),modelListEmpty.
className="model-list-empty hidden",e.appendChild(modelListEmpty),modelListBuilt=!0}l(buildModelList,
"buildModelList");function updateModelButtonSelection(e,t){const n=t===e.model.id;if(e.button.dataset.
selected===(n?"1":"0"))return;e.button.dataset.selected=n?"1":"0",e.button.classList.toggle("is-sele\
cted",n);const i=e.button.querySelector(".model-selected-icon");i&&i.classList.toggle("hidden",!n)}l(
updateModelButtonSelection,"updateModelButtonSelection");function renderModelList(e="",t={}){const n=get(
"model-list-container");if(!n)return;buildModelList();const i=e.toLowerCase(),a=settingsModelPickerTarget||
window._visionPickerActive?null:getPromptCacheLockedProvider(),o=a?PROVIDER_LABELS[a]||a:"",r=modelPickerSelectedId();
let c=0;modelListBanner.classList.toggle("hidden",!a),a&&(modelListBanner.innerHTML=`<i class="fas f\
a-database mr-1.5"></i>PromptCache \u6709\u52B9\u4E2D: <strong>${o}</strong> \u306E\u30E2\u30C7\u30EB\u306E\u307F\u9078\u629E\u3067\u304D\u307E\u3059\uFF08\u4ED6API\u3078\u306E\u5207\u66FF\u306F\u4E0D\
\u53EF\uFF09`),modelListGroups.forEach(d=>{let m=0;d.entries.forEach(g=>{const b=settingsModelPickerAllows(
g.model.id)&&g.searchText.includes(i)&&(!a||g.provider===a)&&(activeModelTag==="all"||g.tags.has(activeModelTag));
g.button.classList.toggle("hidden",!b),updateModelButtonSelection(g,r),b&&(m+=1)}),d.element.classList.
toggle("hidden",m===0),c+=m}),modelListEmpty.classList.toggle("hidden",c!==0),c===0&&(modelListEmpty.
textContent=a?`No ${o} models found.`:"No models found."),t.animate&&!modelListAnimated&&(modelListAnimated=
!0,n.classList.add("model-list-animate"))}l(renderModelList,"renderModelList");function scheduleModelListRender(e){
modelListRenderFrame&&cancelAnimationFrame(modelListRenderFrame),modelListRenderFrame=requestAnimationFrame(
()=>{modelListRenderFrame=0,renderModelList(e)})}l(scheduleModelListRender,"scheduleModelListRender");
function animateModelCategoryChange(){const e=get("model-list-container");e&&(e.classList.remove("mo\
del-category-enter"),e.offsetWidth,e.classList.add("model-category-enter"))}l(animateModelCategoryChange,
"animateModelCategoryChange");let modelListScrollFrame=0;function scrollSelectedModelIntoView(){const e=get(
"model-list-container"),t=modelPickerSelectedId(),n=modelListGroups.flatMap(y=>y.entries).find(y=>y.
model.id===t);if(!e||!n||n.button.classList.contains("hidden"))return;const i=e.getBoundingClientRect(),
a=n.button.getBoundingClientRect(),o=12;let r=e.scrollTop;if(a.top<i.top+o?r+=a.top-i.top-o:a.bottom>
i.bottom-o&&(r+=a.bottom-i.bottom+o),r=Math.max(0,Math.min(r,e.scrollHeight-e.clientHeight)),Math.abs(
r-e.scrollTop)<1)return;if(modelListScrollFrame&&cancelAnimationFrame(modelListScrollFrame),window.matchMedia(
"(prefers-reduced-motion: reduce)").matches){e.scrollTop=r;return}const c=e.scrollTop,d=r-c,m=performance.
now(),g=160,b=l(y=>{const w=Math.min(1,(y-m)/g),x=1-Math.pow(1-w,3);e.scrollTop=c+d*x,w<1?modelListScrollFrame=
requestAnimationFrame(b):modelListScrollFrame=0},"step");modelListScrollFrame=requestAnimationFrame(
b)}l(scrollSelectedModelIntoView,"scrollSelectedModelIntoView");function openModelModal(){!settingsModelPickerTarget&&
location.pathname!=="/model"&&history.pushState({modal:"model"},"","/model");const e=get("model-sear\
ch");e&&(e.value=""),updateModelTagUi(),syncModelSearchClear(),renderModelList("",{animate:!0}),showModal(
"model-modal"),requestAnimationFrame(()=>requestAnimationFrame(scrollSelectedModelIntoView)),e&&window.
innerWidth>768&&requestAnimationFrame(()=>e.focus({preventScroll:!0}))}l(openModelModal,"openModelMo\
dal"),window.closeModelModal=(e=!1)=>{var n,i;const t=settingsModelPickerTarget;if(settingsModelPickerTarget=
null,window._visionPickerActive=!1,hideModal("model-modal"),t){get("settings-modal").inert=!1,!e&&((n=
history.state)!=null&&n.settingsModelPicker)&&history.back(),(i=get(t+"-picker"))==null||i.focus({preventScroll:!0});
return}!e&&location.pathname==="/model"&&history.back()};function selectModel(e,t){if(settingsModelPickerTarget){
if(!settingsModelPickerAllows(e))return;const a=get(settingsModelPickerTarget);a.value=e,a.dispatchEvent(
new Event("change",{bubbles:!0})),syncSettingsModelPickerLabels(),window.closeModelModal();return}if(window.
_visionPickerActive){currentVisionModel=e,window._visionPickerActive=!1,window.closeModelModal(),_syncVisionModelDisplay();
return}if(isPromptCacheEnabled()){const a=getModelApiProvider(get("model-select")?get("model-select").
value:""),o=getModelApiProvider(e);if(a&&o&&a!==o){const r=PROVIDER_LABELS[a]||a,c=PROVIDER_LABELS[o]||
o;showToast(`PromptCache \u6709\u52B9\u4E2D\u306F\u4ED6API\uFF08${c}\uFF09\u306E\u30E2\u30C7\u30EB\u306B\u5909\u66F4\u3067\u304D\u307E\u305B\u3093\u3002\u73FE\u5728: ${r}`,
"warning",!0);return}}const n=get("model-select");n.value=e,get("model-selector-text").innerText=t,window.
closeModelModal();const i=new Event("change");n.dispatchEvent(i)}l(selectModel,"selectModel");function selectModelById(e){
let t=e;for(const n of MODELS){const i=n.items.find(a=>a.id===e);if(i){t=i.name;break}}selectModel(e,
t)}l(selectModelById,"selectModelById");function selectModelByUser(e,t){const n=!!window._visionPickerActive||
!!settingsModelPickerTarget;selectModel(e,t);const i=get("model-select");!n&&i&&i.value===e&&(modelChosenManually=
!0)}l(selectModelByUser,"selectModelByUser");function populateAiSafeFormFields(e){if(e)try{get("set-\
default-model")&&(get("set-default-model").value=e.default_model||get("set-default-model").value),get(
"set-default-vision-model")&&(get("set-default-vision-model").value=e.default_vision_model||"gemini-\
3-flash-preview"),syncSettingsModelPickerLabels(),get("set-default-search")&&(get("set-default-searc\
h").checked=!!e.default_enable_search),get("set-default-gemini-free-tier")&&(get("set-default-gemini\
-free-tier").checked=!!e.default_gemini_free_tier),get("set-default-gemini-flex")&&(get("set-default\
-gemini-flex").checked=!!e.default_gemini_flex),get("set-default-url-context")&&(get("set-default-ur\
l-context").checked=!!e.default_enable_url_context),get("set-default-maps")&&(get("set-default-maps").
checked=!!e.default_enable_maps),get("set-default-python")&&(get("set-default-python").checked=!!e.default_enable_python),
get("set-default-file-creation")&&(get("set-default-file-creation").checked=!!e.default_enable_file_creation),
get("set-default-thinking")&&(get("set-default-thinking").checked=!!e.default_enable_thinking),get("\
set-default-sys-prompt")&&(get("set-default-sys-prompt").checked=!!e.default_enable_system_prompt),get(
"set-default-mcp")&&(get("set-default-mcp").checked=e.default_enable_mcp!==!1),get("set-default-thin\
king-level")&&(get("set-default-thinking-level").value=e.default_thinking_level||"high"),get("set-de\
fault-thinking-budget")&&(get("set-default-thinking-budget").value=e.default_thinking_budget||4096),
get("set-default-reasoning-effort")&&(get("set-default-reasoning-effort").value=e.default_reasoning_effort||
"medium"),get("set-default-safety")&&(get("set-default-safety").value=e.default_safety_setting||"def\
ault"),get("sys-prompt-text")&&(get("sys-prompt-text").value=e.system_prompt||""),get("set-global-sy\
s-prompt-enabled")&&(get("set-global-sys-prompt-enabled").checked=e.system_prompt_enabled!==!1),get(
"set-apply-global-sys-prompt")&&(get("set-apply-global-sys-prompt").checked=e.apply_global_system_prompt!==
!1),get("set-apply-auto-sys-prompt-notices")&&(get("set-apply-auto-sys-prompt-notices").checked=e.apply_auto_system_prompt_notices!==
!1),get("set-mic-transcribe-mode")&&(get("set-mic-transcribe-mode").value=e.mic_transcribe_mode||"st\
t_api"),get("set-stt-model")&&(get("set-stt-model").value=e.stt_model||"gpt-4o-mini-transcribe"),get(
"set-llm-transcribe-prompt")&&(get("set-llm-transcribe-prompt").value=e.llm_transcribe_prompt||""),get(
"set-enter-to-send")&&(get("set-enter-to-send").checked=!!e.enter_to_send),typeof window.applyMathStepsSettings==
"function"&&window.applyMathStepsSettings(e),get("set-math-steps-enabled")&&(get("set-math-steps-ena\
bled").checked=e.math_steps_enabled===!0),get("set-default-math-steps")&&(get("set-default-math-step\
s").checked=e.default_math_steps===!0),(get("set-compact-prompt-mode")||get("set-minimal-prompt-mode")||
get("set-prompt-bar-mode-normal"))&&writePromptBarModeToForm(!!e.compact_prompt_mode,!!e.minimal_prompt_mode),
e.minimal_prompt_mode?setMinimalPromptMode(!0):(Object.prototype.hasOwnProperty.call(e,"compact_prom\
pt_mode")||Object.prototype.hasOwnProperty.call(e,"minimal_prompt_mode"))&&setCompactPromptMode(!!e.
compact_prompt_mode),get("set-use-sw-cache")&&(get("set-use-sw-cache").checked=!!e.use_sw_cache),get(
"set-liquid-glass")&&(get("set-liquid-glass").checked=!!e.liquid_glass_enabled),applyLiquidGlassMode(
!!e.liquid_glass_enabled),get("set-auto-search-links")&&(get("set-auto-search-links").checked=e.auto_search_on_links!==
!1),get("set-use-last-settings")&&(get("set-use-last-settings").checked=!!e.use_last_chat_settings),
get("set-branch-include-project")&&(get("set-branch-include-project").checked=!!e.branch_include_project),
get("set-voice-studio-ui")&&(get("set-voice-studio-ui").checked=e.voice_studio_ui!==!1),get("set-lat\
ency-metrics")&&(get("set-latency-metrics").checked=!!e.enable_latency_metrics),get("set-client-debu\
g-log")&&syncClientDebugLogToggle(!!e.enable_client_debug_log,"ai-settings"),Object.prototype.hasOwnProperty.
call(e,"show_header_feedback_button")&&(get("set-header-feedback-button")&&(get("set-header-feedback\
-button").checked=!!e.show_header_feedback_button),typeof syncHeaderFeedbackButtonVisibility=="funct\
ion"&&syncHeaderFeedbackButtonVisibility(!!e.show_header_feedback_button)),get("set-bot-detect")&&(get(
"set-bot-detect").checked=e.bot_detection_enabled!==!1),get("set-skip-2fa-google")&&(get("set-skip-2\
fa-google").checked=!!e.skip_2fa_on_google_login),get("set-default-2fa-method")&&(get("set-default-2\
fa-method").value=e.default_2fa_method||"totp")}catch{}}l(populateAiSafeFormFields,"populateAiSafeFo\
rmFields");function syncModelSearchClear(){const e=get("model-search"),t=get("model-search-clear");t&&
t.classList.toggle("hidden",!e||!e.value)}l(syncModelSearchClear,"syncModelSearchClear"),get("model-\
search")&&get("model-search").addEventListener("input",e=>{scheduleModelListRender(e.target.value),syncModelSearchClear()}),
get("model-search-clear")&&get("model-search-clear").addEventListener("click",()=>{const e=get("mode\
l-search");e&&(e.value="",syncModelSearchClear(),scheduleModelListRender(""),e.focus())}),get("model\
-tag-bar")&&(get("model-tag-bar").addEventListener("click",e=>{const t=e.target.closest(".model-tag-\
btn");if(!t)return;const n=t.innerText.trim().toLowerCase(),i=MODEL_TAGS.includes(n)?n:"all";if(i===
activeModelTag)return;activeModelTag=i,updateModelTagUi();const a=get("model-search");renderModelList(
a?a.value:""),animateModelCategoryChange()}),updateModelTagUi()),window.quickStart=e=>{const t=MODELS.
flatMap(n=>n.items).find(n=>n.id===e);selectModelByUser(e,t?t.name:e),get("welcome-screen").classList.
add("hidden")};const BROWSER_FAST_DISABLED_OPTIONS=[["enable-search","search-container"],["enable-ur\
l-context","url-context-container"],["enable-maps","maps-grounding-container"],["enable-sys-prompt",
"sys-prompt-option"],["enable-prompt-cache","prompt-cache-container"],["enable-mcp","mcp-container"],
["enable-skills","skills-container"],["enable-file-creation","file-creation-container"]];function applyBrowserFastModeRestrictions(){
if(!browserFastModeEnabled)return;browserFastPreviousOptions||(browserFastPreviousOptions={checks:Object.
fromEntries(BROWSER_FAST_DISABLED_OPTIONS.map(([n])=>[n,!!(get(n)&&get(n).checked)])),coding:!!codingModeEnabled}),
BROWSER_FAST_DISABLED_OPTIONS.forEach(([n,i])=>{const a=get(n),o=get(i);a&&(a.checked=!1,a.disabled=
!0),o&&o.classList.add("opacity-50","pointer-events-none")}),codingModeEnabled&&syncCodingModeUi(!1,
{persist:!1});const e=get("enable-coding-mode"),t=get("coding-mode-container");e&&(e.disabled=!0),t&&
t.classList.add("opacity-50","pointer-events-none"),typeof syncMcpAutoSysRows=="function"&&syncMcpAutoSysRows(),
refreshMinimalOptionsIfOpen()}l(applyBrowserFastModeRestrictions,"applyBrowserFastModeRestrictions");
function restoreBrowserFastModeOptions(){const e=browserFastPreviousOptions;if(!e)return;BROWSER_FAST_DISABLED_OPTIONS.
forEach(([i,a])=>{const o=get(i),r=get(a);o&&(o.disabled=!1,e&&e.checks&&Object.prototype.hasOwnProperty.
call(e.checks,i)&&(o.checked=!!e.checks[i])),r&&r.classList.remove("opacity-50","pointer-events-none")});
const t=get("enable-coding-mode"),n=get("coding-mode-container");t&&(t.disabled=!1),n&&n.classList.remove(
"opacity-50","pointer-events-none"),e&&e.coding&&syncCodingModeUi(!0,{persist:!1}),browserFastPreviousOptions=
null,typeof updatePromptCacheUi=="function"&&updatePromptCacheUi(),typeof syncMcpAutoSysRows=="funct\
ion"&&syncMcpAutoSysRows(),refreshMinimalOptionsIfOpen()}l(restoreBrowserFastModeOptions,"restoreBro\
wserFastModeOptions");function isBatchModelKey(e){const t=String(e||"").trim().toLowerCase();return t.
startsWith("gpt-")?!/(image|audio|tts|transcribe|realtime|search)/.test(t):t.startsWith("grok-")?!/(image|video|voice|audio|tts|realtime)/.
test(t):t.startsWith("glm-")?!/(image|audio|tts|transcribe|realtime|video|embedding|ocr)/.test(t):t.
startsWith("gemini-")?!/(embedding|video|veo|music|lyria|native-audio|tts|live|transcribe|agent|deep-research|robotics|computer-use)/.
test(t):!1}l(isBatchModelKey,"isBatchModelKey");function updateBatchUi(e){const t=get("batch-mode-co\
ntainer"),n=get("enable-batch-mode");if(!t||!n)return;const i=isBatchModelKey(e);t.classList.toggle(
"hidden",!i),n.disabled=!i||browserFastModeEnabled,i||(n.checked=!1),t.classList.toggle("ring-1",i&&
n.checked),t.classList.toggle("ring-violet-300",i&&n.checked),updateGeminiFlexUi(e)}l(updateBatchUi,
"updateBatchUi");const GEMINI_FLEX_MODELS=new Set(["gemini-4-carbon","gemini-4-argon","gemini-4-hydr\
ogen","gemini-4-neon","gemini-3.8-flash","gemini-3.8-flash-cyber","gemini-3.6-flash","gemini-3.5-fla\
sh-lite","gemini-3.1-flash-lite","gemini-3.1-pro-preview","gemini-3-flash-preview","gemini-2.5-pro",
"gemini-2.5-flash","gemini-2.5-flash-lite","gemini-3-pro-image","gemini-2.5-flash-image"]);
