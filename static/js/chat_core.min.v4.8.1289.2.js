function getModelCapabilitySearchTerms(e){const t=String(e.id||"").toLowerCase(),n=[],i=t.includes("\
deepseek"),a=t.includes("tts"),o=t.startsWith("mistral-ocr"),r=a||o||t.startsWith("ideogram-")||t.includes(
"transcribe")||t.includes("realtime")||t.includes("voice-agent")||t.includes("native-audio")||t.includes(
"live")||t.includes("image")||t.includes("video")||t.includes("gemini")&&t.includes("nano")||t.startsWith(
"veo-")||t.includes("omni-flash")||t.startsWith("lyria-")||t.includes("embedding"),c=!r&&(t.includes(
"gpt")||t.includes("gemini")||t.includes("grok")||i||t.startsWith("glm-")||t.startsWith("deep-resear\
ch-")||t.startsWith("antigravity-")),d=l((...m)=>m.forEach(b=>n.push(b,b.replace(/-/g," "))),"add");
if((t==="gemini-nano-banana-3"||t==="gemini-nano-banana-2.1"||t.includes("gemini-3.1-flash-image")||
t.includes("gemini-3-pro-image")||t.includes("gemini-2.5-flash-image"))&&d("image generation","image\
 editing"),t==="gemini-nano-banana-3"?d("thinking","\u601D\u8003","minimal","medium","high","thinkin\
g level","video input","8k","alpha","transparent","\u900F\u904E","\u900F\u660E","layer decomposition",
"\u30EC\u30A4\u30E4\u30FC\u5206\u89E3","segmentation","\u30BB\u30B0\u30E1\u30F3\u30C6\u30FC\u30B7\u30E7\u30F3",
"object cutout","\u7269\u4F53\u5207\u308A\u629C\u304D","instance segmentation","\u30A4\u30F3\u30B9\u30BF\u30F3\u30B9\u5206\u5272",
"upscale","\u30A2\u30C3\u30D7\u30B9\u30B1\u30FC\u30EB","svg","layered svg","mask","\u30DE\u30B9\u30AF\u7DE8\u96C6",
"custom size","custom wxh","\u30AB\u30B9\u30BF\u30E0\u30B5\u30A4\u30BA","image search","\u753B\u50CF\u691C\u7D22",
"depth map","\u6DF1\u5EA6\u30DE\u30C3\u30D7","normal map","\u6CD5\u7DDA\u30DE\u30C3\u30D7","dense vi\
sual perception","\u77E5\u899A"):t==="gemini-nano-banana-2.1"?d("thinking","\u601D\u8003","minimal",
"medium","high","thinking level","video input"):t==="gemini-3.1-flash-lite-image"||t==="gemini-3.1-f\
lash-image"?d("thinking","\u601D\u8003","minimal","high","thinking level"):t.includes("gemini")&&!r&&
(d("thinking","\u601D\u8003","thinking level"),t==="gemini-4-helium"?d("minimal","low","medium","hig\
h","xhigh"):t==="gemini-4-hydrogen"||t==="gemini-4-neon"?d("low","medium","high","xhigh"):t==="gemin\
i-4-carbon"||t==="gemini-4-argon"||t==="gemini-3.8-flash"||t==="gemini-3.7-flash"?d("low","medium","\
high"):t==="gemini-3.6-flash"?d("medium","high"):t==="gemini-3.5-flash-lite"?d("minimal","medium","h\
igh"):t.includes("flash")?d("minimal","low","medium","high"):d("low","high")),i&&(d("thinking","\u601D\u8003",
"reasoning","\u63A8\u8AD6","reasoning effort","high"),t!=="deepseek-v4-pro"&&d("low"),t.includes("v4\
-flash")&&d("none","max")),c&&(t.includes("gpt-5")||t.includes("o1")||t.includes("o3")||t.includes("\
grok-4.3")||t.includes("grok-4.5")||t.includes("grok-4.6")||t.includes("grok-4.20-0309-reasoning")||
t.includes("grok-build")||t.includes("multi-agent")||t.includes("gpt")&&!a)){d("reasoning","\u63A8\u8AD6",
"reasoning effort","low","high");const m=t==="gpt-5.6"||t.startsWith("gpt-5.6-"),b=t.startsWith("gpt\
-6"),g=t.includes("grok-4.6"),y=t.includes("grok-4.3")||t.includes("grok-4.5")||g||t.includes("grok-\
4.20-0309-reasoning")||t.includes("grok-build")||t.includes("multi-agent")||t.includes("gpt-5")||b||
t.includes("o1")||t.includes("o3"),x=t.includes("grok-4.3")||t.includes("grok-build")||t.includes("g\
pt-5")||t==="gpt-6-sol"||t==="gpt-6-luna"||t==="gpt-6.1-terra"||i;y&&d("medium"),x&&d("none"),(m||b||
i)&&d("max"),(g||t.includes("multi-agent")||m||b)&&d("xhigh")}return t.includes("claude")&&d("thinki\
ng","\u601D\u8003","thinking budget","budget"),t==="waifu2x"&&d("waifu2x","upscale","super resolutio\
n","denoise","\u9AD8\u753B\u8CEA\u5316","\u8D85\u89E3\u50CF","\u62E1\u5927","\u30CE\u30A4\u30BA\u9664\u53BB",
"local","\u30ED\u30FC\u30AB\u30EB","swin_unet","cunet","webgpu","onnx"),t==="realesrgan"&&d("realesr\
gan","real-esrgan","esrgan","upscale","super resolution","denoise","\u9AD8\u753B\u8CEA\u5316","\u8D85\u89E3\u50CF",
"\u62E1\u5927","\u5199\u771F","\u30A2\u30CB\u30E1","local","\u30ED\u30FC\u30AB\u30EB","x4plus","x2pl\
us","anime_6b","general-x4v3","animevideov3","webgpu","onnx"),e.agenticView&&d("agentic view"),[...new Set(
n)]}l(getModelCapabilitySearchTerms,"getModelCapabilitySearchTerms");let settingsModelPickerTarget=null;
const settingsModelPickerTargets=["set-default-model","set-default-vision-model"];function syncSettingsModelPickerLabels(){
settingsModelPickerTargets.forEach(e=>{var i;const t=get(e),n=get(e+"-label");t&&n&&(n.textContent=((i=
t.selectedOptions[0])==null?void 0:i.textContent)||t.value||"\u30E2\u30C7\u30EB\u3092\u9078\u629E")})}
l(syncSettingsModelPickerLabels,"syncSettingsModelPickerLabels");function modelPickerSelectedId(){var e;
return((e=get(settingsModelPickerTarget||"model-select"))==null?void 0:e.value)||""}l(modelPickerSelectedId,
"modelPickerSelectedId");function settingsModelPickerAllows(e){var t;return settingsModelPickerTarget?
Array.from(((t=get(settingsModelPickerTarget))==null?void 0:t.options)||[]).some(n=>n.value===e):!0}
l(settingsModelPickerAllows,"settingsModelPickerAllows");function openSettingsModelPicker(e,t=!1){const n=get(
"settings-modal");if(!settingsModalLoaded||!settingsModelPickerTargets.includes(e)||!(n!=null&&n.classList.
contains("modal-open")||n!=null&&n.classList.contains("modal-prep")))return;const i=get(e);!i||i.disabled||
!i.options.length||(settingsModelPickerTarget=e,window._visionPickerActive=!1,t||history.pushState({
...history.state,settingsModelPicker:e},"","/settings"),get("settings-modal").inert=!0,activeModelTag=
"all",openModelModal())}l(openSettingsModelPicker,"openSettingsModelPicker"),window.openSettingsModelPicker=
openSettingsModelPicker;const modelListGroups=[];let modelListBanner=null,modelListEmpty=null,modelListBuilt=!1,
modelListAnimated=!1,modelListRenderFrame=0;function isLlmModelForDisplay(e){const t=String(e&&e.id||
"").toLowerCase();return!/(ocr|tts|transcri|realtime|voice-agent|native-audio|\blive\b|image|video|embedding|lyria|veo|omni-|ideogram|deep-research|antigravity|computer-use|robotics)/.
test(t)}l(isLlmModelForDisplay,"isLlmModelForDisplay");function formatCacheUsdPerMillion(e){const t=Number(
e);if(!Number.isFinite(t)||t<0)return"";if(t===0)return"$0";const n=Math.round(t*1e6)/1e6;return n>=
1?"$"+(Number.isInteger(n)?n.toFixed(2):String(n).replace(/(\.\d{2,}?)0+$/,"$1").replace(/^(\d+\.\d)$/,
"$10")):"$"+n.toFixed(4).replace(/0+$/,"").replace(/\.$/,"")}l(formatCacheUsdPerMillion,"formatCache\
UsdPerMillion");function formatModelCachePricingLine(e,t=typeof costPricing!="undefined"?costPricing:
null,n=null){var y,x,k;if(!t||!t.models)return"";const i=n||new Date().toISOString().slice(0,10),a=String(
(e==null?void 0:e.apiId)||(e==null?void 0:e.id)||"").trim(),o=String((e==null?void 0:e.id)||"").trim(),
r=typeof costRate=="function"?costRate(t,a,i)||costRate(t,o,i):null;if(!r)return"Cache: \u2014";const c=((y=
t.aliases)==null?void 0:y[a])||a,d=t.models[c]||t.models[((x=t.aliases)==null?void 0:x[o])||o]||r,u=[],
m=(k=r.text_input)!=null?k:r.input;if(r.cached_input!=null){let _=`Read ${formatCacheUsdPerMillion(r.
cached_input)}/1M`;r.long_cached_input!=null&&r.threshold!=null?_+=` (>${Math.round(r.threshold/1e3)}\
k ${formatCacheUsdPerMillion(r.long_cached_input)})`:r.max_cached_input!=null&&r.max_cached_input>r.
cached_input&&(_+=` (Peak ${formatCacheUsdPerMillion(r.max_cached_input)})`),u.push(_)}const b=r.cache_write_multipliers,
g=["5m","30m","1h","12h"];if(b&&typeof b=="object"&&m!=null){const _=g.filter(C=>b[C]!=null).map(C=>`${C}\
 ${formatCacheUsdPerMillion(m*b[C])}`);_.length&&u.push(`Write ${_.join(" / ")}/1M`)}else{const _=(d.
changes||[]).find(C=>C&&C.from>i&&C.cache_write_multipliers);if(_&&m!=null){const C=g.filter(M=>_.cache_write_multipliers[M]!=
null).map(M=>`${M} ${formatCacheUsdPerMillion(m*_.cache_write_multipliers[M])}`);C.length&&u.push(`W\
rite \u7121\u6599 (${_.from}\u301C ${C.join(" / ")}/1M)`)}else r.cached_input!=null&&u.push("Write \u7121\
\u6599")}return r.cache_storage_per_hour!=null&&u.push(`Storage ${formatCacheUsdPerMillion(r.cache_storage_per_hour)}\
/1M\xB7h`),u.length?`Cache: ${u.join(" \xB7 ")}`:"Cache: \u2014"}l(formatModelCachePricingLine,"form\
atModelCachePricingLine");function refreshModelModalCachePricing(){typeof document=="undefined"||typeof document.
querySelectorAll!="function"||document.querySelectorAll("[data-cache-price-model]").forEach(e=>{var a;
const t=e.dataset.cachePriceModel||"",n=e.dataset.cachePriceApiId||t,i=formatModelCachePricingLine({
id:t,apiId:n});i&&(e.textContent=i,(a=e.closest(".model-cache-price-row"))==null||a.classList.remove(
"hidden"))})}l(refreshModelModalCachePricing,"refreshModelModalCachePricing");function buildModelList(){
const e=get("model-list-container");if(!e||modelListBuilt)return;e.innerHTML="",modelListBanner=document.
createElement("div"),modelListBanner.className="model-banner hidden",e.appendChild(modelListBanner);
const t=new Map;MODELS.forEach(n=>{n.items.filter(i=>!i.deprecated).forEach(i=>{const a=getModelApiProvider(
i.id)||"other";t.has(a)||t.set(a,[]),t.get(a).push({model:i,category:n.category})})}),t.forEach((n,i)=>{
const a=document.createElement("section");a.className="model-list-group";const o=PROVIDER_LABELS[i]||
i;a.innerHTML=`
                    <div class="model-group-header">
                        <i class="fas fa-brain text-green-400"></i>
                        <div>
                            <h3 class="model-group-title">${o}</h3>
                            <p class="model-group-desc">LLM models first</p>
                        </div>
                    </div>
                    <div class="model-group-grid"></div>
                `;const r=a.querySelector(".model-group-grid"),c=n.map(d=>({...d,provider:i})).sort(
(d,u)=>Number(isLlmModelForDisplay(u.model))-Number(isLlmModelForDisplay(d.model))).map(({model:d,category:u,
provider:m})=>{const b=document.createElement("button"),g=String(d.apiId||d.id||"").trim(),y=d.agenticView?
'<span class="inline-flex items-center gap-1 rounded-full border border-teal-500/40 bg-teal-900/20 p\
x-2 py-0.5 text-[9px] font-semibold text-teal-200 whitespace-nowrap" title="Agentic View\u5BFE\u5FDC\uFF1A\u753B\u50CF\u3092\u30AF\u30ED\u30C3\u30D7\u3057\u3066\
\u518D\u89B3\u5BDF\u3057\u306A\u304C\u3089\u63A8\u8AD6\u3092\u7D99\u7D9A\u3067\u304D\u307E\u3059"><i class="fas fa-eye" aria-hidden="true"></i>Agentic View</span>':
"",x=g?`<div class="text-[10px] text-cyan-300/90 mt-1.5 font-mono break-all"><span class="font-sans \
text-gray-500 mr-1">API model:</span>${escapeHtml(g)}</div>`:"",k=d.price?`<div class="text-[10px] t\
ext-amber-400/90 mt-1.5 font-mono flex items-start gap-1"><i class="fas fa-tag text-[9px] mt-0.5 opa\
city-70 shrink-0"></i><span>${d.price}</span></div>`:"",_=formatModelCachePricingLine(d),C=`<div cla\
ss="model-cache-price-row text-[10px] text-teal-300/90 mt-0.5 font-mono flex items-start gap-1${_?"":
" hidden"}"><i class="fas fa-database text-[9px] mt-0.5 opacity-70 shrink-0"></i><span data-cache-pr\
ice-model="${escapeHtml(d.id)}" data-cache-price-api-id="${escapeHtml(g)}">${escapeHtml(_)}</span></\
div>`;return b.type="button",b.className="model-card",b.dataset.selected="0",b.onclick=()=>selectModelByUser(
d.id,d.name),b.innerHTML=`
                            <div class="flex justify-between items-start gap-2 w-full mb-1">
                                <div class="flex flex-wrap items-center gap-2 min-w-0">
                                    <span class="model-name font-bold text-sm">${d.name}</span>
                                    ${y}
                                </div>
                                <i class="model-selected-icon fas fa-check-circle hidden shrink-0 mt\
-0.5"></i>
                            </div>
                            <span class="model-desc text-[10px]">${d.desc}</span>
                            ${x}
                            ${k}
                            ${C}
                        `,r.appendChild(b),{model:d,button:b,searchText:`${d.name} ${d.id} ${g} ${d.
agenticView?"agentic view":""} ${u} ${getModelTags(d,{category:u}).join(" ")} ${getModelCapabilitySearchTerms(
d).join(" ")}`.toLowerCase(),provider:m,tags:new Set(getModelTags(d,{category:u}))}});modelListGroups.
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
\u53EF\uFF09`),modelListGroups.forEach(d=>{let u=0;d.entries.forEach(m=>{const b=settingsModelPickerAllows(
m.model.id)&&m.searchText.includes(i)&&(!a||m.provider===a)&&(activeModelTag==="all"||m.tags.has(activeModelTag));
m.button.classList.toggle("hidden",!b),updateModelButtonSelection(m,r),b&&(u+=1)}),d.element.classList.
toggle("hidden",u===0),c+=u}),modelListEmpty.classList.toggle("hidden",c!==0),c===0&&(modelListEmpty.
textContent=a?`No ${o} models found.`:"No models found."),t.animate&&!modelListAnimated&&(modelListAnimated=
!0,n.classList.add("model-list-animate"))}l(renderModelList,"renderModelList");function scheduleModelListRender(e){
modelListRenderFrame&&cancelAnimationFrame(modelListRenderFrame),modelListRenderFrame=requestAnimationFrame(
()=>{modelListRenderFrame=0,renderModelList(e)})}l(scheduleModelListRender,"scheduleModelListRender");
function animateModelCategoryChange(){const e=get("model-list-container");e&&(e.classList.remove("mo\
del-category-enter"),e.offsetWidth,e.classList.add("model-category-enter"))}l(animateModelCategoryChange,
"animateModelCategoryChange");let modelListScrollFrame=0;function scrollSelectedModelIntoView(){const e=get(
"model-list-container"),t=modelPickerSelectedId(),n=modelListGroups.flatMap(g=>g.entries).find(g=>g.
model.id===t);if(!e||!n||n.button.classList.contains("hidden"))return;const i=e.getBoundingClientRect(),
a=n.button.getBoundingClientRect(),o=12;let r=e.scrollTop;if(a.top<i.top+o?r+=a.top-i.top-o:a.bottom>
i.bottom-o&&(r+=a.bottom-i.bottom+o),r=Math.max(0,Math.min(r,e.scrollHeight-e.clientHeight)),Math.abs(
r-e.scrollTop)<1)return;if(modelListScrollFrame&&cancelAnimationFrame(modelListScrollFrame),window.matchMedia(
"(prefers-reduced-motion: reduce)").matches){e.scrollTop=r;return}const c=e.scrollTop,d=r-c,u=performance.
now(),m=160,b=l(g=>{const y=Math.min(1,(g-u)/m),x=1-Math.pow(1-y,3);e.scrollTop=c+d*x,y<1?modelListScrollFrame=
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
"function"&&window.applyMathStepsSettings(e),typeof window.applyPromptCacheSettings=="function"&&window.
applyPromptCacheSettings(e),get("set-math-steps-enabled")&&(get("set-math-steps-enabled").checked=e.
math_steps_enabled===!0),get("set-default-math-steps")&&(get("set-default-math-steps").checked=e.default_math_steps===
!0),(get("set-compact-prompt-mode")||get("set-minimal-prompt-mode")||get("set-prompt-bar-mode-normal"))&&
writePromptBarModeToForm(!!e.compact_prompt_mode,!!e.minimal_prompt_mode),e.minimal_prompt_mode?setMinimalPromptMode(
!0):(Object.prototype.hasOwnProperty.call(e,"compact_prompt_mode")||Object.prototype.hasOwnProperty.
call(e,"minimal_prompt_mode"))&&setCompactPromptMode(!!e.compact_prompt_mode),get("set-use-sw-cache")&&
(get("set-use-sw-cache").checked=!!e.use_sw_cache),get("set-liquid-glass")&&(get("set-liquid-glass").
checked=!!e.liquid_glass_enabled),applyLiquidGlassMode(!!e.liquid_glass_enabled),get("set-auto-searc\
h-links")&&(get("set-auto-search-links").checked=e.auto_search_on_links!==!1),get("set-use-last-sett\
ings")&&(get("set-use-last-settings").checked=!!e.use_last_chat_settings),get("set-branch-include-pr\
oject")&&(get("set-branch-include-project").checked=!!e.branch_include_project),get("set-voice-studi\
o-ui")&&(get("set-voice-studio-ui").checked=e.voice_studio_ui!==!1),get("set-latency-metrics")&&(get(
"set-latency-metrics").checked=!!e.enable_latency_metrics),get("set-client-debug-log")&&syncClientDebugLogToggle(
!!e.enable_client_debug_log,"ai-settings"),Object.prototype.hasOwnProperty.call(e,"show_header_feedb\
ack_button")&&(get("set-header-feedback-button")&&(get("set-header-feedback-button").checked=!!e.show_header_feedback_button),
typeof syncHeaderFeedbackButtonVisibility=="function"&&syncHeaderFeedbackButtonVisibility(!!e.show_header_feedback_button)),
get("set-bot-detect")&&(get("set-bot-detect").checked=e.bot_detection_enabled!==!1),get("set-skip-2f\
a-google")&&(get("set-skip-2fa-google").checked=!!e.skip_2fa_on_google_login),get("set-default-2fa-m\
ethod")&&(get("set-default-2fa-method").value=e.default_2fa_method||"totp")}catch{}}l(populateAiSafeFormFields,
"populateAiSafeFormFields");function syncModelSearchClear(){const e=get("model-search"),t=get("model\
-search-clear");t&&t.classList.toggle("hidden",!e||!e.value)}l(syncModelSearchClear,"syncModelSearch\
Clear"),get("model-search")&&get("model-search").addEventListener("input",e=>{scheduleModelListRender(
e.target.value),syncModelSearchClear()}),get("model-search-clear")&&get("model-search-clear").addEventListener(
"click",()=>{const e=get("model-search");e&&(e.value="",syncModelSearchClear(),scheduleModelListRender(
""),e.focus())}),get("model-tag-bar")&&(get("model-tag-bar").addEventListener("click",e=>{const t=e.
target.closest(".model-tag-btn");if(!t)return;const n=t.innerText.trim().toLowerCase(),i=MODEL_TAGS.
includes(n)?n:"all";if(i===activeModelTag)return;activeModelTag=i,updateModelTagUi();const a=get("mo\
del-search");renderModelList(a?a.value:""),animateModelCategoryChange()}),updateModelTagUi()),window.
quickStart=e=>{const t=MODELS.flatMap(n=>n.items).find(n=>n.id===e);selectModelByUser(e,t?t.name:e),
get("welcome-screen").classList.add("hidden")};const BROWSER_FAST_DISABLED_OPTIONS=[["enable-search",
"search-container"],["enable-url-context","url-context-container"],["enable-maps","maps-grounding-co\
ntainer"],["enable-sys-prompt","sys-prompt-option"],["enable-prompt-cache","prompt-cache-container"],
["enable-mcp","mcp-container"],["enable-skills","skills-container"],["enable-file-creation","file-cr\
eation-container"]];function applyBrowserFastModeRestrictions(){if(!browserFastModeEnabled)return;browserFastPreviousOptions||
(browserFastPreviousOptions={checks:Object.fromEntries(BROWSER_FAST_DISABLED_OPTIONS.map(([n])=>[n,!!(get(
n)&&get(n).checked)])),coding:!!codingModeEnabled}),BROWSER_FAST_DISABLED_OPTIONS.forEach(([n,i])=>{
const a=get(n),o=get(i);a&&(a.checked=!1,a.disabled=!0),o&&o.classList.add("opacity-50","pointer-eve\
nts-none")}),codingModeEnabled&&syncCodingModeUi(!1,{persist:!1});const e=get("enable-coding-mode"),
t=get("coding-mode-container");e&&(e.disabled=!0),t&&t.classList.add("opacity-50","pointer-events-no\
ne"),typeof syncMcpAutoSysRows=="function"&&syncMcpAutoSysRows(),refreshMinimalOptionsIfOpen()}l(applyBrowserFastModeRestrictions,
"applyBrowserFastModeRestrictions");function restoreBrowserFastModeOptions(){const e=browserFastPreviousOptions;
if(!e)return;BROWSER_FAST_DISABLED_OPTIONS.forEach(([i,a])=>{const o=get(i),r=get(a);o&&(o.disabled=
!1,e&&e.checks&&Object.prototype.hasOwnProperty.call(e.checks,i)&&(o.checked=!!e.checks[i])),r&&r.classList.
remove("opacity-50","pointer-events-none")});const t=get("enable-coding-mode"),n=get("coding-mode-co\
ntainer");t&&(t.disabled=!1),n&&n.classList.remove("opacity-50","pointer-events-none"),e&&e.coding&&
syncCodingModeUi(!0,{persist:!1}),browserFastPreviousOptions=null,typeof updatePromptCacheUi=="funct\
ion"&&updatePromptCacheUi(),typeof syncMcpAutoSysRows=="function"&&syncMcpAutoSysRows(),refreshMinimalOptionsIfOpen()}
l(restoreBrowserFastModeOptions,"restoreBrowserFastModeOptions");function isBatchModelKey(e){const t=String(
e||"").trim().toLowerCase();return t.startsWith("gpt-")?!/(image|audio|tts|transcribe|realtime|search)/.
test(t):t.startsWith("grok-")?!/(image|video|voice|audio|tts|realtime)/.test(t):t.startsWith("glm-")?
!/(image|audio|tts|transcribe|realtime|video|embedding|ocr)/.test(t):t.startsWith("gemini-")?!/(embedding|video|veo|music|lyria|native-audio|tts|live|transcribe|agent|deep-research|robotics|computer-use)/.
test(t):!1}l(isBatchModelKey,"isBatchModelKey");function updateBatchUi(e){const t=get("batch-mode-co\
ntainer"),n=get("enable-batch-mode");if(!t||!n)return;const i=isBatchModelKey(e);t.classList.toggle(
"hidden",!i),n.disabled=!i||browserFastModeEnabled,i||(n.checked=!1),t.classList.toggle("ring-1",i&&
n.checked),t.classList.toggle("ring-violet-300",i&&n.checked),updateGeminiFlexUi(e)}l(updateBatchUi,
"updateBatchUi");const GEMINI_FLEX_MODELS=new Set(["gemini-4-carbon","gemini-4-argon","gemini-4-hydr\
ogen","gemini-4-helium","gemini-4-neon","gemini-3.8-flash","gemini-3.8-flash-cyber","gemini-3.6-flas\
h","gemini-3.5-flash-lite","gemini-3.1-flash-lite","gemini-3.1-pro-preview","gemini-3-flash-preview",
"gemini-2.5-pro","gemini-2.5-flash","gemini-2.5-flash-lite","gemini-3-pro-image","gemini-2.5-flash-i\
mage"]);function isGeminiFlexModel(e){return GEMINI_FLEX_MODELS.has(String(e||"").trim().toLowerCase())}
l(isGeminiFlexModel,"isGeminiFlexModel");function updateGeminiFlexUi(e){const t=get("gemini-flex-con\
tainer"),n=get("enable-gemini-flex");if(!t||!n)return;const i=isGeminiFlexModel(e),a=get("enable-bat\
ch-mode"),o=get("enable-gemini-free-tier"),r=browserFastModeEnabled||!!(a&&a.checked)||!!(o&&o.checked);
t.classList.toggle("hidden",!i),n.disabled=!i||r,(!i||r)&&(n.checked=!1),t.classList.toggle("ring-1",
i&&n.checked),t.classList.toggle("ring-lime-300",i&&n.checked)}l(updateGeminiFlexUi,"updateGeminiFle\
xUi");function setBrowserFastModeEnabled(e,t={}){browserFastModeEnabled=!!e;const n=get("enable-brow\
ser-fast-mode");n&&(n.checked=browserFastModeEnabled);const i=get("browser-fast-mode-container");i&&
(i.classList.toggle("ring-1",browserFastModeEnabled),i.classList.toggle("ring-amber-300",browserFastModeEnabled)),
!browserFastModeEnabled&&t.clearKey!==!1&&(browserFastApiKey="",browserFastApiKeyModel="",browserFastBootstrap=
null),browserFastModeEnabled?applyBrowserFastModeRestrictions():t.restoreOptions!==!1&&restoreBrowserFastModeOptions(),
updateBatchUi(get("model-select")?get("model-select").value:"")}l(setBrowserFastModeEnabled,"setBrow\
serFastModeEnabled");function openBrowserFastModeModal(e=!0){const t=get("browser-fast-mode-warning"),
n=get("browser-fast-mode-ignore-row");t&&t.classList.toggle("hidden",!e),n&&n.classList.toggle("hidd\
en",!e);const i=get("browser-fast-mode-key-description"),a=String(get("model-select")?get("model-sel\
ect").value:"Gemini");i&&(i.textContent=`${a} \u306E\u30E2\u30C7\u30EB\u5225\u30AD\u30FC \u2192 \u5171\u901AGemini\u30AD\u30FC\u306E\u9806\u306B\u3001\u30B5\u30FC\u30D0\u30FC\u304B\u3089\u81EA\u52D5\u53D6\u5F97\u3057\u307E\u3059\u3002`),
showModal("browser-fast-mode-modal")}l(openBrowserFastModeModal,"openBrowserFastModeModal");function browserFastBootstrapMatches(e,t,n,i){
if(!e||e.model!==t||String(e.thread_id||"")!==String(n||""))return!1;const a=typeof geminiFreeTierChecked==
"function"&&geminiFreeTierChecked();if(!!e.gemini_free_tier!==a)return!1;const o=typeof window.collectMathStepsSendOption==
"function"?window.collectMathStepsSendOption():!1;return!!e.math_steps!==o?!1:String(e.parent_id||"")===
String(i||"")}l(browserFastBootstrapMatches,"browserFastBootstrapMatches");async function fetchBrowserFastBootstrap(e=!1){
const t=String(get("model-select")?get("model-select").value:"").trim(),n=currentThreadId||null,i=n&&
currentParentId||null;if(!e&&browserFastBootstrapMatches(browserFastBootstrap,t,n,i)&&browserFastApiKey)
return browserFastBootstrap;const a=await apiFetch("/api/browser_fast_mode/bootstrap",{method:"POST",
headers:{"Content-Type":"application/json"},body:JSON.stringify({model:t,thread_id:n,parent_id:i,project_id:!n&&
typeof window.getActiveProjectId=="function"?window.getActiveProjectId():null,gemini_free_tier:typeof geminiFreeTierChecked==
"function"&&geminiFreeTierChecked(),math_steps:typeof window.collectMathStepsSendOption=="function"?
window.collectMathStepsSendOption():!1})}),o=await a.json().catch(()=>({}));if(!a.ok||!o.api_key)throw new Error(
o.error||"\u30B5\u30FC\u30D0\u30FC\u4FDD\u5B58\u6E08\u307F\u306EGemini API\u30AD\u30FC\u3092\u53D6\u5F97\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F");
return browserFastApiKey=String(o.api_key),browserFastApiKeyModel=t,browserFastBootstrap=Object.assign(
{},o,{gemini_free_tier:typeof geminiFreeTierChecked=="function"&&geminiFreeTierChecked()}),o}l(fetchBrowserFastBootstrap,
"fetchBrowserFastBootstrap");async function requestBrowserFastModeEnable(){const e=String(get("model\
-select")?get("model-select").value:"").toLowerCase();if(!e.startsWith("gemini-")||/(image|native-audio|tts|live)/.
test(e)){showToast("\u9AD8\u901F\u30E2\u30FC\u30C9\u306FGemini\u30C6\u30AD\u30B9\u30C8\u30E2\u30C7\u30EB\u5C02\u7528\u3067\u3059",
"warning",!0),setBrowserFastModeEnabled(!1);return}if(currentImageUrls.length||uploadProgressState.active>
0||browserFastLocalFiles.size){showToast("\u9AD8\u901F\u30E2\u30FC\u30C9\u3078\u5207\u308A\u66FF\u3048\u308B\u524D\u306B\u6DFB\u4ED8\u30D5\u30A1\u30A4\u30EB\u3092\u30AF\u30EA\u30A2\u3057\u3066\u304F\u3060\u3055\u3044",
"warning",!0),setBrowserFastModeEnabled(!1);return}const t=(()=>{try{return localStorage.getItem(BROWSER_FAST_IGNORE_WARNING_STORAGE)===
"1"}catch{return!1}})();if(t){try{await fetchBrowserFastBootstrap(!0),setBrowserFastModeEnabled(!0,{
clearKey:!1}),showToast("\u9AD8\u901F\u30E2\u30FC\u30C9\u3092\u6709\u52B9\u306B\u3057\u307E\u3057\u305F",
"warning",!1)}catch(n){setBrowserFastModeEnabled(!1),showToast(n.message||"\u9AD8\u901F\u30E2\u30FC\u30C9\u3092\u6709\u52B9\u5316\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F",
"error",!0)}return}openBrowserFastModeModal(!t)}l(requestBrowserFastModeEnable,"requestBrowserFastMo\
deEnable"),document.addEventListener("DOMContentLoaded",()=>{get("menu-btn")&&(get("menu-btn").onclick=
()=>{get("sidebar").classList.toggle("open"),get("overlay").classList.toggle("active")}),get("overla\
y")&&(get("overlay").onclick=()=>{get("sidebar").classList.remove("open"),get("overlay").classList.remove(
"active")})}),document.addEventListener("DOMContentLoaded",()=>{var qi,Ui;initThemeFromServer(),applyLiquidGlassMode(
INITIAL_LIQUID_GLASS_ENABLED),updateCurrentChatHeaderUi();try{sessionStorage.removeItem("browser_fas\
t_mode_gemini_key")}catch{}const e=get("enable-browser-fast-mode");e&&(e.checked=!1,e.onchange=()=>{
if(e.checked){const f=get("enable-batch-mode");f&&f.checked&&(f.checked=!1),requestBrowserFastModeEnable()}else
setBrowserFastModeEnabled(!1)});const t=get("enable-gemini-free-tier");t&&t.addEventListener("change",
()=>{if(browserFastApiKey="",browserFastApiKeyModel="",browserFastBootstrap=null,t.checked){const f=get(
"enable-gemini-flex");f&&f.checked&&(f.checked=!1)}typeof updateGeminiFlexUi=="function"&&updateGeminiFlexUi(
get("model-select")?get("model-select").value:""),typeof updatePromptCacheUi=="function"&&updatePromptCacheUi(),
typeof schedulePromptTokenEstimate=="function"&&schedulePromptTokenEstimate(!0)});const n=get("enabl\
e-gemini-flex");n&&n.addEventListener("change",()=>{const f=get("gemini-flex-container");if(f&&(f.classList.
toggle("ring-1",n.checked),f.classList.toggle("ring-lime-300",n.checked)),n.checked){const h=get("en\
able-gemini-free-tier");h&&h.checked&&(h.checked=!1,showToast("Flex\u306F\u6709\u6599\u67A0\u306E\u307F\u306E\u305F\u3081\u3001\u7121\u6599\u67A0\u3092\u89E3\u9664\u3057\u307E\u3057\u305F",
"info",!1));const w=get("enable-batch-mode");w&&w.checked&&(w.checked=!1),typeof updateBatchUi=="fun\
ction"&&updateBatchUi(get("model-select")?get("model-select").value:"")}});const i=get("enable-batch\
-mode");i&&(i.onchange=()=>{if(i.checked){browserFastModeEnabled&&setBrowserFastModeEnabled(!1);const f=get(
"enable-coding-mode");f&&f.checked&&(f.checked=!1,typeof syncCodingModeUi=="function"&&syncCodingModeUi(
!1),showToast("Batch API\u3067\u306FCoding Mode\u3092\u5229\u7528\u3067\u304D\u306A\u3044\u305F\u3081\u89E3\u9664\u3057\u307E\u3057\u305F",
"warning",!0))}updateBatchUi(get("model-select")?get("model-select").value:"")});const a=get("model-\
select");a&&a.addEventListener("change",()=>{setTimeout(()=>{if(!browserFastModeEnabled)return;const f=String(
a.value||"").toLowerCase();browserFastApiKey="",browserFastApiKeyModel="",browserFastBootstrap=null,
!f.startsWith("gemini-")||/(image|native-audio|tts|live|flash-cyber)/.test(f)?(setBrowserFastModeEnabled(
!1),a.dispatchEvent(new Event("change")),showToast("\u5BFE\u8C61\u5916\u30E2\u30C7\u30EB\u3092\u9078\u629E\u3057\u305F\u305F\u3081\u9AD8\u901F\u30E2\u30FC\u30C9\u3092\u89E3\u9664\u3057\u307E\u3057\u305F",
"warning",!0)):applyBrowserFastModeRestrictions()},0)});const o=get("browser-fast-mode-enable-btn");
o&&(o.onclick=async()=>{const f=o.innerHTML;o.disabled=!0,o.innerHTML='<i class="fas fa-spinner fa-s\
pin mr-1"></i>\u4FDD\u5B58\u6E08\u307F\u30AD\u30FC\u3092\u53D6\u5F97\u4E2D...';try{await fetchBrowserFastBootstrap(
!0);const h=get("browser-fast-mode-ignore-warning");if(h&&h.checked)try{localStorage.setItem(BROWSER_FAST_IGNORE_WARNING_STORAGE,
"1")}catch{}hideModal("browser-fast-mode-modal"),setBrowserFastModeEnabled(!0,{clearKey:!1}),showToast(
"\u9AD8\u901F\u30E2\u30FC\u30C9\u3092\u6709\u52B9\u306B\u3057\u307E\u3057\u305F\u3002\u751F\u6210\u4E2D\u306F\u518D\u8AAD\u307F\u8FBC\u307F\u3057\u306A\u3044\u3067\u304F\u3060\u3055\u3044\u3002",
"warning",!0)}catch(h){showToast(h.message||"\u4FDD\u5B58\u6E08\u307FGemini API\u30AD\u30FC\u3092\u53D6\u5F97\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F",
"error",!0)}finally{o.disabled=!1,o.innerHTML=f}});const r=get("browser-fast-mode-cancel-btn");r&&(r.
onclick=()=>{hideModal("browser-fast-mode-modal"),setBrowserFastModeEnabled(!1)});const c=document.getElementById(
"alpha-bar");setTimeout(()=>{if(c){const f=document.getElementById("version-display");if(f){const h=c.
getBoundingClientRect(),w=f.getBoundingClientRect(),v=w.left+w.width/2-(h.left+h.width/2),S=w.top+w.
height/2-(h.top+h.height/2);c.style.transform=`translate(${v}px, ${S}px) scale(0.1)`,c.style.opacity=
"0",setTimeout(()=>{f.classList.add("pulse-target"),setTimeout(()=>f.classList.remove("pulse-target"),
2e3),c.remove()},800)}else c.style.opacity="0",setTimeout(()=>c.remove(),1e3)}},3e3);function d(){const f=get(
"gpt-image-options");if(!f)return;isGptImageModel()?f.classList.remove("hidden"):f.classList.add("hi\
dden");const w=(get("model-select").value||"").toLowerCase().includes("gpt-image-2.6"),v=get("gpt-im\
age-format");get("gpt-image-complexity-wrap")&&get("gpt-image-complexity-wrap").classList.toggle("hi\
dden",!w),v&&(Array.from(v.options).forEach($=>{$.hasAttribute("data-gpt-image-26")&&($.hidden=!w)}),
!w&&v.value==="gif"&&(v.value="jpeg"));const S=w&&v&&v.value==="gif",A=get("gpt-image-compression-wr\
ap");v&&A&&(v.value==="png"||v.value==="gif"?A.classList.add("hidden"):A.classList.remove("hidden")),
get("gpt-image-gif-wrap")&&get("gpt-image-gif-wrap").classList.toggle("hidden",!S)}l(d,"updateGptIma\
geUi");function u(){var P;const f=get("gemini-image-options");if(!f)return;f.classList.toggle("hidde\
n",!isGeminiImageModel());const h=(((P=get("model-select"))==null?void 0:P.value)||"").toLowerCase(),
w=h.includes("gemini-3.1-flash-lite-image"),v=h==="gemini-nano-banana-3",S=v||h==="gemini-nano-banan\
a-2.1"||h.includes("gemini-3.1-flash-image")&&!w,A=l(F=>{var at,Lt,Xt,Wt,Yt,Ee;const H=l(Se=>get(`${F}\
gemini-image-${Se}`),"g"),V=v&&H("task")?H("task").value:"auto",Z=v&&V==="upscale",K=v&&V==="svg_lay\
ering",X=v&&["segmentation","layer_decomposition","instance_segmentation","depth_map","normal_map"].
includes(V),ne=X&&V==="segmentation",ee=X&&V==="layer_decomposition",he=X&&!ne&&!ee,oe=v&&!Z&&!K&&H(
"background")?H("background").value:"auto",be=v&&!Z&&!K&&H("size")&&H("size").value==="custom";(at=H(
"task-wrap"))==null||at.classList.toggle("hidden",!v),(Lt=H("aspect-wrap"))==null||Lt.classList.toggle(
"hidden",Z||be),(Xt=H("custom-wrap"))==null||Xt.classList.toggle("hidden",!be),(Wt=H("background-wra\
p"))==null||Wt.classList.toggle("hidden",!v||Z||K||X),(Yt=H("format-wrap"))==null||Yt.classList.toggle(
"hidden",!v||K||X),(Ee=H("person-wrap"))==null||Ee.classList.toggle("hidden",!v||Z||K);const ye=H("s\
ize");ye&&(Array.from(ye.options).forEach(Se=>{Se.disabled=w?Se.value!=="1K":Z?Se.value==="1K"||Se.value===
"custom":!v&&(Se.value==="8K"||Se.value==="custom"),Se.hasAttribute("data-nb3-only")&&(Se.hidden=!v)}),
w&&ye.value!=="1K"?ye.value="1K":Z&&(ye.value==="1K"||ye.value==="custom")?ye.value="2K":!v&&(ye.value===
"8K"||ye.value==="custom")&&(ye.value="4K"));const Re=H("format");if(Re){const Se=v&&oe==="transpare\
nt";Array.from(Re.options).forEach(Xe=>{Xe.value==="image/jpeg"&&(Xe.disabled=Se)}),Se&&Re.value==="\
image/jpeg"&&(Re.value="image/png")}const Je=H("search-wrap");Je&&Je.classList.toggle("hidden",!S||Z||
K||X);const Ze=H("image-search");return Ze&&(Ze.disabled=!S||Z||K||X,Ze.disabled&&(Ze.checked=!1)),{
up:Z,svg:K,custom:be,preset:X,segment:ne,layer:ee,perception:he}},"syncPair"),$=A("");A("modal-");const T=get(
"gemini-image-note");if(T&&(T.textContent=$.up?"\u203B Direct Upsampling: 1\u301C14\u679A\u306E\u753B\u50CF\u306E\u307F\u5165\u529B\uFF08\u6307\u793A\u6587\u4E0D\u8981 / 8K\u306F2K\u4EE5\u4E0A\u306E\u5165\u529B\
\u304C\u5FC5\u8981 / \u30A2\u30B9\u30DA\u30AF\u30C8\u6BD4\u7DAD\u6301\uFF09":$.svg?"\u203B Layered SVG: \u7DE8\
\u96C6\u53EF\u80FD\u306ASVG\u3068PNG\u30D7\u30EC\u30D3\u30E5\u30FC\u3092\u540C\u6642\u751F\u6210\uFF08\u5358\u4E00\u30BF\u30FC\u30F3\u30FB\u691C\u7D22\u7121\u52B9\uFF09":
$.segment?"\u203B Object cutout: \u900F\u904EPNG\u3067\u5207\u308A\u629C\u304D\uFF08\u5BFE\u8C61\u306F\u30D7\u30ED\u30F3\u30D7\u30C8\u3067\u6307\u5B9A / \u81EA\u52D5\u3067PNG\u30FB\u900F\u904E\uFF09":
$.layer?"\u203B Layer decomposition: 3\u301C6\u679A\u306E\u900F\u904EPNG\u30EC\u30A4\u30E4\u30FC\uFF08\u80CC\u666F\u3092\u81EA\u52D5\u751F\u6210 / \u81EA\u52D5\u3067PNG\uFF09":
$.perception?"\u203B Dense Visual Perception: PNG\u30DE\u30C3\u30D7\u3092\u751F\u6210\uFF08\u5BFE\u8C61\u306F\u30D7\u30ED\u30F3\u30D7\u30C8\u3067\u6307\u5B9A / \u81EA\u52D5\u3067PNG\uFF09":
$.custom?"\u203B Custom WxH: 16\u301C2048px / 0.26\u301C4.2MP / \u30A2\u30B9\u30DA\u30AF\u30C8\u6BD41:8\u301C8:1\uFF08Aspect\u3068\u306F\u4F75\u7528\u4E0D\u53EF\uFF09":
v?"\u203B Nano Banana 3: 1K\u301C8K\u30FB\u30AB\u30B9\u30BF\u30E0WxH\u30FB\u900F\u904EPNG\u30FB\u30EC\u30A4\u30E4\u30FC\u5206\u89E3\u30FB\u30DE\u30B9\u30AF\u7DE8\u96C6\u30FB\u52D5\u753B\u5165\u529B\u30FBImage\u691C\u7D22\u5BFE\u5FDC":
S?"\u203B Nano Banana: Image\u691C\u7D22\u30B0\u30E9\u30A6\u30F3\u30C7\u30A3\u30F3\u30B0\u5BFE\u5FDC":
"\u203B Nano Banana \u7CFB\u306E\u307F\u6709\u52B9"),v){const F=$.up||$.svg||$.preset,H=get("enable-\
search"),V=get("search-container");H&&(F&&(H.checked=!1),H.disabled=F),V&&(V.classList.toggle("opaci\
ty-50",F),V.classList.toggle("pointer-events-none",F));const Z=get("mask-btn");if(Z){const K=isNanoBanana3MaskEnabled();
Z.classList.toggle("hidden",!K),!K&&currentMaskImage&&(currentMaskImage=null,updateMaskPreview())}}typeof updateIdeogramPromptInputUi==
"function"&&updateIdeogramPromptInputUi()}l(u,"updateGeminiImageUi");function m(){const f=get("grok-\
image-options");if(!f)return;const h=(get("model-select").value||"").toLowerCase(),w=isGrokImageModel(),
v=h==="grok-imagine-image-quality"||h==="grok-imagine-image-2.0",S=h==="grok-imagine-image-2.0";if(w){
f.classList.remove("hidden");const $=get("grok-image-resolution")?get("grok-image-resolution").parentElement:
null;$&&$.classList.toggle("hidden",!v);const T=get("grok-image-quality")?get("grok-image-quality").
parentElement:null;T&&T.classList.toggle("hidden",!S)}else f.classList.add("hidden");if(get("modal-g\
rok-image-options")){const $=get("modal-grok-image-resolution")?get("modal-grok-image-resolution").parentElement:
null;$&&$.classList.toggle("hidden",!v);const T=get("modal-grok-image-quality")?get("modal-grok-imag\
e-quality").parentElement:null;T&&T.classList.toggle("hidden",!S)}}l(m,"updateGrokImageUi");function b(f,h){
const w=get(f);w&&w.classList.toggle("hidden",!h);const v=get("enable-compress"),S=v?v.closest("labe\
l"):null;if(v&&S){const $=isLocalUpscalerModel();S.classList.toggle("opacity-50",$),S.classList.toggle(
"pointer-events-none",$)}const A=get("prompt-input");A&&h&&!A.disabled&&(A.placeholder="\u753B\u50CF\u3092\u6DFB\u4ED8\u3057\u3066\u9001\u4FE1\uFF08\u30E1\u30E2\
\u306F\u4EFB\u610F\u30FB\u7AEF\u672B\u5185\u3067\u30ED\u30FC\u30AB\u30EB\u51E6\u7406\uFF09")}l(b,"sy\
ncLocalUpscalerPanelState");function g(){const f=isWaifu2xModel();if(b("waifu2x-options",f),!f)return;
const h=get("waifu2x-arch"),w=get("waifu2x-style"),v=get("waifu2x-scale"),S=get("waifu2x-noise"),A=h&&
h.value==="cunet";w&&(Array.from(w.options||[]).forEach(P=>{P.disabled=A&&P.value!=="art"}),A&&w.value!==
"art"&&(w.value="art")),v&&(Array.from(v.options||[]).forEach(P=>{P.disabled=A&&P.value==="4"}),A&&v.
value==="4"&&(v.value="2"));const $=v&&v.value==="1";S&&(Array.from(S.options||[]).forEach(P=>{P.disabled=
$&&P.value==="-1"}),$&&S.value==="-1"&&(S.value="1")),[h,w,v,S].forEach(P=>{P&&P.dataset.waifu2xBound!==
"1"&&(P.dataset.waifu2xBound="1",P.addEventListener("change",g))});const T=get("waifu2x-clear-cache-\
btn");T&&T.dataset.waifu2xBound!=="1"&&(T.dataset.waifu2xBound="1",T.addEventListener("click",async()=>{
try{await(await ensureWaifu2xLoaded()).clearModelCache(),showToast("Waifu2x \u30E2\u30C7\u30EB\u30AD\u30E3\u30C3\u30B7\u30E5\u3092\u524A\u9664\u3057\u307E\u3057\u305F",
"success")}catch(P){showToast(P&&P.message||"\u30AD\u30E3\u30C3\u30B7\u30E5\u524A\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}}))}l(g,"updateWaifu2xUi");function y(){const f=isRealEsrganModel();if(b("realesrgan-opt\
ions",f),!f)return;const h=get("realesrgan-model"),w=get("realesrgan-outscale"),v=get("realesrgan-de\
noise"),S=!h||h.value==="realesr-general-x4v3";if(v){v.disabled=!S;const $=v.parentElement;$&&$.classList.
toggle("opacity-50",!S)}[h,w,v].forEach($=>{$&&$.dataset.realesrganBound!=="1"&&($.dataset.realesrganBound=
"1",$.addEventListener("change",y))});const A=get("realesrgan-clear-cache-btn");A&&A.dataset.realesrganBound!==
"1"&&(A.dataset.realesrganBound="1",A.addEventListener("click",async()=>{try{await(await ensureRealEsrganLoaded()).
clearModelCache(),showToast("Real-ESRGAN \u30E2\u30C7\u30EB\u30AD\u30E3\u30C3\u30B7\u30E5\u3092\u524A\u9664\u3057\u307E\u3057\u305F",
"success")}catch($){showToast($&&$.message||"\u30AD\u30E3\u30C3\u30B7\u30E5\u524A\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}}))}l(y,"updateRealEsrganUi");function x(){var V,Z,K;const f=get("ideogram-image-options"),
h=get("modal-ideogram-image-options"),w=get("model-select")&&get("model-select").value||"",v=isIdeogramModel(
w),S=ideogramModelTraits(w),A={resolution:S.resolution,quality:S.quality,speed:S.speed,style:S.style,
negative:S.negative};if(f&&f.classList.toggle("hidden",!v),h&&h.classList.toggle("hidden",!v),updateIdeogramPromptInputUi(),
!v)return;const $=((V=get("ideogram-image-operation"))==null?void 0:V.value)==="remove_background",T=((Z=
get("ideogram-image-operation"))==null?void 0:Z.value)==="remove_object";IDEOGRAM_IMAGE_FIELDS.forEach(
X=>{const ne=X==="operation"||T&&X==="seed"||!($||T)&&A[X]!==!1;["ideogram-image-","modal-ideogram-i\
mage-"].forEach(ee=>{const he=get(ee+X);!he||!he.parentElement||he.parentElement.classList.toggle("h\
idden",!ne)})}),["ideogram-image-style","modal-ideogram-image-style"].forEach(X=>{const ne=get(X);if(!ne)
return;const ee=S.styleOptions.join("|");if(ne.dataset.options!==ee){const he=ne.value;ne.innerHTML=
S.styleOptions.map(oe=>`<option value="${oe}">${oe==="auto"?"Auto":oe}</option>`).join(""),ne.dataset.
options=ee,ne.value=S.styleOptions.includes(he)?he:"auto"}});const P=String(((K=get("ideogram-image-\
quality"))==null?void 0:K.value)||"").toLowerCase(),F=!!S.resolution4k&&P!=="very_low";["ideogram-im\
age-resolution","modal-ideogram-image-resolution"].forEach(X=>{const ne=get(X);if(!ne)return;const ee=Array.
from(ne.options||[]).find(he=>he.value==="4k");ee&&(ee.disabled=!F),!F&&ne.value==="4k"&&(ne.value="\
2k")});const H=get("ideogram-image-note");H&&(H.textContent=$?"\u203B \u80CC\u666F\u3092\u524A\u9664: \u753B\u50CF1\u679A / 25MB\u307E\u3067 / PNG\u30FBJPEG\u30FBWEB\
P\u3002\u6DFB\u4ED8\u304C\u306A\u3044\u5834\u5408\u306F\u8868\u793A\u4E2D\u306E\u30D6\u30E9\u30F3\u30C1\u306E\u6700\u5F8C\u306E\u753B\u50CF\u3002\u9001\u4FE1\u30DC\u30BF\u30F3\u3060\u3051\u3067\u5B9F\u884C\u3057\u3001\u900F\u904EPNG\u3067\u51FA\u529B":
T?"\u203B Object Remover: \u753B\u50CF1\u679A + \u540C\u3058\u30B5\u30A4\u30BA\u306E\u767D\u9ED2\u30DE\u30B9\u30AF\u753B\u50CF\u304C\u5FC5\u8981\u3067\u3059\u3002\u30DE\u30B9\u30AF\u306E\u767D\u3044\u90E8\u5206\u3092\u524A\u9664\u3057\u307E\u3059":
w.toLowerCase()==="ideogram-4.6"?"\u203B Ideogram 4.6: 4K\u51FA\u529B\u5BFE\u5FDC\uFF08Very low\u306F2K\u307E\u3067\uFF09\u3002\u753B\u50CF\u3042\u308A\u30FBAspect\u304CAuto\u306E\u3068\u304D\u306F Precise\
 Edit\uFF08\u5143\u753B\u50CF\u3068\u540C\u30B5\u30A4\u30BA\uFF09\u3001Aspect\u6307\u5B9A\u6642\u306F\u751F\u6210API\uFF08images\uFF09\u3067\u30EA\u30B5\u30A4\u30BA\u7DE8\u96C6":
S.edit?"\u203B Ideogram 4.5: \u753B\u50CF\u3042\u308A\u30FBAspect\u304CAuto\u306E\u3068\u304D\u306F Precise Edit\uFF08\u5143\u753B\u50CF\u3068\u540C\u30B5\u30A4\u30BA\uFF09\u3001Aspect\u6307\u5B9A\u6642\u306F\u751F\u6210API\uFF08images\uFF09\u3067\u30EA\u30B5\u30A4\u30BA\u7DE8\u96C6":
"\u203B Ideogram: \u30C6\u30AD\u30B9\u30C8\u304B\u3089\u306E\u751F\u6210\u306E\u307F\uFF08\u753B\u50CF\u7DE8\u96C6\u306F Ideogram 4.6 / 4.5 \u306E\u307F\uFF09")}
l(x,"updateIdeogramImageUi"),["ideogram-image-operation","modal-ideogram-image-operation","ideogram-\
image-quality","modal-ideogram-image-quality"].forEach(f=>{var h;(h=get(f))==null||h.addEventListener(
"change",()=>{const w=f.startsWith("modal-")?f.slice(6):`modal-${f}`,v=get(w);v&&(v.value=get(f).value),
x(),f.endsWith("operation")&&U()})});function k(){var v;const f=get("grok-video-options");if(!f)return;
const h=String(((v=get("model-select"))==null?void 0:v.value)||"").toLowerCase();isGrokVideoModel()?
f.classList.remove("hidden"):f.classList.add("hidden");const w=get("grok-video-resolution");if(w){const S=Array.
from(w.options).find($=>$.value==="1080p"),A=["grok-imagine-video-1.5","grok-imagine-video-1.5-lite"].
includes(h);S&&(S.disabled=!A),!A&&w.value==="1080p"&&(w.value="720p")}}l(k,"updateGrokVideoUi");function _(){
var S;const f=get("gemini-video-options");if(!f)return;const h=String(((S=get("model-select"))==null?
void 0:S.value)||"").toLowerCase();isGeminiVideoModel()?f.classList.remove("hidden"):f.classList.add(
"hidden");const w=get("gemini-video-resolution");if(w){const A=Array.from(w.options).find(T=>T.value===
"4K"),$=h==="veo-3.1-lite-generate-preview"||h==="veo-3.1-fast-generate-preview"||h==="gemini-omni-f\
lash";A&&(A.disabled=$),$&&w.value==="4K"&&(w.value="1080p")}const v=get("gemini-video-duration-wrap");
v&&v.classList.toggle("hidden",h==="gemini-omni-1.1-flash")}l(_,"updateGeminiVideoUi");function C(){
window.AudioSettingsPopover&&window.AudioSettingsPopover.updateSummary()}l(C,"updateGeminiMusicUi");
function M(){var $;const f=get("xai-chat-options");if(!f)return;const h=String((($=get("model-select"))==
null?void 0:$.value)||"").toLowerCase(),w=h.startsWith("grok-")&&!isGrokImageModel(h)&&!isGrokVideoModel(
h)&&!h.includes("voice");f.classList.toggle("hidden",!w);const v=get("xai-logprobs"),S=get("xai-top-\
logprobs"),A=h.includes("grok-4.20");v&&(v.disabled=A,A&&(v.checked=!1)),S&&(S.disabled=A,A&&(S.value=
""))}l(M,"updateXaiChatUi");function O(){const f=isMistralOcrModel(),h=get("mistral-ocr-options");h&&
h.classList.toggle("hidden",!f);const w=get("modal-mistral-ocr-options");w&&w.classList.toggle("hidd\
en",!f),["canvas-mode-container","coding-mode-container","browser-fast-mode-container"].forEach(v=>{
const S=get(v);S&&(S.classList.toggle("opacity-50",f),S.classList.toggle("pointer-events-none",f))}),
f&&(canvasModeEnabled&&syncCanvasModeUi(!1,{persist:!1}),codingModeEnabled&&syncCodingModeUi(!1,{persist:!1}),
typeof browserFastModeEnabled!="undefined"&&browserFastModeEnabled&&setBrowserFastModeEnabled(!1))}l(
O,"updateMistralOcrUi");function R(){const f=get("image-input-limits");if(!f)return;const h=(get("mo\
del-select").value||"").toLowerCase();let w="",v=!1;if(h.includes("gpt-image"))v=!0,w=['<div class="\
font-bold text-gray-300 mb-1">GPT-Image \u5165\u529B\u5236\u9650</div>',"<div>\u6700\u5927 16 \u679A / \u753B\u50CF1\u679A\u3042\u305F\u308A 50MB\
 \u672A\u6E80 / PNG\u30FBJPG\u30FBWEBP</div>","<div>\u30DE\u30B9\u30AF\u4F7F\u7528\u6642: PNG\u306E\u307F\u30014MB\u672A\u6E80\u3001\u5143\u753B\u50CF\u3068\u540C\u30B5\u30A4\u30BA</div>"].
join("");else if(h==="deepseek-v4.1-flash"||h==="deepseek-v4-flash-vision-exp")v=!0,w=['<div class="\
font-bold text-gray-300 mb-1">DeepSeek V4.1 Flash \u5165\u529B\u5236\u9650</div>',"<div>JPEG\u30FBPNG\u30FBGIF\
\u30FBWebP / \u753B\u50CF1\u679A\u3042\u305F\u308A\u6700\u592732MB / \u30EA\u30AF\u30A8\u30B9\u30C8\u5408\u8A0848MB</div>",
"<div>\u753B\u50CF\u306F\u7D04800\xD7800\u76F8\u5F53\u3078\u81EA\u52D5\u30EA\u30B5\u30A4\u30BA\uFF081\u679A\u3042\u305F\u308A\u6700\u5927384\u30C8\u30FC\u30AF\u30F3\uFF09</div>"].
join("");else if(!h.includes("deepseek"))if(isGeminiImageModelKey(h))v=!0,h.includes("gemini-3.1-fla\
sh-lite-image")?w=['<div class="font-bold text-gray-300 mb-1">Nano Banana 2 Lite \u5165\u529B\u76EE\u5B89</div>',
"<div>\u753B\u50CF\u751F\u6210\u30FB\u7DE8\u96C6 / 1K\u51FA\u529B / \u6700\u592714\u679A\u306E\u53C2\u7167\u753B\u50CF\u306B\u5BFE\u5FDC</div>",
"<div>\u8907\u6570\u53C2\u7167\u3084\u9023\u7D9A\u7DE8\u96C6\u3088\u308A\u3001\u4F4E\u9045\u5EF6\u30FB\u5927\u91CF\u751F\u6210\u5411\u3051\u3067\u3059</div>"].
join(""):h==="gemini-nano-banana-3"?w=['<div class="font-bold text-gray-300 mb-1">Nano Banana 3 \u5165\u529B\u76EE\u5B89\
</div>',"<div>\u753B\u50CF\u751F\u6210\u30FB\u7DE8\u96C6 / 1K\u30FB2K\u30FB4K\u30FB8K\u30FB\u30AB\u30B9\u30BF\u30E0WxH\u51FA\u529B / \u6700\u592714\u679A\u306E\u53C2\u7167\u753B\u50CF\u30FB\u52D5\u753B\u30FBPDF\u5165\u529B\u306B\u5BFE\u5FDC</div>",
"<div>\u900F\u904EPNG\u30FB\u30EC\u30A4\u30E4\u30FC\u5206\u89E3\u30FB\u30AA\u30D6\u30B8\u30A7\u30AF\u30C8\u5207\u308A\u629C\u304D\u30FBDirect Upsampling\u30FBLayered SVG\u30FB\u30DE\u30B9\u30AF\u7DE8\u96C6\u30FBImage\u691C\u7D22\u306B\u5BFE\u5FDC\u3057\u307E\u3059</div>",
"<div>Task\u304B\u3089\u7269\u4F53\u5207\u308A\u629C\u304D\u30FB\u30EC\u30A4\u30E4\u30FC\u5206\u89E3\u30FB\u30A4\u30F3\u30B9\u30BF\u30F3\u30B9\u5206\u5272\u30FB\u6DF1\u5EA6\u30DE\u30C3\u30D7\u30FB\u6CD5\u7DDA\u30DE\u30C3\u30D7\u3092\u9078\u629E\u3067\u304D\u307E\u3059\uFF08\u5BFE\u8C61\u306F\u30D7\u30ED\u30F3\u30D7\u30C8\u3067\u6307\u5B9A\uFF09</div>"].
join(""):h==="gemini-nano-banana-2.1"?w=['<div class="font-bold text-gray-300 mb-1">Nano Banana 2.1 \
\u5165\u529B\u76EE\u5B89</div>',"<div>\u753B\u50CF\u751F\u6210\u30FB\u7DE8\u96C6 / 1K\u30FB2K\u30FB4K\u51FA\u529B / \u6700\u592714\u679A\u306E\u53C2\u7167\u753B\u50CF\u306B\u5BFE\u5FDC</div>",
"<div>\u52D5\u753B\u3092\u53C2\u8003\u306B\u3057\u305F\u753B\u50CF\u751F\u6210\u306B\u3082\u5BFE\u5FDC\u3057\u307E\u3059</div>"].
join(""):h.includes("gemini-3.1-flash-image")?w=['<div class="font-bold text-gray-300 mb-1">Nano Ban\
ana 2 \u5165\u529B\u76EE\u5B89</div>',"<div>\u753B\u50CF\u5165\u529B\u306F\u6700\u59273\u679A\u7A0B\u5EA6\u3092\u63A8\u5968\uFF08Gemini 3.1 Flash Image\uFF09</div>"].
join(""):h.includes("gemini-2.5")&&h.includes("image")?w=['<div class="font-bold text-gray-300 mb-1"\
>Nano Banana \u5165\u529B\u76EE\u5B89</div>',"<div>\u753B\u50CF\u5165\u529B\u306F\u6700\u59273\u679A\u307E\u3067\u304C\u63A8\u5968</div>"].
join(""):w=['<div class="font-bold text-gray-300 mb-1">Nano Banana Pro \u5165\u529B\u76EE\u5B89</div>',
"<div>\u9AD8\u7CBE\u5EA6\u306F\u6700\u59275\u679A / \u5408\u8A0814\u679A\u307E\u3067\u5BFE\u5FDC</div>"].
join("");else if(isMistralOcrModel(h))v=!0,w=['<div class="font-bold text-gray-300 mb-1">Mistral OCR\
 4 \u5165\u529B</div>',"<div>PDF / PNG / JPEG / TIFF / BMP / GIF / WEBP / DOCX / PPTX\u3001\u307E\u305F\u306F\u516C\u958BURL</div>",
"<div>\u6700\u5927 512MB / \u4F1A\u8A71\u5C65\u6B74\u306F\u9001\u4FE1\u3057\u307E\u305B\u3093 / \u30C1\u30E3\u30C3\u30C8\u88DC\u5B8C\u30FBSearch\u30FBPython\u30FBCanvas \u975E\u5BFE\u5FDC</div>"].
join("");else if(h.includes("grok"))v=!0,w=['<div class="font-bold text-gray-300 mb-1">Grok \u753B\u50CF\u5165\u529B\u5236\u9650</\
div>',"<div>\u6700\u5927 20MiB / PNG\u30FBJPG \u306E\u307F / \u679A\u6570\u5236\u9650\u306A\u3057</div>"].
join("");else if(isIdeogramModel(h)){v=!0;const S=h.toLowerCase()==="ideogram-4.6"?"Ideogram 4.6 \u5165\u529B\u5236\
\u9650":"Ideogram 4.5 \u5165\u529B\u5236\u9650";w=ideogramModelTraits(h).edit?[`<div class="font-bol\
d text-gray-300 mb-1">${S}</div>`,"<div>\u7DE8\u96C6\u3059\u308B\u753B\u50CF1\u679A + \u53C2\u8003\u753B\u50CF\u306F\u6700\u59274\u679A / 1\u679A\u3042\u305F\u308A25MB\u307E\u3067 / PNG\u30FBJPEG\u30FBWEBP</div>",
"<div>\u753B\u50CF\u304C\u306A\u3044\u5834\u5408\u306F\u76F4\u524D\u306E\u753B\u50CF\u3092\u7DE8\u96C6\u3057\u307E\u3059\u3002\u80CC\u666F\u524A\u9664\u3068 Object Remover \u3082\u5229\u7528\u3067\u304D\u307E\u3059</div>"].
join(""):['<div class="font-bold text-gray-300 mb-1">Ideogram \u5165\u529B</div>',"<div>\u751F\u6210\u30FB\u7DE8\u96C6\u3067\u306F\u753B\u50CF\u5165\u529B\u306F\
 Ideogram 4.6 / 4.5 \u306E\u307F\u3002\u80CC\u666F\u524A\u9664\u3068 Object Remover \u306F\u5168\u30E2\u30C7\u30EB\u3067\u5229\u7528\u3067\u304D\u307E\u3059</div>"].
join("")}else h.includes("grok")&&h.includes("video")&&(v=!0,w=['<div class="font-bold text-gray-300\
 mb-1">Grok \u52D5\u753B\u751F\u6210\u5236\u9650</div>',"<div>Duration: 1-15s / Resolution: 720p, 48\
0p</div>","<div>\u753B\u50CF\u304B\u3089\u306E\u52D5\u753B\u751F\u6210\u306B\u5BFE\u5FDC (PNG\u30FBJPG)</div>"].
join(""));v?(f.innerHTML=w,f.classList.remove("hidden")):(f.classList.add("hidden"),f.innerHTML="")}
l(R,"updateImageInputLimits");function U(){const f=get("enable-sys-prompt"),h=!!(f&&f.disabled),w=!!(f&&
f.checked);j(),typeof updateUploadMainBadges=="function"&&updateUploadMainBadges(),f&&(f.disabled?!h&&
w?f.dataset.restoreChecked="1":h||delete f.dataset.restoreChecked:(h&&f.dataset.restoreChecked==="1"&&
(f.checked=!0),delete f.dataset.restoreChecked))}l(U,"toggleOptions"),window.toggleOptions=U;function I(f){
const h=get("thinking-options"),w=get("thinking-level"),v=get("reasoning-effort"),S=get("enable-thin\
king"),A=get("thinking-budget-label"),$=get("thinking-budget"),T=f==="effort";if(h&&(h.dataset.thinkingMode=
T?"effort":"thinking"),w&&w.classList.toggle("hidden",T),v&&v.classList.toggle("hidden",!T),A&&A.classList.
toggle("hidden",T),$&&$.classList.toggle("hidden",T),!!S)if(T){S.dataset.thinkingChecked===void 0&&(S.
dataset.thinkingChecked=S.checked?"1":"0");const P=v?Array.from(v.options).find(H=>H.value==="none"):
null,F=!!(P&&!P.disabled&&!P.classList.contains("hidden"));S.checked=F?!!(v&&String(v.value||"").toLowerCase()!==
"none"):!0,S.disabled=!F}else S.dataset.thinkingChecked!==void 0&&(S.checked=S.dataset.thinkingChecked===
"1",delete S.dataset.thinkingChecked)}l(I,"setComposerThinkingMode");function j(){const f=get("model\
-select");if(!f)return;const h=f.value,w=String(h||"").toLowerCase(),v=w.includes("deepseek"),S=w.startsWith(
"glm-"),A=get("thinking-options"),$=get("reasoning-effort-container"),T=get("enable-thinking"),P=get(
"thinking-level"),F=get("thinking-budget"),H=get("enable-search"),V=get("search-container"),Z=get("u\
rl-context-container"),K=get("enable-maps"),X=get("maps-grounding-container"),ne=get("enable-sys-pro\
mpt"),ee=get("sys-prompt-option"),he=get("enable-python"),oe=get("python-container"),be=get("prompt-\
cache-container"),ye=get("enable-prompt-cache"),Re=h==="gpt-5-search-api",Je=h.includes("tts"),Ze=isMistralOcrModel(
h),at=w.includes("gemini-3.1-flash-lite-image"),Lt=w==="gemini-nano-banana-3",Xt=w==="gemini-nano-ba\
nana-2.1",Wt=w.includes("gemini-3.1-flash-image")&&!at||Xt||Lt,Yt=isClaudeModelKey(h),Ee=w==="gemini\
-3.8-flash-cyber",Se=isLlmModel()&&!v&&!Je&&!w.includes("realtime")&&!w.includes("native-audio")&&!w.
includes("live"),Xe=get("prompt-cache-label");be&&(Se?(be.classList.remove("hidden","opacity-50","po\
inter-events-none"),Xe&&Xe.classList.remove("pointer-events-none"),ye&&(ye.disabled=!1)):(ye&&(ye.checked=
!1,ye.disabled=!0),be.classList.remove("pointer-events-none"),be.classList.add("opacity-50"),Xe&&Xe.
classList.add("pointer-events-none"))),updatePromptCacheUi(),typeof window.evaluateAutoPromptCache==
"function"&&window.evaluateAutoPromptCache(),A&&A.classList.add("hidden"),$&&$.classList.add("hidden"),
I("thinking");const ot=get("vision-model-info");if(ot&&ot.classList.add("hidden"),$){const xe=get("r\
easoning-effort");if(xe){Array.from(xe.options).forEach(gt=>{const yn=w==="gpt-5.6"||w.startsWith("g\
pt-5.6-"),dn=w.startsWith("gpt-6"),te=w==="gpt-6-sol"||w==="gpt-6-luna"||w==="gpt-6.1-terra",pe=w===
"deepseek-v4.1-flash"||w==="deepseek-v4-flash-0731"||w==="deepseek-v4-flash"||w==="deepseek-v4-flash\
-vision-exp",Ae=w==="deepseek-v4-pro",Le=w.includes("grok-4.5"),He=w.includes("grok-4.6");gt.value===
"max"?gt.classList.toggle("hidden",!yn&&!dn&&!pe&&!Ae):gt.value==="xhigh"?gt.classList.toggle("hidde\
n",!He&&!w.includes("multi-agent")&&!yn&&!dn):gt.value==="medium"?gt.classList.toggle("hidden",!(isSarashinaThinkingModel(
h)||w.includes("grok-4.3")||Le||He||w.includes("grok-4.20-0309-reasoning")||w.includes("grok-build")||
w.includes("multi-agent")||w.includes("gpt-5")||dn||w.includes("o1")||w.includes("o3"))):gt.value===
"none"?gt.classList.toggle("hidden",!w.includes("grok-4.3")&&!w.includes("grok-build")&&!w.includes(
"gpt-5")&&!te&&!pe&&!Ae):gt.value==="low"&&gt.classList.toggle("hidden",Ae)});const je=xe.selectedOptions&&
xe.selectedOptions[0];je&&je.classList.contains("hidden")&&(xe.value=v?"high":"medium")}}Z&&Z.classList.
add("hidden"),X&&X.classList.add("hidden"),T&&(T.disabled=!1),F&&(F.disabled=!0,F.classList.add("opa\
city-50"));const xt=isGeminiImageModelKey(h);if(Je||Ze)V&&(get("enable-search").checked=!1,V.classList.
add("opacity-50","pointer-events-none")),Z&&(get("enable-url-context").checked=!1,Z.classList.add("o\
pacity-50","pointer-events-none")),X&&K&&(K.checked=!1,X.classList.add("opacity-50","pointer-events-\
none")),oe&&(he.checked=!1,oe.classList.add("opacity-50","pointer-events-none")),ne&&ee&&(ne.checked=
!1,ne.disabled=!0,ee.classList.add("opacity-50"));else if(Wt||at)X&&K&&(K.checked=!1,X.classList.add(
"hidden","opacity-50","pointer-events-none")),A.classList.remove("hidden"),Xt||Lt?(Array.from(P.options).
forEach(xe=>{xe.disabled=xe.value==="low"}),["minimal","medium","high"].includes(P.value)||(P.value=
"medium")):(Array.from(P.options).forEach(xe=>{["low","medium"].includes(xe.value)&&(xe.disabled=!0),
["minimal","high"].includes(xe.value)&&(xe.disabled=!1)}),["minimal","high"].includes(P.value)||(P.value=
at?"minimal":"high")),T&&(T.disabled=!1),at&&(H&&(H.checked=!1,H.disabled=!0),V&&V.classList.add("op\
acity-50","pointer-events-none"));else if(xt)X&&K&&(K.checked=!1,X.classList.add("hidden","opacity-5\
0","pointer-events-none"));else if(Yt)A.classList.remove("hidden"),F&&(F.disabled=!1,F.classList.remove(
"opacity-50")),Array.from(P.options).forEach(xe=>{xe.disabled=!0}),oe&&(he.checked=!1,oe.classList.add(
"opacity-50","pointer-events-none"));else if(Ee){A&&A.classList.remove("hidden"),T&&(T.checked=!0,T.
disabled=!0),Array.from(P.options).forEach(je=>{je.disabled=!["low","medium","high"].includes(je.value)}),
["low","medium","high"].includes(P.value)||(P.value="medium"),[V,Z,X,oe].forEach(je=>{je&&je.classList.
add("opacity-50","pointer-events-none")}),[H,K,he].forEach(je=>{je&&(je.checked=!1,je.disabled=!0)});
const xe=get("enable-url-context");xe&&(xe.checked=!1,xe.disabled=!0),ne&&ee&&(ne.disabled=!1,ee.classList.
remove("opacity-50"))}else if(h.includes("gemini")&&!xt){A.classList.remove("hidden"),Z&&Z.classList.
remove("hidden","opacity-50","pointer-events-none");const xe=h.includes("gemini-3")||h.includes("gem\
ini-4");X&&(xe?X.classList.remove("hidden","opacity-50","pointer-events-none"):(K&&(K.checked=!1),X.
classList.add("hidden","opacity-50","pointer-events-none")));const je=h.includes("flash"),gt=h==="ge\
mini-4-helium",yn=h==="gemini-4-hydrogen",dn=h==="gemini-4-neon";Array.from(P.options).forEach(te=>{
gt?te.disabled=!["minimal","low","medium","high","xhigh"].includes(te.value):yn||dn?te.disabled=!["l\
ow","medium","high","xhigh"].includes(te.value):h==="gemini-4-carbon"||h==="gemini-4-argon"||h==="ge\
mini-3.8-flash"||h==="gemini-3.7-flash"?te.disabled=!["low","medium","high"].includes(te.value):h===
"gemini-3.6-flash"?te.disabled=!["medium","high"].includes(te.value):h==="gemini-3.5-flash-lite"?te.
disabled=!["minimal","medium","high"].includes(te.value):te.value==="xhigh"?te.disabled=!0:["minimal",
"medium"].includes(te.value)?te.disabled=!je:te.disabled=!1}),gt&&!["minimal","low","medium","high",
"xhigh"].includes(P.value)||(yn||dn)&&!["low","medium","high","xhigh"].includes(P.value)?P.value="hi\
gh":(h==="gemini-4-carbon"||h==="gemini-4-argon"||h==="gemini-3.8-flash"||h==="gemini-3.7-flash")&&![
"low","medium","high"].includes(P.value)||h==="gemini-3.6-flash"&&!["medium","high"].includes(P.value)?
P.value="medium":h==="gemini-3.5-flash-lite"&&!["minimal","medium","high"].includes(P.value)?P.value=
"minimal":!je&&["minimal","medium"].includes(P.value)&&(P.value="high"),xe?T&&(T.checked=!0,T.disabled=
!0):T&&(T.disabled=!1),F&&h.includes("gemini-2.5")&&(F.disabled=!1,F.classList.remove("opacity-50")),
F&&!h.includes("gemini-2.5")&&(F.disabled=!0,F.classList.add("opacity-50"))}if(isLlmModel()&&(w.includes(
"gpt-5")||w.includes("o1")||w.includes("o3")||w.includes("grok-4.3")||w.includes("grok-4.5")||w.includes(
"grok-4.6")||w.includes("grok-4.20-0309-reasoning")||w.includes("grok-build")||w.includes("multi-age\
nt")||w.includes("gpt")&&!w.includes("tts")))A&&A.classList.remove("hidden"),I("effort"),V&&V.classList.
remove("opacity-50","pointer-events-none");else if(v){A&&A.classList.remove("hidden"),I("effort");const xe=get(
"vision-model-info");if(xe&&xe.classList.toggle("hidden",w==="deepseek-v4.1-flash"||w==="deepseek-v4\
-flash-vision-exp"),H&&(H.disabled=!1),V&&V.classList.remove("opacity-50","pointer-events-none"),Z){
const je=get("enable-url-context");je&&(je.checked=!1),Z.classList.add("opacity-50","pointer-events-\
none")}X&&K&&(K.checked=!1,X.classList.add("opacity-50","pointer-events-none"))}else Ze||(V&&V.classList.
remove("opacity-50","pointer-events-none"),X&&K&&(K.checked=!1,X.classList.add("hidden","opacity-50",
"pointer-events-none")));if(Je?oe&&oe.classList.add("opacity-50","pointer-events-none"):(oe&&oe.classList.
remove("opacity-50","pointer-events-none"),(!xt||Wt)&&!h.includes("gpt-image")&&(ne.disabled=!1,ee.classList.
remove("opacity-50"))),(xt&&!Wt||h.includes("gpt-image")||isGrokImageModel()||isIdeogramModel(h)||isLocalUpscalerModel(
h)||isGrokVideoModel()||Ze)&&ne&&ee&&(ne.checked=!1,ne.disabled=!0,ee.classList.add("opacity-50")),isLocalUpscalerModel(
h)){[H,K,he].forEach(je=>{je&&(je.checked=!1,je.disabled=!0)});const xe=get("enable-url-context");xe&&
(xe.checked=!1,xe.disabled=!0),[V,Z,X,oe].forEach(je=>{je&&je.classList.add("opacity-50","pointer-ev\
ents-none")})}if(oe&&(isLlmModel()?(oe.classList.remove("hidden"),he.disabled=!1):(he.checked=!1,he.
disabled=!0,oe.classList.add("hidden"))),Re?(H&&(H.checked=!0,H.disabled=!0),V&&V.classList.add("opa\
city-50","pointer-events-none"),oe&&(he.checked=!1,he.disabled=!0,oe.classList.add("opacity-50","poi\
nter-events-none"))):H&&!h.includes("tts")&&!Ze&&!at&&!isLocalUpscalerModel(h)&&(H.disabled=!1),Ee){
[H,K,he].forEach(je=>{je&&(je.checked=!1,je.disabled=!0)});const xe=get("enable-url-context");xe&&(xe.
checked=!1,xe.disabled=!0),[V,Z,X,oe].forEach(je=>{je&&je.classList.add("opacity-50","pointer-events\
-none")})}S&&(ot&&ot.classList.toggle("hidden",["glm-5.3-flash","glm-5.3-flashx","glm-4.6v","glm-4.6\
v-flashx","glm-4.6v-flash","glm-4.5v"].includes(w)),[H,he].forEach(xe=>{xe&&(xe.checked=!1,xe.disabled=
!0)}),[V,oe].forEach(xe=>{xe&&xe.classList.add("opacity-50","pointer-events-none")})),applySarashinaToggleOptions(
h,w,{searchChk:H,pyChk:he,searchCont:V,pyCont:oe,thinkOpts:A,thinkChk:T,reasonOpts:$,sysChk:ne,sysLbl:ee,
vmi:ot,setMode:I}),updateSarashinaTaskUi(h);const en=get("mask-btn");en&&(isGptImageModel()||isIdeogramObjectRemoval()||
isNanoBanana3MaskEnabled()?en.classList.remove("hidden"):(en.classList.add("hidden"),currentMaskImage=
null,updateMaskPreview())),updateTtsUi(),updateStsUi(),updateStsOptions(),d(),u(),m(),x(),g(),y(),k(),
_(),C(),updateBatchUi(h);const Cn=get("gemini-free-tier-container");if(Cn){const xe=typeof isGeminiApiModel==
"function"&&isGeminiApiModel(h)&&(typeof currentGeminiBackend!="function"||currentGeminiBackend()!==
"vertex_ai");Cn.classList.toggle("hidden",!xe)}M(),O(),R(),purgeUnsupportedAttachments(!0),refreshMinimalOptionsIfOpen(),
applyMcpPromptChipUi()}l(j,"toggleOptionsForModel"),get("model-select")&&(get("model-select").addEventListener(
"change",U),get("model-select").addEventListener("change",()=>schedulePromptTokenEstimate(!0))),bindPromptCacheControls(),
U(),minimalPromptMode?setMinimalPromptMode(!0):setCompactPromptMode(compactPromptMode,!0),renderWelcomeQuickStart();
const L=get("enable-canvas-mode");L&&(L.checked=canvasModeEnabled,L.addEventListener("change",()=>syncCanvasModeUi(
L.checked))),syncCanvasModeUi(canvasModeEnabled,{persist:!1,skipReset:!1});const E=get("enable-codin\
g-mode");E&&(E.checked=codingModeEnabled,E.addEventListener("change",()=>syncCodingModeUi(E.checked))),
get("clear-coding-target-btn")&&get("clear-coding-target-btn").addEventListener("click",()=>{codingTargetSelection=
null,syncCodingModeUi(codingModeEnabled,{persist:!1}),showToast("\u6700\u65B0\u306E\u30B3\u30FC\u30C9\u30D6\u30ED\u30C3\u30AF\u3092\u81EA\u52D5\u9078\u629E\u3057\u307E\u3059",
"info",!1)}),syncCodingModeUi(codingModeEnabled,{persist:!1}),get("canvas-panel-close-btn")&&get("ca\
nvas-panel-close-btn").addEventListener("click",()=>syncCanvasModeUi(!1)),get("canvas-panel-clear-bt\
n")&&get("canvas-panel-clear-btn").addEventListener("click",()=>{canvasModeEnabled&&(resetCanvasPreviewPanel(),
showToast("Canvas\u30D7\u30EC\u30D3\u30E5\u30FC\u3092\u30AF\u30EA\u30A2\u3057\u307E\u3057\u305F","in\
fo",!1))}),get("canvas-block-list")&&get("canvas-block-list").addEventListener("click",f=>{const h=f.
target.closest("[data-canvas-block-index]");if(!h)return;const w=Number(h.getAttribute("data-canvas-\
block-index"));applyCanvasSelection(w,{view:"preview",animateView:!0,transitionFrom:"blocks"})}),get(
"canvas-source-select")&&get("canvas-source-select").addEventListener("change",f=>{if(f.target.value===
"")return;const h=Number(f.target.value);Number.isInteger(h)&&applyCanvasSelection(h,{view:"source"})}),
get("canvas-panel-tabs")&&get("canvas-panel-tabs").addEventListener("click",f=>{const h=f.target.closest(
"[data-canvas-panel-view]");if(!h)return;const w=h.getAttribute("data-canvas-panel-view");syncCanvasPanelViewUi(
w,{focus:!1})}),get("canvas-panel-copy-btn")&&get("canvas-panel-copy-btn").addEventListener("click",
()=>{const f=getCanvasModeElements(),h=f&&f.code&&f.code.textContent||"";if(!h.trim()){showToast("\u30B3\u30D4\
\u30FC\u3059\u308B\u30B3\u30FC\u30C9\u304C\u3042\u308A\u307E\u305B\u3093","info",!1);return}copyToClipboard(
h,()=>showToast("Canvas\u30B3\u30FC\u30C9\u3092\u30B3\u30D4\u30FC\u3057\u307E\u3057\u305F","success"),
()=>showToast("\u30B3\u30D4\u30FC\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",!0))});const B=get(
"prompt-controls-toggle-btn");B&&(B.onclick=()=>togglePromptControlDetails()),get("tts-voice")&&get(
"tts-voice").addEventListener("change",updateTtsUi),get("sarashina-rerank-task-type")&&get("sarashin\
a-rerank-task-type").addEventListener("change",()=>{const f=get("sarashina-rerank-inst-wrap");f&&f.classList.
toggle("hidden",get("sarashina-rerank-task-type").value!=="CUSTOMIZE")}),get("gpt-image-format")&&get(
"gpt-image-format").addEventListener("change",()=>d()),["gemini-image-size","gemini-image-task","gem\
ini-image-background","gemini-image-format","gemini-image-custom-size","gemini-image-search","gemini\
-image-person-generation","modal-gemini-image-size","modal-gemini-image-task","modal-gemini-image-ba\
ckground","modal-gemini-image-format","modal-gemini-image-custom-size","modal-gemini-image-search","\
modal-gemini-image-person-generation"].forEach(f=>{get(f)&&get(f).addEventListener(f.includes("custo\
m-size")?"input":"change",()=>u())}),get("tts-speed")&&get("tts-speed-label")&&get("tts-speed").addEventListener(
"input",()=>{get("tts-speed-label").textContent=`${Number(get("tts-speed").value||1).toFixed(2)}x`}),
get("sts-speed")&&get("sts-speed-label")&&get("sts-speed").addEventListener("input",()=>{get("sts-sp\
eed-label").textContent=`${Number(get("sts-speed").value||1).toFixed(2)}x`}),window.marked&&typeof window.
marked.use=="function"&&window.marked.use({renderer:{code(f,h,w){const v=(h||"").match(/\S*/)[0];if(v===
"pyexec")return"";if(v==="chat_error")return buildChatErrorBubbleHtml(f||"");const S=f||"",A=(v||"").
toLowerCase();if(A==="mathsvg"){const ee=getRenderableSvgCode("mathsvg",S);return ee&&typeof window.
buildMathSvgRenderHtml=="function"?window.buildMathSvgRenderHtml(ee):""}if(A==="mathcalc"||A==="math\
_calc"||A==="math-calc"){if(markdownOpenFenceBody!==null&&markdownOpenFenceBody.replace(/\s+/g,"")===
S.replace(/\s+/g,""))return"";if(window.MathCalc&&typeof window.MathCalc.renderHtml=="function"){const ee=window.
MathCalc.renderHtml(S);if(ee)return ee}}let $="";try{const ee=hljs.getLanguage(v)?v:"plaintext";activeStreamingBubbleId&&
S.length>2e4?$=escapeHtml(S):$=hljs.highlight(S,{language:ee}).value}catch{$=escapeHtml(S)}const T=encodeURIComponent(
S).replace(/'/g,"%27"),P=detectBlockedScriptsInCode(S),F=hashString(`${v||"TEXT"}
${S||""}`);let H="";if(canvasModeEnabled){const ee=String(canvasPreviewState.selectedKey||"")===F,he=ee?
"Canvas\u3067\u8868\u793A\u4E2D":"Canvas\u3067\u30D7\u30EC\u30D3\u30E5\u30FC\u3059\u308B";H=`<button\
 class="canvas-preview-btn${ee?" canvas-active":""}" data-code="${T}" data-code-key="${F}" data-canv\
as-lang="${escapeHtml(v||"txt")}" title="${he}" aria-label="${he}" aria-pressed="${ee?"true":"false"}\
"><i class="fas ${ee?"fa-layer-group":"fa-window-restore"}"></i></button>`}else if(isHtmlPreviewCandidate(
A,S)){const ee=P?"\u30BB\u30FC\u30D5\u30D7\u30EC\u30D3\u30E5\u30FC":"\u30D7\u30EC\u30D3\u30E5\u30FC";
H=`<button class="html-preview-btn" data-code="${T}" ${P?'data-suspicious="1"':""} title="${ee}" ari\
a-label="${ee}"><i class="fas ${P?"fa-shield-halved":"fa-up-right-from-square"}"></i></button>`}const V=`\
<button class="download-btn" data-code="${T}" data-lang="${v||"txt"}" title="\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9" aria-label="\u30C0\u30A6\u30F3\
\u30ED\u30FC\u30C9"><i class="fas fa-download"></i></button>`,Z=A==="diff"?"":`<button class="coding\
-target-btn" data-code="${T}" data-code-key="${F}" data-coding-lang="${escapeHtml(v||"text")}" aria-\
pressed="false" title="Coding Mode\u306E\u7DE8\u96C6\u5BFE\u8C61\u306B\u6307\u5B9A" aria-label="\u7DE8\u96C6\u5BFE\u8C61\u306B\u6307\u5B9A"><i class="fas fa-quote-right"></i><\
/button>`,K=(v||"TEXT")+(P?' <span class="suspicious-badge" title="polyfill.io \u306A\u3069\u306E\u5371\u967A\u30B9\u30AF\u30EA\u30D7\u30C8URL\u3092\u691C\u51FA\u3057\u307E\u3057\u305F"\
>\u26A0</span>':""),X=getRenderableSvgCode(A,S);return`${X?buildSvgCodeRenderHtml(X,F):""}<div class\
="code-wrapper collapsed" data-collapsed="true" data-code-key="${F}"><div class="code-header"><span \
class="code-lang">${K}</span><div class="code-actions"><button class="code-toggle" aria-expanded="fa\
lse" title="\u5C55\u958B" aria-label="\u5C55\u958B"><i class="fas fa-chevron-down"></i></button>${Z}${H}${V}\
<button class="copy-btn" data-code="${T}" title="\u30B3\u30D4\u30FC" aria-label="\u30B3\u30D4\u30FC"><i class="fas fa-copy"></i></\
button></div></div><div class="code-body"><pre><code class="hljs language-${v}">${$}</code></pre></d\
iv></div>`},link(f,h,w){return`<a href="${f}" title="${h||""}" target="_blank">${w}</a>`},image(f,h,w){
return buildChatImageHtml(f,{alt:w,title:h})}},breaks:!0,gfm:!0}),threadObserver=new IntersectionObserver(
f=>{f[0].isIntersecting&&hasMoreThreads&&loadThreads(!0)},{root:get("thread-list"),threshold:.1}),threadObserver.
observe(get("scroll-sentinel")),initLowBandwidthMode(),checkVersion(),(qi=get("version-update-dismis\
s"))==null||qi.addEventListener("click",()=>{const f=localStorage.getItem("app_version")||"";f&&localStorage.
setItem("version_notified",f),hideModal("version-update-modal")});const D=get("version-update-clear-\
cache");if(D&&(D.checked=!!(window.CHAT_CONFIG&&window.CHAT_CONFIG.clearCacheOnVersionUpdate),D.addEventListener(
"change",()=>{versionUpdateCachePreferenceSavePromise=saveVersionUpdateCachePreference(D.checked)})),
(Ui=get("version-update-reload"))==null||Ui.addEventListener("click",async()=>{var h;await versionUpdateCachePreferenceSavePromise.
catch(()=>{}),!!((h=get("version-update-clear-cache"))!=null&&h.checked)?await clearSiteCacheAndReload(
get("version-update-reload"),{scanFirst:!0}):location.reload()}),window.ConnectionMonitor&&(window.ConnectionMonitor.
setVersionChangeHandler(f=>{f&&f!==appVersion&&(localStorage.getItem("version_notified")||"")!==f&&(localStorage.
setItem("app_version",f),purgeCaches().then(()=>checkAndNotifyVersion(f)))}),window.ConnectionMonitor.
start(),window.addEventListener("online",()=>window.ConnectionMonitor.probeNow()),window.addEventListener(
"offline",()=>{window.ConnectionMonitor.cancelProbe(),window.ConnectionMonitor.setUnavailable("offli\
ne")}),window.addEventListener("focus",()=>window.ConnectionMonitor.probeNow()),document.addEventListener(
"visibilitychange",()=>{document.hidden||window.ConnectionMonitor.probeNow()}),window.addEventListener(
"pagehide",()=>window.ConnectionMonitor.stop())),applyCacheMode(useSwCache),botConfig&&botConfig.lock&&
botConfig.lock.active&&!isAdminUser&&showBotLockOverlay(botConfig.lock.message,botConfig.lock.remaining_seconds),
window.__turnstileApiLoaded&&window.initTurnstileWidget&&window.initTurnstileWidget(),botConfig&&botConfig.
globalEnabled&&botConfig.accountEnabled&&!isAdminUser){botConfig.turnstileVerified&&(botDetectionVerified=
!0);try{botTelemetry.start()}catch(f){console.error(f)}try{runBotDetectionGate()}catch(f){console.error(
f)}}else{const f=get("turnstile-container");f&&f.classList.add("hidden")}const q=l(f=>{if(!f)return"\
\u4E0D\u660E";const h=new Date(f);return Number.isNaN(h.getTime())?f:h.toLocaleString()},"formatSess\
ionTime"),N=l(f=>{const h=Array.isArray(f)?f:[],w=get("passkey-list"),v=get("passkey-count");if(v&&(v.
innerText=String(h.length)),!!w){if(!h.length){w.innerHTML='<div class="text-[11px] text-gray-500">\u767B\
\u9332\u6E08\u307F\u306E\u30D1\u30B9\u30AD\u30FC\u306F\u3042\u308A\u307E\u305B\u3093\u3002</div>';return}
w.innerHTML="",h.forEach((S,A)=>{const $=S&&S.id?String(S.id):"",T=document.createElement("div");T.className=
"bg-gray-800/60 border border-gray-700 rounded p-2 flex items-center justify-between gap-2";const P=document.
createElement("div");P.className="min-w-0";const F=document.createElement("div");F.className="text-x\
s text-gray-200 truncate",F.innerText=S&&S.name?String(S.name):`Security Key ${A+1}`;const H=document.
createElement("div");H.className="text-[10px] text-gray-500 mt-1",H.innerText=S&&S.created_at?`\u767B\u9332\u65E5\u6642:\
 ${q(S.created_at)}`:"\u767B\u9332\u65E5\u6642: \u4E0D\u660E",P.appendChild(F),P.appendChild(H),T.appendChild(
P);const V=document.createElement("button");V.type="button",V.className="bg-red-700 hover:bg-red-600\
 text-white px-2 py-1 rounded text-[10px] font-bold btn-hover shrink-0",V.innerText="\u524A\u9664",V.
disabled=!$,$&&(V.onclick=()=>window.removeWebAuthnCredential($)),T.appendChild(V),w.appendChild(T)})}},
"renderPasskeyList"),G=l(f=>{const h=get("session-list");if(h){if(!f||!f.length){h.innerHTML='<div c\
lass="text-xs text-gray-500">\u30A2\u30AF\u30C6\u30A3\u30D6\u306A\u30BB\u30C3\u30B7\u30E7\u30F3\u306F\u3042\u308A\u307E\u305B\u3093\u3002</div>';
return}h.innerHTML=f.map(w=>{const v=w.is_current?'<span class="text-[10px] bg-blue-600 text-white p\
x-1.5 py-0.5 rounded">\u73FE\u5728</span>':"",S=w.is_revoked?'<span class="text-[10px] bg-gray-700 t\
ext-gray-300 px-1.5 py-0.5 rounded">\u5931\u52B9</span>':"",A=!w.is_current&&!w.is_revoked?`<button \
data-session-id="${escapeHtml(w.id)}" class="session-revoke-btn bg-gray-700 hover:bg-gray-600 text-w\
hite px-3 py-1 rounded text-[11px] font-bold btn-hover">\u30ED\u30B0\u30A2\u30A6\u30C8</button>`:"",
$=(w.user_agent||"Unknown").slice(0,120),T=w.ip_address||"Unknown";return`<div class="ui-enter-item \
bg-gray-800/60 border border-gray-700 rounded p-3 flex items-center justify-between gap-3"><div clas\
s="min-w-0"><div class="flex items-center gap-2 mb-1">${v}${S}<div class="text-xs text-gray-200">${escapeHtml(
T)}</div></div><div class="text-[11px] text-gray-400 truncate">${escapeHtml($)}</div><div class="tex\
t-[10px] text-gray-500 mt-1">\u6700\u7D42\u30A2\u30AF\u30BB\u30B9: ${escapeHtml(q(w.last_seen_at))} \
/ \u4F5C\u6210: ${escapeHtml(q(w.created_at))}</div></div>${A}</div>`}).join(""),h.querySelectorAll(
".session-revoke-btn").forEach(w=>{w.onclick=async()=>{const v=w.getAttribute("data-session-id");if(!v||
!confirm("\u3053\u306E\u30BB\u30C3\u30B7\u30E7\u30F3\u3092\u30ED\u30B0\u30A2\u30A6\u30C8\u3057\u307E\u3059\u304B\uFF1F"))
return;const S=await apiFetch("/api/sessions/revoke",{method:"POST",headers:{"Content-Type":"applica\
tion/json"},body:JSON.stringify({id:v})});let A={};try{A=await S.json()}catch{}if(S.ok){if(A.logged_out){
location.href="/login";return}await J()}else showToast(A&&A.error||"\u30ED\u30B0\u30A2\u30A6\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}})}},"renderSessions"),J=l(async()=>{const f=get("session-list");f&&(f.innerHTML='<div c\
lass="text-xs text-gray-500">\u8AAD\u307F\u8FBC\u307F\u4E2D...</div>');const h=await apiFetch("/api/\
sessions");let w={};try{w=await h.json()}catch{}if(!h.ok){if(w&&w.error==="session_revoked"){location.
href="/login";return}f&&(f.innerHTML='<div class="text-xs text-red-400">\u30BB\u30C3\u30B7\u30E7\u30F3\u306E\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002</div>');
return}const v=(w.sessions||[]).filter(S=>!S.is_revoked);G(v)},"loadSessions"),W=l(()=>{const f=get(
"session-refresh-btn");f&&(f.onclick=()=>J());const h=get("session-revoke-others-btn");h&&(h.onclick=
async()=>{if(!confirm("\u73FE\u5728\u306E\u7AEF\u672B\u4EE5\u5916\u3092\u30ED\u30B0\u30A2\u30A6\u30C8\u3057\u307E\u3059\u304B\uFF1F"))
return;(await apiFetch("/api/sessions/revoke_others",{method:"POST"})).ok?await J():showToast("\u64CD\u4F5C\u306B\u5931\u6557\
\u3057\u307E\u3057\u305F","error",!0)});const w=get("session-revoke-all-btn");w&&(w.onclick=async()=>{
if(!confirm("\u5168\u30BB\u30C3\u30B7\u30E7\u30F3\u3092\u5F37\u5236\u30ED\u30B0\u30A2\u30A6\u30C8\u3057\u307E\u3059\u3002\u3088\u308D\u3057\u3044\u3067\u3059\u304B\uFF1F"))
return;(await apiFetch("/api/sessions/revoke_all",{method:"POST"})).ok?location.href="/login":showToast(
"\u64CD\u4F5C\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",!0)})},"bindSessionButtons");if(ensureUserSettingsSnapshot().
then(f=>{f&&(currentVisionModel=f.default_vision_model||"gemini-3-flash-preview"),applyChatDefaults(
f);try{loadMcpServers()}catch{}f&&f.theme_color&&applyThemeColor(f.theme_color,!0),f&&Object.prototype.
hasOwnProperty.call(f,"minimal_prompt_mode")&&f.minimal_prompt_mode?setMinimalPromptMode(!0):f&&Object.
prototype.hasOwnProperty.call(f,"compact_prompt_mode")&&setCompactPromptMode(!!f.compact_prompt_mode),
get("set-server-diagnostic-log-retention-hours")&&(get("set-server-diagnostic-log-retention-hours").
value=f.server_diagnostic_log_retention_hours||1),get("set-server-diagnostic-log")&&(get("set-server\
-diagnostic-log").checked=f.enable_server_diagnostic_log===!0),get("set-client-debug-log")&&syncClientDebugLogToggle(
f.enable_client_debug_log===!0,"settings sync"),f&&Object.prototype.hasOwnProperty.call(f,"show_head\
er_feedback_button")&&(get("set-header-feedback-button")&&(get("set-header-feedback-button").checked=
f.show_header_feedback_button===!0),typeof syncHeaderFeedbackButtonVisibility=="function"&&syncHeaderFeedbackButtonVisibility(
f.show_header_feedback_button===!0));const h=get("enable-sys-prompt");h&&f&&f.system_prompt&&String(
f.system_prompt).trim()&&(!h.disabled&&!f.default_enable_system_prompt&&!f.use_last_chat_settings&&(h.
checked=!0),U())}).catch(()=>{}),installAdminSidebarDebugObserver(),isAdminSidebarDebugEnabled())try{
nativeConsoleInfo(ADMIN_SIDEBAR_DEBUG_PREFIX,"enabled. Open the browser DevTools Console (F12). Afte\
r reproducing, run copyAdminSidebarDebug() and paste the result.")}catch{}snapshotSidebarHistory("pa\
ge-init"),loadThreads(),loadSkills(),typeof window.loadProjects=="function"&&window.loadProjects(),get(
"send-btn").onclick=()=>{isStopMode?stopGeneration():sendMessage()},get("new-chat-btn").onclick=()=>startNewChat(),
bindUploadButton(),bindThinkingEffortSync(),bindMinimalOptionsEvents();const Y=get("vision-model-cha\
nge-btn");Y&&(Y.onclick=()=>_openVisionModelSelector());const le=get("compression-format-only");le&&
(le.onchange=()=>{const f=le.checked,h=get("compression-max-size"),w=get("compression-max-dim");h&&(h.
disabled=f),w&&(w.disabled=f);const v=get("compression-size-wrap"),S=get("compression-dim-wrap");v&&
(v.style.opacity=f?"0.4":"1"),S&&(S.style.opacity=f?"0.4":"1")});const Q=l(()=>{const f=get("enable-\
temporary-chat");!f||f.dataset.bound==="1"||(f.dataset.bound="1",f.checked=!!temporaryChatEnabled,f.
onchange=async()=>{const h=temporaryChatEnabled;await applyTemporaryChatSetting(f.checked)||(setTemporaryChatUiState(
h),ensureTemporaryChatHeartbeat(!1))})},"bindTemporaryChatToggle");Q(),document.addEventListener("vi\
sibilitychange",()=>{document.visibilityState==="visible"&&ensureTemporaryChatHeartbeat(!0)}),window.
addEventListener("focus",()=>{ensureTemporaryChatHeartbeat(!0)}),window.addEventListener("beforeunlo\
ad",()=>{stopTemporaryChatHeartbeat(),stopCameraCaptureStream()});const ae=get("storage-usage-refres\
h");ae&&(ae.onclick=()=>loadStorageUsage());let ce=null;const we=l(()=>{const f=new Uint8Array(16);return window.
crypto.getRandomValues(f),Array.from(f,h=>h.toString(16).padStart(2,"0")).join("")},"createAccountTr\
ansferId"),me=l((f={})=>{const h=get("account-transfer-progress"),w=get("account-transfer-progress-b\
ar"),v=get("account-transfer-progress-percent"),S=get("account-transfer-progress-text"),A=get("accou\
nt-transfer-progress-detail"),$=Math.max(0,Math.min(100,Number(f.progress)||0));if(h&&h.classList.remove(
"hidden"),w&&(w.style.width=`${$}%`),v&&(v.textContent=`${Math.round($)}%`),S&&(S.textContent=f.message||
"\u51E6\u7406\u72B6\u6CC1\u3092\u78BA\u8A8D\u3057\u3066\u3044\u307E\u3059"),A){const P={queued:"\u9806\u756A\u5F85\u3061",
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
completed:"\u5B8C\u4E86",failed:"\u5931\u6557"};A.textContent=P[f.phase]||"\u51E6\u7406\u72B6\u6CC1\u3092\u78BA\u8A8D\u3057\u3066\u3044\u307E\u3059\u3002"}
const T=get("account-transfer-cancel-btn");T&&T.classList.toggle("hidden",["ready","completed","fail\
ed","cancelled","expired"].includes(f.phase))},"renderAccountTransferProgress"),ue=l(f=>{Oe&&(Oe.disabled=
!!f);const h=get("account-import-btn");h&&(h.disabled=!!f);const w=get("account-transfer-cancel-btn");
w&&(w.disabled=!f)},"setAccountTransferControls"),re=l((f={})=>{const h=get("account-export-ready"),
w=get("account-export-ready-text"),v=get("account-export-expiry"),S=get("account-export-download-btn"),
A=!!(f.available&&f.download_url);if(h&&h.classList.toggle("hidden",!A),!A){S&&S.removeAttribute("hr\
ef");return}const $=Math.max(0,Number(f.size_bytes)||0),T=$>=1024*1024*1024?`${($/(1024*1024*1024)).
toFixed(2)} GB`:`${($/(1024*1024)).toFixed(1)} MB`;if(w){const P=Number(f.unreadable_count)>0?`\uFF08\u8AAD\u53D6\u4E0D\u80FD\
 ${Number(f.unreadable_count)}\u4EF6\u3092\u5FA9\u65E7\u7528\u3068\u3057\u3066\u53CE\u9332\uFF09`:"";
w.textContent=`\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8ZIP\u3092\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9\u3067\u304D\u307E\u3059\uFF1A${T}${P}`}
if(v){const P=f.expires_at?new Date(f.expires_at):null;v.textContent=P&&!Number.isNaN(P.getTime())?`\
\u4FDD\u5B58\u671F\u9650\uFF1A${P.toLocaleString()}\uFF08\u671F\u9650\u5F8C\u306B\u81EA\u52D5\u524A\u9664\uFF09`:
"\u5B8C\u6210\u304B\u30891\u6642\u9593\u5F8C\u306B\u81EA\u52D5\u524A\u9664\u3055\u308C\u307E\u3059\u3002"}
S&&(S.href=f.download_url)},"renderAccountExportAvailability"),ge=l(async f=>{for(;ce===f&&!f.stopped;){
try{const h=await apiFetch(`/api/account/transfer/${f.id}`,manualSpinnerRequestOptions({cache:"no-st\
ore"})),w=await h.json().catch(()=>({}));if(h.ok&&(w.state!=="pending"&&me(w),["ready","completed","\
failed","cancelled","expired"].includes(w.state)))return w}catch{}await new Promise(h=>setTimeout(h,
700))}return null},"pollAccountTransfer"),_e=l((f,h,w=!0)=>{h&&(me(h),re(h),w&&h.state==="ready"?showToast(
h.message||"\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8ZIP\u306E\u6E96\u5099\u304C\u5B8C\u4E86\u3057\u307E\u3057\u305F",
Number(h.unreadable_count)>0?"warning":"success",Number(h.unreadable_count)>0):w&&h.state==="failed"&&
showToast(h.message||"\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0),Be(f))},"handleFinishedAccountExport"),fe=l(async()=>{try{const f=await apiFetch("/api/a\
ccount/export/latest",manualSpinnerRequestOptions({cache:"no-store"})),h=await f.json().catch(()=>({}));
if(!f.ok)return;if(re(h),h.state==="ready"){me(h);return}if(["failed","cancelled","expired"].includes(
h.state)){me(h);return}if(!["queued","running","cancelling"].includes(h.state)||!h.job_id||ce&&ce.id===
h.job_id||ce)return;const w={id:h.job_id,type:"export",stopped:!1,restored:!0};ce=w,ue(!0),me(h);const v=await ge(
w);v&&_e(w,v,!0)}catch{}},"refreshLatestAccountExport"),Be=l(f=>{ce===f&&(ce=null),f.stopped=!0,ue(!1)},
"finishAccountTransfer"),$e=get("account-transfer-cancel-btn");$e&&($e.onclick=async()=>{const f=ce;
if(!(!f||f.stopped)){f.cancelRequested=!0,$e.disabled=!0,me({progress:0,phase:"cancelling",message:"\
\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u3066\u3044\u307E\u3059"});try{await apiFetch(`/api/account/tra\
nsfer/${f.id}/cancel`,manualSpinnerRequestOptions({method:"POST"}))}catch{}f.controller&&f.controller.
abort(),me({progress:0,phase:"cancelled",message:"\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F"}),
f.type==="export"&&re({available:!1}),Be(f),showToast("\u51E6\u7406\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F",
"info")}});const Oe=get("account-export-btn");Oe&&(Oe.onclick=async()=>{if(ce)return;const f={id:we(),
type:"export",stopped:!1};ce=f,ue(!0),re({available:!1}),me({progress:0,phase:"queued",message:"\u30A8\u30AF\u30B9\u30DD\
\u30FC\u30C8\u3092\u53D7\u3051\u4ED8\u3051\u3066\u3044\u307E\u3059"});try{const h=await apiFetch("/a\
pi/account/export",manualSpinnerRequestOptions({method:"POST",headers:{"Content-Type":"application/j\
son"},body:JSON.stringify({job_id:f.id}),keepalive:!0})),w=await h.json().catch(()=>({}));if(h.status===
409&&w.error==="export_in_progress"&&w.job_id)f.id=w.job_id;else if(!h.ok)throw new Error(w.error===
"rate_limit"?"\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8\u56DE\u6570\u306E\u4E0A\u9650\u306B\u9054\u3057\u307E\u3057\u305F":
w.error||"\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8\u3092\u958B\u59CB\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F");
me({progress:0,phase:"queued",message:"\u30D0\u30C3\u30AF\u30B0\u30E9\u30A6\u30F3\u30C9\u3067\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8\u3057\u3066\u3044\u307E\u3059"});
const v=await ge(f);!f.cancelRequested&&v&&_e(f,v,!0)}catch(h){const w=h&&h.message?h.message:"\u30A8\u30AF\u30B9\u30DD\u30FC\
\u30C8\u3092\u958B\u59CB\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F";me({progress:0,phase:"fail\
ed",message:w}),showToast(w,"error",!0),Be(f)}});const Ue=get("account-export-download-btn");Ue&&Ue.
addEventListener("click",async f=>{const h=Ue.getAttribute("href");if(!(!h||h==="#")){f.preventDefault();
try{const w=await apiFetch("/api/account/export/latest",manualSpinnerRequestOptions({cache:"no-store"})),
v=await w.json().catch(()=>({}));w.ok&&v.available&&v.download_url?(Ue.href=v.download_url,window.location.
assign(v.download_url)):(re(v),me(v),showToast("\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8ZIP\u3092\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9\u3067\u304D\u307E\u305B\u3093\u3002\u6700\u65B0\u306E\u72B6\u614B\u3092\u78BA\u8A8D\u3057\u3066\u304F\u3060\u3055\u3044\u3002",
"warning",!0),fe())}catch{window.location.assign(h)}}}),ue(!1),fe();const se=get("import-files-grid"),
ve=get("import-files-info"),Ne=get("import-files-summary"),Ke=l(f=>{const h=Math.max(0,Number(f)||0);
return h>=1024*1024*1024?`${(h/(1024*1024*1024)).toFixed(2)} GB`:h>=1024*1024?`${(h/(1024*1024)).toFixed(
1)} MB`:h>=1024?`${Math.round(h/1024)} KB`:`${h} B`},"importFormatBytes");let Ce=null;const de=l(()=>{
if(!Ce)return;const f=Ce.files,h=Ce.selection;let w=0;f.forEach(A=>{h.has(A.archive_path)&&(w+=Number(
A.size_bytes)||0)});const v=Number(Ce.available_bytes)||0,S=w>v;Ne&&(Ne.textContent=`\u9078\u629E\u4E2D: ${Ke(
w)} / \u5229\u7528\u53EF\u80FD: ${Ke(v)}${S?" \uFF08\u5BB9\u91CF\u8D85\u904E\uFF09":""}`,Ne.classList.
toggle("text-red-300",S)),ve&&(ve.textContent=`${f.length} files`)},"updateImportFileSelectionUi"),ft=l(
()=>{if(!se||!Ce)return;se.innerHTML="";const f=Ce.files;if(!f.length){se.innerHTML='<div class="tex\
t-xs text-gray-500">\u30A4\u30F3\u30DD\u30FC\u30C8\u53EF\u80FD\u306A\u30D5\u30A1\u30A4\u30EB\u304C\u3042\u308A\u307E\u305B\u3093\u3002</div>',
de();return}f.forEach(h=>{const w=document.createElement("label"),v=Ce.selection.has(h.archive_path);
w.className=`relative bg-gray-800 border rounded flex items-center gap-2 p-2 cursor-pointer transiti\
on hover:border-blue-500 ${v?"border-blue-500":"border-gray-600"}`,w.innerHTML=`<input type="checkbo\
x" class="import-file-check accent-blue-500 w-4 h-4 shrink-0"${v?" checked":""}><div class="min-w-0 \
flex-1"><div class="text-xs text-gray-200 truncate" title="${escapeHtml(h.display_name)}">${escapeHtml(
h.display_name)}</div><div class="text-[10px] text-gray-500">${Ke(h.size_bytes)}</div></div>`;const S=w.
querySelector(".import-file-check");S.addEventListener("change",()=>{S.checked?Ce.selection.add(h.archive_path):
Ce.selection.delete(h.archive_path),w.classList.toggle("border-blue-500",S.checked),w.classList.toggle(
"border-gray-600",!S.checked),de()}),se.appendChild(w)}),de()},"renderImportFileItems"),Ye=l(f=>new Promise(
h=>{if(Ce={files:f.files||[],selection:new Set((f.files||[]).map(w=>w.archive_path)),available_bytes:f.
available_bytes,resolve:h},ft(),!get("import-files-modal")){h(null);return}showModal("import-files-m\
odal")}),"showImportFileSelection"),vt=l(f=>{if(hideModal("import-files-modal"),Ce){const h=Ce.resolve;
Ce=null,h(f)}},"closeImportFileSelection"),It=get("import-files-close");It&&(It.onclick=()=>vt(null));
const Ge=get("import-files-cancel");Ge&&(Ge.onclick=()=>vt(null));const rt=get("import-files-confirm");
rt&&(rt.onclick=()=>{if(!Ce)return;const f=Array.from(Ce.selection);vt(f.length?f.join(","):"__none_\
_")});const Qe=get("import-files-select-all");Qe&&(Qe.onclick=()=>{Ce&&(Ce.files.forEach(f=>Ce.selection.
add(f.archive_path)),ft())});const jt=get("import-files-none");jt&&(jt.onclick=()=>{Ce&&(Ce.selection.
clear(),ft())});const zt={system_prompt:"\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8",system_prompt_enabled:"\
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
\u5B66\u30B9\u30C6\u30C3\u30D7",prompt_cache_config:"PromptCache\u306E\u8A2D\u5B9A",temp_chat_timeout_seconds:"\
\u4E00\u6642\u30C1\u30E3\u30C3\u30C8\u306E\u6709\u52B9\u6642\u9593\uFF08\u79D2\uFF09",default_model:"\
\u65E2\u5B9A\u306E\u30E2\u30C7\u30EB",default_enable_search:"\u65E2\u5B9A: Search",default_gemini_free_tier:"\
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
Nt=l(f=>{if(f===!0)return"ON";if(f===!1)return"OFF";if(f==null||f==="")return"\u672A\u8A2D\u5B9A";const h=String(
f);return h.length>60?h.slice(0,60)+"\u2026":h},"formatAccountSettingValue");let Ve=null;const bt=l(
f=>{if(Ve){const h=Ve;Ve=null,hideModal("settings-confirmation-modal"),h(f)}},"resolveSettingsImport\
Confirmation"),We=l(f=>new Promise(h=>{if(!get("settings-confirmation-modal")){h(!0);return}Ve=h;const v=Array.
isArray(f&&f.settings_changes)?f.settings_changes:[],S=get("settings-confirmation-list");S&&(v.length?
S.innerHTML=v.map($=>{const T=zt[$.field]||$.field,P=Nt($.current),F=Nt($.incoming);return`<div clas\
s="rounded border border-gray-700 bg-gray-800/60 p-2">
                                <div class="text-xs font-bold text-gray-100">${escapeHtml(T)}</div>
                                <div class="text-[11px] text-gray-400 mt-1">\u73FE\u5728: ${escapeHtml(
P)}</div>
                                <div class="text-[11px] text-emerald-300">\u2192 ${escapeHtml(F)}</d\
iv>
                            </div>`}).join(""):S.innerHTML='<div class="text-xs text-gray-400">\u5909\u66F4\u3055\u308C\u308B\
\u8A2D\u5B9A\u306F\u3042\u308A\u307E\u305B\u3093\u3067\u3057\u305F\u3002</div>');const A=get("settin\
gs-confirmation-count");A&&(A.textContent=`${v.length}\u4EF6\u306E\u8A2D\u5B9A\u304C\u5909\u66F4\u3055\u308C\u307E\u3059`),
showModal("settings-confirmation-modal")}),"showSettingsImportConfirmation"),kt=get("settings-confir\
mation-modal");kt&&kt.addEventListener("click",f=>{f.target===kt&&bt(!1)});const lt=get("settings-co\
nfirmation-close");lt&&(lt.onclick=()=>bt(!1));const ut=get("settings-confirmation-cancel");ut&&(ut.
onclick=()=>bt(!1));const Rt=get("settings-confirmation-confirm");Rt&&(Rt.onclick=()=>bt(!0));const nn=get(
"account-import-btn"),Bt=get("account-import-inplace"),Ft=get("account-import-inplace-warning");if(Bt&&
Ft){const f=l(()=>Ft.classList.toggle("hidden",!Bt.checked),"syncInplaceWarn");Bt.addEventListener("\
change",f),f()}nn&&(nn.onclick=async()=>{const f=get("account-import-file"),h=f&&f.files?f.files[0]:
null,w=get("account-import-categories"),v=w?Array.from(w.querySelectorAll('input[type="checkbox"]:ch\
ecked')).map(K=>K.value):[],S=get("account-import-inplace"),A=!!(S&&S.checked),$=get("account-import\
-settings-bypass"),T=!!($&&$.checked);let P=!1;if(!h){showToast("\u30A4\u30F3\u30DD\u30FC\u30C8\u3059\u308BZIP\u30D5\u30A1\u30A4\u30EB\u3092\u9078\u629E\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}if(!v.length){showToast("\u30A4\u30F3\u30DD\u30FC\u30C8\u3059\u308B\u30C7\u30FC\u30BF\u30921\u3064\u4EE5\u4E0A\u9078\u629E\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}const F=w?Array.from(w.querySelectorAll('input[type="checkbox"]:checked')).map(K=>(K.
closest("label")&&K.closest("label").textContent||K.value).trim()):v;if(!confirm(`\u6B21\u306E\u30C7\u30FC\u30BF\u3092\u30A4\u30F3\u30DD\u30FC\u30C8\u3057\u307E\u3059\u3002\u65E2\u5B58\u30C7\
\u30FC\u30BF\u306F\u524A\u9664\u3055\u308C\u307E\u305B\u3093\u3002\u3059\u3067\u306B\u540C\u3058\u5185\u5BB9\u306E\u30C7\u30FC\u30BF\u304C\u3042\u308B\u5834\u5408\u306F\u30B9\u30AD\u30C3\u30D7\u3055\u308C\u307E\u3059\u3002

${F.join("\u3001")}${A?`
\u203B\u300C\u5143\u306E\u5834\u6240\u3078\u5FA9\u5143\u300D: \u3053\u306E\u30A2\u30AB\u30A6\u30F3\u30C8\u306E\u540C\u540D\u30D5\u30A1\u30A4\u30EB\u3092\u4E0A\u66F8\u304D\u3057\u307E\u3059`:
""}

\u7D9A\u884C\u3057\u307E\u3059\u304B\uFF1F`))return;const H={id:we(),type:"import",stopped:!1,controller:new AbortController};
ce=H,ue(!0),me({progress:0,phase:"uploading",message:"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u3092\u6E96\u5099\u3057\u3066\u3044\u307E\u3059"});
const V=get("account-import-result");let Z=Promise.resolve(null);try{const X=Math.max(1,Math.ceil(h.
size/10485760)),ne=await apiFetch("/api/account/import/upload/start",manualSpinnerRequestOptions({method:"\
POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({size:h.size}),signal:H.controller.
signal})),ee=await ne.json().catch(()=>({}));if(!ne.ok)throw new Error(ee.error||"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u3092\u958B\u59CB\u3067\u304D\u307E\u305B\u3093");
H.uploadId=ee.upload_id;const he=ee.chunk_size||10485760;let oe=0,be=0;const ye=l(async()=>{for(;;){
const Ee=be++;if(Ee>=X)return;const Se=h.slice(Ee*he,Math.min(h.size,(Ee+1)*he)),Xe=new FormData;Xe.
append("chunk",Se,h.name),Xe.append("index",String(Ee));const ot=await apiFetch(`/api/account/import\
/upload/${encodeURIComponent(H.uploadId)}/chunk`,manualSpinnerRequestOptions({method:"POST",body:Xe,
signal:H.controller.signal})),xt=await ot.json().catch(()=>({}));if(!ot.ok)throw new Error(xt.error||
"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u306B\u5931\u6557\u3057\u307E\u3057\u305F");oe++,me({progress:Math.
min(35,Math.round(oe/X*35)),phase:"uploading",message:`ZIP\u3092\u4E26\u5217\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u3057\u3066\u3044\u307E\u3059\uFF08${oe}\
/${X}\uFF09`}),window.ConnectionMonitor&&window.ConnectionMonitor.reportActivity()}},"uploadWorker");
let Re=!1;window.ConnectionMonitor&&(window.ConnectionMonitor.operationStarted(),Re=!0);try{await Promise.
all([ye(),ye(),ye()]);const Ee=await apiFetch(`/api/account/import/upload/${encodeURIComponent(H.uploadId)}\
/complete`,manualSpinnerRequestOptions({method:"POST",signal:H.controller.signal})),Se=await Ee.json().
catch(()=>({}));if(!Ee.ok)throw new Error(Se.error||"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u3092\u5B8C\u4E86\u3067\u304D\u307E\u305B\u3093");
me({progress:35,phase:"validating",message:"ZIP\u3092\u691C\u8A3C\u3057\u3066\u3044\u307E\u3059"})}finally{
Re&&window.ConnectionMonitor&&window.ConnectionMonitor.operationEnded()}let Je="",Ze=!1,at=0;const Lt=l(
async()=>{let Ee=!1;const Se=l(()=>{Ee||(Ee=!0,setTimeout(()=>{location.reload()},1100))},"scheduleR\
eload");try{const Xe=await apiFetch(CHAT_CONFIG.urls.handleSettingsQuery,{cache:"no-store"}),ot=await Xe.
json().catch(()=>null);if(!Xe.ok||!ot){Se();return}cacheUserSettings(ot);const xt=get("settings-moda\
l");if(xt&&xt.classList.contains("modal-open"))try{Gt(ot)}catch{}ot.theme_color&&applyThemeColor(ot.
theme_color,!0),Object.prototype.hasOwnProperty.call(ot,"minimal_prompt_mode")&&ot.minimal_prompt_mode?
setMinimalPromptMode(!0):Object.prototype.hasOwnProperty.call(ot,"compact_prompt_mode")&&setCompactPromptMode(
!!ot.compact_prompt_mode)}catch{}Se()},"refreshSettingsFormAfterImport"),Xt=l(Ee=>{const Se=Ee&&Ee.message||
"\u30A4\u30F3\u30DD\u30FC\u30C8\u304C\u5B8C\u4E86\u3057\u307E\u3057\u305F";V&&(V.textContent=`\u5B8C\u4E86: ${Se}`,
V.classList.remove("hidden","text-red-300"),V.classList.add("text-emerald-300")),me({progress:100,phase:"\
completed",message:Se}),showToast("\u9078\u629E\u3057\u305F\u30A2\u30AB\u30A6\u30F3\u30C8\u30C7\u30FC\u30BF\u3092\u30A4\u30F3\u30DD\u30FC\u30C8\u3057\u307E\u3057\u305F",
"success"),v.includes("chats")&&loadThreads(),v.includes("skills")&&loadSkills(),v.includes("project\
s")&&typeof window.loadProjects=="function"&&window.loadProjects(),v.includes("files")&&loadStorageUsage(),
(v.includes("settings")||v.includes("api_credentials"))&&Lt()},"finishImportSuccess"),Wt=l(async()=>{
try{const Se=await(await apiFetch(`/api/account/transfer/${H.id}`,manualSpinnerRequestOptions({cache:"\
no-store"}))).json().catch(()=>null);return Se&&Se.state?Se:null}catch{return null}},"fetchImportSta\
tus"),Yt=l(async()=>{const Ee=await Wt();if(!Ee)return{status:"unknown"};if(Ee.state==="completed")return Xt(
Ee),{status:"done"};if(["failed","cancelled","expired"].includes(Ee.state))throw new Error(Ee.message||
"\u30A4\u30F3\u30DD\u30FC\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F");if(Ee.state==="needs_sel\
ection"&&Array.isArray(Ee.files)){const Se=await Ye({files:Ee.files,available_bytes:Ee.available_bytes});
return Se===null?(me({progress:0,phase:"cancelled",message:"\u30D5\u30A1\u30A4\u30EB\u9078\u629E\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F"}),
H.uploadId&&apiFetch(`/api/account/import/upload/${encodeURIComponent(H.uploadId)}`,manualSpinnerRequestOptions(
{method:"DELETE"})).catch(()=>null),{status:"cancelled"}):(Je=Se,{status:"reselect"})}if(Ee.state===
"needs_settings_confirmation"&&Array.isArray(Ee.settings_changes))return await We({settings_changes:Ee.
settings_changes})?(P=!0,{status:"reselect"}):(me({progress:0,phase:"cancelled",message:"\u8A2D\u5B9A\u306E\u30A4\u30F3\u30DD\u30FC\u30C8\u3092\u30AD\u30E3\
\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F"}),H.uploadId&&apiFetch(`/api/account/import/upload/${encodeURIComponent(
H.uploadId)}`,manualSpinnerRequestOptions({method:"DELETE"})).catch(()=>null),{status:"cancelled"});
if(Ee.state==="running"){const Se=await Promise.race([Z.catch(()=>null),new Promise(Xe=>setTimeout(()=>Xe(
null),6e4))]);if(Se&&Se.state==="completed")return Xt(Se),{status:"done"};throw Se&&["failed","cance\
lled","expired"].includes(Se.state)?new Error(Se.message||"\u30A4\u30F3\u30DD\u30FC\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F"):
new Error("\u30A4\u30F3\u30DD\u30FC\u30C8\u51E6\u7406\u304C\u30B5\u30FC\u30D0\u30FC\u5074\u3067\u7D99\u7D9A\u4E2D\u3067\u3059\u3002\u3057\u3070\u3089\u304F\u3057\u3066\u304B\u3089\u30DA\u30FC\u30B8\u3092\u518D\u8AAD\u307F\u8FBC\u307F\u3057\u3066\u78BA\u8A8D\u3057\u3066\u304F\u3060\u3055\u3044")}
return{status:"unknown"}},"settleUnreadableImport");for(;!Ze;){H.stopped=!0,await Z.catch(()=>null),
H.stopped=!1,Z=ge(H);let Ee;try{Ee=await apiFetch("/api/account/import",manualSpinnerRequestOptions(
{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({upload_id:H.uploadId,
categories:v.join(","),job_id:H.id,selected_files:Je,restore_inplace:A,confirm_settings:P||T}),signal:H.
controller.signal}))}catch(xe){if(H.cancelRequested||xe&&xe.name==="AbortError")throw xe;const je=await Yt();
if(je.status==="done"){Ze=!0;break}if(je.status==="cancelled")return;if(je.status==="reselect")continue;
if(at<2){at++;continue}throw new Error("\u30A4\u30F3\u30DD\u30FC\u30C8\u5FDC\u7B54\u3092\u53D6\u5F97\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\u3002\u901A\u4FE1\u74B0\u5883\u3092\u3054\u78BA\u8A8D\u306E\u3046\u3048\u3001\u3082\u3046\u4E00\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044")}
let Se=null;try{Se=await Ee.json()}catch{Se=null}if(Se===null){const xe=await Yt();if(xe.status==="d\
one"){Ze=!0;break}if(xe.status==="cancelled")return;if(xe.status==="reselect")continue;if(Ee.ok)throw new Error(
"\u30A4\u30F3\u30DD\u30FC\u30C8\u7D50\u679C\u3092\u78BA\u8A8D\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\u3002\u30DA\u30FC\u30B8\u3092\u518D\u8AAD\u307F\u8FBC\u307F\u3057\u3066\u78BA\u8A8D\u3057\u3066\u304F\u3060\u3055\u3044");
if(at<2){at++;continue}throw new Error("\u30A4\u30F3\u30DD\u30FC\u30C8\u5FDC\u7B54\u3092\u53D6\u5F97\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\u3002\u901A\u4FE1\u74B0\u5883\u3092\u3054\u78BA\u8A8D\u306E\u3046\u3048\u3001\u3082\u3046\u4E00\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044")}
if(!Ee.ok&&Se.error==="storage_limit_files"&&Se.files){const xe=await Ye(Se);if(xe===null){me({progress:0,
phase:"cancelled",message:"\u30D5\u30A1\u30A4\u30EB\u9078\u629E\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F"}),
H.uploadId&&apiFetch(`/api/account/import/upload/${encodeURIComponent(H.uploadId)}`,manualSpinnerRequestOptions(
{method:"DELETE"})).catch(()=>null);return}Je=xe;continue}if(Se&&Se.status==="settings_confirmation"&&
Array.isArray(Se.settings_changes)){if(!await We(Se)){me({progress:0,phase:"cancelled",message:"\u8A2D\u5B9A\u306E\u30A4\
\u30F3\u30DD\u30FC\u30C8\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F"}),H.uploadId&&
apiFetch(`/api/account/import/upload/${encodeURIComponent(H.uploadId)}`,manualSpinnerRequestOptions(
{method:"DELETE"})).catch(()=>null);return}P=!0;continue}if(!Ee.ok)throw new Error(Se.error||"\u30A4\u30F3\u30DD\u30FC\u30C8\u306B\
\u5931\u6557\u3057\u307E\u3057\u305F");const Xe=Se.imported||{},ot=[`\u8A2D\u5B9A ${Xe.settings||0}\u4EF6`,
`API\u8A8D\u8A3C ${Xe.api_credentials||0}\u4EF6`,`\u30C1\u30E3\u30C3\u30C8 ${Xe.chats||0}\u4EF6`,`Sk\
ill ${Xe.skills||0}\u4EF6`,`\u30D5\u30A1\u30A4\u30EB ${Xe.files||0}\u4EF6`,`\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF ${Xe.
feedback||0}\u4EF6`,`\u8A3A\u65AD\u30C7\u30FC\u30BF ${Xe.diagnostics||0}\u4EF6`].join(" / "),xt=Se.duplicates||
{},bn={chats:"\u30C1\u30E3\u30C3\u30C8",skills:"Skill",files:"\u30D5\u30A1\u30A4\u30EB",feedback:"\u30D5\u30A3\
\u30FC\u30C9\u30D0\u30C3\u30AF",diagnostics:"\u8A3A\u65AD\u30C7\u30FC\u30BF"},en=[];for(const xe of Object.
keys(bn)){const je=Number(xt[xe])||0;je>0&&en.push(`${bn[xe]} ${je}\u4EF6`)}const Cn=en.length?`\uFF08\u91CD\u8907\u3092\
\u30B9\u30AD\u30C3\u30D7: ${en.join("\u3001")}\uFF09`:"";V&&(V.textContent=`\u5B8C\u4E86: ${ot}${Cn}`,
V.classList.remove("hidden","text-red-300"),V.classList.add("text-emerald-300")),me({progress:100,phase:"\
completed",message:"\u30A4\u30F3\u30DD\u30FC\u30C8\u304C\u5B8C\u4E86\u3057\u307E\u3057\u305F"}),showToast(
"\u9078\u629E\u3057\u305F\u30A2\u30AB\u30A6\u30F3\u30C8\u30C7\u30FC\u30BF\u3092\u30A4\u30F3\u30DD\u30FC\u30C8\u3057\u307E\u3057\u305F",
"success"),v.includes("chats")&&loadThreads(),v.includes("skills")&&loadSkills(),v.includes("project\
s")&&typeof window.loadProjects=="function"&&window.loadProjects(),v.includes("files")&&loadStorageUsage(),
(v.includes("settings")||v.includes("api_credentials"))&&Lt(),Ze=!0}}catch(K){if(H.uploadId&&apiFetch(
`/api/account/import/upload/${encodeURIComponent(H.uploadId)}`,manualSpinnerRequestOptions({method:"\
DELETE"})).catch(()=>null),H.cancelRequested||K&&K.name==="AbortError")return;const X=K&&K.message?K.
message:"",ne=X==="storage_limit_exceeded"?"\u30B9\u30C8\u30EC\u30FC\u30B8\u4E0A\u9650\u3092\u8D85\u3048\u308B\u305F\u3081\u30A4\u30F3\u30DD\u30FC\u30C8\u3067\u304D\u307E\u305B\u3093":
X||"\u30A4\u30F3\u30DD\u30FC\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F";me({progress:0,phase:"\
failed",message:ne}),V&&(V.textContent=ne,V.classList.remove("hidden","text-emerald-300"),V.classList.
add("text-red-300")),showToast(ne,"error",!0)}finally{H.stopped=!0,await Z.catch(()=>null),Be(H)}});
const Dt=get("account-dedupe-btn"),Ht=get("account-dedupe-result"),Vt=l((f,h=!1)=>{Ht&&(Ht.textContent=
f,Ht.classList.remove("hidden"),Ht.classList.toggle("text-red-300",!!h),Ht.classList.toggle("text-em\
erald-300",!h))},"showDedupeResult");Dt&&(Dt.onclick=async()=>{const f=l(async()=>{const h=await apiFetch(
"/api/account/dedupe/preview",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(
{})}),w=await h.json().catch(()=>null);if(!h.ok||!w)throw new Error(w&&w.error||"\u91CD\u8907\u30C7\u30FC\u30BF\u3092\u78BA\u8A8D\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F");
if(!w.has_duplicates){Vt("\u91CD\u8907\u30C7\u30FC\u30BF\u306F\u898B\u3064\u304B\u308A\u307E\u305B\u3093\u3067\u3057\u305F");
return}const v=[],S={chats:"\u30C1\u30E3\u30C3\u30C8",skills:"Skill",files:"\u30D5\u30A1\u30A4\u30EB",
feedback:"\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF",diagnostics:"\u8A3A\u65AD\u30C7\u30FC\u30BF"};
for(const H of["chats","skills","files","feedback","diagnostics"]){const V=Number(w.duplicates&&w.duplicates[H])||
0;V>0&&v.push(`${S[H]} ${V}\u4EF6`)}const A=Number(w.kept_referenced_files)>0?`
\u203B\u30C1\u30E3\u30C3\u30C8\u304B\u3089\u53C2\u7167\u3055\u308C\u3066\u3044\u308B\u305F\u3081\u3001\u30D5\u30A1\u30A4\u30EB ${w.
kept_referenced_files}\u4EF6\u306F\u524A\u9664\u305B\u305A\u6B8B\u3057\u307E\u3059\u3002`:"";if(!confirm(
`\u91CD\u8907\u30C7\u30FC\u30BF\u304C ${w.total}\u4EF6 \u898B\u3064\u304B\u308A\u307E\u3057\u305F\u3002

${v.join("\u3001")}${A}

\u540C\u3058\u5185\u5BB9\u306E\u30C7\u30FC\u30BF\u306F\u6700\u3082\u53E4\u30441\u4EF6\u3092\u6B8B\u3057\u3066\u524A\u9664\u3057\u307E\u3059\u3002\u7D9A\u884C\u3057\u307E\u3059\u304B\uFF1F`))
return;const $=await apiFetch("/api/account/dedupe/execute",{method:"POST",headers:{"Content-Type":"\
application/json"},body:JSON.stringify({})}),T=await $.json().catch(()=>null);if(!$.ok||!T)throw new Error(
T&&T.error||"\u91CD\u8907\u30C7\u30FC\u30BF\u306E\u4FEE\u5FA9\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
const P=[];for(const H of["chats","skills","files","feedback","diagnostics"]){const V=Number(T.removed&&
T.removed[H])||0;V>0&&P.push(`${S[H]} ${V}\u4EF6`)}const F=Number(T.kept_referenced_files)>0?`\uFF08\u53C2\u7167\u306E\u305F\u3081\
\u6B8B\u3057\u305F\u30D5\u30A1\u30A4\u30EB ${T.kept_referenced_files}\u4EF6\uFF09`:"";Vt(`\u91CD\u8907\u30C7\u30FC\u30BF\u3092\u4FEE\u5FA9\u3057\u307E\
\u3057\u305F: ${P.join("\u3001")||"0\u4EF6"}${F}`),loadThreads(),loadSkills(),loadStorageUsage()},"r\
un");if(!Dt.disabled){Dt.disabled=!0,Vt("\u91CD\u8907\u30C7\u30FC\u30BF\u3092\u78BA\u8A8D\u3057\u3066\u3044\u307E\u3059...");
try{await f()}catch(h){Vt(h&&h.message||"\u91CD\u8907\u30C7\u30FC\u30BF\u306E\u4FEE\u5FA9\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
!0)}finally{Dt.disabled=!1}}});const sn=get("site-cache-usage-refresh");sn&&(sn.onclick=()=>loadSiteCacheUsage());
const Qt=get("clear-site-cache-btn");Qt&&(Qt.onclick=async()=>{confirm(`\u30B5\u30A4\u30C8\u30AD\u30E3\u30C3\u30B7\u30E5\u3092\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F
Cookie \u306F\u524A\u9664\u3055\u308C\u307E\u305B\u3093\u3002`)&&await clearSiteCacheAndReload(Qt)});
const St=get("enc-scan-result"),ie=l(async(f=null)=>{St&&(St.textContent="\u30B9\u30AD\u30E3\u30F3\u4E2D...");
let h="/api/encryption_scan";f&&(h+=`?thread_id=${encodeURIComponent(f)}`);try{const w=await apiFetch(
h,{cache:"no-store"}),v=await w.json();if(!w.ok){St&&(St.textContent=v.error||"\u5931\u6557\u3057\u307E\u3057\u305F");
return}const S=v.total||0,A=v.encrypted||0,$=v.unencrypted||0;let T=`Total: ${S} / Encrypted: ${A} /\
 Plain: ${$}`;if(v.samples&&v.samples.length){const P=v.samples.slice(0,8).map(F=>{const H=F.timestamp?
new Date(F.timestamp).toLocaleString():"";return`#${F.id} (${F.role||""}) ${H}`}).join(" / ");T+=`<d\
iv class="text-[10px] text-gray-400 mt-1">\u4F8B: ${P}</div>`}St&&(St.innerHTML=T)}catch{St&&(St.textContent=
"\u5931\u6557\u3057\u307E\u3057\u305F")}},"runEncScan"),ke=get("enc-scan-all");ke&&(ke.onclick=()=>ie(
null));const qe=get("enc-scan-thread");qe&&(qe.onclick=()=>currentThreadId?ie(currentThreadId):showToast(
"\u30B9\u30EC\u30C3\u30C9\u304C\u3042\u308A\u307E\u305B\u3093","error",!0));const Fe=get("admin-enc-\
list");let ht=null,yt=!1;const _t=l(f=>!f||!f.length?null:f.some(h=>!!h.is_encrypted),"computeThread\
EncryptedFromMessages"),ct=l(()=>{ht=_t(allMessages)},"refreshCurrentThreadEncStateFromMessages"),Ct=l(
async(f,h,{confirmPrompt:w=!0,reloadCurrent:v=!0}={})=>{if(!f)return showToast("\u30C1\u30E3\u30C3\u30C8\u304C\u3042\u308A\u307E\u305B\u3093",
"error",!0),!1;const S=h?"\u518D\u6697\u53F7\u5316":"\u5FA9\u53F7\u5316";if(w&&!confirm(`\u3053\u306E\u30C1\u30E3\u30C3\u30C8\u3092${S}\
\u3057\u307E\u3059\u304B\uFF1F`))return!1;yt=!0;try{const A=await apiFetch(`/api/admin/threads/${encodeURIComponent(
f)}/encryption`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({enable:h})}),
$=await A.json().catch(()=>({}));return A.ok?(showToast(`${S}\u3057\u307E\u3057\u305F\uFF08${$.changed||
0}\u4EF6\u3092\u5909\u63DB\uFF09`,"success"),ht=!!h,v&&currentThreadId&&String(currentThreadId)===String(
f)&&await loadMessages(currentThreadId,{preserveDraft:!0,silent:!0,skipHistory:!0}),Fe&&await et(),!0):
(showToast($.error||`${S}\u306B\u5931\u6557\u3057\u307E\u3057\u305F`,"error",!0),!1)}catch{return showToast(
`${S}\u306B\u5931\u6557\u3057\u307E\u3057\u305F`,"error",!0),!1}finally{yt=!1}},"setAdminThreadEncry\
ption"),mt=l(f=>{if(!Fe)return;const h=f.threads||[];if(!h.length){Fe.innerHTML='<div class="text-[1\
1px] text-gray-400">\u30C1\u30E3\u30C3\u30C8\u304C\u3042\u308A\u307E\u305B\u3093\u3002</div>';return}
Fe.innerHTML=h.map(w=>{const v=w.encrypted_count>0?"enc":"plain",S=v==="enc"?"\u5FA9\u53F7\u5316":"\u518D\
\u6697\u53F7\u5316",A=v==="enc"?"bg-amber-600 hover:bg-amber-500":"bg-cyan-700 hover:bg-cyan-600",$=w.
updated_at?new Date(w.updated_at).toLocaleString():"",T=escapeHtml(String(w.thread_id)),P=currentThreadId&&
String(currentThreadId)===String(w.thread_id);return`<div class="flex items-center gap-2 bg-gray-800\
/60 border border-gray-700 rounded p-2">
                        <div class="flex-1 min-w-0">
                            <div class="font-bold text-gray-200 truncate" title="${escapeHtml(w.title||
"")}">${escapeHtml(w.title||"(\u7121\u984C)")}${P?' <span class="text-[10px] text-cyan-300 font-norm\
al">\uFF08\u8868\u793A\u4E2D\uFF09</span>':""}</div>
                            <div class="text-[10px] text-gray-500">${$} / \u30E1\u30C3\u30BB\u30FC\u30B8: ${w.
message_count} / \u6697\u53F7\u5316: ${w.encrypted_count}</div>
                        </div>
                        <button type="button" class="admin-enc-open bg-gray-700 hover:bg-gray-600 te\
xt-white px-2 py-1 rounded shrink-0" data-id="${T}" title="\u3053\u306E\u30C1\u30E3\u30C3\u30C8\u3092\u958B\u304F"><i class="fas fa-external-link\
-alt mr-1"></i>\u958B\u304F</button>
                        <button type="button" class="admin-enc-toggle ${A} text-white px-2 py-1 roun\
ded shrink-0" data-id="${T}" data-enable="${v==="enc"?"0":"1"}" data-progress-expected-slow="true">${S}\
</button>
                    </div>`}).join("")},"renderAdminEncThreads"),et=l(async()=>{if(Fe){Fe.innerHTML=
'<div class="text-[11px] text-gray-400"><i class="fas fa-spinner fa-spin mr-1"></i>\u8AAD\u307F\u8FBC\u307F\u4E2D...</div>';
try{const f=await apiFetch("/api/admin/threads",{cache:"no-store"}),h=await f.json().catch(()=>({}));
if(!f.ok){Fe.innerHTML=`<div class="text-[11px] text-red-400">${escapeHtml(h.error||"\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F")}\
</div>`;return}if(mt(h),currentThreadId&&Array.isArray(h.threads)){const w=h.threads.find(v=>String(
v.thread_id)===String(currentThreadId));w&&(ht=!!w.encrypted)}}catch{Fe.innerHTML='<div class="text-\
[11px] text-red-400">\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F</div>'}}},"l\
oadAdminEncThreads");get("admin-enc-load")&&(get("admin-enc-load").onclick=()=>et()),window.__loadAdminEncThreads=
et,window.__refreshAdminThreadEncState=ct,window.__setAdminThreadEncryption=Ct;const Kt=get("encrypt\
ion-status-admin-toggle");Kt&&Kt.addEventListener("click",f=>{f.preventDefault(),typeof toggleThreadEncryptionFromModal==
"function"&&toggleThreadEncryptionFromModal()}),Fe&&(Fe.onclick=async f=>{const h=f.target.closest("\
.admin-enc-open");if(h){f.preventDefault();const T=h.getAttribute("data-id");if(!T)return;typeof Ie==
"function"?Ie():typeof hideModal=="function"&&hideModal("settings-modal");try{await loadMessages(T)}catch{
showToast("\u30C1\u30E3\u30C3\u30C8\u3092\u958B\u3051\u307E\u305B\u3093\u3067\u3057\u305F","error",!0)}
return}const w=f.target.closest(".admin-enc-toggle");if(!w||yt)return;const v=w.getAttribute("data-i\
d"),S=w.getAttribute("data-enable")==="1";if(!confirm(`\u3053\u306E\u30C1\u30E3\u30C3\u30C8\u3092${S?
"\u518D\u6697\u53F7\u5316":"\u5FA9\u53F7\u5316"}\u3057\u307E\u3059\u304B\uFF1F`))return;w.disabled=!0;
const $=w.textContent;w.textContent="\u51E6\u7406\u4E2D...";try{await Ct(v,S,{confirmPrompt:!1,reloadCurrent:!0})}finally{
w.disabled=!1,w.textContent=$,await et()}}),get("file-input").onchange=f=>{const h=Array.from(f.target.
files||[]);f.target.value="",h.length&&handleFiles(h)},get("photo-input")&&(get("photo-input").onchange=
f=>{const h=Array.from(f.target.files||[]);f.target.value="",h.length&&handleFiles(h)});const un=l(f=>{
const h=get("ban-appeal-list");if(h){if(!f||!f.length){h.innerHTML='<div class="text-[11px] text-gra\
y-500">\u73FE\u5728\u3001\u7533\u3057\u7ACB\u3066\u306F\u3042\u308A\u307E\u305B\u3093\u3002</div>';return}
h.innerHTML=f.map(w=>{const v=w.status||"new",S=w.admin_read_at?'<span class="text-[10px] text-gray-\
500 ml-2">\u65E2\u8AAD</span>':'<span class="text-[10px] text-yellow-300 ml-2">\u672A\u8AAD</span>',
A=w.created_at?new Date(w.created_at).toLocaleString():"",$=w.replied_at?new Date(w.replied_at).toLocaleString():
"",T=w.admin_reply||"";return`
                        <div class="border border-gray-700/70 rounded p-2 bg-gray-900/60" data-appea\
l-id="${w.id}">
                            <div class="flex items-center justify-between">
                                <div class="text-xs text-blue-200 font-bold">${escapeHtml(w.username||
"")}${S}</div>
                                <div class="text-[10px] text-gray-500">${escapeHtml(A)}</div>
                            </div>
                            <div class="text-[11px] text-gray-400 mt-1">Status: ${escapeHtml(v)}</di\
v>
                            <div class="text-xs text-gray-200 mt-2 whitespace-pre-wrap">${escapeHtml(
w.message||"")}</div>
                            <div class="text-[10px] text-gray-500 mt-2">BAN\u7406\u7531: ${escapeHtml(
w.ban_reason||"N/A")}</div>
                            ${w.evidence?`<details class="mt-2"><summary class="text-[10px] text-cya\
n-300 cursor-pointer">\u4E0D\u5BE9\u306A\u5C65\u6B74\uFF08\u8A18\u9332\uFF09\u3092\u8868\u793A</summary><pre class="mt-1 text-[10px] text-gray-300 whitespace-pr\
e-wrap bg-gray-950/70 border border-gray-700 rounded p-2 max-h-60 overflow-auto">${escapeHtml(w.evidence)}\
</pre></details>`:""}
                            <div class="mt-3">
                                <label class="text-[10px] text-gray-400">\u7BA1\u7406\u8005\u8FD4\u4FE1</label>
                                <textarea class="ban-appeal-reply w-full mt-1 bg-gray-800 border bor\
der-gray-700 rounded px-2 py-1 text-[11px] text-gray-100" rows="3" placeholder="\u8FD4\u4FE1\u5185\u5BB9">${escapeHtml(
T)}</textarea>
                                ${T?`<div class="text-[10px] text-gray-500 mt-1">\u8FD4\u4FE1\u65E5\u6642: ${escapeHtml(
$)}</div>`:""}
                            </div>
                            <div class="mt-2 flex flex-wrap gap-2">
                                <button class="ban-appeal-mark text-[10px] px-2 py-1 bg-gray-700 hov\
er:bg-gray-600 rounded" data-id="${w.id}">\u65E2\u8AAD</button>
                                <button class="ban-appeal-status text-[10px] px-2 py-1 bg-blue-700 h\
over:bg-blue-600 rounded" data-id="${w.id}" data-status="in_review">\u5BFE\u5FDC\u4E2D</button>
                                <button class="ban-appeal-status text-[10px] px-2 py-1 bg-green-700 \
hover:bg-green-600 rounded" data-id="${w.id}" data-status="resolved">\u5B8C\u4E86</button>
                                <button class="ban-appeal-status text-[10px] px-2 py-1 bg-red-700 ho\
ver:bg-red-600 rounded" data-id="${w.id}" data-status="rejected">\u5374\u4E0B</button>
                                <button class="ban-appeal-reply-send text-[10px] px-2 py-1 bg-sky-70\
0 hover:bg-sky-600 rounded" data-id="${w.id}">\u8FD4\u4FE1\u9001\u4FE1</button>
                                <button class="ban-appeal-block text-[10px] px-2 py-1 bg-rose-700 ho\
ver:bg-rose-600 rounded" data-id="${w.id}">\u7533\u3057\u7ACB\u3066\u30D6\u30ED\u30C3\u30AF</button>
                            </div>
                        </div>
                    `}).join("")}},"renderBanAppeals"),qt=l(async(f=!1)=>{if(!isAdminUser)return;const h=get(
"ban-appeal-count");if(h)try{const w=await apiFetch("/api/ban/appeals/summary",{cache:"no-store"});if(!w.
ok)return;const S=(await w.json()).unread_count||0;h.textContent=String(S),f&&S>0&&showToast(`BAN\u7570\u8B70\u7533\
\u3057\u7ACB\u3066\u304C${S}\u4EF6\u3042\u308A\u307E\u3059\u3002`,"success")}catch{}},"refreshBanApp\
ealSummary"),Ut=l(async()=>{if(!isAdminUser)return;const f=get("ban-appeal-list");if(f){f.innerHTML=
'<div class="text-[11px] text-gray-500">\u8AAD\u307F\u8FBC\u307F\u4E2D...</div>';try{const h=await apiFetch(
"/api/ban/appeals?limit=80",{cache:"no-store"});if(!h.ok)return;const w=await h.json();un(w.items||[]),
await qt(!1)}catch{}}},"loadBanAppeals"),Te=l(async(f=null)=>{if(!isAdminUser)return;const h=f?{ids:f}:
{all:!0};try{(await apiFetch("/api/ban/appeals/mark_read",{method:"POST",headers:{"Content-Type":"ap\
plication/json"},body:JSON.stringify(h)})).ok&&await Ut()}catch{}},"markBanAppealsRead"),ze=l(async f=>{
if(isAdminUser)try{(await apiFetch("/api/ban/appeals/update",{method:"POST",headers:{"Content-Type":"\
application/json"},body:JSON.stringify(f)})).ok&&await Ut()}catch{}},"updateBanAppealStatus"),st=l(()=>{
const f=get("tab-general");if(!f||get("temp-chat-settings-card"))return;const h=document.createElement(
"div");h.id="temp-chat-settings-card",h.className="settings-card",h.innerHTML=`
                    <h3 class="settings-card-title">\u4E00\u6642\u30C1\u30E3\u30C3\u30C8</h3>
                    <div class="space-y-3 text-xs text-gray-300">
                        <label class="text-xs text-gray-500 block">\u5207\u65AD\u30BF\u30A4\u30E0\u30A2\u30A6\u30C8\uFF08\u79D2\uFF09</label>
                        <input id="set-temp-chat-timeout-seconds" type="number" min="${TEMP_CHAT_TIMEOUT_MIN_SECONDS}\
" max="${TEMP_CHAT_TIMEOUT_MAX_SECONDS}" step="1" class="w-28 bg-gray-800 border border-gray-600 rou\
nded px-2 py-1 text-xs text-white">
                        <div class="text-[10px] text-gray-500">\u4E00\u6642\u30C1\u30E3\u30C3\u30C8\u3067\u30DA\u30FC\u30B8\u306E\u8868\u793A/\u63A5\u7D9A\u304C\u9014\u5207\u308C\u305F\u72B6\u614B\u304C\u3053\u306E\u79D2\u6570\u3092\u8D85\u3048\u308B\u3068\u3001\u81EA\u52D5\u524A\
\u9664\u3055\u308C\u307E\u3059\u3002</div>
                    </div>
                `,f.appendChild(h)},"ensureTemporaryChatSettingsCard"),Ot=l(()=>{const f=get("set-st\
t-model");if(!f||get("set-llm-transcribe-prompt"))return;const h=f.closest(".space-y-2");if(!h)return;
const w=document.createElement("div");w.className="pt-2 border-t border-gray-700/60",w.innerHTML=`
                    <label class="text-xs text-gray-500 block">LLM\u6587\u5B57\u8D77\u3053\u3057\u30D7\u30ED\u30F3\u30D7\u30C8\uFF08LLM\u65B9\u5F0F\uFF09</label>
                    <textarea id="set-llm-transcribe-prompt" class="w-full h-24 bg-gray-800 border b\
order-gray-600 rounded px-2 py-2 text-xs text-white mt-1" placeholder=""></textarea>
                    <div class="flex items-center gap-2 mt-2">
                        <button type="button" id="reset-llm-transcribe-prompt" class="bg-gray-700 ho\
ver:bg-gray-600 text-white px-2 py-1 rounded text-[10px] font-bold btn-hover">\u65E2\u5B9A\u306B\u623B\u3059</button>
                        <div class="text-[10px] text-gray-500">LLM\u65B9\u5F0F\u306E\u30DE\u30A4\u30AF\u6587\u5B57\u8D77\u3053\u3057\u6642\u306E\u307F\u4F7F\u7528\u3002\u7A7A\u6B04\u3067\u4FDD\u5B58\u3059\u308B\u3068\u65E2\u5B9A\u6587\u9762\u3092\u4F7F\u3044\u307E\u3059\
\uFF08\u7121\u97F3\u6642\u306E\u5B89\u5168\u30AC\u30FC\u30C9\u306F\u5225\u9014\u81EA\u52D5\u4ED8\u4E0E\uFF09\u3002</div>
                    </div>
                `,h.appendChild(w);const v=get("reset-llm-transcribe-prompt");v&&(v.onclick=()=>{const S=get(
"set-llm-transcribe-prompt");S&&(S.value=""),showToast("LLM\u6587\u5B57\u8D77\u3053\u3057\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u65E2\u5B9A\u5024\u306B\u623B\u3057\u307E\u3057\u305F\uFF08\u4FDD\u5B58\u3057\u3066\u304F\u3060\u3055\u3044\uFF09",
"success")})},"ensureLlmTranscribePromptSettingsUi"),Pe=[{key:"python",label:"Python \u5B9F\u884C\u6848\u5185"},
{key:"deepseek_python",label:"DeepSeek Python\uFF08\u30C4\u30FC\u30EB\u5B9F\u884C\uFF09"},{key:"gemi\
ni_code_execution",label:"Gemini \u30B3\u30FC\u30C9\u5B9F\u884C\uFF08\u30B5\u30F3\u30C9\u30DC\u30C3\u30AF\u30B9\u306E\u5B9F\u884C\u6642\u9593\u5236\u9650\uFF09"},
{key:"python_file_creation",label:"Python + \u30D5\u30A1\u30A4\u30EB\u4F5C\u6210\uFF08Gemini \u30B3\u30FC\u30C9\u5B9F\u884C\u6642\uFF09"},
{key:"gemini_local_python",label:"Gemini \u97F3\u58F0/\u52D5\u753B/PDF/DOCX + Python\uFF08\u30ED\u30FC\u30AB\u30EB\u5B9F\u884C\uFF09"},
{key:"grok_search",label:"Search\u88DC\u52A9\uFF08Grok\uFF09"},{key:"openai_search",label:"Search\u88DC\u52A9\uFF08\
OpenAI/xAI Responses\uFF09"},{key:"marker",label:"Marker\u7DE8\u96C6\u6642"},{key:"attachment_names",
label:"\u6DFB\u4ED8\u30D5\u30A1\u30A4\u30EB\u540D\uFF08LLM\u5165\u529B\u6642\uFF09",hint:"\u5229\u7528\u53EF\u80FD\u5909\u6570: {{\
attachment_names}} / {{attachment_count}}"},{key:"quote_source",label:"\u5F15\u7528\u5143\uFF08\u5F15\u7528\u3057\u3066\u9001\u4FE1\u6642\uFF09",
hint:"\u5229\u7528\u53EF\u80FD\u5909\u6570: {{quote_source}}\uFF08\u5F15\u7528\u5143\u306E\u767A\u8A00\u8005\u3068\u4F1A\u8A71\u5185\u306E\u756A\u53F7\u304C\u5165\u308A\u307E\u3059\uFF09"},
{key:"mathjax",label:"MathJax\uFF08LaTeX\u6570\u5F0F\uFF09"},{key:"mathcalc",label:"\u7B46\u7B97\u30FB\u7E26\u66F8\u304D\u8A08\u7B97\u56F3\uFF08mathca\
lc\uFF09"},{key:"image_analysis",label:"\u753B\u50CF\u89E3\u6790\uFF08Vision Model\u6307\u793A\u6587\uFF09"},
{key:"nano_banana_segmentation",label:"Nano Banana 3 \u7269\u4F53\u30BB\u30B0\u30E1\u30F3\u30C6\u30FC\u30B7\u30E7\u30F3"},
{key:"nano_banana_layer_decomposition",label:"Nano Banana 3 \u30EC\u30A4\u30E4\u30FC\u5206\u89E3"},{
key:"nano_banana_instance_segmentation",label:"Nano Banana 3 \u30A4\u30F3\u30B9\u30BF\u30F3\u30B9\u30BB\u30B0\u30E1\u30F3\u30C6\u30FC\u30B7\u30E7\u30F3"},
{key:"nano_banana_depth_map",label:"Nano Banana 3 \u6DF1\u5EA6\u30DE\u30C3\u30D7"},{key:"nano_banana\
_normal_map",label:"Nano Banana 3 \u6CD5\u7DDA\u30DE\u30C3\u30D7"},{key:"mcp",label:"MCP\uFF08\u5916\u90E8\u30C4\u30FC\u30EB\u63A5\u7D9A\uFF09",
hint:"\u5229\u7528\u53EF\u80FD\u5909\u6570: {{mcp_tools}}\uFF08\u63A5\u7D9A\u4E2D\u306EMCP\u30C4\u30FC\u30EB\u4E00\u89A7\u304C\u5165\u308A\u307E\u3059\uFF09",
barLocked:!0,barLabel:"MCP"},{key:"skills",label:"Skills\uFF08\u4FDD\u5B58\u3057\u305F\u6307\u793A\u306E\u5229\u7528\uFF09",
hint:"\u5229\u7528\u53EF\u80FD\u5909\u6570: {{skills}} / {{skill_count}}",barLocked:!0,barLabel:"Ski\
lls"},{key:"project_files",label:"\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8\u5171\u6709\u30D5\u30A1\u30A4\u30EB\uFF08\u53C2\u7167\u6848\u5185\uFF09",
hint:"\u5229\u7528\u53EF\u80FD\u5909\u6570: {{project_name}} / {{project_files}} / {{project_file_count}}"},
{key:"gpt_live_translate",label:"GPT-Live \u540C\u6642\u901A\u8A33\uFF08\u8A71\u3057\u306A\u304C\u3089\u7FFB\u8A33\uFF09",
hint:"\u5229\u7528\u53EF\u80FD\u5909\u6570: {{target_language}}\uFF08\u9078\u629E\u3057\u305F\u7FFB\u8A33\u5148\u8A00\u8A9E\u540D\u304C\u5165\u308A\u307E\u3059\uFF09"},
{key:"math_steps_current_step",label:"\u6570\u5B66\u30B9\u30C6\u30C3\u30D7\uFF08\u8868\u793A\u4E2D\u306E\u30B9\u30C6\u30C3\u30D7\uFF09",
hint:"\u5229\u7528\u53EF\u80FD\u5909\u6570: {{step_label}} / {{step_content}}"}];window.buildAutoSystemPromptRows=
(f,h=!1)=>{const w=h?"w-full h-14 bg-gray-950 border border-gray-700 rounded p-2 text-[11px] text-gr\
ay-200":"w-full h-20 bg-gray-950 border border-gray-700 rounded p-2 text-xs text-gray-200";return Pe.
map(v=>{const S=v.barLocked===!0,A=v.barLabel||"MCP",$=S?`<div class="text-[10px] text-cyan-300/70 m\
t-1">\u3053\u306E\u9805\u76EE\u306E\u30AA\u30F3\u30FB\u30AA\u30D5\u306F\u30D7\u30ED\u30F3\u30D7\u30C8\u30D0\u30FC\u306E${A}\
\u30B9\u30A4\u30C3\u30C1\u306B\u9023\u52D5\u3057\u307E\u3059\uFF08\u30AA\u30D5\u6642\u306F\u6848\u5185\u6587\u306E\u6CE8\u5165\u3068\u30C4\u30FC\u30EB\u4ED8\u4E0E\u81EA\u4F53\u304C\u7121\u52B9\uFF09\u3002\u6587\u9762\u306F\u7DE8\u96C6\u3067\u304D\u307E\u3059\u3002</div>`:
"",T=S?`<input type="checkbox" id="${f}-auto-sys-${v.key}-enabled" class="accent-yellow-500 w-3 h-3"\
 disabled>`:`<input type="checkbox" id="${f}-auto-sys-${v.key}-enabled" class="accent-yellow-500 w-3\
 h-3">`;return`
                    <div class="rounded border border-gray-700 p-2 bg-gray-950/40">
                        <div class="flex items-center justify-between mb-1">
                            <div class="text-[11px] text-gray-300">${v.label}</div>
                            <label class="flex items-center gap-1 text-[10px] text-gray-500" ${S?`ti\
tle="\u30D7\u30ED\u30F3\u30D7\u30C8\u30D0\u30FC\u306E${A}\u30B9\u30A4\u30C3\u30C1\u306B\u9023\u52D5\u3057\u307E\u3059"`:
""}>
                                ${T}
                                <span>\u9069\u7528</span>
                            </label>
                        </div>
                        <textarea id="${f}-auto-sys-${v.key}-text" class="${w}" placeholder="\u81EA\u52D5\u6CE8\u5165\u6587\u8A00"\
></textarea>
                        ${v.hint?`<div class="text-[10px] text-gray-500 mt-1">${v.hint}</div>`:""}
                        ${$}
                    </div>
                `}).join("")},window.applyAutoSystemPromptConfigToForm=(f,h={})=>{Pe.forEach(w=>{const v=h&&
typeof h=="object"?h[w.key]||{}:{},S=get(`${f}-auto-sys-${w.key}-enabled`),A=get(`${f}-auto-sys-${w.
key}-text`);S&&(w.barLocked===!0?S.disabled=!0:S.checked=v.enabled!==!1),A&&(A.value=v.text||"",A.placeholder=
v.default_text||"\u81EA\u52D5\u6CE8\u5165\u6587\u8A00")}),typeof syncMcpAutoSysRows=="function"&&syncMcpAutoSysRows()};
const De=l((f,h=null)=>{if(h){const w=get(h);w&&(w.checked=!0)}Pe.forEach(w=>{const v=get(`${f}-auto\
-sys-${w.key}-enabled`),S=get(`${f}-auto-sys-${w.key}-text`);if(v&&(w.barLocked!==!0?v.checked=!0:v.
disabled=!0),S){const A=S.placeholder||"";S.value=A}}),typeof syncMcpAutoSysRows=="function"&&syncMcpAutoSysRows()},
"resetAutoSystemPromptConfigToCodeDefaults"),it=l(f=>{const h={};return Pe.forEach(w=>{const v=get(`${f}\
-auto-sys-${w.key}-enabled`),S=get(`${f}-auto-sys-${w.key}-text`);h[w.key]={enabled:w.barLocked===!0?
!0:v?v.checked:!0,text:S?S.value:""}}),h},"collectAutoSystemPromptConfigFromForm");window.collectAutoSystemPromptConfigFromForm=
it,window.ensureAutoSystemPromptSettingsCard=()=>{const f=get("set-global-sys-prompt-enabled"),h=f?f.
closest(".space-y-4"):null;if(!h||get("auto-sys-prompt-settings"))return;const w=document.createElement(
"div");w.id="auto-sys-prompt-settings",w.className="border-t border-gray-700 pt-3",w.innerHTML=`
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
                `,h.appendChild(w)},window.ensureThreadAutoSystemPromptCard=()=>{const f=get("thread\
-global-sys-prompt"),h=f?f.closest(".space-y-3"):null;if(!h||get("thread-auto-sys-prompt-settings"))
return;const w=document.createElement("div");w.id="thread-auto-sys-prompt-settings",w.className="bor\
der-t border-gray-700 pt-3",w.innerHTML=`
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
                `,h.appendChild(w)},st(),Ot(),Q();const pt=l(()=>{const f=get("set-default-model");if(!f)
return;const h=f.value;f.innerHTML="",MODELS.forEach(v=>{const S=document.createElement("optgroup");
S.label=v.category,(v.items||[]).forEach(A=>{const $=document.createElement("option");$.value=A.id,$.
textContent=A.name,S.appendChild($)}),f.appendChild(S)});const w=userSettingsSnapshot&&userSettingsSnapshot.
default_model||h||"gemini-3.6-flash";w&&Array.from(f.options).some(v=>v.value===w)&&(f.value=w),syncSettingsModelPickerLabels()},
"populateDefaultModelOptions"),pn=l(()=>{const f=get("set-default-vision-model");if(!f)return;const h=f.
value;f.innerHTML="",MODELS.forEach(v=>{const S=(v.items||[]).filter($=>{const T=($.id||"").toLowerCase();
return T.startsWith("gemini-")||T.startsWith("gpt-4o")||T.startsWith("claude-")||T.startsWith("grok-\
3")||["glm-5.3-flash","glm-5.3-flashx","glm-4.6v","glm-4.6v-flashx","glm-4.6v-flash","glm-4.5v"].includes(
T)});if(S.length===0)return;const A=document.createElement("optgroup");A.label=v.category,S.forEach(
$=>{const T=document.createElement("option");T.value=$.id,T.textContent=$.name+" \u2605",A.appendChild(
T)}),f.appendChild(A)});const w=userSettingsSnapshot&&userSettingsSnapshot.default_vision_model||h||
"gemini-3-flash-preview";w&&Array.from(f.options).some(v=>v.value===w)&&(f.value=w),syncSettingsModelPickerLabels()},
"populateDefaultVisionModelOptions"),Gt=l(f=>{if(!f)return;cacheUserSettings(f);const h=get("app-glo\
bal-sys-prompt-preview");h&&(h.value=f.global_system_prompt_effective||"");const w=get("app-global-s\
ys-prompt-preview-status");w&&(f.global_system_prompt_enabled===!1?w.textContent="\u73FE\u5728\u306F\u7121\u52B9\u5316\u3055\u308C\u3066\u3044\u307E\u3059\u3002":
f.global_system_prompt_uses_time_fallback?w.textContent="\u7BA1\u7406\u8005\u8A2D\u5B9A\u304C\u7A7A\u6B04\u306E\u305F\u3081\u3001\u6642\u523B\u306E\u65E2\u5B9A\u30D7\u30ED\u30F3\u30D7\u30C8\u304C\u9069\u7528\u3055\u308C\u3066\u3044\u307E\u3059\u3002":
w.textContent="\u7BA1\u7406\u8005\u304C\u8A2D\u5B9A\u3057\u305F\u5168\u4F53\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\u304C\u9069\u7528\u3055\u308C\u3066\u3044\u307E\u3059\u3002"),
get("sys-prompt-text")&&(get("sys-prompt-text").value=f.system_prompt||""),get("set-global-sys-promp\
t-enabled")&&(get("set-global-sys-prompt-enabled").checked=f.system_prompt_enabled!==!1),window.ensureAutoSystemPromptSettingsCard(),
get("set-apply-global-sys-prompt")&&(get("set-apply-global-sys-prompt").checked=f.apply_global_system_prompt!==
!1),get("set-apply-auto-sys-prompt-notices")&&(get("set-apply-auto-sys-prompt-notices").checked=f.apply_auto_system_prompt_notices!==
!1),window.applyAutoSystemPromptConfigToForm("set",f.auto_system_prompt_notices_config||{}),get("set\
-latency-metrics")&&(get("set-latency-metrics").checked=f.enable_latency_metrics===!0),get("set-clie\
nt-debug-log")&&syncClientDebugLogToggle(f.enable_client_debug_log===!0,"settings modal sync"),get("\
set-header-feedback-button")&&(get("set-header-feedback-button").checked=f.show_header_feedback_button===
!0),syncHeaderFeedbackButtonVisibility(f.show_header_feedback_button===!0),get("set-openai")&&(get("\
set-openai").value=f.openai_key||""),get("set-gemini")&&(get("set-gemini").value=f.gemini_key||""),get(
"set-gemini-free")&&(get("set-gemini-free").value=f.gemini_free_key||""),get("set-deepseek")&&(get("\
set-deepseek").value=f.deepseek_key||""),get("set-zai")&&(get("set-zai").value=f.zai_key||""),get("s\
et-kimi")&&(get("set-kimi").value=f.kimi_key||""),get("set-mistral")&&(get("set-mistral").value=f.mistral_key||
""),get("set-ideogram")&&(get("set-ideogram").value=f.ideogram_key||""),get("set-sarashina")&&(get("\
set-sarashina").value=f.sarashina_key||""),get("set-anthropic")&&(get("set-anthropic").value=f.anthropic_key||
""),get("set-gemini-backend")&&(get("set-gemini-backend").value=normalizeGeminiBackend(f.gemini_backend||
"gemini_api")),get("set-gemini-vertex-project")&&(get("set-gemini-vertex-project").value=f.gemini_vertex_project||
""),get("set-gemini-vertex-location")&&(get("set-gemini-vertex-location").value=f.gemini_vertex_location||
"global"),ensureGeminiVertexCredentialsField(),get("set-gemini-vertex-credentials-json")&&(get("set-\
gemini-vertex-credentials-json").value=f.gemini_vertex_credentials_json||""),syncGeminiBackendUi(),typeof window.
toggleOptions=="function"&&window.toggleOptions(),get("set-admin-api-key-mode")&&(get("set-admin-api\
-key-mode").value=normalizeAdminApiKeyMode(f.admin_api_key_mode||"env_fallback")),syncAdminApiKeyModeUi(),
get("set-xai")&&(get("set-xai").value=f.xai_key||""),get("set-google-key")&&(get("set-google-key").value=
f.google_key||""),get("set-google-project")&&(get("set-google-project").value=f.google_project||""),
modelApiKeyMap=normalizeModelApiKeyMap(f.model_api_keys||{}),syncModelApiKeyModelOptions(),renderModelApiKeyList(),
setModelApiKeyPanelOpen(!1),get("set-mic-transcribe-mode")&&(get("set-mic-transcribe-mode").value=f.
mic_transcribe_mode||"stt_api"),get("set-stt-model")&&(get("set-stt-model").value=f.stt_model||"gpt-\
4o-mini-transcribe"),get("set-llm-transcribe-prompt")&&(get("set-llm-transcribe-prompt").value=f.llm_transcribe_prompt||
"",get("set-llm-transcribe-prompt").placeholder=f.llm_transcribe_prompt_default||""),syncRichPastePromptPreferencesUi(
f),updateGoogleLinkUI(f),updateMinashinLinkUI(f),get("set-enter-to-send")&&(get("set-enter-to-send").
checked=!!f.enter_to_send),typeof window.applyMathStepsSettings=="function"&&window.applyMathStepsSettings(
f),typeof window.applyPromptCacheSettings=="function"&&window.applyPromptCacheSettings(f),get("set-m\
ath-steps-enabled")&&(get("set-math-steps-enabled").checked=f.math_steps_enabled===!0),get("set-defa\
ult-math-steps")&&(get("set-default-math-steps").checked=f.default_math_steps===!0),writePromptBarModeToForm(
!!f.compact_prompt_mode,!!f.minimal_prompt_mode),get("set-use-sw-cache")&&(get("set-use-sw-cache").checked=
!!f.use_sw_cache),get("set-clear-cache-on-version-update")&&(get("set-clear-cache-on-version-update").
checked=!!f.clear_cache_on_version_update),get("set-liquid-glass")&&(get("set-liquid-glass").checked=
!!f.liquid_glass_enabled),get("set-light-mode")&&(get("set-light-mode").checked=!!f.light_mode_enabled),
get("set-auto-search-links")&&(get("set-auto-search-links").checked=f.auto_search_on_links!==!1),get(
"set-use-last-settings")&&(get("set-use-last-settings").checked=!!f.use_last_chat_settings),get("set\
-branch-include-project")&&(get("set-branch-include-project").checked=!!f.branch_include_project),get(
"set-default-model")&&(get("set-default-model").value=f.default_model||"gemini-3.6-flash"),get("set-\
default-vision-model")&&(get("set-default-vision-model").value=f.default_vision_model||"gemini-3-fla\
sh-preview"),syncSettingsModelPickerLabels(),applyTemporaryChatTimeoutSeconds(f.temp_chat_timeout_seconds),
get("set-default-search")&&(get("set-default-search").checked=!!f.default_enable_search),get("set-de\
fault-gemini-free-tier")&&(get("set-default-gemini-free-tier").checked=!!f.default_gemini_free_tier),
get("set-default-gemini-flex")&&(get("set-default-gemini-flex").checked=!!f.default_gemini_flex),get(
"set-default-url-context")&&(get("set-default-url-context").checked=!!f.default_enable_url_context),
get("set-default-maps")&&(get("set-default-maps").checked=!!f.default_enable_maps),get("set-default-\
python")&&(get("set-default-python").checked=!!f.default_enable_python),get("set-default-file-creati\
on")&&(get("set-default-file-creation").checked=!!f.default_enable_file_creation),get("set-default-t\
hinking")&&(get("set-default-thinking").checked=!!f.default_enable_thinking),get("set-default-sys-pr\
ompt")&&(get("set-default-sys-prompt").checked=!!f.default_enable_system_prompt),get("set-default-mc\
p")&&(get("set-default-mcp").checked=f.default_enable_mcp!==!1),get("set-default-thinking-level")&&(get(
"set-default-thinking-level").value=f.default_thinking_level||"high"),get("set-default-thinking-budg\
et")&&(get("set-default-thinking-budget").value=f.default_thinking_budget||4096),get("set-default-re\
asoning-effort")&&(get("set-default-reasoning-effort").value=f.default_reasoning_effort||"medium"),get(
"set-default-safety")&&(get("set-default-safety").value=f.default_safety_setting||"default"),get("se\
t-e2ee").checked=f.enable_e2ee,get("set-bot-detect")&&(get("set-bot-detect").checked=f.bot_detection_enabled!==
!1),get("set-bot-detect-global")&&(get("set-bot-detect-global").checked=f.bot_detection_global_enabled!==
!1);const v=get("bot-status");v&&(f.is_bot_banned?(v.textContent=`BAN\u4E2D: ${f.bot_ban_reason||"Bo\
t detection"}`,v.classList.remove("hidden"),v.classList.add("text-red-400")):v.classList.add("hidden")),
f&&f.theme_color?(applyThemeColor(f.theme_color,!0),syncThemeInputs(f.theme_color)):syncThemeInputs(
localStorage.getItem(THEME_STORAGE_KEY)||INITIAL_THEME_COLOR||THEME_DEFAULT),snapshotSidebarHistory(
"settings-theme-synced"),syncGeminiLocalPyDialogSetting(),syncCompressionSettingsUi(),get("set-usern\
ame")&&(get("set-username").value=f.username);const S=get("2fa-badge"),A=get("disable-2fa-btn");f.is_2fa_enabled?
(S.innerText="ENABLED",S.classList.replace("bg-gray-700","bg-green-600"),S.classList.replace("text-g\
ray-400","text-white"),A.classList.remove("hidden")):(S.innerText="DISABLED",S.classList.replace("bg\
-green-600","bg-gray-700"),S.classList.replace("text-white","text-gray-400"),A.classList.add("hidden")),
get("set-skip-2fa-google")&&(get("set-skip-2fa-google").checked=!!f.skip_2fa_on_google_login),get("s\
et-default-2fa-method")&&(get("set-default-2fa-method").value=f.default_2fa_method||"totp");const $=get(
"set-passkey-only-login"),T=get("passkey-only-note"),P=Array.isArray(f.passkey_credentials)?f.passkey_credentials:
[];if(N(P),$){$.checked=!!f.passkey_only_login;const K=P.length>0||!!f.has_webauthn;$.disabled=!K,K||
($.checked=!1),T&&(K?T.classList.add("hidden"):T.classList.remove("hidden"))}const F=get("mig-status\
-box"),H=get("mig-progress-text"),V=get("mig-progress-bar");if((f.migration_status||"idle")==="proce\
ssing"){F.classList.remove("hidden");const K=(f.migration_progress||"").split("/");if(K.length===2){
const X=parseInt(K[0]||"0",10),ne=parseInt(K[1]||"0",10);H&&(H.innerText=`${X} / ${ne}`),V&&ne>0&&(V.
style.width=`${Math.min(100,Math.floor(X/ne*100))}%`)}}else F.classList.add("hidden"),V&&(V.style.width=
"0%"),H&&(H.innerText="");settingsModalLoaded=!0,setSettingsSaveEnabled(!0)},"populateSettingsFormFr\
omData");let Me=null;window.openSettingsModal=async(f={})=>{var $;const h=!!(f&&f.feedbackOnly);h&&!(($=
get("settings-modal"))!=null&&$.classList.contains("is-feedback-only"))?Me=activeSettingsTab||"gener\
al":h||(Me=null),settingsModalLoaded=!1,setSettingsSaveEnabled(!1),setSettingsModalFeedbackOnly(h),h&&
activateSettingsTabImmediate("feedback"),snapshotSidebarHistory("settings-open-before");const w=await ensureUserSettingsSnapshot();
w&&Gt(w);const v=get("search-box"),S=v?v.value:"";clearTimeout(searchTimeout);const A=get("settings-\
search");if(A&&(A.value=""),filterSettings(),h&&activateSettingsTabImmediate("feedback"),pt(),pn(),showModal(
"settings-modal"),refreshSettingsTabsScroll(),requestAnimationFrame(()=>refreshSettingsTabsScroll()),
restoreThreadSearchValue(S,"restored-search-box-open"),revealPersistentSidebarLists(),snapshotSidebarHistory(
"settings-open-after"),[50,200,400,800].forEach(T=>{setTimeout(()=>{restoreThreadSearchValue(S,"rest\
ored-search-box-"+T+"ms"),snapshotSidebarHistory("settings-open-later-"+T+"ms")},T)}),syncAdaptiveBlurSettingsUi(),
loadStorageUsage(),loadSiteCacheUsage(),fe(),Ot(),typeof window.__loadAdminEncThreads=="function")try{
window.__loadAdminEncThreads()}catch{}location.pathname!=="/settings"&&history.pushState({modal:"set\
tings",from:location.pathname},"","/settings"),qt(!0),Ut(),w||(settingsModalLoaded=!1,setSettingsSaveEnabled(
!1),showToast("\u8A2D\u5B9A\u306E\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002\u9589\u3058\u3066\u518D\u5EA6\u958B\u3044\u3066\u304F\u3060\u3055\u3044",
"error",!0)),xn(),W(),J();try{loadMcpServers()}catch{}},window.openFeedbackOnlyModal=async()=>window.
openSettingsModal({feedbackOnly:!0});const Ie=l((f=!1)=>{if(settingsModelPickerTarget&&window.closeModelModal(
!0),snapshotSidebarHistory("settings-close-before"),hideModal("settings-modal"),revealPersistentSidebarLists(),
setSettingsModalFeedbackOnly(!1),Me){const h=Me;Me=null,activateSettingsTabImmediate(h)}snapshotSidebarHistory(
"settings-close-after"),setTimeout(()=>snapshotSidebarHistory("settings-close-later-300ms"),300),!f&&
location.pathname==="/settings"&&history.back()},"closeSettingsModal"),tt=l(()=>{const f=get("set-th\
eme-color"),h=get("set-theme-color-text"),w=get("theme-reset-btn"),v=document.querySelectorAll("#the\
me-presets .theme-swatch"),S=l((A,$=!0)=>{const T=normalizeHex(A);T&&(applyThemeColor(T,$),syncThemeInputs(
T))},"applyFromValue");f&&f.addEventListener("input",()=>S(f.value,!0)),h&&(h.addEventListener("chan\
ge",()=>{const A=normalizeHex(h.value);if(!A){syncThemeInputs(localStorage.getItem(THEME_STORAGE_KEY)||
THEME_DEFAULT);return}S(A,!0)}),h.addEventListener("keydown",A=>{A.key==="Enter"&&(A.preventDefault(),
h.blur())})),w&&(w.onclick=()=>S(THEME_DEFAULT,!0)),v.forEach(A=>{A.addEventListener("click",()=>S(A.
getAttribute("data-color"),!0))})},"bindThemeControls"),Tt=l(()=>{const f=get("reset-global-sys-prom\
pt");f&&(f.onclick=()=>{get("sys-prompt-text")&&(get("sys-prompt-text").value=""),get("set-global-sy\
s-prompt-enabled")&&(get("set-global-sys-prompt-enabled").checked=!1),showToast("\u30E6\u30FC\u30B6\u30FC\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u30EA\u30BB\u30C3\u30C8\u3057\
\u307E\u3057\u305F\uFF08\u4FDD\u5B58\u3057\u3066\u304F\u3060\u3055\u3044\uFF09","success")});const h=get(
"reset-thread-sys-prompt");h&&(h.onclick=()=>{get("thread-global-sys-prompt")&&(get("thread-global-s\
ys-prompt").value=""),get("thread-global-sys-prompt-enabled")&&(get("thread-global-sys-prompt-enable\
d").checked=!1),showToast("\u30E6\u30FC\u30B6\u30FC\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u30EA\u30BB\u30C3\u30C8\u3057\u307E\u3057\u305F\uFF08\u4FDD\u5B58\u3057\u3066\u304F\u3060\u3055\u3044\uFF09",
"success")});const w=get("reset-set-auto-sys-prompt-defaults");w&&(w.onclick=()=>{De("set","set-appl\
y-auto-sys-prompt-notices"),showToast("\u81EA\u52D5\u6CE8\u5165\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u65E2\u5B9A\u5024\u306B\u623B\u3057\u307E\u3057\u305F\uFF08\u4FDD\u5B58\u3057\u3066\u304F\u3060\u3055\u3044\uFF09",
"success")});const v=get("reset-thread-auto-sys-prompt-defaults");v&&(v.onclick=()=>{De("thread","th\
read-apply-auto-sys-prompt-notices"),showToast("\u81EA\u52D5\u6CE8\u5165\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u65E2\u5B9A\u5024\u306B\u623B\u3057\u307E\u3057\u305F\uFF08\u4FDD\u5B58\u3057\u3066\u304F\u3060\u3055\u3044\uFF09",
"success")})},"bindSystemPromptControls");get("settings-btn").onclick=()=>{openSettingsModal()},get(
"close-settings-btn").onclick=()=>Ie();const Mt=get("settings-header-close");Mt&&(Mt.onclick=()=>Ie());
const At=get("settings-search");At&&(At.addEventListener("input",filterSettings),At.addEventListener(
"keydown",f=>{if(f.key==="Enter"){const h=get("tab-"+activeSettingsTab);if(!h)return;const w=h.querySelector(
":scope > .settings-match");w&&w.scrollIntoView({behavior:"smooth",block:"start"})}}));const an=get(
"settings-search-clear");an&&an.addEventListener("click",()=>{At&&(At.value="",filterSettings(),At.focus())}),
tt(),Tt(),bindModelApiKeySettingsControls(),syncGeminiLocalPyDialogSetting(),syncCompressionSettingsUi();
const Kn=get("set-gemini-local-python-dialog");Kn&&(Kn.onchange=()=>setGeminiLocalPyDialogEnabled(Kn.
checked));const mi=get("set-gemini-backend");mi&&(mi.onchange=()=>{syncGeminiBackendUi(),typeof window.
toggleOptions=="function"&&window.toggleOptions()});const fi=get("set-admin-api-key-mode");fi&&(fi.onchange=
()=>syncAdminApiKeyModeUi());const Jn=get("set-temp-chat-timeout-seconds");Jn&&(Jn.onchange=()=>{applyTemporaryChatTimeoutSeconds(
Jn.value)});const hi=get("slash-command-cancel-btn");hi&&(hi.onclick=()=>{hidePendingSlashCommandIndicator();
const f=get("prompt-input");f&&f.focus()}),syncGeminiBackendUi(),syncAdminApiKeyModeUi(),get("save-s\
ettings-btn").onclick=async()=>{var T;if(!settingsModalLoaded){showToast("\u8A2D\u5B9A\u3092\u8AAD\u307F\u8FBC\u307F\u4E2D\u3067\u3059\u3002\u5B8C\u4E86\u3059\u308B\u307E\u3067\u304A\u5F85\u3061\u304F\u3060\u3055\u3044",
"error",!0);return}const f=get("set-username"),h=get("set-password"),w=readPromptBarModeFromForm(),v={
system_prompt:get("sys-prompt-text")?get("sys-prompt-text").value:"",system_prompt_enabled:get("set-\
global-sys-prompt-enabled")?get("set-global-sys-prompt-enabled").checked:!0,apply_global_system_prompt:get(
"set-apply-global-sys-prompt")?get("set-apply-global-sys-prompt").checked:!0,apply_auto_system_prompt_notices:get(
"set-apply-auto-sys-prompt-notices")?get("set-apply-auto-sys-prompt-notices").checked:!0,auto_system_prompt_notices_config:it(
"set"),theme_color:normalizeHex(get("set-theme-color-text")?get("set-theme-color-text").value:"")||THEME_DEFAULT,
light_mode_enabled:get("set-light-mode")?get("set-light-mode").checked:!1,mic_transcribe_mode:get("s\
et-mic-transcribe-mode")?get("set-mic-transcribe-mode").value:"stt_api",stt_model:get("set-stt-model")?
get("set-stt-model").value:null,llm_transcribe_prompt:get("set-llm-transcribe-prompt")?get("set-llm-\
transcribe-prompt").value:"",enter_to_send:get("set-enter-to-send")?get("set-enter-to-send").checked:
!1,math_steps_enabled:get("set-math-steps-enabled")?get("set-math-steps-enabled").checked:!1,default_math_steps:get(
"set-default-math-steps")?get("set-default-math-steps").checked:!1,compact_prompt_mode:w.compact_prompt_mode,
minimal_prompt_mode:w.minimal_prompt_mode,use_sw_cache:get("set-use-sw-cache")?get("set-use-sw-cache").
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
get("set-latency-metrics").checked:!1,server_diagnostic_log_retention_hours:Number(((T=get("set-serv\
er-diagnostic-log-retention-hours"))==null?void 0:T.value)||1),enable_server_diagnostic_log:get("set\
-server-diagnostic-log")?get("set-server-diagnostic-log").checked:!1,enable_client_debug_log:get("se\
t-client-debug-log")?get("set-client-debug-log").checked:!1,show_header_feedback_button:get("set-hea\
der-feedback-button")?get("set-header-feedback-button").checked:!1,passkey_only_login:get("set-passk\
ey-only-login")?get("set-passkey-only-login").checked:!1,skip_2fa_on_google_login:get("set-skip-2fa-\
google")?get("set-skip-2fa-google").checked:!1,default_2fa_method:get("set-default-2fa-method")?get(
"set-default-2fa-method").value:"totp",new_username:f?f.value:null,new_password:h?h.value:null},S=get(
"set-e2ee")?get("set-e2ee").checked:!1,A=userSettingsSnapshot&&Object.prototype.hasOwnProperty.call(
userSettingsSnapshot,"enable_e2ee")?!!userSettingsSnapshot.enable_e2ee:!!(window.CHAT_CONFIG&&window.
CHAT_CONFIG.enableE2EE);S!==A&&(v.enable_e2ee=S),get("set-openai")&&(v.openai_key=get("set-openai").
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
const $=await apiFetch(CHAT_CONFIG.urls.handleSettings,{method:"POST",headers:{"Content-Type":"appli\
cation/json"},body:JSON.stringify(v)});if($.ok){let P="\u8A2D\u5B9A\u3092\u4FDD\u5B58\u3057\u307E\u3057\u305F";
try{const Z=await $.json();Z&&Z.message&&(P=Z.message)}catch{}cacheUserSettings(Object.assign({},userSettingsSnapshot||
{},{light_mode_enabled:!!v.light_mode_enabled,liquid_glass_enabled:!!v.liquid_glass_enabled,math_steps_enabled:!!v.
math_steps_enabled,default_math_steps:!!v.default_math_steps})),typeof window.applyMathStepsSettings==
"function"&&(window.applyMathStepsSettings({math_steps_enabled:!!v.math_steps_enabled}),v.math_steps_enabled||
setMathStepsEnabled(!1,{persist:!1})),window.applySavedUserSystemPromptSettings({system_prompt:v.system_prompt,
system_prompt_enabled:v.system_prompt_enabled,apply_global_system_prompt:v.apply_global_system_prompt,
apply_auto_system_prompt_notices:v.apply_auto_system_prompt_notices,auto_system_prompt_notices_config:v.
auto_system_prompt_notices_config}),Ie();const F=currentUsername,H=CHAT_CONFIG.enableE2EE;enterToSend=
v.enter_to_send,autoSearchOnLinks=v.auto_search_on_links;const V=useSwCache;useSwCache=v.use_sw_cache,
window.CHAT_CONFIG&&(window.CHAT_CONFIG.clearCacheOnVersionUpdate=!!v.clear_cache_on_version_update),
compactPromptMode=v.compact_prompt_mode,minimalPromptMode=v.minimal_prompt_mode,voiceStudioUiEnabled=
v.voice_studio_ui!==!1,temporaryChatTimeoutSeconds=v.temp_chat_timeout_seconds,applyThemeColor(v.theme_color,
!0),syncThemeInputs(v.theme_color),applyLightMode(v.light_mode_enabled),applyLiquidGlassMode(v.liquid_glass_enabled),
applyAdaptiveBlurPreference(get("set-background-blur-mode")?get("set-background-blur-mode").value:adaptiveBlurPreferenceMode),
minimalPromptMode?setMinimalPromptMode(!0):setCompactPromptMode(compactPromptMode),updateStsUi(),V!==
useSwCache&&applyCacheMode(useSwCache,{forceCleanup:!useSwCache}),showToast(P,"success"),syncClientDebugLogToggle(
v.enable_client_debug_log,"settings saved"),syncHeaderFeedbackButtonVisibility(v.show_header_feedback_button),
v.new_username&&v.new_username!==F?setTimeout(()=>location.reload(),1e3):v.new_password&&showToast("\
\u30D1\u30B9\u30EF\u30FC\u30C9\u3092\u5909\u66F4\u3057\u307E\u3057\u305F\u3002\u6B21\u56DE\u30ED\u30B0\u30A4\u30F3\u6642\u304B\u3089\u6709\u52B9\u3067\u3059\u3002",
"info")}else{let P={};try{P=await $.json()}catch{}showToast(P.error||"\u8A2D\u5B9A\u306E\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}},get("disable-2fa-btn").onclick=async()=>{if(confirm("Disable 2FA?"))if((await apiFetch(
CHAT_CONFIG.urls.handleSettings,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.
stringify({disable_2fa:!0})})).ok){showToast("2FA\u3092\u7121\u52B9\u5316\u3057\u307E\u3057\u305F","\
success"),get("disable-2fa-btn").classList.add("hidden");const h=get("2fa-badge");h&&(h.innerText="D\
ISABLED",h.className="px-2 py-0.5 rounded text-xs font-bold bg-gray-700 text-gray-400")}else showToast(
"2FA\u306E\u7121\u52B9\u5316\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",!0)},get("bot-unban-\
btn")&&(get("bot-unban-btn").onclick=async()=>{const f=get("bot-unban-username"),h=f?f.value.trim():
"";if(!h){showToast("\u30E6\u30FC\u30B6\u30FC\u540D\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}if(!confirm(`\u30E6\u30FC\u30B6\u30FC ${h} \u306EBAN\u3092\u89E3\u9664\u3057\u307E\u3059\u304B\uFF1F`))
return;const w=await apiFetch("/api/bot/unban",{method:"POST",headers:{"Content-Type":"application/j\
son"},body:JSON.stringify({username:h,mode:"single"})}),v=await w.json(),S=get("bot-unban-result");if(w.
ok&&v&&v.status==="ok")S&&(S.textContent=`${h} \u306EBAN\u3092\u5358\u72EC\u89E3\u9664\u3057\u307E\u3057\u305F`,
S.classList.remove("hidden")),f&&(f.value="");else{const A=v&&v.error?v.error:"\u89E3\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F";
showToast(A,"error",!0)}}),get("bot-unban-linked-btn")&&(get("bot-unban-linked-btn").onclick=async()=>{
const f=get("bot-unban-username"),h=f?f.value.trim():"";if(!h){showToast("\u30E6\u30FC\u30B6\u30FC\u540D\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}if(!confirm(`\u30E6\u30FC\u30B6\u30FC ${h} \u306E\u9023\u9396BAN\u3092\u89E3\u9664\u3057\u307E\u3059\u304B\uFF1F`))
return;const w=await apiFetch("/api/bot/unban",{method:"POST",headers:{"Content-Type":"application/j\
son"},body:JSON.stringify({username:h,mode:"linked"})}),v=await w.json(),S=get("bot-unban-result");if(w.
ok&&v&&v.status==="ok")S&&(S.textContent=`${h} \u306E\u9023\u9396BAN\u3092\u89E3\u9664\u3057\u307E\u3057\u305F`,
S.classList.remove("hidden")),f&&(f.value="");else{const A=v&&v.error?v.error:"\u89E3\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F";
showToast(A,"error",!0)}}),get("bot-speed-test-btn")&&(get("bot-speed-test-btn").onclick=async()=>{const f=get(
"bot-speed-test-btn"),h=get("bot-speed-test-result");f&&(f.disabled=!0),f&&f.classList.add("opacity-\
60","cursor-not-allowed"),h&&(h.classList.remove("hidden"),h.textContent="\u5B9F\u884C\u4E2D...");try{
const w=l(oe=>{h&&(h.textContent=oe)},"setBox"),v=l(()=>`${Date.now()}_${Math.random().toString(36).
slice(2)}`,"cacheBust"),S=l((oe,be)=>!oe||!be||be<=0?0:oe*8/(be/1e3)/1e3/1e3,"toMbps"),A=l(oe=>Number.
isFinite(oe)?`${oe.toFixed(0)} ms`:"-","fmtMs"),$=l(oe=>Number.isFinite(oe)?`${oe.toFixed(oe>=100?0:
1)} Mbps`:"-","fmtMbps"),T=l(async(oe,be)=>{const ye=await oe.json().catch(()=>({}));return ye&&ye.error?
ye.error:be},"parseErr"),P=[];w("\u6E2C\u5B9A\u4E2D... ping");for(let oe=0;oe<4;oe++){const be=performance.
now(),ye=await apiFetch(`/api/speedtest/ping?_=${v()}`,{cache:"no-store"}),Re=performance.now();if(!ye.
ok)throw new Error(await T(ye,"ping_failed"));await ye.json().catch(()=>({})),P.push(Re-be)}const F=P.
reduce((oe,be)=>oe+be,0)/Math.max(1,P.length),H=Math.min(...P),V=l(async oe=>{const be=performance.now(),
ye=await apiFetch(`/api/speedtest/download?bytes=${oe}&_=${v()}`,{cache:"no-store"});if(!ye.ok)throw new Error(
await T(ye,"download_failed"));const Re=await ye.arrayBuffer(),Je=performance.now();return{bytes:Re.
byteLength||oe,ms:Je-be,mbps:S(Re.byteLength||oe,Je-be)}},"runDownload");w(`\u6E2C\u5B9A\u4E2D... ping ${A(
F)}
\u6E2C\u5B9A\u4E2D... download`);const Z=[];for(const oe of[2*1024*1024,8*1024*1024])Z.push(await V(
oe)),w(`\u6E2C\u5B9A\u4E2D... ping ${A(F)}
download ${$(Math.max(...Z.map(be=>be.mbps)))}
\u6E2C\u5B9A\u4E2D... upload`);const K=Math.max(...Z.map(oe=>oe.mbps)),X=l(async oe=>{const be=new Uint8Array(
oe),ye=performance.now(),Re=await apiFetch(`/api/speedtest/upload?_=${v()}`,{method:"POST",headers:{
"Content-Type":"application/octet-stream"},body:be,cache:"no-store"}),Je=performance.now();if(!Re.ok)
throw new Error(await T(Re,"upload_failed"));const Ze=await Re.json().catch(()=>({})),at=Number(Ze.bytes_received||
oe)||oe;return{bytes:at,ms:Je-ye,mbps:S(at,Je-ye),serverMs:Number(Ze.server_elapsed_ms||0)||0}},"run\
Upload"),ne=[];for(const oe of[1*1024*1024,4*1024*1024])ne.push(await X(oe));const ee=Math.max(...ne.
map(oe=>oe.mbps)),he=["\u7D50\u679C (\u30D6\u30E9\u30A6\u30B6\u21D4\u3053\u306E\u30B5\u30FC\u30D0\u30FC)",
`Ping (avg/min): ${A(F)} / ${A(H)}`,`Download (best): ${$(K)}`,`Upload (best): ${$(ee)}`,`Download r\
uns: ${Z.map(oe=>`${Math.round(oe.bytes/1024/1024)}MB=${$(oe.mbps)}`).join(", ")}`,`Upload runs: ${ne.
map(oe=>`${Math.round(oe.bytes/1024/1024)}MB=${$(oe.mbps)}`).join(", ")}`,"\u6CE8\u8A18: fast.com \u306E\u3088\u3046\u306A\u30A4\u30F3\u30BF\u30FC\u30CD\u30C3\u30C8\u5168\
\u4F53\u306E\u901F\u5EA6\u3067\u306F\u306A\u304F\u3001\u3053\u306E\u30A2\u30D7\u30EA\u30B5\u30FC\u30D0\u30FC\u307E\u3067\u306E\u56DE\u7DDA\u901F\u5EA6\u306E\u76EE\u5B89\u3067\u3059\u3002"];
w(he.join(`
`)),showToast("\u56DE\u7DDA\u901F\u5EA6\u30C6\u30B9\u30C8\u3092\u5B9F\u884C\u3057\u307E\u3057\u305F",
"success")}catch(w){h&&(h.textContent=`\u30A8\u30E9\u30FC: ${w&&w.message?w.message:"\u56DE\u7DDA\u901F\u5EA6\u30C6\u30B9\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F"}`),
showToast("\u56DE\u7DDA\u901F\u5EA6\u30C6\u30B9\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F","er\
ror",!0)}finally{f&&(f.disabled=!1,f.classList.remove("opacity-60","cursor-not-allowed"))}}),get("ba\
n-appeal-refresh")&&(get("ban-appeal-refresh").onclick=()=>Ut()),get("ban-appeal-mark-read")&&(get("\
ban-appeal-mark-read").onclick=()=>Te()),get("ban-appeal-list")&&get("ban-appeal-list").addEventListener(
"click",async f=>{const h=f.target.closest("button");if(!h)return;const w=h.getAttribute("data-id");
if(h.classList.contains("ban-appeal-mark")){w&&await Te([Number(w)]);return}if(h.classList.contains(
"ban-appeal-status")){const v=h.getAttribute("data-status");w&&v&&await ze({id:Number(w),status:v});
return}if(h.classList.contains("ban-appeal-reply-send")){const v=h.closest("[data-appeal-id]"),S=v?v.
querySelector(".ban-appeal-reply"):null,A=S?S.value:"";w&&await ze({id:Number(w),admin_reply:A});return}
if(h.classList.contains("ban-appeal-block")){if(!confirm("\u3053\u306E\u30E6\u30FC\u30B6\u30FC\u306E\u7570\u8B70\u7533\u3057\u7ACB\u3066\u3092\u30D6\u30ED\u30C3\u30AF\u3057\u307E\u3059\u304B\uFF1F"))
return;const v=prompt("\u30D6\u30ED\u30C3\u30AF\u7406\u7531 (\u4EFB\u610F)")||"";w&&await ze({id:Number(
w),block_user:!0,block_reason:v});return}}),get("upload-modal-close")&&(get("upload-modal-close").onclick=
()=>closeUploadModal()),get("upload-select-btn")&&(get("upload-select-btn").onclick=()=>get("file-in\
put").click()),get("upload-camera-btn")&&(get("upload-camera-btn").onclick=()=>openCameraCaptureModal()),
get("upload-photo-btn")&&(get("upload-photo-btn").onclick=()=>get("photo-input").click()),get("camer\
a-modal-close")&&(get("camera-modal-close").onclick=()=>closeCameraCaptureModal()),get("camera-captu\
re-btn")&&(get("camera-capture-btn").onclick=()=>captureCameraShot()),get("camera-attach-btn")&&(get(
"camera-attach-btn").onclick=()=>attachCameraCapturedFiles()),get("camera-switch-btn")&&(get("camera\
-switch-btn").onclick=()=>toggleCameraCaptureFacing()),get("camera-clear-btn")&&(get("camera-clear-b\
tn").onclick=()=>resetCameraCapturePending()),get("camera-fallback-btn")&&(get("camera-fallback-btn").
onclick=()=>{closeCameraCaptureModal();const f=get(get("camera-split-enabled").checked?"image-split-\
input":"photo-input");f&&f.click()}),get("upload-clear-btn")&&(get("upload-clear-btn").onclick=()=>{
resetUploadState()}),get("marker-modal-close")&&(get("marker-modal-close").onclick=()=>{closeMarkerModal(),
markerState.row=null}),get("marker-tool-draw")&&(get("marker-tool-draw").onclick=()=>setMarkerMode("\
draw")),get("marker-tool-auto")&&(get("marker-tool-auto").onclick=()=>setMarkerMode("auto")),get("ma\
rker-tool-mosaic")&&(get("marker-tool-mosaic").onclick=()=>setMarkerMode("mosaic")),get("marker-tool\
-crop")&&(get("marker-tool-crop").onclick=()=>setMarkerMode("crop")),get("marker-auto-tolerance")&&(get(
"marker-auto-tolerance").oninput=f=>{const h=get("marker-auto-tolerance-value");h&&(h.textContent=String(
f.target.value))});const Xn=get("marker-color-picker");Xn&&(Xn.oninput=f=>setMarkerColor(f.target.value),
Xn.onchange=f=>setMarkerColor(f.target.value));const Yn=get("marker-opacity");Yn&&(Yn.oninput=f=>setMarkerOpacity(
f.target.value),Yn.onchange=f=>setMarkerOpacity(f.target.value));const Rn=get("marker-opacity-number");
Rn&&(Rn.onchange=f=>setMarkerOpacity(f.target.value),Rn.onblur=f=>setMarkerOpacity(f.target.value),Rn.
onkeydown=f=>{f.key==="Enter"&&(setMarkerOpacity(f.target.value),f.target.blur())}),document.querySelectorAll(
"#marker-toolbar .marker-color-chip[data-marker-color]").forEach(f=>{f.onclick=()=>setMarkerColor(f.
getAttribute("data-marker-color"))}),get("marker-view-reset")&&(get("marker-view-reset").onclick=()=>resetMarkerTransform()),
get("marker-crop-reset")&&(get("marker-crop-reset").onclick=()=>clearCropRect()),get("marker-undo")&&
(get("marker-undo").onclick=()=>undoMarkerCanvas()),get("marker-clear")&&(get("marker-clear").onclick=
()=>clearMarkerCanvas()),get("marker-save")&&(get("marker-save").onclick=()=>saveMarkerToRow()),syncMarkerColorControls(),
initMarkerCanvas(),initCropCanvas(),window.addEventListener("resize",()=>{const f=get("marker-modal");
!f||f.classList.contains("hidden")||(applyMarkerTransform(),renderCropOverlay())});const Wi=l(()=>{const f=get(
"upload-modal");return!!(f&&!f.classList.contains("hidden"))},"isUploadModalOpen"),vn=get("drop-over\
lay");let Tn=0;const zi=l(()=>{Wi()||vn&&(vn.classList.remove("hidden"),vn.classList.add("flex"))},"\
showDropOverlay"),Mn=l(()=>{Tn=0,vn&&(vn.classList.add("hidden"),vn.classList.remove("flex"))},"hide\
DropOverlay");window.hideDropOverlay=Mn;const Zt=get("upload-dropzone");Zt&&(Zt.addEventListener("dr\
agover",f=>{f.preventDefault(),Zt.classList.add("dragover")}),Zt.addEventListener("dragleave",()=>{Zt.
classList.remove("dragover")}),Zt.addEventListener("drop",f=>{f.preventDefault(),f.stopPropagation(),
Zt.classList.remove("dragover"),Mn();const h=f.dataTransfer?f.dataTransfer.files:null;h&&h.length&&handleFiles(
h)})),window.addEventListener("dragenter",f=>{!f.dataTransfer||!f.dataTransfer.types||!f.dataTransfer.
types.includes("Files")||(Tn+=1,zi())}),window.addEventListener("dragover",f=>{!f.dataTransfer||!f.dataTransfer.
types||!f.dataTransfer.types.includes("Files")||f.preventDefault()}),window.addEventListener("dragle\
ave",f=>{!f.dataTransfer||!f.dataTransfer.types||!f.dataTransfer.types.includes("Files")||(Tn=Math.max(
0,Tn-1),(Tn===0||!f.relatedTarget||f.clientY<=0||f.clientX<=0||f.clientX>=window.innerWidth||f.clientY>=
window.innerHeight)&&Mn())}),window.addEventListener("dragend",()=>{Mn()}),window.addEventListener("\
drop",f=>{Mn(),!(!f.dataTransfer||!f.dataTransfer.files||f.dataTransfer.files.length===0)&&(f.preventDefault(),
!(Zt&&Zt.contains(f.target))&&handleFiles(f.dataTransfer.files))});const gi=get("bot-admin-modal"),Vi=l(
f=>{const h=get("bot-admin-list");if(h){if(h.innerHTML="",!f||!f.length){h.innerHTML='<div class="te\
xt-xs text-gray-400">\u8A72\u5F53\u30E6\u30FC\u30B6\u30FC\u304C\u3044\u307E\u305B\u3093\u3002</div>';
return}f.forEach((w,v)=>{const S=!!w.is_bot_banned,A=w.bot_detection_enabled!==!1,$=Number(w.lock_remaining_seconds)||
0,T=document.createElement("div");T.className="flex flex-wrap items-center gap-2 bg-gray-900 border \
border-gray-700 rounded p-2 text-xs model-list-animate",T.style.animationDelay=`${Math.min(v,12)*.02}\
s`,T.innerHTML=`
                        <div class="flex-1 min-w-0">
                            <div class="text-gray-200 font-bold bot-log-wrap">${escapeHtml(w.username)}\
</div>
                            <div class="text-[10px] text-gray-500">${S?"BAN\u4E2D":"\u6B63\u5E38"}${$?
`\u30FB\u30ED\u30C3\u30AF\u4E2D\uFF08\u6B8B\u308A${Math.ceil($/60)}\u5206\uFF09`:""} ${w.bot_ban_reason?
" / "+escapeHtml(w.bot_ban_reason):""}</div>
                        </div>
                        <button class="bot-toggle-detect bg-gray-700 hover:bg-gray-600 text-white px\
-2 py-1 rounded" data-user="${escapeHtml(w.username)}" data-enabled="${A?"1":"0"}">${A?"\u691C\u51FAON":
"\u691C\u51FAOFF"}</button>
                        <button class="bot-toggle-ban ${S?"bg-green-600 hover:bg-green-500":"bg-red-\
600 hover:bg-red-500"} text-white px-2 py-1 rounded" data-user="${escapeHtml(w.username)}" data-bann\
ed="${S?"1":"0"}">${S?"\u5358\u72EC\u89E3\u9664":"BAN"}</button>                        ${S?`<button\
 class="bot-toggle-unban-linked bg-rose-600 hover:bg-rose-500 text-white px-2 py-1 rounded" data-use\
r="${escapeHtml(w.username)}">\u9023\u9396\u89E3\u9664</button>`:""}
                        ${w.is_admin?"":`<button class="bot-delete-account bg-red-800 hover:bg-red-7\
00 text-white px-2 py-1 rounded" data-progress-expected-slow="true" data-user="${escapeHtml(w.username)}\
">\u524A\u9664</button>`}
                    `,h.appendChild(T)})}},"renderBotUsers"),Ln=l(async(f="")=>{const h=get("bot-adm\
in-list");h&&(h.innerHTML='<div class="text-xs text-gray-400 py-2"><i class="fas fa-spinner fa-spin \
mr-1"></i>\u8AAD\u307F\u8FBC\u307F\u4E2D...</div>');try{const w=await apiFetch(`/api/bot/users?q=${encodeURIComponent(
f)}`),v=await w.json();w.ok&&v&&v.users?Vi(v.users):(h&&(h.innerHTML='<div class="text-xs text-red-4\
00">\u30E6\u30FC\u30B6\u30FC\u4E00\u89A7\u306E\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002</div>'),
showToast("\u30E6\u30FC\u30B6\u30FC\u4E00\u89A7\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0))}catch{h&&(h.innerHTML='<div class="text-xs text-red-400">\u30E6\u30FC\u30B6\u30FC\u4E00\u89A7\u306E\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002</div>'),
showToast("\u30E6\u30FC\u30B6\u30FC\u4E00\u89A7\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}},"loadBotUsers"),Qn=l(async()=>{if(!isAdminUser||!(get("bot-admin-modal")||gi))return;const h=get(
"settings-modal");h&&(h.classList.contains("modal-open")||h.classList.contains("modal-prep"))&&hideModal(
"settings-modal"),showModal("bot-admin-modal"),location.pathname!=="/admin-bots"&&history.pushState(
{modal:"admin-bots"},"","/admin-bots"),await Ln(get("bot-admin-search")?get("bot-admin-search").value.
trim():"")},"openBotAdminModal");window.openBotAdminModal=Qn;const Zn=l(async()=>{if(!isAdminUser||!get(
"bot-log-modal")||!window.BotAdminLog)return;const f=get("settings-modal");f&&(f.classList.contains(
"modal-open")||f.classList.contains("modal-prep"))&&hideModal("settings-modal"),showModal("bot-log-m\
odal"),location.pathname!=="/admin-bot-logs"&&history.pushState({modal:"admin-bot-logs"},"","/admin-\
bot-logs"),window.BotAdminLog.bind(),await window.BotAdminLog.openList()},"openBotLogModal");window.
openBotLogModal=Zn,window.closeBotLogModal=(f=!1)=>{get("bot-log-modal")&&hideModal("bot-log-modal"),
!f&&location.pathname==="/admin-bot-logs"&&history.back()},get("bot-log-open")&&(get("bot-log-open").
onclick=()=>{Zn()}),get("bot-log-close")&&(get("bot-log-close").onclick=()=>window.closeBotLogModal()),
window.closeBotAdminModal=(f=!1)=>{(get("bot-admin-modal")||gi)&&hideModal("bot-admin-modal"),!f&&location.
pathname==="/admin-bots"&&history.back()},get("bot-admin-open")&&(get("bot-admin-open").onclick=()=>{
Qn()}),get("bot-admin-close")&&(get("bot-admin-close").onclick=()=>closeBotAdminModal()),get("bot-ad\
min-search-btn")&&(get("bot-admin-search-btn").onclick=async()=>{await Ln(get("bot-admin-search")?get(
"bot-admin-search").value.trim():"")}),get("bot-admin-refresh-btn")&&(get("bot-admin-refresh-btn").onclick=
async()=>{await Ln("")}),get("bot-admin-search")&&get("bot-admin-search").addEventListener("keydown",
async f=>{f.key==="Enter"&&await Ln(get("bot-admin-search").value.trim())}),get("bot-admin-list")&&(get(
"bot-admin-list").onclick=async f=>{const h=f.target.closest("button");if(!h)return;const w=h.getAttribute(
"data-user");if(!w)return;let v;if(h.classList.contains("bot-toggle-detect")){const S=h.getAttribute(
"data-enabled")!=="1";v=await apiFetch("/api/bot/update",{method:"POST",headers:{"Content-Type":"app\
lication/json"},body:JSON.stringify({username:w,action:"toggle_detection",enabled:S})})}else if(h.classList.
contains("bot-toggle-ban"))if(h.getAttribute("data-banned")==="1")v=await apiFetch("/api/bot/update",
{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({username:w,action:"u\
nban"})});else{if(!confirm(`\u30E6\u30FC\u30B6\u30FC ${w} \u3092BAN\u3057\u307E\u3059\u304B\uFF1F`))
return;v=await apiFetch("/api/bot/update",{method:"POST",headers:{"Content-Type":"application/json"},
body:JSON.stringify({username:w,action:"ban",reason:"Admin ban"})})}else if(h.classList.contains("bo\
t-toggle-unban-linked")){if(!confirm(`\u30E6\u30FC\u30B6\u30FC ${w} \u306E\u9023\u9396BAN\u3092\u89E3\u9664\u3057\u307E\u3059\u304B\uFF1F`))
return;v=await apiFetch("/api/bot/update",{method:"POST",headers:{"Content-Type":"application/json"},
body:JSON.stringify({username:w,action:"unban_linked"})})}else if(h.classList.contains("bot-delete-a\
ccount")){if(!confirm(`\u30E6\u30FC\u30B6\u30FC ${w} \u306E\u30A2\u30AB\u30A6\u30F3\u30C8\u3092\u5B8C\u5168\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F
\u95A2\u9023\u30C7\u30FC\u30BF\u3082\u5373\u6642\u524A\u9664\u3055\u308C\u3001\u3053\u306E\u64CD\u4F5C\u306F\u53D6\u308A\u6D88\u305B\u307E\u305B\u3093\u3002`))
return;v=await apiFetch("/api/bot/update",{method:"POST",headers:{"Content-Type":"application/json"},
body:JSON.stringify({username:w,action:"delete_account"})})}if(v){if(v.status===404)showToast(`\u30E6\u30FC\u30B6\u30FC ${w}\
 \u306F\u65E2\u306B\u898B\u3064\u304B\u308A\u307E\u305B\u3093\uFF08\u524A\u9664\u3055\u308C\u305F\u53EF\u80FD\u6027\u304C\u3042\u308A\u307E\u3059\uFF09`,
"error",!0);else if(v.ok){if(h.classList.contains("bot-delete-account")&&(showToast(`\u30E6\u30FC\u30B6\u30FC ${w}\
 \u3092\u524A\u9664\u3057\u307E\u3057\u305F`,"success"),w===currentUsername)){location.href="/";return}}else{
let S={};try{S=await v.json()}catch{}showToast(S.error==="admin_account"?"\u7BA1\u7406\u8005\u30A2\u30AB\u30A6\u30F3\u30C8\u306F\u524A\u9664\u3067\u304D\u307E\u305B\u3093":
S.error||"\u30A8\u30E9\u30FC\u304C\u767A\u751F\u3057\u307E\u3057\u305F","error",!0)}await Ln(get("bo\
t-admin-search")?get("bot-admin-search").value.trim():"")}});const on={"/settings":{id:"settings-mod\
al",open:l(()=>window.openSettingsModal(),"open")},"/upload":{id:"upload-modal",open:l(()=>openUploadModal(),
"open")},"/library":{id:"lib-modal",open:l(()=>{Di(!1),showModal("lib-modal"),loadLibraryFiles()},"o\
pen")},"/history":{id:"history-modal",open:l(()=>window.showHistoryModal(),"open")},"/branch":{id:"b\
ranch-modal",open:l(()=>window.showBranchModal(),"open")},"/batch":{id:"batch-modal",open:l(()=>window.
showBatchModal(),"open")},"/paste":{id:"rich-paste-modal",open:l(()=>openRichPasteModal(),"open")},"\
/camera":{id:"camera-capture-modal",open:l(()=>openCameraCaptureModal(),"open")},"/edit-image":{id:"\
marker-modal",open:l(()=>{},"open")},"/chat-settings":{id:"thread-modal",open:l(()=>window.openThreadModal(),
"open")},"/model":{id:"model-modal",open:l(()=>openModelModal(),"open")},"/token-details":{id:"token\
-detail-modal",open:l(()=>{history.state&&history.state.promptEstimate?restorePromptTokenDetail():history.
state&&history.state.messageId!==void 0?openTokenDetail(history.state.messageId):showTokenDetailModal()},
"open")},"/encryption-status":{id:"encryption-status-modal",open:l(()=>showEncryptionStatusModal(),"\
open")},"/python-execution":{id:"python-exec-modal",open:l(()=>showPythonExecDetailModal(),"open")},
"/skill":{id:"skill-modal",open:l(()=>{editingSkillUuid=null,get("skill-modal-title").textContent="C\
reate New Skill",showModal("skill-modal")},"open")},"/project":{id:"project-modal",open:l(()=>{typeof window.
openProjectModal=="function"&&window.openProjectModal(null)},"open")},"/compression":{id:"compressio\
n-modal",open:l(()=>window.openCompressionModal(),"open")},"/math-steps":{id:"math-steps-config-moda\
l",open:l(()=>window.openMathStepsModal(),"open")},"/prompt-cache":{id:"prompt-cache-modal",open:l(()=>window.
openPromptCacheModal(),"open")},"/admin-bots":{id:"bot-admin-modal",open:l(()=>Qn(),"open")},"/admin\
-bot-logs":{id:"bot-log-modal",open:l(()=>Zn(),"open")}};on["/gem"]=on["/skill"];const bi=l((f,h=!1)=>{
switch(f){case"settings-modal":Ie(h);break;case"upload-modal":closeUploadModal(h);break;case"image-s\
plit-modal":closeImageSplit();break;case"image-split-compression-modal":hideModal(f);break;case"came\
ra-capture-modal":closeCameraCaptureModal(h?{skipHistory:!0}:{});break;case"history-modal":window.closeHistoryModal&&
window.closeHistoryModal(h);break;case"lib-modal":window.closeLibModal&&window.closeLibModal(h);break;case"\
branch-modal":window.closeBranchModal&&window.closeBranchModal(h);break;case"batch-modal":window.closeBatchModal&&
window.closeBatchModal(h);break;case"rich-paste-modal":window.closeRichPasteModal&&window.closeRichPasteModal(
h);break;case"marker-modal":window.closeMarkerModal&&window.closeMarkerModal(h);break;case"thread-mo\
dal":window.closeThreadModal&&window.closeThreadModal(h);break;case"model-modal":window.closeModelModal&&
window.closeModelModal(h);break;case"token-detail-modal":closeTokenDetail(h);break;case"encryption-s\
tatus-modal":closeEncryptionModal(h);break;case"python-exec-modal":closePythonExecDetail(h);break;case"\
skill-modal":window.closeSkillModal&&window.closeSkillModal(h);break;case"project-modal":window.closeProjectModal?
window.closeProjectModal(h):hideModal(f);break;case"move-thread-project-modal":window.closeMoveThreadProjectModal?
window.closeMoveThreadProjectModal():hideModal(f);break;case"compression-modal":window.closeCompressionModal&&
window.closeCompressionModal(h);break;case"math-steps-config-modal":window.closeMathStepsModal?window.
closeMathStepsModal(h):hideModal(f);break;case"prompt-cache-modal":window.closePromptCacheModal?window.
closePromptCacheModal(h):hideModal(f);break;case"bot-admin-modal":window.closeBotAdminModal&&window.
closeBotAdminModal(h);break;case"bot-log-modal":window.closeBotLogModal&&window.closeBotLogModal(h);
break;case"mcp-decision-modal":typeof submitMcpDecision=="function"?submitMcpDecision("deny"):hideModal(
f);break;case"api-key-required-modal":{const v=get("api-key-modal-cancel-btn");v&&typeof v.onclick==
"function"?v.click():hideModal(f);break}case"lyria-studio-modal":window.closeLyriaStudio&&window.closeLyriaStudio();
break;case"voice-studio-modal":window.AudioSettingsPopover&&window.AudioSettingsPopover.close();break;case"\
version-update-modal":const w=localStorage.getItem("app_version")||"";w&&localStorage.setItem("versi\
on_notified",w),hideModal(f);break;default:hideModal(f);break}},"closeModalById");window.addEventListener(
"popstate",f=>{var $,T;const h=($=f.state)==null?void 0:$.settingsModelPicker;if(location.pathname===
"/settings"&&settingsModelPickerTargets.includes(h)){const P=l(()=>openSettingsModelPicker(h,!0),"re\
storePicker");(T=get("settings-modal"))!=null&&T.classList.contains("modal-open")?P():window.openSettingsModal().
then(()=>{var F;location.pathname==="/settings"&&((F=history.state)==null?void 0:F.settingsModelPicker)===
h&&P()});return}settingsModelPickerTarget&&window.closeModelModal(!0);let w=!1;Object.values(on).forEach(
P=>{const F=get(P.id);F&&F.classList.contains("modal-open")&&location.pathname!==Object.keys(on).find(
H=>on[H].id===P.id)&&(bi(P.id,!0),w=!0)});const v=location.pathname.match(/^\/c\/(.+)$/),S=location.
pathname.match(/^\/p\/(.+)$/);if(v){const P=decodeURIComponent(v[1]);String(currentThreadId)!==String(
P)&&loadMessages(P,{skipHistory:!0})}else if(S){const P=decodeURIComponent(S[1]);typeof window.openProjectView==
"function"&&window.openProjectView(P,{skipHistory:!0})}else location.pathname==="/"&&(typeof window.
closeProjectView=="function"&&window.closeProjectView({skipHistory:!0}),currentThreadId&&startNewChat(
{skipHistory:!0}));const A=on[location.pathname];if(A){const P=get(A.id);P&&!P.classList.contains("m\
odal-open")&&A.open()}}),document.addEventListener("keydown",f=>{f.key==="Escape"&&settingsModelPickerTarget&&
(f.preventDefault(),window.closeModelModal())});const yi=location.pathname;on[yi]&&(history.replaceState(
{},"","/"),setTimeout(()=>on[yi].open(),500)),get("easy-login-generate")&&(get("easy-login-generate").
onclick=async()=>{const f=get("easy-login-mins"),h=f?parseInt(f.value||"5",10):5;if(!confirm(`\u7C21\u6613\u30ED\u30B0\u30A4\u30F3\
\u3092${h}\u5206\u9593\u6709\u52B9\u306B\u3057\u307E\u3059\u304B\uFF1F`))return;const v=await(await apiFetch(
"/api/easy_login",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({minutes:h})})).
json();v&&v.temp_password?(get("easy-login-code").textContent=v.temp_password,get("easy-login-exp").
textContent=v.expires_at||"",get("easy-login-result").classList.remove("hidden")):showToast("\u7C21\u6613\u30ED\u30B0\u30A4\u30F3\u306E\
\u767A\u884C\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",!0)}),get("easy-login-cancel")&&(get(
"easy-login-cancel").onclick=async()=>{if(!confirm("\u73FE\u5728\u306E\u4E00\u6642\u30D1\u30B9\u30EF\u30FC\u30C9\u767A\u884C\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3059\u304B\uFF1F"))
return;const h=await(await apiFetch("/api/easy_login",{method:"POST",headers:{"Content-Type":"applic\
ation/json"},body:JSON.stringify({cancel:!0})})).json();if(h&&h.cancelled){const w=get("easy-login-r\
esult");w&&w.classList.add("hidden"),showToast("\u7C21\u6613\u30ED\u30B0\u30A4\u30F3\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F",
"success")}else showToast("\u30AD\u30E3\u30F3\u30BB\u30EB\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)});const Ki=4,Ji=5*1024*1024,ei=10*1024*1024;function wi(f,h,w,v=!1){let S=[];const A=l(()=>{
w&&(w.innerHTML="",S.forEach((T,P)=>{const F=document.createElement("div");if(/^image\/(png|jpeg|webp|gif)$/.
test(T.file.type||"")){F.className="relative w-16 h-16 rounded border border-gray-600 overflow-hidde\
n";const Z=document.createElement("img");Z.src=T.url,Z.alt=T.file.name,Z.className="w-full h-full ob\
ject-cover",F.appendChild(Z)}else{F.className="relative w-24 h-16 rounded border border-gray-600 bg-\
gray-900 flex flex-col items-center justify-center px-1.5 text-center overflow-hidden";const Z=document.
createElement("i");Z.className="fas fa-file text-gray-300 text-base mb-1";const K=document.createElement(
"span");K.className="text-[9px] text-gray-300 leading-tight truncate w-full",K.textContent=T.file.name||
"file",K.title=T.file.name||"file",F.appendChild(Z),F.appendChild(K)}const V=document.createElement(
"button");V.type="button",V.className="absolute top-0 right-0 bg-black/70 text-white text-[10px] lea\
ding-none px-1 py-0.5",V.textContent="\xD7",V.onclick=()=>{T.url&&URL.revokeObjectURL(T.url),S.splice(
P,1),A()},F.appendChild(V),w.appendChild(F)}))},"render"),$=l(T=>{for(const P of Array.from(T||[])){
if(!v&&!/^image\/(png|jpeg|webp|gif)$/.test(P.type)){showToast("PNG\u30FBJPEG\u30FBWebP\u30FBGIF \u306E\u753B\u50CF\u3092\u9078\u629E\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);continue}if(!v&&P.size>Ji){showToast("\u753B\u50CF\u306F1\u679A5MB\u307E\u3067\u3067\u3059",
"error",!0);continue}if(S.length>=Ki){showToast(v?"\u6DFB\u4ED8\u3067\u304D\u308B\u30D5\u30A1\u30A4\u30EB\u306F4\u4EF6\u307E\u3067\u3067\u3059":
"\u6DFB\u4ED8\u3067\u304D\u308B\u753B\u50CF\u306F4\u679A\u307E\u3067\u3067\u3059","error",!0);break}
S.push({file:P,url:/^image\/(png|jpeg|webp|gif)$/.test(P.type||"")?URL.createObjectURL(P):""})}A()},
"addFiles");return f&&h&&(f.onclick=()=>h.click(),h.onchange=T=>{$(T.target.files),T.target.value=""}),
{addFiles:$,files:l(()=>S.map(T=>T.file),"files"),clear:l(()=>{S.forEach(T=>{T.url&&URL.revokeObjectURL(
T.url)}),S=[],A()},"clear")}}l(wi,"createFbImagePicker");function vi(f,h){!f||!h||f.addEventListener(
"paste",w=>{const v=w.clipboardData||window.clipboardData,S=v&&v.items;if(!S)return;const A=[];for(let $=0;$<
S.length;$++)if(S[$].kind==="file"){const T=S[$].getAsFile();T&&A.push(T)}A.length>0&&(w.preventDefault(),
h.addFiles(A))})}l(vi,"bindFeedbackImagePaste");async function Xi(f,h,w,v){const S={filename:h.name||
"file",size:h.size};w!=null&&(S.reply_id=w);const A=await apiFetch(`/api/feedback/${encodeURIComponent(
f)}/images/chunk/init`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(
S)});if(!A.ok)return!1;const $=await A.json().catch(()=>null);if(!$||!$.upload_id)return!1;const T=Number(
$.chunk_size)||ei,P=Number($.total_chunks)||0;for(let V=0;V<P;V++){const Z=V*T,K=Math.min(h.size,Z+T),
X=new FormData;if(X.append("upload_id",$.upload_id),X.append("index",String(V)),w!=null&&X.append("r\
eply_id",String(w)),X.append("chunk",h.slice(Z,K),h.name||"chunk"),!(await apiFetch(`/api/feedback/${encodeURIComponent(
f)}/images/chunk`,{method:"POST",body:X})).ok)return!1;typeof v=="function"&&v((V+1)/Math.max(P,1))}
const F={upload_id:$.upload_id};return w!=null&&(F.reply_id=w),(await apiFetch(`/api/feedback/${encodeURIComponent(
f)}/images/chunk/complete`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(
F)})).ok}l(Xi,"uploadFbFileChunked");async function xi(f,h,w={}){var v;try{const S=!!(w.allowChunk&&
w.feedbackId),A=S?h.filter(T=>T.size<=ei):h,$=S?h.filter(T=>T.size>ei):[];if(A.length){const T=new FormData;
if(A.forEach(P=>T.append("images",P,P.name)),!(await apiFetch(f,{method:"POST",body:T})).ok)return!1}
for(let T=0;T<$.length;T++)if(!await Xi(w.feedbackId,$[T],(v=w.replyId)!=null?v:null,F=>{if(w.progress){
const H=68+Math.round((T+F)/$.length*22);w.progress.set(H,`\u30D5\u30A1\u30A4\u30EB\u3092\u5206\u5272\u9001\u4FE1\u3057\u3066\u3044\u307E\u3059\uFF08${T+
1}/${$.length}\u30FB${Math.round(F*100)}%\uFF09`)}}))return!1;return!0}catch{return!1}}l(xi,"uploadF\
bImages");const ti=wi(get("fb-images-add"),get("fb-images-input"),get("fb-images-list"),!!isAdminUser);
vi(get("fb-message"),ti);function Yi(f){const h=String(f||"");if(!h)return;const w=`[data-feedback-i\
d="${h.replace(/["\\]/g,"\\$&")}"]`,v=l(()=>document.querySelector(w),"findRow"),S=l(()=>{const F=v();
return F?(F.hidden&&(get("fb-search")&&(get("fb-search").value=""),get("fb-admin-search")&&(get("fb-\
admin-search").value=""),get("fb-admin-status-filter")&&(get("fb-admin-status-filter").value="all"),
Bn(),An()),typeof jumpToSetting=="function"?jumpToSetting("feedback",F):(F.scrollIntoView({behavior:"\
smooth",block:"center"}),F.classList.add("settings-jump-highlight"),setTimeout(()=>F.classList.remove(
"settings-jump-highlight"),2e3)),!0):!1},"reveal");if(S())return;const A=get("settings-modal");!(A&&
(A.classList.contains("modal-open")||A.classList.contains("modal-prep")))&&typeof window.openSettingsModal==
"function"&&window.openSettingsModal();let T=0;const P=setInterval(()=>{T++,(S()||T>=40)&&clearInterval(
P)},150)}l(Yi,"openFeedbackById"),get("fb-submit").onclick=async()=>{const f=get("fb-title").value.trim(),
h=get("fb-message").value.trim();if(!h){showToast("\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u5185\u5BB9\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}const w=l(F=>{try{window.ActivityLog&&window.ActivityLog.log("change",{tab:"feedb\
ack",state:F})}catch{}},"logFeedback"),v={title:f,message:h,client:"web",version:window.CHAT_CONFIG&&
window.CHAT_CONFIG.appVersion||""},S=get("fb-attach-logs"),A=S&&S.checked&&window.ActivityLog?window.
ActivityLog.feedbackPayload():null;A&&(v.client_logs=A);const $=get("fb-attach-chat"),T=!!($&&$.checked);
if(T&&!currentThreadId){showToast("\u30B3\u30D4\u30FC\u3092\u9001\u4FE1\u3059\u308B\u30C1\u30E3\u30C3\u30C8\u304C\u958B\u304B\u308C\u3066\u3044\u307E\u305B\u3093",
"error",!0);return}T&&(v.chat_copy=window.ActivityLog?window.ActivityLog.chatCopyPayload(currentThreadId):
{client:"web",thread_id:String(currentThreadId)});const P=typeof window.showTopProgress=="function"?
window.showTopProgress("\u9001\u4FE1\u5185\u5BB9\u3092\u6E96\u5099\u3057\u3066\u3044\u307E\u3059"):null;
P==null||P.set(8,"\u9001\u4FE1\u5185\u5BB9\u3092\u6E96\u5099\u3057\u3066\u3044\u307E\u3059"),w("star\
t");try{P==null||P.set(22,"\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u3092\u9001\u4FE1\u3057\u3066\u3044\u307E\u3059"),
P==null||P.ramp(58,"\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u3092\u9001\u4FE1\u3057\u3066\u3044\u307E\u3059");
const F=await apiFetch("/api/feedback",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.
stringify(v)}),H=F.ok?await F.clone().json().catch(()=>({})):{};P==null||P.set(F.ok?62:92,F.ok?"\u30D5\u30A3\u30FC\u30C9\
\u30D0\u30C3\u30AF\u3092\u53D7\u3051\u4ED8\u3051\u307E\u3057\u305F":"\u9001\u4FE1\u7D50\u679C\u3092\u78BA\u8A8D\u3057\u3066\u3044\u307E\u3059");
const V=ti.files(),Z={count:V.length,saved:!0};F.ok&&Z.count&&(P==null||P.set(68,`\u30D5\u30A1\u30A4\u30EB\u3092\u9001\u4FE1\u3057\u3066\u3044\u307E\u3059\uFF08${Z.
count}\u4EF6\uFF09`),isAdminUser||P==null||P.ramp(90,`\u753B\u50CF\u3092\u9001\u4FE1\u3057\u3066\u3044\u307E\u3059\uFF08${Z.
count}\u679A\uFF09`),Z.saved=await xi(`/api/feedback/${H.public_id}/images`,V,{allowChunk:!!isAdminUser,
feedbackId:H.public_id,progress:P})),P==null||P.set(92,"\u9001\u4FE1\u7D50\u679C\u3092\u78BA\u8A8D\u3057\u3066\u3044\u307E\u3059");
const K=F.ok&&H.public_id?H:null;if(!(window.ActivityLog?await window.ActivityLog.reportFeedback(F,A,
T,Z,K?()=>Yi(K.public_id):null):F.ok)){w("error"),P==null||P.fail("\u9001\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
return}w("done"),P==null||P.done("\u9001\u4FE1\u3057\u307E\u3057\u305F"),get("fb-title").value="",get(
"fb-message").value="",ti.clear(),$&&($.checked=!1),S&&(S.checked=!0),xn()}catch{w("error"),P==null||
P.fail("\u9001\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F"),showToast("\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u306E\u9001\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}};async function ki(f){if(!confirm(`\u3053\u306E\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u3092\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F
\u4E00\u7DD2\u306B\u9001\u4FE1\u3057\u305F\u64CD\u4F5C\u30ED\u30B0\u3068\u30C1\u30E3\u30C3\u30C8\u306E\u30B3\u30D4\u30FC\u3082\u524A\u9664\u3055\u308C\u307E\u3059\u3002`))
return;if(!(await apiFetch(`/api/feedback/${f}`,{method:"DELETE"})).ok){showToast("\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u3092\u524A\u9664\u3067\u304D\u307E\u305B\u3093\u3067\u3057\
\u305F","error",!0);return}showToast("\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u3092\u524A\u9664\u3057\u307E\u3057\u305F",
"success"),xn()}l(ki,"deleteFeedback");const Qi="\u4FDD\u5B58\u671F\u9593\u5185\u306E\u64CD\u4F5C\u30ED\u30B0\u3092\u4E00\u7DD2\u306B\u9001\u4FE1\u3059\u308B";
let ni=[];function _i(f,h){const w=f.replies||[];return w.length?`<div class="fb-replies mt-2 space-\
y-2 border-l-2 border-gray-700 pl-2">${w.map(v=>{const S=v.role==="admin"?h&&v.author?`\u7BA1\u7406\u8005 (${v.
author})`:"\u7BA1\u7406\u8005":h?"\u9001\u4FE1\u8005":"\u3042\u306A\u305F",A=h?[v.log_file&&`\u64CD\u4F5C\u30ED\u30B0: ${v.
log_file}`,v.chat_file&&`\u30C1\u30E3\u30C3\u30C8\u306E\u30B3\u30D4\u30FC: ${v.chat_file}`,v.image_dir&&
`\u6DFB\u4ED8\u753B\u50CF\uFF08${v.image_count}\u679A\uFF09: ${v.image_dir}`]:[v.image_count&&`\u6DFB\u4ED8\u753B\u50CF:\
 ${v.image_count}\u679A`];return`<div class="text-[11px]"><div class="text-gray-400">${escapeHtml(S)}\
 / ${escapeHtml(v.created_at||"")}</div><div class="text-sm whitespace-pre-wrap ${v.role==="admin"?"\
text-green-300":"text-gray-200"}">${escapeHtml(v.message)}</div>${A.filter(Boolean).map($=>`<div cla\
ss="${h?"text-amber-300":"text-gray-400"}">${escapeHtml($)}</div>`).join("")}</div>`}).join("")}</di\
v>`:""}l(_i,"feedbackRepliesHtml");function Si(f=!1){return`<div class="fb-reply-form mt-2 space-y-2\
">
                    <textarea class="fb-reply-message w-full bg-gray-900 border border-gray-700 roun\
ded px-2 py-1 text-xs text-white" rows="2" placeholder="\u8FD4\u4FE1\u5185\u5BB9"></textarea>
                    <div>
                        <input type="file" class="fb-reply-images-input hidden"${f?"":' accept="imag\
e/png,image/jpeg,image/webp,image/gif"'} multiple>
                        <button type="button" class="fb-reply-images-add bg-gray-700 hover:bg-gray-6\
00 text-white rounded px-3 py-1 text-xs"><i class="fas ${f?"fa-paperclip":"fa-image"} mr-1"></i>${f?
"\u30D5\u30A1\u30A4\u30EB\u3092\u6DFB\u4ED8":"\u753B\u50CF\u3092\u6DFB\u4ED8"}</button>
                        <span class="text-[10px] text-gray-500 ml-2">${f?"\u4EFB\u610F\u306E\u30D5\u30A1\u30A4\u30EB\u30014\u4EF6\u307E\u3067\u3001\u30B5\u30A4\u30BA\u5236\u9650\u306A\u3057\uFF08\u5927\u5BB9\u91CF\u306F\u5206\
\u5272\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\uFF09":"PNG\u30FBJPEG\u30FBWebP\u30FBGIF\u30014\u679A\u307E\u3067\u30011\u679A5MB\u307E\u3067"}\
</span>
                        <div class="fb-reply-images-list flex flex-wrap gap-2 mt-2"></div>
                    </div>
                    <label class="flex items-start gap-2 cursor-pointer">
                        <input type="checkbox" class="fb-reply-logs accent-amber-500 mt-0.5 shrink-0\
">
                        <span>
                            <span class="block text-xs font-bold text-white">${Qi}</span>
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
                </div>`}l(Si,"feedbackReplyFormHtml");function Ci(f,h,w=!1){const v=h.querySelector(
".fb-reply-form");if(!v)return;const S=v.querySelector(".fb-reply-logs"),A=v.querySelector(".fb-repl\
y-logs-note"),$=!!(window.ActivityLog&&window.ActivityLog.canAttach());S.disabled=!$,A.textContent=$?
"\u30C1\u30A7\u30C3\u30AF\u3057\u305F\u3068\u304D\u3060\u3051\u3001\u300C\u30ED\u30B0\u306E\u53CE\u96C6\u3092\u5F37\u5316\u300D\u3067\u8A18\u9332\u3057\u305F\u4FDD\u5B58\u671F\u9593\u5185\u306E\u30ED\u30B0\u3092\u8FD4\u4FE1\u3068\u4E00\u7DD2\u306B\u9001\u4FE1\u3057\u307E\u3059\u3002":
"\u300C\u30ED\u30B0\u306E\u53CE\u96C6\u3092\u5F37\u5316\u300D\u304C\u30AA\u30D5\u306E\u305F\u3081\u3001\u30ED\u30B0\u306F\u9001\u4FE1\u3067\u304D\u307E\u305B\u3093\u3002";
const T=wi(v.querySelector(".fb-reply-images-add"),v.querySelector(".fb-reply-images-input"),v.querySelector(
".fb-reply-images-list"),w);vi(v.querySelector(".fb-reply-message"),T),ni.push(T);const P=v.querySelector(
".fb-reply-send");P.onclick=async()=>{const F=v.querySelector(".fb-reply-message").value.trim();if(!F){
showToast("\u8FD4\u4FE1\u5185\u5BB9\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044","error",!0);
return}const H={message:F,client:"web",version:window.CHAT_CONFIG&&window.CHAT_CONFIG.appVersion||""},
V=S.checked&&window.ActivityLog?window.ActivityLog.feedbackPayload():null;V&&(H.client_logs=V);const Z=v.
querySelector(".fb-reply-chat").checked;if(Z&&!currentThreadId){showToast("\u30B3\u30D4\u30FC\u3092\u9001\u4FE1\u3059\u308B\u30C1\u30E3\u30C3\u30C8\u304C\u958B\u304B\u308C\u3066\u3044\u307E\u305B\u3093",
"error",!0);return}Z&&(H.chat_copy=window.ActivityLog?window.ActivityLog.chatCopyPayload(currentThreadId):
{client:"web",thread_id:String(currentThreadId)});const K=T.files();P.disabled=!0;try{const X=await apiFetch(
`/api/feedback/${f.public_id}/replies`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.
stringify(H)}),ne=await X.json().catch(()=>({}));if(!X.ok){showToast(ne.error||"\u8FD4\u4FE1\u3092\u9001\u4FE1\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F",
"error",!0);return}const ee=!K.length||await xi(`/api/feedback/${f.public_id}/replies/${ne.reply_id}\
/images`,K,{allowChunk:!!w,feedbackId:f.public_id,replyId:ne.reply_id}),he=[];if(V&&ne.logs_saved===
!1&&he.push("\u30ED\u30B0"),ee||he.push("\u753B\u50CF"),Z&&ne.chat_copy_saved!==!0&&he.push("\u30C1\u30E3\u30C3\u30C8\u306E\u30B3\u30D4\
\u30FC"),he.length)showToast(`\u8FD4\u4FE1\u3092\u9001\u4FE1\u3057\u307E\u3057\u305F\uFF08${he.join(
"\u3068")}\u306F\u4FDD\u5B58\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\uFF09`,"error",!0);else{
const oe=["\u8FD4\u4FE1"];Z&&oe.push("\u30C1\u30E3\u30C3\u30C8\u306E\u30B3\u30D4\u30FC"),V&&oe.push(
`\u4FDD\u5B58\u671F\u9593\u5185\u306E\u30ED\u30B0\uFF08${typeof ne.logs_count=="number"?ne.logs_count:
V.entries.length}\u4EF6\uFF09`),K.length&&oe.push(`\u753B\u50CF\uFF08${K.length}\u679A\uFF09`),showToast(
oe.join(oe.length>2?"\u3001":"\u3068")+"\u3092\u9001\u4FE1\u3057\u307E\u3057\u305F","success")}xn()}finally{
P.disabled=!1}}}l(Ci,"bindFeedbackReply");let Jt=[],rn=!1;const Zi="\u6DFB\u4ED8\u3057\u305F\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u4E00\u89A7\u3068\u95A2\u9023\u753B\u50CF\u306E\u5185\u5BB9\u3092\u78BA\u8A8D\u3057\u3001\u5168\u4F53\u306E\u6982\u8981\u3001\
\u4E3B\u306A\u8981\u671B\u30FB\u4E0D\u5177\u5408\u306E\u50BE\u5411\u3001\u512A\u5148\u5EA6\u3084\u5BFE\u5FDC\u72B6\u6CC1\u304C\u5206\u304B\u308B\u3088\u3046\u306B\u8981\u7D04\u3057\u3066\u304F\u3060\u3055\u3044\u3002",
es="\u6DFB\u4ED8\u3057\u305F\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u4E00\u89A7\u306E\u5185\u5BB9\u3092\u78BA\u8A8D\u3057\u3001\u5168\u4F53\u306E\u6982\u8981\u3001\u4E3B\u306A\u8981\u671B\u30FB\u4E0D\u5177\u5408\u306E\u50BE\u5411\u3001\u512A\u5148\u5EA6\u3084\u5BFE\u5FDC\u72B6\u6CC1\u304C\u5206\u304B\u308B\u3088\u3046\u306B\u8981\u7D04\u3057\u3066\u304F\u3060\u3055\u3044\u3002";
function ts(f,h){const w=[f.public_id||"",f.title||"",f.message||"",f.status||"",f.status==="resolve\
d_unreleased"?"resolved\uFF08non-released\uFF09":"",f.created_at||""];return h&&(f.agent_name&&w.push(
`agent:${f.agent_name}`),f.handled_by&&w.push(f.handled_by),f.user_id!==void 0&&f.user_id!==null&&w.
push(`user:${f.user_id}`)),(f.replies||[]).forEach(v=>{w.push(v.message||""),h&&v.author&&w.push(v.author)}),
w.join(`
`).toLowerCase()}l(ts,"feedbackSearchHaystack");function ii(f,h,w){const v=String(h||"").trim().toLowerCase().
split(/\s+/).filter(Boolean);if(!v.length)return!0;const S=ts(f,w);return v.every(A=>S.includes(A))}
l(ii,"feedbackMatchesQuery");function Ti(f,h){const w=f.status||"new";return h==="all"||(h==="unreso\
lved"?["new","in_review","replied"].includes(w):w===h)}l(Ti,"feedbackMatchesStatus");function Bn(){const f=get(
"fb-list"),h=get("fb-empty"),w=get("fb-summarize-btn");if(!f)return;const v=get("fb-search")?get("fb\
-search").value:"",S=typeof Jt!="undefined"&&Array.isArray(Jt)?Jt:[],A=new Map(S.map(P=>[String(P.public_id||
P.id||""),P]));let $=0;f.querySelectorAll("[data-feedback-id]").forEach(P=>{const F=A.get(P.dataset.
feedbackId||""),H=!F||ii(F,v,!1);P.hidden=!H,H&&$++});const T=typeof rn!="undefined"&&rn;h&&h.classList.
toggle("hidden",T||$!==0),w&&(w.disabled=$===0)}l(Bn,"filterUserFeedback");function An(){const f=get(
"fb-admin-list"),h=get("fb-admin-empty"),w=get("fb-admin-summarize-btn");if(!f)return;const v=get("f\
b-admin-status-filter")?get("fb-admin-status-filter").value:"all",S=get("fb-admin-search")?get("fb-a\
dmin-search").value:"",A=typeof Jt!="undefined"&&Array.isArray(Jt)?Jt:[],$=new Map(A.map(P=>[String(
P.public_id||P.id||""),P]));let T=0;f.querySelectorAll("[data-feedback-status]").forEach(P=>{const F=$.
get(P.dataset.feedbackId||""),H=F?Ti(F,v):v==="all"||(v==="unresolved"?["new","in_review","replied"].
includes(P.dataset.feedbackStatus):P.dataset.feedbackStatus===v),V=!F||ii(F,S,!0),Z=H&&V;P.hidden=!Z,
Z&&T++}),h&&h.classList.toggle("hidden",T!==0),w&&(w.disabled=T===0)}l(An,"filterAdminFeedback");function ns(f,h){
const w=[`# \u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u4E00\u89A7\uFF08${f.length}\u4EF6\uFF09`,""];
return f.forEach((v,S)=>{const A=String(v.public_id||v.id||""),$=v.status==="resolved_unreleased"?"r\
esolved\uFF08non-released\uFF09":v.status||"new";w.push(`## ${S+1}. ${v.title||"No Title"}`),w.push(
`- ID: ${A}`),w.push(`- \u30B9\u30C6\u30FC\u30BF\u30B9: ${$}`),v.created_at&&w.push(`- \u4F5C\u6210\u65E5\u6642: ${v.
created_at}`);const T=Array.isArray(v.images)?v.images:[];T.length&&w.push(`- \u6DFB\u4ED8\u753B\u50CF: ${T.
map(F=>`feedback_${A}_${F}`).join(", ")}`),w.push("","### \u672C\u6587",String(v.message||""),"");const P=Array.
isArray(v.replies)?v.replies:[];P.length&&(w.push("### \u8FD4\u4FE1",""),P.forEach((F,H)=>{const V=F.
role==="admin"?h&&F.author?`\u7BA1\u7406\u8005 (${F.author})`:"\u7BA1\u7406\u8005":h?"\u9001\u4FE1\u8005":
"\u3042\u306A\u305F";w.push(`#### \u8FD4\u4FE1 ${H+1}\uFF08${V}${F.created_at?` / ${F.created_at}`:""}\
\uFF09`);const Z=Array.isArray(F.images)?F.images:[];Z.length&&w.push(`- \u6DFB\u4ED8\u753B\u50CF: ${Z.
map(K=>`feedback_${A}_reply_${F.id}_${K}`).join(", ")}`),w.push("",String(F.message||""),"")}))}),w.
join(`
`)}l(ns,"buildFeedbackSummaryMarkdown");function is(f){const h=String(f||"").split(".").pop().toLowerCase();
return h==="png"?"image/png":h==="jpg"||h==="jpeg"?"image/jpeg":h==="webp"?"image/webp":h==="gif"?"i\
mage/gif":"application/octet-stream"}l(is,"feedbackImageMimeFromName");async function Mi(f,h){const w=f&&
get("fb-admin-status-filter")?get("fb-admin-status-filter").value:"all",v=f?get("fb-admin-search")?get(
"fb-admin-search").value:"":get("fb-search")?get("fb-search").value:"",A=(typeof Jt!="undefined"&&Array.
isArray(Jt)?Jt:[]).filter(T=>(!f||Ti(T,w))&&ii(T,v,f));if(!A.length){showToast("\u8981\u7D04\u5BFE\u8C61\u306E\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u304C\u3042\u308A\u307E\u305B\u3093",
"error",!0);return}const $=h?h.innerHTML:"";h&&(h.disabled=!0,h.innerHTML='<i class="fas fa-spinner \
fa-spin mr-1"></i>\u6E96\u5099\u4E2D...');try{const T=new Date,P=l(be=>String(be).padStart(2,"0"),"p\
ad"),F=`${T.getFullYear()}${P(T.getMonth()+1)}${P(T.getDate())}_${P(T.getHours())}${P(T.getMinutes())}${P(
T.getSeconds())}`,H=ns(A,f),V=new File([H],`feedback_summary_${F}.md`,{type:"text/markdown;charset=u\
tf-8",lastModified:Date.now()}),Z=[];A.forEach(be=>{const ye=String(be.public_id||be.id||"");ye&&((Array.
isArray(be.images)?be.images:[]).forEach(Re=>{Z.push({url:`/api/feedback/${encodeURIComponent(ye)}/i\
mages/${encodeURIComponent(Re)}`,filename:`feedback_${ye}_${Re}`})}),(Array.isArray(be.replies)?be.replies:
[]).forEach(Re=>{!Re||!Re.id||(Array.isArray(Re.images)?Re.images:[]).forEach(Je=>{Z.push({url:`/api\
/feedback/${encodeURIComponent(ye)}/replies/${encodeURIComponent(Re.id)}/images/${encodeURIComponent(
Je)}`,filename:`feedback_${ye}_reply_${Re.id}_${Je}`})})}))});const K=[];let X=0;for(const be of Z)try{
const ye=await apiFetch(be.url);if(!ye.ok){X++;continue}const Re=ye.headers?ye.headers.get("content-\
type"):null,Je=Re&&Re.startsWith("image/")?Re:is(be.filename),Ze=await ye.arrayBuffer();K.push(new File(
[Ze],be.filename,{type:Je,lastModified:Date.now()}))}catch{X++}const ne=K.length?Zi:es,ee=get("promp\
t-input");if(ee){const be=ee.value||"";ee.value=be.trim()?`${be.trimEnd()}

${ne}`:ne,ee.dispatchEvent(new Event("input",{bubbles:!0}))}typeof Ie=="function"&&Ie();const he=[V,
...K];if(await handleFiles(he,{openModal:!1}),ee)try{ee.focus()}catch{}const oe=K.length?`\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\uFF08${A.
length}\u4EF6\u30FB\u753B\u50CF${K.length}\u679A\uFF09`:`\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\uFF08${A.
length}\u4EF6\uFF09`;X>0?showToast(`${oe}\u3092\u30C1\u30E3\u30C3\u30C8\u306B\u6DFB\u4ED8\u3057\u307E\u3057\u305F\uFF08\u753B\u50CF${X}\
\u679A\u306E\u53D6\u5F97\u306B\u5931\u6557\uFF09\u3002\u5185\u5BB9\u3092\u78BA\u8A8D\u3057\u3066\u9001\u4FE1\u3057\u3066\u304F\u3060\u3055\u3044\u3002`,
"info"):showToast(`${oe}\u3092\u30C1\u30E3\u30C3\u30C8\u306B\u6DFB\u4ED8\u3057\u307E\u3057\u305F\u3002\u5185\u5BB9\u3092\u78BA\u8A8D\u3057\u3066\u9001\u4FE1\u3057\u3066\u304F\u3060\u3055\u3044\u3002`,
"success")}catch(T){console.error("[FeedbackSummary] failed:",T),showToast("\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u306E\u8981\u7D04\u6E96\u5099\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}finally{h&&(h.innerHTML=$,h.disabled=!1),Bn(),An()}}l(Mi,"prepareFeedbackSummaryInChat"),
get("fb-search")&&(get("fb-search").oninput=Bn),get("fb-summarize-btn")&&(get("fb-summarize-btn").onclick=
()=>Mi(!1,get("fb-summarize-btn"))),get("fb-admin-status-filter")&&(get("fb-admin-status-filter").onchange=
An),get("fb-admin-search")&&(get("fb-admin-search").oninput=An),get("fb-admin-summarize-btn")&&(get(
"fb-admin-summarize-btn").onclick=()=>Mi(!0,get("fb-admin-summarize-btn")));let si=0,Li=!1;function Ai(f,h=3){
const w=[{meta:52,title:68,body1:96,body2:74},{meta:46,title:60,body1:92,body2:64},{meta:58,title:74,
body1:98,body2:80}];return Array.from({length:h},(v,S)=>{const A=w[S%w.length],$=f?'<div class="fb-s\
keleton-actions"><div class="fb-skeleton-pill fb-skeleton-shimmer" style="width:6rem"></div><div cla\
ss="fb-skeleton-pill fb-skeleton-shimmer" style="width:4.5rem"></div><div class="fb-skeleton-pill fb\
-skeleton-shimmer" style="width:3rem"></div></div>':'<div class="fb-skeleton-line fb-skeleton-meta f\
b-skeleton-shimmer" style="width:28%"></div>';return`<div class="fb-skeleton-item" aria-hidden="true\
"><div class="fb-skeleton-line fb-skeleton-meta fb-skeleton-shimmer" style="width:${A.meta}%"></div>\
<div class="fb-skeleton-line fb-skeleton-title fb-skeleton-shimmer" style="width:${A.title}%"></div>\
<div class="fb-skeleton-line fb-skeleton-body fb-skeleton-shimmer" style="width:${A.body1}%"></div><\
div class="fb-skeleton-line fb-skeleton-body fb-skeleton-shimmer" style="width:${A.body2}%"></div>${$}\
</div>`}).join("")}l(Ai,"buildFeedbackSkeletonHtml");function ss(){const f=get("fb-list"),h=get("fb-\
empty"),w=get("fb-summarize-btn"),v=get("fb-admin-panel"),S=get("fb-admin-list"),A=get("fb-admin-emp\
ty"),$=get("fb-admin-summarize-btn");rn||!!(v&&!v.classList.contains("hidden"))?(A&&A.classList.add(
"hidden"),$&&($.disabled=!0),S&&(S.setAttribute("aria-busy","true"),S.innerHTML=Ai(!0)),h&&h.classList.
add("hidden")):(h&&h.classList.add("hidden"),w&&(w.disabled=!0),f&&(f.setAttribute("aria-busy","true"),
f.innerHTML=Ai(!1)))}l(ss,"renderFeedbackLoadingSkeleton");function as(f){if(!f)return;f.innerHTML="";
const h=document.createElement("div");h.className="p-2 rounded border border-gray-700 bg-gray-800/50\
 flex items-center justify-between gap-2 text-xs text-gray-300";const w=document.createElement("span");
w.textContent="\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u4E00\u89A7\u306E\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002";
const v=document.createElement("button");v.type="button",v.className="bg-gray-700 hover:bg-gray-600 \
text-white px-2 py-1 rounded text-xs shrink-0",v.textContent="\u518D\u8AAD\u307F\u8FBC\u307F",v.onclick=
()=>xn(),h.appendChild(w),h.appendChild(v),f.appendChild(h)}l(as,"renderFeedbackLoadError");function Ei(f){
if(!f)return"";const h=escapeHtml(f);return`<button type="button" class="fb-id-copy font-mono underl\
ine decoration-dotted underline-offset-2 hover:text-gray-200 cursor-pointer bg-transparent border-0 \
p-0 text-inherit" data-feedback-copy-id="${h}" title="\u30BF\u30C3\u30D7\u3057\u3066ID\u3092\u30B3\u30D4\u30FC" aria-label="ID\u3092\u30B3\u30D4\u30FC: ${h}\
">${h}</button>`}l(Ei,"feedbackIdButtonHtml");function $i(f,h){if(!f||!h)return;const w=f.querySelector(
".fb-id-copy");if(!w)return;const v=`ID: ${h}`;w.onclick=()=>{copyToClipboard(v,()=>showToast(`\u30B3\u30D4\u30FC\u3057\u307E\
\u3057\u305F: ${v}`,"success"),()=>showToast("ID\u306E\u30B3\u30D4\u30FC\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0))}}l($i,"bindFeedbackIdCopy");async function xn(){const f=++si,h=get("fb-list"),w=get("fb\
-admin-panel"),v=get("fb-admin-list"),S=!Li||(!h||!h.querySelector("[data-feedback-id]"))&&(!v||!v.querySelector(
"[data-feedback-id]"));S?ss():(h&&h.setAttribute("aria-busy","true"),v&&v.setAttribute("aria-busy","\
true"));let A;try{const T=await apiFetch("/api/feedback?all=1");if(!T.ok)throw new Error(`HTTP ${T.status}`);
A=await T.json()}catch(T){if(f!==si)return;if(console.error("[feedback] load failed",T&&T.message?T.
message:T),h&&h.setAttribute("aria-busy","false"),v&&v.setAttribute("aria-busy","false"),S){const P=rn||
!!(w&&!w.classList.contains("hidden"));as(P?v:h)}return}if(f!==si)return;ni.forEach(T=>T.clear()),ni=
[],Jt=Array.isArray(A.items)?A.items:[],rn=!!A.is_admin,Li=!0;const $=get("fb-mine-controls");$&&$.classList.
toggle("hidden",rn),h&&(h.setAttribute("aria-busy","false"),h.innerHTML="",(A.items||[]).filter(T=>!A.
is_admin||T.user_id===void 0||T.user_id===null||!0).forEach(T=>{if(A.is_admin)return;const P=document.
createElement("div");P.className="p-2 rounded border border-gray-700 bg-gray-800/50",T.public_id?P.dataset.
feedbackId=String(T.public_id):T.id!==void 0&&T.id!==null&&(P.dataset.feedbackId=String(T.id)),P.innerHTML=
`<div class="text-[11px] text-gray-400">ID: ${Ei(T.public_id)} / ${T.created_at}</div><div class="fo\
nt-bold text-sm">${escapeHtml(T.title||"No Title")}</div><div class="text-sm whitespace-pre-wrap">${escapeHtml(
T.message)}</div><div class="text-[11px] text-gray-400 mt-1">Status: ${escapeHtml(T.status==="resolv\
ed_unreleased"?"resolved\uFF08non-released\uFF09":T.status)}</div>${T.image_count?`<div class="text-\
[11px] text-gray-400 mt-1">\u6DFB\u4ED8\u753B\u50CF: ${T.image_count}\u679A</div>`:""}${_i(T,!1)}${Si(
!!rn)}<div class="mt-2"><button type="button" class="fb-delete bg-red-700 hover:bg-red-600 text-whit\
e px-2 py-1 rounded text-[10px]">\u524A\u9664</button></div>`,$i(P,T.public_id);const F=P.querySelector(
".fb-delete");F&&(F.onclick=()=>ki(T.public_id)),Ci(T,P,!!rn),h.appendChild(P)})),Bn(),w&&v&&(v.setAttribute(
"aria-busy","false"),A.is_admin?(w.classList.remove("hidden"),v.innerHTML="",(A.items||[]).forEach(T=>{
const P=document.createElement("div");P.className="p-2 rounded border border-gray-700 bg-gray-800/50\
 space-y-2",P.dataset.feedbackStatus=T.status||"new",T.public_id?P.dataset.feedbackId=String(T.public_id):
T.id!==void 0&&T.id!==null&&(P.dataset.feedbackId=String(T.id)),P.innerHTML=`
                                <div class="text-[11px] text-gray-400">ID: ${Ei(T.public_id)} / ${T.
agent_name?`agent:${escapeHtml(T.agent_name)}`:`user:${T.user_id}`} / ${T.created_at}${T.handled_by?
` / \u5BFE\u5FDC: ${escapeHtml(T.handled_by)}`:""}</div>
                                <div class="font-bold text-sm">${escapeHtml(T.title||"No Title")}</d\
iv>
                                <div class="text-sm whitespace-pre-wrap">${escapeHtml(T.message)}</d\
iv>
                                ${[T.log_file&&`\u64CD\u4F5C\u30ED\u30B0: ${T.log_file}`,T.chat_file&&
`\u30C1\u30E3\u30C3\u30C8\u306E\u30B3\u30D4\u30FC: ${T.chat_file}`,T.image_dir&&`\u6DFB\u4ED8\u753B\u50CF\uFF08${T.
image_count}\u679A\uFF09: ${T.image_dir}`].filter(Boolean).map(Z=>`<div class="text-[11px] text-ambe\
r-300">${escapeHtml(Z)}</div>`).join("")}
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
                                ${_i(T,!0)}
                                ${Si(!0)}
                            `;const F=P.querySelector(".fb-status");F&&(F.value=T.status||"new");const H=P.
querySelector(".fb-save");H&&(H.onclick=async()=>{const Z=F?F.value:"new";await apiFetch(`/api/feedb\
ack/${T.public_id}/update`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(
{status:Z})}),xn()});const V=P.querySelector(".fb-delete");V&&(V.onclick=()=>ki(T.public_id)),$i(P,T.
public_id),Ci(T,P,!0),v.appendChild(P)}),An()):w.classList.add("hidden"))}l(xn,"loadFeedback"),window.
setupTOTP=async()=>{const h=await(await apiFetch("/api/2fa/totp/setup",{method:"POST"})).json();get(
"totp-qr").src=h.qr_image,get("totp-secret-disp").innerText=h.secret,get("totp-setup-area").classList.
remove("hidden")},window.enableTOTP=async()=>{const f=get("totp-verify-code").value;if(!f)return;(await apiFetch(
"/api/2fa/totp/enable",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(
{code:f})})).ok?(showToast("TOTP\u304C\u6709\u52B9\u306B\u306A\u308A\u307E\u3057\u305F","success"),get(
"totp-setup-area").classList.add("hidden"),get("totp-verify-code").value="",openSettingsModal()):showToast(
"\u8A8D\u8A3C\u30B3\u30FC\u30C9\u304C\u6B63\u3057\u304F\u3042\u308A\u307E\u305B\u3093","error",!0)},
window.registerWebAuthn=async()=>{const f=get("register-webauthn-btn"),h=get("webauthn-name"),w=h?String(
h.value||"").trim():"";try{f&&(f.disabled=!0);const v=await apiFetch("/api/2fa/webauthn/register/opt\
ions",{method:"POST"}),S=await v.json();if(!v.ok){showToast(S.error||"\u30D1\u30B9\u30AD\u30FC\u767B\u9332\u306E\u6E96\u5099\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0);return}const $=await(await ensureWebAuthnJson()).create({publicKey:S}),T=await apiFetch(
"/api/2fa/webauthn/register/verify",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.
stringify(Object.assign({},$,{name:w}))}),P=await T.json().catch(()=>({}));T.ok?(h&&(h.value=""),showToast(
"\u30D1\u30B9\u30AD\u30FC\u3092\u767B\u9332\u3057\u307E\u3057\u305F","success"),openSettingsModal()):
showToast(P.error||"\u30D1\u30B9\u30AD\u30FC\u767B\u9332\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}catch(v){showToast(`WebAuthn Error: ${v}`,"error",!0)}finally{f&&(f.disabled=!1)}},window.
removeWebAuthnCredential=async f=>{if(!f||!confirm("\u3053\u306E\u30D1\u30B9\u30AD\u30FC\u3092\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F"))
return;const h=await apiFetch("/api/2fa/webauthn/remove",{method:"POST",headers:{"Content-Type":"app\
lication/json"},body:JSON.stringify({id:f})}),w=await h.json().catch(()=>({}));if(h.ok){showToast("\u30D1\
\u30B9\u30AD\u30FC\u3092\u524A\u9664\u3057\u307E\u3057\u305F","success"),openSettingsModal();return}
showToast(w.error||"\u30D1\u30B9\u30AD\u30FC\u524A\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)},get("delete-account-btn")&&(get("delete-account-btn").onclick=async()=>{if(!confirm(`\u672C\u5F53\
\u306B\u30A2\u30AB\u30A6\u30F3\u30C8\u3092\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F
\u3053\u306E\u64CD\u4F5C\u306F\u53D6\u308A\u6D88\u305B\u307E\u305B\u3093\u3002`))return;let f;try{f=
await apiFetch(CHAT_CONFIG.urls.deleteAccount,{method:"POST"})}catch{showToast("\u901A\u4FE1\u30A8\u30E9\u30FC\u304C\u767A\u751F\u3057\u307E\u3057\u305F\u3002\u6642\u9593\u3092\u304A\u3044\u3066\u518D\
\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044\u3002","error",!0);return}if(f.ok){location.href="/";
return}let h={};try{h=await f.json()}catch{}if(h&&h.error==="turnstile_required"){showToast("\u30A2\u30AB\u30A6\u30F3\u30C8\u3092\u524A\
\u9664\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\u3002\u3057\u3070\u3089\u304F\u5F85\u3063\u3066\u304B\u3089\u518D\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044\u3002",
"error",!0);return}showToast(h.error||"\u30A2\u30AB\u30A6\u30F3\u30C8\u3092\u524A\u9664\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\u3002\u6642\u9593\u3092\u304A\u3044\u3066\u518D\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044\u3002",
"error",!0)}),get("prompt-input").onkeydown=f=>{if(f.isComposing)return;const h=get("prompt-input");
if(slashSuggestionsVisible){const w=get("slash-command-suggestions");if(f.key==="ArrowDown"){f.preventDefault(),
slashSelectedIndex=Math.min(slashSelectedIndex+1,visibleSlashCommands(lastSlashFilter||"").length-1),
showSlashCommandSuggestions(slashCommandSuggestionFilter(extractSlashCommandToken(h.value),h.value));
return}if(f.key==="ArrowUp"){f.preventDefault(),slashSelectedIndex=Math.max(slashSelectedIndex-1,0),
showSlashCommandSuggestions(slashCommandSuggestionFilter(extractSlashCommandToken(h.value),h.value));
return}if(f.key==="Enter"){f.preventDefault();const v=visibleSlashCommands(slashCommandSuggestionFilter(
extractSlashCommandToken(h.value),h.value));v[slashSelectedIndex]?selectSlashCommand(v[slashSelectedIndex].
id):v.length>0&&selectSlashCommand(v[0].id);return}if(f.key==="Escape"){f.preventDefault(),hideSlashCommandSuggestions();
return}}if(skillSuggestionsVisible){const w=h.value.trim();if(f.key==="ArrowDown"){f.preventDefault(),
skillSelectedIndex=skillSelectedIndex+1,showSkillSuggestions(w.substring(1));return}if(f.key==="Arro\
wUp"){f.preventDefault(),skillSelectedIndex=Math.max(skillSelectedIndex-1,0),showSkillSuggestions(w.
substring(1));return}if(f.key==="Enter"){f.preventDefault();const v=w.substring(1).toLowerCase(),S=loadedSkills.
filter(A=>A.name.toLowerCase().includes(v)||A.description&&A.description.toLowerCase().includes(v));
S[skillSelectedIndex]?selectSkillSuggestion(S[skillSelectedIndex]):S.length>0&&selectSkillSuggestion(
S[0]);return}if(f.key==="Escape"){f.preventDefault(),hideSkillSuggestions();return}}if(f.key==="Esca\
pe"&&pendingSlashCommand){f.preventDefault(),hidePendingSlashCommandIndicator();return}if(f.key==="E\
scape"&&ln){f.preventDefault(),Fn(!1,{focus:!0});return}f.key==="ArrowUp"&&(h.selectionStart===0||f.
ctrlKey)?promptHistory.length>0&&(historyIndex===-1&&(tempPrompt=h.value),historyIndex<promptHistory.
length-1&&(f.preventDefault(),historyIndex++,h.value=promptHistory[historyIndex],h.dispatchEvent(new Event(
"input")))):f.key==="ArrowDown"&&(h.selectionEnd===h.value.length||f.ctrlKey)&&historyIndex>-1&&(f.preventDefault(),
historyIndex--,historyIndex===-1?h.value=tempPrompt:h.value=promptHistory[historyIndex],h.dispatchEvent(
new Event("input"))),enterToSend?f.key==="Enter"&&!f.shiftKey&&(f.preventDefault(),sendMessage()):(f.
metaKey||f.ctrlKey)&&f.key==="Enter"&&(f.preventDefault(),sendMessage())};let ln=!1,En=null,$n=0;function os(){
try{return!!(window.matchMedia&&window.matchMedia("(prefers-reduced-motion: reduce)").matches)}catch{
return!1}}l(os,"prefersReducedPromptMotion");function Pi(f){const h=get("prompt-expand-btn");if(!h)return;
const w=f?"\u5165\u529B\u6B04\u3092\u5143\u306B\u623B\u3059":"\u5165\u529B\u6B04\u3092\u62E1\u5927";
h.setAttribute("aria-expanded",f?"true":"false"),h.setAttribute("title",w),h.setAttribute("aria-labe\
l",w);const v=h.querySelector("i");v&&(v.classList.toggle("fa-expand-alt",!f),v.classList.toggle("fa\
-compress-alt",f))}l(Pi,"syncPromptExpandButton");function Fn(f,{focus:h=!1,immediate:w=!1}={}){const v=!!f,
S=document.body,A=get("prompt-expand-backdrop"),$=get("prompt-input");En!==null&&(clearTimeout(En),En=
null),$n&&(cancelAnimationFrame($n),$n=0);const T=!!(w||os());if(v){if(ln=!0,Pi(!0),A&&(A.classList.
remove("hidden"),A.setAttribute("aria-hidden","false")),S){S.classList.remove("prompt-expanded-closi\
ng");const H=S.classList.contains("prompt-expanded");H||(S.classList.remove("prompt-expanded-open"),
S.classList.add("prompt-expanded")),T||H?S.classList.add("prompt-expanded-open"):(S.offsetWidth,$n=requestAnimationFrame(
()=>{$n=0,ln&&document.body&&document.body.classList.add("prompt-expanded-open")}))}if($&&($.style.height=
"",h))try{$.focus()}catch{}return}const P=ln||!!(S&&S.classList.contains("prompt-expanded"));ln=!1,Pi(
!1);const F=l(()=>{document.body&&document.body.classList.remove("prompt-expanded","prompt-expanded-\
open","prompt-expanded-closing");const H=get("prompt-expand-backdrop");H&&(H.classList.add("hidden"),
H.setAttribute("aria-hidden","true"));const V=get("prompt-input");if(V&&(V.style.height="auto",V.style.
height=V.scrollHeight+"px",h))try{V.focus()}catch{}},"finishClose");if(!P||T){F();return}S&&(S.classList.
remove("prompt-expanded-open"),S.classList.add("prompt-expanded-closing")),En=setTimeout(()=>{En=null,
F()},220)}l(Fn,"setPromptExpanded"),window.setPromptExpanded=Fn;const ai=get("prompt-expand-btn");ai&&
(ai.addEventListener("mousedown",f=>{f.preventDefault()}),ai.addEventListener("click",()=>{Fn(!ln,{focus:!0})}));
const Ii=get("prompt-expand-backdrop");if(Ii&&Ii.addEventListener("click",()=>{ln&&Fn(!1)}),get("pro\
mpt-input")&&(get("prompt-input").addEventListener("input",function(){ln||(this.style.height="auto",
this.style.height=this.scrollHeight+"px"),schedulePromptTokenEstimate(),codingModeEnabled&&syncCodingModeUi(
!0,{persist:!1});const f=this.value.trim();if(pendingSlashCommand)skillSuggestionsVisible&&hideSkillSuggestions(),
slashSuggestionsVisible&&hideSlashCommandSuggestions(),lastSlashFilter=null;else if(f.startsWith("@")){
const h=f.substring(1);showSkillSuggestions(h),slashSuggestionsVisible&&hideSlashCommandSuggestions(),
lastSlashFilter=null}else if(f.startsWith("/")){const h=slashCommandSuggestionFilter(extractSlashCommandToken(
f),this.value);(!slashSuggestionsVisible||h!==lastSlashFilter)&&(lastSlashFilter=h,showSlashCommandSuggestions(
h)),skillSuggestionsVisible&&hideSkillSuggestions()}else skillSuggestionsVisible&&hideSkillSuggestions(),
slashSuggestionsVisible&&hideSlashCommandSuggestions(),lastSlashFilter=null}),get("prompt-input").addEventListener(
"blur",()=>{setTimeout(()=>{slashSuggestionsVisible&&hideSlashCommandSuggestions(),skillSuggestionsVisible&&
hideSkillSuggestions()},150)})),get("cancel-edit-btn")&&(get("cancel-edit-btn").onclick=cancelEdit),
updatePromptPlaceholder(),aiSettingsConversation.length>0&&(pendingSlashCommand="settings",showPendingSlashCommandIndicator(
"settings")),get("search-box")&&(get("search-box").addEventListener("input",f=>{const h=get("search-\
box");if(h&&isUserInitiatedSearchInput(f))markThreadSearchUserEdited(h);else if(h&&!h.dataset.userEdited){
discardAutofilledThreadSearch("cleared-autofill-search-box-input");return}if(isSettingsModalOpen()){
snapshotSidebarHistory("ignore-search-input-settings-open");return}clearTimeout(searchTimeout),searchTimeout=
setTimeout(()=>{loadThreads(!1)},300)}),hardenThreadSearchInputs()),get("mobile-new-chat-btn")&&(get(
"mobile-new-chat-btn").onclick=()=>startNewChat()),get("sts-mic-btn")&&(get("sts-mic-btn").onclick=()=>{
isStsModel()&&get("mic-btn").click()}),get("sts-cancel-btn")&&(get("sts-cancel-btn").onclick=()=>{isStsModel()&&
Bi()}),get("voice-only-cancel-btn")&&(get("voice-only-cancel-btn").onclick=()=>{isStsModel()&&Bi()}),
get("sts-mute-btn")&&(get("sts-mute-btn").onclick=()=>{isStsModel()&&typeof $t!="undefined"&&$t.isActive()&&
$t.toggleMicMute()}),get("sts-stop-btn")&&(get("sts-stop-btn").onclick=()=>{isStsModel()&&typeof $t!=
"undefined"&&$t.isActive()&&$t.stop()}),get("prompt-input")&&get("prompt-input").addEventListener("p\
aste",async f=>{const h=(f.clipboardData||window.clipboardData).items,w=[];for(let v=0;v<h.length;v++)
if(h[v].kind==="file"){const S=h[v].getAsFile();S&&w.push(S)}w.length>0&&(f.preventDefault(),await handleFiles(
w,{openModal:!1}))}),get("rich-paste-btn")&&(get("rich-paste-btn").onclick=()=>openRichPasteModal()),
get("rich-paste-modal-close")&&(get("rich-paste-modal-close").onclick=()=>closeRichPasteModal()),get(
"rich-paste-close-btn")&&(get("rich-paste-close-btn").onclick=()=>closeRichPasteModal()),get("rich-p\
aste-focus-btn")&&(get("rich-paste-focus-btn").onclick=()=>focusRichPasteEditor()),get("rich-paste-c\
lear-btn")&&(get("rich-paste-clear-btn").onclick=()=>clearRichPasteEditor(!0)),get("rich-paste-previ\
ew-btn")&&(get("rich-paste-preview-btn").onclick=()=>openRichPastePreviewTab()),get("rich-paste-send\
-btn")&&(get("rich-paste-send-btn").onclick=()=>sendRichPasteToModel()),get("rich-paste-send-server-\
btn")&&(get("rich-paste-send-server-btn").onclick=()=>sendRichPasteToModel({serverSide:!0})),get("ri\
ch-paste-import-btn")&&(get("rich-paste-import-btn").onclick=async()=>{try{await readClipboardRichContent()||
showToast("\u30AF\u30EA\u30C3\u30D7\u30DC\u30FC\u30C9\u306B\u30EA\u30C3\u30C1\u30C6\u30AD\u30B9\u30C8\u304C\u898B\u3064\u304B\u308A\u307E\u305B\u3093\u3067\u3057\u305F\u3002Ctrl+V \u3067\u8CBC\u308A\u4ED8\u3051\u3066\u304F\u3060\u3055\u3044\u3002",
"warning",!0)}catch(f){const h=f&&f.message?f.message:"\u30AF\u30EA\u30C3\u30D7\u30DC\u30FC\u30C9\u306E\u53D6\u308A\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F";
showToast(h,"error",!0)}}),get("rich-paste-prompt")&&get("rich-paste-prompt").addEventListener("inpu\
t",()=>{richPastePromptPreferenceSyncing||queueRichPastePromptPreferenceSave()}),get("rich-paste-use\
-default")&&get("rich-paste-use-default").addEventListener("change",()=>{richPastePromptPreferenceSyncing||
queueRichPastePromptPreferenceSave()}),get("rich-paste-capture")){const f=get("rich-paste-capture");
f.addEventListener("paste",async h=>{const w=h.clipboardData||window.clipboardData;if(w){h.preventDefault();
try{await ingestRichPasteClipboardData(w)||showToast("\u30AF\u30EA\u30C3\u30D7\u30DC\u30FC\u30C9\u306B\u8CBC\u308A\u4ED8\u3051\u53EF\u80FD\u306A\u5185\u5BB9\u304C\u3042\u308A\u307E\u305B\u3093\u3067\u3057\u305F",
"warning",!0),updateRichPasteStatus()}catch{showToast("\u8CBC\u308A\u4ED8\u3051\u306E\u53D6\u308A\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}}}),f.addEventListener("input",()=>{f.value=""})}get("chat-container").addEventListener(
"click",f=>{const h=f.target.closest("img.chat-image"),w=h?h.dataset.viewerSrc||h.currentSrc||h.src:
"";h&&w&&(f.preventDefault(),openImageViewer(w,".chat-image",h))});const Pn=document.querySelector("\
.viewer-content");Pn&&(Pn.addEventListener("touchstart",onViewerTouchStart,{passive:!1}),Pn.addEventListener(
"touchmove",onViewerTouchMove,{passive:!1}),Pn.addEventListener("touchend",onViewerTouchEnd),Pn.addEventListener(
"touchcancel",onViewerTouchEnd)),get("image-viewer").addEventListener("click",f=>{if(suppressViewerCloseClick){
suppressViewerCloseClick=!1;return}(f.target.id==="image-viewer"||f.target.classList.contains("viewe\
r-content"))&&closeImageViewer()}),get("file-viewer").addEventListener("click",f=>{f.target.id==="fi\
le-viewer"&&closeFileViewer()}),document.addEventListener("keydown",f=>{f.key==="Escape"&&closeImageViewer()});
let Et,Dn=[],oi=!1,Hn=null,kn=null,mn=null,In=null,ri=0,qn=!1,Un=null,_n=null,cn=null,jn=null,Gn=null,
fn=null,Wn=null,zn=null;function ji(){const f=get("mic-waveform");if(!f)return[];if(Array.isArray(Wn)&&
Wn.length)return Wn;f.innerHTML="";const h=[];for(let w=0;w<24;w++){const v=document.createElement("\
span");v.className="block rounded-full",v.style.background="rgba(252, 165, 165, 0.92)",v.style.width=
"2px",v.style.transition="height 75ms linear, opacity 75ms linear",v.style.height="2px",v.style.opacity=
"0.4",h.push(v),f.appendChild(v)}return Wn=h,h}l(ji,"ensureMicWaveformBars");function hn(f,h="hidden"){
const w=get("mic-recording-indicator"),v=get("mic-recording-text");if(w){if(zn&&(clearTimeout(zn),zn=
null),h==="hidden"){w.classList.add("hidden");return}v&&f&&(v.innerText=f),w.classList.remove("hidde\
n"),h==="recording"?w.style.color="rgb(252 165 165)":h==="processing"?w.style.color="rgb(253 224 71)":
w.style.color="rgb(209 213 219)"}}l(hn,"setMicRecordingIndicator");function Oi(){ji().forEach(h=>{h.
style.height="2px",h.style.opacity="0.35"})}l(Oi,"resetMicWaveformBars");function Sn(){if(Gn&&(cancelAnimationFrame(
Gn),Gn=null),jn){try{jn.disconnect()}catch{}jn=null}if(_n){try{_n.close()}catch{}_n=null}cn=null,fn=
null,Oi()}l(Sn,"stopMicWaveform");function rs(f){Sn();const h=ji();if(!h.length)return;const w=window.
AudioContext||window.webkitAudioContext;if(!w)return;try{_n=new w,cn=_n.createAnalyser(),cn.fftSize=
256,cn.smoothingTimeConstant=0,jn=_n.createMediaStreamSource(f),jn.connect(cn),fn=new Uint8Array(cn.
frequencyBinCount)}catch{Sn();return}const v=l(()=>{if(!cn||!fn)return;cn.getByteFrequencyData(fn);const S=Math.
max(1,Math.floor(fn.length/h.length));for(let A=0;A<h.length;A++){const T=(fn[Math.min(fn.length-1,A*
S)]||0)/255,P=Math.max(2,Math.round(2+T*10));h[A].style.height=`${P}px`,h[A].style.opacity=`${.35+T*
.65}`}Gn=requestAnimationFrame(v)},"render");v()}l(rs,"startMicWaveform");function Vn(){if(Hn&&(clearInterval(
Hn),Hn=null),In){try{In.disconnect()}catch{}In=null}if(kn){try{kn.close()}catch{}kn=null}mn=null}l(Vn,
"stopSilenceMonitor");function ls(f){if(!isStsModel()||!stsOpt("sts-auto-send"))return;Vn();const h=window.
AudioContext||window.webkitAudioContext;if(!h)return;kn=new h,mn=kn.createAnalyser(),mn.fftSize=2048,
In=kn.createMediaStreamSource(f),In.connect(mn);const w=new Uint8Array(mn.fftSize),v=getStsSilenceMs(),
S=.02;ri=0,qn=!1,Hn=setInterval(()=>{if(!mn)return;mn.getByteTimeDomainData(w);let A=0;for(let T=0;T<
w.length;T++){const P=(w[T]-128)/128;A+=P*P}if(Math.sqrt(A/w.length)>S){qn||(qn=!0),ri=Date.now();return}
qn&&Date.now()-ri>v&&Et&&Et.state==="recording"&&Et.stop()},200)}l(ls,"startSilenceMonitor");const di=class di{constructor(h=24e3,w=null){
const v=window.AudioContext||window.webkitAudioContext;this.ctx=new v({sampleRate:h}),this.nextStartTime=
0,this.bufferDelay=.06,this.started=!1,this.sources=new Set,this.onIdle=typeof w=="function"?w:null,
this._idleTimer=null}isPlaying(){return this.sources.size>0}async addChunk(h){if(!this.ctx)return;this.
_idleTimer&&(clearTimeout(this._idleTimer),this._idleTimer=null);const w=atob(h),v=new Uint8Array(w.
length);for(let F=0;F<w.length;F++)v[F]=w.charCodeAt(F);const S=new Int16Array(v.buffer);if(!S.length)
return;const A=new Float32Array(S.length);for(let F=0;F<S.length;F++)A[F]=S[F]/32768;const $=this.ctx.
createBuffer(1,A.length,this.ctx.sampleRate);$.getChannelData(0).set(A),this.ctx.state==="suspended"&&
await this.ctx.resume();const T=this.ctx.createBufferSource();T.buffer=$,T.connect(this.ctx.destination),
this.sources.add(T),T.onended=()=>{this.sources.delete(T),this.sources.size===0&&this.ctx&&this.onIdle&&
(this._idleTimer&&clearTimeout(this._idleTimer),this._idleTimer=setTimeout(()=>{this._idleTimer=null,
this.sources.size===0&&this.ctx&&this.onIdle&&this.onIdle()},280))},(!this.started||this.nextStartTime<
this.ctx.currentTime)&&(this.nextStartTime=this.ctx.currentTime+this.bufferDelay,this.started=!0);const P=Math.
max(this.ctx.currentTime,this.nextStartTime);T.start(P),this.nextStartTime=P+$.duration}flush(){this.
_idleTimer&&(clearTimeout(this._idleTimer),this._idleTimer=null),this.sources.forEach(h=>{try{h.onended=
null,h.stop(),h.disconnect()}catch{}}),this.sources.clear(),this.nextStartTime=0,this.started=!1}stop(){
if(this.flush(),this.ctx){try{this.ctx.close()}catch{}this.ctx=null}}};l(di,"RealTimeAudioPlayer");let On=di;
const ui=class ui{constructor(){this.active=!1,this.capturing=!1,this.sessionId=null,this.abortCtrl=
null,this.reader=null,this.audioCtx=null,this.processor=null,this.stream=null,this.rtPlayer=null,this.
rateIn=24e3,this.rateOut=24e3,this.userTranscript="",this.assistantTranscript="",this.assistantThought=
"",this.speechActive=!1,this.responseDoneCount=0,this.lastAudioAt=0,this.streamError=null,this.saved=
!1,this.saving=!1,this.stopping=!1,this.audioQueue=[],this.audioFlush=null,this.direct=!1,this.ws=null,
this.directReady=null,this.directUrl="",this.directToken="",this.directExpiresAt=0,this.resumeHandle=
null,this.directResumes=0,this.directSetup=null,this.directModel="",this.directTranscribe=!1,this.directTranslate=
!1,this.directThinking=!1,this.transcriptionMode="VERBATIM",this.assistantAudioChunks=[],this.assistantAudioBytes=
0,this.userRecorder=null,this.userAudioChunks=[],this.userRecorderDone=null,this.userTurnBreak=!1,this.
assistantTurnBreak=!1,this.userInterim="",this.goAwayNotified=!1,this.fullDuplex=!1,this.liveMode="c\
onversation",this.micMuted=!1,this.audioGen=0,this.liveTurns=[],this.liveTurnMap=new Map,this.directTurnSeq=
0,this.activeDirectUserTurnId=null,this.activeDirectAssistantTurnId=null,this.directTurnAudioChunks=
new Map}isActive(){return this.active}async start(h={}){if(this.active)return;const w=!!(h&&h.textOnly);
if(this.saving||this.stopping){showToast("\u524D\u306E\u4F1A\u8A71\u3092\u51E6\u7406\u4E2D\u3067\u3059\u3002\u3057\u3070\u3089\u304F\u304A\u5F85\u3061\u304F\u3060\u3055\u3044\u3002",
"warning",!0);return}const v=get("model-select")?get("model-select").value:"";if(!isRealtimeSessionModel()){
showToast("\u3053\u306E\u30E2\u30C7\u30EB\u306F\u30EA\u30A2\u30EB\u30BF\u30A4\u30E0\u4F1A\u8A71\u306B\u5BFE\u5FDC\u3057\u3066\u3044\u307E\u305B\u3093",
"warning",!0);return}if(window.LiveChatTranscript&&window.LiveChatTranscript.reset(),!currentThreadId)
try{const V=await(await apiFetch(CHAT_CONFIG.urls.handleThreads,{method:"POST",headers:{"Content-Typ\
e":"application/json"},body:JSON.stringify({is_temporary:temporaryChatEnabled})})).json();currentThreadId=
V.id!==null&&V.id!==void 0?String(V.id):V.id,setTemporaryChatUiState(!!(V&&V.is_temporary)),setCurrentChatHeaderTitle(
V&&V.title),applyTemporaryChatRuntimeMeta(V||{}),ensureTemporaryChatHeartbeat(!0),history.pushState(
{},"","/c/"+V.id),get("welcome-screen").classList.add("hidden")}catch(H){showToast("\u30B9\u30EC\u30C3\u30C9\u306E\u4F5C\u6210\u306B\u5931\u6557\u3057\u307E\u3057\u305F: "+
H.message,"error",!0);return}const S=typeof OPENAI_LIVE_STS_MODELS!="undefined"&&OPENAI_LIVE_STS_MODELS.
has(v),A=typeof OPENAI_LIVE_EAGERNESS_MODELS!="undefined"&&OPENAI_LIVE_EAGERNESS_MODELS.has(v),$=S&&
get("sts-live-mode")&&get("sts-live-mode").value||"conversation",T=A&&get("sts-speech-eagerness")&&get(
"sts-speech-eagerness").value||"",P={model:v,thread_id:currentThreadId,voice:get("sts-voice")?get("s\
ts-voice").value:"",speed:get("sts-speed")?get("sts-speed").value:"",rate_in:get("sts-rate-in")?get(
"sts-rate-in").value:"",rate_out:get("sts-rate-out")?get("sts-rate-out").value:"",thinking_level:get(
"sts-thinking-level")?get("sts-thinking-level").value:"",include_thoughts:get("sts-include-thoughts")?
get("sts-include-thoughts").checked:!1,reasoning_effort:get("sts-reasoning-effort")?get("sts-reasoni\
ng-effort").value:"",live_mode:S?$:"",speech_eagerness:T,target_lang:(isGeminiLiveTranslateModel()||
v==="gpt-realtime-translate"||S&&$==="translate")&&get("sts-target-lang")?get("sts-target-lang").value:
""};isXaiLiveTranscribeModel()&&get("sts-custom-vocab")&&(P.custom_vocabulary=get("sts-custom-vocab").
value.split(/[,、\n]/)),isGeminiLiveTranscribeModel()&&(P.transcription_mode=get("sts-transcribe-mo\
de")?get("sts-transcribe-mode").value:"VERBATIM",P.custom_vocabulary=get("sts-custom-vocab")?get("st\
s-custom-vocab").value.split(/[,、\n]/).map(H=>H.trim()).filter(Boolean).slice(0,1e3):[]),this.saved=
!1,this.userTranscript="",this.assistantTranscript="",this.assistantThought="",this.responseDoneCount=
0,this.lastAudioAt=0,this.streamError=null,this.rtPlayer=null,this.audioQueue=[],this.audioFlush=null,
this.assistantAudioChunks=[],this.assistantAudioBytes=0,this.userAudioChunks=[],this.userTurnBreak=!1,
this.assistantTurnBreak=!1,this.userInterim="",this.fullDuplex=S,this.liveMode=S?$:"conversation",this.
micMuted=!1,this.audioGen=0,this.liveTurns=[],this.liveTurnMap=new Map,this.directTurnSeq=0,this.activeDirectUserTurnId=
null,this.activeDirectAssistantTurnId=null,this.directTurnAudioChunks=new Map,setStsStatus("\u63A5\u7D9A\u4E2D...",
!0);let F=!1;if(isGeminiLiveModel()&&(F=await this._tryStartDirect(P)),!F){try{const H=await apiFetch(
"/api/realtime/start",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(
P)}),V=await H.json().catch(()=>({}));if(!H.ok)throw new Error(V.error||"\u30BB\u30C3\u30B7\u30E7\u30F3\u958B\u59CB\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
this.sessionId=V.session_id,this.rateIn=V.rate_in||this.rateIn,this.rateOut=V.rate_out||this.rateOut,
typeof V.full_duplex=="boolean"&&(this.fullDuplex=V.full_duplex),typeof V.live_mode=="string"&&V.live_mode&&
(this.liveMode=V.live_mode)}catch(H){setStsStatus("\u63A5\u7D9A\u30A8\u30E9\u30FC",!1),showToast("\u30EA\u30A2\
\u30EB\u30BF\u30A4\u30E0\u30BB\u30C3\u30B7\u30E7\u30F3\u3092\u958B\u59CB\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F: "+
H.message,"error",!0);return}this.abortCtrl=new AbortController,this._openStream()}if(this.active=!0,
this.capturing=!1,typeof this._syncMuteUi=="function"&&this._syncMuteUi(),w)setStsStatus("\u30E9\u30A4\u30D6\u63A5\u7D9A\u4E2D\uFF08\u30C6\u30AD\u30B9\
\u30C8/\u97F3\u58F0\uFF09",!0);else{try{await this._startCapture(),this.capturing=!0}catch(H){setStsStatus(
"\u30DE\u30A4\u30AF\u30A8\u30E9\u30FC",!1),showToast("\u30DE\u30A4\u30AF\u3092\u5229\u7528\u3067\u304D\u307E\u305B\u3093: "+
H.message,"error",!0),this._cancel();return}get("mic-btn")&&(get("mic-btn").classList.remove("bg-gra\
y-700"),get("mic-btn").classList.add("bg-red-600","animate-pulse")),setStsStatus(this.fullDuplex?this.
liveMode==="translate"?"\u540C\u6642\u901A\u8A33\u4E2D\uFF08\u8A71\u3057\u306A\u304C\u3089\u7FFB\u8A33\u3057\u307E\u3059\uFF09":
"\u4F1A\u8A71\u4E2D\uFF08\u805E\u304D\u306A\u304C\u3089\u8A71\u305B\u307E\u3059\uFF09":"\u8A71\u3057\u3066\u304F\u3060\u3055\u3044...",
!0)}}_buildDirectSetup(h){const w=h.model,v=this.directTranscribe,S=this.directTranslate,A={responseModalities:v?
["TEXT"]:["AUDIO"]},$={model:"models/"+w,generationConfig:A,sessionResumption:{}};return v?($.inputAudioTranscription=
{mode:h.transcription_mode||"VERBATIM",languageCodes:[]},h.custom_vocabulary&&h.custom_vocabulary.length&&
($.inputAudioTranscription.customVocabulary=h.custom_vocabulary)):($.inputAudioTranscription={},$.outputAudioTranscription=
{},S?A.translationConfig={targetLanguageCode:normalizeGeminiTargetLang(h.target_lang),echoTargetLanguage:!1}:
h.voice&&(A.speechConfig={voiceConfig:{prebuiltVoiceConfig:{voiceName:h.voice}}}),this.directThinking&&
h.thinking_level&&(A.thinkingConfig={thinkingLevel:h.thinking_level,includeThoughts:!!h.include_thoughts})),
{setup:$}}async _tryStartDirect(h){let w=null;this.directModel=h.model,this.directTranscribe=isGeminiLiveTranscribeModel(),
this.directTranslate=isGeminiLiveTranslateModel(),this.directThinking=isGeminiLiveThinkingModel();const v={
model:h.model};this.directTranscribe?(v.transcription_mode=h.transcription_mode||"VERBATIM",v.custom_vocabulary=
h.custom_vocabulary||[]):(v.voice=h.voice,v.thinking_level=h.thinking_level,v.include_thoughts=h.include_thoughts,
v.target_lang=h.target_lang);try{const S=await apiFetch("/api/gemini/session",{method:"POST",headers:{
"Content-Type":"application/json"},body:JSON.stringify(v)}),A=await S.json().catch(()=>({}));if(!S.ok||
!A.direct||!A.token)return A.reason!=="vertex_ai"&&console.warn("Gemini Live: browser-direct unavail\
able, using the server session",A.reason||A.error||S.status),!1;w=A}catch(S){return console.warn("Ge\
mini Live: token request failed, using the server session",S),!1}this.rateIn=w.rate_in||16e3,this.rateOut=
w.rate_out||24e3,this.directUrl=w.url,this.directToken=w.token,this.directExpiresAt=Date.parse(w.expires_at||
"")||0,this.directSetup=this._buildDirectSetup(h),this.transcriptionMode=(h.transcription_mode||"VER\
BATIM").toUpperCase(),this.resumeHandle=null,this.directResumes=0,this.goAwayNotified=!1,this.usageMetadata=
null,this.directStartedAt=Date.now();try{return await this._connectDirect(),!0}catch(S){if(console.warn(
"Gemini Live: direct connection failed, using the server session",S),this.direct=!1,this.directSetup=
null,this.ws){try{this.ws.close()}catch{}this.ws=null}return this.rateIn=24e3,this.rateOut=24e3,!1}}_connectDirect(){
return new Promise((h,w)=>{let v=!1;const S=l(T=>{v||(v=!0,clearTimeout(A),T?w(T):h())},"finish"),A=setTimeout(
()=>S(new Error("\u63A5\u7D9A\u304C\u30BF\u30A4\u30E0\u30A2\u30A6\u30C8\u3057\u307E\u3057\u305F")),12e3);
let $;try{$=new WebSocket(this.directUrl+"?access_token="+encodeURIComponent(this.directToken))}catch(T){
S(T);return}this.ws=$,this.direct=!0,this.directReady=S,$.binaryType="arraybuffer",$.onopen=()=>{if(this.
ws!==$)return;const T=JSON.parse(JSON.stringify(this.directSetup));this.resumeHandle&&(T.setup.sessionResumption=
{handle:this.resumeHandle});try{$.send(JSON.stringify(T))}catch(P){S(P)}},$.onmessage=T=>{this.ws===
$&&this._handleDirectMessage(T)},$.onerror=()=>S(new Error("\u63A5\u7D9A\u306B\u5931\u6557\u3057\u307E\u3057\u305F")),
$.onclose=T=>{this.ws===$&&this._directClosed(T)}})}_handleDirectMessage(h){let w=null;try{w=JSON.parse(
typeof h.data=="string"?h.data:new TextDecoder().decode(h.data))}catch{return}if(w.setupComplete!==void 0){
const T=this.directReady;this.directReady=null,T&&T()}const v=w.usageMetadata||w.usage_metadata;v&&typeof v==
"object"&&(this.usageMetadata=v);const S=w.serverContent;if(S){if(S.modelTurn&&(S.modelTurn.parts||[]).
forEach(T=>{const P=T.inlineData||{};if(P.data&&this._playDirectAudio(P.data),T.text)if(T.thought)if(this.
assistantThought+=T.text,this.directTranscribe)window.LiveChatTranscript&&window.LiveChatTranscript.
logThought(this.assistantThought);else{const F=this._ensureDirectTurn("assistant");F.thought+=T.text,
window.LiveChatTranscript&&window.LiveChatTranscript.upsertThought&&window.LiveChatTranscript.upsertThought(
F.id,F.thought)}else this.directTranscribe||this._appendDirectAssistant(T.text)}),S.outputTranscription&&
S.outputTranscription.text&&this._appendDirectAssistant(S.outputTranscription.text),S.inputTranscription&&
S.inputTranscription.text){const T=String(S.inputTranscription.text);if(this.directTranscribe&&this.
transcriptionMode==="SMART"?this.userTranscript=T:this.userTranscript+=(this.userTurnBreak&&this.userTranscript?
`
`:"")+T,this.userInterim="",this.userTurnBreak=!1,!this.directTranscribe&&window.LiveChatTranscript&&
window.LiveChatTranscript.upsertTurn){const F=this._ensureDirectTurn("user");F.text+=T,window.LiveChatTranscript.
upsertTurn(F.id,"user",F.text)}else window.VoiceStudio&&window.VoiceStudio.log("user",this.userTranscript)}else if(S.
interimInputTranscription&&typeof S.interimInputTranscription.text=="string")if(this.userInterim=S.interimInputTranscription.
text,!this.directTranscribe&&window.LiveChatTranscript&&window.LiveChatTranscript.upsertTurn){const T=this.
_ensureDirectTurn("user"),P=this.userInterim?T.text?T.text+" "+this.userInterim:this.userInterim:T.text;
P&&window.LiveChatTranscript.upsertTurn(T.id,"user",P)}else{const T=this.userInterim?this.userTranscript?
this.userTranscript+`
`+this.userInterim:this.userInterim:this.userTranscript;window.VoiceStudio&&window.VoiceStudio.log("\
user",T)}S.interrupted&&this._flushPlayback(),S.turnComplete&&(this.userTurnBreak=!0,this.assistantTurnBreak=
!0,this.activeDirectUserTurnId=null,this.activeDirectAssistantTurnId=null,this.responseDoneCount+=1,
this.active&&(!this.rtPlayer||!this.rtPlayer.isPlaying())&&setStsStatus(this.micMuted?"\u30DE\u30A4\u30AF\u30DF\u30E5\u30FC\u30C8\u4E2D":
"\u8A71\u3057\u3066\u304F\u3060\u3055\u3044...",!0))}const A=w.interactionStatus||w.serverContent&&w.
serverContent.interactionStatus;if(A){const T=String(A).toUpperCase();setStsStatus(T==="IN_PROGRESS"?
"\u8003\u3048\u4E2D...":this.micMuted?"\u30DE\u30A4\u30AF\u30DF\u30E5\u30FC\u30C8\u4E2D":"\u8A71\u3057\u3066\u304F\u3060\u3055\u3044...",
!0),T==="IDLE"&&(this.activeDirectAssistantTurnId=null,this.assistantTurnBreak=!0,this.responseDoneCount+=
1)}const $=w.sessionResumptionUpdate;$&&$.resumable&&$.newHandle&&(this.resumeHandle=$.newHandle),w.
goAway&&!this.goAwayNotified&&(this.goAwayNotified=!0,showToast("Gemini Live\u306E\u30BB\u30C3\u30B7\u30E7\u30F3\u4E0A\u9650\u304C\u8FD1\u3065\u3044\u3066\u3044\u307E\u3059\u3002\u307E\u3082\u306A\u304F\u81EA\u52D5\u3067\
\u7D42\u4E86\u3057\u307E\u3059\u3002","warning",!0)),w.error&&(this.streamError=w.error&&w.error.message||
"Gemini Live \u30A8\u30E9\u30FC",setStsStatus("\u30A8\u30E9\u30FC",!1))}_ensureDirectTurn(h,w=!1){const v=h===
"user"?this.activeDirectUserTurnId:this.activeDirectAssistantTurnId;if(!w&&v&&this.liveTurnMap.has(v))
return this.liveTurnMap.get(v);this.directTurnSeq+=1;const S=(h==="user"?"du":"da")+this.directTurnSeq,
A={id:S,role:h,text:"",thought:""};return this.liveTurns.push(A),this.liveTurnMap.set(S,A),h==="user"?
this.activeDirectUserTurnId=S:this.activeDirectAssistantTurnId=S,A}_appendDirectAssistant(h){if(!h)return;
const w=this.assistantTurnBreak||!this.activeDirectAssistantTurnId,v=String(h);if(this.assistantTurnBreak&&
this.assistantTranscript&&!this.assistantTranscript.endsWith(`
`)&&(h=`
`+h),this.assistantTurnBreak=!1,this.assistantTranscript+=h,!this.directTranscribe&&window.LiveChatTranscript&&
window.LiveChatTranscript.upsertTurn){const S=this._ensureDirectTurn("assistant",w);S.text+=v,window.
LiveChatTranscript.upsertTurn(S.id,"assistant",S.text)}else window.VoiceStudio&&window.VoiceStudio.log(
"assistant",this.assistantTranscript)}_playDirectAudio(h){this.lastAudioAt=Date.now();const w=atob(h),
v=new Uint8Array(w.length);for(let S=0;S<w.length;S++)v[S]=w.charCodeAt(S);if(this.assistantAudioBytes+
v.length<=20*1024*1024&&(this.assistantAudioChunks.push(v),this.assistantAudioBytes+=v.length,!this.
directTranscribe)){const S=this._ensureDirectTurn("assistant",this.assistantTurnBreak&&!this.activeDirectAssistantTurnId);
let A=this.directTurnAudioChunks.get(S.id);A||(A=[],this.directTurnAudioChunks.set(S.id,A)),A.push(v)}
stsOpt("sts-auto-play")&&(this.rtPlayer||(this.rtPlayer=new On(this.rateOut||24e3,()=>{this.active&&
!this.stopping&&setStsStatus(this.micMuted?"\u30DE\u30A4\u30AF\u30DF\u30E5\u30FC\u30C8\u4E2D":"\u8A71\u3057\u3066\u304F\u3060\
\u3055\u3044...",!0)}),gn=this.rtPlayer),setStsStatus("\u518D\u751F\u4E2D...",!0),this.rtPlayer.addChunk(
h))}_directClosed(h){const w=this.directReady;if(this.directReady=null,w&&w(new Error("\u63A5\u7D9A\u304C\u7D42\u4E86\u3057\u307E\u3057\u305F")),
this.ws=null,!(!this.direct||!this.active||this.saved||this.stopping)){if(this.resumeHandle&&(!this.
directExpiresAt||Date.now()<this.directExpiresAt)&&this.directResumes<3){this.directResumes+=1,setStsStatus(
"\u518D\u63A5\u7D9A\u4E2D...",!0),this._connectDirect().catch(()=>{this.streamError="Gemini Live \u306E\u518D\u63A5\
\u7D9A\u306B\u5931\u6557\u3057\u307E\u3057\u305F",this.stop()});return}h&&h.code&&h.code!==1e3&&(this.
streamError="Gemini Live \u306E\u63A5\u7D9A\u304C\u7D42\u4E86\u3057\u307E\u3057\u305F"+(h.reason?": "+
h.reason:" (code "+h.code+")")),this.stop()}}_openStream(){const h="/api/realtime/stream?session_id="+
encodeURIComponent(this.sessionId),w=window.ProgressSpinner&&typeof window.ProgressSpinner.manualRequestOptions==
"function"?window.ProgressSpinner.manualRequestOptions({credentials:"include",signal:this.abortCtrl.
signal}):{credentials:"include",signal:this.abortCtrl.signal};fetch(h,w).then(v=>{if(!v.ok)throw new Error(
"SSE stream failed ("+v.status+")");this.reader=v.body.getReader(),this._readLoop()}).catch(v=>{v&&v.
name==="AbortError"||(this.streamError=v&&v.message?v.message:"\u30B9\u30C8\u30EA\u30FC\u30E0\u30A8\u30E9\u30FC",
this.active&&(setStsStatus("\u30B9\u30C8\u30EA\u30FC\u30E0\u30A8\u30E9\u30FC",!1),showToast("\u30EA\u30A2\u30EB\u30BF\u30A4\u30E0\u63A5\
\u7D9A\u304C\u5207\u65AD\u3055\u308C\u307E\u3057\u305F","error",!0)))})}async _readLoop(){const h=new TextDecoder;
let w="";try{for(;this.reader;){const{done:v,value:S}=await this.reader.read();if(v)break;w+=h.decode(
S,{stream:!0});let A;for(;(A=w.indexOf(`

`))>=0;){const $=w.slice(0,A);w=w.slice(A+2);for(const T of $.split(`
`)){if(!T.startsWith("data: "))continue;let P=null;try{P=JSON.parse(T.slice(6))}catch{continue}this.
_handleEvent(P)}}}}catch(v){if(v&&v.name==="AbortError")return;this.active&&(this.streamError=v&&v.message?
v.message:"\u30B9\u30C8\u30EA\u30FC\u30E0\u30A8\u30E9\u30FC")}finally{this.reader=null}}_readyStatusLabel(){
return this.micMuted?"\u30DE\u30A4\u30AF\u30DF\u30E5\u30FC\u30C8\u4E2D":this.fullDuplex&&this.liveMode===
"translate"?"\u540C\u6642\u901A\u8A33\u4E2D\uFF08\u8A71\u3057\u306A\u304C\u3089\u7FFB\u8A33\u3057\u307E\u3059\uFF09":
this.fullDuplex?"\u4F1A\u8A71\u4E2D\uFF08\u805E\u304D\u306A\u304C\u3089\u8A71\u305B\u307E\u3059\uFF09":
"\u8A71\u3057\u3066\u304F\u3060\u3055\u3044..."}_syncMuteUi(){const h=get("sts-mute-btn");h&&(h.classList.
toggle("is-muted",!!this.micMuted),h.setAttribute("aria-pressed",this.micMuted?"true":"false"),h.title=
this.micMuted?"\u30DE\u30A4\u30AF\u306E\u30DF\u30E5\u30FC\u30C8\u3092\u89E3\u9664":"\u30DE\u30A4\u30AF\u3092\u30DF\u30E5\u30FC\u30C8",
h.innerHTML=this.micMuted?'<i class="fas fa-microphone-slash"></i>':'<i class="fas fa-microphone"></\
i>')}toggleMicMute(){this.active&&(this.micMuted=!this.micMuted,this._syncMuteUi(),this.stopping||setStsStatus(
this._readyStatusLabel(),!0),!this.direct&&this.sessionId&&this.fullDuplex&&apiFetch("/api/realtime/\
mute",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({session_id:this.
sessionId,muted:this.micMuted})}).catch(()=>{}))}_handleEvent(h){if(h)switch(h.type){case"audio":if(typeof h.
gen=="number"&&h.gen<this.audioGen)break;this.lastAudioAt=Date.now(),stsOpt("sts-auto-play")&&(this.
rtPlayer||(this.rtPlayer=new On(this.rateOut||24e3,()=>{this.active&&!this.stopping&&setStsStatus(this.
_readyStatusLabel(),!0)}),gn=this.rtPlayer),this.stopping||setStsStatus(this.fullDuplex?this.liveMode===
"translate"?"\u540C\u6642\u901A\u8A33\u4E2D\uFF08\u7FFB\u8A33\u97F3\u58F0\u3092\u518D\u751F\u4E2D\uFF09":
"\u5FDC\u7B54\u4E2D\uFF08\u540C\u6642\u767A\u8A71\u53EF\uFF09":"\u518D\u751F\u4E2D...",!0),this.rtPlayer.
addChunk(h.data));break;case"transcript":h.role==="user"?(h.cumulative?this.userTranscript=h.delta:this.
userTranscript+=h.delta,h.turn_id&&window.LiveChatTranscript&&window.LiveChatTranscript.upsertTurn?window.
LiveChatTranscript.upsertTurn(h.turn_id,"user",h.turn_text!=null?h.turn_text:h.delta):window.VoiceStudio&&
window.VoiceStudio.log("user",this.userTranscript)):h.role==="assistant"?(this.assistantTranscript+=
h.delta,h.turn_id&&window.LiveChatTranscript&&window.LiveChatTranscript.upsertTurn?window.LiveChatTranscript.
upsertTurn(h.turn_id,"assistant",h.turn_text!=null?h.turn_text:this.assistantTranscript):window.VoiceStudio&&
window.VoiceStudio.log("assistant",this.assistantTranscript)):h.role==="thought"&&(this.assistantThought+=
h.delta,h.turn_id&&window.LiveChatTranscript&&window.LiveChatTranscript.upsertThought?window.LiveChatTranscript.
upsertThought(h.turn_id,h.turn_thought!=null?h.turn_thought:this.assistantThought):window.LiveChatTranscript&&
window.LiveChatTranscript.logThought(this.assistantThought));break;case"speech_started":this.speechActive=
!0,this.audioGen=Math.max(this.audioGen+1,Number(h.gen)||0),this._flushPlayback(),this.stopping||setStsStatus(
"\u805E\u304D\u53D6\u308A\u4E2D...",!0);break;case"speech_stopped":this.speechActive=!1,this.stopping||
setStsStatus("\u5FDC\u7B54\u5F85\u3061...",!0);break;case"interrupted":this.audioGen=Math.max(this.audioGen+
1,Number(h.gen)||0),this._flushPlayback();break;case"response_done":case"turn_complete":this.responseDoneCount+=
1,this.active&&!this.stopping&&(!this.rtPlayer||!this.rtPlayer.isPlaying())&&setStsStatus(this._readyStatusLabel(),
!0);break;case"status":h.status==="ready"&&this.active&&!this.stopping?setStsStatus(this._readyStatusLabel(),
!0):h.status==="muted"&&this.active&&!this.stopping?setStsStatus("\u30DE\u30A4\u30AF\u30DF\u30E5\u30FC\u30C8\u4E2D",
!0):h.status==="paused"&&this.active&&!this.stopping&&setStsStatus("\u5F85\u6A5F\u4E2D...",!0);break;case"\
interaction_status":this.active&&!this.stopping&&setStsStatus(h.status==="IN_PROGRESS"?"\u8003\u3048\u4E2D...":
this._readyStatusLabel(),!0);break;case"notice":h.message&&showToast("\u30EA\u30A2\u30EB\u30BF\u30A4\u30E0\u97F3\u58F0: "+
h.message,"warning",!0);break;case"error":this.streamError=h.message||"\u30EA\u30A2\u30EB\u30BF\u30A4\u30E0\u30A8\u30E9\u30FC",
setStsStatus("\u30A8\u30E9\u30FC",!1);break;case"final":this.active&&!this.saved&&this._save();break}}_flushPlayback(){
if(this.rtPlayer&&typeof this.rtPlayer.flush=="function")try{this.rtPlayer.flush()}catch{}else this.
_stopPlayback()}_stopPlayback(){if(this.rtPlayer){try{this.rtPlayer.stop()}catch{}this.rtPlayer=null}
gn=null}_startCapture(){return navigator.mediaDevices.getUserMedia(Fi()).then(h=>{if(this.stream=h,this.
direct&&window.MediaRecorder)try{this.userAudioChunks=[];try{this.userRecorder=new MediaRecorder(h,{
audioBitsPerSecond:32e3})}catch{this.userRecorder=new MediaRecorder(h)}this.userRecorder.ondataavailable=
P=>{P.data&&P.data.size&&this.userAudioChunks.push(P.data)},this.userRecorder.start(500)}catch{this.
userRecorder=null}const w=this.rateIn||24e3,v=cs(h,w);this.audioCtx=v.ctx;const S=v.source,A=this.audioCtx.
sampleRate,$=4096;this.processor=this.audioCtx.createScriptProcessor($,1,1),this.processor.onaudioprocess=
P=>{if(!this.active||!this.capturing||this.micMuted)return;const F=P.inputBuffer.getChannelData(0),H=ds(
F,A,w);!H||!H.byteLength||this._sendAudio(H)},S.connect(this.processor);const T=this.audioCtx.createGain();
T.gain.value=0,this.processor.connect(T),T.connect(this.audioCtx.destination)})}_sendAudio(h){if(this.
active){if(this.direct){if(!this.ws||this.ws.readyState!==WebSocket.OPEN)return;try{this.ws.send(JSON.
stringify({realtimeInput:{audio:{data:ci(new Uint8Array(h)),mimeType:"audio/pcm;rate="+(this.rateIn||
16e3)}}}))}catch{}return}this.sessionId&&(this.audioQueue.push(new Uint8Array(h)),this.audioQueue.length>
24&&this.audioQueue.splice(0,this.audioQueue.length-24),this.audioFlush||(this.audioFlush=this._flushAudio()))}}async _flushAudio(){
try{for(;this.audioQueue.length&&this.sessionId;){const h=this.audioQueue.splice(0,this.audioQueue.length),
w=h.reduce((P,F)=>P+F.byteLength,0),v=new Uint8Array(w);let S=0;h.forEach(P=>{v.set(P,S),S+=P.byteLength});
const A="/api/realtime/audio?session_id="+encodeURIComponent(this.sessionId),$={method:"POST",credentials:"\
include",headers:{"X-CSRF-Token":csrfToken,"Content-Type":"application/octet-stream"},body:v.buffer},
T=window.ProgressSpinner&&typeof window.ProgressSpinner.manualRequestOptions=="function"?window.ProgressSpinner.
manualRequestOptions($):$;try{await fetch(A,T)}catch{}}}finally{this.audioFlush=null}}_stopCapture(){
if(this.capturing=!1,this.processor){try{this.processor.disconnect()}catch{}this.processor=null}if(this.
userRecorder){const h=this.userRecorder;this.userRecorder=null,this.userRecorderDone=new Promise(w=>{
let v=!1;const S=l(()=>{v||(v=!0,w())},"finish");h.addEventListener("stop",S,{once:!0});try{h.stop()}catch{
S()}setTimeout(S,1500)})}if(this.stream){try{this.stream.getTracks().forEach(h=>h.stop())}catch{}this.
stream=null}if(this.audioCtx){try{this.audioCtx.close()}catch{}this.audioCtx=null}Vn(),Sn()}async enableMicCapture(){
if(!(!this.active||this.capturing))try{await this._startCapture(),this.capturing=!0,get("mic-btn")&&
(get("mic-btn").classList.remove("bg-gray-700"),get("mic-btn").classList.add("bg-red-600","animate-p\
ulse")),setStsStatus("\u8A71\u3057\u3066\u304F\u3060\u3055\u3044...",!0)}catch(h){showToast("\u30DE\u30A4\u30AF\u3092\u5229\u7528\u3067\
\u304D\u307E\u305B\u3093: "+(h&&h.message?h.message:h),"error",!0)}}async sendText(h){const w=String(
h||"").trim();if(!w||!this.active)return!1;if(!supportsLiveTextInput())return showToast("\u3053\u306E\u30E2\u30C7\u30EB\u306F\u97F3\u58F0\u5165\u529B\u5C02\
\u7528\u3067\u3059","warning",!0),!1;if(this.direct){if(!this.ws||this.ws.readyState!==WebSocket.OPEN)
return showToast("\u30E9\u30A4\u30D6\u63A5\u7D9A\u304C\u78BA\u7ACB\u3055\u308C\u3066\u3044\u307E\u305B\u3093",
"error",!0),!1;try{if(this.ws.send(JSON.stringify({clientContent:{turns:[{role:"user",parts:[{text:w}]}],
turnComplete:!0}})),this.userTranscript+=(this.userTranscript?`
`:"")+w,!this.directTranscribe&&window.LiveChatTranscript&&window.LiveChatTranscript.upsertTurn){const v=this.
_ensureDirectTurn("user",!0);v.text=w,this.activeDirectUserTurnId=null,window.LiveChatTranscript.upsertTurn(
v.id,"user",w)}else window.LiveChatTranscript&&window.LiveChatTranscript.log("user",this.userTranscript);
return setStsStatus("\u5FDC\u7B54\u5F85\u3061...",!0),!0}catch(v){return showToast("\u30C6\u30AD\u30B9\u30C8\u9001\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F: "+
(v&&v.message?v.message:v),"error",!0),!1}}try{const v=await apiFetch("/api/realtime/text",{method:"\
POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({session_id:this.sessionId,text:w})}),
S=await v.json().catch(()=>({}));if(!v.ok)throw new Error(S.error||"\u30C6\u30AD\u30B9\u30C8\u9001\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
return setStsStatus("\u5FDC\u7B54\u5F85\u3061...",!0),!0}catch(v){return showToast("\u30C6\u30AD\u30B9\u30C8\u9001\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F: "+
(v&&v.message?v.message:v),"error",!0),!1}}async sendTextOrStart(h){const w=String(h||"").trim();return!w||
!this.active&&(await this.start({textOnly:!0}),!this.active)?!1:await this.sendText(w)}async stop(){
if(!this.active)return;if(this.active=!1,this.stopping=!0,this._stopCapture(),setStsStatus("\u5FDC\u7B54\u3092\u5F85\u3063\u3066\u3044\u307E\
\u3059...",!0),this.audioFlush)try{await this.audioFlush}catch{}if(this.direct){if(this.ws&&this.ws.
readyState===WebSocket.OPEN)try{this.ws.send(JSON.stringify({realtimeInput:{audioStreamEnd:!0}}))}catch{}}else
try{await apiFetch("/api/realtime/commit",{method:"POST",headers:{"Content-Type":"application/json"},
body:JSON.stringify({session_id:this.sessionId})})}catch{}const h=Date.now(),w=this.responseDoneCount;
let v=this.lastAudioAt;for(;Date.now()-h<2e4&&!(this.responseDoneCount>w||(this.lastAudioAt>v&&(v=this.
lastAudioAt),!this.speechActive&&Date.now()-h>2e3&&Date.now()-v>2500));)await new Promise(S=>setTimeout(
S,250));await this._save()}async _save(){if(!this.saved){this.saved=!0,this.saving=!0;try{if(this.direct)
await this._postDirectSave();else{const h=await apiFetch("/api/realtime/save",{method:"POST",headers:{
"Content-Type":"application/json"},body:JSON.stringify({session_id:this.sessionId,thread_id:currentThreadId})}),
w=await h.json().catch(()=>({}));if(!h.ok)throw new Error(w.error||"\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
w.thread_id&&!currentThreadId&&(currentThreadId=String(w.thread_id))}if(this.streamError)setStsStatus(
"\u30A8\u30E9\u30FC",!1),showToast("\u30EA\u30A2\u30EB\u30BF\u30A4\u30E0\u4F1A\u8A71\u3067\u30A8\u30E9\u30FC\u304C\u767A\u751F\u3057\u307E\u3057\u305F: "+
this.streamError,"error",!0);else{setStsStatus("\u4FDD\u5B58\u3057\u307E\u3057\u305F",!1),setTimeout(
()=>setStsStatus("Tap to speak",!1),1200);try{await loadMessages(currentThreadId)}catch{}window.LiveChatTranscript&&
window.LiveChatTranscript.clear()}}catch(h){setStsStatus("\u4FDD\u5B58\u30A8\u30E9\u30FC",!1),showToast(
"\u97F3\u58F0\u4F1A\u8A71\u306E\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F: "+(h&&h.message?
h.message:h),"error",!0)}finally{this.saving=!1,this.stopping=!1,this._cleanup()}}}async _postDirectSave(){
let h="";if(this.assistantAudioChunks.length){const $=this.assistantAudioChunks.reduce((F,H)=>F+H.byteLength,
0),T=new Uint8Array($);let P=0;this.assistantAudioChunks.forEach(F=>{T.set(F,P),P+=F.byteLength}),h=
ci(T)}if(this.userRecorderDone)try{await this.userRecorderDone}catch{}const w=this.userAudioChunks.length?
await us(new Blob(this.userAudioChunks)):"",v=!this.directTranscribe&&this.liveTurns.length?this.liveTurns.
map($=>{const T={role:$.role,text:($.text||"").trim()};if($.role==="assistant"){$.thought&&$.thought.
trim()&&(T.thought=$.thought.trim());const P=this.directTurnAudioChunks.get($.id)||[];if(P.length){const F=P.
reduce((Z,K)=>Z+K.byteLength,0),H=new Uint8Array(F);let V=0;P.forEach(Z=>{H.set(Z,V),V+=Z.byteLength}),
T.audio_base64=ci(H)}}return T}).filter($=>$.text||$.thought||$.audio_base64):null,S=await apiFetch(
"/api/gemini/save_sts",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(
{thread_id:currentThreadId,model:this.directModel||get("model-select").value,user_text:this.userTranscript,
assistant_text:this.assistantTranscript,assistant_thought:this.assistantThought,audio_base64:h,user_audio_base64:w,
turns:v&&v.length?v:null,usage_metadata:this.usageMetadata||null,duration_ms:this.directStartedAt?Math.
max(0,Date.now()-this.directStartedAt):null})}),A=await S.json().catch(()=>({}));if(!S.ok)throw new Error(
A.error||"\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F");A.thread_id&&!currentThreadId&&(currentThreadId=
String(A.thread_id))}_cancel(){if(window.LiveChatTranscript&&window.LiveChatTranscript.clear(),this.
direct){if(this.active=!1,this.ws){try{this.ws.close(1e3)}catch{}this.ws=null}}else this.sessionId&&
apiFetch("/api/realtime/cancel",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.
stringify({session_id:this.sessionId})}).catch(()=>{});this._cleanup(),setStsStatus("Canceled",!1),setTimeout(
()=>setStsStatus("Tap to speak",!1),800)}_cleanup(){if(this.active=!1,this.capturing=!1,this.stopping=
!1,this.fullDuplex=!1,this.micMuted=!1,this.audioGen=0,this.liveTurns=[],this.liveTurnMap=new Map,this.
directTurnAudioChunks=new Map,this.activeDirectUserTurnId=null,this.activeDirectAssistantTurnId=null,
this._syncMuteUi(),this.audioQueue=[],this.ws){try{this.ws.close(1e3)}catch{}this.ws=null}if(this.direct=
!1,this.directReady=null,this.directSetup=null,this.resumeHandle=null,this.assistantAudioChunks=[],this.
assistantAudioBytes=0,this.userAudioChunks=[],this.userRecorderDone=null,this._stopCapture(),this._stopPlayback(),
this.abortCtrl){try{this.abortCtrl.abort()}catch{}this.abortCtrl=null}this.reader=null,this.sessionId=
null;const h=get("mic-btn");h&&(h.classList.remove("bg-red-600","animate-pulse"),h.classList.add("bg\
-gray-700"))}};l(ui,"RealtimeVoiceSession");let li=ui;function cs(f,h){const w=window.AudioContext||
window.webkitAudioContext;if(!w)throw new Error("AudioContext not supported");let v=null;try{return v=
new w({sampleRate:h}),{ctx:v,source:v.createMediaStreamSource(f)}}catch{if(v)try{v.close()}catch{}return v=
new w,{ctx:v,source:v.createMediaStreamSource(f)}}}l(cs,"openMicAudioSource");function ds(f,h,w){let v=f;
if(h!==w&&h>0&&w>0){const A=h/w,$=Math.floor(v.length/A),T=new Float32Array($);for(let P=0;P<$;P++)T[P]=
v[Math.min(Math.floor(P*A),v.length-1)];v=T}const S=new Int16Array(v.length);for(let A=0;A<v.length;A++){
const $=Math.max(-1,Math.min(1,v[A]));S[A]=$<0?$*32768:$*32767}return S.buffer}l(ds,"pcm16FromFloat3\
2");function ci(f){let h="";for(let v=0;v<f.length;v+=32768)h+=String.fromCharCode.apply(null,f.subarray(
v,v+32768));return btoa(h)}l(ci,"bytesToBase64");function us(f){return new Promise((h,w)=>{const v=new FileReader;
v.onload=()=>h(String(v.result||"").split(",")[1]||""),v.onerror=()=>w(v.error||new Error("\u97F3\u58F0\u306E\u8AAD\u307F\u53D6\u308A\u306B\u5931\
\u6557\u3057\u307E\u3057\u305F")),v.readAsDataURL(f)})}l(us,"blobToBase64");const $t=new li,Ni=(()=>{
const w={idle:"bg-gray-600",connecting:"bg-amber-500 animate-pulse",streaming:"bg-emerald-600 animat\
e-pulse",paused:"bg-amber-500",stopped:"bg-gray-600",error:"bg-red-600",closed:"bg-gray-600"};let v=null,
S=null,A=!1,$=null,T=!1,P=0,F=0,H=null,V="idle",Z=!1,K=null;const X=l(te=>document.getElementById(te),
"$"),ne=l(te=>{const pe=Object.assign({},te||{});return window.ProgressSpinner&&typeof window.ProgressSpinner.
manualRequestOptions=="function"?window.ProgressSpinner.manualRequestOptions(pe):(pe.progressSpinner=
!1,pe)},"noSpinner");function ee(te,pe){V=pe;const Ae=X("lyria-status-text"),Le=X("lyria-status-dot");
Ae&&(Ae.textContent=te),Le&&(Le.className="w-2 h-2 rounded-full inline-block "+(w[pe]||w.idle)),ye(),
Re()}l(ee,"setStatus");function he(){const te=F?Math.floor((Date.now()-F)/1e3):0,pe=String(Math.floor(
te/60)).padStart(2,"0"),Ae=String(te%60).padStart(2,"0");return`${pe}:${Ae}`}l(he,"formatElapsed");function oe(){
F||(F=Date.now());const te=X("lyria-elapsed");te&&(te.textContent=he()),H||(H=window.setInterval(()=>{
const pe=X("lyria-elapsed");pe&&(pe.textContent=he())},1e3))}l(oe,"startElapsedTimer");function be(){
H&&(window.clearInterval(H),H=null)}l(be,"stopElapsedTimer");function ye(){const te=X("lyria-play-bt\
n"),pe=X("lyria-pause-btn"),Ae=X("lyria-stop-btn"),Le=X("lyria-reset-btn"),He=!!v,nt=V==="streaming"||
V==="connecting";if(te){te.disabled=Z;const wt=te.querySelector("i");wt&&(wt.className="fas fa-play")}
pe&&(pe.disabled=Z||!nt),Ae&&(Ae.disabled=Z||!He||!nt),Le&&(Le.disabled=Z||!He||!nt)}l(ye,"updateTra\
nsportButtons");function Re(){const te=X("lyria-save-btn");if(!te)return;const pe=!!v&&V!=="idle"&&V!==
"connecting"&&V!=="error";te.classList.toggle("hidden",!pe)}l(Re,"updateSaveButton");function Je(te,pe){
const Ae=X("lyria-prompt-rows");if(!Ae)return;const Le=document.createElement("div");Le.className="f\
lex items-center gap-2",Le.innerHTML=`
                        <input type="text" value="${escapeHtml(te||"")}" placeholder="\u4F8B: minimal tec\
hno / warm acoustic guitar" class="flex-1 bg-gray-700 border border-gray-600 rounded px-2 py-1.5 tex\
t-[11px] text-white outline-none min-w-0" maxlength="4000">
                        <label class="flex items-center gap-1 text-[10px] text-gray-400 shrink-0">
                            <span>w</span>
                            <input type="range" min="0.1" max="5" step="0.1" value="${typeof pe=="nu\
mber"?pe:1}" class="accent-purple-400 w-16">
                            <span class="lyria-weight-label font-mono text-purple-300 w-8 text-right\
">${(typeof pe=="number"?pe:1).toFixed(1)}</span>
                        </label>
                        <button type="button" data-progress-no-spinner="true" class="lyria-prompt-re\
move shrink-0 w-6 h-6 rounded-full bg-gray-800 hover:bg-red-600 text-gray-400 hover:text-white text-\
[10px] flex items-center justify-center transition btn-hover"><i class="fas fa-times"></i></button>
                    `;const He=Le.querySelector('input[type="range"]'),nt=Le.querySelector(".lyria-w\
eight-label");He&&nt&&He.addEventListener("input",()=>{nt.textContent=parseFloat(He.value).toFixed(1)});
const wt=Le.querySelector(".lyria-prompt-remove");wt&&wt.addEventListener("click",()=>{Ae.querySelectorAll(
".lyria-prompt-row-wrap").length<=1||Le.remove()}),Le.classList.add("lyria-prompt-row-wrap"),Ae.appendChild(
Le)}l(Je,"addPromptRow");function Ze(){const te=document.querySelectorAll("#lyria-prompt-rows .lyria\
-prompt-row-wrap"),pe=[];return te.forEach(Ae=>{const Le=Ae.querySelector('input[type="text"]'),He=Ae.
querySelector('input[type="range"]'),nt=(Le?Le.value:"").trim();nt&&pe.push({text:nt,weight:parseFloat(
He?He.value:1)||1})}),pe}l(Ze,"collectPrompts");function at(){const te={},pe=l(ms=>{const pi=X(ms);return pi&&
pi.value!==""?parseFloat(pi.value):void 0},"num"),Ae=pe("lyria-bpm");Ae!==void 0&&(te.bpm=Math.round(
Ae));const Le=pe("lyria-guidance");Le!==void 0&&(te.guidance=Le);const He=pe("lyria-density");He!==void 0&&
(te.density=He);const nt=pe("lyria-brightness");nt!==void 0&&(te.brightness=nt);const wt=pe("lyria-t\
emperature");wt!==void 0&&(te.temperature=wt);const dt=X("lyria-scale");dt&&dt.value&&(te.scale=dt.value);
const Pt=X("lyria-mode");Pt&&Pt.value&&(te.music_generation_mode=Pt.value);const tn=X("lyria-mute-ba\
ss"),wn=X("lyria-mute-drums"),Gi=X("lyria-only-bass-drums");return tn&&(te.mute_bass=tn.checked),wn&&
(te.mute_drums=wn.checked),Gi&&(te.only_bass_and_drums=Gi.checked),te}l(at,"collectConfig");function Lt(){
[["lyria-bpm","lyria-bpm-label"],["lyria-guidance","lyria-guidance-label"],["lyria-density","lyria-d\
ensity-label"],["lyria-brightness","lyria-brightness-label"],["lyria-temperature","lyria-temperature\
-label"]].forEach(([pe,Ae])=>{const Le=X(pe),He=X(Ae);!Le||!He||Le.addEventListener("input",()=>{const nt=parseFloat(
Le.value);He.textContent=pe==="lyria-bpm"?String(Math.round(nt)):nt.toFixed(1)})})}l(Lt,"bindRangeLa\
bels");function Xt(){if($){try{$.close()}catch{}$=null}T=!1,P=0}l(Xt,"resetPlayback");function Wt(){
if(A=!1,S&&typeof S.abort=="function")try{S.abort()}catch{}S=null}l(Wt,"closeStream");async function Yt(){
Wt(),S=new AbortController,A=!0;try{const te=await fetch(`/api/gemini/music/stream?session_id=${encodeURIComponent(
v)}`,ne({method:"GET",signal:S.signal,headers:{Accept:"text/event-stream"},cache:"no-store"}));if(!te.
ok){const He=await te.json().catch(()=>({}));throw new Error(He.error||"\u30B9\u30C8\u30EA\u30FC\u30E0\u63A5\u7D9A\u306B\u5931\u6557\u3057\u307E\u3057\u305F")}
const pe=te.body.getReader(),Ae=new TextDecoder;let Le="";for(;A;){const{done:He,value:nt}=await pe.
read();if(He)break;Le+=Ae.decode(nt,{stream:!0});const wt=Le.split(`

`);Le=wt.pop();for(const dt of wt){const Pt=dt.split(`
`).find(wn=>wn.startsWith("data: "));if(!Pt)continue;const tn=Pt.slice(6);try{const wn=JSON.parse(tn);
Ee(wn)}catch{}}}}catch(te){if(te&&te.name==="AbortError")return;A&&(ee("\u30B9\u30C8\u30EA\u30FC\u30E0\u5207\u65AD\u3002\u518D\u63A5\u7D9A\u3057\u307E\u3059\u2026",
"connecting"),window.setTimeout(()=>{A&&v&&Yt()},1200))}finally{A=!1}}l(Yt,"openStream");function Ee(te){
if(te&&te.snapshot){const pe=te.status;if(pe==="error"){ee("\u30A8\u30E9\u30FC","error"),be();return}
if(pe==="closed"||pe==="stopped"){ee("\u7D42\u4E86","closed"),be();return}ee(pe==="paused"?"\u4E00\u6642\u505C\u6B62\u4E2D":
"\u63A5\u7D9A\u4E2D...",pe==="paused"?"paused":"connecting");return}if(te&&te.audio){ee("\u518D\u751F\u4E2D...",
"streaming"),oe(),Se(te.audio);return}if(te&&te.error){ee("\u30A8\u30E9\u30FC: "+te.error,"error"),be();
return}if(te&&te.final){ee("\u7D42\u4E86","closed"),be(),ye();return}}l(Ee,"handleStreamMessage");function Se(te){
if(!te)return;if(!$){const dt=window.AudioContext||window.webkitAudioContext;if(!dt)return;$=new dt(
{sampleRate:48e3}),T=!1,P=0}let pe;try{const dt=atob(te);pe=new Uint8Array(dt.length);for(let Pt=0;Pt<
dt.length;Pt++)pe[Pt]=dt.charCodeAt(Pt)}catch{return}const Ae=new Int16Array(pe.buffer),Le=Math.floor(
Ae.length/2);if(Le<1)return;const He=$.createBuffer(2,Le,48e3);for(let dt=0;dt<2;dt++){const Pt=He.getChannelData(
dt);for(let tn=0;tn<Le;tn++)Pt[tn]=Ae[tn*2+dt]/32768}$.state==="suspended"&&$.resume();const nt=$.createBufferSource();
nt.buffer=He,nt.connect($.destination),T||(P=$.currentTime+.08,T=!0);const wt=Math.max($.currentTime,
P);nt.start(wt),P=wt+He.duration}l(Se,"playChunk");async function Xe(te,pe){const Ae=await fetch("/a\
pi/gemini/music/command",ne({method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(
Object.assign({session_id:v,type:te},pe||{}))})),Le=await Ae.json().catch(()=>({}));if(!Ae.ok)throw new Error(
Le.error||"\u30B3\u30DE\u30F3\u30C9\u9001\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F");return Le}
l(Xe,"apiCommand");async function ot(){if(Z)return;const te=Ze();if(!te.length){showToast("\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u5165\u529B\u3057\
\u3066\u304F\u3060\u3055\u3044","warning",!0);return}Z=!0,ye(),ee("\u63A5\u7D9A\u4E2D...","connectin\
g");try{const pe=await fetch("/api/gemini/music/start",ne({method:"POST",headers:{"Content-Type":"ap\
plication/json"},body:JSON.stringify({weighted_prompts:te,config:at()})})),Ae=await pe.json().catch(
()=>({}));if(!pe.ok)throw new Error(Ae.error||"\u30BB\u30C3\u30B7\u30E7\u30F3\u958B\u59CB\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
v=Ae.session_id,K=at(),ee("\u63A5\u7D9A\u4E2D...","connecting"),Yt()}catch(pe){ee("\u30A8\u30E9\u30FC: "+
pe.message,"error"),showToast("Lyria RealTime: "+pe.message,"error",!0)}finally{Z=!1,ye()}}l(ot,"sta\
rtSession");async function xt(te){if(v){Z=!0,ye();try{await Xe("control",{action:te}),te==="PLAY"?ee(
"\u518D\u751F\u4E2D...","streaming"):te==="PAUSE"?ee("\u4E00\u6642\u505C\u6B62\u4E2D","paused"):te===
"STOP"?ee("\u505C\u6B62\u4E2D","stopped"):te==="RESET_CONTEXT"&&ee("\u30B3\u30F3\u30C6\u30AD\u30B9\u30C8\u3092\u30EA\u30BB\u30C3\u30C8...",
"connecting")}catch(pe){showToast("Lyria RealTime: "+pe.message,"error",!0),ee("\u30A8\u30E9\u30FC: "+
pe.message,"error")}finally{Z=!1,ye()}}}l(xt,"control");async function bn(){if(!v)return;const te=Ze();
if(!te.length){showToast("\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"warning",!0);return}Z=!0;try{await Xe("prompts",{weighted_prompts:te}),ee("\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u9069\u7528\u3057\u307E\u3057\u305F",
V==="paused"?"paused":"streaming"),showToast("\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u9069\u7528\u3057\u307E\u3057\u305F",
"success")}catch(pe){showToast("Lyria RealTime: "+pe.message,"error",!0)}finally{Z=!1,ye()}}l(bn,"ap\
plyPrompts");async function en(){if(!v)return;const te=at(),pe=K||{},Ae=te.bpm!==void 0&&te.bpm!==pe.
bpm,Le=te.scale!==void 0&&te.scale!==pe.scale,He=Ae||Le;Z=!0;try{await Xe("config",{config:te,reset_context:He}),
K=te,ee(He?"\u8A2D\u5B9A\u3092\u9069\u7528\u3057\u307E\u3057\u305F\uFF08\u30B3\u30F3\u30C6\u30AD\u30B9\u30C8\u3092\u30EA\u30BB\u30C3\u30C8\uFF09":
"\u8A2D\u5B9A\u3092\u9069\u7528\u3057\u307E\u3057\u305F",V==="paused"?"paused":"streaming"),showToast(
He?"\u8A2D\u5B9A\u3092\u9069\u7528\u3057\u307E\u3057\u305F\uFF08\u30B3\u30F3\u30C6\u30AD\u30B9\u30C8\u3092\u30EA\u30BB\u30C3\u30C8\uFF09":
"\u8A2D\u5B9A\u3092\u9069\u7528\u3057\u307E\u3057\u305F","success")}catch(nt){showToast("Lyria RealT\
ime: "+nt.message,"error",!0)}finally{Z=!1,ye()}}l(en,"applyConfig");async function Cn(){if(v){Z=!0,
ee("\u4FDD\u5B58\u4E2D...","connecting"),ye();try{const te=await fetch("/api/gemini/music/save",ne({
method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({session_id:v,thread_id:currentThreadId||
null})})),pe=await te.json().catch(()=>({}));if(!te.ok)throw new Error(pe.error||"\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
ee("\u4FDD\u5B58\u3057\u307E\u3057\u305F","closed"),be(),showToast("\u30C1\u30E3\u30C3\u30C8\u306B\u4FDD\u5B58\u3057\u307E\u3057\u305F",
"success"),pe.thread_id&&(currentThreadId=String(pe.thread_id),history.pushState({},"","/c/"+pe.thread_id),
get("welcome-screen").classList.add("hidden")),await loadMessages(pe.thread_id||currentThreadId),je(
!0)}catch(te){ee("\u30A8\u30E9\u30FC: "+te.message,"error"),showToast("Lyria RealTime: "+te.message,
"error",!0)}finally{Z=!1,ye()}}}l(Cn,"saveSession");function xe(){const te=X("lyria-prompt-rows");te&&
(te.innerHTML=""),Je("",1),K=null,F=0,["lyria-bpm","lyria-guidance","lyria-density","lyria-brightnes\
s","lyria-temperature"].forEach(Le=>{const He=X(Le);He&&(He.value=Le==="lyria-bpm"?"120":Le==="lyria\
-guidance"?"4":Le==="lyria-temperature"?"1.1":"0.5")});const pe=X("lyria-scale");pe&&(pe.value="");const Ae=X(
"lyria-mode");Ae&&(Ae.value="QUALITY"),["lyria-mute-bass","lyria-mute-drums","lyria-only-bass-drums"].
forEach(Le=>{const He=X(Le);He&&(He.checked=!1)}),Lt()}l(xe,"resetControls");function je(te){Wt(),v&&
fetch("/api/gemini/music/cancel",ne({method:"POST",headers:{"Content-Type":"application/json"},body:JSON.
stringify({session_id:v})})).catch(()=>{}),v=null,A=!1,be(),Xt()}l(je,"closeAndCleanup");async function gt(te){
if(!isLyriaRealtimeModel()){showToast("Lyria RealTime \u30E2\u30C7\u30EB\u3092\u9078\u629E\u3057\u3066\u304F\u3060\u3055\u3044",
"warning",!0);return}const pe=String(te||"").trim(),Ae=X("lyria-prompt-rows");if(pe&&Ae&&(Ae.innerHTML=
"",Je(pe,1)),v){await bn();return}!pe&&Ae&&!Ae.children.length&&Je("ambient electronic",1),await ot()}
l(gt,"sendPromptFromChat");function yn(){const te=X("lyria-play-btn");te&&te.addEventListener("click",
()=>{if(!v){ot();return}xt("PLAY")});const pe=X("lyria-pause-btn");pe&&pe.addEventListener("click",()=>xt(
"PAUSE"));const Ae=X("lyria-stop-btn");Ae&&Ae.addEventListener("click",()=>xt("STOP"));const Le=X("l\
yria-reset-btn");Le&&Le.addEventListener("click",()=>xt("RESET_CONTEXT"));const He=X("lyria-add-prom\
pt-btn");He&&He.addEventListener("click",()=>Je("",1));const nt=X("lyria-apply-prompts-btn");nt&&nt.
addEventListener("click",bn);const wt=X("lyria-apply-config-btn");wt&&wt.addEventListener("click",en);
const dt=X("lyria-save-btn");dt&&dt.addEventListener("click",Cn),Lt(),xe(),window.openLyriaStudio=gt,
window.sendLyriaRealtimePrompt=gt}l(yn,"init");function dn(){Z||je(!1)}return l(dn,"requestClose"),{
init:yn,open:gt,sendPromptFromChat:gt,requestClose:dn}})();Ni.init(),window.closeLyriaStudio=()=>Ni.
requestClose();const Ri=(()=>{const f="live-chat-turn-container",h=l(K=>document.getElementById(K),"\
$");function w(){const K=h("chat-container");if(!K)return null;const X=h("welcome-screen");X&&X.classList.
add("hidden");let ne=h(f);return ne||(ne=document.createElement("div"),ne.id=f,ne.className="live-ch\
at-turn max-w-3xl mx-auto w-full",K.appendChild(ne)),ne}l(w,"ensureContainer");function v(){const K=h(
"chat-container");K&&(K.scrollTop=K.scrollHeight)}l(v,"scrollChat");function S(){A()}l(S,"reset");function A(){
const K=h(f);K&&K.remove()}l(A,"clear");function $(K,X){K&&(K.querySelectorAll(".live-chat-row.is-ac\
tive").forEach(ne=>{ne!==X&&ne.classList.remove("is-active")}),X&&X.classList.add("is-active"))}l($,
"markLatestActive");function T(K,X){const ne=document.createElement("div");return ne.dataset.liveRole=
K,X&&(ne.dataset.liveTurnId=String(X)),ne.className=K==="user"?"live-chat-row flex justify-end":"liv\
e-chat-row flex justify-start",K==="user"?ne.innerHTML='<div class="max-w-[85%] rounded-2xl px-4 py-\
2.5 bg-blue-600/85 text-white text-sm shadow"><div class="live-chat-badge"><span class="audio-live-d\
ot"></span><span>Live \u767A\u8A71</span></div><div class="live-chat-text whitespace-pre-wrap break-words"></d\
iv></div>':ne.innerHTML='<div class="max-w-[90%] rounded-2xl px-4 py-3 bg-gray-800/85 border border-\
gray-700/80 text-gray-100 text-sm shadow"><div class="live-chat-badge"><span class="audio-live-dot">\
</span><span>Live \u5FDC\u7B54</span></div><div class="live-chat-thought hidden"></div><div class="live-chat-t\
ext whitespace-pre-wrap break-words"></div></div>',ne}l(T,"buildRow");function P(K,X){const ne=String(
X);return Array.from(K.children).find(ee=>ee.dataset&&ee.dataset.liveTurnId===ne)||null}l(P,"findTur\
nRow");function F(K,X,ne){if(!K||!ne||!String(ne).trim())return;const ee=w();if(!ee)return;let he=P(
ee,K);he||(he=T(X==="user"?"user":"assistant",K),ee.appendChild(he));const oe=he.querySelector(".liv\
e-chat-text");oe&&(oe.textContent=String(ne)),$(ee,he),v()}l(F,"upsertTurn");function H(K,X){if(!K||
!X||!String(X).trim())return;const ne=w();if(!ne)return;let ee=P(ne,K);ee||(ee=T("assistant",K),ne.appendChild(
ee));const he=ee.querySelector(".live-chat-thought");he&&(he.textContent=String(X),he.classList.remove(
"hidden")),$(ne,ee),v()}l(H,"upsertThought");function V(K,X){if(!X||!String(X).trim())return;const ne=w();
if(!ne)return;const ee=K==="user"?'[data-live-role="user"]':'[data-live-role="assistant"]';let he=ne.
querySelector(ee);he||(he=T(K==="user"?"user":"assistant",null),ne.appendChild(he));const oe=he.querySelector(
".live-chat-text");oe&&(oe.textContent=String(X)),$(ne,he),v()}l(V,"log");function Z(K){if(!K||!String(
K).trim())return;const X=w();if(!X)return;let ne=X.querySelector('[data-live-role="assistant"]');if(ne||
(V("assistant","\u2026"),ne=X.querySelector('[data-live-role="assistant"]')),!ne)return;const ee=ne.
querySelector(".live-chat-thought");ee&&(ee.textContent=String(K),ee.classList.remove("hidden")),v()}
return l(Z,"logThought"),window.LiveChatTranscript={reset:S,clear:A,log:V,logThought:Z,upsertTurn:F,
upsertThought:H},{reset:S,clear:A,log:V,logThought:Z,upsertTurn:F,upsertThought:H}})();(()=>{const f=l(
F=>document.getElementById(F),"$");let h=!1,w=null;function v(){const F=f("audio-settings-popover"),
H=f("audio-settings-trigger");!F||h||(typeof closeMinimalOptions=="function"&&closeMinimalOptions(),
typeof hideThinkingSlider=="function"&&hideThinkingSlider(),w&&(clearTimeout(w),w=null),F.classList.
remove("hidden"),h=!0,H&&H.setAttribute("aria-expanded","true"),requestAnimationFrame(()=>{requestAnimationFrame(
()=>{h&&F.classList.add("is-open")})}))}l(v,"open");function S(){const F=f("audio-settings-popover"),
H=f("audio-settings-trigger");!F||!h||(h=!1,F.classList.remove("is-open"),H&&H.setAttribute("aria-ex\
panded","false"),w&&clearTimeout(w),w=setTimeout(()=>{h||F.classList.add("hidden"),w=null},260))}l(S,
"close");function A(){h?S():v()}l(A,"toggle");function $(){var K,X,ne;const F=typeof getAudioUiMode==
"function"?getAudioUiMode():"none",H=f("sts-mode-label"),V=f("audio-settings-summary-text");if(!V)return;
const Z=[];if(F==="live-hybrid"||F==="voice-only"){const ee=f("model-select")?f("model-select").value:
"",he=typeof OPENAI_LIVE_STS_MODELS!="undefined"&&OPENAI_LIVE_STS_MODELS.has(ee),oe=f("sts-live-mode"),
be=he&&!!(oe&&oe.value==="translate");H&&(isGeminiLiveTranslateModel()||ee==="gpt-realtime-translate"||
be?H.textContent="Translate":isGeminiLiveTranscribeModel()||isXaiLiveTranscribeModel()||isTranscriptionModel()?
H.textContent="STT":H.textContent="Live");const ye=f("sts-voice-wrap"),Re=f("sts-voice");ye&&!ye.classList.
contains("hidden")&&Re&&Re.value&&Z.push(((K=Re.options[Re.selectedIndex])==null?void 0:K.text)||Re.
value);const Je=f("sts-lang-wrap"),Ze=f("sts-target-lang");Je&&!Je.classList.contains("hidden")&&Ze&&
Z.push(`\u2192 ${((X=Ze.options[Ze.selectedIndex])==null?void 0:X.text)||Ze.value}`);const at=f("sts\
-speed-wrap"),Lt=f("sts-speed");at&&!at.classList.contains("hidden")&&Lt&&Z.push(`${Number(Lt.value||
1).toFixed(2)}x`),he&&Z.push(be?"\u540C\u6642\u901A\u8A33":"\u540C\u6642\u767A\u8A71")}else if(F==="\
tts"){H&&(H.textContent="TTS");const ee=f("tts-voice");ee&&ee.value&&Z.push(((ne=ee.options[ee.selectedIndex])==
null?void 0:ne.text)||ee.value);const he=f("tts-speed");he&&!he.disabled&&Z.push(`${Number(he.value||
1).toFixed(2)}x`)}else if(F==="asr"){H&&(H.textContent="ASR");const ee=f("sarashina-asr-format");ee&&
ee.value&&Z.push(ee.value)}else if(F==="lyria"){H&&(H.textContent="Music");const ee=f("music-instrum\
ental");Z.push(ee&&ee.checked?"\u30A4\u30F3\u30B9\u30C8\u30A5\u30EB\u30E1\u30F3\u30BF\u30EB":"\u30DC\u30FC\u30AB\u30EB\u3042\u308A")}else if(F===
"lyria-realtime"){H&&(H.textContent="Lyria Live");const ee=f("lyria-bpm");ee&&Z.push(`${ee.value} BP\
M`)}V.textContent=Z.length?Z.join(" \xB7 "):"\u8A2D\u5B9A"}l($,"updateSummary");function T(F){F==="n\
one"&&S(),$()}l(T,"syncModel");function P(){const F=f("audio-settings-trigger"),H=f("audio-settings-\
summary"),V=f("audio-settings-popover-close"),Z=f("audio-settings-popover");F&&F.addEventListener("c\
lick",K=>{K.stopPropagation(),A()}),H&&H.addEventListener("click",K=>{K.stopPropagation(),A()}),V&&V.
addEventListener("click",()=>S()),Z&&(Z.addEventListener("change",K=>{K&&K.target&&K.target.id==="st\
s-live-mode"&&typeof updateStsOptions=="function"&&updateStsOptions(),$()}),Z.addEventListener("inpu\
t",()=>$())),document.addEventListener("click",K=>{if(!h)return;const X=f("audio-composer-wrap");X&&
!X.contains(K.target)&&S()}),document.addEventListener("keydown",K=>{h&&K.key==="Escape"&&S()}),window.
AudioSettingsPopover={open:v,close:S,toggle:A,updateSummary:$,syncModel:T},window.VoiceStudioOpen=!1,
window.VoiceStudio={open:v,close:S,closeIfOpen:S,log:Ri.log,logThought:Ri.logThought,isStudioMode:l(
()=>isStsModel(),"isStudioMode"),syncDock:l(()=>$(),"syncDock")},$()}return l(P,"init"),{init:P,open:v,
close:S,toggle:A,updateSummary:$,syncModel:T}})().init();let gn=null;function gs(){if(gn&&(gn.stop(),
gn=null),Un){try{Un.pause()}catch{}try{Un.src=""}catch{}Un=null}}l(gs,"stopStsPlayback");function Bi(){
if($t.isActive()){$t._cancel();return}Et&&Et.state==="recording"&&(oi=!0,Et.stop())}l(Bi,"cancelReco\
rding");function Fi(){const f=isStsModel(),h=navigator.mediaDevices&&navigator.mediaDevices.getSupportedConstraints?
navigator.mediaDevices.getSupportedConstraints():{},w={channelCount:1};return f&&!isTranscriptionModel()&&
!isGeminiLiveTranscribeModel()&&!isXaiLiveTranscribeModel()?(h.echoCancellation!==!1&&(w.echoCancellation=
!0),h.noiseSuppression!==!1&&(w.noiseSuppression=!0),h.autoGainControl!==!1&&(w.autoGainControl=!0),
{audio:w}):f?{audio:!0}:(h.echoCancellation&&(w.echoCancellation=!1),h.noiseSuppression&&(w.noiseSuppression=
!1),h.autoGainControl&&(w.autoGainControl=!1),{audio:w})}l(Fi,"getMicCaptureConstraints"),get("mic-b\
tn").onclick=async()=>{if(abortController){showToast("\u56DE\u7B54\u751F\u6210\u4E2D\u3067\u3059\u3002\u5B8C\u4E86\u307E\u3067\u304A\u5F85\u3061\u3044\u305F\u3060\u304F\u304B\u3001\u505C\u6B62\u3057\u3066\u304F\u3060\u3055\u3044\u3002",
"warning",!0);return}if(uploadProgressState.active>0){showToast("\u30D5\u30A1\u30A4\u30EB\u306E\u9001\u4FE1\u30FB\u51E6\u7406\u4E2D\u3067\u3059\u3002\u3057\u3070\u3089\u304F\u304A\u5F85\u3061\u304F\u3060\u3055\u3044\u3002",
"warning",!0);return}if($t.isActive()){if(!$t.capturing){await $t.enableMicCapture();return}get("mic\
-btn").classList.remove("bg-red-600","animate-pulse","is-live-active"),get("mic-btn").classList.add(
"bg-gray-700"),$t.stop();return}if(Et&&Et.state==="recording"){Et.stop(),get("mic-btn").classList.remove(
"bg-red-600","animate-pulse"),get("mic-btn").classList.add("bg-gray-700"),isStsModel()||hn("\u9332\u97F3\u3092\u51E6\u7406\u4E2D\u2026",
"processing"),isStsModel()&&setStsStatus("Processing...",!0);return}try{if(isStsModel())try{const w=new Audio;
w.src="data:audio/wav;base64,UklGRiQAAABXQVZFRm10IBAAAAABAAEARKwAAIhYAQACABAAZGF0YQAAAAA=",w.play().
catch(()=>{})}catch{}if(isRealtimeSessionModel()){await $t.start();return}isStsModel()||(Oi(),hn("\u9332\u97F3\
\u6E96\u5099\u4E2D\u2026","processing"));const f=await navigator.mediaDevices.getUserMedia(Fi());Et=
new MediaRecorder(f),Dn=[],oi=!1;const h=isStsModel();Et.ondataavailable=w=>Dn.push(w.data),Et.onstop=
async()=>{if(oi){Dn=[],get("file-preview").classList.add("hidden"),f.getTracks().forEach($=>$.stop()),
Vn(),Sn(),h||(hn("\u9332\u97F3\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F","idle"),
zn=setTimeout(()=>hn("","hidden"),900)),isStsModel()&&setStsStatus("Canceled",!1),setTimeout(()=>{isStsModel()&&
setStsStatus("Tap to speak",!1)},800);return}const w=new Blob(Dn,{type:"audio/webm"}),v=new File([w],
"recording.webm",{type:"audio/webm"}),S=new FormData;S.append("file",v),get("file-preview").classList.
remove("hidden");const A=h;get("file-name").innerText=A?"Processing voice...":"Transcribing...";try{
if(A){if(!currentThreadId){const ee=await(await apiFetch(CHAT_CONFIG.urls.handleThreads,{method:"POS\
T",headers:{"Content-Type":"application/json"},body:JSON.stringify({is_temporary:temporaryChatEnabled})})).
json();currentThreadId=ee.id!==null&&ee.id!==void 0?String(ee.id):ee.id,setTemporaryChatUiState(!!(ee&&
ee.is_temporary)),setCurrentChatHeaderTitle(ee&&ee.title),applyTemporaryChatRuntimeMeta(ee||{}),ensureTemporaryChatHeartbeat(
!0),history.pushState({},"","/c/"+ee.id),get("welcome-screen").classList.add("hidden")}currentThreadId&&
activeSkill&&(threadSkillMap[currentThreadId]=activeSkill,pendingSkillForNewThread=null),S.append("m\
odel",get("model-select").value),S.append("thread_id",currentThreadId),get("sts-voice")&&S.append("s\
ts_voice",get("sts-voice").value||""),get("sts-reasoning-effort")&&S.append("sts_reasoning_effort",get(
"sts-reasoning-effort").value||""),get("sts-speed")&&S.append("sts_speed",get("sts-speed").value||""),
get("sts-rate-in")&&S.append("sts_rate_in",get("sts-rate-in").value||""),get("sts-rate-out")&&S.append(
"sts_rate_out",get("sts-rate-out").value||""),get("sts-thinking-level")&&S.append("sts_thinking_leve\
l",get("sts-thinking-level").value||""),get("sts-include-thoughts")&&S.append("sts_include_thoughts",
get("sts-include-thoughts").checked?"true":""),setStsStatus("Sending audio...",!0);const $=await apiFetch(
"/sts",{method:"POST",body:S});if(!$.ok){const ne=await $.json().catch(()=>({}));throw new Error(ne.
error||"Speech-to-speech failed")}const T=$.body.getReader(),P=new TextDecoder;let F="",H=null,V=null;
stsOpt("sts-auto-play")&&(V=new On,gn=V),setStsStatus(isTranscriptionModel()?"Transcribing...":"Proc\
essing audio...",!0);let Z=!0,K="",X="";for(;;){const{done:ne,value:ee}=await T.read();if(ne)break;F+=
P.decode(ee,{stream:!0});const he=F.split(`
`);F=he.pop();for(const oe of he){if(!oe.trim())continue;const be=JSON.parse(oe);if(be.error)throw new Error(
be.error);be.audio_delta&&V&&(Z&&(setStsStatus("Playing response...",!1),Z=!1),await V.addChunk(be.audio_delta)),
be.input_delta&&(K+=be.input_delta,window.VoiceStudio&&window.VoiceStudio.log("user",K)),be.transcript_delta&&
(X+=be.transcript_delta,window.VoiceStudio&&window.VoiceStudio.log("assistant",X)),(be.final||be.audio_url)&&
(H=be)}}window.VoiceStudio&&!K.trim()&&window.VoiceStudio.log("user","\uFF08\u97F3\u58F0\u30E1\u30C3\u30BB\u30FC\u30B8\uFF09"),
H&&(H.audio_url||H.transcription_only)&&(stsOpt("sts-auto-restart")&&isStsModel()?setTimeout(()=>{setStsStatus(
"Listening...",!0),get("mic-btn").click()},500):setStsStatus("Tap to speak",!1),await loadMessages(currentThreadId))}else{
const $=get("set-mic-transcribe-mode");if(!!($&&$.value==="llm")&&!supportsAudioInputModel()){showToast(
"\u73FE\u5728\u306E\u30E2\u30C7\u30EB\u306FLLM\u97F3\u58F0\u6587\u5B57\u8D77\u3053\u3057\uFF08\u97F3\u58F0\u5165\u529B\uFF09\u306B\u5BFE\u5FDC\u3057\u3066\u3044\u307E\u305B\u3093",
"error",!0);return}S.append("llm_model",get("model-select")&&get("model-select").value||"");const F=await(await apiFetch(
CHAT_CONFIG.urls.transcribe,{method:"POST",body:S})).json();if(F.transcript){const H=get("prompt-inp\
ut");H.value+=(H.value?" ":"")+F.transcript,H.style.height="auto",H.style.height=H.scrollHeight+"px"}else
showToast(F.error||"Transcription failed","error",!0)}}catch($){showToast("Audio processing error: "+
$.message,"error",!0)}finally{get("file-preview").classList.add("hidden"),f.getTracks().forEach($=>$.
stop()),Vn(),Sn(),A||hn("","hidden"),A&&setStsStatus("Tap to speak",!1)}},Et.start(),get("mic-btn").
classList.remove("bg-gray-700"),get("mic-btn").classList.add("bg-red-600","animate-pulse"),isStsModel()||
(hn("\u9332\u97F3\u4E2D\u2026","recording"),rs(f)),ls(f),isStsModel()&&setStsStatus("Recording... Ta\
p to stop",!0)}catch{Sn(),isStsModel()||hn("","hidden"),alert("Microphone access denied or not avail\
able.")}};const Nn=l((f,h)=>{if(!f)return;const w=f.querySelector("span");w?w.textContent=h:f.textContent=
h},"setLibBtnLabel");window.updateLibSelectionUi=function(){lib.selected||(lib.selected=new Set);const f=lib.
selected.size,h=get("lib-del-btn"),w=get("lib-download-btn"),v=get("lib-attach-btn"),S=get("lib-rena\
me-btn"),A=get("lib-usage-btn");if(h&&(h.disabled=f===0,Nn(h,f?`\u524A\u9664 (${f})`:"\u524A\u9664")),
w&&(w.disabled=f===0,Nn(w,f?`\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9 (${f})`:"\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9")),
v&&(v.disabled=f===0,Nn(v,f?`\u6DFB\u4ED8 (${f})`:"\u6DFB\u4ED8")),S&&(S.disabled=f!==1,Nn(S,"\u540D\u524D\u5909\u66F4")),
A&&(A.disabled=f!==1,Nn(A,"\u4F7F\u7528\u30C1\u30E3\u30C3\u30C8")),lib.modal){const $=window.matchMedia(
"(max-width: 768px)").matches;lib.modal.classList.toggle("lib-selecting",$&&f>0)}};function Di(f){lib.
attachMode=!!f}l(Di,"setLibAttachMode");const Hi=l((f=!1)=>{Di(f),showModal("lib-modal"),loadLibraryFiles(),
location.pathname!=="/library"&&history.pushState({modal:"library"},"","/library")},"openLibModal");
if(window.closeLibModal=(f=!1)=>{window.__libProjectAttachCallback=null,hideModal("lib-modal"),!f&&location.
pathname==="/library"&&history.back()},get("lib-btn").onclick=()=>Hi(!1),get("lib-del-btn").onclick=
deleteSelectedFiles,get("lib-download-btn")&&(get("lib-download-btn").onclick=()=>downloadSelectedLibraryFiles()),
get("lib-attach-btn")&&(get("lib-attach-btn").onclick=()=>{if(typeof window.__libProjectAttachCallback==
"function"){const f=window.__libProjectAttachCallback;window.__libProjectAttachCallback=null,f(Array.
from(lib.selected||[]));return}attachSelectedLibraryFiles()}),get("lib-rename-btn")&&(get("lib-renam\
e-btn").onclick=()=>renameSelectedLibraryFile()),get("lib-usage-btn")&&(get("lib-usage-btn").onclick=
()=>showSelectedFileUsage()),get("upload-lib-btn")&&(get("upload-lib-btn").onclick=()=>Hi(!0)),get("\
lib-search")){let f=null;get("lib-search").oninput=()=>{lib.searchQuery=(get("lib-search").value||"").
trim(),f&&clearTimeout(f),f=setTimeout(()=>loadLibraryFiles(),250)}}if(get("lib-sort")){const f=localStorage.
getItem(LIB_SORT_KEY)||"newest";get("lib-sort").value=f,get("lib-sort").onchange=()=>{const h=get("l\
ib-sort").value||"newest";localStorage.setItem(LIB_SORT_KEY,h),loadLibraryFiles()}}get("lib-favorite\
-filter-btn")&&(lib.favoritesOnly=localStorage.getItem(LIB_FAVORITES_ONLY_KEY)==="true",get("lib-fav\
orite-filter-btn").onclick=()=>{lib.favoritesOnly=!lib.favoritesOnly,localStorage.setItem(LIB_FAVORITES_ONLY_KEY,
String(lib.favoritesOnly)),loadLibraryFiles()}),get("lib-load-more-btn")&&(get("lib-load-more-btn").
onclick=()=>loadLibraryFiles(!0));const ps=l(()=>{editingSkillUuid=null,get("skill-modal-title").textContent=
"Create New Skill",get("save-skill-btn").innerText="Create Skill",showModal("skill-modal"),get("skil\
l-name").value="",get("skill-desc").value="",get("skill-inst").value="",location.pathname!=="/skill"&&
history.pushState({modal:"skill"},"","/skill")},"openSkillModal");window.closeSkillModal=(f=!1)=>{hideModal(
"skill-modal"),!f&&location.pathname==="/skill"&&history.back()},get("add-skill-btn").onclick=()=>ps(),
get("save-skill-btn").onclick=async()=>{const f=get("skill-name").value,h=get("skill-desc").value,w=get(
"skill-inst").value;if(f&&w){const v=editingSkillUuid?"PUT":"POST",S=editingSkillUuid?`/api/skills/${editingSkillUuid}`:
CHAT_CONFIG.urls.handleSkills;await apiFetch(S,{method:v,headers:{"Content-Type":"application/json"},
body:JSON.stringify({name:f,description:h,instruction:w})}),window.closeSkillModal(),loadSkills(),editingSkillUuid&&
activeSkill&&activeSkill.uuid===editingSkillUuid&&(activeSkill.name=f,activeSkill.instruction=w,applyActiveSkill(
activeSkill))}else alert("Name and Instruction are required.")},document.addEventListener("click",function(f){
if(f.target.closest(".edit-btn")){const w=f.target.closest(".edit-btn").getAttribute("data-id");beginEditMessage(
w)}if(f.target.closest(".code-toggle")){const h=f.target.closest(".code-toggle"),w=h.closest(".code-\
wrapper");if(!w)return;const v=w.classList.toggle("collapsed");w.setAttribute("data-collapsed",v?"tr\
ue":"false"),h.setAttribute("aria-expanded",v?"false":"true"),h.innerHTML=v?'<i class="fas fa-chevro\
n-down"></i>':'<i class="fas fa-chevron-up"></i>',h.title=v?"\u5C55\u958B":"\u6298\u308A\u305F\u305F\u3080",
h.setAttribute("aria-label",v?"\u5C55\u958B":"\u6298\u308A\u305F\u305F\u3080")}if(f.target.closest("\
.download-btn")){const h=f.target.closest(".download-btn"),w=h.getAttribute("data-code"),v=(h.getAttribute(
"data-lang")||"txt").toLowerCase();if(w)try{const S=decodeURIComponent(w),A=new Blob([S],{type:"text\
/plain"}),$=URL.createObjectURL(A),T=document.createElement("a");T.href=$;let F={python:"py",javascript:"\
js",typescript:"ts",markdown:"md",html:"html",css:"css",json:"json",xml:"xml",sql:"sql",bash:"sh",sh:"\
sh",shell:"sh",zsh:"sh",c:"c",cpp:"cpp",csharp:"cs",cs:"cs",java:"java",kotlin:"kt",swift:"swift",go:"\
go",rust:"rs",ruby:"rb",php:"php",perl:"pl",lua:"lua",r:"r",matlab:"m",yaml:"yaml",yml:"yaml",toml:"\
toml",ini:"ini",plaintext:"txt",text:"txt"}[v]||v;(v.length>8||/[^a-z0-9]/.test(v))&&(F="txt");let H=`\
code.${F}`;v==="dockerfile"&&(H="Dockerfile"),v==="makefile"&&(H="Makefile"),T.download=H,document.body.
appendChild(T),T.click(),document.body.removeChild(T),URL.revokeObjectURL($)}catch(S){console.error(
"Download failed",S)}}if(f.target.closest(".coding-target-btn")&&selectCodingTargetFromButton(f.target.
closest(".coding-target-btn")),f.target.closest(".copy-btn")){const h=f.target.closest(".copy-btn"),
w=h.getAttribute("data-code");w&&window.copyCode(h,w)}if(f.target.closest(".html-preview-btn")){const w=f.
target.closest(".html-preview-btn").getAttribute("data-code");w&&openHtmlCodePreview(w)}if(f.target.
closest(".canvas-preview-btn")){const h=f.target.closest(".canvas-preview-btn");previewCanvasCodeFromButton(
h)}}),document.querySelectorAll(".modal-overlay").forEach(f=>{f.addEventListener("click",h=>{h.target===
f&&bi(f.id)})}),currentThreadId?loadMessages(currentThreadId):schedulePromptTokenEstimate(!0)});function updateFilePreview(){
const e=get("file-preview"),t=get("file-name"),n=get("upload-total-progress"),i=get("upload-total-pr\
ogress-bar"),a=get("file-preview-thumbs"),o=get("upload-modal-status-text"),r=get("upload-modal-tota\
l-progress"),c=get("upload-modal-total-progress-bar");if(!e||!t)return;if(a){const C=document.querySelectorAll(
"#upload-list .upload-row");a.innerHTML="",C.forEach((M,O)=>{const R=M.getAttribute("data-local-url"),
U=M.getAttribute("data-filename"),I=M.querySelector("img.upload-preview")!==null;let j;if(I){let L=R;
if(!L&&U){const E=U.replace(/^\d+\//,"");L=buildAttachmentPreviewUrl(E)}L&&(j=document.createElement(
"img"),j.src=L,j.className="thumb-item shadow-sm",j.dataset.viewerSrc=L,j.dataset.viewerFilename=U||
L.split("/").pop(),j.uploadRow=M,j.onclick=function(E){E.preventDefault(),openImageViewer(this.dataset.
viewerSrc,".thumb-item",this)},j.onerror=function(){this.parentElement.replaceChild(d("ERR"),this)})}
j||(j=d("FILE")),j.style.animationDelay=`${O*32}ms`,a.appendChild(j)}),C.length>0?a.classList.remove(
"hidden"):a.classList.add("hidden")}function d(C){const M=document.createElement("div");return M.className=
"thumb-item bg-gray-800 flex items-center justify-center text-gray-500 text-[9px] shadow-sm font-bol\
d",M.innerText=C,M}l(d,"createFileThumb");const u=collectImageUrlsForSend(),m=uploadProgressState.total,
b=uploadProgressState.completed,g=uploadProgressState.active;m===0&&(e.classList.add("hidden"),n&&n.
classList.add("hidden"),r&&r.classList.add("hidden"),a&&a.classList.add("hidden"));const y=get("send\
-btn"),x=get("mic-btn"),k=get("mask-btn"),_=isStopMode;if(g>0?(y&&(y.disabled=!0),x&&(x.disabled=!0),
k&&(k.disabled=!0)):_||(y&&(y.disabled=!1),x&&(x.disabled=!1),k&&(k.disabled=!1)),g>0){const C=`Prep\
aring... (${b}/${m})`;e.classList.remove("hidden"),t.innerText=C,o&&(o.innerText=`(${b}/${m})`);let M=b*
100,O=0;for(let I in uploadProgressState.perFilePct)M+=uploadProgressState.perFilePct[I],O++;const R=m>
0?M/(m*100)*100:0,U=`${Math.min(100,R)}%`;n&&i&&(n.classList.remove("hidden"),i.style.width=U),r&&c&&
(r.classList.remove("hidden"),c.style.width=U)}else o&&(o.innerText=""),r&&r.classList.add("hidden"),
u.length>0?(e.classList.remove("hidden"),t.innerText=`${u.length} files ready`,n&&n.classList.add("h\
idden")):(e.classList.add("hidden"),t.innerText="",n&&n.classList.add("hidden"));schedulePromptTokenEstimate()}
l(updateFilePreview,"updateFilePreview");function updateMaskPreview(){const e=get("mask-preview"),t=get(
"mask-name");!e||!t||(currentMaskImage?(e.classList.remove("hidden"),t.innerText=`Mask: ${currentMaskImage.
split("/").pop()}`):(e.classList.add("hidden"),t.innerText=""))}l(updateMaskPreview,"updateMaskPrevi\
ew");const markerToolHints={draw:"\u30DE\u30FC\u30AB\u30FC\uFF08\u8272\u30FB\u900F\u660E\u5EA6\u5909\u66F4\u53EF\uFF09 / \u4E8C\u672C\u6307\u3067\u62E1\u5927",
mosaic:"\u30C9\u30E9\u30C3\u30B0\u3067\u7BC4\u56F2\u30E2\u30B6\u30A4\u30AF\uFF08\u8907\u6570\u8FFD\u52A0\u53EF\uFF09 / \u4E8C\u672C\u6307\u3067\u62E1\u5927",
crop:"\u5916\u5074\u3092\u30C9\u30E9\u30C3\u30B0\u3057\u3066\u5207\u308A\u53D6\u308A / \u4E8C\u672C\u6307\u3067\u62E1\u5927"};
function normalizeMarkerHexColor(e){const t=String(e||"").trim().toLowerCase();if(/^#[0-9a-f]{6}$/.test(
t))return t;if(/^#[0-9a-f]{3}$/.test(t)){const n=t[1],i=t[2],a=t[3];return`#${n}${n}${i}${i}${a}${a}`}
return"#facc15"}l(normalizeMarkerHexColor,"normalizeMarkerHexColor");function markerHexToRgb(e){const t=normalizeMarkerHexColor(
e);return{r:parseInt(t.slice(1,3),16),g:parseInt(t.slice(3,5),16),b:parseInt(t.slice(5,7),16)}}l(markerHexToRgb,
"markerHexToRgb");function clampMarkerOpacityPct(e,t=60){const n=Number(e),i=Number.isFinite(n)?n:t;
return Math.max(MARKER_OPACITY_MIN_PCT,Math.min(MARKER_OPACITY_MAX_PCT,i))}l(clampMarkerOpacityPct,"\
clampMarkerOpacityPct");function formatMarkerOpacityPct(e){const t=Math.round(clampMarkerOpacityPct(
e)*10)/10;return Number.isInteger(t)?String(t):String(t).replace(/\.0$/,"")}l(formatMarkerOpacityPct,
"formatMarkerOpacityPct");function syncMarkerColorControls(){const e=normalizeMarkerHexColor(markerState.
colorHex);markerState.colorHex=e;const t=Math.max(MARKER_OPACITY_MIN_ALPHA,Math.min(1,Number(markerState.
opacity)||.6));markerState.opacity=t;const n=t*100,i=formatMarkerOpacityPct(n),a=get("marker-color-p\
icker");a&&a.value!==e&&(a.value=e);const o=get("marker-opacity");o&&o.value!==i&&(o.value=i);const r=get(
"marker-opacity-number");r&&r.value!==i&&(r.value=i);const c=get("marker-opacity-value");c&&(c.textContent=
`${i}%`),document.querySelectorAll("#marker-toolbar .marker-color-chip[data-marker-color]").forEach(
u=>{const m=normalizeMarkerHexColor(u.getAttribute("data-marker-color"));u.classList.toggle("active",
m===e)})}l(syncMarkerColorControls,"syncMarkerColorControls");function setMarkerColor(e){markerState.
colorHex=normalizeMarkerHexColor(e),syncMarkerColorControls()}l(setMarkerColor,"setMarkerColor");function setMarkerOpacity(e){
const t=clampMarkerOpacityPct(e,60);markerState.opacity=t/100,syncMarkerColorControls()}l(setMarkerOpacity,
"setMarkerOpacity");function setMarkerMode(e){markerState.mode=e,e!=="mosaic"&&(markerState.mosaicPreviewRect=
null);const t=get("marker-tool-draw"),n=get("marker-tool-mosaic"),i=get("marker-tool-crop");t&&t.classList.
toggle("active",e==="draw"),n&&n.classList.toggle("active",e==="mosaic"),i&&i.classList.toggle("acti\
ve",e==="crop");const a=get("marker-tool-hint");a&&(a.textContent=markerState.maskMode?e==="auto"?"\u753B\
\u50CF\u3092\u30BF\u30C3\u30D7\u3059\u308B\u3068\u8FD1\u4F3C\u8272\u306E\u3064\u306A\u304C\u3063\u305F\u7BC4\u56F2\u3092\u5857\u308A\u307E\u3059":
"\u767D\u304F\u5857\u3063\u305F\u90E8\u5206\u304C\u524A\u9664\u5BFE\u8C61\u306B\u306A\u308A\u307E\u3059 / \u4E8C\u672C\u6307\u3067\u62E1\u5927":
markerToolHints[e]||"");const o=get("marker-crop-reset");o&&o.classList.toggle("hidden",e!=="crop"),
document.querySelectorAll(".marker-edit-only").forEach(C=>C.classList.toggle("hidden",markerState.maskMode));
const r=get("marker-tool-mosaic"),c=get("marker-tool-crop");r&&r.classList.toggle("hidden",markerState.
maskMode),c&&c.classList.toggle("hidden",markerState.maskMode);const d=get("marker-tool-draw"),u=get(
"marker-tool-auto");d&&(d.textContent=markerState.maskMode?"\u30D6\u30E9\u30B7":"\u30DE\u30FC\u30AB\u30FC"),
u&&(u.classList.toggle("hidden",!markerState.maskMode),u.classList.toggle("active",e==="auto")),d&&d.
classList.toggle("active",e==="draw");const m=get("marker-brush-control");m&&m.classList.toggle("hid\
den",markerState.maskMode&&e==="auto");const b=get("marker-auto-tolerance-control");b&&b.classList.toggle(
"hidden",!markerState.maskMode||e!=="auto");const g=get("marker-modal-title"),y=get("marker-modal-de\
scription"),x=get("marker-save");g&&(g.textContent=markerState.maskMode?"\u30DE\u30B9\u30AF\u4F5C\u6210":
"\u753B\u50CF\u7DE8\u96C6"),y&&(y.textContent=markerState.maskMode?"\u767D\u304F\u5857\u3063\u305F\u9818\u57DF\u304C\u524A\u9664\u5BFE\u8C61\u3067\u3059\u3002\u30D6\u30E9\u30B7\u307E\u305F\u306F\u81EA\u52D5\u5857\u308A\u3092\u4F7F\u3048\u307E\u3059\u3002\u30DE\
\u30B9\u30AF\u306F\u5BFE\u8C61\u753B\u50CF\u3068\u540C\u3058\u30B5\u30A4\u30BA\u3067\u4F5C\u6210\u3055\u308C\u307E\u3059\u3002":
"\u30DE\u30FC\u30AB\u30FC\u30FB\u30E2\u30B6\u30A4\u30AF\u30FB\u30C8\u30EA\u30DF\u30F3\u30B0\u304C\u53EF\u80FD\u3067\u3059\u3002\u9001\u4FE1\u6642\u306B\u7DE8\u96C6\u6E08\u307F\u753B\u50CF\u306E\u78BA\u8A8D\u3092\u4FC3\u3057\u307E\u3059\u3002"),
x&&(x.textContent=markerState.maskMode?"\u30DE\u30B9\u30AF\u3092\u4F5C\u6210":"\u4FDD\u5B58\u3057\u3066\u53CD\u6620");
const k=get("marker-canvas");k&&(k.style.pointerEvents=e==="crop"?"none":"auto");const _=get("marker\
-crop-canvas");_&&(_.style.pointerEvents=e==="crop"?"auto":"none"),e==="crop"&&(!markerState.cropRect||
markerState.cropRect.w<=1||markerState.cropRect.h<=1)&&resetCropRectToFull(),renderCropOverlay()}l(setMarkerMode,
"setMarkerMode");function clearCropRect(){resetCropRectToFull(),renderCropOverlay()}l(clearCropRect,
"clearCropRect");function resetCropRectToFull(){const e=get("marker-crop-canvas");if(!e)return;const t=Math.
max(1,e.width||0),n=Math.max(1,e.height||0);t<=1||n<=1||(markerState.cropRect={x:0,y:0,w:t,h:n})}l(resetCropRectToFull,
"resetCropRectToFull");function clampMarkerViewOffset(){if(markerView.scale=Math.min(markerView.maxScale,
Math.max(markerView.minScale,Number(markerView.scale)||1)),markerView.scale<=markerView.minScale+1e-4){
markerView.offsetX=0,markerView.offsetY=0;return}const e=get("marker-stage"),t=get("marker-viewport");
if(!e||!t)return;const n=Math.max(1,e.clientWidth||0),i=Math.max(1,e.clientHeight||0),a=Math.max(1,t.
offsetWidth||t.clientWidth||0),o=Math.max(1,t.offsetHeight||t.clientHeight||0);if(n<=1||i<=1||a<=1||
o<=1)return;const r=(n-a)/2,c=(i-o)/2,d=a*markerView.scale,u=o*markerView.scale,m=Math.min(n*.45,Math.
max(24,n*.12)),b=Math.min(i*.45,Math.max(24,i*.12)),g=m-r-d,y=n-m-r,x=b-c-u,k=i-b-c,_=l((C,M,O)=>Number.
isFinite(C)?M>O?(M+O)/2:Math.min(O,Math.max(M,C)):0,"clampOffset");markerView.offsetX=_(markerView.offsetX,
g,y),markerView.offsetY=_(markerView.offsetY,x,k)}l(clampMarkerViewOffset,"clampMarkerViewOffset");function applyMarkerTransform(){
const e=get("marker-viewport");e&&(clampMarkerViewOffset(),e.style.transform=`translate(${markerView.
offsetX}px, ${markerView.offsetY}px) scale(${markerView.scale})`)}l(applyMarkerTransform,"applyMarke\
rTransform");function resetMarkerTransform(){markerView.scale=1,markerView.offsetX=0,markerView.offsetY=
0,applyMarkerTransform()}l(resetMarkerTransform,"resetMarkerTransform");function getRowMarkerKey(e){
return e&&(e.dataset.uploadId||e.getAttribute("data-filename"))||null}l(getRowMarkerKey,"getRowMarke\
rKey");function setRowMarkerState(e,t){const n=getRowMarkerKey(e);n&&(t?markerAppliedUploads.add(n):
markerAppliedUploads.delete(n));const i=e?e.querySelector(".upload-marker-tag"):null;i&&i.classList.
toggle("hidden",!t)}l(setRowMarkerState,"setRowMarkerState");function hasMarkerHint(){return markerAppliedUploads.
size>0}l(hasMarkerHint,"hasMarkerHint");function normalizeAttachmentSource(e){const t=String(e||"").
trim().toLowerCase();return t==="library"||t==="lib"?"library":t==="upload"||t==="uploaded"?"upload":
"unknown"}l(normalizeAttachmentSource,"normalizeAttachmentSource");function normalizeAttachmentDisplayName(e){
if(e==null)return"";let t=String(e).replace(/\u0000/g,"");return t=t.replace(/\r/g," ").replace(/\n/g,
" ").replace(/\t/g," "),t=t.trim(),!t||(t=t.split("/").pop().split("\\").pop().trim(),t=t.replace(/\s{2,}/g,
" "),t=t.replace(/[<>:"/\\|?*]+/g,"_"),!t||t==="."||t==="..")?"":(t.length>180&&(t=t.slice(0,180).trim()),
t)}l(normalizeAttachmentDisplayName,"normalizeAttachmentDisplayName");function defaultAttachmentDisplayName(e){
const t=normalizeAttachmentPath(e);return t?t.split("/").pop()||t:""}l(defaultAttachmentDisplayName,
"defaultAttachmentDisplayName");function setAttachmentNameForPath(e,t){const n=normalizeAttachmentPath(
e);if(!n)return;const i=normalizeAttachmentDisplayName(t)||defaultAttachmentDisplayName(n);i&&attachmentNameByPath.
set(n,i)}l(setAttachmentNameForPath,"setAttachmentNameForPath");function getAttachmentNameForPath(e){
const t=normalizeAttachmentPath(e);if(!t)return"";const n=normalizeAttachmentDisplayName(attachmentNameByPath.
get(t));return n||defaultAttachmentDisplayName(t)}l(getAttachmentNameForPath,"getAttachmentNameForPa\
th");function setRowAttachmentName(e,t){if(!e)return;const n=normalizeAttachmentDisplayName(t)||getAttachmentNameForPath(
e.getAttribute("data-filename"))||"file";e.dataset.displayName=n;const i=e.querySelector(".truncate");
i&&(i.textContent=n);const a=e.getAttribute("data-filename");a&&setAttachmentNameForPath(a,n)}l(setRowAttachmentName,
"setRowAttachmentName");function isRowAttachmentNameCustomized(e){return!!(e&&e.dataset.sendNameCustomized===
"1")}l(isRowAttachmentNameCustomized,"isRowAttachmentNameCustomized");function setRowAttachmentNameCustomized(e,t){
e&&(e.dataset.sendNameCustomized=t?"1":"")}l(setRowAttachmentNameCustomized,"setRowAttachmentNameCus\
tomized");function getRowDefaultAttachmentName(e){if(!e)return"file";const t=e.getAttribute("data-fi\
lename");if(t)return defaultAttachmentDisplayName(t)||"file";const n=normalizeAttachmentDisplayName(
e.dataset.defaultDisplayName);return n||normalizeAttachmentDisplayName(e.dataset.displayName)||"file"}
l(getRowDefaultAttachmentName,"getRowDefaultAttachmentName");function promptRowAttachmentName(e){if(!e)
return;const t=getRowAttachmentName(e)||getRowDefaultAttachmentName(e)||"file",n=prompt("\u9001\u4FE1\u6642\u306E\u30D5\u30A1\u30A4\u30EB\u540D\u3092\u5165\
\u529B\u3057\u3066\u304F\u3060\u3055\u3044\uFF08\u7A7A\u6B04\u3067\u30C7\u30D5\u30A9\u30EB\u30C8\u306B\u623B\u3059\uFF09",
t);if(n===null)return;const i=normalizeAttachmentDisplayName(n);if(!i){const a=getRowDefaultAttachmentName(
e);setRowAttachmentName(e,a),setRowAttachmentNameCustomized(e,!1),showToast("\u9001\u4FE1\u540D\u3092\u30C7\u30D5\u30A9\u30EB\u30C8\u306B\u623B\u3057\u307E\u3057\u305F",
"success");return}setRowAttachmentName(e,i),setRowAttachmentNameCustomized(e,!0),showToast("\u9001\u4FE1\u540D\u3092\u66F4\u65B0\u3057\u307E\
\u3057\u305F","success")}l(promptRowAttachmentName,"promptRowAttachmentName");function getRowAttachmentName(e){
if(!e)return"";const t=e.getAttribute("data-filename"),n=getAttachmentNameForPath(t);if(n)return n;const i=normalizeAttachmentDisplayName(
e.dataset.displayName);if(i)return i;const a=e.querySelector(".truncate"),o=normalizeAttachmentDisplayName(
a?a.textContent:"");return o||getAttachmentNameForPath(t)}l(getRowAttachmentName,"getRowAttachmentNa\
me");function setAttachmentSourceForPath(e,t){const n=normalizeAttachmentPath(e);if(!n)return;const i=normalizeAttachmentSource(
t);i!=="unknown"&&attachmentSourceByPath.set(n,i)}l(setAttachmentSourceForPath,"setAttachmentSourceF\
orPath");function getAttachmentSourceForPath(e){const t=normalizeAttachmentPath(e);return t?normalizeAttachmentSource(
attachmentSourceByPath.get(t)):"unknown"}l(getAttachmentSourceForPath,"getAttachmentSourceForPath");
function setRowAttachmentSource(e,t){if(!e)return;const n=normalizeAttachmentSource(t);e.dataset.fileSource=
n;const i=e.getAttribute("data-filename");i&&setAttachmentSourceForPath(i,n)}l(setRowAttachmentSource,
"setRowAttachmentSource");function getRowAttachmentSource(e){if(!e)return"unknown";const t=normalizeAttachmentSource(
e.dataset.fileSource);if(t!=="unknown")return t;const n=e.getAttribute("data-filename");return getAttachmentSourceForPath(
n)}l(getRowAttachmentSource,"getRowAttachmentSource");function getRowOriginalAttachmentSource(e){if(!e)
return"unknown";const t=normalizeAttachmentSource(e.dataset.originalSource);if(t!=="unknown")return t;
const n=e.getAttribute("data-original-filename");return getAttachmentSourceForPath(n)}l(getRowOriginalAttachmentSource,
"getRowOriginalAttachmentSource");function prepareMarkerBaseCanvas(e,t,n){const i=document.createElement(
"canvas");i.width=t,i.height=n;const a=i.getContext("2d");a?(a.drawImage(e,0,0,t,n),markerState.baseImageData=
a.getImageData(0,0,t,n),markerState.baseCanvas=i):(markerState.baseImageData=null,markerState.baseCanvas=
null)}l(prepareMarkerBaseCanvas,"prepareMarkerBaseCanvas");function renderCropOverlay(){const e=get(
"marker-crop-canvas");if(!e)return;const t=e.getContext("2d");if(!t)return;t.clearRect(0,0,e.width,e.
height);const n=l((r,c,d=null,u=!1)=>{if(!r)return;const m=Math.max(0,r.x),b=Math.max(0,r.y),g=Math.
max(1,r.w),y=Math.max(1,r.h);d&&(t.fillStyle=d,t.fillRect(m,b,g,y)),t.save(),u&&t.setLineDash([6,4]),
t.strokeStyle=c,t.lineWidth=2,t.strokeRect(m+.5,b+.5,Math.max(1,g-1),Math.max(1,y-1)),t.restore()},"\
drawRect"),i=markerState.cropRect,a=i&&i.x===0&&i.y===0&&Math.abs(i.w-e.width)<1&&Math.abs(i.h-e.height)<
1;if(i&&(markerState.mode==="crop"||!a)){t.fillStyle="rgba(0,0,0,0.35)",t.fillRect(0,0,e.width,e.height);
const r=Math.max(0,i.x),c=Math.max(0,i.y),d=Math.max(1,i.w),u=Math.max(1,i.h);t.clearRect(r,c,d,u),markerState.
mode==="crop"?n(i,"rgba(250,204,21,0.9)"):n(i,"rgba(250,204,21,0.4)")}if(markerState.mode==="crop"||
markerState.mode!=="mosaic")return;(Array.isArray(markerState.mosaicRects)?markerState.mosaicRects:[]).
forEach(r=>n(r,"rgba(250,204,21,0.9)","rgba(250,204,21,0.10)")),markerState.mosaicPreviewRect&&n(markerState.
mosaicPreviewRect,"rgba(56,189,248,0.95)","rgba(56,189,248,0.14)",!0)}l(renderCropOverlay,"renderCro\
pOverlay");function collectImageUrlsForSend(){return collectAttachmentItemsForSend().map(e=>e.path)}
l(collectImageUrlsForSend,"collectImageUrlsForSend");function collectAttachmentItemsForSend(){const e=[],
t=new Map,n=l((a,o,r)=>{const c=normalizeAttachmentPath(a);if(!c)return;const d=normalizeAttachmentSource(
o),u=normalizeAttachmentDisplayName(r)||getAttachmentNameForPath(c),m=t.get(c);if(m===void 0){const y=e.
length;t.set(c,y),e.push({path:c,source:d,name:u});return}const b=e[m];if(!b)return;const g=normalizeAttachmentSource(
b.source);(g==="unknown"&&d!=="unknown"||g==="library"&&d==="upload")&&(b.source=d),!normalizeAttachmentDisplayName(
b.name)&&u&&(b.name=u)},"pushItem"),i=get("upload-list");return i&&i.querySelectorAll("[data-filenam\
e]").forEach(a=>{const o=a.getAttribute("data-filename");n(o,getRowAttachmentSource(a),getRowAttachmentName(
a));const r=a.getAttribute("data-original-filename");a.dataset.attachOriginal==="1"&&n(r,getRowOriginalAttachmentSource(
a),getAttachmentNameForPath(r))}),currentImageUrls&&currentImageUrls.length&&currentImageUrls.forEach(
a=>{n(a,getAttachmentSourceForPath(a),getAttachmentNameForPath(a))}),e}l(collectAttachmentItemsForSend,
"collectAttachmentItemsForSend");function purgeUnsupportedAttachments(e=!0){const t=getModelMediaSupport(
get("model-select").value);let n=0,i=0;if(Array.isArray(currentImageUrls)&&currentImageUrls.length){
const o=[];currentImageUrls.forEach(r=>{const c=normalizeAttachmentPath(r);if(!c)return;const d=isAudioPath(
c),u=isVideoPath(c);if(d&&!t.audio||u&&!t.video){d&&(n+=1),u&&(i+=1);return}o.push(c)}),o.length!==currentImageUrls.
length&&(currentImageUrls=o)}const a=get("upload-list");if(a&&(a.querySelectorAll("[data-filename]").
forEach(o=>{const r=o.getAttribute("data-filename");r&&!currentImageUrls.includes(r)&&(isAudioPath(r)||
isVideoPath(r))&&(setRowMarkerState(o,!1),o.remove())}),a.children.length===0&&(a.innerHTML='<div cl\
ass="text-xs text-gray-500">\u307E\u3060\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u304C\u3042\u308A\u307E\u305B\u3093\u3002</div>')),
updateFilePreview(),e&&(n||i)){const o=[];n&&o.push(`${n}\u4EF6\u306E\u97F3\u58F0`),i&&o.push(`${i}\u4EF6\
\u306E\u52D5\u753B`),showToast(`\u3053\u306E\u30E2\u30C7\u30EB\u306F${o.join("\u30FB")}\u5165\u529B\u306B\u975E\u5BFE\u5FDC\u306E\u305F\u3081\u524A\u9664\u3057\u307E\
\u3057\u305F`,"error",!0)}}l(purgeUnsupportedAttachments,"purgeUnsupportedAttachments");function getRowImageSource(e){
if(!e)return"";const t=e.getAttribute("data-local-url");if(t)return t;const n=e.getAttribute("data-f\
ilename");return n?buildFileUrl(n):""}l(getRowImageSource,"getRowImageSource");function buildFileUrl(e){
const t=normalizeAttachmentPath(e);return t?FILE_BASE_URL+t:""}l(buildFileUrl,"buildFileUrl");function buildAttachmentPreviewUrl(e){
const t=normalizeAttachmentPath(e);return t?isImagePath(t)?FILE_THUMB_BASE_URL+t:FILE_BASE_URL+t:""}
l(buildAttachmentPreviewUrl,"buildAttachmentPreviewUrl"),window.closeMarkerModal=(e=!1)=>{hideModal(
"marker-modal"),!e&&location.pathname==="/edit-image"&&history.back()};function openMarkerModalForRow(e,t=!1){
const n=getRowImageSource(e);if(!n){showToast("\u753B\u50CF\u304C\u8AAD\u307F\u8FBC\u3081\u307E\u305B\u3093\u3067\u3057\u305F",
"error",!0);return}markerState.row=e,markerState.maskMode=t;const i=e?e.querySelector(".truncate"):null;
markerState.filename=i?i.textContent.trim():"image.png",markerState.hasStroke=!1,markerState.history=
[],markerState.naturalWidth=0,markerState.naturalHeight=0,markerState.cropRect=null,markerState.mosaicRects=
[],markerState.mosaicPreviewRect=null,markerState.baseCanvas=null,markerState.baseImageData=null,setMarkerMode(
"draw");const a=get("marker-attach-original");a&&(a.checked=e.dataset.attachOriginal==="1");const o=get(
"marker-image"),r=get("marker-canvas"),c=get("marker-crop-canvas");if(r){const d=r.getContext("2d");
d&&d.clearRect(0,0,r.width,r.height)}if(c){const d=c.getContext("2d");d&&d.clearRect(0,0,c.width,c.height)}
resetMarkerTransform(),showModal("marker-modal"),location.pathname!=="/edit-image"&&history.pushState(
{modal:"marker"},"","/edit-image"),o&&(o.onload=()=>{if(!get("marker-stage")||!r)return;const u=Math.
max(1,Math.floor(o.clientWidth)),m=Math.max(1,Math.floor(o.clientHeight));r.width=u,r.height=m,r.style.
width=`${u}px`,r.style.height=`${m}px`,r.style.left="0px",r.style.top="0px",c&&(c.width=u,c.height=m,
c.style.width=`${u}px`,c.style.height=`${m}px`,c.style.left="0px",c.style.top="0px"),markerState.naturalWidth=
o.naturalWidth||u,markerState.naturalHeight=o.naturalHeight||m;const b=r.getContext("2d");b&&b.clearRect(
0,0,r.width,r.height),prepareMarkerBaseCanvas(o,u,m),saveMarkerHistory(),markerState.mode==="crop"&&
!markerState.cropRect&&resetCropRectToFull(),renderCropOverlay(),resetMarkerTransform()},o.src=n)}l(
openMarkerModalForRow,"openMarkerModalForRow");let uploadProgressState={total:0,completed:0,active:0,
perFilePct:{}};const uploadCancelTokens=new Set;let uploadGeneration=0;function isUploadCancelled(e){
return!!(e&&(e.generation!==void 0&&e.generation!==uploadGeneration||e.uploadId&&uploadCancelTokens.
has(e.uploadId)||e.row&&!e.row.isConnected))}l(isUploadCancelled,"isUploadCancelled");function updateGlobalUploadProgress(e,t){
uploadProgressState.perFilePct.hasOwnProperty(e)&&(uploadProgressState.perFilePct[e]=t,updateFilePreview())}
l(updateGlobalUploadProgress,"updateGlobalUploadProgress");function resetUploadState(){uploadGeneration++,
browserFastLocalFiles.forEach(r=>{const c=r&&r.rowObj?r.rowObj.row:null,d=c?c.getAttribute("data-loc\
al-url"):null;d&&URL.revokeObjectURL(d)}),browserFastLocalFiles.clear(),waifu2xLocalFiles.forEach(r=>{
const c=r&&r.rowObj?r.rowObj.row:null,d=c?c.getAttribute("data-local-url"):null;d&&URL.revokeObjectURL(
d)}),waifu2xLocalFiles.clear(),currentImageUrls=[],currentMaskImage=null,uploadProgressState={total:0,
completed:0,active:0,perFilePct:{}},uploadCancelTokens.clear(),markerAppliedUploads.clear();const e=get(
"file-preview");e&&e.classList.add("hidden");const t=get("file-preview-thumbs");t&&(t.innerHTML="",t.
classList.add("hidden"));const n=get("upload-list");n&&(n.innerHTML='<div class="text-xs text-gray-5\
00">\u307E\u3060\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u304C\u3042\u308A\u307E\u305B\u3093\u3002</div>'),
updateFilePreview(),updateMaskPreview();const i=get("file-input");i&&(i.value="");const a=get("photo\
-input");a&&(a.value="");const o=get("mask-input");o&&(o.value="")}l(resetUploadState,"resetUploadSt\
ate");async function uploadMaskFile(e){if(!e)return!1;const t=new FormData;t.append("file",e);try{const n=await fetch(
CHAT_CONFIG.urls.upload,{method:"POST",body:t}),i=await n.json();if(n.ok&&i.filename)return currentMaskImage=
i.filename,updateMaskPreview(),!0;showToast(i.error||"Mask upload failed","error",!0)}catch{showToast(
"Mask upload failed","error",!0)}return!1}l(uploadMaskFile,"uploadMaskFile");function setCameraCaptureStatus(e,t=!1){
const n=get("camera-status");n&&(n.textContent=e||"",n.classList.toggle("text-red-300",!!t),n.classList.
toggle("text-gray-400",!t))}l(setCameraCaptureStatus,"setCameraCaptureStatus");function updateCameraCapturePendingUi(){
const e=cameraCapturePendingFiles.length,t=get("camera-attach-btn");t&&(t.disabled=e===0||cameraCaptureBusy,
t.textContent=e?`\u6DFB\u4ED8 (${e})`:"\u6DFB\u4ED8 (0)");const n=get("camera-clear-btn");n&&(n.disabled=
e===0||cameraCaptureBusy);const i=get("camera-capture-preview-list");i&&(i.innerHTML="",cameraCapturePendingPreviewUrls.
forEach((a,o)=>{const r=document.createElement("div");r.className="relative rounded overflow-hidden \
border border-gray-700 bg-black aspect-square",r.innerHTML=`
                        <img src="${a}" alt="capture ${o+1}" class="w-full h-full object-cover block\
">
                        <div class="absolute bottom-0 right-0 text-[10px] px-1 py-0.5 bg-black/70 te\
xt-white">${o+1}</div>
                    `,i.appendChild(r)}),i.classList.toggle("hidden",e===0))}l(updateCameraCapturePendingUi,
"updateCameraCapturePendingUi");function resetCameraCapturePending(e={}){for(;cameraCapturePendingPreviewUrls.
length;){const t=cameraCapturePendingPreviewUrls.pop();try{URL.revokeObjectURL(t)}catch{}}cameraCapturePendingFiles.
length=0,updateCameraCapturePendingUi(),e.keepStatus||setCameraCaptureStatus(cameraCaptureStream?"\u64AE\u5F71\
\u3057\u3066\u8FFD\u52A0\u3067\u304D\u307E\u3059\u3002\u6700\u5F8C\u306B\u300C\u6DFB\u4ED8\u300D\u3092\u62BC\u3057\u3066\u304F\u3060\u3055\u3044\u3002":
"\u30AB\u30E1\u30E9\u3092\u8D77\u52D5\u4E2D...")}l(resetCameraCapturePending,"resetCameraCapturePend\
ing");function stopCameraCaptureStream(){const e=get("camera-video");if(e&&e.srcObject){try{e.pause()}catch{}
e.srcObject=null}if(cameraCaptureStream)try{cameraCaptureStream.getTracks().forEach(i=>{try{i.stop()}catch{}})}catch{}
cameraCaptureStream=null,cameraCaptureBusy=!1;const t=get("camera-capture-btn");t&&(t.disabled=!0);const n=get(
"camera-switch-btn");n&&(n.disabled=!0)}l(stopCameraCaptureStream,"stopCameraCaptureStream");async function startCameraCaptureStream(e="\
environment"){const t=get("camera-video");if(!t)throw new Error("camera video element not found");if(!navigator.
mediaDevices||!navigator.mediaDevices.getUserMedia)throw new Error("\u3053\u306E\u30D6\u30E9\u30A6\u30B6\u306F\u30AB\u30E1\u30E9API\u306B\u5BFE\u5FDC\u3057\u3066\u3044\u307E\u305B\u3093");
stopCameraCaptureStream(),setCameraCaptureStatus("\u30AB\u30E1\u30E9\u3092\u8D77\u52D5\u4E2D...");const n=get(
"camera-switch-btn");n&&(n.disabled=!0);const i=[{video:{facingMode:{ideal:e},width:{ideal:1920},height:{
ideal:1080}},audio:!1},{video:{facingMode:e},audio:!1},{video:!0,audio:!1}];let a=null;for(const o of i)
try{const r=await navigator.mediaDevices.getUserMedia(o);cameraCaptureStream=r,t.srcObject=r;try{await t.
play()}catch{}const c=r.getVideoTracks&&r.getVideoTracks()[0],d=c&&c.getSettings?c.getSettings():{},
u=String(d.facingMode||"").toLowerCase();u==="user"||u==="environment"?cameraCaptureFacingMode=u:cameraCaptureFacingMode=
e;const m=get("camera-capture-btn");return m&&(m.disabled=!1),n&&(n.disabled=!1),setCameraCaptureStatus(
cameraCapturePendingFiles.length>0?`${cameraCapturePendingFiles.length}\u679A\u64AE\u5F71\u6E08\u307F\u3002\u7D9A\u3051\u3066\u64AE\u5F71\u3059\u308B\u304B\u300C\u6DFB\u4ED8\u300D\u3092\u62BC\u3057\u3066\u304F\u3060\u3055\u3044\u3002`:
"\u64AE\u5F71\u3057\u3066\u8FFD\u52A0\u3067\u304D\u307E\u3059\u3002\u6700\u5F8C\u306B\u300C\u6DFB\u4ED8\u300D\u3092\u62BC\u3057\u3066\u304F\u3060\u3055\u3044\u3002"),
updateCameraCapturePendingUi(),r}catch(r){a=r}throw a||new Error("\u30AB\u30E1\u30E9\u3092\u8D77\u52D5\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F")}
l(startCameraCaptureStream,"startCameraCaptureStream");async function openCameraCaptureModal(){if(!window.
isSecureContext&&location.hostname!=="localhost"&&location.hostname!=="127.0.0.1"){showToast("\u30AB\u30E1\u30E9\u8D77\u52D5\u306F\
 HTTPS / localhost \u74B0\u5883\u3067\u5229\u7528\u3067\u304D\u307E\u3059\u3002\u5199\u771F\u9078\u629E\u306B\u5207\u308A\u66FF\u3048\u307E\u3059\u3002",
"warning",!0);const e=get("photo-input");e&&e.click();return}resetCameraCapturePending({keepStatus:!0}),
updateCameraCapturePendingUi(),showModal("camera-capture-modal"),location.pathname!=="/camera"&&history.
pushState({modal:"camera"},"","/camera");try{await startCameraCaptureStream(cameraCaptureFacingMode||
"environment")}catch(e){const t=e&&e.message?e.message:"\u30AB\u30E1\u30E9\u3092\u8D77\u52D5\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F";
setCameraCaptureStatus(t,!0),showToast(t,"error",!0);const n=get("camera-capture-btn");n&&(n.disabled=
!0);const i=get("camera-attach-btn");i&&(i.disabled=!0)}}l(openCameraCaptureModal,"openCameraCapture\
Modal");function closeCameraCaptureModal(e={}){const t=e.skipHistory||!1;hideModal("camera-capture-m\
odal",e),!t&&location.pathname==="/camera"&&history.back()}l(closeCameraCaptureModal,"closeCameraCap\
tureModal");async function toggleCameraCaptureFacing(){if(cameraCaptureBusy)return;const e=get("came\
ra-switch-btn");e&&(e.disabled=!0);const t=String(cameraCaptureFacingMode||"").toLowerCase()==="user"?
"environment":"user";cameraCaptureFacingMode=t;try{await startCameraCaptureStream(t)}catch(n){const i=n&&
n.message?n.message:"\u30AB\u30E1\u30E9\u5207\u66FF\u306B\u5931\u6557\u3057\u307E\u3057\u305F";setCameraCaptureStatus(
i,!0),showToast(i,"error",!0)}finally{e&&get("camera-capture-modal")&&!get("camera-capture-modal").classList.
contains("hidden")&&(e.disabled=!1)}}l(toggleCameraCaptureFacing,"toggleCameraCaptureFacing");function buildCameraCaptureFilename(){
const e=new Date,t=l(a=>String(a).padStart(2,"0"),"pad"),n=String(e.getMilliseconds()).padStart(3,"0");
cameraCaptureSequence=(cameraCaptureSequence+1)%1e3;const i=String(cameraCaptureSequence).padStart(3,
"0");return`camera_${e.getFullYear()}${t(e.getMonth()+1)}${t(e.getDate())}_${t(e.getHours())}${t(e.getMinutes())}${t(
e.getSeconds())}_${n}_${i}.jpg`}l(buildCameraCaptureFilename,"buildCameraCaptureFilename");async function captureCameraShot(){
if(cameraCaptureBusy)return;const e=get("camera-video"),t=get("camera-canvas"),n=get("camera-capture\
-modal");if(!e||!t||!n)return;if(!e.videoWidth||!e.videoHeight){showToast("\u30AB\u30E1\u30E9\u6620\u50CF\u306E\u6E96\u5099\u4E2D\u3067\u3059\u3002\u5C11\u3057\u5F85\u3063\u3066\u304B\u3089\u518D\u5EA6\u304A\u8A66\u3057\u304F\
\u3060\u3055\u3044\u3002","warning",!0);return}cameraCaptureBusy=!0;const i=get("camera-capture-btn");
i&&(i.disabled=!0);const a=get("camera-attach-btn");a&&(a.disabled=!0),setCameraCaptureStatus("\u64AE\u5F71\u4E2D..\
.");try{t.width=e.videoWidth,t.height=e.videoHeight;const o=t.getContext("2d");if(!o)throw new Error(
"\u64AE\u5F71\u51E6\u7406\u306B\u5931\u6557\u3057\u307E\u3057\u305F");o.drawImage(e,0,0,t.width,t.height);
const r=await new Promise((d,u)=>{t.toBlob(m=>{m?d(m):u(new Error("\u753B\u50CF\u306E\u751F\u6210\u306B\u5931\u6557\u3057\u307E\u3057\u305F"))},
"image/jpeg",.92)}),c=new File([r],buildCameraCaptureFilename(),{type:"image/jpeg",lastModified:Date.
now()});cameraCapturePendingFiles.push(c),cameraCapturePendingPreviewUrls.push(URL.createObjectURL(r)),
updateCameraCapturePendingUi(),setCameraCaptureStatus(`${cameraCapturePendingFiles.length}\u679A\u64AE\u5F71\u6E08\u307F\u3002\u7D9A\u3051\u3066\u64AE\
\u5F71\u3059\u308B\u304B\u300C\u6DFB\u4ED8\u300D\u3092\u62BC\u3057\u3066\u304F\u3060\u3055\u3044\u3002`)}catch(o){
const r=o&&o.message?o.message:"\u64AE\u5F71\u306B\u5931\u6557\u3057\u307E\u3057\u305F";setCameraCaptureStatus(
r,!0),showToast(r,"error",!0)}finally{cameraCaptureBusy=!1,i&&n&&!n.classList.contains("hidden")&&(i.
disabled=!1),updateCameraCapturePendingUi()}}l(captureCameraShot,"captureCameraShot");async function attachCameraCapturedFiles(){
if(cameraCaptureBusy)return;if(!cameraCapturePendingFiles.length){showToast("\u5148\u306B\u64AE\u5F71\u3057\u3066\u304F\u3060\u3055\u3044",
"warning",!0);return}const e=get("camera-capture-modal");cameraCaptureBusy=!0;const t=get("camera-ca\
pture-btn"),n=get("camera-switch-btn"),i=get("camera-attach-btn"),a=get("camera-clear-btn");t&&(t.disabled=
!0),n&&(n.disabled=!0),i&&(i.disabled=!0),a&&(a.disabled=!0);const o=Array.from(cameraCapturePendingFiles).
reverse();closeCameraCaptureModal({skipReset:!0}),cameraCaptureBusy=!0,setCameraCaptureStatus(`${o.length}\
\u679A\u3092\u6DFB\u4ED8\u4E2D...`);try{if(get("camera-split-enabled").checked)await openImageSplit(
o);else{const c=(await handleFiles(o,{openModal:!1,cameraCapture:!0})).filter(Boolean).length;c>0&&showToast(
`${c}\u679A\u306E\u753B\u50CF\u3092\u6DFB\u4ED8\u3057\u307E\u3057\u305F`,"success"),c<o.length&&(showToast(
"\u6DFB\u4ED8\u3067\u304D\u306A\u304B\u3063\u305F\u753B\u50CF\u306F\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u753B\u9762\u304B\u3089\u518D\u8A66\u884C\u3067\u304D\u307E\u3059\u3002",
"warning",!0),openUploadModal())}}catch(r){const c=r&&r.message?r.message:"\u64AE\u5F71\u753B\u50CF\u306E\u6DFB\u4ED8\u306B\u5931\u6557\u3057\u307E\u3057\u305F";
showToast(c,"error",!0)}finally{cameraCaptureBusy=!1,resetCameraCapturePending({keepStatus:!0}),e&&!e.
classList.contains("hidden")&&(t&&(t.disabled=!1),n&&(n.disabled=!1),updateCameraCapturePendingUi())}}
l(attachCameraCapturedFiles,"attachCameraCapturedFiles");function openUploadModal(){typeof window.hideDropOverlay==
"function"&&window.hideDropOverlay(),syncUploadRowsFromCurrent(),showModal("upload-modal"),location.
pathname!=="/upload"&&history.pushState({modal:"upload"},"","/upload");const e=get("vision-model-inf\
o");if(e){const n=(get("model-select")?get("model-select").value:"").toLowerCase(),i=n==="deepseek-v\
4.1-flash"||n==="deepseek-v4-flash-vision-exp",a=["glm-5.3-flash","glm-5.3-flashx","glm-4.6v","glm-4\
.6v-flashx","glm-4.6v-flash","glm-4.5v"].includes(n),o=n.includes("deepseek")&&!i||n.startsWith("glm\
-")&&!a;e.classList.toggle("hidden",!o)}_syncVisionModelDisplay()}l(openUploadModal,"openUploadModal");
function _syncVisionModelDisplay(){const e=get("vision-model-display");if(!e)return;const t=currentVisionModel;
if(t){let n=t;MODELS.forEach(i=>(i.items||[]).forEach(a=>{a.id===t&&(n=a.name)})),e.textContent=n}else
e.textContent="\u8A2D\u5B9A\u304B\u3089\u9078\u629E"}l(_syncVisionModelDisplay,"_syncVisionModelDisp\
lay");function _openVisionModelSelector(){window._visionPickerActive=!0,openModelModal(),setTimeout(
()=>{const e=get("model-search");e&&(e.value=""),renderModelList("")},50)}l(_openVisionModelSelector,
"_openVisionModelSelector");function closeUploadModal(e=!1){typeof window.hideDropOverlay=="function"&&
window.hideDropOverlay(),hideModal("upload-modal"),!e&&location.pathname==="/upload"&&history.back()}
l(closeUploadModal,"closeUploadModal");function updateUploadMainBadges(){const e=get("upload-list");
if(!e)return;const t=typeof isImageGenerationModel=="function"&&isImageGenerationModel(),n=Array.from(
e.querySelectorAll(".upload-row"));let i=!1;n.forEach(a=>{const o=a.querySelector(".upload-main-tag"),
r=a.querySelector(".upload-set-main"),c=a.querySelector("img.upload-preview")!==null;if(!t||!c){o&&o.
classList.add("hidden"),r&&r.classList.add("hidden");return}i?(o&&o.classList.add("hidden"),r&&r.classList.
remove("hidden")):(i=!0,o&&o.classList.remove("hidden"),r&&r.classList.add("hidden"))})}l(updateUploadMainBadges,
"updateUploadMainBadges");function setUploadRowAsMain(e){const t=get("upload-list");if(!t||!e||e.parentElement!==
t)return;t.firstElementChild!==e&&t.insertBefore(e,t.firstElementChild);const n=e.getAttribute("data\
-filename");if(n&&Array.isArray(currentImageUrls)){const i=currentImageUrls.indexOf(n);i>0&&(currentImageUrls.
splice(i,1),currentImageUrls.unshift(n))}updateUploadMainBadges(),updateFilePreview()}l(setUploadRowAsMain,
"setUploadRowAsMain");function syncUploadRowsFromCurrent(){const e=get("upload-list");if(!e)return;const t=new Set;
e.querySelectorAll("[data-filename]").forEach(n=>{const i=n.getAttribute("data-filename");i&&t.add(i)}),
currentImageUrls.forEach(n=>{t.has(n)||addStoredUploadRow(n,{source:getAttachmentSourceForPath(n),displayName:getAttachmentNameForPath(
n)})}),e.children.length===0&&(e.innerHTML='<div class="text-xs text-gray-500">\u307E\u3060\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u304C\u3042\u308A\u307E\u305B\u3093\u3002</div>'),
updateUploadMainBadges()}l(syncUploadRowsFromCurrent,"syncUploadRowsFromCurrent");function decrementUploadTotal(e){
uploadProgressState.total>0&&uploadProgressState.total--,uploadProgressState.perFilePct.hasOwnProperty(
e)&&(delete uploadProgressState.perFilePct[e],uploadProgressState.active>0&&uploadProgressState.active--),
uploadProgressState.active<=0&&(uploadProgressState.total=0,uploadProgressState.completed=0,uploadProgressState.
active=0,uploadProgressState.perFilePct={}),updateFilePreview()}l(decrementUploadTotal,"decrementUpl\
oadTotal");function addStoredUploadRow(e,t={}){if(!e||(e=normalizeAttachmentPath(e),!e))return null;
const n=normalizeAttachmentSource(t.source),i=get("upload-list");if(!i)return null;i.children.length===
1&&i.children[0].classList.contains("text-gray-500")&&(i.innerHTML="");const a=e.split("/").pop()||e,
o=normalizeAttachmentDisplayName(t.displayName)||getAttachmentNameForPath(e)||a,r=(a.split(".").pop()||
"").toLowerCase(),c=["png","jpg","jpeg","webp","gif"].includes(r),d=buildFileUrl(e),u=c?buildAttachmentPreviewUrl(
e):d,m=`lib_${Date.now()}_${Math.random().toString(36).slice(2,8)}`,b=document.createElement("div");
b.className="upload-row ui-enter bg-gray-900/60 rounded p-2",b.dataset.uploadId=m,b.setAttribute("da\
ta-filename",e),b.dataset.fileSource=n,b.dataset.displayName=o,b.dataset.defaultDisplayName=o,b.dataset.
sendNameCustomized="";const g=escapeHtml(o),y=c&&!browserFastModeEnabled?'<button class="upload-mark\
er text-[10px] border rounded px-2 py-1">\u753B\u50CF\u7DE8\u96C6</button>':"",x=c&&isDenoisableStaticImageUrl(
d,o)?'<button class="upload-denoise text-[10px] border rounded px-2 py-1" title="\u7AEF\u672B\u5185\u3067\u30CE\u30A4\u30BA\u9664\u53BB">\u30CE\u30A4\u30BA\u9664\u53BB</b\
utton>':"",k=c?`<img src="${u}" loading="lazy" decoding="async" class="upload-preview w-12 h-12 obje\
ct-cover rounded border border-gray-700 cursor-pointer" alt="${g}">`:'<div class="upload-preview w-1\
2 h-12 bg-gray-800 rounded border border-gray-700 flex items-center justify-center text-gray-400 tex\
t-sm cursor-pointer">FILE</div>';b.innerHTML=`
                <div class="flex items-center gap-3">
                    ${k}
                    <div class="flex-1 min-w-0">
                        <div class="truncate text-xs text-gray-200">${g}</div>
                        <div class="flex items-center gap-2">
                            <div class="upload-status text-[10px] text-gray-400">ready</div>
                            <span class="upload-main-tag hidden text-[10px] font-medium px-1.5 py-0.\
5 rounded bg-blue-600/30 text-blue-300 border border-blue-500/40">\u30E1\u30A4\u30F3</span>
                            <span class="upload-marker-tag hidden">\u7DE8\u96C6\u6E08\u307F</span>
                        </div>
                    </div>
                    <div class="flex items-center gap-1 flex-wrap justify-end">
                        <button class="upload-set-main hidden text-[10px] text-blue-300 hover:text-w\
hite border border-blue-500/40 rounded px-2 py-1">\u30E1\u30A4\u30F3\u306B\u5909\u66F4</button>
                        ${x}
                        ${y}
                        <button class="upload-send-name text-[10px] text-gray-300 hover:text-white b\
order border-gray-700 rounded px-2 py-1">\u9001\u4FE1\u540D</button>
                        <button class="upload-remove text-[10px] text-gray-400 hover:text-red-400 bo\
rder border-gray-700 rounded px-2 py-1">\u524A\u9664</button>
                    </div>
                </div>
                <div class="upload-progress h-2 rounded mt-2 overflow-hidden">
                    <div style="width:100%"></div>
                </div>
            `;const _=b.querySelector(".upload-preview");_&&(_.onclick=()=>openFileViewer(d,getRowAttachmentName(
b)||o));const C=b.querySelector(".upload-set-main");C&&(C.onclick=()=>setUploadRowAsMain(b));const M=b.
querySelector(".upload-send-name");M&&(M.onclick=()=>promptRowAttachmentName(b));const O=b.querySelector(
".upload-remove");O&&(O.onclick=()=>{uploadCancelTokens.add(m),browserFastLocalFiles.delete(m),waifu2xLocalFiles.
delete(m),decrementUploadTotal(m);const I=b.getAttribute("data-filename");I&&(currentImageUrls=currentImageUrls.
filter(j=>j!==I)),setRowMarkerState(b,!1),b.remove(),updateUploadMainBadges(),updateFilePreview(),i.
children.length===0&&(i.innerHTML='<div class="text-xs text-gray-500">\u307E\u3060\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u304C\u3042\u308A\u307E\u305B\u3093\u3002</div>')});
const R=b.querySelector(".upload-marker");R&&(R.onclick=()=>openMarkerModalForRow(b));const U=b.querySelector(
".upload-denoise");return U&&(U.onclick=()=>openAnimeDenoiseForRow(b)),setAttachmentSourceForPath(e,
n),setAttachmentNameForPath(e,o),i.appendChild(b),updateUploadMainBadges(),{row:b,bar:b.querySelector(
".upload-progress > div"),status:b.querySelector(".upload-status"),uploadId:m}}l(addStoredUploadRow,
"addStoredUploadRow");function addUploadRow(e){const t=get("upload-list");if(!t)return null;t.children.
length===1&&t.children[0].classList.contains("text-gray-500")&&(t.innerHTML="");const n=`up_${Date.now()}\
_${Math.random().toString(36).slice(2,8)}`,i=document.createElement("div");i.className="upload-row u\
i-enter bg-gray-900/60 rounded p-2",i.dataset.uploadId=n,i.dataset.fileSource="upload";const a=normalizeAttachmentDisplayName(
e.name||"file")||"file";i.dataset.displayName=a,i.dataset.defaultDisplayName=a,i.dataset.sendNameCustomized=
"";const o=escapeHtml(a),r=e&&e.type&&e.type.startsWith("image/");let c='<div class="upload-preview \
w-12 h-12 bg-gray-800 rounded border border-gray-700 flex items-center justify-center text-gray-400 \
text-sm">FILE</div>';const d=r&&!browserFastModeEnabled?'<button class="upload-marker text-[10px] bo\
rder rounded px-2 py-1">\u753B\u50CF\u7DE8\u96C6</button>':"",u=r&&isDenoisableStaticImageUrl("",a)?
'<button class="upload-denoise text-[10px] border rounded px-2 py-1" title="\u7AEF\u672B\u5185\u3067\u30CE\u30A4\u30BA\u9664\u53BB">\u30CE\u30A4\u30BA\u9664\u53BB</button\
>':"";let m="";r?(m=URL.createObjectURL(e),c=`<img src="${m}" class="upload-preview w-12 h-12 object\
-cover rounded border border-gray-700 cursor-pointer" alt="${o}">`):(m=URL.createObjectURL(e),c='<di\
v class="upload-preview w-12 h-12 bg-gray-800 rounded border border-gray-700 flex items-center justi\
fy-center text-gray-400 text-sm cursor-pointer">FILE</div>'),i.innerHTML=`
                <div class="flex items-center gap-3">
                    ${c}
                    <div class="flex-1 min-w-0">
                        <div class="truncate text-xs text-gray-200">${o}</div>
                        <div class="flex items-center gap-2">
                            <div class="upload-status text-[10px] text-gray-400">\u5F85\u6A5F\u4E2D</div>
                            <span class="upload-main-tag hidden text-[10px] font-medium px-1.5 py-0.\
5 rounded bg-blue-600/30 text-blue-300 border border-blue-500/40">\u30E1\u30A4\u30F3</span>
                            <span class="upload-marker-tag hidden">\u7DE8\u96C6\u6E08\u307F</span>
                        </div>
                    </div>
                    <div class="flex items-center gap-1 flex-wrap justify-end">
                        <button class="upload-set-main hidden text-[10px] text-blue-300 hover:text-w\
hite border border-blue-500/40 rounded px-2 py-1">\u30E1\u30A4\u30F3\u306B\u5909\u66F4</button>
                        ${u}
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
            `,m&&i.setAttribute("data-local-url",m);const b=i.querySelector(".upload-preview");b&&(b.
onclick=()=>{const _=i.getAttribute("data-filename"),C=_?buildFileUrl(_):i.getAttribute("data-local-\
url"),M=normalizeAttachmentDisplayName(i.dataset.displayName)||e.name||_||"";openFileViewer(C,M)});const g=i.
querySelector(".upload-remove");g&&(g.onclick=()=>{uploadCancelTokens.add(n),browserFastLocalFiles.delete(
n),waifu2xLocalFiles.delete(n),decrementUploadTotal(n);const _=i.getAttribute("data-local-url");_&&URL.
revokeObjectURL(_);const C=i.getAttribute("data-filename");C&&(currentImageUrls=currentImageUrls.filter(
M=>M!==C)),setRowMarkerState(i,!1),i.remove(),updateUploadMainBadges(),updateFilePreview(),t.children.
length===0&&(t.innerHTML='<div class="text-xs text-gray-500">\u307E\u3060\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u304C\u3042\u308A\u307E\u305B\u3093\u3002</div>')});
const y=i.querySelector(".upload-marker");y&&(y.onclick=()=>openMarkerModalForRow(i));const x=i.querySelector(
".upload-denoise");x&&(x.onclick=()=>openAnimeDenoiseForRow(i));const k=i.querySelector(".upload-sen\
d-name");return k&&(k.onclick=()=>promptRowAttachmentName(i)),t.appendChild(i),updateUploadMainBadges(),
{uploadId:n,row:i,status:i.querySelector(".upload-status"),bar:i.querySelector(".upload-progress > d\
iv")}}l(addUploadRow,"addUploadRow");const CHUNK_THRESHOLD_BYTES=20*1024*1024;async function uploadFileChunked(e,t){
if(isUploadCancelled(t)||!e)return!1;let n=!1;window.ConnectionMonitor&&(window.ConnectionMonitor.operationStarted(),
n=!0);try{const i=await apiFetch("/upload/init",{method:"POST",headers:{"Content-Type":"application/\
json","X-CSRF-Token":csrfToken},body:JSON.stringify({filename:e.name,size:e.size})}),a=await i.json();
if(!i.ok){const b=a&&a.error?a.error:"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u306B\u5931\u6557\u3057\u307E\u3057\u305F";
return t&&t.status&&(t.status.textContent="\u5931\u6557"),showToast(b,"error",!0),!1}const o=a.upload_id,
r=a.chunk_size||10*1024*1024,c=Math.ceil(e.size/r);for(let b=0;b<c;b++){const g=b*r,y=Math.min(e.size,
g+r),x=e.slice(g,y);if(!await new Promise(_=>{const C=new XMLHttpRequest;C.open("POST","/upload/chun\
k",!0),C.setRequestHeader("X-CSRF-Token",csrfToken),C.upload.onprogress=O=>{if(O.lengthComputable&&t&&
t.bar){const R=g+O.loaded,U=Math.min(100,Math.floor(R/e.size*100));t.bar.style.width=`${U}%`,t.status&&
(t.status.textContent=`${U}%`),t.uploadId&&updateGlobalUploadProgress(t.uploadId,U)}window.ConnectionMonitor&&
window.ConnectionMonitor.reportActivity()},C.onload=()=>{C.status>=200&&C.status<300?_(!0):_(!1)},C.
onerror=()=>_(!1);const M=new FormData;M.append("upload_id",o),M.append("index",String(b)),M.append(
"total",String(c)),M.append("chunk",x,e.name),C.send(M)}))return t&&t.status&&(t.status.textContent=
"\u5931\u6557"),showToast("\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0),!1}t&&t.status&&(t.status.textContent="\u51E6\u7406\u4E2D...");const d=await apiFetch("/\
upload/complete",{method:"POST",headers:{"Content-Type":"application/json","X-CSRF-Token":csrfToken},
body:JSON.stringify({upload_id:o})}),u=await d.json();if(d.ok&&u&&u.filename){if(isUploadCancelled(t))
return t.row&&t.row.parentNode&&t.row.remove(),!1;if(t&&t.row){const y=t.row.getAttribute("data-loca\
l-url");y&&URL.revokeObjectURL(y),t.row.removeAttribute("data-local-url");const x=t.row.querySelector(
"img.upload-preview");if(x){const k=u.filename.replace(/^\d+\//,"");x.src=buildAttachmentPreviewUrl(
k)}}const b=normalizeAttachmentPath(u.filename);if(b&&currentImageUrls.push(b),t&&t.row&&(t.row.setAttribute(
"data-filename",b||u.filename),setRowAttachmentSource(t.row,"upload"),b)){const y=isRowAttachmentNameCustomized(
t.row),x=defaultAttachmentDisplayName(b),k=y&&normalizeAttachmentDisplayName(t.row.dataset.displayName)||
x;t.row.dataset.defaultDisplayName=x,setRowAttachmentName(t.row,k)}return b&&setAttachmentSourceForPath(
b,"upload"),t&&t.status&&(t.status.textContent="\u5B8C\u4E86"),updateFilePreview(),(Array.isArray(u.
filenames)&&u.filenames.length?u.filenames:[u.filename]).forEach(y=>addLibraryFileFromPath(y)),!0}const m=u&&
u.error?u.error:"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u306B\u5931\u6557\u3057\u307E\u3057\u305F";return t&&
t.status&&(t.status.textContent="\u5931\u6557"),showToast(m,"error",!0),!1}catch{return t&&t.status&&
(t.status.textContent="\u5931\u6557"),showToast("\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u4E2D\u306B\u30A8\u30E9\u30FC\u304C\u767A\u751F\u3057\u307E\u3057\u305F",
"error",!0),!1}finally{n&&window.ConnectionMonitor&&window.ConnectionMonitor.operationEnded()}}l(uploadFileChunked,
"uploadFileChunked");function uploadFileWithProgress(e,t,n={}){return new Promise(i=>{if(e&&e.size>CHUNK_THRESHOLD_BYTES){
uploadFileChunked(e,t).then(i);return}if(isUploadCancelled(t)){i(!1);return}let a=!1;window.ConnectionMonitor&&
(window.ConnectionMonitor.operationStarted(),a=!0);const o=l(()=>{a&&window.ConnectionMonitor&&(window.
ConnectionMonitor.operationEnded(),a=!1)},"finishUploadOp"),r=new XMLHttpRequest;r.open("POST",CHAT_CONFIG.
urls.upload,!0),r.setRequestHeader("X-CSRF-Token",csrfToken),r.upload.onprogress=d=>{if(d.lengthComputable&&
t&&t.bar){const u=Math.min(100,Math.floor(d.loaded/d.total*100));t.bar.style.width=`${u}%`,t.status&&
(t.status.textContent=`${u}%`),t.uploadId&&updateGlobalUploadProgress(t.uploadId,u)}window.ConnectionMonitor&&
window.ConnectionMonitor.reportActivity()},r.onload=()=>{let d={};try{d=JSON.parse(r.responseText||"\
{}")}catch{}if(r.status>=200&&r.status<300&&d&&d.filename){if(isUploadCancelled(t)){t.row&&t.row.parentNode&&
t.row.remove(),o(),i(!1);return}if(t&&t.row){const b=t.row.getAttribute("data-local-url");b&&URL.revokeObjectURL(
b),t.row.removeAttribute("data-local-url");const g=t.row.querySelector("img.upload-preview");if(g){const y=d.
filename.replace(/^\d+\//,"");g.src=buildAttachmentPreviewUrl(y)}}const u=normalizeAttachmentPath(d.
filename);if(u&&currentImageUrls.push(u),t&&t.row&&(t.row.setAttribute("data-filename",u||d.filename),
setRowAttachmentSource(t.row,"upload"),u)){const b=isRowAttachmentNameCustomized(t.row),g=defaultAttachmentDisplayName(
u),y=b&&normalizeAttachmentDisplayName(t.row.dataset.displayName)||g;t.row.dataset.defaultDisplayName=
g,setRowAttachmentName(t.row,y)}u&&setAttachmentSourceForPath(u,"upload"),t&&t.status&&(t.status.textContent=
"\u5B8C\u4E86"),updateFilePreview(),(Array.isArray(d.filenames)&&d.filenames.length?d.filenames:[d.filename]).
forEach(b=>addLibraryFileFromPath(b)),o(),i(!0)}else{const u=[502,503,504].includes(r.status)||r.status>=
520&&r.status<=527;if(n.cameraCapture&&u&&!d.error&&!isUploadCancelled(t)){t&&t.status&&(t.status.textContent=
"\u5206\u5272\u3057\u3066\u518D\u9001\u4E2D..."),o(),uploadFileChunked(e,t).then(i);return}const m=d&&
d.error?d.error:"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u306B\u5931\u6557\u3057\u307E\u3057\u305F";t&&
t.status&&(t.status.textContent="\u5931\u6557"),showToast(m,"error",!0),o(),i(!1)}},r.onerror=()=>{t&&
t.status&&(t.status.textContent="\u5931\u6557"),showToast("\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u4E2D\u306B\u30A8\u30E9\u30FC\u304C\u767A\u751F\u3057\u307E\u3057\u305F",
"error",!0),o(),i(!1)};const c=new FormData;c.append("file",e),r.send(c)})}l(uploadFileWithProgress,
"uploadFileWithProgress");function isVideoFile(e){return e?e.type&&e.type.startsWith("video/")?!0:VIDEO_EXTS.
includes(getFileExt(e.name||"")):!1}l(isVideoFile,"isVideoFile");function isAudioFile(e){return e?e.
type&&e.type.startsWith("audio/")?!0:AUDIO_EXTS.includes(getFileExt(e.name||"")):!1}l(isAudioFile,"i\
sAudioFile");function encodeWav(e,t){let n=0;e.forEach(u=>{n+=u.length});const i=new Float32Array(n);
let a=0;e.forEach(u=>{i.set(u,a),a+=u.length});const o=new ArrayBuffer(44+i.length*2),r=new DataView(
o),c=l((u,m)=>{for(let b=0;b<m.length;b++)r.setUint8(u+b,m.charCodeAt(b))},"writeString");c(0,"RIFF"),
r.setUint32(4,36+i.length*2,!0),c(8,"WAVE"),c(12,"fmt "),r.setUint32(16,16,!0),r.setUint16(20,1,!0),
r.setUint16(22,1,!0),r.setUint32(24,t,!0),r.setUint32(28,t*2,!0),r.setUint16(32,2,!0),r.setUint16(34,
16,!0),c(36,"data"),r.setUint32(40,i.length*2,!0);let d=44;for(let u=0;u<i.length;u++){const m=Math.
max(-1,Math.min(1,i[u]));r.setInt16(d,m<0?m*32768:m*32767,!0),d+=2}return new Blob([r],{type:"audio/\
wav"})}l(encodeWav,"encodeWav");function updateUploadRowFile(e,t){if(!e||!e.row||!t)return;const n=e.
row.querySelector(".truncate"),i=isRowAttachmentNameCustomized(e.row),a=i?normalizeAttachmentDisplayName(
e.row.dataset.displayName)||"file":normalizeAttachmentDisplayName(t.name||"file")||"file";n&&(n.textContent=
a),e.row.dataset.displayName=a,i||(e.row.dataset.defaultDisplayName=a);const o=e.row.getAttribute("d\
ata-local-url");o&&URL.revokeObjectURL(o);const r=URL.createObjectURL(t);e.row.setAttribute("data-lo\
cal-url",r);const c=t.type&&t.type.startsWith("image/"),d=escapeHtml(a),u=c?`<img src="${r}" class="\
upload-preview w-12 h-12 object-cover rounded border border-gray-700 cursor-pointer" alt="${d}">`:'<\
div class="upload-preview w-12 h-12 bg-gray-800 rounded border border-gray-700 flex items-center jus\
tify-center text-gray-400 text-sm cursor-pointer">FILE</div>',m=e.row.querySelector(".upload-preview");
m&&(m.outerHTML=u);const b=e.row.querySelector(".upload-preview");b&&(b.onclick=()=>{const x=e.row.getAttribute(
"data-filename"),k=x?buildFileUrl(x):e.row.getAttribute("data-local-url");openFileViewer(k,getRowAttachmentName(
e.row)||a||x||"")});const g=e.row.querySelector(".upload-marker");g&&g.classList.toggle("hidden",!c);
const y=e.row.querySelector(".upload-denoise");y&&y.classList.toggle("hidden",!(c&&isDenoisableStaticImageUrl(
"",a))),c||(setRowMarkerState(e.row,!1),e.row.dataset.originalFilename="",e.row.dataset.originalSource=
"",e.row.dataset.attachOriginal="")}l(updateUploadRowFile,"updateUploadRowFile");function saveMarkerHistory(){
const e=get("marker-canvas");if(!e)return;const t=e.getContext("2d");if(!t)return;const n=Array.isArray(
markerState.mosaicRects)?markerState.mosaicRects.map(i=>({x:i.x,y:i.y,w:i.w,h:i.h})):[];markerState.
history.push({imageData:t.getImageData(0,0,e.width,e.height),mosaicRects:n}),markerState.history.length>
40&&markerState.history.shift()}l(saveMarkerHistory,"saveMarkerHistory");function undoMarkerCanvas(){
if(markerState.history.length<=1)return;markerState.history.pop();const e=get("marker-canvas");if(!e)
return;const t=e.getContext("2d");if(!t)return;const n=markerState.history[markerState.history.length-
1];t.clearRect(0,0,e.width,e.height),n&&n.imageData?(t.putImageData(n.imageData,0,0),markerState.mosaicRects=
Array.isArray(n.mosaicRects)?n.mosaicRects.map(i=>({x:i.x,y:i.y,w:i.w,h:i.h})):[]):n?(t.putImageData(
n,0,0),markerState.mosaicRects=[]):markerState.mosaicRects=[],markerState.mosaicPreviewRect=null,markerState.
hasStroke=markerState.history.length>1,renderCropOverlay()}l(undoMarkerCanvas,"undoMarkerCanvas");function clearMarkerCanvas(){
const e=get("marker-canvas");if(!e)return;const t=e.getContext("2d");t&&t.clearRect(0,0,e.width,e.height),
markerState.hasStroke=!1,markerState.mosaicRects=[],markerState.mosaicPreviewRect=null,renderCropOverlay(),
saveMarkerHistory()}l(clearMarkerCanvas,"clearMarkerCanvas");function initMarkerCanvas(){const e=get(
"marker-canvas");if(!e)return;const t=e.getContext("2d"),n=get("marker-size"),i=new Map;let a=!1,o=0,
r=markerView.scale,c={x:0,y:0},d={x:0,y:0},u=[],m=16,b="",g=null,y=null,x=null,k=null,_=null,C=!1,M=null;
const O=l(Q=>{const ae=e.getBoundingClientRect(),ce=(Q.clientX-ae.left)*(e.width/ae.width),we=(Q.clientY-
ae.top)*(e.height/ae.height);return{x:ce,y:we}},"getPoint"),R=l((Q,ae)=>({x:(Q.x+ae.x)/2,y:(Q.y+ae.y)/
2}),"getMid"),U=l((Q,ae)=>Math.hypot(Q.x-ae.x,Q.y-ae.y),"getDist");let I=!1;const j=l(()=>{y||(y=document.
createElement("canvas"),x=y.getContext("2d")),k||(k=document.createElement("canvas"),_=k.getContext(
"2d")),(y.width!==e.width||y.height!==e.height)&&(y.width=e.width,y.height=e.height),(k.width!==e.width||
k.height!==e.height)&&(k.width=e.width,k.height=e.height)},"ensureDrawBuffers"),L=l(()=>{if(!t||!y||
!k)return;const Q=markerState.maskMode?1:Math.max(MARKER_OPACITY_MIN_ALPHA,Math.min(1,Number(markerState.
opacity)||.6));t.clearRect(0,0,e.width,e.height),t.drawImage(y,0,0),t.save(),t.globalAlpha=Q,t.drawImage(
k,0,0),t.restore()},"renderDrawPreview"),E=l(()=>{_&&(_.strokeStyle=b,_.fillStyle=b,_.lineWidth=m,_.
lineCap="round",_.lineJoin="round")},"applyMarkerBrush"),B=l(Q=>{if(!Q)return!1;if(u.length===0)return u.
push(Q),!0;const ae=u[u.length-1],ce=Q.x-ae.x,we=Q.y-ae.y,me=Math.hypot(ce,we),ue=Math.max(.35,m*.04);
if(me<ue)return!1;const re=Math.max(1,m*.25),ge=Math.max(1,Math.ceil(me/re));for(let _e=1;_e<=ge;_e++){
const fe=_e/ge;u.push({x:ae.x+ce*fe,y:ae.y+we*fe})}return!0},"appendStrokePoint"),D=l(()=>{if(_&&(_.
clearRect(0,0,k.width,k.height),u.length!==0)){if(E(),u.length===1){const Q=u[0];_.beginPath(),_.arc(
Q.x,Q.y,m/2,0,Math.PI*2),_.fill();return}if(_.beginPath(),_.moveTo(u[0].x,u[0].y),u.length===2)_.lineTo(
u[1].x,u[1].y);else{for(let ce=1;ce<u.length-2;ce++){const we=u[ce],me=u[ce+1],ue=R(we,me);_.quadraticCurveTo(
we.x,we.y,ue.x,ue.y)}const Q=u[u.length-2],ae=u[u.length-1];_.quadraticCurveTo(Q.x,Q.y,ae.x,ae.y)}_.
stroke()}},"renderStrokeLayer"),q=l((Q,ae)=>{if(!Q||!ae)return null;const ce=Math.min(Q.x,ae.x),we=Math.
min(Q.y,ae.y),me=Math.abs(Q.x-ae.x),ue=Math.abs(Q.y-ae.y);return{x:ce,y:we,w:me,h:ue}},"normalizeMos\
aicRect"),N=l(Q=>{const ae=n?Number(n.value||16):16,ce=Math.max(6,Math.floor(ae)),we=Math.floor(ce/2);
return{x:Q.x-we,y:Q.y-we,w:ce,h:ce}},"buildMosaicRectFromPoint"),G=l(()=>{const Q=document.createElement(
"canvas");Q.width=e.width,Q.height=e.height;const ae=Q.getContext("2d");if(!ae)return null;markerState.
baseCanvas&&ae.drawImage(markerState.baseCanvas,0,0),ae.drawImage(e,0,0);try{return ae.getImageData(
0,0,e.width,e.height)}catch{return null}},"getMosaicSourceImageData"),J=l(Q=>{if(!t||!Q)return!1;const ae=G();
if(!ae)return!1;const ce=n?Number(n.value||16):16,we=Math.max(4,Math.floor(ce/2)),me=Math.max(0,Math.
floor(Q.x)),ue=Math.max(0,Math.floor(Q.y)),re=Math.min(e.width,Math.ceil(Q.x+Q.w)),ge=Math.min(e.height,
Math.ceil(Q.y+Q.h));if(re<=me||ge<=ue)return!1;for(let _e=ue;_e<ge;_e+=we)for(let fe=me;fe<re;fe+=we){
const Be=Math.min(we,re-fe),$e=Math.min(we,ge-_e),Oe=Math.min(e.width-1,Math.max(0,fe+Math.floor(Be/
2))),se=(Math.min(e.height-1,Math.max(0,_e+Math.floor($e/2)))*e.width+Oe)*4,ve=ae.data[se],Ne=ae.data[se+
1],Ke=ae.data[se+2];t.fillStyle=`rgb(${ve},${Ne},${Ke})`,t.fillRect(fe,_e,Be,$e)}return!0},"applyMos\
aicRect"),W=l(Q=>{if(!t)return;if(i.set(Q.pointerId,{x:Q.clientX,y:Q.clientY}),i.size>=2){const ce=Array.
from(i.values()),we=ce[0],me=ce[1];a=!0,I=!1,u=[],C=!1,M=null,g=null,markerState.mosaicPreviewRect=null,
o=U(we,me)||1,r=markerView.scale,c={x:markerView.offsetX,y:markerView.offsetY},d=R(we,me),renderCropOverlay(),
e.setPointerCapture&&e.setPointerCapture(Q.pointerId),Q.preventDefault();return}if(a||markerState.mode===
"crop")return;I=!0;const ae=O(Q);if(markerState.mode==="auto"&&markerState.maskMode)g=ae;else if(markerState.
mode==="mosaic")C=!0,M=ae,markerState.mosaicPreviewRect=N(ae),renderCropOverlay();else{if(j(),!x||!_)
return;x.clearRect(0,0,y.width,y.height),x.drawImage(e,0,0),_.clearRect(0,0,k.width,k.height),m=n?Number(
n.value||16):16,b=markerState.maskMode?"#ffffff":normalizeMarkerHexColor(markerState.colorHex),u=[],
B(ae),D(),markerState.hasStroke=!0,L()}e.setPointerCapture&&e.setPointerCapture(Q.pointerId),Q.preventDefault()},
"start"),Y=l(Q=>{if(i.has(Q.pointerId)&&i.set(Q.pointerId,{x:Q.clientX,y:Q.clientY}),a&&i.size>=2){const ce=Array.
from(i.values()),we=ce[0],me=ce[1],ue=R(we,me),re=U(we,me)||1,ge=r*(re/o);markerView.scale=Math.min(
markerView.maxScale,Math.max(markerView.minScale,ge)),markerView.offsetX=c.x+(ue.x-d.x),markerView.offsetY=
c.y+(ue.y-d.y),applyMarkerTransform(),Q.preventDefault();return}if(!I||!t)return;if(markerState.mode===
"auto"&&markerState.maskMode){Q.preventDefault();return}const ae=O(Q);if(markerState.mode==="mosaic"){
if(!C||!M)return;markerState.mosaicPreviewRect=q(M,ae)||N(ae),renderCropOverlay()}else B(ae)&&(D(),L());
Q.preventDefault()},"move"),le=l(Q=>{const ae=I;if(i.delete(Q.pointerId),i.size<2&&(a=!1),i.size===0){
I=!1;const ce=ae&&Q.type!=="pointercancel"&&markerState.mode==="auto"&&markerState.maskMode&&g?fillMaskSimilarRegion(
g):!1;if(g=null,ae&&t&&markerState.mode==="draw"&&u.length>0&&(D(),L()),ae&&markerState.mode==="mosa\
ic"&&M){const we=O(Q);let me=q(M,we);(!me||me.w<2||me.h<2)&&(me=N(M)),J(me)&&(markerState.hasStroke=
!0,markerState.mosaicRects.push(me))}u=[],C=!1,M=null,markerState.mosaicPreviewRect=null,renderCropOverlay(),
ae&&(markerState.mode!=="auto"||ce)&&saveMarkerHistory()}e.releasePointerCapture&&e.releasePointerCapture(
Q.pointerId),Q.preventDefault()},"end");e.addEventListener("pointerdown",W),e.addEventListener("poin\
termove",Y),e.addEventListener("pointerup",le),e.addEventListener("pointercancel",le)}l(initMarkerCanvas,
"initMarkerCanvas");function fillMaskSimilarRegion(e){var I;const t=get("marker-canvas"),n=markerState.
baseImageData;if(!t||!n)return showToast("\u753B\u50CF\u306E\u8272\u3092\u8AAD\u307F\u53D6\u308C\u307E\u305B\u3093\u3067\u3057\u305F",
"error",!0),!1;const i=n.width,a=n.height,o=Math.floor(e.x),r=Math.floor(e.y);if(o<0||r<0||o>=i||r>=
a)return!1;const c=n.data,d=r*i+o,u=d*4;if(c[u+3]<16)return!1;const m=c[u],b=c[u+1],g=c[u+2],y=Number(
((I=get("marker-auto-tolerance"))==null?void 0:I.value)||32),x=new Uint8Array(i*a),k=[d],_=[],C=25e4,
M=l(j=>{const L=j*4;return c[L+3]>=16&&Math.max(Math.abs(c[L]-m),Math.abs(c[L+1]-b),Math.abs(c[L+2]-
g))<=y},"matches");for(x[d]=1;k.length;){const j=k.pop();if(x[j]===2||!M(j))continue;const L=Math.floor(
j/i);let E=j%i,B=E;for(;E>0&&x[L*i+E-1]!==2&&M(L*i+E-1);)E--;for(;B+1<i&&x[L*i+B+1]!==2&&M(L*i+B+1);)
B++;for(let D=E;D<=B;D++)x[L*i+D]=2;if(_.push(L,E,B+1),_.length/3>C)return showToast("\u7BC4\u56F2\u304C\u8907\u96D1\u3067\u3059\u3002\u8A31\u5BB9\u5DEE\u3092\u4E0B\u3052\
\u3066\u304F\u3060\u3055\u3044","error",!0),!1;for(const D of[L-1,L+1]){if(D<0||D>=a)continue;let q=E;
for(;q<=B;){const N=D*i+q;if(x[N]===0&&M(N))for(x[N]=1,k.push(N);q+1<=B&&x[D*i+q+1]===0&&M(D*i+q+1);)
q++,x[D*i+q]=1;q++}}}if(!_.length)return!1;const O=t.getContext("2d");if(!O)return!1;const R=O.getImageData(
0,0,i,a),U=R.data;for(let j=0;j<_.length;j+=3){const L=_[j]*i+_[j+1],E=_[j]*i+_[j+2];for(let B=L;B<E;B++){
const D=B*4;U[D]=U[D+1]=U[D+2]=U[D+3]=255}}return O.putImageData(R,0,0),markerState.hasStroke=!0,!0}
l(fillMaskSimilarRegion,"fillMaskSimilarRegion");function initCropCanvas(){const e=get("marker-crop-\
canvas");if(!e)return;const t=e.getContext("2d"),n=new Map;let i=!1,a=null,o=null,r=null,c=!1,d=0,u=markerView.
scale,m={x:0,y:0},b={x:0,y:0};const g=8,y=14,x=l((j,L,E)=>Math.min(E,Math.max(L,j)),"clamp"),k=l(j=>{
const L=e.getBoundingClientRect(),E=(j.clientX-L.left)*(e.width/L.width),B=(j.clientY-L.top)*(e.height/
L.height);return{x:E,y:B}},"getPoint"),_=l((j,L)=>({x:(j.x+L.x)/2,y:(j.y+L.y)/2}),"getMid"),C=l((j,L)=>Math.
hypot(j.x-L.x,j.y-L.y),"getDist"),M=l(()=>(markerState.cropRect||resetCropRectToFull(),markerState.cropRect),
"ensureCropRect"),O=l((j,L)=>{if(!L)return"move";const E=L.x,B=L.y,D=L.x+L.w,q=L.y+L.h,N=Math.abs(j.
x-E)<=y,G=Math.abs(j.x-D)<=y,J=Math.abs(j.y-B)<=y,W=Math.abs(j.y-q)<=y;if(N&&J)return"nw";if(G&&J)return"\
ne";if(N&&W)return"sw";if(G&&W)return"se";if(J)return"n";if(W)return"s";if(N)return"w";if(G)return"e";
if(j.x>E+y&&j.x<D-y&&j.y>B+y&&j.y<q-y)return"move";const le=j.x<E?"left":j.x>D?"right":null,Q=j.y<B?
"top":j.y>q?"bottom":null;if(le&&Q){if(le==="left"&&Q==="top")return"nw";if(le==="right"&&Q==="top")
return"ne";if(le==="left"&&Q==="bottom")return"sw";if(le==="right"&&Q==="bottom")return"se"}return le?
le==="left"?"w":"e":Q?Q==="top"?"n":"s":"move"},"hitTest"),R=l(j=>{if(markerState.mode!=="crop")return;
if(n.set(j.pointerId,{x:j.clientX,y:j.clientY}),n.size>=2){const B=Array.from(n.values()),D=B[0],q=B[1];
c=!0,i=!1,d=C(D,q)||1,u=markerView.scale,m={x:markerView.offsetX,y:markerView.offsetY},b=_(D,q),e.setPointerCapture&&
e.setPointerCapture(j.pointerId),j.preventDefault();return}if(c)return;i=!0;const L=k(j),E=M();o=O(L,
E),a=L,r=E?{x:E.x,y:E.y,w:E.w,h:E.h}:null,renderCropOverlay(),e.setPointerCapture&&e.setPointerCapture(
j.pointerId),j.preventDefault()},"start"),U=l(j=>{if(markerState.mode!=="crop")return;if(n.has(j.pointerId)&&
n.set(j.pointerId,{x:j.clientX,y:j.clientY}),c&&n.size>=2){const le=Array.from(n.values()),Q=le[0],ae=le[1],
ce=_(Q,ae),we=C(Q,ae)||1,me=u*(we/d);markerView.scale=Math.min(markerView.maxScale,Math.max(markerView.
minScale,me)),markerView.offsetX=m.x+(ce.x-b.x),markerView.offsetY=m.y+(ce.y-b.y),applyMarkerTransform(),
renderCropOverlay(),j.preventDefault();return}if(!i||!a||!r)return;const L=k(j),E=e.width,B=e.height,
D={x:r.x,y:r.y,w:r.w,h:r.h},q=r.x+r.w,N=r.y+r.h,G=l(()=>{const le=x(L.x,0,q-g);D.x=le,D.w=q-le},"app\
lyW"),J=l(()=>{D.w=x(L.x-r.x,g,E-r.x)},"applyE"),W=l(()=>{const le=x(L.y,0,N-g);D.y=le,D.h=N-le},"ap\
plyN"),Y=l(()=>{D.h=x(L.y-r.y,g,B-r.y)},"applyS");switch(o){case"move":{const le=L.x-a.x,Q=L.y-a.y;D.
x=x(r.x+le,0,E-r.w),D.y=x(r.y+Q,0,B-r.h);break}case"w":G();break;case"e":J();break;case"n":W();break;case"\
s":Y();break;case"nw":W(),G();break;case"ne":W(),J();break;case"sw":Y(),G();break;case"se":Y(),J();break;default:
break}D.x=x(D.x,0,E-D.w),D.y=x(D.y,0,B-D.h),markerState.cropRect=D,renderCropOverlay(),j.preventDefault()},
"move"),I=l(j=>{n.delete(j.pointerId),n.size<2&&(c=!1),n.size===0&&(renderCropOverlay(),i=!1,a=null,
o=null,r=null),e.releasePointerCapture&&e.releasePointerCapture(j.pointerId),j.preventDefault()},"en\
d");e.addEventListener("pointerdown",R),e.addEventListener("pointermove",U),e.addEventListener("poin\
terup",I),e.addEventListener("pointercancel",I),e.addEventListener("pointerleave",I)}l(initCropCanvas,
"initCropCanvas");async function saveMarkerToRow(){const e=markerState.row,t=get("marker-image"),n=get(
"marker-canvas");if(!e||!t||!n)return;const i=get("marker-attach-original");i&&(e.dataset.attachOriginal=
i.checked?"1":"");let a=document.createElement("canvas");const o=markerState.naturalWidth||t.naturalWidth||
n.width,r=markerState.naturalHeight||t.naturalHeight||n.height;if(markerState.maskMode){if(!markerState.
hasStroke){showToast("\u524A\u9664\u3059\u308B\u7BC4\u56F2\u3092\u767D\u304F\u5857\u3063\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}const _=document.createElement("canvas");_.width=o,_.height=r;const C=_.getContext(
"2d");if(!C)return;C.fillStyle="#000000",C.fillRect(0,0,o,r),C.drawImage(n,0,0,o,r);const M=await new Promise(
U=>_.toBlob(U,"image/png"));if(!M){showToast("\u30DE\u30B9\u30AF\u753B\u50CF\u306E\u751F\u6210\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0);return}const O=(markerState.filename||"image").replace(/\.[^/.]+$/,"");await uploadMaskFile(
new File([M],`${O}_mask.png`,{type:"image/png"}))&&(window.closeMarkerModal(),markerState.row=null,markerState.
maskMode=!1);return}a.width=o,a.height=r;const c=a.getContext("2d");if(!c)return;if(c.drawImage(t,0,
0,o,r),c.drawImage(n,0,0,o,r),markerState.cropRect){const _=o/n.width,C=r/n.height,M=Math.max(0,Math.
floor(markerState.cropRect.x*_)),O=Math.max(0,Math.floor(markerState.cropRect.y*C)),R=Math.min(o,Math.
max(1,Math.floor(markerState.cropRect.w*_))),U=Math.min(r,Math.max(1,Math.floor(markerState.cropRect.
h*C))),I=document.createElement("canvas");I.width=R,I.height=U;const j=I.getContext("2d");j&&(j.drawImage(
a,M,O,R,U,0,0,R,U),a=I)}const d=await new Promise(_=>a.toBlob(_,"image/png",.92));if(!d){showToast("\
\u7DE8\u96C6\u753B\u50CF\u306E\u751F\u6210\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",!0);return}
const m=(markerState.filename||"marked.png").replace(/\.[^/.]+$/,""),b=new File([d],`${m}_marked.png`,
{type:"image/png"}),g={row:e,uploadId:e.dataset.uploadId,status:e.querySelector(".upload-status"),bar:e.
querySelector(".upload-progress > div")};g.status&&(g.status.textContent="\u7DE8\u96C6\u53CD\u6620\u4E2D..."),
updateUploadRowFile(g,b);const y=e.getAttribute("data-filename"),x=getRowAttachmentSource(e);y&&!e.dataset.
originalFilename&&(e.dataset.originalFilename=y,e.dataset.originalSource=x,setAttachmentSourceForPath(
y,x)),await uploadFileWithProgress(b,g)?(y&&(currentImageUrls=currentImageUrls.filter(_=>_!==y)),setRowAttachmentSource(
e,"upload"),setRowMarkerState(e,!0)):showToast("\u7DE8\u96C6\u753B\u50CF\u306E\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0),updateFilePreview(),window.closeMarkerModal(),markerState.row=null,markerState.maskMode=
!1}l(saveMarkerToRow,"saveMarkerToRow");async function extractAudioFromVideo(e,t){return!isVideoFile(
e)||!HTMLMediaElement.prototype.captureStream?null:(t&&t.status&&(t.status.textContent="\u97F3\u58F0\u62BD\u51FA\u4E2D..."),
new Promise(n=>{const i=document.createElement("video");i.preload="auto",i.muted=!0,i.playsInline=!0,
i.src=URL.createObjectURL(e);let a=null,o=null,r=null,c=null,d=[],u=null;const m=l(()=>{u&&clearTimeout(
u);try{URL.revokeObjectURL(i.src)}catch{}try{i.remove()}catch{}if(a&&a.getTracks().forEach(g=>g.stop()),
r)try{r.disconnect()}catch{}if(c)try{c.disconnect()}catch{}if(o)try{o.close()}catch{}},"cleanup"),b=l(
()=>{m(),n(null)},"fail");i.onloadedmetadata=async()=>{try{a=i.captureStream();const g=a.getAudioTracks();
if(!g||!g.length)return b();o=new(window.AudioContext||window.webkitAudioContext)({sampleRate:16e3}),
c=o.createMediaStreamSource(new MediaStream(g)),r=o.createScriptProcessor(4096,1,1),r.onaudioprocess=
x=>{const k=x.inputBuffer.getChannelData(0);d.push(new Float32Array(k))},c.connect(r),r.connect(o.destination);
const y=isFinite(i.duration)?Math.max(1,Math.ceil(i.duration*1e3)):0;y>0&&(u=setTimeout(()=>{const x=(e.
name||"video").replace(/\.[^/.]+$/,""),k=encodeWav(d,o.sampleRate),_=new File([k],`${x}.audio.wav`,{
type:"audio/wav"});m(),n(_)},y+250)),await i.play(),i.onended=()=>{const x=(e.name||"video").replace(
/\.[^/.]+$/,""),k=encodeWav(d,o.sampleRate),_=new File([k],`${x}.audio.wav`,{type:"audio/wav"});m(),
n(_)}}catch{b()}},i.onerror=()=>b()}))}l(extractAudioFromVideo,"extractAudioFromVideo");async function handleFiles(e,t={}){
if(!e||!e.length)return;const n=Array.from(e).filter(Boolean);if(!n.length)return;const i=n,a=uploadGeneration;
t.openModal!==!1?openUploadModal():syncUploadRowsFromCurrent(),uploadProgressState.total+=i.length,uploadProgressState.
active+=i.length,updateFilePreview();const o=!!(get("upload-audio-only")&&get("upload-audio-only").checked),
r=getModelMediaSupport(get("model-select").value),c=l(async g=>{let y=null;if(a!==uploadGeneration)return!1;
try{if(isAudioFile(g)&&!r.audio)return showToast("\u3053\u306E\u30E2\u30C7\u30EB\u306F\u97F3\u58F0\u5165\u529B\u306B\u5BFE\u5FDC\u3057\u3066\u3044\u307E\u305B\u3093",
"error",!0),uploadProgressState.total>0&&uploadProgressState.total--,uploadProgressState.active>0&&uploadProgressState.
active--,!1;if(isVideoFile(g)&&!r.video)return showToast("\u3053\u306E\u30E2\u30C7\u30EB\u306F\u52D5\u753B\u5165\u529B\u306B\u5BFE\u5FDC\u3057\u3066\u3044\u307E\u305B\u3093",
"error",!0),uploadProgressState.total>0&&uploadProgressState.total--,uploadProgressState.active>0&&uploadProgressState.
active--,!1;if(browserFastModeEnabled&&(!g.type||!g.type.startsWith("image/")))return showToast("\u9AD8\u901F\u30E2\
\u30FC\u30C9\u3067\u306F\u753B\u50CF\u30D5\u30A1\u30A4\u30EB\u3060\u3051\u3092\u6DFB\u4ED8\u3067\u304D\u307E\u3059",
"error",!0),uploadProgressState.total>0&&uploadProgressState.total--,uploadProgressState.active>0&&uploadProgressState.
active--,!1;if(isLocalUpscalerModel()&&(!g.type||!g.type.startsWith("image/"))){const C=isRealEsrganModel()?
"Real-ESRGAN":"Waifu2x";return showToast(`${C} \u306F\u753B\u50CF\u30D5\u30A1\u30A4\u30EB\uFF08PNG / JPEG / WebP\uFF09\u306E\u307F\u5BFE\u5FDC\u3057\u3066\u3044\u307E\u3059`,
"error",!0),uploadProgressState.total>0&&uploadProgressState.total--,uploadProgressState.active>0&&uploadProgressState.
active--,!1}const x=addUploadRow(g);x.generation=a,updateFilePreview(),y=x.uploadId,uploadProgressState.
perFilePct[y]=0;let k=g;if(o&&isVideoFile(g)){const C=await extractAudioFromVideo(g,x);C?(k=C,updateUploadRowFile(
x,C),x&&x.status&&(x.status.textContent="\u97F3\u58F0\u306E\u307F")):(x&&x.status&&(x.status.textContent=
"\u62BD\u51FA\u5931\u6557: \u52D5\u753B\u9001\u4FE1"),showToast("\u97F3\u58F0\u62BD\u51FA\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002\u52D5\u753B\u306E\u307E\u307E\u9001\u4FE1\u3057\u307E\u3059\u3002",
"error",!0))}if(!t.skipCompression&&!isLocalUpscalerModel()&&g.type.startsWith("image/"))try{k=await applyImageCompression(
g,readComposerCompression()),k!==g&&updateUploadRowFile(x,k)}catch{}if(isUploadCancelled(x))return!1;
if(isLocalUpscalerModel()){const C=isRealEsrganModel()?"Real-ESRGAN":"Waifu2x";return waifu2xLocalFiles.
size>=4?(x&&x.status&&(x.status.textContent="\u4E0A\u9650\u8D85\u904E"),x&&x.row&&x.row.remove(),showToast(
`${C} \u306F\u4E00\u5EA6\u306B4\u679A\u307E\u3067\u6DFB\u4ED8\u3067\u304D\u307E\u3059`,"error",!0),!1):
(waifu2xLocalFiles.set(x.uploadId,{file:k,rowObj:x}),x.status&&(x.status.textContent="\u7AEF\u672B\u5185\u30ED\u30FC\u30AB\u30EB\u6E96\u5099\u5B8C\u4E86"),
x.bar&&(x.bar.style.width="100%"),x.row&&(x.row.dataset.waifu2xLocal="1"),!0)}if(browserFastModeEnabled){
const C=Array.from(browserFastLocalFiles.values()).reduce((M,O)=>M+Number(O.file&&O.file.size||0),0);
return browserFastLocalFiles.size>=BROWSER_FAST_MAX_IMAGES||C+k.size>BROWSER_FAST_MAX_BYTES?(x&&x.status&&
(x.status.textContent="\u4E0A\u9650\u8D85\u904E"),x&&x.row&&x.row.remove(),showToast("\u9AD8\u901F\u30E2\u30FC\u30C9\u306E\u753B\u50CF\u306F4\u679A\u30FB\u5408\u8A08\
12MB\u307E\u3067\u3067\u3059","error",!0),!1):(browserFastLocalFiles.set(x.uploadId,{file:k,rowObj:x}),
x.status&&(x.status.textContent="\u30ED\u30FC\u30AB\u30EB\u4FDD\u6301\uFF08\u672A\u4FDD\u5B58\uFF09"),
x.bar&&(x.bar.style.width="100%"),x.row&&(x.row.dataset.browserFastLocal="1"),!0)}const _=await uploadFileWithProgress(
k,x,t);if(!_&&t.cameraCapture&&!isUploadCancelled(x)){const C=document.createElement("button");C.className=
"text-xs border border-gray-700 rounded px-2 py-1",C.textContent="\u518D\u8A66\u884C",C.onclick=()=>{
if(isUploadCancelled(x))return;C.disabled=!0;const M=x.row.getAttribute("data-local-url");M&&URL.revokeObjectURL(
M),x.row.remove(),handleFiles([k],{...t,openModal:!0,skipCompression:!0})},x.row.appendChild(C)}return _}finally{
a===uploadGeneration&&(y&&uploadProgressState.perFilePct.hasOwnProperty(y)&&(delete uploadProgressState.
perFilePct[y],uploadProgressState.completed++,uploadProgressState.active--),uploadProgressState.active<=
0&&(uploadProgressState.total=0,uploadProgressState.completed=0,uploadProgressState.active=0,uploadProgressState.
perFilePct={}),updateFilePreview())}},"processOne"),d=new Array(i.length).fill(!1);let u=0;const m=Math.
min(UPLOAD_CONCURRENCY,i.length),b=Array.from({length:m}).map(async()=>{for(;;){const g=u++;if(g>=i.
length)break;d[g]=await c(i[g])}});return await Promise.all(b),d}l(handleFiles,"handleFiles"),get("c\
lear-file-btn").onclick=e=>{e.stopPropagation(),resetUploadState()},get("clear-mask-btn")&&(get("cle\
ar-mask-btn").onclick=()=>{currentMaskImage=null,updateMaskPreview()}),get("mask-btn")&&get("mask-in\
put")&&(get("mask-btn").onclick=()=>{if(isIdeogramObjectRemoval()||isNanoBanana3MaskEnabled()){const e=Array.
from(document.querySelectorAll("#upload-list .upload-row")).find(t=>getRowImageSource(t));if(!e){showToast(
"\u5148\u306B\u30DE\u30B9\u30AF\u5BFE\u8C61\u306E\u753B\u50CF\u3092\u6DFB\u4ED8\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}openMarkerModalForRow(e,!0);return}get("mask-input").click()},get("mask-input").addEventListener(
"change",async e=>{const t=e.target.files&&e.target.files[0];t&&(await uploadMaskFile(t),e.target.value=
"")}));function extractMarkdownFootnotes(e){const t=String(e||"").split(/\r?\n/),n=new Map,i=[];let a=null;
for(let m=0;m<t.length;m++){const b=t[m];if(a){i.push(b);const x=b.trimStart();x.startsWith(a)&&x.trimEnd().
split("").every(k=>k===a[0])&&(a=null);continue}const g=b.match(/^\s*(`{3,}|~{3,})(.*)$/);if(g&&!(g[1][0]===
"`"&&g[2].includes("`"))){a=g[1],i.push(b);continue}const y=b.match(/^ {0,3}\[\^([^\s\]]+)\]:[ \t]*(.*)$/);
if(y){const x=y[1],k=[y[2]];for(;m+1<t.length;){const _=t[m+1];if(/^(?: {2,}|\t)\S/.test(_))k.push(_.
replace(/^(?: {2,4}|\t)/,"")),m++;else if(_.trim()===""&&m+2<t.length&&/^(?: {2,}|\t)\S/.test(t[m+2]))
k.push(""),m++;else break}n.has(x)||n.set(x,k.join(`
`).trim());continue}i.push(b)}if(n.size===0)return{text:e,footnotes:[]};const o=new Map,r=l(m=>n.has(
m)?(o.has(m)||o.set(m,o.size+1),o.get(m)):null,"assignNumber"),c=[];let d=null;for(const m of i){if(d){
c.push(m);const x=m.trimStart();x.startsWith(d)&&x.trimEnd().split("").every(k=>k===d[0])&&(d=null);
continue}const b=m.match(/^\s*(`{3,}|~{3,})(.*)$/);if(b&&!(b[1][0]==="`"&&b[2].includes("`"))){d=b[1],
c.push(m);continue}let g="",y=0;for(;y<m.length;){if(m[y]==="\\"&&y+1<m.length){g+=m.slice(y,y+2),y+=
2;continue}if(m[y]==="`"){let x=0;for(;y+x<m.length&&m[y+x]==="`";)x++;const k="`".repeat(x),_=m.indexOf(
k,y+x);if(_>=0){g+=m.slice(y,_+x),y=_+x;continue}g+=k,y+=x;continue}if(m[y]==="["&&m[y+1]==="^"){const x=m.
slice(y).match(/^\[\^([^\s\]]+)\]/);if(x&&n.has(x[1])&&m[y+x[0].length]!==":"){const k=r(x[1]);g+=`<\
sup class="footnote-ref">[${k}]</sup>`,y+=x[0].length;continue}}g+=m[y],y++}c.push(g)}for(const m of n.
keys())r(m);const u=Array.from(o.entries()).sort((m,b)=>m[1]-b[1]).map(([m,b])=>({id:m,num:b,text:n.
get(m)}));return{text:c.join(`
`),footnotes:u}}l(extractMarkdownFootnotes,"extractMarkdownFootnotes");const messageMeta={};let markdownLibraryFallbackReported=!1;
function sanitizeMarkdownHtml(e,t={}){const n=String(e||"");if(!window.marked||typeof window.marked.
parse!="function"||!window.DOMPurify||typeof window.DOMPurify.sanitize!="function")return markdownLibraryFallbackReported||
(markdownLibraryFallbackReported=!0,console.error("Markdown sanitizer is unavailable; rendering esca\
ped plain text.")),escapeHtml(n).replace(/\n/g,"<br>");const i=protectMathSegments(n);if(t.inline===
!0&&typeof window.marked.parseInline=="function")return window.DOMPurify.sanitize(restoreMathSegments(
window.marked.parseInline(i.text),i.blocks,t));const o=extractMarkdownFootnotes(i.text);markdownOpenFenceBody=
/<\/svg/i.test(n)||/(?:^|\n)[ \t]*(?:`{3,}|~{3,})\s*(?:mathcalc|math[_-]calc)\b/i.test(n)?findOpenMarkdownFenceBody(
n):null;let r="";try{r=window.marked.parse(o.text)}finally{markdownOpenFenceBody=null}if(o.footnotes.
length>0){const d=o.footnotes.map(u=>`<li>${typeof window.marked.parseInline=="function"?window.marked.
parseInline(u.text):window.marked.parse(u.text)}</li>`).join("");r+=`<section class="footnotes"><hr>\
<ol>${d}</ol></section>`}const c=restoreMathSegments(r,i.blocks,t);return window.DOMPurify.sanitize(
c)}l(sanitizeMarkdownHtml,"sanitizeMarkdownHtml");let markdownOpenFenceBody=null;function findOpenMarkdownFenceBody(e){
const t=String(e||"").split(/\r?\n/);let n=null,i=[];for(const a of t){if(!n){const r=a.match(/^\s*(`{3,}|~{3,})(.*)$/);
r&&!(r[1][0]==="`"&&r[2].includes("`"))&&(n=r[1],i=[]);continue}const o=a.trim();if(o.length>=n.length&&
o[0]===n[0]&&/^(`+|~+)$/.test(o)){n=null;continue}i.push(a)}return n?i.join(`
`):null}l(findOpenMarkdownFenceBody,"findOpenMarkdownFenceBody");const SVG_CODE_RENDER_MAX_CHARS=3e5;
function getRenderableSvgCode(e,t){const n=String(e||"").trim().toLowerCase();if(n!=="svg"&&n!=="xml"&&
n!=="image/svg+xml"&&n!=="mathsvg")return"";const i=String(t||"").trim();if(!i||i.length>SVG_CODE_RENDER_MAX_CHARS)
return"";const a=i.replace(/^(?:<\?xml[\s\S]*?\?>\s*|<!--[\s\S]*?-->\s*|<!DOCTYPE[^>]*>\s*)*/i,"");return!/^<svg[\s>]/i.
test(a)||!/<\/svg\s*>$/i.test(a)||markdownOpenFenceBody!==null&&markdownOpenFenceBody.replace(/\s+/g,
"")===i.replace(/\s+/g,"")?"":i}l(getRenderableSvgCode,"getRenderableSvgCode");
