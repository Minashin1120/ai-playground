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
-6"),g=t.includes("grok-4.6"),v=t.includes("grok-4.3")||t.includes("grok-4.5")||g||t.includes("grok-\
4.20-0309-reasoning")||t.includes("grok-build")||t.includes("multi-agent")||t.includes("gpt-5")||b||
t.includes("o1")||t.includes("o3"),x=t.includes("grok-4.3")||t.includes("grok-build")||t.includes("g\
pt-5")||t==="gpt-6-sol"||t==="gpt-6-luna"||t==="gpt-6.1-terra"||i;v&&d("medium"),x&&d("none"),(m||b||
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
null,n=null){var v,x,k;if(!t||!t.models)return"";const i=n||new Date().toISOString().slice(0,10),a=String(
(e==null?void 0:e.apiId)||(e==null?void 0:e.id)||"").trim(),o=String((e==null?void 0:e.id)||"").trim(),
r=typeof costRate=="function"?costRate(t,a,i)||costRate(t,o,i):null;if(!r)return"Cache: \u2014";const c=((v=
t.aliases)==null?void 0:v[a])||a,d=t.models[c]||t.models[((x=t.aliases)==null?void 0:x[o])||o]||r,u=[],
m=(k=r.text_input)!=null?k:r.input;if(r.cached_input!=null){let _=`Read ${formatCacheUsdPerMillion(r.
cached_input)}/1M`;r.long_cached_input!=null&&r.threshold!=null?_+=` (>${Math.round(r.threshold/1e3)}\
k ${formatCacheUsdPerMillion(r.long_cached_input)})`:r.max_cached_input!=null&&r.max_cached_input>r.
cached_input&&(_+=` (Peak ${formatCacheUsdPerMillion(r.max_cached_input)})`),u.push(_)}const b=r.cache_write_multipliers,
g=["5m","30m","1h","12h"];if(b&&typeof b=="object"&&m!=null){const _=g.filter(C=>b[C]!=null).map(C=>`${C}\
 ${formatCacheUsdPerMillion(m*b[C])}`);_.length&&u.push(`Write ${_.join(" / ")}/1M`)}else{const _=(d.
changes||[]).find(C=>C&&C.from>i&&C.cache_write_multipliers);if(_&&m!=null){const C=g.filter(A=>_.cache_write_multipliers[A]!=
null).map(A=>`${A} ${formatCacheUsdPerMillion(m*_.cache_write_multipliers[A])}`);C.length&&u.push(`W\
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
provider:m})=>{const b=document.createElement("button"),g=String(d.apiId||d.id||"").trim(),v=d.agenticView?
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
                                    ${v}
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
now(),m=160,b=l(g=>{const v=Math.min(1,(g-u)/m),x=1-Math.pow(1-v,3);e.scrollTop=c+d*x,v<1?modelListScrollFrame=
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
"active")})}),document.addEventListener("DOMContentLoaded",()=>{var Di,Hi;initThemeFromServer(),applyLiquidGlassMode(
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
"info",!1));const y=get("enable-batch-mode");y&&y.checked&&(y.checked=!1),typeof updateBatchUi=="fun\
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
getBoundingClientRect(),y=f.getBoundingClientRect(),w=y.left+y.width/2-(h.left+h.width/2),S=y.top+y.
height/2-(h.top+h.height/2);c.style.transform=`translate(${w}px, ${S}px) scale(0.1)`,c.style.opacity=
"0",setTimeout(()=>{f.classList.add("pulse-target"),setTimeout(()=>f.classList.remove("pulse-target"),
2e3),c.remove()},800)}else c.style.opacity="0",setTimeout(()=>c.remove(),1e3)}},3e3);function d(){const f=get(
"gpt-image-options");if(!f)return;isGptImageModel()?f.classList.remove("hidden"):f.classList.add("hi\
dden");const y=(get("model-select").value||"").toLowerCase().includes("gpt-image-2.6"),w=get("gpt-im\
age-format");get("gpt-image-complexity-wrap")&&get("gpt-image-complexity-wrap").classList.toggle("hi\
dden",!y),w&&(Array.from(w.options).forEach(P=>{P.hasAttribute("data-gpt-image-26")&&(P.hidden=!y)}),
!y&&w.value==="gif"&&(w.value="jpeg"));const S=y&&w&&w.value==="gif",L=get("gpt-image-compression-wr\
ap");w&&L&&(w.value==="png"||w.value==="gif"?L.classList.add("hidden"):L.classList.remove("hidden")),
get("gpt-image-gif-wrap")&&get("gpt-image-gif-wrap").classList.toggle("hidden",!S)}l(d,"updateGptIma\
geUi");function u(){var I;const f=get("gemini-image-options");if(!f)return;f.classList.toggle("hidde\
n",!isGeminiImageModel());const h=(((I=get("model-select"))==null?void 0:I.value)||"").toLowerCase(),
y=h.includes("gemini-3.1-flash-lite-image"),w=h==="gemini-nano-banana-3",S=w||h==="gemini-nano-banan\
a-2.1"||h.includes("gemini-3.1-flash-image")&&!y,L=l(F=>{var at,Lt,Xt,Wt,Yt,Ee;const H=l(Se=>get(`${F}\
gemini-image-${Se}`),"g"),V=w&&H("task")?H("task").value:"auto",ee=w&&V==="upscale",X=w&&V==="svg_la\
yering",J=w&&["segmentation","layer_decomposition","instance_segmentation","depth_map","normal_map"].
includes(V),ie=J&&V==="segmentation",Y=J&&V==="layer_decomposition",he=J&&!ie&&!Y,le=w&&!ee&&!X&&H("\
background")?H("background").value:"auto",be=w&&!ee&&!X&&H("size")&&H("size").value==="custom";(at=H(
"task-wrap"))==null||at.classList.toggle("hidden",!w),(Lt=H("aspect-wrap"))==null||Lt.classList.toggle(
"hidden",ee||be),(Xt=H("custom-wrap"))==null||Xt.classList.toggle("hidden",!be),(Wt=H("background-wr\
ap"))==null||Wt.classList.toggle("hidden",!w||ee||X||J),(Yt=H("format-wrap"))==null||Yt.classList.toggle(
"hidden",!w||X||J),(Ee=H("person-wrap"))==null||Ee.classList.toggle("hidden",!w||ee||X);const ye=H("\
size");ye&&(Array.from(ye.options).forEach(Se=>{Se.disabled=y?Se.value!=="1K":ee?Se.value==="1K"||Se.
value==="custom":!w&&(Se.value==="8K"||Se.value==="custom"),Se.hasAttribute("data-nb3-only")&&(Se.hidden=
!w)}),y&&ye.value!=="1K"?ye.value="1K":ee&&(ye.value==="1K"||ye.value==="custom")?ye.value="2K":!w&&
(ye.value==="8K"||ye.value==="custom")&&(ye.value="4K"));const Re=H("format");if(Re){const Se=w&&le===
"transparent";Array.from(Re.options).forEach(Xe=>{Xe.value==="image/jpeg"&&(Xe.disabled=Se)}),Se&&Re.
value==="image/jpeg"&&(Re.value="image/png")}const Je=H("search-wrap");Je&&Je.classList.toggle("hidd\
en",!S||ee||X||J);const Ze=H("image-search");return Ze&&(Ze.disabled=!S||ee||X||J,Ze.disabled&&(Ze.checked=
!1)),{up:ee,svg:X,custom:be,preset:J,segment:ie,layer:Y,perception:he}},"syncPair"),P=L("");L("modal\
-");const M=get("gemini-image-note");if(M&&(M.textContent=P.up?"\u203B Direct Upsampling: 1\u301C14\u679A\u306E\u753B\u50CF\u306E\u307F\u5165\u529B\uFF08\u6307\u793A\
\u6587\u4E0D\u8981 / 8K\u306F2K\u4EE5\u4E0A\u306E\u5165\u529B\u304C\u5FC5\u8981 / \u30A2\u30B9\u30DA\u30AF\u30C8\u6BD4\u7DAD\u6301\uFF09":
P.svg?"\u203B Layered SVG: \u7DE8\u96C6\u53EF\u80FD\u306ASVG\u3068PNG\u30D7\u30EC\u30D3\u30E5\u30FC\u3092\u540C\u6642\u751F\u6210\uFF08\u5358\u4E00\u30BF\u30FC\u30F3\u30FB\u691C\u7D22\u7121\u52B9\uFF09":
P.segment?"\u203B Object cutout: \u900F\u904EPNG\u3067\u5207\u308A\u629C\u304D\uFF08\u5BFE\u8C61\u306F\u30D7\u30ED\u30F3\u30D7\u30C8\u3067\u6307\u5B9A / \u81EA\u52D5\u3067PNG\u30FB\u900F\u904E\uFF09":
P.layer?"\u203B Layer decomposition: 3\u301C6\u679A\u306E\u900F\u904EPNG\u30EC\u30A4\u30E4\u30FC\uFF08\u80CC\u666F\u3092\u81EA\u52D5\u751F\u6210 / \u81EA\u52D5\u3067PNG\uFF09":
P.perception?"\u203B Dense Visual Perception: PNG\u30DE\u30C3\u30D7\u3092\u751F\u6210\uFF08\u5BFE\u8C61\u306F\u30D7\u30ED\u30F3\u30D7\u30C8\u3067\u6307\u5B9A / \u81EA\u52D5\u3067PNG\uFF09":
P.custom?"\u203B Custom WxH: 16\u301C2048px / 0.26\u301C4.2MP / \u30A2\u30B9\u30DA\u30AF\u30C8\u6BD41:8\u301C8:1\uFF08Aspect\u3068\u306F\u4F75\u7528\u4E0D\u53EF\uFF09":
w?"\u203B Nano Banana 3: 1K\u301C8K\u30FB\u30AB\u30B9\u30BF\u30E0WxH\u30FB\u900F\u904EPNG\u30FB\u30EC\u30A4\u30E4\u30FC\u5206\u89E3\u30FB\u30DE\u30B9\u30AF\u7DE8\u96C6\u30FB\u52D5\u753B\u5165\u529B\u30FBImage\u691C\u7D22\u5BFE\u5FDC":
S?"\u203B Nano Banana: Image\u691C\u7D22\u30B0\u30E9\u30A6\u30F3\u30C7\u30A3\u30F3\u30B0\u5BFE\u5FDC":
"\u203B Nano Banana \u7CFB\u306E\u307F\u6709\u52B9"),w){const F=P.up||P.svg||P.preset,H=get("enable-\
search"),V=get("search-container");H&&(F&&(H.checked=!1),H.disabled=F),V&&(V.classList.toggle("opaci\
ty-50",F),V.classList.toggle("pointer-events-none",F));const ee=get("mask-btn");if(ee){const X=isNanoBanana3MaskEnabled();
ee.classList.toggle("hidden",!X),!X&&currentMaskImage&&(currentMaskImage=null,updateMaskPreview())}}
typeof updateIdeogramPromptInputUi=="function"&&updateIdeogramPromptInputUi()}l(u,"updateGeminiImage\
Ui");function m(){const f=get("grok-image-options");if(!f)return;const h=(get("model-select").value||
"").toLowerCase(),y=isGrokImageModel(),w=h==="grok-imagine-image-quality"||h==="grok-imagine-image-2\
.0",S=h==="grok-imagine-image-2.0";if(y){f.classList.remove("hidden");const P=get("grok-image-resolu\
tion")?get("grok-image-resolution").parentElement:null;P&&P.classList.toggle("hidden",!w);const M=get(
"grok-image-quality")?get("grok-image-quality").parentElement:null;M&&M.classList.toggle("hidden",!S)}else
f.classList.add("hidden");if(get("modal-grok-image-options")){const P=get("modal-grok-image-resoluti\
on")?get("modal-grok-image-resolution").parentElement:null;P&&P.classList.toggle("hidden",!w);const M=get(
"modal-grok-image-quality")?get("modal-grok-image-quality").parentElement:null;M&&M.classList.toggle(
"hidden",!S)}}l(m,"updateGrokImageUi");function b(f,h){const y=get(f);y&&y.classList.toggle("hidden",
!h);const w=get("enable-compress"),S=w?w.closest("label"):null;if(w&&S){const P=isLocalUpscalerModel();
S.classList.toggle("opacity-50",P),S.classList.toggle("pointer-events-none",P)}const L=get("prompt-i\
nput");L&&h&&!L.disabled&&(L.placeholder="\u753B\u50CF\u3092\u6DFB\u4ED8\u3057\u3066\u9001\u4FE1\uFF08\u30E1\u30E2\u306F\u4EFB\u610F\u30FB\u7AEF\u672B\u5185\u3067\u30ED\u30FC\u30AB\u30EB\u51E6\u7406\uFF09")}
l(b,"syncLocalUpscalerPanelState");function g(){const f=isWaifu2xModel();if(b("waifu2x-options",f),!f)
return;const h=get("waifu2x-arch"),y=get("waifu2x-style"),w=get("waifu2x-scale"),S=get("waifu2x-nois\
e"),L=h&&h.value==="cunet";y&&(Array.from(y.options||[]).forEach(I=>{I.disabled=L&&I.value!=="art"}),
L&&y.value!=="art"&&(y.value="art")),w&&(Array.from(w.options||[]).forEach(I=>{I.disabled=L&&I.value===
"4"}),L&&w.value==="4"&&(w.value="2"));const P=w&&w.value==="1";S&&(Array.from(S.options||[]).forEach(
I=>{I.disabled=P&&I.value==="-1"}),P&&S.value==="-1"&&(S.value="1")),[h,y,w,S].forEach(I=>{I&&I.dataset.
waifu2xBound!=="1"&&(I.dataset.waifu2xBound="1",I.addEventListener("change",g))});const M=get("waifu\
2x-clear-cache-btn");M&&M.dataset.waifu2xBound!=="1"&&(M.dataset.waifu2xBound="1",M.addEventListener(
"click",async()=>{try{await(await ensureWaifu2xLoaded()).clearModelCache(),showToast("Waifu2x \u30E2\u30C7\u30EB\u30AD\u30E3\u30C3\
\u30B7\u30E5\u3092\u524A\u9664\u3057\u307E\u3057\u305F","success")}catch(I){showToast(I&&I.message||
"\u30AD\u30E3\u30C3\u30B7\u30E5\u524A\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",!0)}}))}
l(g,"updateWaifu2xUi");function v(){const f=isRealEsrganModel();if(b("realesrgan-options",f),!f)return;
const h=get("realesrgan-model"),y=get("realesrgan-outscale"),w=get("realesrgan-denoise"),S=!h||h.value===
"realesr-general-x4v3";if(w){w.disabled=!S;const P=w.parentElement;P&&P.classList.toggle("opacity-50",
!S)}[h,y,w].forEach(P=>{P&&P.dataset.realesrganBound!=="1"&&(P.dataset.realesrganBound="1",P.addEventListener(
"change",v))});const L=get("realesrgan-clear-cache-btn");L&&L.dataset.realesrganBound!=="1"&&(L.dataset.
realesrganBound="1",L.addEventListener("click",async()=>{try{await(await ensureRealEsrganLoaded()).clearModelCache(),
showToast("Real-ESRGAN \u30E2\u30C7\u30EB\u30AD\u30E3\u30C3\u30B7\u30E5\u3092\u524A\u9664\u3057\u307E\u3057\u305F",
"success")}catch(P){showToast(P&&P.message||"\u30AD\u30E3\u30C3\u30B7\u30E5\u524A\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}}))}l(v,"updateRealEsrganUi");function x(){var V,ee,X;const f=get("ideogram-image-option\
s"),h=get("modal-ideogram-image-options"),y=get("model-select")&&get("model-select").value||"",w=isIdeogramModel(
y),S=ideogramModelTraits(y),L={resolution:S.resolution,quality:S.quality,speed:S.speed,style:S.style,
negative:S.negative};if(f&&f.classList.toggle("hidden",!w),h&&h.classList.toggle("hidden",!w),updateIdeogramPromptInputUi(),
!w)return;const P=((V=get("ideogram-image-operation"))==null?void 0:V.value)==="remove_background",M=((ee=
get("ideogram-image-operation"))==null?void 0:ee.value)==="remove_object";IDEOGRAM_IMAGE_FIELDS.forEach(
J=>{const ie=J==="operation"||M&&J==="seed"||!(P||M)&&L[J]!==!1;["ideogram-image-","modal-ideogram-i\
mage-"].forEach(Y=>{const he=get(Y+J);!he||!he.parentElement||he.parentElement.classList.toggle("hid\
den",!ie)})}),["ideogram-image-style","modal-ideogram-image-style"].forEach(J=>{const ie=get(J);if(!ie)
return;const Y=S.styleOptions.join("|");if(ie.dataset.options!==Y){const he=ie.value;ie.innerHTML=S.
styleOptions.map(le=>`<option value="${le}">${le==="auto"?"Auto":le}</option>`).join(""),ie.dataset.
options=Y,ie.value=S.styleOptions.includes(he)?he:"auto"}});const I=String(((X=get("ideogram-image-q\
uality"))==null?void 0:X.value)||"").toLowerCase(),F=!!S.resolution4k&&I!=="very_low";["ideogram-ima\
ge-resolution","modal-ideogram-image-resolution"].forEach(J=>{const ie=get(J);if(!ie)return;const Y=Array.
from(ie.options||[]).find(he=>he.value==="4k");Y&&(Y.disabled=!F),!F&&ie.value==="4k"&&(ie.value="2k")});
const H=get("ideogram-image-note");H&&(H.textContent=P?"\u203B \u80CC\u666F\u3092\u524A\u9664: \u753B\u50CF1\u679A / 25MB\u307E\u3067 / PNG\u30FBJPEG\u30FBWEBP\u3002\u6DFB\u4ED8\u304C\u306A\u3044\
\u5834\u5408\u306F\u8868\u793A\u4E2D\u306E\u30D6\u30E9\u30F3\u30C1\u306E\u6700\u5F8C\u306E\u753B\u50CF\u3002\u9001\u4FE1\u30DC\u30BF\u30F3\u3060\u3051\u3067\u5B9F\u884C\u3057\u3001\u900F\u904EPNG\u3067\u51FA\u529B":
M?"\u203B Object Remover: \u753B\u50CF1\u679A + \u540C\u3058\u30B5\u30A4\u30BA\u306E\u767D\u9ED2\u30DE\u30B9\u30AF\u753B\u50CF\u304C\u5FC5\u8981\u3067\u3059\u3002\u30DE\u30B9\u30AF\u306E\u767D\u3044\u90E8\u5206\u3092\u524A\u9664\u3057\u307E\u3059":
y.toLowerCase()==="ideogram-4.6"?"\u203B Ideogram 4.6: 4K\u51FA\u529B\u5BFE\u5FDC\uFF08Very low\u306F2K\u307E\u3067\uFF09\u3002\u753B\u50CF\u3042\u308A\u30FBAspect\u304CAuto\u306E\u3068\u304D\u306F Precise\
 Edit\uFF08\u5143\u753B\u50CF\u3068\u540C\u30B5\u30A4\u30BA\uFF09\u3001Aspect\u6307\u5B9A\u6642\u306F\u751F\u6210API\uFF08images\uFF09\u3067\u30EA\u30B5\u30A4\u30BA\u7DE8\u96C6":
S.edit?"\u203B Ideogram 4.5: \u753B\u50CF\u3042\u308A\u30FBAspect\u304CAuto\u306E\u3068\u304D\u306F Precise Edit\uFF08\u5143\u753B\u50CF\u3068\u540C\u30B5\u30A4\u30BA\uFF09\u3001Aspect\u6307\u5B9A\u6642\u306F\u751F\u6210API\uFF08images\uFF09\u3067\u30EA\u30B5\u30A4\u30BA\u7DE8\u96C6":
"\u203B Ideogram: \u30C6\u30AD\u30B9\u30C8\u304B\u3089\u306E\u751F\u6210\u306E\u307F\uFF08\u753B\u50CF\u7DE8\u96C6\u306F Ideogram 4.6 / 4.5 \u306E\u307F\uFF09")}
l(x,"updateIdeogramImageUi"),["ideogram-image-operation","modal-ideogram-image-operation","ideogram-\
image-quality","modal-ideogram-image-quality"].forEach(f=>{var h;(h=get(f))==null||h.addEventListener(
"change",()=>{const y=f.startsWith("modal-")?f.slice(6):`modal-${f}`,w=get(y);w&&(w.value=get(f).value),
x(),f.endsWith("operation")&&U()})});function k(){var w;const f=get("grok-video-options");if(!f)return;
const h=String(((w=get("model-select"))==null?void 0:w.value)||"").toLowerCase();isGrokVideoModel()?
f.classList.remove("hidden"):f.classList.add("hidden");const y=get("grok-video-resolution");if(y){const S=Array.
from(y.options).find(P=>P.value==="1080p"),L=["grok-imagine-video-1.5","grok-imagine-video-1.5-lite"].
includes(h);S&&(S.disabled=!L),!L&&y.value==="1080p"&&(y.value="720p")}}l(k,"updateGrokVideoUi");function _(){
var S;const f=get("gemini-video-options");if(!f)return;const h=String(((S=get("model-select"))==null?
void 0:S.value)||"").toLowerCase();isGeminiVideoModel()?f.classList.remove("hidden"):f.classList.add(
"hidden");const y=get("gemini-video-resolution");if(y){const L=Array.from(y.options).find(M=>M.value===
"4K"),P=h==="veo-3.1-lite-generate-preview"||h==="veo-3.1-fast-generate-preview"||h==="gemini-omni-f\
lash";L&&(L.disabled=P),P&&y.value==="4K"&&(y.value="1080p")}const w=get("gemini-video-duration-wrap");
w&&w.classList.toggle("hidden",h==="gemini-omni-1.1-flash")}l(_,"updateGeminiVideoUi");function C(){
window.AudioSettingsPopover&&window.AudioSettingsPopover.updateSummary()}l(C,"updateGeminiMusicUi");
function A(){var P;const f=get("xai-chat-options");if(!f)return;const h=String(((P=get("model-select"))==
null?void 0:P.value)||"").toLowerCase(),y=h.startsWith("grok-")&&!isGrokImageModel(h)&&!isGrokVideoModel(
h)&&!h.includes("voice");f.classList.toggle("hidden",!y);const w=get("xai-logprobs"),S=get("xai-top-\
logprobs"),L=h.includes("grok-4.20");w&&(w.disabled=L,L&&(w.checked=!1)),S&&(S.disabled=L,L&&(S.value=
""))}l(A,"updateXaiChatUi");function O(){const f=isMistralOcrModel(),h=get("mistral-ocr-options");h&&
h.classList.toggle("hidden",!f);const y=get("modal-mistral-ocr-options");y&&y.classList.toggle("hidd\
en",!f),["canvas-mode-container","coding-mode-container","browser-fast-mode-container"].forEach(w=>{
const S=get(w);S&&(S.classList.toggle("opacity-50",f),S.classList.toggle("pointer-events-none",f))}),
f&&(canvasModeEnabled&&syncCanvasModeUi(!1,{persist:!1}),codingModeEnabled&&syncCodingModeUi(!1,{persist:!1}),
typeof browserFastModeEnabled!="undefined"&&browserFastModeEnabled&&setBrowserFastModeEnabled(!1))}l(
O,"updateMistralOcrUi");function R(){const f=get("image-input-limits");if(!f)return;const h=(get("mo\
del-select").value||"").toLowerCase();let y="",w=!1;if(h.includes("gpt-image"))w=!0,y=['<div class="\
font-bold text-gray-300 mb-1">GPT-Image \u5165\u529B\u5236\u9650</div>',"<div>\u6700\u5927 16 \u679A / \u753B\u50CF1\u679A\u3042\u305F\u308A 50MB\
 \u672A\u6E80 / PNG\u30FBJPG\u30FBWEBP</div>","<div>\u30DE\u30B9\u30AF\u4F7F\u7528\u6642: PNG\u306E\u307F\u30014MB\u672A\u6E80\u3001\u5143\u753B\u50CF\u3068\u540C\u30B5\u30A4\u30BA</div>"].
join("");else if(h==="deepseek-v4.1-flash"||h==="deepseek-v4-flash-vision-exp")w=!0,y=['<div class="\
font-bold text-gray-300 mb-1">DeepSeek V4.1 Flash \u5165\u529B\u5236\u9650</div>',"<div>JPEG\u30FBPNG\u30FBGIF\
\u30FBWebP / \u753B\u50CF1\u679A\u3042\u305F\u308A\u6700\u592732MB / \u30EA\u30AF\u30A8\u30B9\u30C8\u5408\u8A0848MB</div>",
"<div>\u753B\u50CF\u306F\u7D04800\xD7800\u76F8\u5F53\u3078\u81EA\u52D5\u30EA\u30B5\u30A4\u30BA\uFF081\u679A\u3042\u305F\u308A\u6700\u5927384\u30C8\u30FC\u30AF\u30F3\uFF09</div>"].
join("");else if(!h.includes("deepseek"))if(isGeminiImageModelKey(h))w=!0,h.includes("gemini-3.1-fla\
sh-lite-image")?y=['<div class="font-bold text-gray-300 mb-1">Nano Banana 2 Lite \u5165\u529B\u76EE\u5B89</div>',
"<div>\u753B\u50CF\u751F\u6210\u30FB\u7DE8\u96C6 / 1K\u51FA\u529B / \u6700\u592714\u679A\u306E\u53C2\u7167\u753B\u50CF\u306B\u5BFE\u5FDC</div>",
"<div>\u8907\u6570\u53C2\u7167\u3084\u9023\u7D9A\u7DE8\u96C6\u3088\u308A\u3001\u4F4E\u9045\u5EF6\u30FB\u5927\u91CF\u751F\u6210\u5411\u3051\u3067\u3059</div>"].
join(""):h==="gemini-nano-banana-3"?y=['<div class="font-bold text-gray-300 mb-1">Nano Banana 3 \u5165\u529B\u76EE\u5B89\
</div>',"<div>\u753B\u50CF\u751F\u6210\u30FB\u7DE8\u96C6 / 1K\u30FB2K\u30FB4K\u30FB8K\u30FB\u30AB\u30B9\u30BF\u30E0WxH\u51FA\u529B / \u6700\u592714\u679A\u306E\u53C2\u7167\u753B\u50CF\u30FB\u52D5\u753B\u30FBPDF\u5165\u529B\u306B\u5BFE\u5FDC</div>",
"<div>\u900F\u904EPNG\u30FB\u30EC\u30A4\u30E4\u30FC\u5206\u89E3\u30FB\u30AA\u30D6\u30B8\u30A7\u30AF\u30C8\u5207\u308A\u629C\u304D\u30FBDirect Upsampling\u30FBLayered SVG\u30FB\u30DE\u30B9\u30AF\u7DE8\u96C6\u30FBImage\u691C\u7D22\u306B\u5BFE\u5FDC\u3057\u307E\u3059</div>",
"<div>Task\u304B\u3089\u7269\u4F53\u5207\u308A\u629C\u304D\u30FB\u30EC\u30A4\u30E4\u30FC\u5206\u89E3\u30FB\u30A4\u30F3\u30B9\u30BF\u30F3\u30B9\u5206\u5272\u30FB\u6DF1\u5EA6\u30DE\u30C3\u30D7\u30FB\u6CD5\u7DDA\u30DE\u30C3\u30D7\u3092\u9078\u629E\u3067\u304D\u307E\u3059\uFF08\u5BFE\u8C61\u306F\u30D7\u30ED\u30F3\u30D7\u30C8\u3067\u6307\u5B9A\uFF09</div>"].
join(""):h==="gemini-nano-banana-2.1"?y=['<div class="font-bold text-gray-300 mb-1">Nano Banana 2.1 \
\u5165\u529B\u76EE\u5B89</div>',"<div>\u753B\u50CF\u751F\u6210\u30FB\u7DE8\u96C6 / 1K\u30FB2K\u30FB4K\u51FA\u529B / \u6700\u592714\u679A\u306E\u53C2\u7167\u753B\u50CF\u306B\u5BFE\u5FDC</div>",
"<div>\u52D5\u753B\u3092\u53C2\u8003\u306B\u3057\u305F\u753B\u50CF\u751F\u6210\u306B\u3082\u5BFE\u5FDC\u3057\u307E\u3059</div>"].
join(""):h.includes("gemini-3.1-flash-image")?y=['<div class="font-bold text-gray-300 mb-1">Nano Ban\
ana 2 \u5165\u529B\u76EE\u5B89</div>',"<div>\u753B\u50CF\u5165\u529B\u306F\u6700\u59273\u679A\u7A0B\u5EA6\u3092\u63A8\u5968\uFF08Gemini 3.1 Flash Image\uFF09</div>"].
join(""):h.includes("gemini-2.5")&&h.includes("image")?y=['<div class="font-bold text-gray-300 mb-1"\
>Nano Banana \u5165\u529B\u76EE\u5B89</div>',"<div>\u753B\u50CF\u5165\u529B\u306F\u6700\u59273\u679A\u307E\u3067\u304C\u63A8\u5968</div>"].
join(""):y=['<div class="font-bold text-gray-300 mb-1">Nano Banana Pro \u5165\u529B\u76EE\u5B89</div>',
"<div>\u9AD8\u7CBE\u5EA6\u306F\u6700\u59275\u679A / \u5408\u8A0814\u679A\u307E\u3067\u5BFE\u5FDC</div>"].
join("");else if(isMistralOcrModel(h))w=!0,y=['<div class="font-bold text-gray-300 mb-1">Mistral OCR\
 4 \u5165\u529B</div>',"<div>PDF / PNG / JPEG / TIFF / BMP / GIF / WEBP / DOCX / PPTX\u3001\u307E\u305F\u306F\u516C\u958BURL</div>",
"<div>\u6700\u5927 512MB / \u4F1A\u8A71\u5C65\u6B74\u306F\u9001\u4FE1\u3057\u307E\u305B\u3093 / \u30C1\u30E3\u30C3\u30C8\u88DC\u5B8C\u30FBSearch\u30FBPython\u30FBCanvas \u975E\u5BFE\u5FDC</div>"].
join("");else if(h.includes("grok"))w=!0,y=['<div class="font-bold text-gray-300 mb-1">Grok \u753B\u50CF\u5165\u529B\u5236\u9650</\
div>',"<div>\u6700\u5927 20MiB / PNG\u30FBJPG \u306E\u307F / \u679A\u6570\u5236\u9650\u306A\u3057</div>"].
join("");else if(isIdeogramModel(h)){w=!0;const S=h.toLowerCase()==="ideogram-4.6"?"Ideogram 4.6 \u5165\u529B\u5236\
\u9650":"Ideogram 4.5 \u5165\u529B\u5236\u9650";y=ideogramModelTraits(h).edit?[`<div class="font-bol\
d text-gray-300 mb-1">${S}</div>`,"<div>\u7DE8\u96C6\u3059\u308B\u753B\u50CF1\u679A + \u53C2\u8003\u753B\u50CF\u306F\u6700\u59274\u679A / 1\u679A\u3042\u305F\u308A25MB\u307E\u3067 / PNG\u30FBJPEG\u30FBWEBP</div>",
"<div>\u753B\u50CF\u304C\u306A\u3044\u5834\u5408\u306F\u76F4\u524D\u306E\u753B\u50CF\u3092\u7DE8\u96C6\u3057\u307E\u3059\u3002\u80CC\u666F\u524A\u9664\u3068 Object Remover \u3082\u5229\u7528\u3067\u304D\u307E\u3059</div>"].
join(""):['<div class="font-bold text-gray-300 mb-1">Ideogram \u5165\u529B</div>',"<div>\u751F\u6210\u30FB\u7DE8\u96C6\u3067\u306F\u753B\u50CF\u5165\u529B\u306F\
 Ideogram 4.6 / 4.5 \u306E\u307F\u3002\u80CC\u666F\u524A\u9664\u3068 Object Remover \u306F\u5168\u30E2\u30C7\u30EB\u3067\u5229\u7528\u3067\u304D\u307E\u3059</div>"].
join("")}else h.includes("grok")&&h.includes("video")&&(w=!0,y=['<div class="font-bold text-gray-300\
 mb-1">Grok \u52D5\u753B\u751F\u6210\u5236\u9650</div>',"<div>Duration: 1-15s / Resolution: 720p, 48\
0p</div>","<div>\u753B\u50CF\u304B\u3089\u306E\u52D5\u753B\u751F\u6210\u306B\u5BFE\u5FDC (PNG\u30FBJPG)</div>"].
join(""));w?(f.innerHTML=y,f.classList.remove("hidden")):(f.classList.add("hidden"),f.innerHTML="")}
l(R,"updateImageInputLimits");function U(){const f=get("enable-sys-prompt"),h=!!(f&&f.disabled),y=!!(f&&
f.checked);j(),typeof updateUploadMainBadges=="function"&&updateUploadMainBadges(),f&&(f.disabled?!h&&
y?f.dataset.restoreChecked="1":h||delete f.dataset.restoreChecked:(h&&f.dataset.restoreChecked==="1"&&
(f.checked=!0),delete f.dataset.restoreChecked))}l(U,"toggleOptions"),window.toggleOptions=U;function E(f){
const h=get("thinking-options"),y=get("thinking-level"),w=get("reasoning-effort"),S=get("enable-thin\
king"),L=get("thinking-budget-label"),P=get("thinking-budget"),M=f==="effort";if(h&&(h.dataset.thinkingMode=
M?"effort":"thinking"),y&&y.classList.toggle("hidden",M),w&&w.classList.toggle("hidden",!M),L&&L.classList.
toggle("hidden",M),P&&P.classList.toggle("hidden",M),!!S)if(M){S.dataset.thinkingChecked===void 0&&(S.
dataset.thinkingChecked=S.checked?"1":"0");const I=w?Array.from(w.options).find(H=>H.value==="none"):
null,F=!!(I&&!I.disabled&&!I.classList.contains("hidden"));S.checked=F?!!(w&&String(w.value||"").toLowerCase()!==
"none"):!0,S.disabled=!F}else S.dataset.thinkingChecked!==void 0&&(S.checked=S.dataset.thinkingChecked===
"1",delete S.dataset.thinkingChecked)}l(E,"setComposerThinkingMode");function j(){const f=get("model\
-select");if(!f)return;const h=f.value,y=String(h||"").toLowerCase(),w=y.includes("deepseek"),S=y.startsWith(
"glm-"),L=get("thinking-options"),P=get("reasoning-effort-container"),M=get("enable-thinking"),I=get(
"thinking-level"),F=get("thinking-budget"),H=get("enable-search"),V=get("search-container"),ee=get("\
url-context-container"),X=get("enable-maps"),J=get("maps-grounding-container"),ie=get("enable-sys-pr\
ompt"),Y=get("sys-prompt-option"),he=get("enable-python"),le=get("python-container"),be=get("prompt-\
cache-container"),ye=get("enable-prompt-cache"),Re=h==="gpt-5-search-api",Je=h.includes("tts"),Ze=isMistralOcrModel(
h),at=y.includes("gemini-3.1-flash-lite-image"),Lt=y==="gemini-nano-banana-3",Xt=y==="gemini-nano-ba\
nana-2.1",Wt=y.includes("gemini-3.1-flash-image")&&!at||Xt||Lt,Yt=isClaudeModelKey(h),Ee=y==="gemini\
-3.8-flash-cyber",Se=isLlmModel()&&!w&&!Je&&!y.includes("realtime")&&!y.includes("native-audio")&&!y.
includes("live"),Xe=get("prompt-cache-label");be&&(Se?(be.classList.remove("hidden","opacity-50","po\
inter-events-none"),Xe&&Xe.classList.remove("pointer-events-none"),ye&&(ye.disabled=!1)):(ye&&(ye.checked=
!1,ye.disabled=!0),be.classList.remove("pointer-events-none"),be.classList.add("opacity-50"),Xe&&Xe.
classList.add("pointer-events-none"))),updatePromptCacheUi(),typeof window.evaluateAutoPromptCache==
"function"&&window.evaluateAutoPromptCache(),L&&L.classList.add("hidden"),P&&P.classList.add("hidden"),
E("thinking");const ot=get("vision-model-info");if(ot&&ot.classList.add("hidden"),P){const xe=get("r\
easoning-effort");if(xe){Array.from(xe.options).forEach(gt=>{const bn=y==="gpt-5.6"||y.startsWith("g\
pt-5.6-"),cn=y.startsWith("gpt-6"),te=y==="gpt-6-sol"||y==="gpt-6-luna"||y==="gpt-6.1-terra",pe=y===
"deepseek-v4.1-flash"||y==="deepseek-v4-flash-0731"||y==="deepseek-v4-flash"||y==="deepseek-v4-flash\
-vision-exp",Ae=y==="deepseek-v4-pro",Le=y.includes("grok-4.5"),He=y.includes("grok-4.6");gt.value===
"max"?gt.classList.toggle("hidden",!bn&&!cn&&!pe&&!Ae):gt.value==="xhigh"?gt.classList.toggle("hidde\
n",!He&&!y.includes("multi-agent")&&!bn&&!cn):gt.value==="medium"?gt.classList.toggle("hidden",!(isSarashinaThinkingModel(
h)||y.includes("grok-4.3")||Le||He||y.includes("grok-4.20-0309-reasoning")||y.includes("grok-build")||
y.includes("multi-agent")||y.includes("gpt-5")||cn||y.includes("o1")||y.includes("o3"))):gt.value===
"none"?gt.classList.toggle("hidden",!y.includes("grok-4.3")&&!y.includes("grok-build")&&!y.includes(
"gpt-5")&&!te&&!pe&&!Ae):gt.value==="low"&&gt.classList.toggle("hidden",Ae)});const je=xe.selectedOptions&&
xe.selectedOptions[0];je&&je.classList.contains("hidden")&&(xe.value=w?"high":"medium")}}ee&&ee.classList.
add("hidden"),J&&J.classList.add("hidden"),M&&(M.disabled=!1),F&&(F.disabled=!0,F.classList.add("opa\
city-50"));const xt=isGeminiImageModelKey(h);if(Je||Ze)V&&(get("enable-search").checked=!1,V.classList.
add("opacity-50","pointer-events-none")),ee&&(get("enable-url-context").checked=!1,ee.classList.add(
"opacity-50","pointer-events-none")),J&&X&&(X.checked=!1,J.classList.add("opacity-50","pointer-event\
s-none")),le&&(he.checked=!1,le.classList.add("opacity-50","pointer-events-none")),ie&&Y&&(ie.checked=
!1,ie.disabled=!0,Y.classList.add("opacity-50"));else if(Wt||at)J&&X&&(X.checked=!1,J.classList.add(
"hidden","opacity-50","pointer-events-none")),L.classList.remove("hidden"),Xt||Lt?(Array.from(I.options).
forEach(xe=>{xe.disabled=xe.value==="low"}),["minimal","medium","high"].includes(I.value)||(I.value=
"medium")):(Array.from(I.options).forEach(xe=>{["low","medium"].includes(xe.value)&&(xe.disabled=!0),
["minimal","high"].includes(xe.value)&&(xe.disabled=!1)}),["minimal","high"].includes(I.value)||(I.value=
at?"minimal":"high")),M&&(M.disabled=!1),at&&(H&&(H.checked=!1,H.disabled=!0),V&&V.classList.add("op\
acity-50","pointer-events-none"));else if(xt)J&&X&&(X.checked=!1,J.classList.add("hidden","opacity-5\
0","pointer-events-none"));else if(Yt)L.classList.remove("hidden"),F&&(F.disabled=!1,F.classList.remove(
"opacity-50")),Array.from(I.options).forEach(xe=>{xe.disabled=!0}),le&&(he.checked=!1,le.classList.add(
"opacity-50","pointer-events-none"));else if(Ee){L&&L.classList.remove("hidden"),M&&(M.checked=!0,M.
disabled=!0),Array.from(I.options).forEach(je=>{je.disabled=!["low","medium","high"].includes(je.value)}),
["low","medium","high"].includes(I.value)||(I.value="medium"),[V,ee,J,le].forEach(je=>{je&&je.classList.
add("opacity-50","pointer-events-none")}),[H,X,he].forEach(je=>{je&&(je.checked=!1,je.disabled=!0)});
const xe=get("enable-url-context");xe&&(xe.checked=!1,xe.disabled=!0),ie&&Y&&(ie.disabled=!1,Y.classList.
remove("opacity-50"))}else if(h.includes("gemini")&&!xt){L.classList.remove("hidden"),ee&&ee.classList.
remove("hidden","opacity-50","pointer-events-none");const xe=h.includes("gemini-3")||h.includes("gem\
ini-4");J&&(xe?J.classList.remove("hidden","opacity-50","pointer-events-none"):(X&&(X.checked=!1),J.
classList.add("hidden","opacity-50","pointer-events-none")));const je=h.includes("flash"),gt=h==="ge\
mini-4-helium",bn=h==="gemini-4-hydrogen",cn=h==="gemini-4-neon";Array.from(I.options).forEach(te=>{
gt?te.disabled=!["minimal","low","medium","high","xhigh"].includes(te.value):bn||cn?te.disabled=!["l\
ow","medium","high","xhigh"].includes(te.value):h==="gemini-4-carbon"||h==="gemini-4-argon"||h==="ge\
mini-3.8-flash"||h==="gemini-3.7-flash"?te.disabled=!["low","medium","high"].includes(te.value):h===
"gemini-3.6-flash"?te.disabled=!["medium","high"].includes(te.value):h==="gemini-3.5-flash-lite"?te.
disabled=!["minimal","medium","high"].includes(te.value):te.value==="xhigh"?te.disabled=!0:["minimal",
"medium"].includes(te.value)?te.disabled=!je:te.disabled=!1}),gt&&!["minimal","low","medium","high",
"xhigh"].includes(I.value)||(bn||cn)&&!["low","medium","high","xhigh"].includes(I.value)?I.value="hi\
gh":(h==="gemini-4-carbon"||h==="gemini-4-argon"||h==="gemini-3.8-flash"||h==="gemini-3.7-flash")&&![
"low","medium","high"].includes(I.value)||h==="gemini-3.6-flash"&&!["medium","high"].includes(I.value)?
I.value="medium":h==="gemini-3.5-flash-lite"&&!["minimal","medium","high"].includes(I.value)?I.value=
"minimal":!je&&["minimal","medium"].includes(I.value)&&(I.value="high"),xe?M&&(M.checked=!0,M.disabled=
!0):M&&(M.disabled=!1),F&&h.includes("gemini-2.5")&&(F.disabled=!1,F.classList.remove("opacity-50")),
F&&!h.includes("gemini-2.5")&&(F.disabled=!0,F.classList.add("opacity-50"))}if(isLlmModel()&&(y.includes(
"gpt-5")||y.includes("o1")||y.includes("o3")||y.includes("grok-4.3")||y.includes("grok-4.5")||y.includes(
"grok-4.6")||y.includes("grok-4.20-0309-reasoning")||y.includes("grok-build")||y.includes("multi-age\
nt")||y.includes("gpt")&&!y.includes("tts")))L&&L.classList.remove("hidden"),E("effort"),V&&V.classList.
remove("opacity-50","pointer-events-none");else if(w){L&&L.classList.remove("hidden"),E("effort");const xe=get(
"vision-model-info");if(xe&&xe.classList.toggle("hidden",y==="deepseek-v4.1-flash"||y==="deepseek-v4\
-flash-vision-exp"),H&&(H.disabled=!1),V&&V.classList.remove("opacity-50","pointer-events-none"),ee){
const je=get("enable-url-context");je&&(je.checked=!1),ee.classList.add("opacity-50","pointer-events\
-none")}J&&X&&(X.checked=!1,J.classList.add("opacity-50","pointer-events-none"))}else Ze||(V&&V.classList.
remove("opacity-50","pointer-events-none"),J&&X&&(X.checked=!1,J.classList.add("hidden","opacity-50",
"pointer-events-none")));if(Je?le&&le.classList.add("opacity-50","pointer-events-none"):(le&&le.classList.
remove("opacity-50","pointer-events-none"),(!xt||Wt)&&!h.includes("gpt-image")&&(ie.disabled=!1,Y.classList.
remove("opacity-50"))),(xt&&!Wt||h.includes("gpt-image")||isGrokImageModel()||isIdeogramModel(h)||isLocalUpscalerModel(
h)||isGrokVideoModel()||Ze)&&ie&&Y&&(ie.checked=!1,ie.disabled=!0,Y.classList.add("opacity-50")),isLocalUpscalerModel(
h)){[H,X,he].forEach(je=>{je&&(je.checked=!1,je.disabled=!0)});const xe=get("enable-url-context");xe&&
(xe.checked=!1,xe.disabled=!0),[V,ee,J,le].forEach(je=>{je&&je.classList.add("opacity-50","pointer-e\
vents-none")})}if(le&&(isLlmModel()?(le.classList.remove("hidden"),he.disabled=!1):(he.checked=!1,he.
disabled=!0,le.classList.add("hidden"))),Re?(H&&(H.checked=!0,H.disabled=!0),V&&V.classList.add("opa\
city-50","pointer-events-none"),le&&(he.checked=!1,he.disabled=!0,le.classList.add("opacity-50","poi\
nter-events-none"))):H&&!h.includes("tts")&&!Ze&&!at&&!isLocalUpscalerModel(h)&&(H.disabled=!1),Ee){
[H,X,he].forEach(je=>{je&&(je.checked=!1,je.disabled=!0)});const xe=get("enable-url-context");xe&&(xe.
checked=!1,xe.disabled=!0),[V,ee,J,le].forEach(je=>{je&&je.classList.add("opacity-50","pointer-event\
s-none")})}S&&(ot&&ot.classList.toggle("hidden",["glm-5.3-flash","glm-5.3-flashx","glm-4.6v","glm-4.\
6v-flashx","glm-4.6v-flash","glm-4.5v"].includes(y)),[H,he].forEach(xe=>{xe&&(xe.checked=!1,xe.disabled=
!0)}),[V,le].forEach(xe=>{xe&&xe.classList.add("opacity-50","pointer-events-none")})),applySarashinaToggleOptions(
h,y,{searchChk:H,pyChk:he,searchCont:V,pyCont:le,thinkOpts:L,thinkChk:M,reasonOpts:P,sysChk:ie,sysLbl:Y,
vmi:ot,setMode:E}),updateSarashinaTaskUi(h);const en=get("mask-btn");en&&(isGptImageModel()||isIdeogramObjectRemoval()||
isNanoBanana3MaskEnabled()?en.classList.remove("hidden"):(en.classList.add("hidden"),currentMaskImage=
null,updateMaskPreview())),updateTtsUi(),updateStsUi(),updateStsOptions(),d(),u(),m(),x(),g(),v(),k(),
_(),C(),updateBatchUi(h);const Cn=get("gemini-free-tier-container");if(Cn){const xe=typeof isGeminiApiModel==
"function"&&isGeminiApiModel(h)&&(typeof currentGeminiBackend!="function"||currentGeminiBackend()!==
"vertex_ai");Cn.classList.toggle("hidden",!xe)}A(),O(),R(),purgeUnsupportedAttachments(!0),refreshMinimalOptionsIfOpen(),
applyMcpPromptChipUi()}l(j,"toggleOptionsForModel"),get("model-select")&&(get("model-select").addEventListener(
"change",U),get("model-select").addEventListener("change",()=>schedulePromptTokenEstimate(!0))),bindPromptCacheControls(),
U(),minimalPromptMode?setMinimalPromptMode(!0):setCompactPromptMode(compactPromptMode,!0),renderWelcomeQuickStart();
const T=get("enable-canvas-mode");T&&(T.checked=canvasModeEnabled,T.addEventListener("change",()=>syncCanvasModeUi(
T.checked))),syncCanvasModeUi(canvasModeEnabled,{persist:!1,skipReset:!1});const $=get("enable-codin\
g-mode");$&&($.checked=codingModeEnabled,$.addEventListener("change",()=>syncCodingModeUi($.checked))),
get("clear-coding-target-btn")&&get("clear-coding-target-btn").addEventListener("click",()=>{codingTargetSelection=
null,syncCodingModeUi(codingModeEnabled,{persist:!1}),showToast("\u6700\u65B0\u306E\u30B3\u30FC\u30C9\u30D6\u30ED\u30C3\u30AF\u3092\u81EA\u52D5\u9078\u629E\u3057\u307E\u3059",
"info",!1)}),syncCodingModeUi(codingModeEnabled,{persist:!1}),get("canvas-panel-close-btn")&&get("ca\
nvas-panel-close-btn").addEventListener("click",()=>syncCanvasModeUi(!1)),get("canvas-panel-clear-bt\
n")&&get("canvas-panel-clear-btn").addEventListener("click",()=>{canvasModeEnabled&&(resetCanvasPreviewPanel(),
showToast("Canvas\u30D7\u30EC\u30D3\u30E5\u30FC\u3092\u30AF\u30EA\u30A2\u3057\u307E\u3057\u305F","in\
fo",!1))}),get("canvas-block-list")&&get("canvas-block-list").addEventListener("click",f=>{const h=f.
target.closest("[data-canvas-block-index]");if(!h)return;const y=Number(h.getAttribute("data-canvas-\
block-index"));applyCanvasSelection(y,{view:"preview",animateView:!0,transitionFrom:"blocks"})}),get(
"canvas-source-select")&&get("canvas-source-select").addEventListener("change",f=>{if(f.target.value===
"")return;const h=Number(f.target.value);Number.isInteger(h)&&applyCanvasSelection(h,{view:"source"})}),
get("canvas-panel-tabs")&&get("canvas-panel-tabs").addEventListener("click",f=>{const h=f.target.closest(
"[data-canvas-panel-view]");if(!h)return;const y=h.getAttribute("data-canvas-panel-view");syncCanvasPanelViewUi(
y,{focus:!1})}),get("canvas-panel-copy-btn")&&get("canvas-panel-copy-btn").addEventListener("click",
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
marked.use=="function"&&window.marked.use({renderer:{code(f,h,y){const w=(h||"").match(/\S*/)[0];if(w===
"pyexec")return"";if(w==="chat_error")return buildChatErrorBubbleHtml(f||"");const S=f||"",L=(w||"").
toLowerCase();if(L==="mathsvg"){const Y=getRenderableSvgCode("mathsvg",S);return Y&&typeof window.buildMathSvgRenderHtml==
"function"?window.buildMathSvgRenderHtml(Y):""}if(L==="mathcalc"||L==="math_calc"||L==="math-calc"){
if(markdownOpenFenceBody!==null&&markdownOpenFenceBody.replace(/\s+/g,"")===S.replace(/\s+/g,""))return"";
if(window.MathCalc&&typeof window.MathCalc.renderHtml=="function"){const Y=window.MathCalc.renderHtml(
S);if(Y)return Y}}let P="";try{const Y=hljs.getLanguage(w)?w:"plaintext";activeStreamingBubbleId&&S.
length>2e4?P=escapeHtml(S):P=hljs.highlight(S,{language:Y}).value}catch{P=escapeHtml(S)}const M=encodeURIComponent(
S).replace(/'/g,"%27"),I=detectBlockedScriptsInCode(S),F=hashString(`${w||"TEXT"}
${S||""}`);let H="";if(canvasModeEnabled){const Y=String(canvasPreviewState.selectedKey||"")===F,he=Y?
"Canvas\u3067\u8868\u793A\u4E2D":"Canvas\u3067\u30D7\u30EC\u30D3\u30E5\u30FC\u3059\u308B";H=`<button\
 class="canvas-preview-btn${Y?" canvas-active":""}" data-code="${M}" data-code-key="${F}" data-canva\
s-lang="${escapeHtml(w||"txt")}" title="${he}" aria-label="${he}" aria-pressed="${Y?"true":"false"}"\
><i class="fas ${Y?"fa-layer-group":"fa-window-restore"}"></i></button>`}else if(isHtmlPreviewCandidate(
L,S)){const Y=I?"\u30BB\u30FC\u30D5\u30D7\u30EC\u30D3\u30E5\u30FC":"\u30D7\u30EC\u30D3\u30E5\u30FC";
H=`<button class="html-preview-btn" data-code="${M}" ${I?'data-suspicious="1"':""} title="${Y}" aria\
-label="${Y}"><i class="fas ${I?"fa-shield-halved":"fa-up-right-from-square"}"></i></button>`}const V=`\
<button class="download-btn" data-code="${M}" data-lang="${w||"txt"}" title="\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9" aria-label="\u30C0\u30A6\u30F3\
\u30ED\u30FC\u30C9"><i class="fas fa-download"></i></button>`,ee=L==="diff"?"":`<button class="codin\
g-target-btn" data-code="${M}" data-code-key="${F}" data-coding-lang="${escapeHtml(w||"text")}" aria\
-pressed="false" title="Coding Mode\u306E\u7DE8\u96C6\u5BFE\u8C61\u306B\u6307\u5B9A" aria-label="\u7DE8\u96C6\u5BFE\u8C61\u306B\u6307\u5B9A"><i class="fas fa-quote-right"></i>\
</button>`,X=(w||"TEXT")+(I?' <span class="suspicious-badge" title="polyfill.io \u306A\u3069\u306E\u5371\u967A\u30B9\u30AF\u30EA\u30D7\u30C8URL\u3092\u691C\u51FA\u3057\u307E\u3057\u305F\
">\u26A0</span>':""),J=getRenderableSvgCode(L,S);return`${J?buildSvgCodeRenderHtml(J,F):""}<div clas\
s="code-wrapper collapsed" data-collapsed="true" data-code-key="${F}"><div class="code-header"><span\
 class="code-lang">${X}</span><div class="code-actions"><button class="code-toggle" aria-expanded="f\
alse" title="\u5C55\u958B" aria-label="\u5C55\u958B"><i class="fas fa-chevron-down"></i></button>${ee}${H}${V}\
<button class="copy-btn" data-code="${M}" title="\u30B3\u30D4\u30FC" aria-label="\u30B3\u30D4\u30FC"><i class="fas fa-copy"></i></\
button></div></div><div class="code-body"><pre><code class="hljs language-${w}">${P}</code></pre></d\
iv></div>`},link(f,h,y){return`<a href="${f}" title="${h||""}" target="_blank">${y}</a>`},image(f,h,y){
return buildChatImageHtml(f,{alt:y,title:h})}},breaks:!0,gfm:!0}),threadObserver=new IntersectionObserver(
f=>{f[0].isIntersecting&&hasMoreThreads&&loadThreads(!0)},{root:get("thread-list"),threshold:.1}),threadObserver.
observe(get("scroll-sentinel")),initLowBandwidthMode(),checkVersion(),(Di=get("version-update-dismis\
s"))==null||Di.addEventListener("click",()=>{const f=localStorage.getItem("app_version")||"";f&&localStorage.
setItem("version_notified",f),hideModal("version-update-modal")});const D=get("version-update-clear-\
cache");if(D&&(D.checked=!!(window.CHAT_CONFIG&&window.CHAT_CONFIG.clearCacheOnVersionUpdate),D.addEventListener(
"change",()=>{versionUpdateCachePreferenceSavePromise=saveVersionUpdateCachePreference(D.checked)})),
(Hi=get("version-update-reload"))==null||Hi.addEventListener("click",async()=>{var h;await versionUpdateCachePreferenceSavePromise.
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
ionTime"),N=l(f=>{const h=Array.isArray(f)?f:[],y=get("passkey-list"),w=get("passkey-count");if(w&&(w.
innerText=String(h.length)),!!y){if(!h.length){y.innerHTML='<div class="text-[11px] text-gray-500">\u767B\
\u9332\u6E08\u307F\u306E\u30D1\u30B9\u30AD\u30FC\u306F\u3042\u308A\u307E\u305B\u3093\u3002</div>';return}
y.innerHTML="",h.forEach((S,L)=>{const P=S&&S.id?String(S.id):"",M=document.createElement("div");M.className=
"bg-gray-800/60 border border-gray-700 rounded p-2 flex items-center justify-between gap-2";const I=document.
createElement("div");I.className="min-w-0";const F=document.createElement("div");F.className="text-x\
s text-gray-200 truncate",F.innerText=S&&S.name?String(S.name):`Security Key ${L+1}`;const H=document.
createElement("div");H.className="text-[10px] text-gray-500 mt-1",H.innerText=S&&S.created_at?`\u767B\u9332\u65E5\u6642:\
 ${q(S.created_at)}`:"\u767B\u9332\u65E5\u6642: \u4E0D\u660E",I.appendChild(F),I.appendChild(H),M.appendChild(
I);const V=document.createElement("button");V.type="button",V.className="bg-red-700 hover:bg-red-600\
 text-white px-2 py-1 rounded text-[10px] font-bold btn-hover shrink-0",V.innerText="\u524A\u9664",V.
disabled=!P,P&&(V.onclick=()=>window.removeWebAuthnCredential(P)),M.appendChild(V),y.appendChild(M)})}},
"renderPasskeyList"),G=l(f=>{const h=get("session-list");if(h){if(!f||!f.length){h.innerHTML='<div c\
lass="text-xs text-gray-500">\u30A2\u30AF\u30C6\u30A3\u30D6\u306A\u30BB\u30C3\u30B7\u30E7\u30F3\u306F\u3042\u308A\u307E\u305B\u3093\u3002</div>';
return}h.innerHTML=f.map(y=>{const w=y.is_current?'<span class="text-[10px] bg-blue-600 text-white p\
x-1.5 py-0.5 rounded">\u73FE\u5728</span>':"",S=y.is_revoked?'<span class="text-[10px] bg-gray-700 t\
ext-gray-300 px-1.5 py-0.5 rounded">\u5931\u52B9</span>':"",L=!y.is_current&&!y.is_revoked?`<button \
data-session-id="${escapeHtml(y.id)}" class="session-revoke-btn bg-gray-700 hover:bg-gray-600 text-w\
hite px-3 py-1 rounded text-[11px] font-bold btn-hover">\u30ED\u30B0\u30A2\u30A6\u30C8</button>`:"",
P=(y.user_agent||"Unknown").slice(0,120),M=y.ip_address||"Unknown";return`<div class="ui-enter-item \
bg-gray-800/60 border border-gray-700 rounded p-3 flex items-center justify-between gap-3"><div clas\
s="min-w-0"><div class="flex items-center gap-2 mb-1">${w}${S}<div class="text-xs text-gray-200">${escapeHtml(
M)}</div></div><div class="text-[11px] text-gray-400 truncate">${escapeHtml(P)}</div><div class="tex\
t-[10px] text-gray-500 mt-1">\u6700\u7D42\u30A2\u30AF\u30BB\u30B9: ${escapeHtml(q(y.last_seen_at))} \
/ \u4F5C\u6210: ${escapeHtml(q(y.created_at))}</div></div>${L}</div>`}).join(""),h.querySelectorAll(
".session-revoke-btn").forEach(y=>{y.onclick=async()=>{const w=y.getAttribute("data-session-id");if(!w||
!confirm("\u3053\u306E\u30BB\u30C3\u30B7\u30E7\u30F3\u3092\u30ED\u30B0\u30A2\u30A6\u30C8\u3057\u307E\u3059\u304B\uFF1F"))
return;const S=await apiFetch("/api/sessions/revoke",{method:"POST",headers:{"Content-Type":"applica\
tion/json"},body:JSON.stringify({id:w})});let L={};try{L=await S.json()}catch{}if(S.ok){if(L.logged_out){
location.href="/login";return}await K()}else showToast(L&&L.error||"\u30ED\u30B0\u30A2\u30A6\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}})}},"renderSessions"),K=l(async()=>{const f=get("session-list");f&&(f.innerHTML='<div c\
lass="text-xs text-gray-500">\u8AAD\u307F\u8FBC\u307F\u4E2D...</div>');const h=await apiFetch("/api/\
sessions");let y={};try{y=await h.json()}catch{}if(!h.ok){if(y&&y.error==="session_revoked"){location.
href="/login";return}f&&(f.innerHTML='<div class="text-xs text-red-400">\u30BB\u30C3\u30B7\u30E7\u30F3\u306E\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002</div>');
return}const w=(y.sessions||[]).filter(S=>!S.is_revoked);G(w)},"loadSessions"),W=l(()=>{const f=get(
"session-refresh-btn");f&&(f.onclick=()=>K());const h=get("session-revoke-others-btn");h&&(h.onclick=
async()=>{if(!confirm("\u73FE\u5728\u306E\u7AEF\u672B\u4EE5\u5916\u3092\u30ED\u30B0\u30A2\u30A6\u30C8\u3057\u307E\u3059\u304B\uFF1F"))
return;(await apiFetch("/api/sessions/revoke_others",{method:"POST"})).ok?await K():showToast("\u64CD\u4F5C\u306B\u5931\u6557\
\u3057\u307E\u3057\u305F","error",!0)});const y=get("session-revoke-all-btn");y&&(y.onclick=async()=>{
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
bindUploadButton(),bindThinkingEffortSync(),bindMinimalOptionsEvents();const Q=get("vision-model-cha\
nge-btn");Q&&(Q.onclick=()=>_openVisionModelSelector());const re=get("compression-format-only");re&&
(re.onchange=()=>{const f=re.checked,h=get("compression-max-size"),y=get("compression-max-dim");h&&(h.
disabled=f),y&&(y.disabled=f);const w=get("compression-size-wrap"),S=get("compression-dim-wrap");w&&
(w.style.opacity=f?"0.4":"1"),S&&(S.style.opacity=f?"0.4":"1")});const Z=l(()=>{const f=get("enable-\
temporary-chat");!f||f.dataset.bound==="1"||(f.dataset.bound="1",f.checked=!!temporaryChatEnabled,f.
onchange=async()=>{const h=temporaryChatEnabled;await applyTemporaryChatSetting(f.checked)||(setTemporaryChatUiState(
h),ensureTemporaryChatHeartbeat(!1))})},"bindTemporaryChatToggle");Z(),document.addEventListener("vi\
sibilitychange",()=>{document.visibilityState==="visible"&&ensureTemporaryChatHeartbeat(!0)}),window.
addEventListener("focus",()=>{ensureTemporaryChatHeartbeat(!0)}),window.addEventListener("beforeunlo\
ad",()=>{stopTemporaryChatHeartbeat(),stopCameraCaptureStream()});const ae=get("storage-usage-refres\
h");ae&&(ae.onclick=()=>loadStorageUsage());let ce=null;const ve=l(()=>{const f=new Uint8Array(16);return window.
crypto.getRandomValues(f),Array.from(f,h=>h.toString(16).padStart(2,"0")).join("")},"createAccountTr\
ansferId"),me=l((f={})=>{const h=get("account-transfer-progress"),y=get("account-transfer-progress-b\
ar"),w=get("account-transfer-progress-percent"),S=get("account-transfer-progress-text"),L=get("accou\
nt-transfer-progress-detail"),P=Math.max(0,Math.min(100,Number(f.progress)||0));if(h&&h.classList.remove(
"hidden"),y&&(y.style.width=`${P}%`),w&&(w.textContent=`${Math.round(P)}%`),S&&(S.textContent=f.message||
"\u51E6\u7406\u72B6\u6CC1\u3092\u78BA\u8A8D\u3057\u3066\u3044\u307E\u3059"),L){const I={queued:"\u9806\u756A\u5F85\u3061",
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
completed:"\u5B8C\u4E86",failed:"\u5931\u6557"};L.textContent=I[f.phase]||"\u51E6\u7406\u72B6\u6CC1\u3092\u78BA\u8A8D\u3057\u3066\u3044\u307E\u3059\u3002"}
const M=get("account-transfer-cancel-btn");M&&M.classList.toggle("hidden",["ready","completed","fail\
ed","cancelled","expired"].includes(f.phase))},"renderAccountTransferProgress"),ue=l(f=>{Oe&&(Oe.disabled=
!!f);const h=get("account-import-btn");h&&(h.disabled=!!f);const y=get("account-transfer-cancel-btn");
y&&(y.disabled=!f)},"setAccountTransferControls"),oe=l((f={})=>{const h=get("account-export-ready"),
y=get("account-export-ready-text"),w=get("account-export-expiry"),S=get("account-export-download-btn"),
L=!!(f.available&&f.download_url);if(h&&h.classList.toggle("hidden",!L),!L){S&&S.removeAttribute("hr\
ef");return}const P=Math.max(0,Number(f.size_bytes)||0),M=P>=1024*1024*1024?`${(P/(1024*1024*1024)).
toFixed(2)} GB`:`${(P/(1024*1024)).toFixed(1)} MB`;if(y){const I=Number(f.unreadable_count)>0?`\uFF08\u8AAD\u53D6\u4E0D\u80FD\
 ${Number(f.unreadable_count)}\u4EF6\u3092\u5FA9\u65E7\u7528\u3068\u3057\u3066\u53CE\u9332\uFF09`:"";
y.textContent=`\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8ZIP\u3092\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9\u3067\u304D\u307E\u3059\uFF1A${M}${I}`}
if(w){const I=f.expires_at?new Date(f.expires_at):null;w.textContent=I&&!Number.isNaN(I.getTime())?`\
\u4FDD\u5B58\u671F\u9650\uFF1A${I.toLocaleString()}\uFF08\u671F\u9650\u5F8C\u306B\u81EA\u52D5\u524A\u9664\uFF09`:
"\u5B8C\u6210\u304B\u30891\u6642\u9593\u5F8C\u306B\u81EA\u52D5\u524A\u9664\u3055\u308C\u307E\u3059\u3002"}
S&&(S.href=f.download_url)},"renderAccountExportAvailability"),ge=l(async f=>{for(;ce===f&&!f.stopped;){
try{const h=await apiFetch(`/api/account/transfer/${f.id}`,manualSpinnerRequestOptions({cache:"no-st\
ore"})),y=await h.json().catch(()=>({}));if(h.ok&&(y.state!=="pending"&&me(y),["ready","completed","\
failed","cancelled","expired"].includes(y.state)))return y}catch{}await new Promise(h=>setTimeout(h,
700))}return null},"pollAccountTransfer"),_e=l((f,h,y=!0)=>{h&&(me(h),oe(h),y&&h.state==="ready"?showToast(
h.message||"\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8ZIP\u306E\u6E96\u5099\u304C\u5B8C\u4E86\u3057\u307E\u3057\u305F",
Number(h.unreadable_count)>0?"warning":"success",Number(h.unreadable_count)>0):y&&h.state==="failed"&&
showToast(h.message||"\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0),Be(f))},"handleFinishedAccountExport"),fe=l(async()=>{try{const f=await apiFetch("/api/a\
ccount/export/latest",manualSpinnerRequestOptions({cache:"no-store"})),h=await f.json().catch(()=>({}));
if(!f.ok)return;if(oe(h),h.state==="ready"){me(h);return}if(["failed","cancelled","expired"].includes(
h.state)){me(h);return}if(!["queued","running","cancelling"].includes(h.state)||!h.job_id||ce&&ce.id===
h.job_id||ce)return;const y={id:h.job_id,type:"export",stopped:!1,restored:!0};ce=y,ue(!0),me(h);const w=await ge(
y);w&&_e(y,w,!0)}catch{}},"refreshLatestAccountExport"),Be=l(f=>{ce===f&&(ce=null),f.stopped=!0,ue(!1)},
"finishAccountTransfer"),$e=get("account-transfer-cancel-btn");$e&&($e.onclick=async()=>{const f=ce;
if(!(!f||f.stopped)){f.cancelRequested=!0,$e.disabled=!0,me({progress:0,phase:"cancelling",message:"\
\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u3066\u3044\u307E\u3059"});try{await apiFetch(`/api/account/tra\
nsfer/${f.id}/cancel`,manualSpinnerRequestOptions({method:"POST"}))}catch{}f.controller&&f.controller.
abort(),me({progress:0,phase:"cancelled",message:"\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F"}),
f.type==="export"&&oe({available:!1}),Be(f),showToast("\u51E6\u7406\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F",
"info")}});const Oe=get("account-export-btn");Oe&&(Oe.onclick=async()=>{if(ce)return;const f={id:ve(),
type:"export",stopped:!1};ce=f,ue(!0),oe({available:!1}),me({progress:0,phase:"queued",message:"\u30A8\u30AF\u30B9\u30DD\
\u30FC\u30C8\u3092\u53D7\u3051\u4ED8\u3051\u3066\u3044\u307E\u3059"});try{const h=await apiFetch("/a\
pi/account/export",manualSpinnerRequestOptions({method:"POST",headers:{"Content-Type":"application/j\
son"},body:JSON.stringify({job_id:f.id}),keepalive:!0})),y=await h.json().catch(()=>({}));if(h.status===
409&&y.error==="export_in_progress"&&y.job_id)f.id=y.job_id;else if(!h.ok)throw new Error(y.error===
"rate_limit"?"\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8\u56DE\u6570\u306E\u4E0A\u9650\u306B\u9054\u3057\u307E\u3057\u305F":
y.error||"\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8\u3092\u958B\u59CB\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F");
me({progress:0,phase:"queued",message:"\u30D0\u30C3\u30AF\u30B0\u30E9\u30A6\u30F3\u30C9\u3067\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8\u3057\u3066\u3044\u307E\u3059"});
const w=await ge(f);!f.cancelRequested&&w&&_e(f,w,!0)}catch(h){const y=h&&h.message?h.message:"\u30A8\u30AF\u30B9\u30DD\u30FC\
\u30C8\u3092\u958B\u59CB\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F";me({progress:0,phase:"fail\
ed",message:y}),showToast(y,"error",!0),Be(f)}});const Ue=get("account-export-download-btn");Ue&&Ue.
addEventListener("click",async f=>{const h=Ue.getAttribute("href");if(!(!h||h==="#")){f.preventDefault();
try{const y=await apiFetch("/api/account/export/latest",manualSpinnerRequestOptions({cache:"no-store"})),
w=await y.json().catch(()=>({}));y.ok&&w.available&&w.download_url?(Ue.href=w.download_url,window.location.
assign(w.download_url)):(oe(w),me(w),showToast("\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8ZIP\u3092\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9\u3067\u304D\u307E\u305B\u3093\u3002\u6700\u65B0\u306E\u72B6\u614B\u3092\u78BA\u8A8D\u3057\u3066\u304F\u3060\u3055\u3044\u3002",
"warning",!0),fe())}catch{window.location.assign(h)}}}),ue(!1),fe();const se=get("import-files-grid"),
we=get("import-files-info"),Ne=get("import-files-summary"),Ke=l(f=>{const h=Math.max(0,Number(f)||0);
return h>=1024*1024*1024?`${(h/(1024*1024*1024)).toFixed(2)} GB`:h>=1024*1024?`${(h/(1024*1024)).toFixed(
1)} MB`:h>=1024?`${Math.round(h/1024)} KB`:`${h} B`},"importFormatBytes");let Ce=null;const de=l(()=>{
if(!Ce)return;const f=Ce.files,h=Ce.selection;let y=0;f.forEach(L=>{h.has(L.archive_path)&&(y+=Number(
L.size_bytes)||0)});const w=Number(Ce.available_bytes)||0,S=y>w;Ne&&(Ne.textContent=`\u9078\u629E\u4E2D: ${Ke(
y)} / \u5229\u7528\u53EF\u80FD: ${Ke(w)}${S?" \uFF08\u5BB9\u91CF\u8D85\u904E\uFF09":""}`,Ne.classList.
toggle("text-red-300",S)),we&&(we.textContent=`${f.length} files`)},"updateImportFileSelectionUi"),ft=l(
()=>{if(!se||!Ce)return;se.innerHTML="";const f=Ce.files;if(!f.length){se.innerHTML='<div class="tex\
t-xs text-gray-500">\u30A4\u30F3\u30DD\u30FC\u30C8\u53EF\u80FD\u306A\u30D5\u30A1\u30A4\u30EB\u304C\u3042\u308A\u307E\u305B\u3093\u3002</div>',
de();return}f.forEach(h=>{const y=document.createElement("label"),w=Ce.selection.has(h.archive_path);
y.className=`relative bg-gray-800 border rounded flex items-center gap-2 p-2 cursor-pointer transiti\
on hover:border-blue-500 ${w?"border-blue-500":"border-gray-600"}`,y.innerHTML=`<input type="checkbo\
x" class="import-file-check accent-blue-500 w-4 h-4 shrink-0"${w?" checked":""}><div class="min-w-0 \
flex-1"><div class="text-xs text-gray-200 truncate" title="${escapeHtml(h.display_name)}">${escapeHtml(
h.display_name)}</div><div class="text-[10px] text-gray-500">${Ke(h.size_bytes)}</div></div>`;const S=y.
querySelector(".import-file-check");S.addEventListener("change",()=>{S.checked?Ce.selection.add(h.archive_path):
Ce.selection.delete(h.archive_path),y.classList.toggle("border-blue-500",S.checked),y.classList.toggle(
"border-gray-600",!S.checked),de()}),se.appendChild(y)}),de()},"renderImportFileItems"),Ye=l(f=>new Promise(
h=>{if(Ce={files:f.files||[],selection:new Set((f.files||[]).map(y=>y.archive_path)),available_bytes:f.
available_bytes,resolve:h},ft(),!get("import-files-modal")){h(null);return}showModal("import-files-m\
odal")}),"showImportFileSelection"),wt=l(f=>{if(hideModal("import-files-modal"),Ce){const h=Ce.resolve;
Ce=null,h(f)}},"closeImportFileSelection"),It=get("import-files-close");It&&(It.onclick=()=>wt(null));
const Ge=get("import-files-cancel");Ge&&(Ge.onclick=()=>wt(null));const rt=get("import-files-confirm");
rt&&(rt.onclick=()=>{if(!Ce)return;const f=Array.from(Ce.selection);wt(f.length?f.join(","):"__none_\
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
Confirmation"),We=l(f=>new Promise(h=>{if(!get("settings-confirmation-modal")){h(!0);return}Ve=h;const w=Array.
isArray(f&&f.settings_changes)?f.settings_changes:[],S=get("settings-confirmation-list");S&&(w.length?
S.innerHTML=w.map(P=>{const M=zt[P.field]||P.field,I=Nt(P.current),F=Nt(P.incoming);return`<div clas\
s="rounded border border-gray-700 bg-gray-800/60 p-2">
                                <div class="text-xs font-bold text-gray-100">${escapeHtml(M)}</div>
                                <div class="text-[11px] text-gray-400 mt-1">\u73FE\u5728: ${escapeHtml(
I)}</div>
                                <div class="text-[11px] text-emerald-300">\u2192 ${escapeHtml(F)}</d\
iv>
                            </div>`}).join(""):S.innerHTML='<div class="text-xs text-gray-400">\u5909\u66F4\u3055\u308C\u308B\
\u8A2D\u5B9A\u306F\u3042\u308A\u307E\u305B\u3093\u3067\u3057\u305F\u3002</div>');const L=get("settin\
gs-confirmation-count");L&&(L.textContent=`${w.length}\u4EF6\u306E\u8A2D\u5B9A\u304C\u5909\u66F4\u3055\u308C\u307E\u3059`),
showModal("settings-confirmation-modal")}),"showSettingsImportConfirmation"),kt=get("settings-confir\
mation-modal");kt&&kt.addEventListener("click",f=>{f.target===kt&&bt(!1)});const lt=get("settings-co\
nfirmation-close");lt&&(lt.onclick=()=>bt(!1));const ut=get("settings-confirmation-cancel");ut&&(ut.
onclick=()=>bt(!1));const Rt=get("settings-confirmation-confirm");Rt&&(Rt.onclick=()=>bt(!0));const nn=get(
"account-import-btn"),Bt=get("account-import-inplace"),Ft=get("account-import-inplace-warning");if(Bt&&
Ft){const f=l(()=>Ft.classList.toggle("hidden",!Bt.checked),"syncInplaceWarn");Bt.addEventListener("\
change",f),f()}nn&&(nn.onclick=async()=>{const f=get("account-import-file"),h=f&&f.files?f.files[0]:
null,y=get("account-import-categories"),w=y?Array.from(y.querySelectorAll('input[type="checkbox"]:ch\
ecked')).map(X=>X.value):[],S=get("account-import-inplace"),L=!!(S&&S.checked),P=get("account-import\
-settings-bypass"),M=!!(P&&P.checked);let I=!1;if(!h){showToast("\u30A4\u30F3\u30DD\u30FC\u30C8\u3059\u308BZIP\u30D5\u30A1\u30A4\u30EB\u3092\u9078\u629E\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}if(!w.length){showToast("\u30A4\u30F3\u30DD\u30FC\u30C8\u3059\u308B\u30C7\u30FC\u30BF\u30921\u3064\u4EE5\u4E0A\u9078\u629E\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}const F=y?Array.from(y.querySelectorAll('input[type="checkbox"]:checked')).map(X=>(X.
closest("label")&&X.closest("label").textContent||X.value).trim()):w;if(!confirm(`\u6B21\u306E\u30C7\u30FC\u30BF\u3092\u30A4\u30F3\u30DD\u30FC\u30C8\u3057\u307E\u3059\u3002\u65E2\u5B58\u30C7\
\u30FC\u30BF\u306F\u524A\u9664\u3055\u308C\u307E\u305B\u3093\u3002\u3059\u3067\u306B\u540C\u3058\u5185\u5BB9\u306E\u30C7\u30FC\u30BF\u304C\u3042\u308B\u5834\u5408\u306F\u30B9\u30AD\u30C3\u30D7\u3055\u308C\u307E\u3059\u3002

${F.join("\u3001")}${L?`
\u203B\u300C\u5143\u306E\u5834\u6240\u3078\u5FA9\u5143\u300D: \u3053\u306E\u30A2\u30AB\u30A6\u30F3\u30C8\u306E\u540C\u540D\u30D5\u30A1\u30A4\u30EB\u3092\u4E0A\u66F8\u304D\u3057\u307E\u3059`:
""}

\u7D9A\u884C\u3057\u307E\u3059\u304B\uFF1F`))return;const H={id:ve(),type:"import",stopped:!1,controller:new AbortController};
ce=H,ue(!0),me({progress:0,phase:"uploading",message:"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u3092\u6E96\u5099\u3057\u3066\u3044\u307E\u3059"});
const V=get("account-import-result");let ee=Promise.resolve(null);try{const J=Math.max(1,Math.ceil(h.
size/10485760)),ie=await apiFetch("/api/account/import/upload/start",manualSpinnerRequestOptions({method:"\
POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({size:h.size}),signal:H.controller.
signal})),Y=await ie.json().catch(()=>({}));if(!ie.ok)throw new Error(Y.error||"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u3092\u958B\u59CB\u3067\u304D\u307E\u305B\u3093");
H.uploadId=Y.upload_id;const he=Y.chunk_size||10485760;let le=0,be=0;const ye=l(async()=>{for(;;){const Ee=be++;
if(Ee>=J)return;const Se=h.slice(Ee*he,Math.min(h.size,(Ee+1)*he)),Xe=new FormData;Xe.append("chunk",
Se,h.name),Xe.append("index",String(Ee));const ot=await apiFetch(`/api/account/import/upload/${encodeURIComponent(
H.uploadId)}/chunk`,manualSpinnerRequestOptions({method:"POST",body:Xe,signal:H.controller.signal})),
xt=await ot.json().catch(()=>({}));if(!ot.ok)throw new Error(xt.error||"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
le++,me({progress:Math.min(35,Math.round(le/J*35)),phase:"uploading",message:`ZIP\u3092\u4E26\u5217\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u3057\u3066\u3044\u307E\u3059\uFF08${le}\
/${J}\uFF09`}),window.ConnectionMonitor&&window.ConnectionMonitor.reportActivity()}},"uploadWorker");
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
"success"),w.includes("chats")&&loadThreads(),w.includes("skills")&&loadSkills(),w.includes("project\
s")&&typeof window.loadProjects=="function"&&window.loadProjects(),w.includes("files")&&loadStorageUsage(),
(w.includes("settings")||w.includes("api_credentials"))&&Lt()},"finishImportSuccess"),Wt=l(async()=>{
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
settings_changes})?(I=!0,{status:"reselect"}):(me({progress:0,phase:"cancelled",message:"\u8A2D\u5B9A\u306E\u30A4\u30F3\u30DD\u30FC\u30C8\u3092\u30AD\u30E3\
\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F"}),H.uploadId&&apiFetch(`/api/account/import/upload/${encodeURIComponent(
H.uploadId)}`,manualSpinnerRequestOptions({method:"DELETE"})).catch(()=>null),{status:"cancelled"});
if(Ee.state==="running"){const Se=await Promise.race([ee.catch(()=>null),new Promise(Xe=>setTimeout(
()=>Xe(null),6e4))]);if(Se&&Se.state==="completed")return Xt(Se),{status:"done"};throw Se&&["failed",
"cancelled","expired"].includes(Se.state)?new Error(Se.message||"\u30A4\u30F3\u30DD\u30FC\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F"):
new Error("\u30A4\u30F3\u30DD\u30FC\u30C8\u51E6\u7406\u304C\u30B5\u30FC\u30D0\u30FC\u5074\u3067\u7D99\u7D9A\u4E2D\u3067\u3059\u3002\u3057\u3070\u3089\u304F\u3057\u3066\u304B\u3089\u30DA\u30FC\u30B8\u3092\u518D\u8AAD\u307F\u8FBC\u307F\u3057\u3066\u78BA\u8A8D\u3057\u3066\u304F\u3060\u3055\u3044")}
return{status:"unknown"}},"settleUnreadableImport");for(;!Ze;){H.stopped=!0,await ee.catch(()=>null),
H.stopped=!1,ee=ge(H);let Ee;try{Ee=await apiFetch("/api/account/import",manualSpinnerRequestOptions(
{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({upload_id:H.uploadId,
categories:w.join(","),job_id:H.id,selected_files:Je,restore_inplace:L,confirm_settings:I||M}),signal:H.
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
{method:"DELETE"})).catch(()=>null);return}I=!0;continue}if(!Ee.ok)throw new Error(Se.error||"\u30A4\u30F3\u30DD\u30FC\u30C8\u306B\
\u5931\u6557\u3057\u307E\u3057\u305F");const Xe=Se.imported||{},ot=[`\u8A2D\u5B9A ${Xe.settings||0}\u4EF6`,
`API\u8A8D\u8A3C ${Xe.api_credentials||0}\u4EF6`,`\u30C1\u30E3\u30C3\u30C8 ${Xe.chats||0}\u4EF6`,`Sk\
ill ${Xe.skills||0}\u4EF6`,`\u30D5\u30A1\u30A4\u30EB ${Xe.files||0}\u4EF6`,`\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF ${Xe.
feedback||0}\u4EF6`,`\u8A3A\u65AD\u30C7\u30FC\u30BF ${Xe.diagnostics||0}\u4EF6`].join(" / "),xt=Se.duplicates||
{},gn={chats:"\u30C1\u30E3\u30C3\u30C8",skills:"Skill",files:"\u30D5\u30A1\u30A4\u30EB",feedback:"\u30D5\u30A3\
\u30FC\u30C9\u30D0\u30C3\u30AF",diagnostics:"\u8A3A\u65AD\u30C7\u30FC\u30BF"},en=[];for(const xe of Object.
keys(gn)){const je=Number(xt[xe])||0;je>0&&en.push(`${gn[xe]} ${je}\u4EF6`)}const Cn=en.length?`\uFF08\u91CD\u8907\u3092\
\u30B9\u30AD\u30C3\u30D7: ${en.join("\u3001")}\uFF09`:"";V&&(V.textContent=`\u5B8C\u4E86: ${ot}${Cn}`,
V.classList.remove("hidden","text-red-300"),V.classList.add("text-emerald-300")),me({progress:100,phase:"\
completed",message:"\u30A4\u30F3\u30DD\u30FC\u30C8\u304C\u5B8C\u4E86\u3057\u307E\u3057\u305F"}),showToast(
"\u9078\u629E\u3057\u305F\u30A2\u30AB\u30A6\u30F3\u30C8\u30C7\u30FC\u30BF\u3092\u30A4\u30F3\u30DD\u30FC\u30C8\u3057\u307E\u3057\u305F",
"success"),w.includes("chats")&&loadThreads(),w.includes("skills")&&loadSkills(),w.includes("project\
s")&&typeof window.loadProjects=="function"&&window.loadProjects(),w.includes("files")&&loadStorageUsage(),
(w.includes("settings")||w.includes("api_credentials"))&&Lt(),Ze=!0}}catch(X){if(H.uploadId&&apiFetch(
`/api/account/import/upload/${encodeURIComponent(H.uploadId)}`,manualSpinnerRequestOptions({method:"\
DELETE"})).catch(()=>null),H.cancelRequested||X&&X.name==="AbortError")return;const J=X&&X.message?X.
message:"",ie=J==="storage_limit_exceeded"?"\u30B9\u30C8\u30EC\u30FC\u30B8\u4E0A\u9650\u3092\u8D85\u3048\u308B\u305F\u3081\u30A4\u30F3\u30DD\u30FC\u30C8\u3067\u304D\u307E\u305B\u3093":
J||"\u30A4\u30F3\u30DD\u30FC\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F";me({progress:0,phase:"\
failed",message:ie}),V&&(V.textContent=ie,V.classList.remove("hidden","text-emerald-300"),V.classList.
add("text-red-300")),showToast(ie,"error",!0)}finally{H.stopped=!0,await ee.catch(()=>null),Be(H)}});
const Dt=get("account-dedupe-btn"),Ht=get("account-dedupe-result"),Vt=l((f,h=!1)=>{Ht&&(Ht.textContent=
f,Ht.classList.remove("hidden"),Ht.classList.toggle("text-red-300",!!h),Ht.classList.toggle("text-em\
erald-300",!h))},"showDedupeResult");Dt&&(Dt.onclick=async()=>{const f=l(async()=>{const h=await apiFetch(
"/api/account/dedupe/preview",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(
{})}),y=await h.json().catch(()=>null);if(!h.ok||!y)throw new Error(y&&y.error||"\u91CD\u8907\u30C7\u30FC\u30BF\u3092\u78BA\u8A8D\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F");
if(!y.has_duplicates){Vt("\u91CD\u8907\u30C7\u30FC\u30BF\u306F\u898B\u3064\u304B\u308A\u307E\u305B\u3093\u3067\u3057\u305F");
return}const w=[],S={chats:"\u30C1\u30E3\u30C3\u30C8",skills:"Skill",files:"\u30D5\u30A1\u30A4\u30EB",
feedback:"\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF",diagnostics:"\u8A3A\u65AD\u30C7\u30FC\u30BF"};
for(const H of["chats","skills","files","feedback","diagnostics"]){const V=Number(y.duplicates&&y.duplicates[H])||
0;V>0&&w.push(`${S[H]} ${V}\u4EF6`)}const L=Number(y.kept_referenced_files)>0?`
\u203B\u30C1\u30E3\u30C3\u30C8\u304B\u3089\u53C2\u7167\u3055\u308C\u3066\u3044\u308B\u305F\u3081\u3001\u30D5\u30A1\u30A4\u30EB ${y.
kept_referenced_files}\u4EF6\u306F\u524A\u9664\u305B\u305A\u6B8B\u3057\u307E\u3059\u3002`:"";if(!confirm(
`\u91CD\u8907\u30C7\u30FC\u30BF\u304C ${y.total}\u4EF6 \u898B\u3064\u304B\u308A\u307E\u3057\u305F\u3002

${w.join("\u3001")}${L}

\u540C\u3058\u5185\u5BB9\u306E\u30C7\u30FC\u30BF\u306F\u6700\u3082\u53E4\u30441\u4EF6\u3092\u6B8B\u3057\u3066\u524A\u9664\u3057\u307E\u3059\u3002\u7D9A\u884C\u3057\u307E\u3059\u304B\uFF1F`))
return;const P=await apiFetch("/api/account/dedupe/execute",{method:"POST",headers:{"Content-Type":"\
application/json"},body:JSON.stringify({})}),M=await P.json().catch(()=>null);if(!P.ok||!M)throw new Error(
M&&M.error||"\u91CD\u8907\u30C7\u30FC\u30BF\u306E\u4FEE\u5FA9\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
const I=[];for(const H of["chats","skills","files","feedback","diagnostics"]){const V=Number(M.removed&&
M.removed[H])||0;V>0&&I.push(`${S[H]} ${V}\u4EF6`)}const F=Number(M.kept_referenced_files)>0?`\uFF08\u53C2\u7167\u306E\u305F\u3081\
\u6B8B\u3057\u305F\u30D5\u30A1\u30A4\u30EB ${M.kept_referenced_files}\u4EF6\uFF09`:"";Vt(`\u91CD\u8907\u30C7\u30FC\u30BF\u3092\u4FEE\u5FA9\u3057\u307E\
\u3057\u305F: ${I.join("\u3001")||"0\u4EF6"}${F}`),loadThreads(),loadSkills(),loadStorageUsage()},"r\
un");if(!Dt.disabled){Dt.disabled=!0,Vt("\u91CD\u8907\u30C7\u30FC\u30BF\u3092\u78BA\u8A8D\u3057\u3066\u3044\u307E\u3059...");
try{await f()}catch(h){Vt(h&&h.message||"\u91CD\u8907\u30C7\u30FC\u30BF\u306E\u4FEE\u5FA9\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
!0)}finally{Dt.disabled=!1}}});const sn=get("site-cache-usage-refresh");sn&&(sn.onclick=()=>loadSiteCacheUsage());
const Qt=get("clear-site-cache-btn");Qt&&(Qt.onclick=async()=>{confirm(`\u30B5\u30A4\u30C8\u30AD\u30E3\u30C3\u30B7\u30E5\u3092\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F
Cookie \u306F\u524A\u9664\u3055\u308C\u307E\u305B\u3093\u3002`)&&await clearSiteCacheAndReload(Qt)});
const St=get("enc-scan-result"),ne=l(async(f=null)=>{St&&(St.textContent="\u30B9\u30AD\u30E3\u30F3\u4E2D...");
let h="/api/encryption_scan";f&&(h+=`?thread_id=${encodeURIComponent(f)}`);try{const y=await apiFetch(
h,{cache:"no-store"}),w=await y.json();if(!y.ok){St&&(St.textContent=w.error||"\u5931\u6557\u3057\u307E\u3057\u305F");
return}const S=w.total||0,L=w.encrypted||0,P=w.unencrypted||0;let M=`Total: ${S} / Encrypted: ${L} /\
 Plain: ${P}`;if(w.samples&&w.samples.length){const I=w.samples.slice(0,8).map(F=>{const H=F.timestamp?
new Date(F.timestamp).toLocaleString():"";return`#${F.id} (${F.role||""}) ${H}`}).join(" / ");M+=`<d\
iv class="text-[10px] text-gray-400 mt-1">\u4F8B: ${I}</div>`}St&&(St.innerHTML=M)}catch{St&&(St.textContent=
"\u5931\u6557\u3057\u307E\u3057\u305F")}},"runEncScan"),ke=get("enc-scan-all");ke&&(ke.onclick=()=>ne(
null));const qe=get("enc-scan-thread");qe&&(qe.onclick=()=>currentThreadId?ne(currentThreadId):showToast(
"\u30B9\u30EC\u30C3\u30C9\u304C\u3042\u308A\u307E\u305B\u3093","error",!0));const Fe=get("admin-enc-\
list");let ht=null,yt=!1;const _t=l(f=>!f||!f.length?null:f.some(h=>!!h.is_encrypted),"computeThread\
EncryptedFromMessages"),ct=l(()=>{ht=_t(allMessages)},"refreshCurrentThreadEncStateFromMessages"),Ct=l(
async(f,h,{confirmPrompt:y=!0,reloadCurrent:w=!0}={})=>{if(!f)return showToast("\u30C1\u30E3\u30C3\u30C8\u304C\u3042\u308A\u307E\u305B\u3093",
"error",!0),!1;const S=h?"\u518D\u6697\u53F7\u5316":"\u5FA9\u53F7\u5316";if(y&&!confirm(`\u3053\u306E\u30C1\u30E3\u30C3\u30C8\u3092${S}\
\u3057\u307E\u3059\u304B\uFF1F`))return!1;yt=!0;try{const L=await apiFetch(`/api/admin/threads/${encodeURIComponent(
f)}/encryption`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({enable:h})}),
P=await L.json().catch(()=>({}));return L.ok?(showToast(`${S}\u3057\u307E\u3057\u305F\uFF08${P.changed||
0}\u4EF6\u3092\u5909\u63DB\uFF09`,"success"),ht=!!h,w&&currentThreadId&&String(currentThreadId)===String(
f)&&await loadMessages(currentThreadId,{preserveDraft:!0,silent:!0,skipHistory:!0}),Fe&&await et(),!0):
(showToast(P.error||`${S}\u306B\u5931\u6557\u3057\u307E\u3057\u305F`,"error",!0),!1)}catch{return showToast(
`${S}\u306B\u5931\u6557\u3057\u307E\u3057\u305F`,"error",!0),!1}finally{yt=!1}},"setAdminThreadEncry\
ption"),mt=l(f=>{if(!Fe)return;const h=f.threads||[];if(!h.length){Fe.innerHTML='<div class="text-[1\
1px] text-gray-400">\u30C1\u30E3\u30C3\u30C8\u304C\u3042\u308A\u307E\u305B\u3093\u3002</div>';return}
Fe.innerHTML=h.map(y=>{const w=y.encrypted_count>0?"enc":"plain",S=w==="enc"?"\u5FA9\u53F7\u5316":"\u518D\
\u6697\u53F7\u5316",L=w==="enc"?"bg-amber-600 hover:bg-amber-500":"bg-cyan-700 hover:bg-cyan-600",P=y.
updated_at?new Date(y.updated_at).toLocaleString():"",M=escapeHtml(String(y.thread_id)),I=currentThreadId&&
String(currentThreadId)===String(y.thread_id);return`<div class="flex items-center gap-2 bg-gray-800\
/60 border border-gray-700 rounded p-2">
                        <div class="flex-1 min-w-0">
                            <div class="font-bold text-gray-200 truncate" title="${escapeHtml(y.title||
"")}">${escapeHtml(y.title||"(\u7121\u984C)")}${I?' <span class="text-[10px] text-cyan-300 font-norm\
al">\uFF08\u8868\u793A\u4E2D\uFF09</span>':""}</div>
                            <div class="text-[10px] text-gray-500">${P} / \u30E1\u30C3\u30BB\u30FC\u30B8: ${y.
message_count} / \u6697\u53F7\u5316: ${y.encrypted_count}</div>
                        </div>
                        <button type="button" class="admin-enc-open bg-gray-700 hover:bg-gray-600 te\
xt-white px-2 py-1 rounded shrink-0" data-id="${M}" title="\u3053\u306E\u30C1\u30E3\u30C3\u30C8\u3092\u958B\u304F"><i class="fas fa-external-link\
-alt mr-1"></i>\u958B\u304F</button>
                        <button type="button" class="admin-enc-toggle ${L} text-white px-2 py-1 roun\
ded shrink-0" data-id="${M}" data-enable="${w==="enc"?"0":"1"}" data-progress-expected-slow="true">${S}\
</button>
                    </div>`}).join("")},"renderAdminEncThreads"),et=l(async()=>{if(Fe){Fe.innerHTML=
'<div class="text-[11px] text-gray-400"><i class="fas fa-spinner fa-spin mr-1"></i>\u8AAD\u307F\u8FBC\u307F\u4E2D...</div>';
try{const f=await apiFetch("/api/admin/threads",{cache:"no-store"}),h=await f.json().catch(()=>({}));
if(!f.ok){Fe.innerHTML=`<div class="text-[11px] text-red-400">${escapeHtml(h.error||"\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F")}\
</div>`;return}if(mt(h),currentThreadId&&Array.isArray(h.threads)){const y=h.threads.find(w=>String(
w.thread_id)===String(currentThreadId));y&&(ht=!!y.encrypted)}}catch{Fe.innerHTML='<div class="text-\
[11px] text-red-400">\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F</div>'}}},"l\
oadAdminEncThreads");get("admin-enc-load")&&(get("admin-enc-load").onclick=()=>et()),window.__loadAdminEncThreads=
et,window.__refreshAdminThreadEncState=ct,window.__setAdminThreadEncryption=Ct;const Kt=get("encrypt\
ion-status-admin-toggle");Kt&&Kt.addEventListener("click",f=>{f.preventDefault(),typeof toggleThreadEncryptionFromModal==
"function"&&toggleThreadEncryptionFromModal()}),Fe&&(Fe.onclick=async f=>{const h=f.target.closest("\
.admin-enc-open");if(h){f.preventDefault();const M=h.getAttribute("data-id");if(!M)return;typeof Ie==
"function"?Ie():typeof hideModal=="function"&&hideModal("settings-modal");try{await loadMessages(M)}catch{
showToast("\u30C1\u30E3\u30C3\u30C8\u3092\u958B\u3051\u307E\u305B\u3093\u3067\u3057\u305F","error",!0)}
return}const y=f.target.closest(".admin-enc-toggle");if(!y||yt)return;const w=y.getAttribute("data-i\
d"),S=y.getAttribute("data-enable")==="1";if(!confirm(`\u3053\u306E\u30C1\u30E3\u30C3\u30C8\u3092${S?
"\u518D\u6697\u53F7\u5316":"\u5FA9\u53F7\u5316"}\u3057\u307E\u3059\u304B\uFF1F`))return;y.disabled=!0;
const P=y.textContent;y.textContent="\u51E6\u7406\u4E2D...";try{await Ct(w,S,{confirmPrompt:!1,reloadCurrent:!0})}finally{
y.disabled=!1,y.textContent=P,await et()}}),get("file-input").onchange=f=>{const h=Array.from(f.target.
files||[]);f.target.value="",h.length&&handleFiles(h)},get("photo-input")&&(get("photo-input").onchange=
f=>{const h=Array.from(f.target.files||[]);f.target.value="",h.length&&handleFiles(h)});const dn=l(f=>{
const h=get("ban-appeal-list");if(h){if(!f||!f.length){h.innerHTML='<div class="text-[11px] text-gra\
y-500">\u73FE\u5728\u3001\u7533\u3057\u7ACB\u3066\u306F\u3042\u308A\u307E\u305B\u3093\u3002</div>';return}
h.innerHTML=f.map(y=>{const w=y.status||"new",S=y.admin_read_at?'<span class="text-[10px] text-gray-\
500 ml-2">\u65E2\u8AAD</span>':'<span class="text-[10px] text-yellow-300 ml-2">\u672A\u8AAD</span>',
L=y.created_at?new Date(y.created_at).toLocaleString():"",P=y.replied_at?new Date(y.replied_at).toLocaleString():
"",M=y.admin_reply||"";return`
                        <div class="border border-gray-700/70 rounded p-2 bg-gray-900/60" data-appea\
l-id="${y.id}">
                            <div class="flex items-center justify-between">
                                <div class="text-xs text-blue-200 font-bold">${escapeHtml(y.username||
"")}${S}</div>
                                <div class="text-[10px] text-gray-500">${escapeHtml(L)}</div>
                            </div>
                            <div class="text-[11px] text-gray-400 mt-1">Status: ${escapeHtml(w)}</di\
v>
                            <div class="text-xs text-gray-200 mt-2 whitespace-pre-wrap">${escapeHtml(
y.message||"")}</div>
                            <div class="text-[10px] text-gray-500 mt-2">BAN\u7406\u7531: ${escapeHtml(
y.ban_reason||"N/A")}</div>
                            ${y.evidence?`<details class="mt-2"><summary class="text-[10px] text-cya\
n-300 cursor-pointer">\u4E0D\u5BE9\u306A\u5C65\u6B74\uFF08\u8A18\u9332\uFF09\u3092\u8868\u793A</summary><pre class="mt-1 text-[10px] text-gray-300 whitespace-pr\
e-wrap bg-gray-950/70 border border-gray-700 rounded p-2 max-h-60 overflow-auto">${escapeHtml(y.evidence)}\
</pre></details>`:""}
                            <div class="mt-3">
                                <label class="text-[10px] text-gray-400">\u7BA1\u7406\u8005\u8FD4\u4FE1</label>
                                <textarea class="ban-appeal-reply w-full mt-1 bg-gray-800 border bor\
der-gray-700 rounded px-2 py-1 text-[11px] text-gray-100" rows="3" placeholder="\u8FD4\u4FE1\u5185\u5BB9">${escapeHtml(
M)}</textarea>
                                ${M?`<div class="text-[10px] text-gray-500 mt-1">\u8FD4\u4FE1\u65E5\u6642: ${escapeHtml(
P)}</div>`:""}
                            </div>
                            <div class="mt-2 flex flex-wrap gap-2">
                                <button class="ban-appeal-mark text-[10px] px-2 py-1 bg-gray-700 hov\
er:bg-gray-600 rounded" data-id="${y.id}">\u65E2\u8AAD</button>
                                <button class="ban-appeal-status text-[10px] px-2 py-1 bg-blue-700 h\
over:bg-blue-600 rounded" data-id="${y.id}" data-status="in_review">\u5BFE\u5FDC\u4E2D</button>
                                <button class="ban-appeal-status text-[10px] px-2 py-1 bg-green-700 \
hover:bg-green-600 rounded" data-id="${y.id}" data-status="resolved">\u5B8C\u4E86</button>
                                <button class="ban-appeal-status text-[10px] px-2 py-1 bg-red-700 ho\
ver:bg-red-600 rounded" data-id="${y.id}" data-status="rejected">\u5374\u4E0B</button>
                                <button class="ban-appeal-reply-send text-[10px] px-2 py-1 bg-sky-70\
0 hover:bg-sky-600 rounded" data-id="${y.id}">\u8FD4\u4FE1\u9001\u4FE1</button>
                                <button class="ban-appeal-block text-[10px] px-2 py-1 bg-rose-700 ho\
ver:bg-rose-600 rounded" data-id="${y.id}">\u7533\u3057\u7ACB\u3066\u30D6\u30ED\u30C3\u30AF</button>
                            </div>
                        </div>
                    `}).join("")}},"renderBanAppeals"),qt=l(async(f=!1)=>{if(!isAdminUser)return;const h=get(
"ban-appeal-count");if(h)try{const y=await apiFetch("/api/ban/appeals/summary",{cache:"no-store"});if(!y.
ok)return;const S=(await y.json()).unread_count||0;h.textContent=String(S),f&&S>0&&showToast(`BAN\u7570\u8B70\u7533\
\u3057\u7ACB\u3066\u304C${S}\u4EF6\u3042\u308A\u307E\u3059\u3002`,"success")}catch{}},"refreshBanApp\
ealSummary"),Ut=l(async()=>{if(!isAdminUser)return;const f=get("ban-appeal-list");if(f){f.innerHTML=
'<div class="text-[11px] text-gray-500">\u8AAD\u307F\u8FBC\u307F\u4E2D...</div>';try{const h=await apiFetch(
"/api/ban/appeals?limit=80",{cache:"no-store"});if(!h.ok)return;const y=await h.json();dn(y.items||[]),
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
const y=document.createElement("div");y.className="pt-2 border-t border-gray-700/60",y.innerHTML=`
                    <label class="text-xs text-gray-500 block">LLM\u6587\u5B57\u8D77\u3053\u3057\u30D7\u30ED\u30F3\u30D7\u30C8\uFF08LLM\u65B9\u5F0F\uFF09</label>
                    <textarea id="set-llm-transcribe-prompt" class="w-full h-24 bg-gray-800 border b\
order-gray-600 rounded px-2 py-2 text-xs text-white mt-1" placeholder=""></textarea>
                    <div class="flex items-center gap-2 mt-2">
                        <button type="button" id="reset-llm-transcribe-prompt" class="bg-gray-700 ho\
ver:bg-gray-600 text-white px-2 py-1 rounded text-[10px] font-bold btn-hover">\u65E2\u5B9A\u306B\u623B\u3059</button>
                        <div class="text-[10px] text-gray-500">LLM\u65B9\u5F0F\u306E\u30DE\u30A4\u30AF\u6587\u5B57\u8D77\u3053\u3057\u6642\u306E\u307F\u4F7F\u7528\u3002\u7A7A\u6B04\u3067\u4FDD\u5B58\u3059\u308B\u3068\u65E2\u5B9A\u6587\u9762\u3092\u4F7F\u3044\u307E\u3059\
\uFF08\u7121\u97F3\u6642\u306E\u5B89\u5168\u30AC\u30FC\u30C9\u306F\u5225\u9014\u81EA\u52D5\u4ED8\u4E0E\uFF09\u3002</div>
                    </div>
                `,h.appendChild(y);const w=get("reset-llm-transcribe-prompt");w&&(w.onclick=()=>{const S=get(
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
(f,h=!1)=>{const y=h?"w-full h-14 bg-gray-950 border border-gray-700 rounded p-2 text-[11px] text-gr\
ay-200":"w-full h-20 bg-gray-950 border border-gray-700 rounded p-2 text-xs text-gray-200";return Pe.
map(w=>{const S=w.barLocked===!0,L=w.barLabel||"MCP",P=S?`<div class="text-[10px] text-cyan-300/70 m\
t-1">\u3053\u306E\u9805\u76EE\u306E\u30AA\u30F3\u30FB\u30AA\u30D5\u306F\u30D7\u30ED\u30F3\u30D7\u30C8\u30D0\u30FC\u306E${L}\
\u30B9\u30A4\u30C3\u30C1\u306B\u9023\u52D5\u3057\u307E\u3059\uFF08\u30AA\u30D5\u6642\u306F\u6848\u5185\u6587\u306E\u6CE8\u5165\u3068\u30C4\u30FC\u30EB\u4ED8\u4E0E\u81EA\u4F53\u304C\u7121\u52B9\uFF09\u3002\u6587\u9762\u306F\u7DE8\u96C6\u3067\u304D\u307E\u3059\u3002</div>`:
"",M=S?`<input type="checkbox" id="${f}-auto-sys-${w.key}-enabled" class="accent-yellow-500 w-3 h-3"\
 disabled>`:`<input type="checkbox" id="${f}-auto-sys-${w.key}-enabled" class="accent-yellow-500 w-3\
 h-3">`;return`
                    <div class="rounded border border-gray-700 p-2 bg-gray-950/40">
                        <div class="flex items-center justify-between mb-1">
                            <div class="text-[11px] text-gray-300">${w.label}</div>
                            <label class="flex items-center gap-1 text-[10px] text-gray-500" ${S?`ti\
tle="\u30D7\u30ED\u30F3\u30D7\u30C8\u30D0\u30FC\u306E${L}\u30B9\u30A4\u30C3\u30C1\u306B\u9023\u52D5\u3057\u307E\u3059"`:
""}>
                                ${M}
                                <span>\u9069\u7528</span>
                            </label>
                        </div>
                        <textarea id="${f}-auto-sys-${w.key}-text" class="${y}" placeholder="\u81EA\u52D5\u6CE8\u5165\u6587\u8A00"\
></textarea>
                        ${w.hint?`<div class="text-[10px] text-gray-500 mt-1">${w.hint}</div>`:""}
                        ${P}
                    </div>
                `}).join("")},window.applyAutoSystemPromptConfigToForm=(f,h={})=>{Pe.forEach(y=>{const w=h&&
typeof h=="object"?h[y.key]||{}:{},S=get(`${f}-auto-sys-${y.key}-enabled`),L=get(`${f}-auto-sys-${y.
key}-text`);S&&(y.barLocked===!0?S.disabled=!0:S.checked=w.enabled!==!1),L&&(L.value=w.text||"",L.placeholder=
w.default_text||"\u81EA\u52D5\u6CE8\u5165\u6587\u8A00")}),typeof syncMcpAutoSysRows=="function"&&syncMcpAutoSysRows()};
const De=l((f,h=null)=>{if(h){const y=get(h);y&&(y.checked=!0)}Pe.forEach(y=>{const w=get(`${f}-auto\
-sys-${y.key}-enabled`),S=get(`${f}-auto-sys-${y.key}-text`);if(w&&(y.barLocked!==!0?w.checked=!0:w.
disabled=!0),S){const L=S.placeholder||"";S.value=L}}),typeof syncMcpAutoSysRows=="function"&&syncMcpAutoSysRows()},
"resetAutoSystemPromptConfigToCodeDefaults"),it=l(f=>{const h={};return Pe.forEach(y=>{const w=get(`${f}\
-auto-sys-${y.key}-enabled`),S=get(`${f}-auto-sys-${y.key}-text`);h[y.key]={enabled:y.barLocked===!0?
!0:w?w.checked:!0,text:S?S.value:""}}),h},"collectAutoSystemPromptConfigFromForm");window.collectAutoSystemPromptConfigFromForm=
it,window.ensureAutoSystemPromptSettingsCard=()=>{const f=get("set-global-sys-prompt-enabled"),h=f?f.
closest(".space-y-4"):null;if(!h||get("auto-sys-prompt-settings"))return;const y=document.createElement(
"div");y.id="auto-sys-prompt-settings",y.className="border-t border-gray-700 pt-3",y.innerHTML=`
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
                `,h.appendChild(y)},window.ensureThreadAutoSystemPromptCard=()=>{const f=get("thread\
-global-sys-prompt"),h=f?f.closest(".space-y-3"):null;if(!h||get("thread-auto-sys-prompt-settings"))
return;const y=document.createElement("div");y.id="thread-auto-sys-prompt-settings",y.className="bor\
der-t border-gray-700 pt-3",y.innerHTML=`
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
                `,h.appendChild(y)},st(),Ot(),Z();const pt=l(()=>{const f=get("set-default-model");if(!f)
return;const h=f.value;f.innerHTML="",MODELS.forEach(w=>{const S=document.createElement("optgroup");
S.label=w.category,(w.items||[]).forEach(L=>{const P=document.createElement("option");P.value=L.id,P.
textContent=L.name,S.appendChild(P)}),f.appendChild(S)});const y=userSettingsSnapshot&&userSettingsSnapshot.
default_model||h||"gemini-3.6-flash";y&&Array.from(f.options).some(w=>w.value===y)&&(f.value=y),syncSettingsModelPickerLabels()},
"populateDefaultModelOptions"),un=l(()=>{const f=get("set-default-vision-model");if(!f)return;const h=f.
value;f.innerHTML="",MODELS.forEach(w=>{const S=(w.items||[]).filter(P=>{const M=(P.id||"").toLowerCase();
return M.startsWith("gemini-")||M.startsWith("gpt-4o")||M.startsWith("claude-")||M.startsWith("grok-\
3")||["glm-5.3-flash","glm-5.3-flashx","glm-4.6v","glm-4.6v-flashx","glm-4.6v-flash","glm-4.5v"].includes(
M)});if(S.length===0)return;const L=document.createElement("optgroup");L.label=w.category,S.forEach(
P=>{const M=document.createElement("option");M.value=P.id,M.textContent=P.name+" \u2605",L.appendChild(
M)}),f.appendChild(L)});const y=userSettingsSnapshot&&userSettingsSnapshot.default_vision_model||h||
"gemini-3-flash-preview";y&&Array.from(f.options).some(w=>w.value===y)&&(f.value=y),syncSettingsModelPickerLabels()},
"populateDefaultVisionModelOptions"),Gt=l(f=>{if(!f)return;cacheUserSettings(f);const h=get("app-glo\
bal-sys-prompt-preview");h&&(h.value=f.global_system_prompt_effective||"");const y=get("app-global-s\
ys-prompt-preview-status");y&&(f.global_system_prompt_enabled===!1?y.textContent="\u73FE\u5728\u306F\u7121\u52B9\u5316\u3055\u308C\u3066\u3044\u307E\u3059\u3002":
f.global_system_prompt_uses_time_fallback?y.textContent="\u7BA1\u7406\u8005\u8A2D\u5B9A\u304C\u7A7A\u6B04\u306E\u305F\u3081\u3001\u6642\u523B\u306E\u65E2\u5B9A\u30D7\u30ED\u30F3\u30D7\u30C8\u304C\u9069\u7528\u3055\u308C\u3066\u3044\u307E\u3059\u3002":
y.textContent="\u7BA1\u7406\u8005\u304C\u8A2D\u5B9A\u3057\u305F\u5168\u4F53\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\u304C\u9069\u7528\u3055\u308C\u3066\u3044\u307E\u3059\u3002"),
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
!1);const w=get("bot-status");w&&(f.is_bot_banned?(w.textContent=`BAN\u4E2D: ${f.bot_ban_reason||"Bo\
t detection"}`,w.classList.remove("hidden"),w.classList.add("text-red-400")):w.classList.add("hidden")),
f&&f.theme_color?(applyThemeColor(f.theme_color,!0),syncThemeInputs(f.theme_color)):syncThemeInputs(
localStorage.getItem(THEME_STORAGE_KEY)||INITIAL_THEME_COLOR||THEME_DEFAULT),snapshotSidebarHistory(
"settings-theme-synced"),syncGeminiLocalPyDialogSetting(),syncCompressionSettingsUi(),get("set-usern\
ame")&&(get("set-username").value=f.username);const S=get("2fa-badge"),L=get("disable-2fa-btn");f.is_2fa_enabled?
(S.innerText="ENABLED",S.classList.replace("bg-gray-700","bg-green-600"),S.classList.replace("text-g\
ray-400","text-white"),L.classList.remove("hidden")):(S.innerText="DISABLED",S.classList.replace("bg\
-green-600","bg-gray-700"),S.classList.replace("text-white","text-gray-400"),L.classList.add("hidden")),
get("set-skip-2fa-google")&&(get("set-skip-2fa-google").checked=!!f.skip_2fa_on_google_login),get("s\
et-default-2fa-method")&&(get("set-default-2fa-method").value=f.default_2fa_method||"totp");const P=get(
"set-passkey-only-login"),M=get("passkey-only-note"),I=Array.isArray(f.passkey_credentials)?f.passkey_credentials:
[];if(N(I),P){P.checked=!!f.passkey_only_login;const X=I.length>0||!!f.has_webauthn;P.disabled=!X,X||
(P.checked=!1),M&&(X?M.classList.add("hidden"):M.classList.remove("hidden"))}const F=get("mig-status\
-box"),H=get("mig-progress-text"),V=get("mig-progress-bar");if((f.migration_status||"idle")==="proce\
ssing"){F.classList.remove("hidden");const X=(f.migration_progress||"").split("/");if(X.length===2){
const J=parseInt(X[0]||"0",10),ie=parseInt(X[1]||"0",10);H&&(H.innerText=`${J} / ${ie}`),V&&ie>0&&(V.
style.width=`${Math.min(100,Math.floor(J/ie*100))}%`)}}else F.classList.add("hidden"),V&&(V.style.width=
"0%"),H&&(H.innerText="");settingsModalLoaded=!0,setSettingsSaveEnabled(!0)},"populateSettingsFormFr\
omData");let Me=null;window.openSettingsModal=async(f={})=>{var P;const h=!!(f&&f.feedbackOnly);h&&!((P=
get("settings-modal"))!=null&&P.classList.contains("is-feedback-only"))?Me=activeSettingsTab||"gener\
al":h||(Me=null),settingsModalLoaded=!1,setSettingsSaveEnabled(!1),setSettingsModalFeedbackOnly(h),h&&
activateSettingsTabImmediate("feedback"),snapshotSidebarHistory("settings-open-before");const y=await ensureUserSettingsSnapshot();
y&&Gt(y);const w=get("search-box"),S=w?w.value:"";clearTimeout(searchTimeout);const L=get("settings-\
search");if(L&&(L.value=""),filterSettings(),h&&activateSettingsTabImmediate("feedback"),pt(),un(),showModal(
"settings-modal"),refreshSettingsTabsScroll(),requestAnimationFrame(()=>refreshSettingsTabsScroll()),
restoreThreadSearchValue(S,"restored-search-box-open"),revealPersistentSidebarLists(),snapshotSidebarHistory(
"settings-open-after"),[50,200,400,800].forEach(M=>{setTimeout(()=>{restoreThreadSearchValue(S,"rest\
ored-search-box-"+M+"ms"),snapshotSidebarHistory("settings-open-later-"+M+"ms")},M)}),syncAdaptiveBlurSettingsUi(),
loadStorageUsage(),loadSiteCacheUsage(),fe(),Ot(),typeof window.__loadAdminEncThreads=="function")try{
window.__loadAdminEncThreads()}catch{}location.pathname!=="/settings"&&history.pushState({modal:"set\
tings",from:location.pathname},"","/settings"),qt(!0),Ut(),y||(settingsModalLoaded=!1,setSettingsSaveEnabled(
!1),showToast("\u8A2D\u5B9A\u306E\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002\u9589\u3058\u3066\u518D\u5EA6\u958B\u3044\u3066\u304F\u3060\u3055\u3044",
"error",!0)),xn(),W(),K();try{loadMcpServers()}catch{}},window.openFeedbackOnlyModal=async()=>window.
openSettingsModal({feedbackOnly:!0});const Ie=l((f=!1)=>{if(settingsModelPickerTarget&&window.closeModelModal(
!0),snapshotSidebarHistory("settings-close-before"),hideModal("settings-modal"),revealPersistentSidebarLists(),
setSettingsModalFeedbackOnly(!1),Me){const h=Me;Me=null,activateSettingsTabImmediate(h)}snapshotSidebarHistory(
"settings-close-after"),setTimeout(()=>snapshotSidebarHistory("settings-close-later-300ms"),300),!f&&
location.pathname==="/settings"&&history.back()},"closeSettingsModal"),tt=l(()=>{const f=get("set-th\
eme-color"),h=get("set-theme-color-text"),y=get("theme-reset-btn"),w=document.querySelectorAll("#the\
me-presets .theme-swatch"),S=l((L,P=!0)=>{const M=normalizeHex(L);M&&(applyThemeColor(M,P),syncThemeInputs(
M))},"applyFromValue");f&&f.addEventListener("input",()=>S(f.value,!0)),h&&(h.addEventListener("chan\
ge",()=>{const L=normalizeHex(h.value);if(!L){syncThemeInputs(localStorage.getItem(THEME_STORAGE_KEY)||
THEME_DEFAULT);return}S(L,!0)}),h.addEventListener("keydown",L=>{L.key==="Enter"&&(L.preventDefault(),
h.blur())})),y&&(y.onclick=()=>S(THEME_DEFAULT,!0)),w.forEach(L=>{L.addEventListener("click",()=>S(L.
getAttribute("data-color"),!0))})},"bindThemeControls"),Tt=l(()=>{const f=get("reset-global-sys-prom\
pt");f&&(f.onclick=()=>{get("sys-prompt-text")&&(get("sys-prompt-text").value=""),get("set-global-sy\
s-prompt-enabled")&&(get("set-global-sys-prompt-enabled").checked=!1),showToast("\u30E6\u30FC\u30B6\u30FC\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u30EA\u30BB\u30C3\u30C8\u3057\
\u307E\u3057\u305F\uFF08\u4FDD\u5B58\u3057\u3066\u304F\u3060\u3055\u3044\uFF09","success")});const h=get(
"reset-thread-sys-prompt");h&&(h.onclick=()=>{get("thread-global-sys-prompt")&&(get("thread-global-s\
ys-prompt").value=""),get("thread-global-sys-prompt-enabled")&&(get("thread-global-sys-prompt-enable\
d").checked=!1),showToast("\u30E6\u30FC\u30B6\u30FC\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u30EA\u30BB\u30C3\u30C8\u3057\u307E\u3057\u305F\uFF08\u4FDD\u5B58\u3057\u3066\u304F\u3060\u3055\u3044\uFF09",
"success")});const y=get("reset-set-auto-sys-prompt-defaults");y&&(y.onclick=()=>{De("set","set-appl\
y-auto-sys-prompt-notices"),showToast("\u81EA\u52D5\u6CE8\u5165\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u65E2\u5B9A\u5024\u306B\u623B\u3057\u307E\u3057\u305F\uFF08\u4FDD\u5B58\u3057\u3066\u304F\u3060\u3055\u3044\uFF09",
"success")});const w=get("reset-thread-auto-sys-prompt-defaults");w&&(w.onclick=()=>{De("thread","th\
read-apply-auto-sys-prompt-notices"),showToast("\u81EA\u52D5\u6CE8\u5165\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u65E2\u5B9A\u5024\u306B\u623B\u3057\u307E\u3057\u305F\uFF08\u4FDD\u5B58\u3057\u3066\u304F\u3060\u3055\u3044\uFF09",
"success")})},"bindSystemPromptControls");get("settings-btn").onclick=()=>{openSettingsModal()},get(
"close-settings-btn").onclick=()=>Ie();const Mt=get("settings-header-close");Mt&&(Mt.onclick=()=>Ie());
const At=get("settings-search");At&&(At.addEventListener("input",filterSettings),At.addEventListener(
"keydown",f=>{if(f.key==="Enter"){const h=get("tab-"+activeSettingsTab);if(!h)return;const y=h.querySelector(
":scope > .settings-match");y&&y.scrollIntoView({behavior:"smooth",block:"start"})}}));const an=get(
"settings-search-clear");an&&an.addEventListener("click",()=>{At&&(At.value="",filterSettings(),At.focus())}),
tt(),Tt(),bindModelApiKeySettingsControls(),syncGeminiLocalPyDialogSetting(),syncCompressionSettingsUi();
const Kn=get("set-gemini-local-python-dialog");Kn&&(Kn.onchange=()=>setGeminiLocalPyDialogEnabled(Kn.
checked));const ui=get("set-gemini-backend");ui&&(ui.onchange=()=>{syncGeminiBackendUi(),typeof window.
toggleOptions=="function"&&window.toggleOptions()});const pi=get("set-admin-api-key-mode");pi&&(pi.onchange=
()=>syncAdminApiKeyModeUi());const Jn=get("set-temp-chat-timeout-seconds");Jn&&(Jn.onchange=()=>{applyTemporaryChatTimeoutSeconds(
Jn.value)});const mi=get("slash-command-cancel-btn");mi&&(mi.onclick=()=>{hidePendingSlashCommandIndicator();
const f=get("prompt-input");f&&f.focus()}),syncGeminiBackendUi(),syncAdminApiKeyModeUi(),get("save-s\
ettings-btn").onclick=async()=>{var M;if(!settingsModalLoaded){showToast("\u8A2D\u5B9A\u3092\u8AAD\u307F\u8FBC\u307F\u4E2D\u3067\u3059\u3002\u5B8C\u4E86\u3059\u308B\u307E\u3067\u304A\u5F85\u3061\u304F\u3060\u3055\u3044",
"error",!0);return}const f=get("set-username"),h=get("set-password"),y=readPromptBarModeFromForm(),w={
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
"set-default-math-steps")?get("set-default-math-steps").checked:!1,compact_prompt_mode:y.compact_prompt_mode,
minimal_prompt_mode:y.minimal_prompt_mode,use_sw_cache:get("set-use-sw-cache")?get("set-use-sw-cache").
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
"set-default-2fa-method").value:"totp",new_username:f?f.value:null,new_password:h?h.value:null},S=get(
"set-e2ee")?get("set-e2ee").checked:!1,L=userSettingsSnapshot&&Object.prototype.hasOwnProperty.call(
userSettingsSnapshot,"enable_e2ee")?!!userSettingsSnapshot.enable_e2ee:!!(window.CHAT_CONFIG&&window.
CHAT_CONFIG.enableE2EE);S!==L&&(w.enable_e2ee=S),get("set-openai")&&(w.openai_key=get("set-openai").
value),get("set-gemini")&&(w.gemini_key=get("set-gemini").value),get("set-gemini-free")&&(w.gemini_free_key=
get("set-gemini-free").value),get("set-deepseek")&&(w.deepseek_key=get("set-deepseek").value),get("s\
et-zai")&&(w.zai_key=get("set-zai").value),get("set-kimi")&&(w.kimi_key=get("set-kimi").value),get("\
set-mistral")&&(w.mistral_key=get("set-mistral").value),get("set-ideogram")&&(w.ideogram_key=get("se\
t-ideogram").value),get("set-sarashina")&&(w.sarashina_key=get("set-sarashina").value),get("set-anth\
ropic")&&(w.anthropic_key=get("set-anthropic").value),w.model_api_keys=normalizeModelApiKeyMap(modelApiKeyMap),
get("set-gemini-backend")&&(w.gemini_backend=normalizeGeminiBackend(get("set-gemini-backend").value)),
get("set-gemini-vertex-project")&&(w.gemini_vertex_project=get("set-gemini-vertex-project").value),get(
"set-gemini-vertex-location")&&(w.gemini_vertex_location=get("set-gemini-vertex-location").value),get(
"set-gemini-vertex-credentials-json")&&(w.gemini_vertex_credentials_json=get("set-gemini-vertex-cred\
entials-json").value),get("set-xai")&&(w.xai_key=get("set-xai").value),get("set-google-key")&&(w.google_key=
get("set-google-key").value),get("set-google-project")&&(w.google_project=get("set-google-project").
value),get("set-admin-api-key-mode")&&(w.admin_api_key_mode=normalizeAdminApiKeyMode(get("set-admin-\
api-key-mode").value)),get("set-bot-detect")&&(w.bot_detection_enabled=get("set-bot-detect").checked),
get("set-bot-detect-global")&&(w.bot_detection_global_enabled=get("set-bot-detect-global").checked);
const P=await apiFetch(CHAT_CONFIG.urls.handleSettings,{method:"POST",headers:{"Content-Type":"appli\
cation/json"},body:JSON.stringify(w)});if(P.ok){let I="\u8A2D\u5B9A\u3092\u4FDD\u5B58\u3057\u307E\u3057\u305F";
try{const ee=await P.json();ee&&ee.message&&(I=ee.message)}catch{}cacheUserSettings(Object.assign({},
userSettingsSnapshot||{},{light_mode_enabled:!!w.light_mode_enabled,liquid_glass_enabled:!!w.liquid_glass_enabled,
math_steps_enabled:!!w.math_steps_enabled,default_math_steps:!!w.default_math_steps})),typeof window.
applyMathStepsSettings=="function"&&(window.applyMathStepsSettings({math_steps_enabled:!!w.math_steps_enabled}),
w.math_steps_enabled||setMathStepsEnabled(!1,{persist:!1})),window.applySavedUserSystemPromptSettings(
{system_prompt:w.system_prompt,system_prompt_enabled:w.system_prompt_enabled,apply_global_system_prompt:w.
apply_global_system_prompt,apply_auto_system_prompt_notices:w.apply_auto_system_prompt_notices,auto_system_prompt_notices_config:w.
auto_system_prompt_notices_config}),Ie();const F=currentUsername,H=CHAT_CONFIG.enableE2EE;enterToSend=
w.enter_to_send,autoSearchOnLinks=w.auto_search_on_links;const V=useSwCache;useSwCache=w.use_sw_cache,
window.CHAT_CONFIG&&(window.CHAT_CONFIG.clearCacheOnVersionUpdate=!!w.clear_cache_on_version_update),
compactPromptMode=w.compact_prompt_mode,minimalPromptMode=w.minimal_prompt_mode,voiceStudioUiEnabled=
w.voice_studio_ui!==!1,temporaryChatTimeoutSeconds=w.temp_chat_timeout_seconds,applyThemeColor(w.theme_color,
!0),syncThemeInputs(w.theme_color),applyLightMode(w.light_mode_enabled),applyLiquidGlassMode(w.liquid_glass_enabled),
applyAdaptiveBlurPreference(get("set-background-blur-mode")?get("set-background-blur-mode").value:adaptiveBlurPreferenceMode),
minimalPromptMode?setMinimalPromptMode(!0):setCompactPromptMode(compactPromptMode),updateStsUi(),V!==
useSwCache&&applyCacheMode(useSwCache,{forceCleanup:!useSwCache}),showToast(I,"success"),syncClientDebugLogToggle(
w.enable_client_debug_log,"settings saved"),syncHeaderFeedbackButtonVisibility(w.show_header_feedback_button),
w.new_username&&w.new_username!==F?setTimeout(()=>location.reload(),1e3):w.new_password&&showToast("\
\u30D1\u30B9\u30EF\u30FC\u30C9\u3092\u5909\u66F4\u3057\u307E\u3057\u305F\u3002\u6B21\u56DE\u30ED\u30B0\u30A4\u30F3\u6642\u304B\u3089\u6709\u52B9\u3067\u3059\u3002",
"info")}else{let I={};try{I=await P.json()}catch{}showToast(I.error||"\u8A2D\u5B9A\u306E\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}},get("disable-2fa-btn").onclick=async()=>{if(confirm("Disable 2FA?"))if((await apiFetch(
CHAT_CONFIG.urls.handleSettings,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.
stringify({disable_2fa:!0})})).ok){showToast("2FA\u3092\u7121\u52B9\u5316\u3057\u307E\u3057\u305F","\
success"),get("disable-2fa-btn").classList.add("hidden");const h=get("2fa-badge");h&&(h.innerText="D\
ISABLED",h.className="px-2 py-0.5 rounded text-xs font-bold bg-gray-700 text-gray-400")}else showToast(
"2FA\u306E\u7121\u52B9\u5316\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",!0)},get("bot-unban-\
btn")&&(get("bot-unban-btn").onclick=async()=>{const f=get("bot-unban-username"),h=f?f.value.trim():
"";if(!h){showToast("\u30E6\u30FC\u30B6\u30FC\u540D\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}if(!confirm(`\u30E6\u30FC\u30B6\u30FC ${h} \u306EBAN\u3092\u89E3\u9664\u3057\u307E\u3059\u304B\uFF1F`))
return;const y=await apiFetch("/api/bot/unban",{method:"POST",headers:{"Content-Type":"application/j\
son"},body:JSON.stringify({username:h,mode:"single"})}),w=await y.json(),S=get("bot-unban-result");if(y.
ok&&w&&w.status==="ok")S&&(S.textContent=`${h} \u306EBAN\u3092\u5358\u72EC\u89E3\u9664\u3057\u307E\u3057\u305F`,
S.classList.remove("hidden")),f&&(f.value="");else{const L=w&&w.error?w.error:"\u89E3\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F";
showToast(L,"error",!0)}}),get("bot-unban-linked-btn")&&(get("bot-unban-linked-btn").onclick=async()=>{
const f=get("bot-unban-username"),h=f?f.value.trim():"";if(!h){showToast("\u30E6\u30FC\u30B6\u30FC\u540D\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}if(!confirm(`\u30E6\u30FC\u30B6\u30FC ${h} \u306E\u9023\u9396BAN\u3092\u89E3\u9664\u3057\u307E\u3059\u304B\uFF1F`))
return;const y=await apiFetch("/api/bot/unban",{method:"POST",headers:{"Content-Type":"application/j\
son"},body:JSON.stringify({username:h,mode:"linked"})}),w=await y.json(),S=get("bot-unban-result");if(y.
ok&&w&&w.status==="ok")S&&(S.textContent=`${h} \u306E\u9023\u9396BAN\u3092\u89E3\u9664\u3057\u307E\u3057\u305F`,
S.classList.remove("hidden")),f&&(f.value="");else{const L=w&&w.error?w.error:"\u89E3\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F";
showToast(L,"error",!0)}}),get("bot-speed-test-btn")&&(get("bot-speed-test-btn").onclick=async()=>{const f=get(
"bot-speed-test-btn"),h=get("bot-speed-test-result");f&&(f.disabled=!0),f&&f.classList.add("opacity-\
60","cursor-not-allowed"),h&&(h.classList.remove("hidden"),h.textContent="\u5B9F\u884C\u4E2D...");try{
const y=l(le=>{h&&(h.textContent=le)},"setBox"),w=l(()=>`${Date.now()}_${Math.random().toString(36).
slice(2)}`,"cacheBust"),S=l((le,be)=>!le||!be||be<=0?0:le*8/(be/1e3)/1e3/1e3,"toMbps"),L=l(le=>Number.
isFinite(le)?`${le.toFixed(0)} ms`:"-","fmtMs"),P=l(le=>Number.isFinite(le)?`${le.toFixed(le>=100?0:
1)} Mbps`:"-","fmtMbps"),M=l(async(le,be)=>{const ye=await le.json().catch(()=>({}));return ye&&ye.error?
ye.error:be},"parseErr"),I=[];y("\u6E2C\u5B9A\u4E2D... ping");for(let le=0;le<4;le++){const be=performance.
now(),ye=await apiFetch(`/api/speedtest/ping?_=${w()}`,{cache:"no-store"}),Re=performance.now();if(!ye.
ok)throw new Error(await M(ye,"ping_failed"));await ye.json().catch(()=>({})),I.push(Re-be)}const F=I.
reduce((le,be)=>le+be,0)/Math.max(1,I.length),H=Math.min(...I),V=l(async le=>{const be=performance.now(),
ye=await apiFetch(`/api/speedtest/download?bytes=${le}&_=${w()}`,{cache:"no-store"});if(!ye.ok)throw new Error(
await M(ye,"download_failed"));const Re=await ye.arrayBuffer(),Je=performance.now();return{bytes:Re.
byteLength||le,ms:Je-be,mbps:S(Re.byteLength||le,Je-be)}},"runDownload");y(`\u6E2C\u5B9A\u4E2D... ping ${L(
F)}
\u6E2C\u5B9A\u4E2D... download`);const ee=[];for(const le of[2*1024*1024,8*1024*1024])ee.push(await V(
le)),y(`\u6E2C\u5B9A\u4E2D... ping ${L(F)}
download ${P(Math.max(...ee.map(be=>be.mbps)))}
\u6E2C\u5B9A\u4E2D... upload`);const X=Math.max(...ee.map(le=>le.mbps)),J=l(async le=>{const be=new Uint8Array(
le),ye=performance.now(),Re=await apiFetch(`/api/speedtest/upload?_=${w()}`,{method:"POST",headers:{
"Content-Type":"application/octet-stream"},body:be,cache:"no-store"}),Je=performance.now();if(!Re.ok)
throw new Error(await M(Re,"upload_failed"));const Ze=await Re.json().catch(()=>({})),at=Number(Ze.bytes_received||
le)||le;return{bytes:at,ms:Je-ye,mbps:S(at,Je-ye),serverMs:Number(Ze.server_elapsed_ms||0)||0}},"run\
Upload"),ie=[];for(const le of[1*1024*1024,4*1024*1024])ie.push(await J(le));const Y=Math.max(...ie.
map(le=>le.mbps)),he=["\u7D50\u679C (\u30D6\u30E9\u30A6\u30B6\u21D4\u3053\u306E\u30B5\u30FC\u30D0\u30FC)",
`Ping (avg/min): ${L(F)} / ${L(H)}`,`Download (best): ${P(X)}`,`Upload (best): ${P(Y)}`,`Download ru\
ns: ${ee.map(le=>`${Math.round(le.bytes/1024/1024)}MB=${P(le.mbps)}`).join(", ")}`,`Upload runs: ${ie.
map(le=>`${Math.round(le.bytes/1024/1024)}MB=${P(le.mbps)}`).join(", ")}`,"\u6CE8\u8A18: fast.com \u306E\u3088\u3046\u306A\u30A4\u30F3\u30BF\u30FC\u30CD\u30C3\u30C8\u5168\
\u4F53\u306E\u901F\u5EA6\u3067\u306F\u306A\u304F\u3001\u3053\u306E\u30A2\u30D7\u30EA\u30B5\u30FC\u30D0\u30FC\u307E\u3067\u306E\u56DE\u7DDA\u901F\u5EA6\u306E\u76EE\u5B89\u3067\u3059\u3002"];
y(he.join(`
`)),showToast("\u56DE\u7DDA\u901F\u5EA6\u30C6\u30B9\u30C8\u3092\u5B9F\u884C\u3057\u307E\u3057\u305F",
"success")}catch(y){h&&(h.textContent=`\u30A8\u30E9\u30FC: ${y&&y.message?y.message:"\u56DE\u7DDA\u901F\u5EA6\u30C6\u30B9\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F"}`),
showToast("\u56DE\u7DDA\u901F\u5EA6\u30C6\u30B9\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F","er\
ror",!0)}finally{f&&(f.disabled=!1,f.classList.remove("opacity-60","cursor-not-allowed"))}}),get("ba\
n-appeal-refresh")&&(get("ban-appeal-refresh").onclick=()=>Ut()),get("ban-appeal-mark-read")&&(get("\
ban-appeal-mark-read").onclick=()=>Te()),get("ban-appeal-list")&&get("ban-appeal-list").addEventListener(
"click",async f=>{const h=f.target.closest("button");if(!h)return;const y=h.getAttribute("data-id");
if(h.classList.contains("ban-appeal-mark")){y&&await Te([Number(y)]);return}if(h.classList.contains(
"ban-appeal-status")){const w=h.getAttribute("data-status");y&&w&&await ze({id:Number(y),status:w});
return}if(h.classList.contains("ban-appeal-reply-send")){const w=h.closest("[data-appeal-id]"),S=w?w.
querySelector(".ban-appeal-reply"):null,L=S?S.value:"";y&&await ze({id:Number(y),admin_reply:L});return}
if(h.classList.contains("ban-appeal-block")){if(!confirm("\u3053\u306E\u30E6\u30FC\u30B6\u30FC\u306E\u7570\u8B70\u7533\u3057\u7ACB\u3066\u3092\u30D6\u30ED\u30C3\u30AF\u3057\u307E\u3059\u304B\uFF1F"))
return;const w=prompt("\u30D6\u30ED\u30C3\u30AF\u7406\u7531 (\u4EFB\u610F)")||"";y&&await ze({id:Number(
y),block_user:!0,block_reason:w});return}}),get("upload-modal-close")&&(get("upload-modal-close").onclick=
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
!f||f.classList.contains("hidden")||(applyMarkerTransform(),renderCropOverlay())});const Ui=l(()=>{const f=get(
"upload-modal");return!!(f&&!f.classList.contains("hidden"))},"isUploadModalOpen"),vn=get("drop-over\
lay");let Tn=0;const Gi=l(()=>{Ui()||vn&&(vn.classList.remove("hidden"),vn.classList.add("flex"))},"\
showDropOverlay"),Mn=l(()=>{Tn=0,vn&&(vn.classList.add("hidden"),vn.classList.remove("flex"))},"hide\
DropOverlay");window.hideDropOverlay=Mn;const Zt=get("upload-dropzone");Zt&&(Zt.addEventListener("dr\
agover",f=>{f.preventDefault(),Zt.classList.add("dragover")}),Zt.addEventListener("dragleave",()=>{Zt.
classList.remove("dragover")}),Zt.addEventListener("drop",f=>{f.preventDefault(),f.stopPropagation(),
Zt.classList.remove("dragover"),Mn();const h=f.dataTransfer?f.dataTransfer.files:null;h&&h.length&&handleFiles(
h)})),window.addEventListener("dragenter",f=>{!f.dataTransfer||!f.dataTransfer.types||!f.dataTransfer.
types.includes("Files")||(Tn+=1,Gi())}),window.addEventListener("dragover",f=>{!f.dataTransfer||!f.dataTransfer.
types||!f.dataTransfer.types.includes("Files")||f.preventDefault()}),window.addEventListener("dragle\
ave",f=>{!f.dataTransfer||!f.dataTransfer.types||!f.dataTransfer.types.includes("Files")||(Tn=Math.max(
0,Tn-1),(Tn===0||!f.relatedTarget||f.clientY<=0||f.clientX<=0||f.clientX>=window.innerWidth||f.clientY>=
window.innerHeight)&&Mn())}),window.addEventListener("dragend",()=>{Mn()}),window.addEventListener("\
drop",f=>{Mn(),!(!f.dataTransfer||!f.dataTransfer.files||f.dataTransfer.files.length===0)&&(f.preventDefault(),
!(Zt&&Zt.contains(f.target))&&handleFiles(f.dataTransfer.files))});const fi=get("bot-admin-modal"),Wi=l(
f=>{const h=get("bot-admin-list");if(h){if(h.innerHTML="",!f||!f.length){h.innerHTML='<div class="te\
xt-xs text-gray-400">\u8A72\u5F53\u30E6\u30FC\u30B6\u30FC\u304C\u3044\u307E\u305B\u3093\u3002</div>';
return}f.forEach((y,w)=>{const S=!!y.is_bot_banned,L=y.bot_detection_enabled!==!1,P=Number(y.lock_remaining_seconds)||
0,M=document.createElement("div");M.className="flex flex-wrap items-center gap-2 bg-gray-900 border \
border-gray-700 rounded p-2 text-xs model-list-animate",M.style.animationDelay=`${Math.min(w,12)*.02}\
s`,M.innerHTML=`
                        <div class="flex-1 min-w-0">
                            <div class="text-gray-200 font-bold bot-log-wrap">${escapeHtml(y.username)}\
</div>
                            <div class="text-[10px] text-gray-500">${S?"BAN\u4E2D":"\u6B63\u5E38"}${P?
`\u30FB\u30ED\u30C3\u30AF\u4E2D\uFF08\u6B8B\u308A${Math.ceil(P/60)}\u5206\uFF09`:""} ${y.bot_ban_reason?
" / "+escapeHtml(y.bot_ban_reason):""}</div>
                        </div>
                        <button class="bot-toggle-detect bg-gray-700 hover:bg-gray-600 text-white px\
-2 py-1 rounded" data-user="${escapeHtml(y.username)}" data-enabled="${L?"1":"0"}">${L?"\u691C\u51FAON":
"\u691C\u51FAOFF"}</button>
                        <button class="bot-toggle-ban ${S?"bg-green-600 hover:bg-green-500":"bg-red-\
600 hover:bg-red-500"} text-white px-2 py-1 rounded" data-user="${escapeHtml(y.username)}" data-bann\
ed="${S?"1":"0"}">${S?"\u5358\u72EC\u89E3\u9664":"BAN"}</button>                        ${S?`<button\
 class="bot-toggle-unban-linked bg-rose-600 hover:bg-rose-500 text-white px-2 py-1 rounded" data-use\
r="${escapeHtml(y.username)}">\u9023\u9396\u89E3\u9664</button>`:""}
                        ${y.is_admin?"":`<button class="bot-delete-account bg-red-800 hover:bg-red-7\
00 text-white px-2 py-1 rounded" data-progress-expected-slow="true" data-user="${escapeHtml(y.username)}\
">\u524A\u9664</button>`}
                    `,h.appendChild(M)})}},"renderBotUsers"),Ln=l(async(f="")=>{const h=get("bot-adm\
in-list");h&&(h.innerHTML='<div class="text-xs text-gray-400 py-2"><i class="fas fa-spinner fa-spin \
mr-1"></i>\u8AAD\u307F\u8FBC\u307F\u4E2D...</div>');try{const y=await apiFetch(`/api/bot/users?q=${encodeURIComponent(
f)}`),w=await y.json();y.ok&&w&&w.users?Wi(w.users):(h&&(h.innerHTML='<div class="text-xs text-red-4\
00">\u30E6\u30FC\u30B6\u30FC\u4E00\u89A7\u306E\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002</div>'),
showToast("\u30E6\u30FC\u30B6\u30FC\u4E00\u89A7\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0))}catch{h&&(h.innerHTML='<div class="text-xs text-red-400">\u30E6\u30FC\u30B6\u30FC\u4E00\u89A7\u306E\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002</div>'),
showToast("\u30E6\u30FC\u30B6\u30FC\u4E00\u89A7\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}},"loadBotUsers"),Qn=l(async()=>{if(!isAdminUser||!(get("bot-admin-modal")||fi))return;const h=get(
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
window.closeBotAdminModal=(f=!1)=>{(get("bot-admin-modal")||fi)&&hideModal("bot-admin-modal"),!f&&location.
pathname==="/admin-bots"&&history.back()},get("bot-admin-open")&&(get("bot-admin-open").onclick=()=>{
Qn()}),get("bot-admin-close")&&(get("bot-admin-close").onclick=()=>closeBotAdminModal()),get("bot-ad\
min-search-btn")&&(get("bot-admin-search-btn").onclick=async()=>{await Ln(get("bot-admin-search")?get(
"bot-admin-search").value.trim():"")}),get("bot-admin-refresh-btn")&&(get("bot-admin-refresh-btn").onclick=
async()=>{await Ln("")}),get("bot-admin-search")&&get("bot-admin-search").addEventListener("keydown",
async f=>{f.key==="Enter"&&await Ln(get("bot-admin-search").value.trim())}),get("bot-admin-list")&&(get(
"bot-admin-list").onclick=async f=>{const h=f.target.closest("button");if(!h)return;const y=h.getAttribute(
"data-user");if(!y)return;let w;if(h.classList.contains("bot-toggle-detect")){const S=h.getAttribute(
"data-enabled")!=="1";w=await apiFetch("/api/bot/update",{method:"POST",headers:{"Content-Type":"app\
lication/json"},body:JSON.stringify({username:y,action:"toggle_detection",enabled:S})})}else if(h.classList.
contains("bot-toggle-ban"))if(h.getAttribute("data-banned")==="1")w=await apiFetch("/api/bot/update",
{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({username:y,action:"u\
nban"})});else{if(!confirm(`\u30E6\u30FC\u30B6\u30FC ${y} \u3092BAN\u3057\u307E\u3059\u304B\uFF1F`))
return;w=await apiFetch("/api/bot/update",{method:"POST",headers:{"Content-Type":"application/json"},
body:JSON.stringify({username:y,action:"ban",reason:"Admin ban"})})}else if(h.classList.contains("bo\
t-toggle-unban-linked")){if(!confirm(`\u30E6\u30FC\u30B6\u30FC ${y} \u306E\u9023\u9396BAN\u3092\u89E3\u9664\u3057\u307E\u3059\u304B\uFF1F`))
return;w=await apiFetch("/api/bot/update",{method:"POST",headers:{"Content-Type":"application/json"},
body:JSON.stringify({username:y,action:"unban_linked"})})}else if(h.classList.contains("bot-delete-a\
ccount")){if(!confirm(`\u30E6\u30FC\u30B6\u30FC ${y} \u306E\u30A2\u30AB\u30A6\u30F3\u30C8\u3092\u5B8C\u5168\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F
\u95A2\u9023\u30C7\u30FC\u30BF\u3082\u5373\u6642\u524A\u9664\u3055\u308C\u3001\u3053\u306E\u64CD\u4F5C\u306F\u53D6\u308A\u6D88\u305B\u307E\u305B\u3093\u3002`))
return;w=await apiFetch("/api/bot/update",{method:"POST",headers:{"Content-Type":"application/json"},
body:JSON.stringify({username:y,action:"delete_account"})})}if(w){if(w.status===404)showToast(`\u30E6\u30FC\u30B6\u30FC ${y}\
 \u306F\u65E2\u306B\u898B\u3064\u304B\u308A\u307E\u305B\u3093\uFF08\u524A\u9664\u3055\u308C\u305F\u53EF\u80FD\u6027\u304C\u3042\u308A\u307E\u3059\uFF09`,
"error",!0);else if(w.ok){if(h.classList.contains("bot-delete-account")&&(showToast(`\u30E6\u30FC\u30B6\u30FC ${y}\
 \u3092\u524A\u9664\u3057\u307E\u3057\u305F`,"success"),y===currentUsername)){location.href="/";return}}else{
let S={};try{S=await w.json()}catch{}showToast(S.error==="admin_account"?"\u7BA1\u7406\u8005\u30A2\u30AB\u30A6\u30F3\u30C8\u306F\u524A\u9664\u3067\u304D\u307E\u305B\u3093":
S.error||"\u30A8\u30E9\u30FC\u304C\u767A\u751F\u3057\u307E\u3057\u305F","error",!0)}await Ln(get("bo\
t-admin-search")?get("bot-admin-search").value.trim():"")}});const on={"/settings":{id:"settings-mod\
al",open:l(()=>window.openSettingsModal(),"open")},"/upload":{id:"upload-modal",open:l(()=>openUploadModal(),
"open")},"/library":{id:"lib-modal",open:l(()=>{Bi(!1),showModal("lib-modal"),loadLibraryFiles()},"o\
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
-bot-logs":{id:"bot-log-modal",open:l(()=>Zn(),"open")}};on["/gem"]=on["/skill"];const hi=l((f,h=!1)=>{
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
f);break;case"api-key-required-modal":{const w=get("api-key-modal-cancel-btn");w&&typeof w.onclick==
"function"?w.click():hideModal(f);break}case"lyria-studio-modal":window.closeLyriaStudio&&window.closeLyriaStudio();
break;case"voice-studio-modal":window.AudioSettingsPopover&&window.AudioSettingsPopover.close();break;case"\
version-update-modal":const y=localStorage.getItem("app_version")||"";y&&localStorage.setItem("versi\
on_notified",y),hideModal(f);break;default:hideModal(f);break}},"closeModalById");window.addEventListener(
"popstate",f=>{var P,M;const h=(P=f.state)==null?void 0:P.settingsModelPicker;if(location.pathname===
"/settings"&&settingsModelPickerTargets.includes(h)){const I=l(()=>openSettingsModelPicker(h,!0),"re\
storePicker");(M=get("settings-modal"))!=null&&M.classList.contains("modal-open")?I():window.openSettingsModal().
then(()=>{var F;location.pathname==="/settings"&&((F=history.state)==null?void 0:F.settingsModelPicker)===
h&&I()});return}settingsModelPickerTarget&&window.closeModelModal(!0);let y=!1;Object.values(on).forEach(
I=>{const F=get(I.id);F&&F.classList.contains("modal-open")&&location.pathname!==Object.keys(on).find(
H=>on[H].id===I.id)&&(hi(I.id,!0),y=!0)});const w=location.pathname.match(/^\/c\/(.+)$/),S=location.
pathname.match(/^\/p\/(.+)$/);if(w){const I=decodeURIComponent(w[1]);String(currentThreadId)!==String(
I)&&loadMessages(I,{skipHistory:!0})}else if(S){const I=decodeURIComponent(S[1]);typeof window.openProjectView==
"function"&&window.openProjectView(I,{skipHistory:!0})}else location.pathname==="/"&&(typeof window.
closeProjectView=="function"&&window.closeProjectView({skipHistory:!0}),currentThreadId&&startNewChat(
{skipHistory:!0}));const L=on[location.pathname];if(L){const I=get(L.id);I&&!I.classList.contains("m\
odal-open")&&L.open()}}),document.addEventListener("keydown",f=>{f.key==="Escape"&&settingsModelPickerTarget&&
(f.preventDefault(),window.closeModelModal())});const gi=location.pathname;on[gi]&&(history.replaceState(
{},"","/"),setTimeout(()=>on[gi].open(),500)),get("easy-login-generate")&&(get("easy-login-generate").
onclick=async()=>{const f=get("easy-login-mins"),h=f?parseInt(f.value||"5",10):5;if(!confirm(`\u7C21\u6613\u30ED\u30B0\u30A4\u30F3\
\u3092${h}\u5206\u9593\u6709\u52B9\u306B\u3057\u307E\u3059\u304B\uFF1F`))return;const w=await(await apiFetch(
"/api/easy_login",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({minutes:h})})).
json();w&&w.temp_password?(get("easy-login-code").textContent=w.temp_password,get("easy-login-exp").
textContent=w.expires_at||"",get("easy-login-result").classList.remove("hidden")):showToast("\u7C21\u6613\u30ED\u30B0\u30A4\u30F3\u306E\
\u767A\u884C\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",!0)}),get("easy-login-cancel")&&(get(
"easy-login-cancel").onclick=async()=>{if(!confirm("\u73FE\u5728\u306E\u4E00\u6642\u30D1\u30B9\u30EF\u30FC\u30C9\u767A\u884C\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3059\u304B\uFF1F"))
return;const h=await(await apiFetch("/api/easy_login",{method:"POST",headers:{"Content-Type":"applic\
ation/json"},body:JSON.stringify({cancel:!0})})).json();if(h&&h.cancelled){const y=get("easy-login-r\
esult");y&&y.classList.add("hidden"),showToast("\u7C21\u6613\u30ED\u30B0\u30A4\u30F3\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F",
"success")}else showToast("\u30AD\u30E3\u30F3\u30BB\u30EB\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)});const zi=4,Vi=5*1024*1024;function bi(f,h,y){let w=[];const S=l(()=>{y&&(y.innerHTML="",
w.forEach((L,P)=>{const M=document.createElement("div");M.className="relative w-16 h-16 rounded bord\
er border-gray-600 overflow-hidden";const I=document.createElement("img");I.src=L.url,I.alt=L.file.name,
I.className="w-full h-full object-cover";const F=document.createElement("button");F.type="button",F.
className="absolute top-0 right-0 bg-black/70 text-white text-[10px] leading-none px-1 py-0.5",F.textContent=
"\xD7",F.onclick=()=>{URL.revokeObjectURL(L.url),w.splice(P,1),S()},M.appendChild(I),M.appendChild(F),
y.appendChild(M)}))},"render");return f&&h&&(f.onclick=()=>h.click(),h.onchange=L=>{for(const P of Array.
from(L.target.files||[])){if(!/^image\/(png|jpeg|webp|gif)$/.test(P.type)){showToast("PNG\u30FBJPEG\u30FBWebP\u30FB\
GIF \u306E\u753B\u50CF\u3092\u9078\u629E\u3057\u3066\u304F\u3060\u3055\u3044","error",!0);continue}if(P.
size>Vi){showToast("\u753B\u50CF\u306F1\u679A5MB\u307E\u3067\u3067\u3059","error",!0);continue}if(w.
length>=zi){showToast("\u6DFB\u4ED8\u3067\u304D\u308B\u753B\u50CF\u306F4\u679A\u307E\u3067\u3067\u3059",
"error",!0);break}w.push({file:P,url:URL.createObjectURL(P)})}L.target.value="",S()}),{files:l(()=>w.
map(L=>L.file),"files"),clear:l(()=>{w.forEach(L=>URL.revokeObjectURL(L.url)),w=[],S()},"clear")}}l(
bi,"createFbImagePicker");async function yi(f,h){try{const y=new FormData;return h.forEach(w=>y.append(
"images",w,w.name)),(await apiFetch(f,{method:"POST",body:y})).ok}catch{return!1}}l(yi,"uploadFbImag\
es");const vi=bi(get("fb-images-add"),get("fb-images-input"),get("fb-images-list"));function Ki(f){const h=String(
f||"");if(!h)return;const y=`[data-feedback-id="${h.replace(/["\\]/g,"\\$&")}"]`,w=l(()=>document.querySelector(
y),"findRow"),S=l(()=>{const F=w();return F?(F.hidden&&(get("fb-search")&&(get("fb-search").value=""),
get("fb-admin-search")&&(get("fb-admin-search").value=""),get("fb-admin-status-filter")&&(get("fb-ad\
min-status-filter").value="all"),Bn(),An()),typeof jumpToSetting=="function"?jumpToSetting("feedback",
F):(F.scrollIntoView({behavior:"smooth",block:"center"}),F.classList.add("settings-jump-highlight"),
setTimeout(()=>F.classList.remove("settings-jump-highlight"),2e3)),!0):!1},"reveal");if(S())return;const L=get(
"settings-modal");!(L&&(L.classList.contains("modal-open")||L.classList.contains("modal-prep")))&&typeof window.
openSettingsModal=="function"&&window.openSettingsModal();let M=0;const I=setInterval(()=>{M++,(S()||
M>=40)&&clearInterval(I)},150)}l(Ki,"openFeedbackById"),get("fb-submit").onclick=async()=>{const f=get(
"fb-title").value.trim(),h=get("fb-message").value.trim();if(!h){showToast("\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u5185\u5BB9\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}const y=l(F=>{try{window.ActivityLog&&window.ActivityLog.log("change",{tab:"feedb\
ack",state:F})}catch{}},"logFeedback"),w={title:f,message:h,client:"web",version:window.CHAT_CONFIG&&
window.CHAT_CONFIG.appVersion||""},S=get("fb-attach-logs"),L=S&&S.checked&&window.ActivityLog?window.
ActivityLog.feedbackPayload():null;L&&(w.client_logs=L);const P=get("fb-attach-chat"),M=!!(P&&P.checked);
if(M&&!currentThreadId){showToast("\u30B3\u30D4\u30FC\u3092\u9001\u4FE1\u3059\u308B\u30C1\u30E3\u30C3\u30C8\u304C\u958B\u304B\u308C\u3066\u3044\u307E\u305B\u3093",
"error",!0);return}M&&(w.chat_copy=window.ActivityLog?window.ActivityLog.chatCopyPayload(currentThreadId):
{client:"web",thread_id:String(currentThreadId)});const I=typeof window.showTopProgress=="function"?
window.showTopProgress("\u9001\u4FE1\u5185\u5BB9\u3092\u6E96\u5099\u3057\u3066\u3044\u307E\u3059"):null;
I==null||I.set(8,"\u9001\u4FE1\u5185\u5BB9\u3092\u6E96\u5099\u3057\u3066\u3044\u307E\u3059"),y("star\
t");try{I==null||I.set(22,"\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u3092\u9001\u4FE1\u3057\u3066\u3044\u307E\u3059"),
I==null||I.ramp(58,"\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u3092\u9001\u4FE1\u3057\u3066\u3044\u307E\u3059");
const F=await apiFetch("/api/feedback",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.
stringify(w)}),H=F.ok?await F.clone().json().catch(()=>({})):{};I==null||I.set(F.ok?62:92,F.ok?"\u30D5\u30A3\u30FC\u30C9\
\u30D0\u30C3\u30AF\u3092\u53D7\u3051\u4ED8\u3051\u307E\u3057\u305F":"\u9001\u4FE1\u7D50\u679C\u3092\u78BA\u8A8D\u3057\u3066\u3044\u307E\u3059");
const V=vi.files(),ee={count:V.length,saved:!0};F.ok&&ee.count&&(I==null||I.set(68,`\u753B\u50CF\u3092\u9001\u4FE1\u3057\u3066\u3044\u307E\u3059\uFF08${ee.
count}\u679A\uFF09`),I==null||I.ramp(90,`\u753B\u50CF\u3092\u9001\u4FE1\u3057\u3066\u3044\u307E\u3059\uFF08${ee.
count}\u679A\uFF09`),ee.saved=await yi(`/api/feedback/${H.public_id}/images`,V)),I==null||I.set(92,"\
\u9001\u4FE1\u7D50\u679C\u3092\u78BA\u8A8D\u3057\u3066\u3044\u307E\u3059");const X=F.ok&&H.public_id?
H:null;if(!(window.ActivityLog?await window.ActivityLog.reportFeedback(F,L,M,ee,X?()=>Ki(X.public_id):
null):F.ok)){y("error"),I==null||I.fail("\u9001\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F");return}
y("done"),I==null||I.done("\u9001\u4FE1\u3057\u307E\u3057\u305F"),get("fb-title").value="",get("fb-m\
essage").value="",vi.clear(),P&&(P.checked=!1),S&&(S.checked=!0),xn()}catch{y("error"),I==null||I.fail(
"\u9001\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F"),showToast("\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u306E\u9001\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}};async function wi(f){if(!confirm(`\u3053\u306E\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u3092\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F
\u4E00\u7DD2\u306B\u9001\u4FE1\u3057\u305F\u64CD\u4F5C\u30ED\u30B0\u3068\u30C1\u30E3\u30C3\u30C8\u306E\u30B3\u30D4\u30FC\u3082\u524A\u9664\u3055\u308C\u307E\u3059\u3002`))
return;if(!(await apiFetch(`/api/feedback/${f}`,{method:"DELETE"})).ok){showToast("\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u3092\u524A\u9664\u3067\u304D\u307E\u305B\u3093\u3067\u3057\
\u305F","error",!0);return}showToast("\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u3092\u524A\u9664\u3057\u307E\u3057\u305F",
"success"),xn()}l(wi,"deleteFeedback");const Ji="\u4FDD\u5B58\u671F\u9593\u5185\u306E\u64CD\u4F5C\u30ED\u30B0\u3092\u4E00\u7DD2\u306B\u9001\u4FE1\u3059\u308B";
let ei=[];function xi(f,h){const y=f.replies||[];return y.length?`<div class="fb-replies mt-2 space-\
y-2 border-l-2 border-gray-700 pl-2">${y.map(w=>{const S=w.role==="admin"?h&&w.author?`\u7BA1\u7406\u8005 (${w.
author})`:"\u7BA1\u7406\u8005":h?"\u9001\u4FE1\u8005":"\u3042\u306A\u305F",L=h?[w.log_file&&`\u64CD\u4F5C\u30ED\u30B0: ${w.
log_file}`,w.chat_file&&`\u30C1\u30E3\u30C3\u30C8\u306E\u30B3\u30D4\u30FC: ${w.chat_file}`,w.image_dir&&
`\u6DFB\u4ED8\u753B\u50CF\uFF08${w.image_count}\u679A\uFF09: ${w.image_dir}`]:[w.image_count&&`\u6DFB\u4ED8\u753B\u50CF:\
 ${w.image_count}\u679A`];return`<div class="text-[11px]"><div class="text-gray-400">${escapeHtml(S)}\
 / ${escapeHtml(w.created_at||"")}</div><div class="text-sm whitespace-pre-wrap ${w.role==="admin"?"\
text-green-300":"text-gray-200"}">${escapeHtml(w.message)}</div>${L.filter(Boolean).map(P=>`<div cla\
ss="${h?"text-amber-300":"text-gray-400"}">${escapeHtml(P)}</div>`).join("")}</div>`}).join("")}</di\
v>`:""}l(xi,"feedbackRepliesHtml");function ki(){return`<div class="fb-reply-form mt-2 space-y-2">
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
                            <span class="block text-xs font-bold text-white">${Ji}</span>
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
                </div>`}l(ki,"feedbackReplyFormHtml");function _i(f,h){const y=h.querySelector(".fb-\
reply-form");if(!y)return;const w=y.querySelector(".fb-reply-logs"),S=y.querySelector(".fb-reply-log\
s-note"),L=!!(window.ActivityLog&&window.ActivityLog.canAttach());w.disabled=!L,S.textContent=L?"\u30C1\u30A7\u30C3\
\u30AF\u3057\u305F\u3068\u304D\u3060\u3051\u3001\u300C\u30ED\u30B0\u306E\u53CE\u96C6\u3092\u5F37\u5316\u300D\u3067\u8A18\u9332\u3057\u305F\u4FDD\u5B58\u671F\u9593\u5185\u306E\u30ED\u30B0\u3092\u8FD4\u4FE1\u3068\u4E00\u7DD2\u306B\u9001\u4FE1\u3057\u307E\u3059\u3002":
"\u300C\u30ED\u30B0\u306E\u53CE\u96C6\u3092\u5F37\u5316\u300D\u304C\u30AA\u30D5\u306E\u305F\u3081\u3001\u30ED\u30B0\u306F\u9001\u4FE1\u3067\u304D\u307E\u305B\u3093\u3002";
const P=bi(y.querySelector(".fb-reply-images-add"),y.querySelector(".fb-reply-images-input"),y.querySelector(
".fb-reply-images-list"));ei.push(P);const M=y.querySelector(".fb-reply-send");M.onclick=async()=>{const I=y.
querySelector(".fb-reply-message").value.trim();if(!I){showToast("\u8FD4\u4FE1\u5185\u5BB9\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}const F={message:I,client:"web",version:window.CHAT_CONFIG&&window.CHAT_CONFIG.appVersion||
""},H=w.checked&&window.ActivityLog?window.ActivityLog.feedbackPayload():null;H&&(F.client_logs=H);const V=y.
querySelector(".fb-reply-chat").checked;if(V&&!currentThreadId){showToast("\u30B3\u30D4\u30FC\u3092\u9001\u4FE1\u3059\u308B\u30C1\u30E3\u30C3\u30C8\u304C\u958B\u304B\u308C\u3066\u3044\u307E\u305B\u3093",
"error",!0);return}V&&(F.chat_copy=window.ActivityLog?window.ActivityLog.chatCopyPayload(currentThreadId):
{client:"web",thread_id:String(currentThreadId)});const ee=P.files();M.disabled=!0;try{const X=await apiFetch(
`/api/feedback/${f.public_id}/replies`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.
stringify(F)}),J=await X.json().catch(()=>({}));if(!X.ok){showToast(J.error||"\u8FD4\u4FE1\u3092\u9001\u4FE1\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F",
"error",!0);return}const ie=!ee.length||await yi(`/api/feedback/${f.public_id}/replies/${J.reply_id}\
/images`,ee),Y=[];if(H&&J.logs_saved===!1&&Y.push("\u30ED\u30B0"),ie||Y.push("\u753B\u50CF"),V&&J.chat_copy_saved!==
!0&&Y.push("\u30C1\u30E3\u30C3\u30C8\u306E\u30B3\u30D4\u30FC"),Y.length)showToast(`\u8FD4\u4FE1\u3092\u9001\u4FE1\u3057\u307E\u3057\u305F\uFF08${Y.
join("\u3068")}\u306F\u4FDD\u5B58\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\uFF09`,"error",!0);else{
const he=["\u8FD4\u4FE1"];V&&he.push("\u30C1\u30E3\u30C3\u30C8\u306E\u30B3\u30D4\u30FC"),H&&he.push(
`\u4FDD\u5B58\u671F\u9593\u5185\u306E\u30ED\u30B0\uFF08${typeof J.logs_count=="number"?J.logs_count:
H.entries.length}\u4EF6\uFF09`),ee.length&&he.push(`\u753B\u50CF\uFF08${ee.length}\u679A\uFF09`),showToast(
he.join(he.length>2?"\u3001":"\u3068")+"\u3092\u9001\u4FE1\u3057\u307E\u3057\u305F","success")}xn()}finally{
M.disabled=!1}}}l(_i,"bindFeedbackReply");let Jt=[],wn=!1;const Xi="\u6DFB\u4ED8\u3057\u305F\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u4E00\u89A7\u3068\u95A2\u9023\u753B\u50CF\u306E\u5185\u5BB9\u3092\u78BA\u8A8D\u3057\u3001\u5168\u4F53\u306E\u6982\u8981\u3001\
\u4E3B\u306A\u8981\u671B\u30FB\u4E0D\u5177\u5408\u306E\u50BE\u5411\u3001\u512A\u5148\u5EA6\u3084\u5BFE\u5FDC\u72B6\u6CC1\u304C\u5206\u304B\u308B\u3088\u3046\u306B\u8981\u7D04\u3057\u3066\u304F\u3060\u3055\u3044\u3002",
Yi="\u6DFB\u4ED8\u3057\u305F\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u4E00\u89A7\u306E\u5185\u5BB9\u3092\u78BA\u8A8D\u3057\u3001\u5168\u4F53\u306E\u6982\u8981\u3001\u4E3B\u306A\u8981\u671B\u30FB\u4E0D\u5177\u5408\u306E\u50BE\u5411\u3001\u512A\u5148\u5EA6\u3084\u5BFE\u5FDC\u72B6\u6CC1\u304C\u5206\u304B\u308B\u3088\u3046\u306B\u8981\u7D04\u3057\u3066\u304F\u3060\u3055\u3044\u3002";
function Qi(f,h){const y=[f.public_id||"",f.title||"",f.message||"",f.status||"",f.status==="resolve\
d_unreleased"?"resolved\uFF08non-released\uFF09":"",f.created_at||""];return h&&(f.agent_name&&y.push(
`agent:${f.agent_name}`),f.handled_by&&y.push(f.handled_by),f.user_id!==void 0&&f.user_id!==null&&y.
push(`user:${f.user_id}`)),(f.replies||[]).forEach(w=>{y.push(w.message||""),h&&w.author&&y.push(w.author)}),
y.join(`
`).toLowerCase()}l(Qi,"feedbackSearchHaystack");function ti(f,h,y){const w=String(h||"").trim().toLowerCase().
split(/\s+/).filter(Boolean);if(!w.length)return!0;const S=Qi(f,y);return w.every(L=>S.includes(L))}
l(ti,"feedbackMatchesQuery");function Si(f,h){const y=f.status||"new";return h==="all"||(h==="unreso\
lved"?["new","in_review","replied"].includes(y):y===h)}l(Si,"feedbackMatchesStatus");function Bn(){const f=get(
"fb-list"),h=get("fb-empty"),y=get("fb-summarize-btn");if(!f)return;const w=get("fb-search")?get("fb\
-search").value:"",S=typeof Jt!="undefined"&&Array.isArray(Jt)?Jt:[],L=new Map(S.map(I=>[String(I.public_id||
I.id||""),I]));let P=0;f.querySelectorAll("[data-feedback-id]").forEach(I=>{const F=L.get(I.dataset.
feedbackId||""),H=!F||ti(F,w,!1);I.hidden=!H,H&&P++});const M=typeof wn!="undefined"&&wn;h&&h.classList.
toggle("hidden",M||P!==0),y&&(y.disabled=P===0)}l(Bn,"filterUserFeedback");function An(){const f=get(
"fb-admin-list"),h=get("fb-admin-empty"),y=get("fb-admin-summarize-btn");if(!f)return;const w=get("f\
b-admin-status-filter")?get("fb-admin-status-filter").value:"all",S=get("fb-admin-search")?get("fb-a\
dmin-search").value:"",L=typeof Jt!="undefined"&&Array.isArray(Jt)?Jt:[],P=new Map(L.map(I=>[String(
I.public_id||I.id||""),I]));let M=0;f.querySelectorAll("[data-feedback-status]").forEach(I=>{const F=P.
get(I.dataset.feedbackId||""),H=F?Si(F,w):w==="all"||(w==="unresolved"?["new","in_review","replied"].
includes(I.dataset.feedbackStatus):I.dataset.feedbackStatus===w),V=!F||ti(F,S,!0),ee=H&&V;I.hidden=!ee,
ee&&M++}),h&&h.classList.toggle("hidden",M!==0),y&&(y.disabled=M===0)}l(An,"filterAdminFeedback");function Zi(f,h){
const y=[`# \u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u4E00\u89A7\uFF08${f.length}\u4EF6\uFF09`,""];
return f.forEach((w,S)=>{const L=String(w.public_id||w.id||""),P=w.status==="resolved_unreleased"?"r\
esolved\uFF08non-released\uFF09":w.status||"new";y.push(`## ${S+1}. ${w.title||"No Title"}`),y.push(
`- ID: ${L}`),y.push(`- \u30B9\u30C6\u30FC\u30BF\u30B9: ${P}`),w.created_at&&y.push(`- \u4F5C\u6210\u65E5\u6642: ${w.
created_at}`);const M=Array.isArray(w.images)?w.images:[];M.length&&y.push(`- \u6DFB\u4ED8\u753B\u50CF: ${M.
map(F=>`feedback_${L}_${F}`).join(", ")}`),y.push("","### \u672C\u6587",String(w.message||""),"");const I=Array.
isArray(w.replies)?w.replies:[];I.length&&(y.push("### \u8FD4\u4FE1",""),I.forEach((F,H)=>{const V=F.
role==="admin"?h&&F.author?`\u7BA1\u7406\u8005 (${F.author})`:"\u7BA1\u7406\u8005":h?"\u9001\u4FE1\u8005":
"\u3042\u306A\u305F";y.push(`#### \u8FD4\u4FE1 ${H+1}\uFF08${V}${F.created_at?` / ${F.created_at}`:""}\
\uFF09`);const ee=Array.isArray(F.images)?F.images:[];ee.length&&y.push(`- \u6DFB\u4ED8\u753B\u50CF: ${ee.
map(X=>`feedback_${L}_reply_${F.id}_${X}`).join(", ")}`),y.push("",String(F.message||""),"")}))}),y.
join(`
`)}l(Zi,"buildFeedbackSummaryMarkdown");function es(f){const h=String(f||"").split(".").pop().toLowerCase();
return h==="png"?"image/png":h==="jpg"||h==="jpeg"?"image/jpeg":h==="webp"?"image/webp":h==="gif"?"i\
mage/gif":"application/octet-stream"}l(es,"feedbackImageMimeFromName");async function Ci(f,h){const y=f&&
get("fb-admin-status-filter")?get("fb-admin-status-filter").value:"all",w=f?get("fb-admin-search")?get(
"fb-admin-search").value:"":get("fb-search")?get("fb-search").value:"",L=(typeof Jt!="undefined"&&Array.
isArray(Jt)?Jt:[]).filter(M=>(!f||Si(M,y))&&ti(M,w,f));if(!L.length){showToast("\u8981\u7D04\u5BFE\u8C61\u306E\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u304C\u3042\u308A\u307E\u305B\u3093",
"error",!0);return}const P=h?h.innerHTML:"";h&&(h.disabled=!0,h.innerHTML='<i class="fas fa-spinner \
fa-spin mr-1"></i>\u6E96\u5099\u4E2D...');try{const M=new Date,I=l(be=>String(be).padStart(2,"0"),"p\
ad"),F=`${M.getFullYear()}${I(M.getMonth()+1)}${I(M.getDate())}_${I(M.getHours())}${I(M.getMinutes())}${I(
M.getSeconds())}`,H=Zi(L,f),V=new File([H],`feedback_summary_${F}.md`,{type:"text/markdown;charset=u\
tf-8",lastModified:Date.now()}),ee=[];L.forEach(be=>{const ye=String(be.public_id||be.id||"");ye&&((Array.
isArray(be.images)?be.images:[]).forEach(Re=>{ee.push({url:`/api/feedback/${encodeURIComponent(ye)}/\
images/${encodeURIComponent(Re)}`,filename:`feedback_${ye}_${Re}`})}),(Array.isArray(be.replies)?be.
replies:[]).forEach(Re=>{!Re||!Re.id||(Array.isArray(Re.images)?Re.images:[]).forEach(Je=>{ee.push({
url:`/api/feedback/${encodeURIComponent(ye)}/replies/${encodeURIComponent(Re.id)}/images/${encodeURIComponent(
Je)}`,filename:`feedback_${ye}_reply_${Re.id}_${Je}`})})}))});const X=[];let J=0;for(const be of ee)
try{const ye=await apiFetch(be.url);if(!ye.ok){J++;continue}const Re=ye.headers?ye.headers.get("cont\
ent-type"):null,Je=Re&&Re.startsWith("image/")?Re:es(be.filename),Ze=await ye.arrayBuffer();X.push(new File(
[Ze],be.filename,{type:Je,lastModified:Date.now()}))}catch{J++}const ie=X.length?Xi:Yi,Y=get("prompt\
-input");if(Y){const be=Y.value||"";Y.value=be.trim()?`${be.trimEnd()}

${ie}`:ie,Y.dispatchEvent(new Event("input",{bubbles:!0}))}typeof Ie=="function"&&Ie();const he=[V,...X];
if(await handleFiles(he,{openModal:!1}),Y)try{Y.focus()}catch{}const le=X.length?`\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\uFF08${L.
length}\u4EF6\u30FB\u753B\u50CF${X.length}\u679A\uFF09`:`\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\uFF08${L.
length}\u4EF6\uFF09`;J>0?showToast(`${le}\u3092\u30C1\u30E3\u30C3\u30C8\u306B\u6DFB\u4ED8\u3057\u307E\u3057\u305F\uFF08\u753B\u50CF${J}\
\u679A\u306E\u53D6\u5F97\u306B\u5931\u6557\uFF09\u3002\u5185\u5BB9\u3092\u78BA\u8A8D\u3057\u3066\u9001\u4FE1\u3057\u3066\u304F\u3060\u3055\u3044\u3002`,
"info"):showToast(`${le}\u3092\u30C1\u30E3\u30C3\u30C8\u306B\u6DFB\u4ED8\u3057\u307E\u3057\u305F\u3002\u5185\u5BB9\u3092\u78BA\u8A8D\u3057\u3066\u9001\u4FE1\u3057\u3066\u304F\u3060\u3055\u3044\u3002`,
"success")}catch(M){console.error("[FeedbackSummary] failed:",M),showToast("\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u306E\u8981\u7D04\u6E96\u5099\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}finally{h&&(h.innerHTML=P,h.disabled=!1),Bn(),An()}}l(Ci,"prepareFeedbackSummaryInChat"),
get("fb-search")&&(get("fb-search").oninput=Bn),get("fb-summarize-btn")&&(get("fb-summarize-btn").onclick=
()=>Ci(!1,get("fb-summarize-btn"))),get("fb-admin-status-filter")&&(get("fb-admin-status-filter").onchange=
An),get("fb-admin-search")&&(get("fb-admin-search").oninput=An),get("fb-admin-summarize-btn")&&(get(
"fb-admin-summarize-btn").onclick=()=>Ci(!0,get("fb-admin-summarize-btn")));let ni=0,Ti=!1;function Mi(f,h=3){
const y=[{meta:52,title:68,body1:96,body2:74},{meta:46,title:60,body1:92,body2:64},{meta:58,title:74,
body1:98,body2:80}];return Array.from({length:h},(w,S)=>{const L=y[S%y.length],P=f?'<div class="fb-s\
keleton-actions"><div class="fb-skeleton-pill fb-skeleton-shimmer" style="width:6rem"></div><div cla\
ss="fb-skeleton-pill fb-skeleton-shimmer" style="width:4.5rem"></div><div class="fb-skeleton-pill fb\
-skeleton-shimmer" style="width:3rem"></div></div>':'<div class="fb-skeleton-line fb-skeleton-meta f\
b-skeleton-shimmer" style="width:28%"></div>';return`<div class="fb-skeleton-item" aria-hidden="true\
"><div class="fb-skeleton-line fb-skeleton-meta fb-skeleton-shimmer" style="width:${L.meta}%"></div>\
<div class="fb-skeleton-line fb-skeleton-title fb-skeleton-shimmer" style="width:${L.title}%"></div>\
<div class="fb-skeleton-line fb-skeleton-body fb-skeleton-shimmer" style="width:${L.body1}%"></div><\
div class="fb-skeleton-line fb-skeleton-body fb-skeleton-shimmer" style="width:${L.body2}%"></div>${P}\
</div>`}).join("")}l(Mi,"buildFeedbackSkeletonHtml");function ts(){const f=get("fb-list"),h=get("fb-\
empty"),y=get("fb-summarize-btn"),w=get("fb-admin-panel"),S=get("fb-admin-list"),L=get("fb-admin-emp\
ty"),P=get("fb-admin-summarize-btn");wn||!!(w&&!w.classList.contains("hidden"))?(L&&L.classList.add(
"hidden"),P&&(P.disabled=!0),S&&(S.setAttribute("aria-busy","true"),S.innerHTML=Mi(!0)),h&&h.classList.
add("hidden")):(h&&h.classList.add("hidden"),y&&(y.disabled=!0),f&&(f.setAttribute("aria-busy","true"),
f.innerHTML=Mi(!1)))}l(ts,"renderFeedbackLoadingSkeleton");function ns(f){if(!f)return;f.innerHTML="";
const h=document.createElement("div");h.className="p-2 rounded border border-gray-700 bg-gray-800/50\
 flex items-center justify-between gap-2 text-xs text-gray-300";const y=document.createElement("span");
y.textContent="\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u4E00\u89A7\u306E\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002";
const w=document.createElement("button");w.type="button",w.className="bg-gray-700 hover:bg-gray-600 \
text-white px-2 py-1 rounded text-xs shrink-0",w.textContent="\u518D\u8AAD\u307F\u8FBC\u307F",w.onclick=
()=>xn(),h.appendChild(y),h.appendChild(w),f.appendChild(h)}l(ns,"renderFeedbackLoadError");function Li(f){
if(!f)return"";const h=escapeHtml(f);return`<button type="button" class="fb-id-copy font-mono underl\
ine decoration-dotted underline-offset-2 hover:text-gray-200 cursor-pointer bg-transparent border-0 \
p-0 text-inherit" data-feedback-copy-id="${h}" title="\u30BF\u30C3\u30D7\u3057\u3066ID\u3092\u30B3\u30D4\u30FC" aria-label="ID\u3092\u30B3\u30D4\u30FC: ${h}\
">${h}</button>`}l(Li,"feedbackIdButtonHtml");function Ai(f,h){if(!f||!h)return;const y=f.querySelector(
".fb-id-copy");if(!y)return;const w=`ID: ${h}`;y.onclick=()=>{copyToClipboard(w,()=>showToast(`\u30B3\u30D4\u30FC\u3057\u307E\
\u3057\u305F: ${w}`,"success"),()=>showToast("ID\u306E\u30B3\u30D4\u30FC\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0))}}l(Ai,"bindFeedbackIdCopy");async function xn(){const f=++ni,h=get("fb-list"),y=get("fb\
-admin-panel"),w=get("fb-admin-list"),S=!Ti||(!h||!h.querySelector("[data-feedback-id]"))&&(!w||!w.querySelector(
"[data-feedback-id]"));S?ts():(h&&h.setAttribute("aria-busy","true"),w&&w.setAttribute("aria-busy","\
true"));let L;try{const M=await apiFetch("/api/feedback?all=1");if(!M.ok)throw new Error(`HTTP ${M.status}`);
L=await M.json()}catch(M){if(f!==ni)return;if(console.error("[feedback] load failed",M&&M.message?M.
message:M),h&&h.setAttribute("aria-busy","false"),w&&w.setAttribute("aria-busy","false"),S){const I=wn||
!!(y&&!y.classList.contains("hidden"));ns(I?w:h)}return}if(f!==ni)return;ei.forEach(M=>M.clear()),ei=
[],Jt=Array.isArray(L.items)?L.items:[],wn=!!L.is_admin,Ti=!0;const P=get("fb-mine-controls");P&&P.classList.
toggle("hidden",wn),h&&(h.setAttribute("aria-busy","false"),h.innerHTML="",(L.items||[]).filter(M=>!L.
is_admin||M.user_id===void 0||M.user_id===null||!0).forEach(M=>{if(L.is_admin)return;const I=document.
createElement("div");I.className="p-2 rounded border border-gray-700 bg-gray-800/50",M.public_id?I.dataset.
feedbackId=String(M.public_id):M.id!==void 0&&M.id!==null&&(I.dataset.feedbackId=String(M.id)),I.innerHTML=
`<div class="text-[11px] text-gray-400">ID: ${Li(M.public_id)} / ${M.created_at}</div><div class="fo\
nt-bold text-sm">${escapeHtml(M.title||"No Title")}</div><div class="text-sm whitespace-pre-wrap">${escapeHtml(
M.message)}</div><div class="text-[11px] text-gray-400 mt-1">Status: ${escapeHtml(M.status==="resolv\
ed_unreleased"?"resolved\uFF08non-released\uFF09":M.status)}</div>${M.image_count?`<div class="text-\
[11px] text-gray-400 mt-1">\u6DFB\u4ED8\u753B\u50CF: ${M.image_count}\u679A</div>`:""}${xi(M,!1)}${ki()}\
<div class="mt-2"><button type="button" class="fb-delete bg-red-700 hover:bg-red-600 text-white px-2\
 py-1 rounded text-[10px]">\u524A\u9664</button></div>`,Ai(I,M.public_id);const F=I.querySelector(".\
fb-delete");F&&(F.onclick=()=>wi(M.public_id)),_i(M,I),h.appendChild(I)})),Bn(),y&&w&&(w.setAttribute(
"aria-busy","false"),L.is_admin?(y.classList.remove("hidden"),w.innerHTML="",(L.items||[]).forEach(M=>{
const I=document.createElement("div");I.className="p-2 rounded border border-gray-700 bg-gray-800/50\
 space-y-2",I.dataset.feedbackStatus=M.status||"new",M.public_id?I.dataset.feedbackId=String(M.public_id):
M.id!==void 0&&M.id!==null&&(I.dataset.feedbackId=String(M.id)),I.innerHTML=`
                                <div class="text-[11px] text-gray-400">ID: ${Li(M.public_id)} / ${M.
agent_name?`agent:${escapeHtml(M.agent_name)}`:`user:${M.user_id}`} / ${M.created_at}${M.handled_by?
` / \u5BFE\u5FDC: ${escapeHtml(M.handled_by)}`:""}</div>
                                <div class="font-bold text-sm">${escapeHtml(M.title||"No Title")}</d\
iv>
                                <div class="text-sm whitespace-pre-wrap">${escapeHtml(M.message)}</d\
iv>
                                ${[M.log_file&&`\u64CD\u4F5C\u30ED\u30B0: ${M.log_file}`,M.chat_file&&
`\u30C1\u30E3\u30C3\u30C8\u306E\u30B3\u30D4\u30FC: ${M.chat_file}`,M.image_dir&&`\u6DFB\u4ED8\u753B\u50CF\uFF08${M.
image_count}\u679A\uFF09: ${M.image_dir}`].filter(Boolean).map(ee=>`<div class="text-[11px] text-amb\
er-300">${escapeHtml(ee)}</div>`).join("")}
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
                                ${xi(M,!0)}
                                ${ki()}
                            `;const F=I.querySelector(".fb-status");F&&(F.value=M.status||"new");const H=I.
querySelector(".fb-save");H&&(H.onclick=async()=>{const ee=F?F.value:"new";await apiFetch(`/api/feed\
back/${M.public_id}/update`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(
{status:ee})}),xn()});const V=I.querySelector(".fb-delete");V&&(V.onclick=()=>wi(M.public_id)),Ai(I,
M.public_id),_i(M,I),w.appendChild(I)}),An()):y.classList.add("hidden"))}l(xn,"loadFeedback"),window.
setupTOTP=async()=>{const h=await(await apiFetch("/api/2fa/totp/setup",{method:"POST"})).json();get(
"totp-qr").src=h.qr_image,get("totp-secret-disp").innerText=h.secret,get("totp-setup-area").classList.
remove("hidden")},window.enableTOTP=async()=>{const f=get("totp-verify-code").value;if(!f)return;(await apiFetch(
"/api/2fa/totp/enable",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(
{code:f})})).ok?(showToast("TOTP\u304C\u6709\u52B9\u306B\u306A\u308A\u307E\u3057\u305F","success"),get(
"totp-setup-area").classList.add("hidden"),get("totp-verify-code").value="",openSettingsModal()):showToast(
"\u8A8D\u8A3C\u30B3\u30FC\u30C9\u304C\u6B63\u3057\u304F\u3042\u308A\u307E\u305B\u3093","error",!0)},
window.registerWebAuthn=async()=>{const f=get("register-webauthn-btn"),h=get("webauthn-name"),y=h?String(
h.value||"").trim():"";try{f&&(f.disabled=!0);const w=await apiFetch("/api/2fa/webauthn/register/opt\
ions",{method:"POST"}),S=await w.json();if(!w.ok){showToast(S.error||"\u30D1\u30B9\u30AD\u30FC\u767B\u9332\u306E\u6E96\u5099\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0);return}const P=await(await ensureWebAuthnJson()).create({publicKey:S}),M=await apiFetch(
"/api/2fa/webauthn/register/verify",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.
stringify(Object.assign({},P,{name:y}))}),I=await M.json().catch(()=>({}));M.ok?(h&&(h.value=""),showToast(
"\u30D1\u30B9\u30AD\u30FC\u3092\u767B\u9332\u3057\u307E\u3057\u305F","success"),openSettingsModal()):
showToast(I.error||"\u30D1\u30B9\u30AD\u30FC\u767B\u9332\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}catch(w){showToast(`WebAuthn Error: ${w}`,"error",!0)}finally{f&&(f.disabled=!1)}},window.
removeWebAuthnCredential=async f=>{if(!f||!confirm("\u3053\u306E\u30D1\u30B9\u30AD\u30FC\u3092\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F"))
return;const h=await apiFetch("/api/2fa/webauthn/remove",{method:"POST",headers:{"Content-Type":"app\
lication/json"},body:JSON.stringify({id:f})}),y=await h.json().catch(()=>({}));if(h.ok){showToast("\u30D1\
\u30B9\u30AD\u30FC\u3092\u524A\u9664\u3057\u307E\u3057\u305F","success"),openSettingsModal();return}
showToast(y.error||"\u30D1\u30B9\u30AD\u30FC\u524A\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)},get("delete-account-btn")&&(get("delete-account-btn").onclick=async()=>{if(!confirm(`\u672C\u5F53\
\u306B\u30A2\u30AB\u30A6\u30F3\u30C8\u3092\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F
\u3053\u306E\u64CD\u4F5C\u306F\u53D6\u308A\u6D88\u305B\u307E\u305B\u3093\u3002`))return;let f;try{f=
await apiFetch(CHAT_CONFIG.urls.deleteAccount,{method:"POST"})}catch{showToast("\u901A\u4FE1\u30A8\u30E9\u30FC\u304C\u767A\u751F\u3057\u307E\u3057\u305F\u3002\u6642\u9593\u3092\u304A\u3044\u3066\u518D\
\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044\u3002","error",!0);return}if(f.ok){location.href="/";
return}let h={};try{h=await f.json()}catch{}if(h&&h.error==="turnstile_required"){showToast("\u30A2\u30AB\u30A6\u30F3\u30C8\u3092\u524A\
\u9664\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\u3002\u3057\u3070\u3089\u304F\u5F85\u3063\u3066\u304B\u3089\u518D\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044\u3002",
"error",!0);return}showToast(h.error||"\u30A2\u30AB\u30A6\u30F3\u30C8\u3092\u524A\u9664\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\u3002\u6642\u9593\u3092\u304A\u3044\u3066\u518D\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044\u3002",
"error",!0)}),get("prompt-input").onkeydown=f=>{if(f.isComposing)return;const h=get("prompt-input");
if(slashSuggestionsVisible){const y=get("slash-command-suggestions");if(f.key==="ArrowDown"){f.preventDefault(),
slashSelectedIndex=Math.min(slashSelectedIndex+1,visibleSlashCommands(lastSlashFilter||"").length-1),
showSlashCommandSuggestions(slashCommandSuggestionFilter(extractSlashCommandToken(h.value),h.value));
return}if(f.key==="ArrowUp"){f.preventDefault(),slashSelectedIndex=Math.max(slashSelectedIndex-1,0),
showSlashCommandSuggestions(slashCommandSuggestionFilter(extractSlashCommandToken(h.value),h.value));
return}if(f.key==="Enter"){f.preventDefault();const w=visibleSlashCommands(slashCommandSuggestionFilter(
extractSlashCommandToken(h.value),h.value));w[slashSelectedIndex]?selectSlashCommand(w[slashSelectedIndex].
id):w.length>0&&selectSlashCommand(w[0].id);return}if(f.key==="Escape"){f.preventDefault(),hideSlashCommandSuggestions();
return}}if(skillSuggestionsVisible){const y=h.value.trim();if(f.key==="ArrowDown"){f.preventDefault(),
skillSelectedIndex=skillSelectedIndex+1,showSkillSuggestions(y.substring(1));return}if(f.key==="Arro\
wUp"){f.preventDefault(),skillSelectedIndex=Math.max(skillSelectedIndex-1,0),showSkillSuggestions(y.
substring(1));return}if(f.key==="Enter"){f.preventDefault();const w=y.substring(1).toLowerCase(),S=loadedSkills.
filter(L=>L.name.toLowerCase().includes(w)||L.description&&L.description.toLowerCase().includes(w));
S[skillSelectedIndex]?selectSkillSuggestion(S[skillSelectedIndex]):S.length>0&&selectSkillSuggestion(
S[0]);return}if(f.key==="Escape"){f.preventDefault(),hideSkillSuggestions();return}}if(f.key==="Esca\
pe"&&pendingSlashCommand){f.preventDefault(),hidePendingSlashCommandIndicator();return}if(f.key==="E\
scape"&&rn){f.preventDefault(),Fn(!1,{focus:!0});return}f.key==="ArrowUp"&&(h.selectionStart===0||f.
ctrlKey)?promptHistory.length>0&&(historyIndex===-1&&(tempPrompt=h.value),historyIndex<promptHistory.
length-1&&(f.preventDefault(),historyIndex++,h.value=promptHistory[historyIndex],h.dispatchEvent(new Event(
"input")))):f.key==="ArrowDown"&&(h.selectionEnd===h.value.length||f.ctrlKey)&&historyIndex>-1&&(f.preventDefault(),
historyIndex--,historyIndex===-1?h.value=tempPrompt:h.value=promptHistory[historyIndex],h.dispatchEvent(
new Event("input"))),enterToSend?f.key==="Enter"&&!f.shiftKey&&(f.preventDefault(),sendMessage()):(f.
metaKey||f.ctrlKey)&&f.key==="Enter"&&(f.preventDefault(),sendMessage())};let rn=!1,En=null,$n=0;function is(){
try{return!!(window.matchMedia&&window.matchMedia("(prefers-reduced-motion: reduce)").matches)}catch{
return!1}}l(is,"prefersReducedPromptMotion");function Ei(f){const h=get("prompt-expand-btn");if(!h)return;
const y=f?"\u5165\u529B\u6B04\u3092\u5143\u306B\u623B\u3059":"\u5165\u529B\u6B04\u3092\u62E1\u5927";
h.setAttribute("aria-expanded",f?"true":"false"),h.setAttribute("title",y),h.setAttribute("aria-labe\
l",y);const w=h.querySelector("i");w&&(w.classList.toggle("fa-expand-alt",!f),w.classList.toggle("fa\
-compress-alt",f))}l(Ei,"syncPromptExpandButton");function Fn(f,{focus:h=!1,immediate:y=!1}={}){const w=!!f,
S=document.body,L=get("prompt-expand-backdrop"),P=get("prompt-input");En!==null&&(clearTimeout(En),En=
null),$n&&(cancelAnimationFrame($n),$n=0);const M=!!(y||is());if(w){if(rn=!0,Ei(!0),L&&(L.classList.
remove("hidden"),L.setAttribute("aria-hidden","false")),S){S.classList.remove("prompt-expanded-closi\
ng");const H=S.classList.contains("prompt-expanded");H||(S.classList.remove("prompt-expanded-open"),
S.classList.add("prompt-expanded")),M||H?S.classList.add("prompt-expanded-open"):(S.offsetWidth,$n=requestAnimationFrame(
()=>{$n=0,rn&&document.body&&document.body.classList.add("prompt-expanded-open")}))}if(P&&(P.style.height=
"",h))try{P.focus()}catch{}return}const I=rn||!!(S&&S.classList.contains("prompt-expanded"));rn=!1,Ei(
!1);const F=l(()=>{document.body&&document.body.classList.remove("prompt-expanded","prompt-expanded-\
open","prompt-expanded-closing");const H=get("prompt-expand-backdrop");H&&(H.classList.add("hidden"),
H.setAttribute("aria-hidden","true"));const V=get("prompt-input");if(V&&(V.style.height="auto",V.style.
height=V.scrollHeight+"px",h))try{V.focus()}catch{}},"finishClose");if(!I||M){F();return}S&&(S.classList.
remove("prompt-expanded-open"),S.classList.add("prompt-expanded-closing")),En=setTimeout(()=>{En=null,
F()},220)}l(Fn,"setPromptExpanded"),window.setPromptExpanded=Fn;const ii=get("prompt-expand-btn");ii&&
(ii.addEventListener("mousedown",f=>{f.preventDefault()}),ii.addEventListener("click",()=>{Fn(!rn,{focus:!0})}));
const $i=get("prompt-expand-backdrop");if($i&&$i.addEventListener("click",()=>{rn&&Fn(!1)}),get("pro\
mpt-input")&&(get("prompt-input").addEventListener("input",function(){rn||(this.style.height="auto",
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
Ni()}),get("voice-only-cancel-btn")&&(get("voice-only-cancel-btn").onclick=()=>{isStsModel()&&Ni()}),
get("sts-mute-btn")&&(get("sts-mute-btn").onclick=()=>{isStsModel()&&typeof $t!="undefined"&&$t.isActive()&&
$t.toggleMicMute()}),get("sts-stop-btn")&&(get("sts-stop-btn").onclick=()=>{isStsModel()&&typeof $t!=
"undefined"&&$t.isActive()&&$t.stop()}),get("prompt-input")&&get("prompt-input").addEventListener("p\
aste",async f=>{const h=(f.clipboardData||window.clipboardData).items,y=[];for(let w=0;w<h.length;w++)
if(h[w].kind==="file"){const S=h[w].getAsFile();S&&y.push(S)}y.length>0&&(f.preventDefault(),await handleFiles(
y,{openModal:!1}))}),get("rich-paste-btn")&&(get("rich-paste-btn").onclick=()=>openRichPasteModal()),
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
f.addEventListener("paste",async h=>{const y=h.clipboardData||window.clipboardData;if(y){h.preventDefault();
try{await ingestRichPasteClipboardData(y)||showToast("\u30AF\u30EA\u30C3\u30D7\u30DC\u30FC\u30C9\u306B\u8CBC\u308A\u4ED8\u3051\u53EF\u80FD\u306A\u5185\u5BB9\u304C\u3042\u308A\u307E\u305B\u3093\u3067\u3057\u305F",
"warning",!0),updateRichPasteStatus()}catch{showToast("\u8CBC\u308A\u4ED8\u3051\u306E\u53D6\u308A\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}}}),f.addEventListener("input",()=>{f.value=""})}get("chat-container").addEventListener(
"click",f=>{const h=f.target.closest("img.chat-image"),y=h?h.dataset.viewerSrc||h.currentSrc||h.src:
"";h&&y&&(f.preventDefault(),openImageViewer(y,".chat-image",h))});const Pn=document.querySelector("\
.viewer-content");Pn&&(Pn.addEventListener("touchstart",onViewerTouchStart,{passive:!1}),Pn.addEventListener(
"touchmove",onViewerTouchMove,{passive:!1}),Pn.addEventListener("touchend",onViewerTouchEnd),Pn.addEventListener(
"touchcancel",onViewerTouchEnd)),get("image-viewer").addEventListener("click",f=>{if(suppressViewerCloseClick){
suppressViewerCloseClick=!1;return}(f.target.id==="image-viewer"||f.target.classList.contains("viewe\
r-content"))&&closeImageViewer()}),get("file-viewer").addEventListener("click",f=>{f.target.id==="fi\
le-viewer"&&closeFileViewer()}),document.addEventListener("keydown",f=>{f.key==="Escape"&&closeImageViewer()});
let Et,Dn=[],si=!1,Hn=null,kn=null,pn=null,In=null,ai=0,qn=!1,Un=null,_n=null,ln=null,jn=null,Gn=null,
mn=null,Wn=null,zn=null;function Pi(){const f=get("mic-waveform");if(!f)return[];if(Array.isArray(Wn)&&
Wn.length)return Wn;f.innerHTML="";const h=[];for(let y=0;y<24;y++){const w=document.createElement("\
span");w.className="block rounded-full",w.style.background="rgba(252, 165, 165, 0.92)",w.style.width=
"2px",w.style.transition="height 75ms linear, opacity 75ms linear",w.style.height="2px",w.style.opacity=
"0.4",h.push(w),f.appendChild(w)}return Wn=h,h}l(Pi,"ensureMicWaveformBars");function fn(f,h="hidden"){
const y=get("mic-recording-indicator"),w=get("mic-recording-text");if(y){if(zn&&(clearTimeout(zn),zn=
null),h==="hidden"){y.classList.add("hidden");return}w&&f&&(w.innerText=f),y.classList.remove("hidde\
n"),h==="recording"?y.style.color="rgb(252 165 165)":h==="processing"?y.style.color="rgb(253 224 71)":
y.style.color="rgb(209 213 219)"}}l(fn,"setMicRecordingIndicator");function Ii(){Pi().forEach(h=>{h.
style.height="2px",h.style.opacity="0.35"})}l(Ii,"resetMicWaveformBars");function Sn(){if(Gn&&(cancelAnimationFrame(
Gn),Gn=null),jn){try{jn.disconnect()}catch{}jn=null}if(_n){try{_n.close()}catch{}_n=null}ln=null,mn=
null,Ii()}l(Sn,"stopMicWaveform");function ss(f){Sn();const h=Pi();if(!h.length)return;const y=window.
AudioContext||window.webkitAudioContext;if(!y)return;try{_n=new y,ln=_n.createAnalyser(),ln.fftSize=
256,ln.smoothingTimeConstant=0,jn=_n.createMediaStreamSource(f),jn.connect(ln),mn=new Uint8Array(ln.
frequencyBinCount)}catch{Sn();return}const w=l(()=>{if(!ln||!mn)return;ln.getByteFrequencyData(mn);const S=Math.
max(1,Math.floor(mn.length/h.length));for(let L=0;L<h.length;L++){const M=(mn[Math.min(mn.length-1,L*
S)]||0)/255,I=Math.max(2,Math.round(2+M*10));h[L].style.height=`${I}px`,h[L].style.opacity=`${.35+M*
.65}`}Gn=requestAnimationFrame(w)},"render");w()}l(ss,"startMicWaveform");function Vn(){if(Hn&&(clearInterval(
Hn),Hn=null),In){try{In.disconnect()}catch{}In=null}if(kn){try{kn.close()}catch{}kn=null}pn=null}l(Vn,
"stopSilenceMonitor");function as(f){if(!isStsModel()||!stsOpt("sts-auto-send"))return;Vn();const h=window.
AudioContext||window.webkitAudioContext;if(!h)return;kn=new h,pn=kn.createAnalyser(),pn.fftSize=2048,
In=kn.createMediaStreamSource(f),In.connect(pn);const y=new Uint8Array(pn.fftSize),w=getStsSilenceMs(),
S=.02;ai=0,qn=!1,Hn=setInterval(()=>{if(!pn)return;pn.getByteTimeDomainData(y);let L=0;for(let M=0;M<
y.length;M++){const I=(y[M]-128)/128;L+=I*I}if(Math.sqrt(L/y.length)>S){qn||(qn=!0),ai=Date.now();return}
qn&&Date.now()-ai>w&&Et&&Et.state==="recording"&&Et.stop()},200)}l(as,"startSilenceMonitor");const li=class li{constructor(h=24e3,y=null){
const w=window.AudioContext||window.webkitAudioContext;this.ctx=new w({sampleRate:h}),this.nextStartTime=
0,this.bufferDelay=.06,this.started=!1,this.sources=new Set,this.onIdle=typeof y=="function"?y:null,
this._idleTimer=null}isPlaying(){return this.sources.size>0}async addChunk(h){if(!this.ctx)return;this.
_idleTimer&&(clearTimeout(this._idleTimer),this._idleTimer=null);const y=atob(h),w=new Uint8Array(y.
length);for(let F=0;F<y.length;F++)w[F]=y.charCodeAt(F);const S=new Int16Array(w.buffer);if(!S.length)
return;const L=new Float32Array(S.length);for(let F=0;F<S.length;F++)L[F]=S[F]/32768;const P=this.ctx.
createBuffer(1,L.length,this.ctx.sampleRate);P.getChannelData(0).set(L),this.ctx.state==="suspended"&&
await this.ctx.resume();const M=this.ctx.createBufferSource();M.buffer=P,M.connect(this.ctx.destination),
this.sources.add(M),M.onended=()=>{this.sources.delete(M),this.sources.size===0&&this.ctx&&this.onIdle&&
(this._idleTimer&&clearTimeout(this._idleTimer),this._idleTimer=setTimeout(()=>{this._idleTimer=null,
this.sources.size===0&&this.ctx&&this.onIdle&&this.onIdle()},280))},(!this.started||this.nextStartTime<
this.ctx.currentTime)&&(this.nextStartTime=this.ctx.currentTime+this.bufferDelay,this.started=!0);const I=Math.
max(this.ctx.currentTime,this.nextStartTime);M.start(I),this.nextStartTime=I+P.duration}flush(){this.
_idleTimer&&(clearTimeout(this._idleTimer),this._idleTimer=null),this.sources.forEach(h=>{try{h.onended=
null,h.stop(),h.disconnect()}catch{}}),this.sources.clear(),this.nextStartTime=0,this.started=!1}stop(){
if(this.flush(),this.ctx){try{this.ctx.close()}catch{}this.ctx=null}}};l(li,"RealTimeAudioPlayer");let On=li;
const ci=class ci{constructor(){this.active=!1,this.capturing=!1,this.sessionId=null,this.abortCtrl=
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
new Map}isActive(){return this.active}async start(h={}){if(this.active)return;const y=!!(h&&h.textOnly);
if(this.saving||this.stopping){showToast("\u524D\u306E\u4F1A\u8A71\u3092\u51E6\u7406\u4E2D\u3067\u3059\u3002\u3057\u3070\u3089\u304F\u304A\u5F85\u3061\u304F\u3060\u3055\u3044\u3002",
"warning",!0);return}const w=get("model-select")?get("model-select").value:"";if(!isRealtimeSessionModel()){
showToast("\u3053\u306E\u30E2\u30C7\u30EB\u306F\u30EA\u30A2\u30EB\u30BF\u30A4\u30E0\u4F1A\u8A71\u306B\u5BFE\u5FDC\u3057\u3066\u3044\u307E\u305B\u3093",
"warning",!0);return}if(window.LiveChatTranscript&&window.LiveChatTranscript.reset(),!currentThreadId)
try{const V=await(await apiFetch(CHAT_CONFIG.urls.handleThreads,{method:"POST",headers:{"Content-Typ\
e":"application/json"},body:JSON.stringify({is_temporary:temporaryChatEnabled})})).json();currentThreadId=
V.id!==null&&V.id!==void 0?String(V.id):V.id,setTemporaryChatUiState(!!(V&&V.is_temporary)),setCurrentChatHeaderTitle(
V&&V.title),applyTemporaryChatRuntimeMeta(V||{}),ensureTemporaryChatHeartbeat(!0),history.pushState(
{},"","/c/"+V.id),get("welcome-screen").classList.add("hidden")}catch(H){showToast("\u30B9\u30EC\u30C3\u30C9\u306E\u4F5C\u6210\u306B\u5931\u6557\u3057\u307E\u3057\u305F: "+
H.message,"error",!0);return}const S=typeof OPENAI_LIVE_STS_MODELS!="undefined"&&OPENAI_LIVE_STS_MODELS.
has(w),L=typeof OPENAI_LIVE_EAGERNESS_MODELS!="undefined"&&OPENAI_LIVE_EAGERNESS_MODELS.has(w),P=S&&
get("sts-live-mode")&&get("sts-live-mode").value||"conversation",M=L&&get("sts-speech-eagerness")&&get(
"sts-speech-eagerness").value||"",I={model:w,thread_id:currentThreadId,voice:get("sts-voice")?get("s\
ts-voice").value:"",speed:get("sts-speed")?get("sts-speed").value:"",rate_in:get("sts-rate-in")?get(
"sts-rate-in").value:"",rate_out:get("sts-rate-out")?get("sts-rate-out").value:"",thinking_level:get(
"sts-thinking-level")?get("sts-thinking-level").value:"",include_thoughts:get("sts-include-thoughts")?
get("sts-include-thoughts").checked:!1,reasoning_effort:get("sts-reasoning-effort")?get("sts-reasoni\
ng-effort").value:"",live_mode:S?P:"",speech_eagerness:M,target_lang:(isGeminiLiveTranslateModel()||
w==="gpt-realtime-translate"||S&&P==="translate")&&get("sts-target-lang")?get("sts-target-lang").value:
""};isXaiLiveTranscribeModel()&&get("sts-custom-vocab")&&(I.custom_vocabulary=get("sts-custom-vocab").
value.split(/[,、\n]/)),isGeminiLiveTranscribeModel()&&(I.transcription_mode=get("sts-transcribe-mo\
de")?get("sts-transcribe-mode").value:"VERBATIM",I.custom_vocabulary=get("sts-custom-vocab")?get("st\
s-custom-vocab").value.split(/[,、\n]/).map(H=>H.trim()).filter(Boolean).slice(0,1e3):[]),this.saved=
!1,this.userTranscript="",this.assistantTranscript="",this.assistantThought="",this.responseDoneCount=
0,this.lastAudioAt=0,this.streamError=null,this.rtPlayer=null,this.audioQueue=[],this.audioFlush=null,
this.assistantAudioChunks=[],this.assistantAudioBytes=0,this.userAudioChunks=[],this.userTurnBreak=!1,
this.assistantTurnBreak=!1,this.userInterim="",this.fullDuplex=S,this.liveMode=S?P:"conversation",this.
micMuted=!1,this.audioGen=0,this.liveTurns=[],this.liveTurnMap=new Map,this.directTurnSeq=0,this.activeDirectUserTurnId=
null,this.activeDirectAssistantTurnId=null,this.directTurnAudioChunks=new Map,setStsStatus("\u63A5\u7D9A\u4E2D...",
!0);let F=!1;if(isGeminiLiveModel()&&(F=await this._tryStartDirect(I)),!F){try{const H=await apiFetch(
"/api/realtime/start",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(
I)}),V=await H.json().catch(()=>({}));if(!H.ok)throw new Error(V.error||"\u30BB\u30C3\u30B7\u30E7\u30F3\u958B\u59CB\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
this.sessionId=V.session_id,this.rateIn=V.rate_in||this.rateIn,this.rateOut=V.rate_out||this.rateOut,
typeof V.full_duplex=="boolean"&&(this.fullDuplex=V.full_duplex),typeof V.live_mode=="string"&&V.live_mode&&
(this.liveMode=V.live_mode)}catch(H){setStsStatus("\u63A5\u7D9A\u30A8\u30E9\u30FC",!1),showToast("\u30EA\u30A2\
\u30EB\u30BF\u30A4\u30E0\u30BB\u30C3\u30B7\u30E7\u30F3\u3092\u958B\u59CB\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F: "+
H.message,"error",!0);return}this.abortCtrl=new AbortController,this._openStream()}if(this.active=!0,
this.capturing=!1,typeof this._syncMuteUi=="function"&&this._syncMuteUi(),y)setStsStatus("\u30E9\u30A4\u30D6\u63A5\u7D9A\u4E2D\uFF08\u30C6\u30AD\u30B9\
\u30C8/\u97F3\u58F0\uFF09",!0);else{try{await this._startCapture(),this.capturing=!0}catch(H){setStsStatus(
"\u30DE\u30A4\u30AF\u30A8\u30E9\u30FC",!1),showToast("\u30DE\u30A4\u30AF\u3092\u5229\u7528\u3067\u304D\u307E\u305B\u3093: "+
H.message,"error",!0),this._cancel();return}get("mic-btn")&&(get("mic-btn").classList.remove("bg-gra\
y-700"),get("mic-btn").classList.add("bg-red-600","animate-pulse")),setStsStatus(this.fullDuplex?this.
liveMode==="translate"?"\u540C\u6642\u901A\u8A33\u4E2D\uFF08\u8A71\u3057\u306A\u304C\u3089\u7FFB\u8A33\u3057\u307E\u3059\uFF09":
"\u4F1A\u8A71\u4E2D\uFF08\u805E\u304D\u306A\u304C\u3089\u8A71\u305B\u307E\u3059\uFF09":"\u8A71\u3057\u3066\u304F\u3060\u3055\u3044...",
!0)}}_buildDirectSetup(h){const y=h.model,w=this.directTranscribe,S=this.directTranslate,L={responseModalities:w?
["TEXT"]:["AUDIO"]},P={model:"models/"+y,generationConfig:L,sessionResumption:{}};return w?(P.inputAudioTranscription=
{mode:h.transcription_mode||"VERBATIM",languageCodes:[]},h.custom_vocabulary&&h.custom_vocabulary.length&&
(P.inputAudioTranscription.customVocabulary=h.custom_vocabulary)):(P.inputAudioTranscription={},P.outputAudioTranscription=
{},S?L.translationConfig={targetLanguageCode:normalizeGeminiTargetLang(h.target_lang),echoTargetLanguage:!1}:
h.voice&&(L.speechConfig={voiceConfig:{prebuiltVoiceConfig:{voiceName:h.voice}}}),this.directThinking&&
h.thinking_level&&(L.thinkingConfig={thinkingLevel:h.thinking_level,includeThoughts:!!h.include_thoughts})),
{setup:P}}async _tryStartDirect(h){let y=null;this.directModel=h.model,this.directTranscribe=isGeminiLiveTranscribeModel(),
this.directTranslate=isGeminiLiveTranslateModel(),this.directThinking=isGeminiLiveThinkingModel();const w={
model:h.model};this.directTranscribe?(w.transcription_mode=h.transcription_mode||"VERBATIM",w.custom_vocabulary=
h.custom_vocabulary||[]):(w.voice=h.voice,w.thinking_level=h.thinking_level,w.include_thoughts=h.include_thoughts,
w.target_lang=h.target_lang);try{const S=await apiFetch("/api/gemini/session",{method:"POST",headers:{
"Content-Type":"application/json"},body:JSON.stringify(w)}),L=await S.json().catch(()=>({}));if(!S.ok||
!L.direct||!L.token)return L.reason!=="vertex_ai"&&console.warn("Gemini Live: browser-direct unavail\
able, using the server session",L.reason||L.error||S.status),!1;y=L}catch(S){return console.warn("Ge\
mini Live: token request failed, using the server session",S),!1}this.rateIn=y.rate_in||16e3,this.rateOut=
y.rate_out||24e3,this.directUrl=y.url,this.directToken=y.token,this.directExpiresAt=Date.parse(y.expires_at||
"")||0,this.directSetup=this._buildDirectSetup(h),this.transcriptionMode=(h.transcription_mode||"VER\
BATIM").toUpperCase(),this.resumeHandle=null,this.directResumes=0,this.goAwayNotified=!1,this.usageMetadata=
null,this.directStartedAt=Date.now();try{return await this._connectDirect(),!0}catch(S){if(console.warn(
"Gemini Live: direct connection failed, using the server session",S),this.direct=!1,this.directSetup=
null,this.ws){try{this.ws.close()}catch{}this.ws=null}return this.rateIn=24e3,this.rateOut=24e3,!1}}_connectDirect(){
return new Promise((h,y)=>{let w=!1;const S=l(M=>{w||(w=!0,clearTimeout(L),M?y(M):h())},"finish"),L=setTimeout(
()=>S(new Error("\u63A5\u7D9A\u304C\u30BF\u30A4\u30E0\u30A2\u30A6\u30C8\u3057\u307E\u3057\u305F")),12e3);
let P;try{P=new WebSocket(this.directUrl+"?access_token="+encodeURIComponent(this.directToken))}catch(M){
S(M);return}this.ws=P,this.direct=!0,this.directReady=S,P.binaryType="arraybuffer",P.onopen=()=>{if(this.
ws!==P)return;const M=JSON.parse(JSON.stringify(this.directSetup));this.resumeHandle&&(M.setup.sessionResumption=
{handle:this.resumeHandle});try{P.send(JSON.stringify(M))}catch(I){S(I)}},P.onmessage=M=>{this.ws===
P&&this._handleDirectMessage(M)},P.onerror=()=>S(new Error("\u63A5\u7D9A\u306B\u5931\u6557\u3057\u307E\u3057\u305F")),
P.onclose=M=>{this.ws===P&&this._directClosed(M)}})}_handleDirectMessage(h){let y=null;try{y=JSON.parse(
typeof h.data=="string"?h.data:new TextDecoder().decode(h.data))}catch{return}if(y.setupComplete!==void 0){
const M=this.directReady;this.directReady=null,M&&M()}const w=y.usageMetadata||y.usage_metadata;w&&typeof w==
"object"&&(this.usageMetadata=w);const S=y.serverContent;if(S){if(S.modelTurn&&(S.modelTurn.parts||[]).
forEach(M=>{const I=M.inlineData||{};if(I.data&&this._playDirectAudio(I.data),M.text)if(M.thought)if(this.
assistantThought+=M.text,this.directTranscribe)window.LiveChatTranscript&&window.LiveChatTranscript.
logThought(this.assistantThought);else{const F=this._ensureDirectTurn("assistant");F.thought+=M.text,
window.LiveChatTranscript&&window.LiveChatTranscript.upsertThought&&window.LiveChatTranscript.upsertThought(
F.id,F.thought)}else this.directTranscribe||this._appendDirectAssistant(M.text)}),S.outputTranscription&&
S.outputTranscription.text&&this._appendDirectAssistant(S.outputTranscription.text),S.inputTranscription&&
S.inputTranscription.text){const M=String(S.inputTranscription.text);if(this.directTranscribe&&this.
transcriptionMode==="SMART"?this.userTranscript=M:this.userTranscript+=(this.userTurnBreak&&this.userTranscript?
`
`:"")+M,this.userInterim="",this.userTurnBreak=!1,!this.directTranscribe&&window.LiveChatTranscript&&
window.LiveChatTranscript.upsertTurn){const F=this._ensureDirectTurn("user");F.text+=M,window.LiveChatTranscript.
upsertTurn(F.id,"user",F.text)}else window.VoiceStudio&&window.VoiceStudio.log("user",this.userTranscript)}else if(S.
interimInputTranscription&&typeof S.interimInputTranscription.text=="string")if(this.userInterim=S.interimInputTranscription.
text,!this.directTranscribe&&window.LiveChatTranscript&&window.LiveChatTranscript.upsertTurn){const M=this.
_ensureDirectTurn("user"),I=this.userInterim?M.text?M.text+" "+this.userInterim:this.userInterim:M.text;
I&&window.LiveChatTranscript.upsertTurn(M.id,"user",I)}else{const M=this.userInterim?this.userTranscript?
this.userTranscript+`
`+this.userInterim:this.userInterim:this.userTranscript;window.VoiceStudio&&window.VoiceStudio.log("\
user",M)}S.interrupted&&this._flushPlayback(),S.turnComplete&&(this.userTurnBreak=!0,this.assistantTurnBreak=
!0,this.activeDirectUserTurnId=null,this.activeDirectAssistantTurnId=null,this.responseDoneCount+=1,
this.active&&(!this.rtPlayer||!this.rtPlayer.isPlaying())&&setStsStatus(this.micMuted?"\u30DE\u30A4\u30AF\u30DF\u30E5\u30FC\u30C8\u4E2D":
"\u8A71\u3057\u3066\u304F\u3060\u3055\u3044...",!0))}const L=y.interactionStatus||y.serverContent&&y.
serverContent.interactionStatus;if(L){const M=String(L).toUpperCase();setStsStatus(M==="IN_PROGRESS"?
"\u8003\u3048\u4E2D...":this.micMuted?"\u30DE\u30A4\u30AF\u30DF\u30E5\u30FC\u30C8\u4E2D":"\u8A71\u3057\u3066\u304F\u3060\u3055\u3044...",
!0),M==="IDLE"&&(this.activeDirectAssistantTurnId=null,this.assistantTurnBreak=!0,this.responseDoneCount+=
1)}const P=y.sessionResumptionUpdate;P&&P.resumable&&P.newHandle&&(this.resumeHandle=P.newHandle),y.
goAway&&!this.goAwayNotified&&(this.goAwayNotified=!0,showToast("Gemini Live\u306E\u30BB\u30C3\u30B7\u30E7\u30F3\u4E0A\u9650\u304C\u8FD1\u3065\u3044\u3066\u3044\u307E\u3059\u3002\u307E\u3082\u306A\u304F\u81EA\u52D5\u3067\
\u7D42\u4E86\u3057\u307E\u3059\u3002","warning",!0)),y.error&&(this.streamError=y.error&&y.error.message||
"Gemini Live \u30A8\u30E9\u30FC",setStsStatus("\u30A8\u30E9\u30FC",!1))}_ensureDirectTurn(h,y=!1){const w=h===
"user"?this.activeDirectUserTurnId:this.activeDirectAssistantTurnId;if(!y&&w&&this.liveTurnMap.has(w))
return this.liveTurnMap.get(w);this.directTurnSeq+=1;const S=(h==="user"?"du":"da")+this.directTurnSeq,
L={id:S,role:h,text:"",thought:""};return this.liveTurns.push(L),this.liveTurnMap.set(S,L),h==="user"?
this.activeDirectUserTurnId=S:this.activeDirectAssistantTurnId=S,L}_appendDirectAssistant(h){if(!h)return;
const y=this.assistantTurnBreak||!this.activeDirectAssistantTurnId,w=String(h);if(this.assistantTurnBreak&&
this.assistantTranscript&&!this.assistantTranscript.endsWith(`
`)&&(h=`
`+h),this.assistantTurnBreak=!1,this.assistantTranscript+=h,!this.directTranscribe&&window.LiveChatTranscript&&
window.LiveChatTranscript.upsertTurn){const S=this._ensureDirectTurn("assistant",y);S.text+=w,window.
LiveChatTranscript.upsertTurn(S.id,"assistant",S.text)}else window.VoiceStudio&&window.VoiceStudio.log(
"assistant",this.assistantTranscript)}_playDirectAudio(h){this.lastAudioAt=Date.now();const y=atob(h),
w=new Uint8Array(y.length);for(let S=0;S<y.length;S++)w[S]=y.charCodeAt(S);if(this.assistantAudioBytes+
w.length<=20*1024*1024&&(this.assistantAudioChunks.push(w),this.assistantAudioBytes+=w.length,!this.
directTranscribe)){const S=this._ensureDirectTurn("assistant",this.assistantTurnBreak&&!this.activeDirectAssistantTurnId);
let L=this.directTurnAudioChunks.get(S.id);L||(L=[],this.directTurnAudioChunks.set(S.id,L)),L.push(w)}
stsOpt("sts-auto-play")&&(this.rtPlayer||(this.rtPlayer=new On(this.rateOut||24e3,()=>{this.active&&
!this.stopping&&setStsStatus(this.micMuted?"\u30DE\u30A4\u30AF\u30DF\u30E5\u30FC\u30C8\u4E2D":"\u8A71\u3057\u3066\u304F\u3060\
\u3055\u3044...",!0)}),hn=this.rtPlayer),setStsStatus("\u518D\u751F\u4E2D...",!0),this.rtPlayer.addChunk(
h))}_directClosed(h){const y=this.directReady;if(this.directReady=null,y&&y(new Error("\u63A5\u7D9A\u304C\u7D42\u4E86\u3057\u307E\u3057\u305F")),
this.ws=null,!(!this.direct||!this.active||this.saved||this.stopping)){if(this.resumeHandle&&(!this.
directExpiresAt||Date.now()<this.directExpiresAt)&&this.directResumes<3){this.directResumes+=1,setStsStatus(
"\u518D\u63A5\u7D9A\u4E2D...",!0),this._connectDirect().catch(()=>{this.streamError="Gemini Live \u306E\u518D\u63A5\
\u7D9A\u306B\u5931\u6557\u3057\u307E\u3057\u305F",this.stop()});return}h&&h.code&&h.code!==1e3&&(this.
streamError="Gemini Live \u306E\u63A5\u7D9A\u304C\u7D42\u4E86\u3057\u307E\u3057\u305F"+(h.reason?": "+
h.reason:" (code "+h.code+")")),this.stop()}}_openStream(){const h="/api/realtime/stream?session_id="+
encodeURIComponent(this.sessionId),y=window.ProgressSpinner&&typeof window.ProgressSpinner.manualRequestOptions==
"function"?window.ProgressSpinner.manualRequestOptions({credentials:"include",signal:this.abortCtrl.
signal}):{credentials:"include",signal:this.abortCtrl.signal};fetch(h,y).then(w=>{if(!w.ok)throw new Error(
"SSE stream failed ("+w.status+")");this.reader=w.body.getReader(),this._readLoop()}).catch(w=>{w&&w.
name==="AbortError"||(this.streamError=w&&w.message?w.message:"\u30B9\u30C8\u30EA\u30FC\u30E0\u30A8\u30E9\u30FC",
this.active&&(setStsStatus("\u30B9\u30C8\u30EA\u30FC\u30E0\u30A8\u30E9\u30FC",!1),showToast("\u30EA\u30A2\u30EB\u30BF\u30A4\u30E0\u63A5\
\u7D9A\u304C\u5207\u65AD\u3055\u308C\u307E\u3057\u305F","error",!0)))})}async _readLoop(){const h=new TextDecoder;
let y="";try{for(;this.reader;){const{done:w,value:S}=await this.reader.read();if(w)break;y+=h.decode(
S,{stream:!0});let L;for(;(L=y.indexOf(`

`))>=0;){const P=y.slice(0,L);y=y.slice(L+2);for(const M of P.split(`
`)){if(!M.startsWith("data: "))continue;let I=null;try{I=JSON.parse(M.slice(6))}catch{continue}this.
_handleEvent(I)}}}}catch(w){if(w&&w.name==="AbortError")return;this.active&&(this.streamError=w&&w.message?
w.message:"\u30B9\u30C8\u30EA\u30FC\u30E0\u30A8\u30E9\u30FC")}finally{this.reader=null}}_readyStatusLabel(){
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
_readyStatusLabel(),!0)}),hn=this.rtPlayer),this.stopping||setStsStatus(this.fullDuplex?this.liveMode===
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
hn=null}_startCapture(){return navigator.mediaDevices.getUserMedia(Ri()).then(h=>{if(this.stream=h,this.
direct&&window.MediaRecorder)try{this.userAudioChunks=[];try{this.userRecorder=new MediaRecorder(h,{
audioBitsPerSecond:32e3})}catch{this.userRecorder=new MediaRecorder(h)}this.userRecorder.ondataavailable=
I=>{I.data&&I.data.size&&this.userAudioChunks.push(I.data)},this.userRecorder.start(500)}catch{this.
userRecorder=null}const y=this.rateIn||24e3,w=os(h,y);this.audioCtx=w.ctx;const S=w.source,L=this.audioCtx.
sampleRate,P=4096;this.processor=this.audioCtx.createScriptProcessor(P,1,1),this.processor.onaudioprocess=
I=>{if(!this.active||!this.capturing||this.micMuted)return;const F=I.inputBuffer.getChannelData(0),H=rs(
F,L,y);!H||!H.byteLength||this._sendAudio(H)},S.connect(this.processor);const M=this.audioCtx.createGain();
M.gain.value=0,this.processor.connect(M),M.connect(this.audioCtx.destination)})}_sendAudio(h){if(this.
active){if(this.direct){if(!this.ws||this.ws.readyState!==WebSocket.OPEN)return;try{this.ws.send(JSON.
stringify({realtimeInput:{audio:{data:ri(new Uint8Array(h)),mimeType:"audio/pcm;rate="+(this.rateIn||
16e3)}}}))}catch{}return}this.sessionId&&(this.audioQueue.push(new Uint8Array(h)),this.audioQueue.length>
24&&this.audioQueue.splice(0,this.audioQueue.length-24),this.audioFlush||(this.audioFlush=this._flushAudio()))}}async _flushAudio(){
try{for(;this.audioQueue.length&&this.sessionId;){const h=this.audioQueue.splice(0,this.audioQueue.length),
y=h.reduce((I,F)=>I+F.byteLength,0),w=new Uint8Array(y);let S=0;h.forEach(I=>{w.set(I,S),S+=I.byteLength});
const L="/api/realtime/audio?session_id="+encodeURIComponent(this.sessionId),P={method:"POST",credentials:"\
include",headers:{"X-CSRF-Token":csrfToken,"Content-Type":"application/octet-stream"},body:w.buffer},
M=window.ProgressSpinner&&typeof window.ProgressSpinner.manualRequestOptions=="function"?window.ProgressSpinner.
manualRequestOptions(P):P;try{await fetch(L,M)}catch{}}}finally{this.audioFlush=null}}_stopCapture(){
if(this.capturing=!1,this.processor){try{this.processor.disconnect()}catch{}this.processor=null}if(this.
userRecorder){const h=this.userRecorder;this.userRecorder=null,this.userRecorderDone=new Promise(y=>{
let w=!1;const S=l(()=>{w||(w=!0,y())},"finish");h.addEventListener("stop",S,{once:!0});try{h.stop()}catch{
S()}setTimeout(S,1500)})}if(this.stream){try{this.stream.getTracks().forEach(h=>h.stop())}catch{}this.
stream=null}if(this.audioCtx){try{this.audioCtx.close()}catch{}this.audioCtx=null}Vn(),Sn()}async enableMicCapture(){
if(!(!this.active||this.capturing))try{await this._startCapture(),this.capturing=!0,get("mic-btn")&&
(get("mic-btn").classList.remove("bg-gray-700"),get("mic-btn").classList.add("bg-red-600","animate-p\
ulse")),setStsStatus("\u8A71\u3057\u3066\u304F\u3060\u3055\u3044...",!0)}catch(h){showToast("\u30DE\u30A4\u30AF\u3092\u5229\u7528\u3067\
\u304D\u307E\u305B\u3093: "+(h&&h.message?h.message:h),"error",!0)}}async sendText(h){const y=String(
h||"").trim();if(!y||!this.active)return!1;if(!supportsLiveTextInput())return showToast("\u3053\u306E\u30E2\u30C7\u30EB\u306F\u97F3\u58F0\u5165\u529B\u5C02\
\u7528\u3067\u3059","warning",!0),!1;if(this.direct){if(!this.ws||this.ws.readyState!==WebSocket.OPEN)
return showToast("\u30E9\u30A4\u30D6\u63A5\u7D9A\u304C\u78BA\u7ACB\u3055\u308C\u3066\u3044\u307E\u305B\u3093",
"error",!0),!1;try{if(this.ws.send(JSON.stringify({clientContent:{turns:[{role:"user",parts:[{text:y}]}],
turnComplete:!0}})),this.userTranscript+=(this.userTranscript?`
`:"")+y,!this.directTranscribe&&window.LiveChatTranscript&&window.LiveChatTranscript.upsertTurn){const w=this.
_ensureDirectTurn("user",!0);w.text=y,this.activeDirectUserTurnId=null,window.LiveChatTranscript.upsertTurn(
w.id,"user",y)}else window.LiveChatTranscript&&window.LiveChatTranscript.log("user",this.userTranscript);
return setStsStatus("\u5FDC\u7B54\u5F85\u3061...",!0),!0}catch(w){return showToast("\u30C6\u30AD\u30B9\u30C8\u9001\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F: "+
(w&&w.message?w.message:w),"error",!0),!1}}try{const w=await apiFetch("/api/realtime/text",{method:"\
POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({session_id:this.sessionId,text:y})}),
S=await w.json().catch(()=>({}));if(!w.ok)throw new Error(S.error||"\u30C6\u30AD\u30B9\u30C8\u9001\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
return setStsStatus("\u5FDC\u7B54\u5F85\u3061...",!0),!0}catch(w){return showToast("\u30C6\u30AD\u30B9\u30C8\u9001\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F: "+
(w&&w.message?w.message:w),"error",!0),!1}}async sendTextOrStart(h){const y=String(h||"").trim();return!y||
!this.active&&(await this.start({textOnly:!0}),!this.active)?!1:await this.sendText(y)}async stop(){
if(!this.active)return;if(this.active=!1,this.stopping=!0,this._stopCapture(),setStsStatus("\u5FDC\u7B54\u3092\u5F85\u3063\u3066\u3044\u307E\
\u3059...",!0),this.audioFlush)try{await this.audioFlush}catch{}if(this.direct){if(this.ws&&this.ws.
readyState===WebSocket.OPEN)try{this.ws.send(JSON.stringify({realtimeInput:{audioStreamEnd:!0}}))}catch{}}else
try{await apiFetch("/api/realtime/commit",{method:"POST",headers:{"Content-Type":"application/json"},
body:JSON.stringify({session_id:this.sessionId})})}catch{}const h=Date.now(),y=this.responseDoneCount;
let w=this.lastAudioAt;for(;Date.now()-h<2e4&&!(this.responseDoneCount>y||(this.lastAudioAt>w&&(w=this.
lastAudioAt),!this.speechActive&&Date.now()-h>2e3&&Date.now()-w>2500));)await new Promise(S=>setTimeout(
S,250));await this._save()}async _save(){if(!this.saved){this.saved=!0,this.saving=!0;try{if(this.direct)
await this._postDirectSave();else{const h=await apiFetch("/api/realtime/save",{method:"POST",headers:{
"Content-Type":"application/json"},body:JSON.stringify({session_id:this.sessionId,thread_id:currentThreadId})}),
y=await h.json().catch(()=>({}));if(!h.ok)throw new Error(y.error||"\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
y.thread_id&&!currentThreadId&&(currentThreadId=String(y.thread_id))}if(this.streamError)setStsStatus(
"\u30A8\u30E9\u30FC",!1),showToast("\u30EA\u30A2\u30EB\u30BF\u30A4\u30E0\u4F1A\u8A71\u3067\u30A8\u30E9\u30FC\u304C\u767A\u751F\u3057\u307E\u3057\u305F: "+
this.streamError,"error",!0);else{setStsStatus("\u4FDD\u5B58\u3057\u307E\u3057\u305F",!1),setTimeout(
()=>setStsStatus("Tap to speak",!1),1200);try{await loadMessages(currentThreadId)}catch{}window.LiveChatTranscript&&
window.LiveChatTranscript.clear()}}catch(h){setStsStatus("\u4FDD\u5B58\u30A8\u30E9\u30FC",!1),showToast(
"\u97F3\u58F0\u4F1A\u8A71\u306E\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F: "+(h&&h.message?
h.message:h),"error",!0)}finally{this.saving=!1,this.stopping=!1,this._cleanup()}}}async _postDirectSave(){
let h="";if(this.assistantAudioChunks.length){const P=this.assistantAudioChunks.reduce((F,H)=>F+H.byteLength,
0),M=new Uint8Array(P);let I=0;this.assistantAudioChunks.forEach(F=>{M.set(F,I),I+=F.byteLength}),h=
ri(M)}if(this.userRecorderDone)try{await this.userRecorderDone}catch{}const y=this.userAudioChunks.length?
await ls(new Blob(this.userAudioChunks)):"",w=!this.directTranscribe&&this.liveTurns.length?this.liveTurns.
map(P=>{const M={role:P.role,text:(P.text||"").trim()};if(P.role==="assistant"){P.thought&&P.thought.
trim()&&(M.thought=P.thought.trim());const I=this.directTurnAudioChunks.get(P.id)||[];if(I.length){const F=I.
reduce((ee,X)=>ee+X.byteLength,0),H=new Uint8Array(F);let V=0;I.forEach(ee=>{H.set(ee,V),V+=ee.byteLength}),
M.audio_base64=ri(H)}}return M}).filter(P=>P.text||P.thought||P.audio_base64):null,S=await apiFetch(
"/api/gemini/save_sts",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(
{thread_id:currentThreadId,model:this.directModel||get("model-select").value,user_text:this.userTranscript,
assistant_text:this.assistantTranscript,assistant_thought:this.assistantThought,audio_base64:h,user_audio_base64:y,
turns:w&&w.length?w:null,usage_metadata:this.usageMetadata||null,duration_ms:this.directStartedAt?Math.
max(0,Date.now()-this.directStartedAt):null})}),L=await S.json().catch(()=>({}));if(!S.ok)throw new Error(
L.error||"\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F");L.thread_id&&!currentThreadId&&(currentThreadId=
String(L.thread_id))}_cancel(){if(window.LiveChatTranscript&&window.LiveChatTranscript.clear(),this.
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
-gray-700"))}};l(ci,"RealtimeVoiceSession");let oi=ci;function os(f,h){const y=window.AudioContext||
window.webkitAudioContext;if(!y)throw new Error("AudioContext not supported");let w=null;try{return w=
new y({sampleRate:h}),{ctx:w,source:w.createMediaStreamSource(f)}}catch{if(w)try{w.close()}catch{}return w=
new y,{ctx:w,source:w.createMediaStreamSource(f)}}}l(os,"openMicAudioSource");function rs(f,h,y){let w=f;
if(h!==y&&h>0&&y>0){const L=h/y,P=Math.floor(w.length/L),M=new Float32Array(P);for(let I=0;I<P;I++)M[I]=
w[Math.min(Math.floor(I*L),w.length-1)];w=M}const S=new Int16Array(w.length);for(let L=0;L<w.length;L++){
const P=Math.max(-1,Math.min(1,w[L]));S[L]=P<0?P*32768:P*32767}return S.buffer}l(rs,"pcm16FromFloat3\
2");function ri(f){let h="";for(let w=0;w<f.length;w+=32768)h+=String.fromCharCode.apply(null,f.subarray(
w,w+32768));return btoa(h)}l(ri,"bytesToBase64");function ls(f){return new Promise((h,y)=>{const w=new FileReader;
w.onload=()=>h(String(w.result||"").split(",")[1]||""),w.onerror=()=>y(w.error||new Error("\u97F3\u58F0\u306E\u8AAD\u307F\u53D6\u308A\u306B\u5931\
\u6557\u3057\u307E\u3057\u305F")),w.readAsDataURL(f)})}l(ls,"blobToBase64");const $t=new oi,ji=(()=>{
const y={idle:"bg-gray-600",connecting:"bg-amber-500 animate-pulse",streaming:"bg-emerald-600 animat\
e-pulse",paused:"bg-amber-500",stopped:"bg-gray-600",error:"bg-red-600",closed:"bg-gray-600"};let w=null,
S=null,L=!1,P=null,M=!1,I=0,F=0,H=null,V="idle",ee=!1,X=null;const J=l(te=>document.getElementById(te),
"$"),ie=l(te=>{const pe=Object.assign({},te||{});return window.ProgressSpinner&&typeof window.ProgressSpinner.
manualRequestOptions=="function"?window.ProgressSpinner.manualRequestOptions(pe):(pe.progressSpinner=
!1,pe)},"noSpinner");function Y(te,pe){V=pe;const Ae=J("lyria-status-text"),Le=J("lyria-status-dot");
Ae&&(Ae.textContent=te),Le&&(Le.className="w-2 h-2 rounded-full inline-block "+(y[pe]||y.idle)),ye(),
Re()}l(Y,"setStatus");function he(){const te=F?Math.floor((Date.now()-F)/1e3):0,pe=String(Math.floor(
te/60)).padStart(2,"0"),Ae=String(te%60).padStart(2,"0");return`${pe}:${Ae}`}l(he,"formatElapsed");function le(){
F||(F=Date.now());const te=J("lyria-elapsed");te&&(te.textContent=he()),H||(H=window.setInterval(()=>{
const pe=J("lyria-elapsed");pe&&(pe.textContent=he())},1e3))}l(le,"startElapsedTimer");function be(){
H&&(window.clearInterval(H),H=null)}l(be,"stopElapsedTimer");function ye(){const te=J("lyria-play-bt\
n"),pe=J("lyria-pause-btn"),Ae=J("lyria-stop-btn"),Le=J("lyria-reset-btn"),He=!!w,nt=V==="streaming"||
V==="connecting";if(te){te.disabled=ee;const vt=te.querySelector("i");vt&&(vt.className="fas fa-play")}
pe&&(pe.disabled=ee||!nt),Ae&&(Ae.disabled=ee||!He||!nt),Le&&(Le.disabled=ee||!He||!nt)}l(ye,"update\
TransportButtons");function Re(){const te=J("lyria-save-btn");if(!te)return;const pe=!!w&&V!=="idle"&&
V!=="connecting"&&V!=="error";te.classList.toggle("hidden",!pe)}l(Re,"updateSaveButton");function Je(te,pe){
const Ae=J("lyria-prompt-rows");if(!Ae)return;const Le=document.createElement("div");Le.className="f\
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
const vt=Le.querySelector(".lyria-prompt-remove");vt&&vt.addEventListener("click",()=>{Ae.querySelectorAll(
".lyria-prompt-row-wrap").length<=1||Le.remove()}),Le.classList.add("lyria-prompt-row-wrap"),Ae.appendChild(
Le)}l(Je,"addPromptRow");function Ze(){const te=document.querySelectorAll("#lyria-prompt-rows .lyria\
-prompt-row-wrap"),pe=[];return te.forEach(Ae=>{const Le=Ae.querySelector('input[type="text"]'),He=Ae.
querySelector('input[type="range"]'),nt=(Le?Le.value:"").trim();nt&&pe.push({text:nt,weight:parseFloat(
He?He.value:1)||1})}),pe}l(Ze,"collectPrompts");function at(){const te={},pe=l(ds=>{const di=J(ds);return di&&
di.value!==""?parseFloat(di.value):void 0},"num"),Ae=pe("lyria-bpm");Ae!==void 0&&(te.bpm=Math.round(
Ae));const Le=pe("lyria-guidance");Le!==void 0&&(te.guidance=Le);const He=pe("lyria-density");He!==void 0&&
(te.density=He);const nt=pe("lyria-brightness");nt!==void 0&&(te.brightness=nt);const vt=pe("lyria-t\
emperature");vt!==void 0&&(te.temperature=vt);const dt=J("lyria-scale");dt&&dt.value&&(te.scale=dt.value);
const Pt=J("lyria-mode");Pt&&Pt.value&&(te.music_generation_mode=Pt.value);const tn=J("lyria-mute-ba\
ss"),yn=J("lyria-mute-drums"),qi=J("lyria-only-bass-drums");return tn&&(te.mute_bass=tn.checked),yn&&
(te.mute_drums=yn.checked),qi&&(te.only_bass_and_drums=qi.checked),te}l(at,"collectConfig");function Lt(){
[["lyria-bpm","lyria-bpm-label"],["lyria-guidance","lyria-guidance-label"],["lyria-density","lyria-d\
ensity-label"],["lyria-brightness","lyria-brightness-label"],["lyria-temperature","lyria-temperature\
-label"]].forEach(([pe,Ae])=>{const Le=J(pe),He=J(Ae);!Le||!He||Le.addEventListener("input",()=>{const nt=parseFloat(
Le.value);He.textContent=pe==="lyria-bpm"?String(Math.round(nt)):nt.toFixed(1)})})}l(Lt,"bindRangeLa\
bels");function Xt(){if(P){try{P.close()}catch{}P=null}M=!1,I=0}l(Xt,"resetPlayback");function Wt(){
if(L=!1,S&&typeof S.abort=="function")try{S.abort()}catch{}S=null}l(Wt,"closeStream");async function Yt(){
Wt(),S=new AbortController,L=!0;try{const te=await fetch(`/api/gemini/music/stream?session_id=${encodeURIComponent(
w)}`,ie({method:"GET",signal:S.signal,headers:{Accept:"text/event-stream"},cache:"no-store"}));if(!te.
ok){const He=await te.json().catch(()=>({}));throw new Error(He.error||"\u30B9\u30C8\u30EA\u30FC\u30E0\u63A5\u7D9A\u306B\u5931\u6557\u3057\u307E\u3057\u305F")}
const pe=te.body.getReader(),Ae=new TextDecoder;let Le="";for(;L;){const{done:He,value:nt}=await pe.
read();if(He)break;Le+=Ae.decode(nt,{stream:!0});const vt=Le.split(`

`);Le=vt.pop();for(const dt of vt){const Pt=dt.split(`
`).find(yn=>yn.startsWith("data: "));if(!Pt)continue;const tn=Pt.slice(6);try{const yn=JSON.parse(tn);
Ee(yn)}catch{}}}}catch(te){if(te&&te.name==="AbortError")return;L&&(Y("\u30B9\u30C8\u30EA\u30FC\u30E0\u5207\u65AD\u3002\u518D\u63A5\u7D9A\u3057\u307E\u3059\u2026",
"connecting"),window.setTimeout(()=>{L&&w&&Yt()},1200))}finally{L=!1}}l(Yt,"openStream");function Ee(te){
if(te&&te.snapshot){const pe=te.status;if(pe==="error"){Y("\u30A8\u30E9\u30FC","error"),be();return}
if(pe==="closed"||pe==="stopped"){Y("\u7D42\u4E86","closed"),be();return}Y(pe==="paused"?"\u4E00\u6642\u505C\u6B62\u4E2D":
"\u63A5\u7D9A\u4E2D...",pe==="paused"?"paused":"connecting");return}if(te&&te.audio){Y("\u518D\u751F\u4E2D...",
"streaming"),le(),Se(te.audio);return}if(te&&te.error){Y("\u30A8\u30E9\u30FC: "+te.error,"error"),be();
return}if(te&&te.final){Y("\u7D42\u4E86","closed"),be(),ye();return}}l(Ee,"handleStreamMessage");function Se(te){
if(!te)return;if(!P){const dt=window.AudioContext||window.webkitAudioContext;if(!dt)return;P=new dt(
{sampleRate:48e3}),M=!1,I=0}let pe;try{const dt=atob(te);pe=new Uint8Array(dt.length);for(let Pt=0;Pt<
dt.length;Pt++)pe[Pt]=dt.charCodeAt(Pt)}catch{return}const Ae=new Int16Array(pe.buffer),Le=Math.floor(
Ae.length/2);if(Le<1)return;const He=P.createBuffer(2,Le,48e3);for(let dt=0;dt<2;dt++){const Pt=He.getChannelData(
dt);for(let tn=0;tn<Le;tn++)Pt[tn]=Ae[tn*2+dt]/32768}P.state==="suspended"&&P.resume();const nt=P.createBufferSource();
nt.buffer=He,nt.connect(P.destination),M||(I=P.currentTime+.08,M=!0);const vt=Math.max(P.currentTime,
I);nt.start(vt),I=vt+He.duration}l(Se,"playChunk");async function Xe(te,pe){const Ae=await fetch("/a\
pi/gemini/music/command",ie({method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(
Object.assign({session_id:w,type:te},pe||{}))})),Le=await Ae.json().catch(()=>({}));if(!Ae.ok)throw new Error(
Le.error||"\u30B3\u30DE\u30F3\u30C9\u9001\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F");return Le}
l(Xe,"apiCommand");async function ot(){if(ee)return;const te=Ze();if(!te.length){showToast("\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u5165\u529B\
\u3057\u3066\u304F\u3060\u3055\u3044","warning",!0);return}ee=!0,ye(),Y("\u63A5\u7D9A\u4E2D...","con\
necting");try{const pe=await fetch("/api/gemini/music/start",ie({method:"POST",headers:{"Content-Typ\
e":"application/json"},body:JSON.stringify({weighted_prompts:te,config:at()})})),Ae=await pe.json().
catch(()=>({}));if(!pe.ok)throw new Error(Ae.error||"\u30BB\u30C3\u30B7\u30E7\u30F3\u958B\u59CB\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
w=Ae.session_id,X=at(),Y("\u63A5\u7D9A\u4E2D...","connecting"),Yt()}catch(pe){Y("\u30A8\u30E9\u30FC: "+
pe.message,"error"),showToast("Lyria RealTime: "+pe.message,"error",!0)}finally{ee=!1,ye()}}l(ot,"st\
artSession");async function xt(te){if(w){ee=!0,ye();try{await Xe("control",{action:te}),te==="PLAY"?
Y("\u518D\u751F\u4E2D...","streaming"):te==="PAUSE"?Y("\u4E00\u6642\u505C\u6B62\u4E2D","paused"):te===
"STOP"?Y("\u505C\u6B62\u4E2D","stopped"):te==="RESET_CONTEXT"&&Y("\u30B3\u30F3\u30C6\u30AD\u30B9\u30C8\u3092\u30EA\u30BB\u30C3\u30C8...",
"connecting")}catch(pe){showToast("Lyria RealTime: "+pe.message,"error",!0),Y("\u30A8\u30E9\u30FC: "+
pe.message,"error")}finally{ee=!1,ye()}}}l(xt,"control");async function gn(){if(!w)return;const te=Ze();
if(!te.length){showToast("\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"warning",!0);return}ee=!0;try{await Xe("prompts",{weighted_prompts:te}),Y("\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u9069\u7528\u3057\u307E\u3057\u305F",
V==="paused"?"paused":"streaming"),showToast("\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u9069\u7528\u3057\u307E\u3057\u305F",
"success")}catch(pe){showToast("Lyria RealTime: "+pe.message,"error",!0)}finally{ee=!1,ye()}}l(gn,"a\
pplyPrompts");async function en(){if(!w)return;const te=at(),pe=X||{},Ae=te.bpm!==void 0&&te.bpm!==pe.
bpm,Le=te.scale!==void 0&&te.scale!==pe.scale,He=Ae||Le;ee=!0;try{await Xe("config",{config:te,reset_context:He}),
X=te,Y(He?"\u8A2D\u5B9A\u3092\u9069\u7528\u3057\u307E\u3057\u305F\uFF08\u30B3\u30F3\u30C6\u30AD\u30B9\u30C8\u3092\u30EA\u30BB\u30C3\u30C8\uFF09":
"\u8A2D\u5B9A\u3092\u9069\u7528\u3057\u307E\u3057\u305F",V==="paused"?"paused":"streaming"),showToast(
He?"\u8A2D\u5B9A\u3092\u9069\u7528\u3057\u307E\u3057\u305F\uFF08\u30B3\u30F3\u30C6\u30AD\u30B9\u30C8\u3092\u30EA\u30BB\u30C3\u30C8\uFF09":
"\u8A2D\u5B9A\u3092\u9069\u7528\u3057\u307E\u3057\u305F","success")}catch(nt){showToast("Lyria RealT\
ime: "+nt.message,"error",!0)}finally{ee=!1,ye()}}l(en,"applyConfig");async function Cn(){if(w){ee=!0,
Y("\u4FDD\u5B58\u4E2D...","connecting"),ye();try{const te=await fetch("/api/gemini/music/save",ie({method:"\
POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({session_id:w,thread_id:currentThreadId||
null})})),pe=await te.json().catch(()=>({}));if(!te.ok)throw new Error(pe.error||"\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
Y("\u4FDD\u5B58\u3057\u307E\u3057\u305F","closed"),be(),showToast("\u30C1\u30E3\u30C3\u30C8\u306B\u4FDD\u5B58\u3057\u307E\u3057\u305F",
"success"),pe.thread_id&&(currentThreadId=String(pe.thread_id),history.pushState({},"","/c/"+pe.thread_id),
get("welcome-screen").classList.add("hidden")),await loadMessages(pe.thread_id||currentThreadId),je(
!0)}catch(te){Y("\u30A8\u30E9\u30FC: "+te.message,"error"),showToast("Lyria RealTime: "+te.message,"\
error",!0)}finally{ee=!1,ye()}}}l(Cn,"saveSession");function xe(){const te=J("lyria-prompt-rows");te&&
(te.innerHTML=""),Je("",1),X=null,F=0,["lyria-bpm","lyria-guidance","lyria-density","lyria-brightnes\
s","lyria-temperature"].forEach(Le=>{const He=J(Le);He&&(He.value=Le==="lyria-bpm"?"120":Le==="lyria\
-guidance"?"4":Le==="lyria-temperature"?"1.1":"0.5")});const pe=J("lyria-scale");pe&&(pe.value="");const Ae=J(
"lyria-mode");Ae&&(Ae.value="QUALITY"),["lyria-mute-bass","lyria-mute-drums","lyria-only-bass-drums"].
forEach(Le=>{const He=J(Le);He&&(He.checked=!1)}),Lt()}l(xe,"resetControls");function je(te){Wt(),w&&
fetch("/api/gemini/music/cancel",ie({method:"POST",headers:{"Content-Type":"application/json"},body:JSON.
stringify({session_id:w})})).catch(()=>{}),w=null,L=!1,be(),Xt()}l(je,"closeAndCleanup");async function gt(te){
if(!isLyriaRealtimeModel()){showToast("Lyria RealTime \u30E2\u30C7\u30EB\u3092\u9078\u629E\u3057\u3066\u304F\u3060\u3055\u3044",
"warning",!0);return}const pe=String(te||"").trim(),Ae=J("lyria-prompt-rows");if(pe&&Ae&&(Ae.innerHTML=
"",Je(pe,1)),w){await gn();return}!pe&&Ae&&!Ae.children.length&&Je("ambient electronic",1),await ot()}
l(gt,"sendPromptFromChat");function bn(){const te=J("lyria-play-btn");te&&te.addEventListener("click",
()=>{if(!w){ot();return}xt("PLAY")});const pe=J("lyria-pause-btn");pe&&pe.addEventListener("click",()=>xt(
"PAUSE"));const Ae=J("lyria-stop-btn");Ae&&Ae.addEventListener("click",()=>xt("STOP"));const Le=J("l\
yria-reset-btn");Le&&Le.addEventListener("click",()=>xt("RESET_CONTEXT"));const He=J("lyria-add-prom\
pt-btn");He&&He.addEventListener("click",()=>Je("",1));const nt=J("lyria-apply-prompts-btn");nt&&nt.
addEventListener("click",gn);const vt=J("lyria-apply-config-btn");vt&&vt.addEventListener("click",en);
const dt=J("lyria-save-btn");dt&&dt.addEventListener("click",Cn),Lt(),xe(),window.openLyriaStudio=gt,
window.sendLyriaRealtimePrompt=gt}l(bn,"init");function cn(){ee||je(!1)}return l(cn,"requestClose"),
{init:bn,open:gt,sendPromptFromChat:gt,requestClose:cn}})();ji.init(),window.closeLyriaStudio=()=>ji.
requestClose();const Oi=(()=>{const f="live-chat-turn-container",h=l(X=>document.getElementById(X),"\
$");function y(){const X=h("chat-container");if(!X)return null;const J=h("welcome-screen");J&&J.classList.
add("hidden");let ie=h(f);return ie||(ie=document.createElement("div"),ie.id=f,ie.className="live-ch\
at-turn max-w-3xl mx-auto w-full",X.appendChild(ie)),ie}l(y,"ensureContainer");function w(){const X=h(
"chat-container");X&&(X.scrollTop=X.scrollHeight)}l(w,"scrollChat");function S(){L()}l(S,"reset");function L(){
const X=h(f);X&&X.remove()}l(L,"clear");function P(X,J){X&&(X.querySelectorAll(".live-chat-row.is-ac\
tive").forEach(ie=>{ie!==J&&ie.classList.remove("is-active")}),J&&J.classList.add("is-active"))}l(P,
"markLatestActive");function M(X,J){const ie=document.createElement("div");return ie.dataset.liveRole=
X,J&&(ie.dataset.liveTurnId=String(J)),ie.className=X==="user"?"live-chat-row flex justify-end":"liv\
e-chat-row flex justify-start",X==="user"?ie.innerHTML='<div class="max-w-[85%] rounded-2xl px-4 py-\
2.5 bg-blue-600/85 text-white text-sm shadow"><div class="live-chat-badge"><span class="audio-live-d\
ot"></span><span>Live \u767A\u8A71</span></div><div class="live-chat-text whitespace-pre-wrap break-words"></d\
iv></div>':ie.innerHTML='<div class="max-w-[90%] rounded-2xl px-4 py-3 bg-gray-800/85 border border-\
gray-700/80 text-gray-100 text-sm shadow"><div class="live-chat-badge"><span class="audio-live-dot">\
</span><span>Live \u5FDC\u7B54</span></div><div class="live-chat-thought hidden"></div><div class="live-chat-t\
ext whitespace-pre-wrap break-words"></div></div>',ie}l(M,"buildRow");function I(X,J){const ie=String(
J);return Array.from(X.children).find(Y=>Y.dataset&&Y.dataset.liveTurnId===ie)||null}l(I,"findTurnRo\
w");function F(X,J,ie){if(!X||!ie||!String(ie).trim())return;const Y=y();if(!Y)return;let he=I(Y,X);
he||(he=M(J==="user"?"user":"assistant",X),Y.appendChild(he));const le=he.querySelector(".live-chat-\
text");le&&(le.textContent=String(ie)),P(Y,he),w()}l(F,"upsertTurn");function H(X,J){if(!X||!J||!String(
J).trim())return;const ie=y();if(!ie)return;let Y=I(ie,X);Y||(Y=M("assistant",X),ie.appendChild(Y));
const he=Y.querySelector(".live-chat-thought");he&&(he.textContent=String(J),he.classList.remove("hi\
dden")),P(ie,Y),w()}l(H,"upsertThought");function V(X,J){if(!J||!String(J).trim())return;const ie=y();
if(!ie)return;const Y=X==="user"?'[data-live-role="user"]':'[data-live-role="assistant"]';let he=ie.
querySelector(Y);he||(he=M(X==="user"?"user":"assistant",null),ie.appendChild(he));const le=he.querySelector(
".live-chat-text");le&&(le.textContent=String(J)),P(ie,he),w()}l(V,"log");function ee(X){if(!X||!String(
X).trim())return;const J=y();if(!J)return;let ie=J.querySelector('[data-live-role="assistant"]');if(ie||
(V("assistant","\u2026"),ie=J.querySelector('[data-live-role="assistant"]')),!ie)return;const Y=ie.querySelector(
".live-chat-thought");Y&&(Y.textContent=String(X),Y.classList.remove("hidden")),w()}return l(ee,"log\
Thought"),window.LiveChatTranscript={reset:S,clear:L,log:V,logThought:ee,upsertTurn:F,upsertThought:H},
{reset:S,clear:L,log:V,logThought:ee,upsertTurn:F,upsertThought:H}})();(()=>{const f=l(F=>document.getElementById(
F),"$");let h=!1,y=null;function w(){const F=f("audio-settings-popover"),H=f("audio-settings-trigger");
!F||h||(typeof closeMinimalOptions=="function"&&closeMinimalOptions(),typeof hideThinkingSlider=="fu\
nction"&&hideThinkingSlider(),y&&(clearTimeout(y),y=null),F.classList.remove("hidden"),h=!0,H&&H.setAttribute(
"aria-expanded","true"),requestAnimationFrame(()=>{requestAnimationFrame(()=>{h&&F.classList.add("is\
-open")})}))}l(w,"open");function S(){const F=f("audio-settings-popover"),H=f("audio-settings-trigge\
r");!F||!h||(h=!1,F.classList.remove("is-open"),H&&H.setAttribute("aria-expanded","false"),y&&clearTimeout(
y),y=setTimeout(()=>{h||F.classList.add("hidden"),y=null},260))}l(S,"close");function L(){h?S():w()}
l(L,"toggle");function P(){var X,J,ie;const F=typeof getAudioUiMode=="function"?getAudioUiMode():"no\
ne",H=f("sts-mode-label"),V=f("audio-settings-summary-text");if(!V)return;const ee=[];if(F==="live-h\
ybrid"||F==="voice-only"){const Y=f("model-select")?f("model-select").value:"",he=typeof OPENAI_LIVE_STS_MODELS!=
"undefined"&&OPENAI_LIVE_STS_MODELS.has(Y),le=f("sts-live-mode"),be=he&&!!(le&&le.value==="translate");
H&&(isGeminiLiveTranslateModel()||Y==="gpt-realtime-translate"||be?H.textContent="Translate":isGeminiLiveTranscribeModel()||
isXaiLiveTranscribeModel()||isTranscriptionModel()?H.textContent="STT":H.textContent="Live");const ye=f(
"sts-voice-wrap"),Re=f("sts-voice");ye&&!ye.classList.contains("hidden")&&Re&&Re.value&&ee.push(((X=
Re.options[Re.selectedIndex])==null?void 0:X.text)||Re.value);const Je=f("sts-lang-wrap"),Ze=f("sts-\
target-lang");Je&&!Je.classList.contains("hidden")&&Ze&&ee.push(`\u2192 ${((J=Ze.options[Ze.selectedIndex])==
null?void 0:J.text)||Ze.value}`);const at=f("sts-speed-wrap"),Lt=f("sts-speed");at&&!at.classList.contains(
"hidden")&&Lt&&ee.push(`${Number(Lt.value||1).toFixed(2)}x`),he&&ee.push(be?"\u540C\u6642\u901A\u8A33":
"\u540C\u6642\u767A\u8A71")}else if(F==="tts"){H&&(H.textContent="TTS");const Y=f("tts-voice");Y&&Y.
value&&ee.push(((ie=Y.options[Y.selectedIndex])==null?void 0:ie.text)||Y.value);const he=f("tts-spee\
d");he&&!he.disabled&&ee.push(`${Number(he.value||1).toFixed(2)}x`)}else if(F==="asr"){H&&(H.textContent=
"ASR");const Y=f("sarashina-asr-format");Y&&Y.value&&ee.push(Y.value)}else if(F==="lyria"){H&&(H.textContent=
"Music");const Y=f("music-instrumental");ee.push(Y&&Y.checked?"\u30A4\u30F3\u30B9\u30C8\u30A5\u30EB\u30E1\u30F3\u30BF\u30EB":
"\u30DC\u30FC\u30AB\u30EB\u3042\u308A")}else if(F==="lyria-realtime"){H&&(H.textContent="Lyria Live");
const Y=f("lyria-bpm");Y&&ee.push(`${Y.value} BPM`)}V.textContent=ee.length?ee.join(" \xB7 "):"\u8A2D\u5B9A"}
l(P,"updateSummary");function M(F){F==="none"&&S(),P()}l(M,"syncModel");function I(){const F=f("audi\
o-settings-trigger"),H=f("audio-settings-summary"),V=f("audio-settings-popover-close"),ee=f("audio-s\
ettings-popover");F&&F.addEventListener("click",X=>{X.stopPropagation(),L()}),H&&H.addEventListener(
"click",X=>{X.stopPropagation(),L()}),V&&V.addEventListener("click",()=>S()),ee&&(ee.addEventListener(
"change",X=>{X&&X.target&&X.target.id==="sts-live-mode"&&typeof updateStsOptions=="function"&&updateStsOptions(),
P()}),ee.addEventListener("input",()=>P())),document.addEventListener("click",X=>{if(!h)return;const J=f(
"audio-composer-wrap");J&&!J.contains(X.target)&&S()}),document.addEventListener("keydown",X=>{h&&X.
key==="Escape"&&S()}),window.AudioSettingsPopover={open:w,close:S,toggle:L,updateSummary:P,syncModel:M},
window.VoiceStudioOpen=!1,window.VoiceStudio={open:w,close:S,closeIfOpen:S,log:Oi.log,logThought:Oi.
logThought,isStudioMode:l(()=>isStsModel(),"isStudioMode"),syncDock:l(()=>P(),"syncDock")},P()}return l(
I,"init"),{init:I,open:w,close:S,toggle:L,updateSummary:P,syncModel:M}})().init();let hn=null;function ms(){
if(hn&&(hn.stop(),hn=null),Un){try{Un.pause()}catch{}try{Un.src=""}catch{}Un=null}}l(ms,"stopStsPlay\
back");function Ni(){if($t.isActive()){$t._cancel();return}Et&&Et.state==="recording"&&(si=!0,Et.stop())}
l(Ni,"cancelRecording");function Ri(){const f=isStsModel(),h=navigator.mediaDevices&&navigator.mediaDevices.
getSupportedConstraints?navigator.mediaDevices.getSupportedConstraints():{},y={channelCount:1};return f&&
!isTranscriptionModel()&&!isGeminiLiveTranscribeModel()&&!isXaiLiveTranscribeModel()?(h.echoCancellation!==
!1&&(y.echoCancellation=!0),h.noiseSuppression!==!1&&(y.noiseSuppression=!0),h.autoGainControl!==!1&&
(y.autoGainControl=!0),{audio:y}):f?{audio:!0}:(h.echoCancellation&&(y.echoCancellation=!1),h.noiseSuppression&&
(y.noiseSuppression=!1),h.autoGainControl&&(y.autoGainControl=!1),{audio:y})}l(Ri,"getMicCaptureCons\
traints"),get("mic-btn").onclick=async()=>{if(abortController){showToast("\u56DE\u7B54\u751F\u6210\u4E2D\u3067\u3059\u3002\u5B8C\u4E86\u307E\u3067\u304A\u5F85\u3061\u3044\u305F\u3060\u304F\u304B\u3001\u505C\u6B62\u3057\u3066\u304F\
\u3060\u3055\u3044\u3002","warning",!0);return}if(uploadProgressState.active>0){showToast("\u30D5\u30A1\u30A4\u30EB\u306E\u9001\u4FE1\u30FB\u51E6\
\u7406\u4E2D\u3067\u3059\u3002\u3057\u3070\u3089\u304F\u304A\u5F85\u3061\u304F\u3060\u3055\u3044\u3002",
"warning",!0);return}if($t.isActive()){if(!$t.capturing){await $t.enableMicCapture();return}get("mic\
-btn").classList.remove("bg-red-600","animate-pulse","is-live-active"),get("mic-btn").classList.add(
"bg-gray-700"),$t.stop();return}if(Et&&Et.state==="recording"){Et.stop(),get("mic-btn").classList.remove(
"bg-red-600","animate-pulse"),get("mic-btn").classList.add("bg-gray-700"),isStsModel()||fn("\u9332\u97F3\u3092\u51E6\u7406\u4E2D\u2026",
"processing"),isStsModel()&&setStsStatus("Processing...",!0);return}try{if(isStsModel())try{const y=new Audio;
y.src="data:audio/wav;base64,UklGRiQAAABXQVZFRm10IBAAAAABAAEARKwAAIhYAQACABAAZGF0YQAAAAA=",y.play().
catch(()=>{})}catch{}if(isRealtimeSessionModel()){await $t.start();return}isStsModel()||(Ii(),fn("\u9332\u97F3\
\u6E96\u5099\u4E2D\u2026","processing"));const f=await navigator.mediaDevices.getUserMedia(Ri());Et=
new MediaRecorder(f),Dn=[],si=!1;const h=isStsModel();Et.ondataavailable=y=>Dn.push(y.data),Et.onstop=
async()=>{if(si){Dn=[],get("file-preview").classList.add("hidden"),f.getTracks().forEach(P=>P.stop()),
Vn(),Sn(),h||(fn("\u9332\u97F3\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F","idle"),
zn=setTimeout(()=>fn("","hidden"),900)),isStsModel()&&setStsStatus("Canceled",!1),setTimeout(()=>{isStsModel()&&
setStsStatus("Tap to speak",!1)},800);return}const y=new Blob(Dn,{type:"audio/webm"}),w=new File([y],
"recording.webm",{type:"audio/webm"}),S=new FormData;S.append("file",w),get("file-preview").classList.
remove("hidden");const L=h;get("file-name").innerText=L?"Processing voice...":"Transcribing...";try{
if(L){if(!currentThreadId){const Y=await(await apiFetch(CHAT_CONFIG.urls.handleThreads,{method:"POST",
headers:{"Content-Type":"application/json"},body:JSON.stringify({is_temporary:temporaryChatEnabled})})).
json();currentThreadId=Y.id!==null&&Y.id!==void 0?String(Y.id):Y.id,setTemporaryChatUiState(!!(Y&&Y.
is_temporary)),setCurrentChatHeaderTitle(Y&&Y.title),applyTemporaryChatRuntimeMeta(Y||{}),ensureTemporaryChatHeartbeat(
!0),history.pushState({},"","/c/"+Y.id),get("welcome-screen").classList.add("hidden")}currentThreadId&&
activeSkill&&(threadSkillMap[currentThreadId]=activeSkill,pendingSkillForNewThread=null),S.append("m\
odel",get("model-select").value),S.append("thread_id",currentThreadId),get("sts-voice")&&S.append("s\
ts_voice",get("sts-voice").value||""),get("sts-reasoning-effort")&&S.append("sts_reasoning_effort",get(
"sts-reasoning-effort").value||""),get("sts-speed")&&S.append("sts_speed",get("sts-speed").value||""),
get("sts-rate-in")&&S.append("sts_rate_in",get("sts-rate-in").value||""),get("sts-rate-out")&&S.append(
"sts_rate_out",get("sts-rate-out").value||""),get("sts-thinking-level")&&S.append("sts_thinking_leve\
l",get("sts-thinking-level").value||""),get("sts-include-thoughts")&&S.append("sts_include_thoughts",
get("sts-include-thoughts").checked?"true":""),setStsStatus("Sending audio...",!0);const P=await apiFetch(
"/sts",{method:"POST",body:S});if(!P.ok){const ie=await P.json().catch(()=>({}));throw new Error(ie.
error||"Speech-to-speech failed")}const M=P.body.getReader(),I=new TextDecoder;let F="",H=null,V=null;
stsOpt("sts-auto-play")&&(V=new On,hn=V),setStsStatus(isTranscriptionModel()?"Transcribing...":"Proc\
essing audio...",!0);let ee=!0,X="",J="";for(;;){const{done:ie,value:Y}=await M.read();if(ie)break;F+=
I.decode(Y,{stream:!0});const he=F.split(`
`);F=he.pop();for(const le of he){if(!le.trim())continue;const be=JSON.parse(le);if(be.error)throw new Error(
be.error);be.audio_delta&&V&&(ee&&(setStsStatus("Playing response...",!1),ee=!1),await V.addChunk(be.
audio_delta)),be.input_delta&&(X+=be.input_delta,window.VoiceStudio&&window.VoiceStudio.log("user",X)),
be.transcript_delta&&(J+=be.transcript_delta,window.VoiceStudio&&window.VoiceStudio.log("assistant",
J)),(be.final||be.audio_url)&&(H=be)}}window.VoiceStudio&&!X.trim()&&window.VoiceStudio.log("user","\
\uFF08\u97F3\u58F0\u30E1\u30C3\u30BB\u30FC\u30B8\uFF09"),H&&(H.audio_url||H.transcription_only)&&(stsOpt(
"sts-auto-restart")&&isStsModel()?setTimeout(()=>{setStsStatus("Listening...",!0),get("mic-btn").click()},
500):setStsStatus("Tap to speak",!1),await loadMessages(currentThreadId))}else{const P=get("set-mic-\
transcribe-mode");if(!!(P&&P.value==="llm")&&!supportsAudioInputModel()){showToast("\u73FE\u5728\u306E\u30E2\u30C7\u30EB\u306FLLM\u97F3\u58F0\u6587\u5B57\u8D77\u3053\
\u3057\uFF08\u97F3\u58F0\u5165\u529B\uFF09\u306B\u5BFE\u5FDC\u3057\u3066\u3044\u307E\u305B\u3093","e\
rror",!0);return}S.append("llm_model",get("model-select")&&get("model-select").value||"");const F=await(await apiFetch(
CHAT_CONFIG.urls.transcribe,{method:"POST",body:S})).json();if(F.transcript){const H=get("prompt-inp\
ut");H.value+=(H.value?" ":"")+F.transcript,H.style.height="auto",H.style.height=H.scrollHeight+"px"}else
showToast(F.error||"Transcription failed","error",!0)}}catch(P){showToast("Audio processing error: "+
P.message,"error",!0)}finally{get("file-preview").classList.add("hidden"),f.getTracks().forEach(P=>P.
stop()),Vn(),Sn(),L||fn("","hidden"),L&&setStsStatus("Tap to speak",!1)}},Et.start(),get("mic-btn").
classList.remove("bg-gray-700"),get("mic-btn").classList.add("bg-red-600","animate-pulse"),isStsModel()||
(fn("\u9332\u97F3\u4E2D\u2026","recording"),ss(f)),as(f),isStsModel()&&setStsStatus("Recording... Ta\
p to stop",!0)}catch{Sn(),isStsModel()||fn("","hidden"),alert("Microphone access denied or not avail\
able.")}};const Nn=l((f,h)=>{if(!f)return;const y=f.querySelector("span");y?y.textContent=h:f.textContent=
h},"setLibBtnLabel");window.updateLibSelectionUi=function(){lib.selected||(lib.selected=new Set);const f=lib.
selected.size,h=get("lib-del-btn"),y=get("lib-download-btn"),w=get("lib-attach-btn"),S=get("lib-rena\
me-btn"),L=get("lib-usage-btn");if(h&&(h.disabled=f===0,Nn(h,f?`\u524A\u9664 (${f})`:"\u524A\u9664")),
y&&(y.disabled=f===0,Nn(y,f?`\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9 (${f})`:"\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9")),
w&&(w.disabled=f===0,Nn(w,f?`\u6DFB\u4ED8 (${f})`:"\u6DFB\u4ED8")),S&&(S.disabled=f!==1,Nn(S,"\u540D\u524D\u5909\u66F4")),
L&&(L.disabled=f!==1,Nn(L,"\u4F7F\u7528\u30C1\u30E3\u30C3\u30C8")),lib.modal){const P=window.matchMedia(
"(max-width: 768px)").matches;lib.modal.classList.toggle("lib-selecting",P&&f>0)}};function Bi(f){lib.
attachMode=!!f}l(Bi,"setLibAttachMode");const Fi=l((f=!1)=>{Bi(f),showModal("lib-modal"),loadLibraryFiles(),
location.pathname!=="/library"&&history.pushState({modal:"library"},"","/library")},"openLibModal");
if(window.closeLibModal=(f=!1)=>{window.__libProjectAttachCallback=null,hideModal("lib-modal"),!f&&location.
pathname==="/library"&&history.back()},get("lib-btn").onclick=()=>Fi(!1),get("lib-del-btn").onclick=
deleteSelectedFiles,get("lib-download-btn")&&(get("lib-download-btn").onclick=()=>downloadSelectedLibraryFiles()),
get("lib-attach-btn")&&(get("lib-attach-btn").onclick=()=>{if(typeof window.__libProjectAttachCallback==
"function"){const f=window.__libProjectAttachCallback;window.__libProjectAttachCallback=null,f(Array.
from(lib.selected||[]));return}attachSelectedLibraryFiles()}),get("lib-rename-btn")&&(get("lib-renam\
e-btn").onclick=()=>renameSelectedLibraryFile()),get("lib-usage-btn")&&(get("lib-usage-btn").onclick=
()=>showSelectedFileUsage()),get("upload-lib-btn")&&(get("upload-lib-btn").onclick=()=>Fi(!0)),get("\
lib-search")){let f=null;get("lib-search").oninput=()=>{lib.searchQuery=(get("lib-search").value||"").
trim(),f&&clearTimeout(f),f=setTimeout(()=>loadLibraryFiles(),250)}}if(get("lib-sort")){const f=localStorage.
getItem(LIB_SORT_KEY)||"newest";get("lib-sort").value=f,get("lib-sort").onchange=()=>{const h=get("l\
ib-sort").value||"newest";localStorage.setItem(LIB_SORT_KEY,h),loadLibraryFiles()}}get("lib-favorite\
-filter-btn")&&(lib.favoritesOnly=localStorage.getItem(LIB_FAVORITES_ONLY_KEY)==="true",get("lib-fav\
orite-filter-btn").onclick=()=>{lib.favoritesOnly=!lib.favoritesOnly,localStorage.setItem(LIB_FAVORITES_ONLY_KEY,
String(lib.favoritesOnly)),loadLibraryFiles()}),get("lib-load-more-btn")&&(get("lib-load-more-btn").
onclick=()=>loadLibraryFiles(!0));const cs=l(()=>{editingSkillUuid=null,get("skill-modal-title").textContent=
"Create New Skill",get("save-skill-btn").innerText="Create Skill",showModal("skill-modal"),get("skil\
l-name").value="",get("skill-desc").value="",get("skill-inst").value="",location.pathname!=="/skill"&&
history.pushState({modal:"skill"},"","/skill")},"openSkillModal");window.closeSkillModal=(f=!1)=>{hideModal(
"skill-modal"),!f&&location.pathname==="/skill"&&history.back()},get("add-skill-btn").onclick=()=>cs(),
get("save-skill-btn").onclick=async()=>{const f=get("skill-name").value,h=get("skill-desc").value,y=get(
"skill-inst").value;if(f&&y){const w=editingSkillUuid?"PUT":"POST",S=editingSkillUuid?`/api/skills/${editingSkillUuid}`:
CHAT_CONFIG.urls.handleSkills;await apiFetch(S,{method:w,headers:{"Content-Type":"application/json"},
body:JSON.stringify({name:f,description:h,instruction:y})}),window.closeSkillModal(),loadSkills(),editingSkillUuid&&
activeSkill&&activeSkill.uuid===editingSkillUuid&&(activeSkill.name=f,activeSkill.instruction=y,applyActiveSkill(
activeSkill))}else alert("Name and Instruction are required.")},document.addEventListener("click",function(f){
if(f.target.closest(".edit-btn")){const y=f.target.closest(".edit-btn").getAttribute("data-id");beginEditMessage(
y)}if(f.target.closest(".code-toggle")){const h=f.target.closest(".code-toggle"),y=h.closest(".code-\
wrapper");if(!y)return;const w=y.classList.toggle("collapsed");y.setAttribute("data-collapsed",w?"tr\
ue":"false"),h.setAttribute("aria-expanded",w?"false":"true"),h.innerHTML=w?'<i class="fas fa-chevro\
n-down"></i>':'<i class="fas fa-chevron-up"></i>',h.title=w?"\u5C55\u958B":"\u6298\u308A\u305F\u305F\u3080",
h.setAttribute("aria-label",w?"\u5C55\u958B":"\u6298\u308A\u305F\u305F\u3080")}if(f.target.closest("\
.download-btn")){const h=f.target.closest(".download-btn"),y=h.getAttribute("data-code"),w=(h.getAttribute(
"data-lang")||"txt").toLowerCase();if(y)try{const S=decodeURIComponent(y),L=new Blob([S],{type:"text\
/plain"}),P=URL.createObjectURL(L),M=document.createElement("a");M.href=P;let F={python:"py",javascript:"\
js",typescript:"ts",markdown:"md",html:"html",css:"css",json:"json",xml:"xml",sql:"sql",bash:"sh",sh:"\
sh",shell:"sh",zsh:"sh",c:"c",cpp:"cpp",csharp:"cs",cs:"cs",java:"java",kotlin:"kt",swift:"swift",go:"\
go",rust:"rs",ruby:"rb",php:"php",perl:"pl",lua:"lua",r:"r",matlab:"m",yaml:"yaml",yml:"yaml",toml:"\
toml",ini:"ini",plaintext:"txt",text:"txt"}[w]||w;(w.length>8||/[^a-z0-9]/.test(w))&&(F="txt");let H=`\
code.${F}`;w==="dockerfile"&&(H="Dockerfile"),w==="makefile"&&(H="Makefile"),M.download=H,document.body.
appendChild(M),M.click(),document.body.removeChild(M),URL.revokeObjectURL(P)}catch(S){console.error(
"Download failed",S)}}if(f.target.closest(".coding-target-btn")&&selectCodingTargetFromButton(f.target.
closest(".coding-target-btn")),f.target.closest(".copy-btn")){const h=f.target.closest(".copy-btn"),
y=h.getAttribute("data-code");y&&window.copyCode(h,y)}if(f.target.closest(".html-preview-btn")){const y=f.
target.closest(".html-preview-btn").getAttribute("data-code");y&&openHtmlCodePreview(y)}if(f.target.
closest(".canvas-preview-btn")){const h=f.target.closest(".canvas-preview-btn");previewCanvasCodeFromButton(
h)}}),document.querySelectorAll(".modal-overlay").forEach(f=>{f.addEventListener("click",h=>{h.target===
f&&hi(f.id)})}),currentThreadId?loadMessages(currentThreadId):schedulePromptTokenEstimate(!0)});function updateFilePreview(){
const e=get("file-preview"),t=get("file-name"),n=get("upload-total-progress"),i=get("upload-total-pr\
ogress-bar"),a=get("file-preview-thumbs"),o=get("upload-modal-status-text"),r=get("upload-modal-tota\
l-progress"),c=get("upload-modal-total-progress-bar");if(!e||!t)return;if(a){const C=document.querySelectorAll(
"#upload-list .upload-row");a.innerHTML="",C.forEach((A,O)=>{const R=A.getAttribute("data-local-url"),
U=A.getAttribute("data-filename"),E=A.querySelector("img.upload-preview")!==null;let j;if(E){let T=R;
if(!T&&U){const $=U.replace(/^\d+\//,"");T=buildAttachmentPreviewUrl($)}T&&(j=document.createElement(
"img"),j.src=T,j.className="thumb-item shadow-sm",j.dataset.viewerSrc=T,j.dataset.viewerFilename=U||
T.split("/").pop(),j.uploadRow=A,j.onclick=function($){$.preventDefault(),openImageViewer(this.dataset.
viewerSrc,".thumb-item",this)},j.onerror=function(){this.parentElement.replaceChild(d("ERR"),this)})}
j||(j=d("FILE")),j.style.animationDelay=`${O*32}ms`,a.appendChild(j)}),C.length>0?a.classList.remove(
"hidden"):a.classList.add("hidden")}function d(C){const A=document.createElement("div");return A.className=
"thumb-item bg-gray-800 flex items-center justify-center text-gray-500 text-[9px] shadow-sm font-bol\
d",A.innerText=C,A}l(d,"createFileThumb");const u=collectImageUrlsForSend(),m=uploadProgressState.total,
b=uploadProgressState.completed,g=uploadProgressState.active;m===0&&(e.classList.add("hidden"),n&&n.
classList.add("hidden"),r&&r.classList.add("hidden"),a&&a.classList.add("hidden"));const v=get("send\
-btn"),x=get("mic-btn"),k=get("mask-btn"),_=isStopMode;if(g>0?(v&&(v.disabled=!0),x&&(x.disabled=!0),
k&&(k.disabled=!0)):_||(v&&(v.disabled=!1),x&&(x.disabled=!1),k&&(k.disabled=!1)),g>0){const C=`Prep\
aring... (${b}/${m})`;e.classList.remove("hidden"),t.innerText=C,o&&(o.innerText=`(${b}/${m})`);let A=b*
100,O=0;for(let E in uploadProgressState.perFilePct)A+=uploadProgressState.perFilePct[E],O++;const R=m>
0?A/(m*100)*100:0,U=`${Math.min(100,R)}%`;n&&i&&(n.classList.remove("hidden"),i.style.width=U),r&&c&&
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
"hidden",!markerState.maskMode||e!=="auto");const g=get("marker-modal-title"),v=get("marker-modal-de\
scription"),x=get("marker-save");g&&(g.textContent=markerState.maskMode?"\u30DE\u30B9\u30AF\u4F5C\u6210":
"\u753B\u50CF\u7DE8\u96C6"),v&&(v.textContent=markerState.maskMode?"\u767D\u304F\u5857\u3063\u305F\u9818\u57DF\u304C\u524A\u9664\u5BFE\u8C61\u3067\u3059\u3002\u30D6\u30E9\u30B7\u307E\u305F\u306F\u81EA\u52D5\u5857\u308A\u3092\u4F7F\u3048\u307E\u3059\u3002\u30DE\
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
max(24,n*.12)),b=Math.min(i*.45,Math.max(24,i*.12)),g=m-r-d,v=n-m-r,x=b-c-u,k=i-b-c,_=l((C,A,O)=>Number.
isFinite(C)?A>O?(A+O)/2:Math.min(O,Math.max(A,C)):0,"clampOffset");markerView.offsetX=_(markerView.offsetX,
g,v),markerView.offsetY=_(markerView.offsetY,x,k)}l(clampMarkerViewOffset,"clampMarkerViewOffset");function applyMarkerTransform(){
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
max(1,r.w),v=Math.max(1,r.h);d&&(t.fillStyle=d,t.fillRect(m,b,g,v)),t.save(),u&&t.setLineDash([6,4]),
t.strokeStyle=c,t.lineWidth=2,t.strokeRect(m+.5,b+.5,Math.max(1,g-1),Math.max(1,v-1)),t.restore()},"\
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
o),u=normalizeAttachmentDisplayName(r)||getAttachmentNameForPath(c),m=t.get(c);if(m===void 0){const v=e.
length;t.set(c,v),e.push({path:c,source:d,name:u});return}const b=e[m];if(!b)return;const g=normalizeAttachmentSource(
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
sendNameCustomized="";const g=escapeHtml(o),v=c&&!browserFastModeEnabled?'<button class="upload-mark\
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
                        ${v}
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
b)||o));const C=b.querySelector(".upload-set-main");C&&(C.onclick=()=>setUploadRowAsMain(b));const A=b.
querySelector(".upload-send-name");A&&(A.onclick=()=>promptRowAttachmentName(b));const O=b.querySelector(
".upload-remove");O&&(O.onclick=()=>{uploadCancelTokens.add(m),browserFastLocalFiles.delete(m),waifu2xLocalFiles.
delete(m),decrementUploadTotal(m);const E=b.getAttribute("data-filename");E&&(currentImageUrls=currentImageUrls.
filter(j=>j!==E)),setRowMarkerState(b,!1),b.remove(),updateUploadMainBadges(),updateFilePreview(),i.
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
url"),A=normalizeAttachmentDisplayName(i.dataset.displayName)||e.name||_||"";openFileViewer(C,A)});const g=i.
querySelector(".upload-remove");g&&(g.onclick=()=>{uploadCancelTokens.add(n),browserFastLocalFiles.delete(
n),waifu2xLocalFiles.delete(n),decrementUploadTotal(n);const _=i.getAttribute("data-local-url");_&&URL.
revokeObjectURL(_);const C=i.getAttribute("data-filename");C&&(currentImageUrls=currentImageUrls.filter(
A=>A!==C)),setRowMarkerState(i,!1),i.remove(),updateUploadMainBadges(),updateFilePreview(),t.children.
length===0&&(t.innerHTML='<div class="text-xs text-gray-500">\u307E\u3060\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u304C\u3042\u308A\u307E\u305B\u3093\u3002</div>')});
const v=i.querySelector(".upload-marker");v&&(v.onclick=()=>openMarkerModalForRow(i));const x=i.querySelector(
".upload-denoise");x&&(x.onclick=()=>openAnimeDenoiseForRow(i));const k=i.querySelector(".upload-sen\
d-name");return k&&(k.onclick=()=>promptRowAttachmentName(i)),t.appendChild(i),updateUploadMainBadges(),
{uploadId:n,row:i,status:i.querySelector(".upload-status"),bar:i.querySelector(".upload-progress > d\
iv")}}l(addUploadRow,"addUploadRow");const CHUNK_THRESHOLD_BYTES=20*1024*1024;async function uploadFileChunked(e,t){
if(isUploadCancelled(t)||!e)return!1;let n=!1;window.ConnectionMonitor&&(window.ConnectionMonitor.operationStarted(),
n=!0);try{const i=await apiFetch("/upload/init",{method:"POST",headers:{"Content-Type":"application/\
json","X-CSRF-Token":csrfToken},body:JSON.stringify({filename:e.name,size:e.size})}),a=await i.json();
if(!i.ok){const b=a&&a.error?a.error:"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u306B\u5931\u6557\u3057\u307E\u3057\u305F";
return t&&t.status&&(t.status.textContent="\u5931\u6557"),showToast(b,"error",!0),!1}const o=a.upload_id,
r=a.chunk_size||10*1024*1024,c=Math.ceil(e.size/r);for(let b=0;b<c;b++){const g=b*r,v=Math.min(e.size,
g+r),x=e.slice(g,v);if(!await new Promise(_=>{const C=new XMLHttpRequest;C.open("POST","/upload/chun\
k",!0),C.setRequestHeader("X-CSRF-Token",csrfToken),C.upload.onprogress=O=>{if(O.lengthComputable&&t&&
t.bar){const R=g+O.loaded,U=Math.min(100,Math.floor(R/e.size*100));t.bar.style.width=`${U}%`,t.status&&
(t.status.textContent=`${U}%`),t.uploadId&&updateGlobalUploadProgress(t.uploadId,U)}window.ConnectionMonitor&&
window.ConnectionMonitor.reportActivity()},C.onload=()=>{C.status>=200&&C.status<300?_(!0):_(!1)},C.
onerror=()=>_(!1);const A=new FormData;A.append("upload_id",o),A.append("index",String(b)),A.append(
"total",String(c)),A.append("chunk",x,e.name),C.send(A)}))return t&&t.status&&(t.status.textContent=
"\u5931\u6557"),showToast("\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0),!1}t&&t.status&&(t.status.textContent="\u51E6\u7406\u4E2D...");const d=await apiFetch("/\
upload/complete",{method:"POST",headers:{"Content-Type":"application/json","X-CSRF-Token":csrfToken},
body:JSON.stringify({upload_id:o})}),u=await d.json();if(d.ok&&u&&u.filename){if(isUploadCancelled(t))
return t.row&&t.row.parentNode&&t.row.remove(),!1;if(t&&t.row){const v=t.row.getAttribute("data-loca\
l-url");v&&URL.revokeObjectURL(v),t.row.removeAttribute("data-local-url");const x=t.row.querySelector(
"img.upload-preview");if(x){const k=u.filename.replace(/^\d+\//,"");x.src=buildAttachmentPreviewUrl(
k)}}const b=normalizeAttachmentPath(u.filename);if(b&&currentImageUrls.push(b),t&&t.row&&(t.row.setAttribute(
"data-filename",b||u.filename),setRowAttachmentSource(t.row,"upload"),b)){const v=isRowAttachmentNameCustomized(
t.row),x=defaultAttachmentDisplayName(b),k=v&&normalizeAttachmentDisplayName(t.row.dataset.displayName)||
x;t.row.dataset.defaultDisplayName=x,setRowAttachmentName(t.row,k)}return b&&setAttachmentSourceForPath(
b,"upload"),t&&t.status&&(t.status.textContent="\u5B8C\u4E86"),updateFilePreview(),(Array.isArray(u.
filenames)&&u.filenames.length?u.filenames:[u.filename]).forEach(v=>addLibraryFileFromPath(v)),!0}const m=u&&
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
b),t.row.removeAttribute("data-local-url");const g=t.row.querySelector("img.upload-preview");if(g){const v=d.
filename.replace(/^\d+\//,"");g.src=buildAttachmentPreviewUrl(v)}}const u=normalizeAttachmentPath(d.
filename);if(u&&currentImageUrls.push(u),t&&t.row&&(t.row.setAttribute("data-filename",u||d.filename),
setRowAttachmentSource(t.row,"upload"),u)){const b=isRowAttachmentNameCustomized(t.row),g=defaultAttachmentDisplayName(
u),v=b&&normalizeAttachmentDisplayName(t.row.dataset.displayName)||g;t.row.dataset.defaultDisplayName=
g,setRowAttachmentName(t.row,v)}u&&setAttachmentSourceForPath(u,"upload"),t&&t.status&&(t.status.textContent=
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
const v=e.row.querySelector(".upload-denoise");v&&v.classList.toggle("hidden",!(c&&isDenoisableStaticImageUrl(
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
r=markerView.scale,c={x:0,y:0},d={x:0,y:0},u=[],m=16,b="",g=null,v=null,x=null,k=null,_=null,C=!1,A=null;
const O=l(Z=>{const ae=e.getBoundingClientRect(),ce=(Z.clientX-ae.left)*(e.width/ae.width),ve=(Z.clientY-
ae.top)*(e.height/ae.height);return{x:ce,y:ve}},"getPoint"),R=l((Z,ae)=>({x:(Z.x+ae.x)/2,y:(Z.y+ae.y)/
2}),"getMid"),U=l((Z,ae)=>Math.hypot(Z.x-ae.x,Z.y-ae.y),"getDist");let E=!1;const j=l(()=>{v||(v=document.
createElement("canvas"),x=v.getContext("2d")),k||(k=document.createElement("canvas"),_=k.getContext(
"2d")),(v.width!==e.width||v.height!==e.height)&&(v.width=e.width,v.height=e.height),(k.width!==e.width||
k.height!==e.height)&&(k.width=e.width,k.height=e.height)},"ensureDrawBuffers"),T=l(()=>{if(!t||!v||
!k)return;const Z=markerState.maskMode?1:Math.max(MARKER_OPACITY_MIN_ALPHA,Math.min(1,Number(markerState.
opacity)||.6));t.clearRect(0,0,e.width,e.height),t.drawImage(v,0,0),t.save(),t.globalAlpha=Z,t.drawImage(
k,0,0),t.restore()},"renderDrawPreview"),$=l(()=>{_&&(_.strokeStyle=b,_.fillStyle=b,_.lineWidth=m,_.
lineCap="round",_.lineJoin="round")},"applyMarkerBrush"),B=l(Z=>{if(!Z)return!1;if(u.length===0)return u.
push(Z),!0;const ae=u[u.length-1],ce=Z.x-ae.x,ve=Z.y-ae.y,me=Math.hypot(ce,ve),ue=Math.max(.35,m*.04);
if(me<ue)return!1;const oe=Math.max(1,m*.25),ge=Math.max(1,Math.ceil(me/oe));for(let _e=1;_e<=ge;_e++){
const fe=_e/ge;u.push({x:ae.x+ce*fe,y:ae.y+ve*fe})}return!0},"appendStrokePoint"),D=l(()=>{if(_&&(_.
clearRect(0,0,k.width,k.height),u.length!==0)){if($(),u.length===1){const Z=u[0];_.beginPath(),_.arc(
Z.x,Z.y,m/2,0,Math.PI*2),_.fill();return}if(_.beginPath(),_.moveTo(u[0].x,u[0].y),u.length===2)_.lineTo(
u[1].x,u[1].y);else{for(let ce=1;ce<u.length-2;ce++){const ve=u[ce],me=u[ce+1],ue=R(ve,me);_.quadraticCurveTo(
ve.x,ve.y,ue.x,ue.y)}const Z=u[u.length-2],ae=u[u.length-1];_.quadraticCurveTo(Z.x,Z.y,ae.x,ae.y)}_.
stroke()}},"renderStrokeLayer"),q=l((Z,ae)=>{if(!Z||!ae)return null;const ce=Math.min(Z.x,ae.x),ve=Math.
min(Z.y,ae.y),me=Math.abs(Z.x-ae.x),ue=Math.abs(Z.y-ae.y);return{x:ce,y:ve,w:me,h:ue}},"normalizeMos\
aicRect"),N=l(Z=>{const ae=n?Number(n.value||16):16,ce=Math.max(6,Math.floor(ae)),ve=Math.floor(ce/2);
return{x:Z.x-ve,y:Z.y-ve,w:ce,h:ce}},"buildMosaicRectFromPoint"),G=l(()=>{const Z=document.createElement(
"canvas");Z.width=e.width,Z.height=e.height;const ae=Z.getContext("2d");if(!ae)return null;markerState.
baseCanvas&&ae.drawImage(markerState.baseCanvas,0,0),ae.drawImage(e,0,0);try{return ae.getImageData(
0,0,e.width,e.height)}catch{return null}},"getMosaicSourceImageData"),K=l(Z=>{if(!t||!Z)return!1;const ae=G();
if(!ae)return!1;const ce=n?Number(n.value||16):16,ve=Math.max(4,Math.floor(ce/2)),me=Math.max(0,Math.
floor(Z.x)),ue=Math.max(0,Math.floor(Z.y)),oe=Math.min(e.width,Math.ceil(Z.x+Z.w)),ge=Math.min(e.height,
Math.ceil(Z.y+Z.h));if(oe<=me||ge<=ue)return!1;for(let _e=ue;_e<ge;_e+=ve)for(let fe=me;fe<oe;fe+=ve){
const Be=Math.min(ve,oe-fe),$e=Math.min(ve,ge-_e),Oe=Math.min(e.width-1,Math.max(0,fe+Math.floor(Be/
2))),se=(Math.min(e.height-1,Math.max(0,_e+Math.floor($e/2)))*e.width+Oe)*4,we=ae.data[se],Ne=ae.data[se+
1],Ke=ae.data[se+2];t.fillStyle=`rgb(${we},${Ne},${Ke})`,t.fillRect(fe,_e,Be,$e)}return!0},"applyMos\
aicRect"),W=l(Z=>{if(!t)return;if(i.set(Z.pointerId,{x:Z.clientX,y:Z.clientY}),i.size>=2){const ce=Array.
from(i.values()),ve=ce[0],me=ce[1];a=!0,E=!1,u=[],C=!1,A=null,g=null,markerState.mosaicPreviewRect=null,
o=U(ve,me)||1,r=markerView.scale,c={x:markerView.offsetX,y:markerView.offsetY},d=R(ve,me),renderCropOverlay(),
e.setPointerCapture&&e.setPointerCapture(Z.pointerId),Z.preventDefault();return}if(a||markerState.mode===
"crop")return;E=!0;const ae=O(Z);if(markerState.mode==="auto"&&markerState.maskMode)g=ae;else if(markerState.
mode==="mosaic")C=!0,A=ae,markerState.mosaicPreviewRect=N(ae),renderCropOverlay();else{if(j(),!x||!_)
return;x.clearRect(0,0,v.width,v.height),x.drawImage(e,0,0),_.clearRect(0,0,k.width,k.height),m=n?Number(
n.value||16):16,b=markerState.maskMode?"#ffffff":normalizeMarkerHexColor(markerState.colorHex),u=[],
B(ae),D(),markerState.hasStroke=!0,T()}e.setPointerCapture&&e.setPointerCapture(Z.pointerId),Z.preventDefault()},
"start"),Q=l(Z=>{if(i.has(Z.pointerId)&&i.set(Z.pointerId,{x:Z.clientX,y:Z.clientY}),a&&i.size>=2){const ce=Array.
from(i.values()),ve=ce[0],me=ce[1],ue=R(ve,me),oe=U(ve,me)||1,ge=r*(oe/o);markerView.scale=Math.min(
markerView.maxScale,Math.max(markerView.minScale,ge)),markerView.offsetX=c.x+(ue.x-d.x),markerView.offsetY=
c.y+(ue.y-d.y),applyMarkerTransform(),Z.preventDefault();return}if(!E||!t)return;if(markerState.mode===
"auto"&&markerState.maskMode){Z.preventDefault();return}const ae=O(Z);if(markerState.mode==="mosaic"){
if(!C||!A)return;markerState.mosaicPreviewRect=q(A,ae)||N(ae),renderCropOverlay()}else B(ae)&&(D(),T());
Z.preventDefault()},"move"),re=l(Z=>{const ae=E;if(i.delete(Z.pointerId),i.size<2&&(a=!1),i.size===0){
E=!1;const ce=ae&&Z.type!=="pointercancel"&&markerState.mode==="auto"&&markerState.maskMode&&g?fillMaskSimilarRegion(
g):!1;if(g=null,ae&&t&&markerState.mode==="draw"&&u.length>0&&(D(),T()),ae&&markerState.mode==="mosa\
ic"&&A){const ve=O(Z);let me=q(A,ve);(!me||me.w<2||me.h<2)&&(me=N(A)),K(me)&&(markerState.hasStroke=
!0,markerState.mosaicRects.push(me))}u=[],C=!1,A=null,markerState.mosaicPreviewRect=null,renderCropOverlay(),
ae&&(markerState.mode!=="auto"||ce)&&saveMarkerHistory()}e.releasePointerCapture&&e.releasePointerCapture(
Z.pointerId),Z.preventDefault()},"end");e.addEventListener("pointerdown",W),e.addEventListener("poin\
termove",Q),e.addEventListener("pointerup",re),e.addEventListener("pointercancel",re)}l(initMarkerCanvas,
"initMarkerCanvas");function fillMaskSimilarRegion(e){var E;const t=get("marker-canvas"),n=markerState.
baseImageData;if(!t||!n)return showToast("\u753B\u50CF\u306E\u8272\u3092\u8AAD\u307F\u53D6\u308C\u307E\u305B\u3093\u3067\u3057\u305F",
"error",!0),!1;const i=n.width,a=n.height,o=Math.floor(e.x),r=Math.floor(e.y);if(o<0||r<0||o>=i||r>=
a)return!1;const c=n.data,d=r*i+o,u=d*4;if(c[u+3]<16)return!1;const m=c[u],b=c[u+1],g=c[u+2],v=Number(
((E=get("marker-auto-tolerance"))==null?void 0:E.value)||32),x=new Uint8Array(i*a),k=[d],_=[],C=25e4,
A=l(j=>{const T=j*4;return c[T+3]>=16&&Math.max(Math.abs(c[T]-m),Math.abs(c[T+1]-b),Math.abs(c[T+2]-
g))<=v},"matches");for(x[d]=1;k.length;){const j=k.pop();if(x[j]===2||!A(j))continue;const T=Math.floor(
j/i);let $=j%i,B=$;for(;$>0&&x[T*i+$-1]!==2&&A(T*i+$-1);)$--;for(;B+1<i&&x[T*i+B+1]!==2&&A(T*i+B+1);)
B++;for(let D=$;D<=B;D++)x[T*i+D]=2;if(_.push(T,$,B+1),_.length/3>C)return showToast("\u7BC4\u56F2\u304C\u8907\u96D1\u3067\u3059\u3002\u8A31\u5BB9\u5DEE\u3092\u4E0B\u3052\
\u3066\u304F\u3060\u3055\u3044","error",!0),!1;for(const D of[T-1,T+1]){if(D<0||D>=a)continue;let q=$;
for(;q<=B;){const N=D*i+q;if(x[N]===0&&A(N))for(x[N]=1,k.push(N);q+1<=B&&x[D*i+q+1]===0&&A(D*i+q+1);)
q++,x[D*i+q]=1;q++}}}if(!_.length)return!1;const O=t.getContext("2d");if(!O)return!1;const R=O.getImageData(
0,0,i,a),U=R.data;for(let j=0;j<_.length;j+=3){const T=_[j]*i+_[j+1],$=_[j]*i+_[j+2];for(let B=T;B<$;B++){
const D=B*4;U[D]=U[D+1]=U[D+2]=U[D+3]=255}}return O.putImageData(R,0,0),markerState.hasStroke=!0,!0}
l(fillMaskSimilarRegion,"fillMaskSimilarRegion");function initCropCanvas(){const e=get("marker-crop-\
canvas");if(!e)return;const t=e.getContext("2d"),n=new Map;let i=!1,a=null,o=null,r=null,c=!1,d=0,u=markerView.
scale,m={x:0,y:0},b={x:0,y:0};const g=8,v=14,x=l((j,T,$)=>Math.min($,Math.max(T,j)),"clamp"),k=l(j=>{
const T=e.getBoundingClientRect(),$=(j.clientX-T.left)*(e.width/T.width),B=(j.clientY-T.top)*(e.height/
T.height);return{x:$,y:B}},"getPoint"),_=l((j,T)=>({x:(j.x+T.x)/2,y:(j.y+T.y)/2}),"getMid"),C=l((j,T)=>Math.
hypot(j.x-T.x,j.y-T.y),"getDist"),A=l(()=>(markerState.cropRect||resetCropRectToFull(),markerState.cropRect),
"ensureCropRect"),O=l((j,T)=>{if(!T)return"move";const $=T.x,B=T.y,D=T.x+T.w,q=T.y+T.h,N=Math.abs(j.
x-$)<=v,G=Math.abs(j.x-D)<=v,K=Math.abs(j.y-B)<=v,W=Math.abs(j.y-q)<=v;if(N&&K)return"nw";if(G&&K)return"\
ne";if(N&&W)return"sw";if(G&&W)return"se";if(K)return"n";if(W)return"s";if(N)return"w";if(G)return"e";
if(j.x>$+v&&j.x<D-v&&j.y>B+v&&j.y<q-v)return"move";const re=j.x<$?"left":j.x>D?"right":null,Z=j.y<B?
"top":j.y>q?"bottom":null;if(re&&Z){if(re==="left"&&Z==="top")return"nw";if(re==="right"&&Z==="top")
return"ne";if(re==="left"&&Z==="bottom")return"sw";if(re==="right"&&Z==="bottom")return"se"}return re?
re==="left"?"w":"e":Z?Z==="top"?"n":"s":"move"},"hitTest"),R=l(j=>{if(markerState.mode!=="crop")return;
if(n.set(j.pointerId,{x:j.clientX,y:j.clientY}),n.size>=2){const B=Array.from(n.values()),D=B[0],q=B[1];
c=!0,i=!1,d=C(D,q)||1,u=markerView.scale,m={x:markerView.offsetX,y:markerView.offsetY},b=_(D,q),e.setPointerCapture&&
e.setPointerCapture(j.pointerId),j.preventDefault();return}if(c)return;i=!0;const T=k(j),$=A();o=O(T,
$),a=T,r=$?{x:$.x,y:$.y,w:$.w,h:$.h}:null,renderCropOverlay(),e.setPointerCapture&&e.setPointerCapture(
j.pointerId),j.preventDefault()},"start"),U=l(j=>{if(markerState.mode!=="crop")return;if(n.has(j.pointerId)&&
n.set(j.pointerId,{x:j.clientX,y:j.clientY}),c&&n.size>=2){const re=Array.from(n.values()),Z=re[0],ae=re[1],
ce=_(Z,ae),ve=C(Z,ae)||1,me=u*(ve/d);markerView.scale=Math.min(markerView.maxScale,Math.max(markerView.
minScale,me)),markerView.offsetX=m.x+(ce.x-b.x),markerView.offsetY=m.y+(ce.y-b.y),applyMarkerTransform(),
renderCropOverlay(),j.preventDefault();return}if(!i||!a||!r)return;const T=k(j),$=e.width,B=e.height,
D={x:r.x,y:r.y,w:r.w,h:r.h},q=r.x+r.w,N=r.y+r.h,G=l(()=>{const re=x(T.x,0,q-g);D.x=re,D.w=q-re},"app\
lyW"),K=l(()=>{D.w=x(T.x-r.x,g,$-r.x)},"applyE"),W=l(()=>{const re=x(T.y,0,N-g);D.y=re,D.h=N-re},"ap\
plyN"),Q=l(()=>{D.h=x(T.y-r.y,g,B-r.y)},"applyS");switch(o){case"move":{const re=T.x-a.x,Z=T.y-a.y;D.
x=x(r.x+re,0,$-r.w),D.y=x(r.y+Z,0,B-r.h);break}case"w":G();break;case"e":K();break;case"n":W();break;case"\
s":Q();break;case"nw":W(),G();break;case"ne":W(),K();break;case"sw":Q(),G();break;case"se":Q(),K();break;default:
break}D.x=x(D.x,0,$-D.w),D.y=x(D.y,0,B-D.h),markerState.cropRect=D,renderCropOverlay(),j.preventDefault()},
"move"),E=l(j=>{n.delete(j.pointerId),n.size<2&&(c=!1),n.size===0&&(renderCropOverlay(),i=!1,a=null,
o=null,r=null),e.releasePointerCapture&&e.releasePointerCapture(j.pointerId),j.preventDefault()},"en\
d");e.addEventListener("pointerdown",R),e.addEventListener("pointermove",U),e.addEventListener("poin\
terup",E),e.addEventListener("pointercancel",E),e.addEventListener("pointerleave",E)}l(initCropCanvas,
"initCropCanvas");async function saveMarkerToRow(){const e=markerState.row,t=get("marker-image"),n=get(
"marker-canvas");if(!e||!t||!n)return;const i=get("marker-attach-original");i&&(e.dataset.attachOriginal=
i.checked?"1":"");let a=document.createElement("canvas");const o=markerState.naturalWidth||t.naturalWidth||
n.width,r=markerState.naturalHeight||t.naturalHeight||n.height;if(markerState.maskMode){if(!markerState.
hasStroke){showToast("\u524A\u9664\u3059\u308B\u7BC4\u56F2\u3092\u767D\u304F\u5857\u3063\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}const _=document.createElement("canvas");_.width=o,_.height=r;const C=_.getContext(
"2d");if(!C)return;C.fillStyle="#000000",C.fillRect(0,0,o,r),C.drawImage(n,0,0,o,r);const A=await new Promise(
U=>_.toBlob(U,"image/png"));if(!A){showToast("\u30DE\u30B9\u30AF\u753B\u50CF\u306E\u751F\u6210\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0);return}const O=(markerState.filename||"image").replace(/\.[^/.]+$/,"");await uploadMaskFile(
new File([A],`${O}_mask.png`,{type:"image/png"}))&&(window.closeMarkerModal(),markerState.row=null,markerState.
maskMode=!1);return}a.width=o,a.height=r;const c=a.getContext("2d");if(!c)return;if(c.drawImage(t,0,
0,o,r),c.drawImage(n,0,0,o,r),markerState.cropRect){const _=o/n.width,C=r/n.height,A=Math.max(0,Math.
floor(markerState.cropRect.x*_)),O=Math.max(0,Math.floor(markerState.cropRect.y*C)),R=Math.min(o,Math.
max(1,Math.floor(markerState.cropRect.w*_))),U=Math.min(r,Math.max(1,Math.floor(markerState.cropRect.
h*C))),E=document.createElement("canvas");E.width=R,E.height=U;const j=E.getContext("2d");j&&(j.drawImage(
a,A,O,R,U,0,0,R,U),a=E)}const d=await new Promise(_=>a.toBlob(_,"image/png",.92));if(!d){showToast("\
\u7DE8\u96C6\u753B\u50CF\u306E\u751F\u6210\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",!0);return}
const m=(markerState.filename||"marked.png").replace(/\.[^/.]+$/,""),b=new File([d],`${m}_marked.png`,
{type:"image/png"}),g={row:e,uploadId:e.dataset.uploadId,status:e.querySelector(".upload-status"),bar:e.
querySelector(".upload-progress > div")};g.status&&(g.status.textContent="\u7DE8\u96C6\u53CD\u6620\u4E2D..."),
updateUploadRowFile(g,b);const v=e.getAttribute("data-filename"),x=getRowAttachmentSource(e);v&&!e.dataset.
originalFilename&&(e.dataset.originalFilename=v,e.dataset.originalSource=x,setAttachmentSourceForPath(
v,x)),await uploadFileWithProgress(b,g)?(v&&(currentImageUrls=currentImageUrls.filter(_=>_!==v)),setRowAttachmentSource(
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
const v=isFinite(i.duration)?Math.max(1,Math.ceil(i.duration*1e3)):0;v>0&&(u=setTimeout(()=>{const x=(e.
name||"video").replace(/\.[^/.]+$/,""),k=encodeWav(d,o.sampleRate),_=new File([k],`${x}.audio.wav`,{
type:"audio/wav"});m(),n(_)},v+250)),await i.play(),i.onended=()=>{const x=(e.name||"video").replace(
/\.[^/.]+$/,""),k=encodeWav(d,o.sampleRate),_=new File([k],`${x}.audio.wav`,{type:"audio/wav"});m(),
n(_)}}catch{b()}},i.onerror=()=>b()}))}l(extractAudioFromVideo,"extractAudioFromVideo");async function handleFiles(e,t={}){
if(!e||!e.length)return;const n=Array.from(e).filter(Boolean);if(!n.length)return;const i=n,a=uploadGeneration;
t.openModal!==!1?openUploadModal():syncUploadRowsFromCurrent(),uploadProgressState.total+=i.length,uploadProgressState.
active+=i.length,updateFilePreview();const o=!!(get("upload-audio-only")&&get("upload-audio-only").checked),
r=getModelMediaSupport(get("model-select").value),c=l(async g=>{let v=null;if(a!==uploadGeneration)return!1;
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
active--,!1}const x=addUploadRow(g);x.generation=a,updateFilePreview(),v=x.uploadId,uploadProgressState.
perFilePct[v]=0;let k=g;if(o&&isVideoFile(g)){const C=await extractAudioFromVideo(g,x);C?(k=C,updateUploadRowFile(
x,C),x&&x.status&&(x.status.textContent="\u97F3\u58F0\u306E\u307F")):(x&&x.status&&(x.status.textContent=
"\u62BD\u51FA\u5931\u6557: \u52D5\u753B\u9001\u4FE1"),showToast("\u97F3\u58F0\u62BD\u51FA\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002\u52D5\u753B\u306E\u307E\u307E\u9001\u4FE1\u3057\u307E\u3059\u3002",
"error",!0))}if(!t.skipCompression&&!isLocalUpscalerModel()&&g.type.startsWith("image/"))try{k=await applyImageCompression(
g,readComposerCompression()),k!==g&&updateUploadRowFile(x,k)}catch{}if(isUploadCancelled(x))return!1;
if(isLocalUpscalerModel()){const C=isRealEsrganModel()?"Real-ESRGAN":"Waifu2x";return waifu2xLocalFiles.
size>=4?(x&&x.status&&(x.status.textContent="\u4E0A\u9650\u8D85\u904E"),x&&x.row&&x.row.remove(),showToast(
`${C} \u306F\u4E00\u5EA6\u306B4\u679A\u307E\u3067\u6DFB\u4ED8\u3067\u304D\u307E\u3059`,"error",!0),!1):
(waifu2xLocalFiles.set(x.uploadId,{file:k,rowObj:x}),x.status&&(x.status.textContent="\u7AEF\u672B\u5185\u30ED\u30FC\u30AB\u30EB\u6E96\u5099\u5B8C\u4E86"),
x.bar&&(x.bar.style.width="100%"),x.row&&(x.row.dataset.waifu2xLocal="1"),!0)}if(browserFastModeEnabled){
const C=Array.from(browserFastLocalFiles.values()).reduce((A,O)=>A+Number(O.file&&O.file.size||0),0);
return browserFastLocalFiles.size>=BROWSER_FAST_MAX_IMAGES||C+k.size>BROWSER_FAST_MAX_BYTES?(x&&x.status&&
(x.status.textContent="\u4E0A\u9650\u8D85\u904E"),x&&x.row&&x.row.remove(),showToast("\u9AD8\u901F\u30E2\u30FC\u30C9\u306E\u753B\u50CF\u306F4\u679A\u30FB\u5408\u8A08\
12MB\u307E\u3067\u3067\u3059","error",!0),!1):(browserFastLocalFiles.set(x.uploadId,{file:k,rowObj:x}),
x.status&&(x.status.textContent="\u30ED\u30FC\u30AB\u30EB\u4FDD\u6301\uFF08\u672A\u4FDD\u5B58\uFF09"),
x.bar&&(x.bar.style.width="100%"),x.row&&(x.row.dataset.browserFastLocal="1"),!0)}const _=await uploadFileWithProgress(
k,x,t);if(!_&&t.cameraCapture&&!isUploadCancelled(x)){const C=document.createElement("button");C.className=
"text-xs border border-gray-700 rounded px-2 py-1",C.textContent="\u518D\u8A66\u884C",C.onclick=()=>{
if(isUploadCancelled(x))return;C.disabled=!0;const A=x.row.getAttribute("data-local-url");A&&URL.revokeObjectURL(
A),x.row.remove(),handleFiles([k],{...t,openModal:!0,skipCompression:!0})},x.row.appendChild(C)}return _}finally{
a===uploadGeneration&&(v&&uploadProgressState.perFilePct.hasOwnProperty(v)&&(delete uploadProgressState.
perFilePct[v],uploadProgressState.completed++,uploadProgressState.active--),uploadProgressState.active<=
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
"`"&&g[2].includes("`"))){a=g[1],i.push(b);continue}const v=b.match(/^ {0,3}\[\^([^\s\]]+)\]:[ \t]*(.*)$/);
if(v){const x=v[1],k=[v[2]];for(;m+1<t.length;){const _=t[m+1];if(/^(?: {2,}|\t)\S/.test(_))k.push(_.
replace(/^(?: {2,4}|\t)/,"")),m++;else if(_.trim()===""&&m+2<t.length&&/^(?: {2,}|\t)\S/.test(t[m+2]))
k.push(""),m++;else break}n.has(x)||n.set(x,k.join(`
`).trim());continue}i.push(b)}if(n.size===0)return{text:e,footnotes:[]};const o=new Map,r=l(m=>n.has(
m)?(o.has(m)||o.set(m,o.size+1),o.get(m)):null,"assignNumber"),c=[];let d=null;for(const m of i){if(d){
c.push(m);const x=m.trimStart();x.startsWith(d)&&x.trimEnd().split("").every(k=>k===d[0])&&(d=null);
continue}const b=m.match(/^\s*(`{3,}|~{3,})(.*)$/);if(b&&!(b[1][0]==="`"&&b[2].includes("`"))){d=b[1],
c.push(m);continue}let g="",v=0;for(;v<m.length;){if(m[v]==="\\"&&v+1<m.length){g+=m.slice(v,v+2),v+=
2;continue}if(m[v]==="`"){let x=0;for(;v+x<m.length&&m[v+x]==="`";)x++;const k="`".repeat(x),_=m.indexOf(
k,v+x);if(_>=0){g+=m.slice(v,_+x),v=_+x;continue}g+=k,v+=x;continue}if(m[v]==="["&&m[v+1]==="^"){const x=m.
slice(v).match(/^\[\^([^\s\]]+)\]/);if(x&&n.has(x[1])&&m[v+x[0].length]!==":"){const k=r(x[1]);g+=`<\
sup class="footnote-ref">[${k}]</sup>`,v+=x[0].length;continue}}g+=m[v],v++}c.push(g)}for(const m of n.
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
