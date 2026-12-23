function getModelCapabilitySearchTerms(e){const t=String(e.id||"").toLowerCase(),n=[],i=t.includes("\
deepseek"),a=t.includes("tts"),o=t.startsWith("mistral-ocr"),r=a||o||t.startsWith("ideogram-")||t.includes(
"transcribe")||t.includes("realtime")||t.includes("voice-agent")||t.includes("native-audio")||t.includes(
"live")||t.includes("image")||t.includes("video")||t.includes("gemini")&&t.includes("nano")||t.startsWith(
"veo-")||t.includes("omni-flash")||t.startsWith("lyria-")||t.includes("embedding"),c=!r&&(t.includes(
"gpt")||t.includes("gemini")||t.includes("grok")||i||t.startsWith("glm-")||t.startsWith("deep-resear\
ch-")||t.startsWith("antigravity-")),d=l((...f)=>f.forEach(g=>n.push(g,g.replace(/-/g," "))),"add");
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
"reasoning effort","low","high");const f=t==="gpt-5.6"||t.startsWith("gpt-5.6-"),g=t.startsWith("gpt\
-6"),b=t.includes("grok-4.6"),w=t.includes("grok-4.3")||t.includes("grok-4.5")||b||t.includes("grok-\
4.20-0309-reasoning")||t.includes("grok-build")||t.includes("multi-agent")||t.includes("gpt-5")||g||
t.includes("o1")||t.includes("o3"),x=t.includes("grok-4.3")||t.includes("grok-build")||t.includes("g\
pt-5")||t==="gpt-6-sol"||t==="gpt-6-luna"||t==="gpt-6.1-terra"||i;w&&d("medium"),x&&d("none"),(f||g||
i)&&d("max"),(b||t.includes("multi-agent")||f||g)&&d("xhigh")}return t.includes("claude")&&d("thinki\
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
(d,u)=>Number(isLlmModelForDisplay(u.model))-Number(isLlmModelForDisplay(d.model))).map(({model:d,category:u,
provider:f})=>{const g=document.createElement("button"),b=String(d.apiId||d.id||"").trim(),w=d.agenticView?
'<span class="inline-flex items-center gap-1 rounded-full border border-teal-500/40 bg-teal-900/20 p\
x-2 py-0.5 text-[9px] font-semibold text-teal-200 whitespace-nowrap" title="Agentic View\u5BFE\u5FDC\uFF1A\u753B\u50CF\u3092\u30AF\u30ED\u30C3\u30D7\u3057\u3066\
\u518D\u89B3\u5BDF\u3057\u306A\u304C\u3089\u63A8\u8AD6\u3092\u7D99\u7D9A\u3067\u304D\u307E\u3059"><i class="fas fa-eye" aria-hidden="true"></i>Agentic View</span>':
"",x=b?`<div class="text-[10px] text-cyan-300/90 mt-1.5 font-mono break-all"><span class="font-sans \
text-gray-500 mr-1">API model:</span>${escapeHtml(b)}</div>`:"",k=d.price?`<div class="text-[10px] t\
ext-amber-400/90 mt-1.5 font-mono flex items-start gap-1"><i class="fas fa-tag text-[9px] mt-0.5 opa\
city-70 shrink-0"></i><span>${d.price}</span></div>`:"";return g.type="button",g.className="model-ca\
rd",g.dataset.selected="0",g.onclick=()=>selectModelByUser(d.id,d.name),g.innerHTML=`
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
                        `,r.appendChild(g),{model:d,button:g,searchText:`${d.name} ${d.id} ${b} ${d.
agenticView?"agentic view":""} ${u} ${getModelTags(d,{category:u}).join(" ")} ${getModelCapabilitySearchTerms(
d).join(" ")}`.toLowerCase(),provider:f,tags:new Set(getModelTags(d,{category:u}))}});modelListGroups.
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
\u53EF\uFF09`),modelListGroups.forEach(d=>{let u=0;d.entries.forEach(f=>{const g=settingsModelPickerAllows(
f.model.id)&&f.searchText.includes(i)&&(!a||f.provider===a)&&(activeModelTag==="all"||f.tags.has(activeModelTag));
f.button.classList.toggle("hidden",!g),updateModelButtonSelection(f,r),g&&(u+=1)}),d.element.classList.
toggle("hidden",u===0),c+=u}),modelListEmpty.classList.toggle("hidden",c!==0),c===0&&(modelListEmpty.
textContent=a?`No ${o} models found.`:"No models found."),t.animate&&!modelListAnimated&&(modelListAnimated=
!0,n.classList.add("model-list-animate"))}l(renderModelList,"renderModelList");function scheduleModelListRender(e){
modelListRenderFrame&&cancelAnimationFrame(modelListRenderFrame),modelListRenderFrame=requestAnimationFrame(
()=>{modelListRenderFrame=0,renderModelList(e)})}l(scheduleModelListRender,"scheduleModelListRender");
function animateModelCategoryChange(){const e=get("model-list-container");e&&(e.classList.remove("mo\
del-category-enter"),e.offsetWidth,e.classList.add("model-category-enter"))}l(animateModelCategoryChange,
"animateModelCategoryChange");let modelListScrollFrame=0;function scrollSelectedModelIntoView(){const e=get(
"model-list-container"),t=modelPickerSelectedId(),n=modelListGroups.flatMap(b=>b.entries).find(b=>b.
model.id===t);if(!e||!n||n.button.classList.contains("hidden"))return;const i=e.getBoundingClientRect(),
a=n.button.getBoundingClientRect(),o=12;let r=e.scrollTop;if(a.top<i.top+o?r+=a.top-i.top-o:a.bottom>
i.bottom-o&&(r+=a.bottom-i.bottom+o),r=Math.max(0,Math.min(r,e.scrollHeight-e.clientHeight)),Math.abs(
r-e.scrollTop)<1)return;if(modelListScrollFrame&&cancelAnimationFrame(modelListScrollFrame),window.matchMedia(
"(prefers-reduced-motion: reduce)").matches){e.scrollTop=r;return}const c=e.scrollTop,d=r-c,u=performance.
now(),f=160,g=l(b=>{const w=Math.min(1,(b-u)/f),x=1-Math.pow(1-w,3);e.scrollTop=c+d*x,w<1?modelListScrollFrame=
requestAnimationFrame(g):modelListScrollFrame=0},"step");modelListScrollFrame=requestAnimationFrame(
g)}l(scrollSelectedModelIntoView,"scrollSelectedModelIntoView");function openModelModal(){!settingsModelPickerTarget&&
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
if(e.checked){const m=get("enable-batch-mode");m&&m.checked&&(m.checked=!1),requestBrowserFastModeEnable()}else
setBrowserFastModeEnabled(!1)});const t=get("enable-gemini-free-tier");t&&t.addEventListener("change",
()=>{if(browserFastApiKey="",browserFastApiKeyModel="",browserFastBootstrap=null,t.checked){const m=get(
"enable-gemini-flex");m&&m.checked&&(m.checked=!1)}typeof updateGeminiFlexUi=="function"&&updateGeminiFlexUi(
get("model-select")?get("model-select").value:""),typeof schedulePromptTokenEstimate=="function"&&schedulePromptTokenEstimate(
!0)});const n=get("enable-gemini-flex");n&&n.addEventListener("change",()=>{const m=get("gemini-flex\
-container");if(m&&(m.classList.toggle("ring-1",n.checked),m.classList.toggle("ring-lime-300",n.checked)),
n.checked){const h=get("enable-gemini-free-tier");h&&h.checked&&(h.checked=!1,showToast("Flex\u306F\u6709\u6599\u67A0\u306E\u307F\u306E\
\u305F\u3081\u3001\u7121\u6599\u67A0\u3092\u89E3\u9664\u3057\u307E\u3057\u305F","info",!1));const y=get(
"enable-batch-mode");y&&y.checked&&(y.checked=!1),typeof updateBatchUi=="function"&&updateBatchUi(get(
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
!0);const h=get("browser-fast-mode-ignore-warning");if(h&&h.checked)try{localStorage.setItem(BROWSER_FAST_IGNORE_WARNING_STORAGE,
"1")}catch{}hideModal("browser-fast-mode-modal"),setBrowserFastModeEnabled(!0,{clearKey:!1}),showToast(
"\u9AD8\u901F\u30E2\u30FC\u30C9\u3092\u6709\u52B9\u306B\u3057\u307E\u3057\u305F\u3002\u751F\u6210\u4E2D\u306F\u518D\u8AAD\u307F\u8FBC\u307F\u3057\u306A\u3044\u3067\u304F\u3060\u3055\u3044\u3002",
"warning",!0)}catch(h){showToast(h.message||"\u4FDD\u5B58\u6E08\u307FGemini API\u30AD\u30FC\u3092\u53D6\u5F97\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F",
"error",!0)}finally{o.disabled=!1,o.innerHTML=m}});const r=get("browser-fast-mode-cancel-btn");r&&(r.
onclick=()=>{hideModal("browser-fast-mode-modal"),setBrowserFastModeEnabled(!1)});const c=document.getElementById(
"alpha-bar");setTimeout(()=>{if(c){const m=document.getElementById("version-display");if(m){const h=c.
getBoundingClientRect(),y=m.getBoundingClientRect(),v=y.left+y.width/2-(h.left+h.width/2),_=y.top+y.
height/2-(h.top+h.height/2);c.style.transform=`translate(${v}px, ${_}px) scale(0.1)`,c.style.opacity=
"0",setTimeout(()=>{m.classList.add("pulse-target"),setTimeout(()=>m.classList.remove("pulse-target"),
2e3),c.remove()},800)}else c.style.opacity="0",setTimeout(()=>c.remove(),1e3)}},3e3);function d(){const m=get(
"gpt-image-options");if(!m)return;isGptImageModel()?m.classList.remove("hidden"):m.classList.add("hi\
dden");const y=(get("model-select").value||"").toLowerCase().includes("gpt-image-2.6"),v=get("gpt-im\
age-format");get("gpt-image-complexity-wrap")&&get("gpt-image-complexity-wrap").classList.toggle("hi\
dden",!y),v&&(Array.from(v.options).forEach(A=>{A.hasAttribute("data-gpt-image-26")&&(A.hidden=!y)}),
!y&&v.value==="gif"&&(v.value="jpeg"));const _=y&&v&&v.value==="gif",L=get("gpt-image-compression-wr\
ap");v&&L&&(v.value==="png"||v.value==="gif"?L.classList.add("hidden"):L.classList.remove("hidden")),
get("gpt-image-gif-wrap")&&get("gpt-image-gif-wrap").classList.toggle("hidden",!_)}l(d,"updateGptIma\
geUi");function u(){var $;const m=get("gemini-image-options");if(!m)return;m.classList.toggle("hidde\
n",!isGeminiImageModel());const h=((($=get("model-select"))==null?void 0:$.value)||"").toLowerCase(),
y=h.includes("gemini-3.1-flash-lite-image"),v=h==="gemini-nano-banana-3",_=v||h==="gemini-nano-banan\
a-2.1"||h.includes("gemini-3.1-flash-image")&&!y,L=l(B=>{var ot,St,Ht,Rt,qt,Ee;const F=l(we=>get(`${B}\
gemini-image-${we}`),"g"),V=v&&F("task")?F("task").value:"auto",te=v&&V==="upscale",X=v&&V==="svg_la\
yering",K=v&&["segmentation","layer_decomposition","instance_segmentation","depth_map","normal_map"].
includes(V),ie=K&&V==="segmentation",Z=K&&V==="layer_decomposition",fe=K&&!ie&&!Z,le=v&&!te&&!X&&F("\
background")?F("background").value:"auto",ge=v&&!te&&!X&&F("size")&&F("size").value==="custom";(ot=F(
"task-wrap"))==null||ot.classList.toggle("hidden",!v),(St=F("aspect-wrap"))==null||St.classList.toggle(
"hidden",te||ge),(Ht=F("custom-wrap"))==null||Ht.classList.toggle("hidden",!ge),(Rt=F("background-wr\
ap"))==null||Rt.classList.toggle("hidden",!v||te||X||K),(qt=F("format-wrap"))==null||qt.classList.toggle(
"hidden",!v||X||K),(Ee=F("person-wrap"))==null||Ee.classList.toggle("hidden",!v||te||X);const be=F("\
size");be&&(Array.from(be.options).forEach(we=>{we.disabled=y?we.value!=="1K":te?we.value==="1K"||we.
value==="custom":!v&&(we.value==="8K"||we.value==="custom"),we.hasAttribute("data-nb3-only")&&(we.hidden=
!v)}),y&&be.value!=="1K"?be.value="1K":te&&(be.value==="1K"||be.value==="custom")?be.value="2K":!v&&
(be.value==="8K"||be.value==="custom")&&(be.value="4K"));const Pe=F("format");if(Pe){const we=v&&le===
"transparent";Array.from(Pe.options).forEach(We=>{We.value==="image/jpeg"&&(We.disabled=we)}),we&&Pe.
value==="image/jpeg"&&(Pe.value="image/png")}const Je=F("search-wrap");Je&&Je.classList.toggle("hidd\
en",!_||te||X||K);const et=F("image-search");return et&&(et.disabled=!_||te||X||K,et.disabled&&(et.checked=
!1)),{up:te,svg:X,custom:ge,preset:K,segment:ie,layer:Z,perception:fe}},"syncPair"),A=L("");L("modal\
-");const M=get("gemini-image-note");if(M&&(M.textContent=A.up?"\u203B Direct Upsampling: 1\u301C14\u679A\u306E\u753B\u50CF\u306E\u307F\u5165\u529B\uFF08\u6307\u793A\
\u6587\u4E0D\u8981 / 8K\u306F2K\u4EE5\u4E0A\u306E\u5165\u529B\u304C\u5FC5\u8981 / \u30A2\u30B9\u30DA\u30AF\u30C8\u6BD4\u7DAD\u6301\uFF09":
A.svg?"\u203B Layered SVG: \u7DE8\u96C6\u53EF\u80FD\u306ASVG\u3068PNG\u30D7\u30EC\u30D3\u30E5\u30FC\u3092\u540C\u6642\u751F\u6210\uFF08\u5358\u4E00\u30BF\u30FC\u30F3\u30FB\u691C\u7D22\u7121\u52B9\uFF09":
A.segment?"\u203B Object cutout: \u900F\u904EPNG\u3067\u5207\u308A\u629C\u304D\uFF08\u5BFE\u8C61\u306F\u30D7\u30ED\u30F3\u30D7\u30C8\u3067\u6307\u5B9A / \u81EA\u52D5\u3067PNG\u30FB\u900F\u904E\uFF09":
A.layer?"\u203B Layer decomposition: 3\u301C6\u679A\u306E\u900F\u904EPNG\u30EC\u30A4\u30E4\u30FC\uFF08\u80CC\u666F\u3092\u81EA\u52D5\u751F\u6210 / \u81EA\u52D5\u3067PNG\uFF09":
A.perception?"\u203B Dense Visual Perception: PNG\u30DE\u30C3\u30D7\u3092\u751F\u6210\uFF08\u5BFE\u8C61\u306F\u30D7\u30ED\u30F3\u30D7\u30C8\u3067\u6307\u5B9A / \u81EA\u52D5\u3067PNG\uFF09":
A.custom?"\u203B Custom WxH: 16\u301C2048px / 0.26\u301C4.2MP / \u30A2\u30B9\u30DA\u30AF\u30C8\u6BD41:8\u301C8:1\uFF08Aspect\u3068\u306F\u4F75\u7528\u4E0D\u53EF\uFF09":
v?"\u203B Nano Banana 3: 1K\u301C8K\u30FB\u30AB\u30B9\u30BF\u30E0WxH\u30FB\u900F\u904EPNG\u30FB\u30EC\u30A4\u30E4\u30FC\u5206\u89E3\u30FB\u30DE\u30B9\u30AF\u7DE8\u96C6\u30FB\u52D5\u753B\u5165\u529B\u30FBImage\u691C\u7D22\u5BFE\u5FDC":
_?"\u203B Nano Banana: Image\u691C\u7D22\u30B0\u30E9\u30A6\u30F3\u30C7\u30A3\u30F3\u30B0\u5BFE\u5FDC":
"\u203B Nano Banana \u7CFB\u306E\u307F\u6709\u52B9"),v){const B=A.up||A.svg||A.preset,F=get("enable-\
search"),V=get("search-container");F&&(B&&(F.checked=!1),F.disabled=B),V&&(V.classList.toggle("opaci\
ty-50",B),V.classList.toggle("pointer-events-none",B));const te=get("mask-btn");if(te){const X=isNanoBanana3MaskEnabled();
te.classList.toggle("hidden",!X),!X&&currentMaskImage&&(currentMaskImage=null,updateMaskPreview())}}
typeof updateIdeogramPromptInputUi=="function"&&updateIdeogramPromptInputUi()}l(u,"updateGeminiImage\
Ui");function f(){const m=get("grok-image-options");if(!m)return;const h=(get("model-select").value||
"").toLowerCase(),y=isGrokImageModel(),v=h==="grok-imagine-image-quality"||h==="grok-imagine-image-2\
.0",_=h==="grok-imagine-image-2.0";if(y){m.classList.remove("hidden");const A=get("grok-image-resolu\
tion")?get("grok-image-resolution").parentElement:null;A&&A.classList.toggle("hidden",!v);const M=get(
"grok-image-quality")?get("grok-image-quality").parentElement:null;M&&M.classList.toggle("hidden",!_)}else
m.classList.add("hidden");if(get("modal-grok-image-options")){const A=get("modal-grok-image-resoluti\
on")?get("modal-grok-image-resolution").parentElement:null;A&&A.classList.toggle("hidden",!v);const M=get(
"modal-grok-image-quality")?get("modal-grok-image-quality").parentElement:null;M&&M.classList.toggle(
"hidden",!_)}}l(f,"updateGrokImageUi");function g(m,h){const y=get(m);y&&y.classList.toggle("hidden",
!h);const v=get("enable-compress"),_=v?v.closest("label"):null;if(v&&_){const A=isLocalUpscalerModel();
_.classList.toggle("opacity-50",A),_.classList.toggle("pointer-events-none",A)}const L=get("prompt-i\
nput");L&&h&&!L.disabled&&(L.placeholder="\u753B\u50CF\u3092\u6DFB\u4ED8\u3057\u3066\u9001\u4FE1\uFF08\u30E1\u30E2\u306F\u4EFB\u610F\u30FB\u7AEF\u672B\u5185\u3067\u30ED\u30FC\u30AB\u30EB\u51E6\u7406\uFF09")}
l(g,"syncLocalUpscalerPanelState");function b(){const m=isWaifu2xModel();if(g("waifu2x-options",m),!m)
return;const h=get("waifu2x-arch"),y=get("waifu2x-style"),v=get("waifu2x-scale"),_=get("waifu2x-nois\
e"),L=h&&h.value==="cunet";y&&(Array.from(y.options||[]).forEach($=>{$.disabled=L&&$.value!=="art"}),
L&&y.value!=="art"&&(y.value="art")),v&&(Array.from(v.options||[]).forEach($=>{$.disabled=L&&$.value===
"4"}),L&&v.value==="4"&&(v.value="2"));const A=v&&v.value==="1";_&&(Array.from(_.options||[]).forEach(
$=>{$.disabled=A&&$.value==="-1"}),A&&_.value==="-1"&&(_.value="1")),[h,y,v,_].forEach($=>{$&&$.dataset.
waifu2xBound!=="1"&&($.dataset.waifu2xBound="1",$.addEventListener("change",b))});const M=get("waifu\
2x-clear-cache-btn");M&&M.dataset.waifu2xBound!=="1"&&(M.dataset.waifu2xBound="1",M.addEventListener(
"click",async()=>{try{await(await ensureWaifu2xLoaded()).clearModelCache(),showToast("Waifu2x \u30E2\u30C7\u30EB\u30AD\u30E3\u30C3\
\u30B7\u30E5\u3092\u524A\u9664\u3057\u307E\u3057\u305F","success")}catch($){showToast($&&$.message||
"\u30AD\u30E3\u30C3\u30B7\u30E5\u524A\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",!0)}}))}
l(b,"updateWaifu2xUi");function w(){const m=isRealEsrganModel();if(g("realesrgan-options",m),!m)return;
const h=get("realesrgan-model"),y=get("realesrgan-outscale"),v=get("realesrgan-denoise"),_=!h||h.value===
"realesr-general-x4v3";if(v){v.disabled=!_;const A=v.parentElement;A&&A.classList.toggle("opacity-50",
!_)}[h,y,v].forEach(A=>{A&&A.dataset.realesrganBound!=="1"&&(A.dataset.realesrganBound="1",A.addEventListener(
"change",w))});const L=get("realesrgan-clear-cache-btn");L&&L.dataset.realesrganBound!=="1"&&(L.dataset.
realesrganBound="1",L.addEventListener("click",async()=>{try{await(await ensureRealEsrganLoaded()).clearModelCache(),
showToast("Real-ESRGAN \u30E2\u30C7\u30EB\u30AD\u30E3\u30C3\u30B7\u30E5\u3092\u524A\u9664\u3057\u307E\u3057\u305F",
"success")}catch(A){showToast(A&&A.message||"\u30AD\u30E3\u30C3\u30B7\u30E5\u524A\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}}))}l(w,"updateRealEsrganUi");function x(){var V,te,X;const m=get("ideogram-image-option\
s"),h=get("modal-ideogram-image-options"),y=get("model-select")&&get("model-select").value||"",v=isIdeogramModel(
y),_=ideogramModelTraits(y),L={resolution:_.resolution,quality:_.quality,speed:_.speed,style:_.style,
negative:_.negative};if(m&&m.classList.toggle("hidden",!v),h&&h.classList.toggle("hidden",!v),updateIdeogramPromptInputUi(),
!v)return;const A=((V=get("ideogram-image-operation"))==null?void 0:V.value)==="remove_background",M=((te=
get("ideogram-image-operation"))==null?void 0:te.value)==="remove_object";IDEOGRAM_IMAGE_FIELDS.forEach(
K=>{const ie=K==="operation"||M&&K==="seed"||!(A||M)&&L[K]!==!1;["ideogram-image-","modal-ideogram-i\
mage-"].forEach(Z=>{const fe=get(Z+K);!fe||!fe.parentElement||fe.parentElement.classList.toggle("hid\
den",!ie)})}),["ideogram-image-style","modal-ideogram-image-style"].forEach(K=>{const ie=get(K);if(!ie)
return;const Z=_.styleOptions.join("|");if(ie.dataset.options!==Z){const fe=ie.value;ie.innerHTML=_.
styleOptions.map(le=>`<option value="${le}">${le==="auto"?"Auto":le}</option>`).join(""),ie.dataset.
options=Z,ie.value=_.styleOptions.includes(fe)?fe:"auto"}});const $=String(((X=get("ideogram-image-q\
uality"))==null?void 0:X.value)||"").toLowerCase(),B=!!_.resolution4k&&$!=="very_low";["ideogram-ima\
ge-resolution","modal-ideogram-image-resolution"].forEach(K=>{const ie=get(K);if(!ie)return;const Z=Array.
from(ie.options||[]).find(fe=>fe.value==="4k");Z&&(Z.disabled=!B),!B&&ie.value==="4k"&&(ie.value="2k")});
const F=get("ideogram-image-note");F&&(F.textContent=A?"\u203B \u80CC\u666F\u3092\u524A\u9664: \u753B\u50CF1\u679A / 25MB\u307E\u3067 / PNG\u30FBJPEG\u30FBWEBP\u3002\u6DFB\u4ED8\u304C\u306A\u3044\
\u5834\u5408\u306F\u8868\u793A\u4E2D\u306E\u30D6\u30E9\u30F3\u30C1\u306E\u6700\u5F8C\u306E\u753B\u50CF\u3002\u9001\u4FE1\u30DC\u30BF\u30F3\u3060\u3051\u3067\u5B9F\u884C\u3057\u3001\u900F\u904EPNG\u3067\u51FA\u529B":
M?"\u203B Object Remover: \u753B\u50CF1\u679A + \u540C\u3058\u30B5\u30A4\u30BA\u306E\u767D\u9ED2\u30DE\u30B9\u30AF\u753B\u50CF\u304C\u5FC5\u8981\u3067\u3059\u3002\u30DE\u30B9\u30AF\u306E\u767D\u3044\u90E8\u5206\u3092\u524A\u9664\u3057\u307E\u3059":
y.toLowerCase()==="ideogram-4.6"?"\u203B Ideogram 4.6: 4K\u51FA\u529B\u5BFE\u5FDC\uFF08Very low\u306F2K\u307E\u3067\uFF09\u3002\u753B\u50CF\u3042\u308A\u30FBAspect\u304CAuto\u306E\u3068\u304D\u306F Precise\
 Edit\uFF08\u5143\u753B\u50CF\u3068\u540C\u30B5\u30A4\u30BA\uFF09\u3001Aspect\u6307\u5B9A\u6642\u306F\u751F\u6210API\uFF08images\uFF09\u3067\u30EA\u30B5\u30A4\u30BA\u7DE8\u96C6":
_.edit?"\u203B Ideogram 4.5: \u753B\u50CF\u3042\u308A\u30FBAspect\u304CAuto\u306E\u3068\u304D\u306F Precise Edit\uFF08\u5143\u753B\u50CF\u3068\u540C\u30B5\u30A4\u30BA\uFF09\u3001Aspect\u6307\u5B9A\u6642\u306F\u751F\u6210API\uFF08images\uFF09\u3067\u30EA\u30B5\u30A4\u30BA\u7DE8\u96C6":
"\u203B Ideogram: \u30C6\u30AD\u30B9\u30C8\u304B\u3089\u306E\u751F\u6210\u306E\u307F\uFF08\u753B\u50CF\u7DE8\u96C6\u306F Ideogram 4.6 / 4.5 \u306E\u307F\uFF09")}
l(x,"updateIdeogramImageUi"),["ideogram-image-operation","modal-ideogram-image-operation","ideogram-\
image-quality","modal-ideogram-image-quality"].forEach(m=>{var h;(h=get(m))==null||h.addEventListener(
"change",()=>{const y=m.startsWith("modal-")?m.slice(6):`modal-${m}`,v=get(y);v&&(v.value=get(m).value),
x(),m.endsWith("operation")&&G()})});function k(){var v;const m=get("grok-video-options");if(!m)return;
const h=String(((v=get("model-select"))==null?void 0:v.value)||"").toLowerCase();isGrokVideoModel()?
m.classList.remove("hidden"):m.classList.add("hidden");const y=get("grok-video-resolution");if(y){const _=Array.
from(y.options).find(A=>A.value==="1080p"),L=["grok-imagine-video-1.5","grok-imagine-video-1.5-lite"].
includes(h);_&&(_.disabled=!L),!L&&y.value==="1080p"&&(y.value="720p")}}l(k,"updateGrokVideoUi");function S(){
var _;const m=get("gemini-video-options");if(!m)return;const h=String(((_=get("model-select"))==null?
void 0:_.value)||"").toLowerCase();isGeminiVideoModel()?m.classList.remove("hidden"):m.classList.add(
"hidden");const y=get("gemini-video-resolution");if(y){const L=Array.from(y.options).find(M=>M.value===
"4K"),A=h==="veo-3.1-lite-generate-preview"||h==="veo-3.1-fast-generate-preview"||h==="gemini-omni-f\
lash";L&&(L.disabled=A),A&&y.value==="4K"&&(y.value="1080p")}const v=get("gemini-video-duration-wrap");
v&&v.classList.toggle("hidden",h==="gemini-omni-1.1-flash")}l(S,"updateGeminiVideoUi");function C(){
window.AudioSettingsPopover&&window.AudioSettingsPopover.updateSummary()}l(C,"updateGeminiMusicUi");
function E(){var A;const m=get("xai-chat-options");if(!m)return;const h=String(((A=get("model-select"))==
null?void 0:A.value)||"").toLowerCase(),y=h.startsWith("grok-")&&!isGrokImageModel(h)&&!isGrokVideoModel(
h)&&!h.includes("voice");m.classList.toggle("hidden",!y);const v=get("xai-logprobs"),_=get("xai-top-\
logprobs"),L=h.includes("grok-4.20");v&&(v.disabled=L,L&&(v.checked=!1)),_&&(_.disabled=L,L&&(_.value=
""))}l(E,"updateXaiChatUi");function N(){const m=isMistralOcrModel(),h=get("mistral-ocr-options");h&&
h.classList.toggle("hidden",!m);const y=get("modal-mistral-ocr-options");y&&y.classList.toggle("hidd\
en",!m),["canvas-mode-container","coding-mode-container","browser-fast-mode-container"].forEach(v=>{
const _=get(v);_&&(_.classList.toggle("opacity-50",m),_.classList.toggle("pointer-events-none",m))}),
m&&(canvasModeEnabled&&syncCanvasModeUi(!1,{persist:!1}),codingModeEnabled&&syncCodingModeUi(!1,{persist:!1}),
typeof browserFastModeEnabled!="undefined"&&browserFastModeEnabled&&setBrowserFastModeEnabled(!1))}l(
N,"updateMistralOcrUi");function D(){const m=get("image-input-limits");if(!m)return;const h=(get("mo\
del-select").value||"").toLowerCase();let y="",v=!1;if(h.includes("gpt-image"))v=!0,y=['<div class="\
font-bold text-gray-300 mb-1">GPT-Image \u5165\u529B\u5236\u9650</div>',"<div>\u6700\u5927 16 \u679A / \u753B\u50CF1\u679A\u3042\u305F\u308A 50MB\
 \u672A\u6E80 / PNG\u30FBJPG\u30FBWEBP</div>","<div>\u30DE\u30B9\u30AF\u4F7F\u7528\u6642: PNG\u306E\u307F\u30014MB\u672A\u6E80\u3001\u5143\u753B\u50CF\u3068\u540C\u30B5\u30A4\u30BA</div>"].
join("");else if(h==="deepseek-v4.1-flash"||h==="deepseek-v4-flash-vision-exp")v=!0,y=['<div class="\
font-bold text-gray-300 mb-1">DeepSeek V4.1 Flash \u5165\u529B\u5236\u9650</div>',"<div>JPEG\u30FBPNG\u30FBGIF\
\u30FBWebP / \u753B\u50CF1\u679A\u3042\u305F\u308A\u6700\u592732MB / \u30EA\u30AF\u30A8\u30B9\u30C8\u5408\u8A0848MB</div>",
"<div>\u753B\u50CF\u306F\u7D04800\xD7800\u76F8\u5F53\u3078\u81EA\u52D5\u30EA\u30B5\u30A4\u30BA\uFF081\u679A\u3042\u305F\u308A\u6700\u5927384\u30C8\u30FC\u30AF\u30F3\uFF09</div>"].
join("");else if(!h.includes("deepseek"))if(isGeminiImageModelKey(h))v=!0,h.includes("gemini-3.1-fla\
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
join("");else if(isMistralOcrModel(h))v=!0,y=['<div class="font-bold text-gray-300 mb-1">Mistral OCR\
 4 \u5165\u529B</div>',"<div>PDF / PNG / JPEG / TIFF / BMP / GIF / WEBP / DOCX / PPTX\u3001\u307E\u305F\u306F\u516C\u958BURL</div>",
"<div>\u6700\u5927 512MB / \u4F1A\u8A71\u5C65\u6B74\u306F\u9001\u4FE1\u3057\u307E\u305B\u3093 / \u30C1\u30E3\u30C3\u30C8\u88DC\u5B8C\u30FBSearch\u30FBPython\u30FBCanvas \u975E\u5BFE\u5FDC</div>"].
join("");else if(h.includes("grok"))v=!0,y=['<div class="font-bold text-gray-300 mb-1">Grok \u753B\u50CF\u5165\u529B\u5236\u9650</\
div>',"<div>\u6700\u5927 20MiB / PNG\u30FBJPG \u306E\u307F / \u679A\u6570\u5236\u9650\u306A\u3057</div>"].
join("");else if(isIdeogramModel(h)){v=!0;const _=h.toLowerCase()==="ideogram-4.6"?"Ideogram 4.6 \u5165\u529B\u5236\
\u9650":"Ideogram 4.5 \u5165\u529B\u5236\u9650";y=ideogramModelTraits(h).edit?[`<div class="font-bol\
d text-gray-300 mb-1">${_}</div>`,"<div>\u7DE8\u96C6\u3059\u308B\u753B\u50CF1\u679A + \u53C2\u8003\u753B\u50CF\u306F\u6700\u59274\u679A / 1\u679A\u3042\u305F\u308A25MB\u307E\u3067 / PNG\u30FBJPEG\u30FBWEBP</div>",
"<div>\u753B\u50CF\u304C\u306A\u3044\u5834\u5408\u306F\u76F4\u524D\u306E\u753B\u50CF\u3092\u7DE8\u96C6\u3057\u307E\u3059\u3002\u80CC\u666F\u524A\u9664\u3068 Object Remover \u3082\u5229\u7528\u3067\u304D\u307E\u3059</div>"].
join(""):['<div class="font-bold text-gray-300 mb-1">Ideogram \u5165\u529B</div>',"<div>\u751F\u6210\u30FB\u7DE8\u96C6\u3067\u306F\u753B\u50CF\u5165\u529B\u306F\
 Ideogram 4.6 / 4.5 \u306E\u307F\u3002\u80CC\u666F\u524A\u9664\u3068 Object Remover \u306F\u5168\u30E2\u30C7\u30EB\u3067\u5229\u7528\u3067\u304D\u307E\u3059</div>"].
join("")}else h.includes("grok")&&h.includes("video")&&(v=!0,y=['<div class="font-bold text-gray-300\
 mb-1">Grok \u52D5\u753B\u751F\u6210\u5236\u9650</div>',"<div>Duration: 1-15s / Resolution: 720p, 48\
0p</div>","<div>\u753B\u50CF\u304B\u3089\u306E\u52D5\u753B\u751F\u6210\u306B\u5BFE\u5FDC (PNG\u30FBJPG)</div>"].
join(""));v?(m.innerHTML=y,m.classList.remove("hidden")):(m.classList.add("hidden"),m.innerHTML="")}
l(D,"updateImageInputLimits");function G(){const m=get("enable-sys-prompt"),h=!!(m&&m.disabled),y=!!(m&&
m.checked);j(),m&&(m.disabled?!h&&y?m.dataset.restoreChecked="1":h||delete m.dataset.restoreChecked:
(h&&m.dataset.restoreChecked==="1"&&(m.checked=!0),delete m.dataset.restoreChecked))}l(G,"toggleOpti\
ons"),window.toggleOptions=G;function I(m){const h=get("thinking-options"),y=get("thinking-level"),v=get(
"reasoning-effort"),_=get("enable-thinking"),L=get("thinking-budget-label"),A=get("thinking-budget"),
M=m==="effort";if(h&&(h.dataset.thinkingMode=M?"effort":"thinking"),y&&y.classList.toggle("hidden",M),
v&&v.classList.toggle("hidden",!M),L&&L.classList.toggle("hidden",M),A&&A.classList.toggle("hidden",
M),!!_)if(M){_.dataset.thinkingChecked===void 0&&(_.dataset.thinkingChecked=_.checked?"1":"0");const $=v?
Array.from(v.options).find(F=>F.value==="none"):null,B=!!($&&!$.disabled&&!$.classList.contains("hid\
den"));_.checked=B?!!(v&&String(v.value||"").toLowerCase()!=="none"):!0,_.disabled=!B}else _.dataset.
thinkingChecked!==void 0&&(_.checked=_.dataset.thinkingChecked==="1",delete _.dataset.thinkingChecked)}
l(I,"setComposerThinkingMode");function j(){const m=get("model-select");if(!m)return;const h=m.value,
y=String(h||"").toLowerCase(),v=y.includes("deepseek"),_=y.startsWith("glm-"),L=get("thinking-option\
s"),A=get("reasoning-effort-container"),M=get("enable-thinking"),$=get("thinking-level"),B=get("thin\
king-budget"),F=get("enable-search"),V=get("search-container"),te=get("url-context-container"),X=get(
"enable-maps"),K=get("maps-grounding-container"),ie=get("enable-sys-prompt"),Z=get("sys-prompt-optio\
n"),fe=get("enable-python"),le=get("python-container"),ge=get("prompt-cache-container"),be=get("enab\
le-prompt-cache"),Pe=h==="gpt-5-search-api",Je=h.includes("tts"),et=isMistralOcrModel(h),ot=y.includes(
"gemini-3.1-flash-lite-image"),St=y==="gemini-nano-banana-3",Ht=y==="gemini-nano-banana-2.1",Rt=y.includes(
"gemini-3.1-flash-image")&&!ot||Ht||St,qt=isClaudeModelKey(h),Ee=y==="gemini-3.8-flash-cyber",we=isLlmModel()&&
!v&&!Je&&!y.includes("realtime")&&!y.includes("native-audio")&&!y.includes("live");ge&&(we?(ge.classList.
remove("hidden","opacity-50","pointer-events-none"),be&&(be.disabled=!1)):(be&&(be.checked=!1,be.disabled=
!0),ge.classList.add("opacity-50","pointer-events-none"))),updatePromptCacheUi(),L&&L.classList.add(
"hidden"),A&&A.classList.add("hidden"),I("thinking");const We=get("vision-model-info");if(We&&We.classList.
add("hidden"),A){const Te=get("reasoning-effort");if(Te){Array.from(Te.options).forEach(rt=>{const Gt=y===
"gpt-5.6"||y.startsWith("gpt-5.6-"),an=y.startsWith("gpt-6"),ht=y==="gpt-6-sol"||y==="gpt-6-luna"||y===
"gpt-6.1-terra",ae=y==="deepseek-v4.1-flash"||y==="deepseek-v4-flash-0731"||y==="deepseek-v4-flash"||
y==="deepseek-v4-flash-vision-exp",ce=y==="deepseek-v4-pro",Ae=y.includes("grok-4.5"),Ce=y.includes(
"grok-4.6");rt.value==="max"?rt.classList.toggle("hidden",!Gt&&!an&&!ae&&!ce):rt.value==="xhigh"?rt.
classList.toggle("hidden",!Ce&&!y.includes("multi-agent")&&!Gt&&!an):rt.value==="medium"?rt.classList.
toggle("hidden",!(isSarashinaThinkingModel(h)||y.includes("grok-4.3")||Ae||Ce||y.includes("grok-4.20\
-0309-reasoning")||y.includes("grok-build")||y.includes("multi-agent")||y.includes("gpt-5")||an||y.includes(
"o1")||y.includes("o3"))):rt.value==="none"?rt.classList.toggle("hidden",!y.includes("grok-4.3")&&!y.
includes("grok-build")&&!y.includes("gpt-5")&&!ht&&!ae&&!ce):rt.value==="low"&&rt.classList.toggle("\
hidden",ce)});const Se=Te.selectedOptions&&Te.selectedOptions[0];Se&&Se.classList.contains("hidden")&&
(Te.value=v?"high":"medium")}}te&&te.classList.add("hidden"),K&&K.classList.add("hidden"),M&&(M.disabled=
!1),B&&(B.disabled=!0,B.classList.add("opacity-50"));const lt=isGeminiImageModelKey(h);if(Je||et)V&&
(get("enable-search").checked=!1,V.classList.add("opacity-50","pointer-events-none")),te&&(get("enab\
le-url-context").checked=!1,te.classList.add("opacity-50","pointer-events-none")),K&&X&&(X.checked=!1,
K.classList.add("opacity-50","pointer-events-none")),le&&(fe.checked=!1,le.classList.add("opacity-50",
"pointer-events-none")),ie&&Z&&(ie.checked=!1,ie.disabled=!0,Z.classList.add("opacity-50"));else if(Rt||
ot)K&&X&&(X.checked=!1,K.classList.add("hidden","opacity-50","pointer-events-none")),L.classList.remove(
"hidden"),Ht||St?(Array.from($.options).forEach(Te=>{Te.disabled=Te.value==="low"}),["minimal","medi\
um","high"].includes($.value)||($.value="medium")):(Array.from($.options).forEach(Te=>{["low","mediu\
m"].includes(Te.value)&&(Te.disabled=!0),["minimal","high"].includes(Te.value)&&(Te.disabled=!1)}),[
"minimal","high"].includes($.value)||($.value=ot?"minimal":"high")),M&&(M.disabled=!1),ot&&(F&&(F.checked=
!1,F.disabled=!0),V&&V.classList.add("opacity-50","pointer-events-none"));else if(lt)K&&X&&(X.checked=
!1,K.classList.add("hidden","opacity-50","pointer-events-none"));else if(qt)L.classList.remove("hidd\
en"),B&&(B.disabled=!1,B.classList.remove("opacity-50")),Array.from($.options).forEach(Te=>{Te.disabled=
!0}),le&&(fe.checked=!1,le.classList.add("opacity-50","pointer-events-none"));else if(Ee){L&&L.classList.
remove("hidden"),M&&(M.checked=!0,M.disabled=!0),Array.from($.options).forEach(Se=>{Se.disabled=!["l\
ow","medium","high"].includes(Se.value)}),["low","medium","high"].includes($.value)||($.value="mediu\
m"),[V,te,K,le].forEach(Se=>{Se&&Se.classList.add("opacity-50","pointer-events-none")}),[F,X,fe].forEach(
Se=>{Se&&(Se.checked=!1,Se.disabled=!0)});const Te=get("enable-url-context");Te&&(Te.checked=!1,Te.disabled=
!0),ie&&Z&&(ie.disabled=!1,Z.classList.remove("opacity-50"))}else if(h.includes("gemini")&&!lt){L.classList.
remove("hidden"),te&&te.classList.remove("hidden","opacity-50","pointer-events-none");const Te=h.includes(
"gemini-3")||h.includes("gemini-4");K&&(Te?K.classList.remove("hidden","opacity-50","pointer-events-\
none"):(X&&(X.checked=!1),K.classList.add("hidden","opacity-50","pointer-events-none")));const Se=h.
includes("flash"),rt=h==="gemini-4-helium",Gt=h==="gemini-4-hydrogen",an=h==="gemini-4-neon";Array.from(
$.options).forEach(ht=>{rt?ht.disabled=!["minimal","low","medium","high","xhigh"].includes(ht.value):
Gt||an?ht.disabled=!["low","medium","high","xhigh"].includes(ht.value):h==="gemini-4-carbon"||h==="g\
emini-4-argon"||h==="gemini-3.8-flash"||h==="gemini-3.7-flash"?ht.disabled=!["low","medium","high"].
includes(ht.value):h==="gemini-3.6-flash"?ht.disabled=!["medium","high"].includes(ht.value):h==="gem\
ini-3.5-flash-lite"?ht.disabled=!["minimal","medium","high"].includes(ht.value):ht.value==="xhigh"?ht.
disabled=!0:["minimal","medium"].includes(ht.value)?ht.disabled=!Se:ht.disabled=!1}),rt&&!["minimal",
"low","medium","high","xhigh"].includes($.value)||(Gt||an)&&!["low","medium","high","xhigh"].includes(
$.value)?$.value="high":(h==="gemini-4-carbon"||h==="gemini-4-argon"||h==="gemini-3.8-flash"||h==="g\
emini-3.7-flash")&&!["low","medium","high"].includes($.value)||h==="gemini-3.6-flash"&&!["medium","h\
igh"].includes($.value)?$.value="medium":h==="gemini-3.5-flash-lite"&&!["minimal","medium","high"].includes(
$.value)?$.value="minimal":!Se&&["minimal","medium"].includes($.value)&&($.value="high"),Te?M&&(M.checked=
!0,M.disabled=!0):M&&(M.disabled=!1),B&&h.includes("gemini-2.5")&&(B.disabled=!1,B.classList.remove(
"opacity-50")),B&&!h.includes("gemini-2.5")&&(B.disabled=!0,B.classList.add("opacity-50"))}if(isLlmModel()&&
(y.includes("gpt-5")||y.includes("o1")||y.includes("o3")||y.includes("grok-4.3")||y.includes("grok-4\
.5")||y.includes("grok-4.6")||y.includes("grok-4.20-0309-reasoning")||y.includes("grok-build")||y.includes(
"multi-agent")||y.includes("gpt")&&!y.includes("tts")))L&&L.classList.remove("hidden"),I("effort"),V&&
V.classList.remove("opacity-50","pointer-events-none");else if(v){L&&L.classList.remove("hidden"),I(
"effort");const Te=get("vision-model-info");if(Te&&Te.classList.toggle("hidden",y==="deepseek-v4.1-f\
lash"||y==="deepseek-v4-flash-vision-exp"),F&&(F.disabled=!1),V&&V.classList.remove("opacity-50","po\
inter-events-none"),te){const Se=get("enable-url-context");Se&&(Se.checked=!1),te.classList.add("opa\
city-50","pointer-events-none")}K&&X&&(X.checked=!1,K.classList.add("opacity-50","pointer-events-non\
e"))}else et||(V&&V.classList.remove("opacity-50","pointer-events-none"),K&&X&&(X.checked=!1,K.classList.
add("hidden","opacity-50","pointer-events-none")));if(Je?le&&le.classList.add("opacity-50","pointer-\
events-none"):(le&&le.classList.remove("opacity-50","pointer-events-none"),(!lt||Rt)&&!h.includes("g\
pt-image")&&(ie.disabled=!1,Z.classList.remove("opacity-50"))),(lt&&!Rt||h.includes("gpt-image")||isGrokImageModel()||
isIdeogramModel(h)||isLocalUpscalerModel(h)||isGrokVideoModel()||et)&&ie&&Z&&(ie.checked=!1,ie.disabled=
!0,Z.classList.add("opacity-50")),isLocalUpscalerModel(h)){[F,X,fe].forEach(Se=>{Se&&(Se.checked=!1,
Se.disabled=!0)});const Te=get("enable-url-context");Te&&(Te.checked=!1,Te.disabled=!0),[V,te,K,le].
forEach(Se=>{Se&&Se.classList.add("opacity-50","pointer-events-none")})}if(le&&(isLlmModel()?(le.classList.
remove("hidden"),fe.disabled=!1):(fe.checked=!1,fe.disabled=!0,le.classList.add("hidden"))),Pe?(F&&(F.
checked=!0,F.disabled=!0),V&&V.classList.add("opacity-50","pointer-events-none"),le&&(fe.checked=!1,
fe.disabled=!0,le.classList.add("opacity-50","pointer-events-none"))):F&&!h.includes("tts")&&!et&&!ot&&
!isLocalUpscalerModel(h)&&(F.disabled=!1),Ee){[F,X,fe].forEach(Se=>{Se&&(Se.checked=!1,Se.disabled=!0)});
const Te=get("enable-url-context");Te&&(Te.checked=!1,Te.disabled=!0),[V,te,K,le].forEach(Se=>{Se&&Se.
classList.add("opacity-50","pointer-events-none")})}_&&(We&&We.classList.toggle("hidden",["glm-5.3-f\
lash","glm-5.3-flashx","glm-4.6v","glm-4.6v-flashx","glm-4.6v-flash","glm-4.5v"].includes(y)),[F,fe].
forEach(Te=>{Te&&(Te.checked=!1,Te.disabled=!0)}),[V,le].forEach(Te=>{Te&&Te.classList.add("opacity-\
50","pointer-events-none")})),applySarashinaToggleOptions(h,y,{searchChk:F,pyChk:fe,searchCont:V,pyCont:le,
thinkOpts:L,thinkChk:M,reasonOpts:A,sysChk:ie,sysLbl:Z,vmi:We,setMode:I}),updateSarashinaTaskUi(h);const Ut=get(
"mask-btn");Ut&&(isGptImageModel()||isIdeogramObjectRemoval()||isNanoBanana3MaskEnabled()?Ut.classList.
remove("hidden"):(Ut.classList.add("hidden"),currentMaskImage=null,updateMaskPreview())),updateTtsUi(),
updateStsUi(),updateStsOptions(),d(),u(),f(),x(),b(),w(),k(),S(),C(),updateBatchUi(h);const sn=get("\
gemini-free-tier-container");if(sn){const Te=typeof isGeminiApiModel=="function"&&isGeminiApiModel(h)&&
(typeof currentGeminiBackend!="function"||currentGeminiBackend()!=="vertex_ai");sn.classList.toggle(
"hidden",!Te)}E(),N(),D(),purgeUnsupportedAttachments(!0),refreshMinimalOptionsIfOpen(),applyMcpPromptChipUi()}
l(j,"toggleOptionsForModel"),get("model-select")&&(get("model-select").addEventListener("change",G),
get("model-select").addEventListener("change",()=>schedulePromptTokenEstimate(!0))),bindPromptCacheControls(),
G(),minimalPromptMode?setMinimalPromptMode(!0):setCompactPromptMode(compactPromptMode,!0),renderWelcomeQuickStart();
const T=get("enable-canvas-mode");T&&(T.checked=canvasModeEnabled,T.addEventListener("change",()=>syncCanvasModeUi(
T.checked))),syncCanvasModeUi(canvasModeEnabled,{persist:!1,skipReset:!1});const P=get("enable-codin\
g-mode");P&&(P.checked=codingModeEnabled,P.addEventListener("change",()=>syncCodingModeUi(P.checked))),
get("clear-coding-target-btn")&&get("clear-coding-target-btn").addEventListener("click",()=>{codingTargetSelection=
null,syncCodingModeUi(codingModeEnabled,{persist:!1}),showToast("\u6700\u65B0\u306E\u30B3\u30FC\u30C9\u30D6\u30ED\u30C3\u30AF\u3092\u81EA\u52D5\u9078\u629E\u3057\u307E\u3059",
"info",!1)}),syncCodingModeUi(codingModeEnabled,{persist:!1}),get("canvas-panel-close-btn")&&get("ca\
nvas-panel-close-btn").addEventListener("click",()=>syncCanvasModeUi(!1)),get("canvas-panel-clear-bt\
n")&&get("canvas-panel-clear-btn").addEventListener("click",()=>{canvasModeEnabled&&(resetCanvasPreviewPanel(),
showToast("Canvas\u30D7\u30EC\u30D3\u30E5\u30FC\u3092\u30AF\u30EA\u30A2\u3057\u307E\u3057\u305F","in\
fo",!1))}),get("canvas-block-list")&&get("canvas-block-list").addEventListener("click",m=>{const h=m.
target.closest("[data-canvas-block-index]");if(!h)return;const y=Number(h.getAttribute("data-canvas-\
block-index"));applyCanvasSelection(y,{view:"preview",animateView:!0,transitionFrom:"blocks"})}),get(
"canvas-source-select")&&get("canvas-source-select").addEventListener("change",m=>{if(m.target.value===
"")return;const h=Number(m.target.value);Number.isInteger(h)&&applyCanvasSelection(h,{view:"source"})}),
get("canvas-panel-tabs")&&get("canvas-panel-tabs").addEventListener("click",m=>{const h=m.target.closest(
"[data-canvas-panel-view]");if(!h)return;const y=h.getAttribute("data-canvas-panel-view");syncCanvasPanelViewUi(
y,{focus:!1})}),get("canvas-panel-copy-btn")&&get("canvas-panel-copy-btn").addEventListener("click",
()=>{const m=getCanvasModeElements(),h=m&&m.code&&m.code.textContent||"";if(!h.trim()){showToast("\u30B3\u30D4\
\u30FC\u3059\u308B\u30B3\u30FC\u30C9\u304C\u3042\u308A\u307E\u305B\u3093","info",!1);return}copyToClipboard(
h,()=>showToast("Canvas\u30B3\u30FC\u30C9\u3092\u30B3\u30D4\u30FC\u3057\u307E\u3057\u305F","success"),
()=>showToast("\u30B3\u30D4\u30FC\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",!0))});const R=get(
"prompt-controls-toggle-btn");R&&(R.onclick=()=>togglePromptControlDetails()),get("tts-voice")&&get(
"tts-voice").addEventListener("change",updateTtsUi),get("sarashina-rerank-task-type")&&get("sarashin\
a-rerank-task-type").addEventListener("change",()=>{const m=get("sarashina-rerank-inst-wrap");m&&m.classList.
toggle("hidden",get("sarashina-rerank-task-type").value!=="CUSTOMIZE")}),get("gpt-image-format")&&get(
"gpt-image-format").addEventListener("change",()=>d()),["gemini-image-size","gemini-image-task","gem\
ini-image-background","gemini-image-format","gemini-image-custom-size","gemini-image-search","gemini\
-image-person-generation","modal-gemini-image-size","modal-gemini-image-task","modal-gemini-image-ba\
ckground","modal-gemini-image-format","modal-gemini-image-custom-size","modal-gemini-image-search","\
modal-gemini-image-person-generation"].forEach(m=>{get(m)&&get(m).addEventListener(m.includes("custo\
m-size")?"input":"change",()=>u())}),get("tts-speed")&&get("tts-speed-label")&&get("tts-speed").addEventListener(
"input",()=>{get("tts-speed-label").textContent=`${Number(get("tts-speed").value||1).toFixed(2)}x`}),
get("sts-speed")&&get("sts-speed-label")&&get("sts-speed").addEventListener("input",()=>{get("sts-sp\
eed-label").textContent=`${Number(get("sts-speed").value||1).toFixed(2)}x`}),window.marked&&typeof window.
marked.use=="function"&&window.marked.use({renderer:{code(m,h,y){const v=(h||"").match(/\S*/)[0];if(v===
"pyexec")return"";if(v==="chat_error")return buildChatErrorBubbleHtml(m||"");const _=m||"",L=(v||"").
toLowerCase();if(L==="mathsvg"){const Z=getRenderableSvgCode("mathsvg",_);return Z&&typeof window.buildMathSvgRenderHtml==
"function"?window.buildMathSvgRenderHtml(Z):""}let A="";try{const Z=hljs.getLanguage(v)?v:"plaintext";
activeStreamingBubbleId&&_.length>2e4?A=escapeHtml(_):A=hljs.highlight(_,{language:Z}).value}catch{A=
escapeHtml(_)}const M=encodeURIComponent(_).replace(/'/g,"%27"),$=detectBlockedScriptsInCode(_),B=hashString(
`${v||"TEXT"}
${_||""}`);let F="";if(canvasModeEnabled){const Z=String(canvasPreviewState.selectedKey||"")===B,fe=Z?
"Canvas\u3067\u8868\u793A\u4E2D":"Canvas\u3067\u30D7\u30EC\u30D3\u30E5\u30FC\u3059\u308B";F=`<button\
 class="canvas-preview-btn${Z?" canvas-active":""}" data-code="${M}" data-code-key="${B}" data-canva\
s-lang="${escapeHtml(v||"txt")}" title="${fe}" aria-label="${fe}" aria-pressed="${Z?"true":"false"}"\
><i class="fas ${Z?"fa-layer-group":"fa-window-restore"}"></i></button>`}else if(isHtmlPreviewCandidate(
L,_)){const Z=$?"\u30BB\u30FC\u30D5\u30D7\u30EC\u30D3\u30E5\u30FC":"\u30D7\u30EC\u30D3\u30E5\u30FC";
F=`<button class="html-preview-btn" data-code="${M}" ${$?'data-suspicious="1"':""} title="${Z}" aria\
-label="${Z}"><i class="fas ${$?"fa-shield-halved":"fa-up-right-from-square"}"></i></button>`}const V=`\
<button class="download-btn" data-code="${M}" data-lang="${v||"txt"}" title="\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9" aria-label="\u30C0\u30A6\u30F3\
\u30ED\u30FC\u30C9"><i class="fas fa-download"></i></button>`,te=L==="diff"?"":`<button class="codin\
g-target-btn" data-code="${M}" data-code-key="${B}" data-coding-lang="${escapeHtml(v||"text")}" aria\
-pressed="false" title="Coding Mode\u306E\u7DE8\u96C6\u5BFE\u8C61\u306B\u6307\u5B9A" aria-label="\u7DE8\u96C6\u5BFE\u8C61\u306B\u6307\u5B9A"><i class="fas fa-quote-right"></i>\
</button>`,X=(v||"TEXT")+($?' <span class="suspicious-badge" title="polyfill.io \u306A\u3069\u306E\u5371\u967A\u30B9\u30AF\u30EA\u30D7\u30C8URL\u3092\u691C\u51FA\u3057\u307E\u3057\u305F\
">\u26A0</span>':""),K=getRenderableSvgCode(L,_);return`${K?buildSvgCodeRenderHtml(K,B):""}<div clas\
s="code-wrapper collapsed" data-collapsed="true" data-code-key="${B}"><div class="code-header"><span\
 class="code-lang">${X}</span><div class="code-actions"><button class="code-toggle" aria-expanded="f\
alse" title="\u5C55\u958B" aria-label="\u5C55\u958B"><i class="fas fa-chevron-down"></i></button>${te}${F}${V}\
<button class="copy-btn" data-code="${M}" title="\u30B3\u30D4\u30FC" aria-label="\u30B3\u30D4\u30FC"><i class="fas fa-copy"></i></\
button></div></div><div class="code-body"><pre><code class="hljs language-${v}">${A}</code></pre></d\
iv></div>`},link(m,h,y){return`<a href="${m}" title="${h||""}" target="_blank">${y}</a>`},image(m,h,y){
return buildChatImageHtml(m,{alt:y,title:h})}},breaks:!0,gfm:!0}),threadObserver=new IntersectionObserver(
m=>{m[0].isIntersecting&&hasMoreThreads&&loadThreads(!0)},{root:get("thread-list"),threshold:.1}),threadObserver.
observe(get("scroll-sentinel")),initLowBandwidthMode(),checkVersion(),(Di=get("version-update-dismis\
s"))==null||Di.addEventListener("click",()=>{const m=localStorage.getItem("app_version")||"";m&&localStorage.
setItem("version_notified",m),hideModal("version-update-modal")});const H=get("version-update-clear-\
cache");if(H&&(H.checked=!!(window.CHAT_CONFIG&&window.CHAT_CONFIG.clearCacheOnVersionUpdate),H.addEventListener(
"change",()=>{versionUpdateCachePreferenceSavePromise=saveVersionUpdateCachePreference(H.checked)})),
(Hi=get("version-update-reload"))==null||Hi.addEventListener("click",async()=>{var h;await versionUpdateCachePreferenceSavePromise.
catch(()=>{}),!!((h=get("version-update-clear-cache"))!=null&&h.checked)?await clearSiteCacheAndReload(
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
m)}}else{const m=get("turnstile-container");m&&m.classList.add("hidden")}const q=l(m=>{if(!m)return"\
\u4E0D\u660E";const h=new Date(m);return Number.isNaN(h.getTime())?m:h.toLocaleString()},"formatSess\
ionTime"),O=l(m=>{const h=Array.isArray(m)?m:[],y=get("passkey-list"),v=get("passkey-count");if(v&&(v.
innerText=String(h.length)),!!y){if(!h.length){y.innerHTML='<div class="text-[11px] text-gray-500">\u767B\
\u9332\u6E08\u307F\u306E\u30D1\u30B9\u30AD\u30FC\u306F\u3042\u308A\u307E\u305B\u3093\u3002</div>';return}
y.innerHTML="",h.forEach((_,L)=>{const A=_&&_.id?String(_.id):"",M=document.createElement("div");M.className=
"bg-gray-800/60 border border-gray-700 rounded p-2 flex items-center justify-between gap-2";const $=document.
createElement("div");$.className="min-w-0";const B=document.createElement("div");B.className="text-x\
s text-gray-200 truncate",B.innerText=_&&_.name?String(_.name):`Security Key ${L+1}`;const F=document.
createElement("div");F.className="text-[10px] text-gray-500 mt-1",F.innerText=_&&_.created_at?`\u767B\u9332\u65E5\u6642:\
 ${q(_.created_at)}`:"\u767B\u9332\u65E5\u6642: \u4E0D\u660E",$.appendChild(B),$.appendChild(F),M.appendChild(
$);const V=document.createElement("button");V.type="button",V.className="bg-red-700 hover:bg-red-600\
 text-white px-2 py-1 rounded text-[10px] font-bold btn-hover shrink-0",V.innerText="\u524A\u9664",V.
disabled=!A,A&&(V.onclick=()=>window.removeWebAuthnCredential(A)),M.appendChild(V),y.appendChild(M)})}},
"renderPasskeyList"),W=l(m=>{const h=get("session-list");if(h){if(!m||!m.length){h.innerHTML='<div c\
lass="text-xs text-gray-500">\u30A2\u30AF\u30C6\u30A3\u30D6\u306A\u30BB\u30C3\u30B7\u30E7\u30F3\u306F\u3042\u308A\u307E\u305B\u3093\u3002</div>';
return}h.innerHTML=m.map(y=>{const v=y.is_current?'<span class="text-[10px] bg-blue-600 text-white p\
x-1.5 py-0.5 rounded">\u73FE\u5728</span>':"",_=y.is_revoked?'<span class="text-[10px] bg-gray-700 t\
ext-gray-300 px-1.5 py-0.5 rounded">\u5931\u52B9</span>':"",L=!y.is_current&&!y.is_revoked?`<button \
data-session-id="${escapeHtml(y.id)}" class="session-revoke-btn bg-gray-700 hover:bg-gray-600 text-w\
hite px-3 py-1 rounded text-[11px] font-bold btn-hover">\u30ED\u30B0\u30A2\u30A6\u30C8</button>`:"",
A=(y.user_agent||"Unknown").slice(0,120),M=y.ip_address||"Unknown";return`<div class="ui-enter-item \
bg-gray-800/60 border border-gray-700 rounded p-3 flex items-center justify-between gap-3"><div clas\
s="min-w-0"><div class="flex items-center gap-2 mb-1">${v}${_}<div class="text-xs text-gray-200">${escapeHtml(
M)}</div></div><div class="text-[11px] text-gray-400 truncate">${escapeHtml(A)}</div><div class="tex\
t-[10px] text-gray-500 mt-1">\u6700\u7D42\u30A2\u30AF\u30BB\u30B9: ${escapeHtml(q(y.last_seen_at))} \
/ \u4F5C\u6210: ${escapeHtml(q(y.created_at))}</div></div>${L}</div>`}).join(""),h.querySelectorAll(
".session-revoke-btn").forEach(y=>{y.onclick=async()=>{const v=y.getAttribute("data-session-id");if(!v||
!confirm("\u3053\u306E\u30BB\u30C3\u30B7\u30E7\u30F3\u3092\u30ED\u30B0\u30A2\u30A6\u30C8\u3057\u307E\u3059\u304B\uFF1F"))
return;const _=await apiFetch("/api/sessions/revoke",{method:"POST",headers:{"Content-Type":"applica\
tion/json"},body:JSON.stringify({id:v})});let L={};try{L=await _.json()}catch{}if(_.ok){if(L.logged_out){
location.href="/login";return}await Y()}else showToast(L&&L.error||"\u30ED\u30B0\u30A2\u30A6\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}})}},"renderSessions"),Y=l(async()=>{const m=get("session-list");m&&(m.innerHTML='<div c\
lass="text-xs text-gray-500">\u8AAD\u307F\u8FBC\u307F\u4E2D...</div>');const h=await apiFetch("/api/\
sessions");let y={};try{y=await h.json()}catch{}if(!h.ok){if(y&&y.error==="session_revoked"){location.
href="/login";return}m&&(m.innerHTML='<div class="text-xs text-red-400">\u30BB\u30C3\u30B7\u30E7\u30F3\u306E\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002</div>');
return}const v=(y.sessions||[]).filter(_=>!_.is_revoked);W(v)},"loadSessions"),U=l(()=>{const m=get(
"session-refresh-btn");m&&(m.onclick=()=>Y());const h=get("session-revoke-others-btn");h&&(h.onclick=
async()=>{if(!confirm("\u73FE\u5728\u306E\u7AEF\u672B\u4EE5\u5916\u3092\u30ED\u30B0\u30A2\u30A6\u30C8\u3057\u307E\u3059\u304B\uFF1F"))
return;(await apiFetch("/api/sessions/revoke_others",{method:"POST"})).ok?await Y():showToast("\u64CD\u4F5C\u306B\u5931\u6557\
\u3057\u307E\u3057\u305F","error",!0)});const y=get("session-revoke-all-btn");y&&(y.onclick=async()=>{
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
m.show_header_feedback_button===!0));const h=get("enable-sys-prompt");h&&m&&m.system_prompt&&String(
m.system_prompt).trim()&&(!h.disabled&&!m.default_enable_system_prompt&&!m.use_last_chat_settings&&(h.
checked=!0),G())}).catch(()=>{}),installAdminSidebarDebugObserver(),isAdminSidebarDebugEnabled())try{
nativeConsoleInfo(ADMIN_SIDEBAR_DEBUG_PREFIX,"enabled. Open the browser DevTools Console (F12). Afte\
r reproducing, run copyAdminSidebarDebug() and paste the result.")}catch{}snapshotSidebarHistory("pa\
ge-init"),loadThreads(),loadSkills(),typeof window.loadProjects=="function"&&window.loadProjects(),get(
"send-btn").onclick=()=>{isStopMode?stopGeneration():sendMessage()},get("new-chat-btn").onclick=()=>startNewChat(),
bindUploadButton(),bindThinkingEffortSync(),bindMinimalOptionsEvents();const J=get("vision-model-cha\
nge-btn");J&&(J.onclick=()=>_openVisionModelSelector());const oe=get("compression-format-only");oe&&
(oe.onchange=()=>{const m=oe.checked,h=get("compression-max-size"),y=get("compression-max-dim");h&&(h.
disabled=m),y&&(y.disabled=m);const v=get("compression-size-wrap"),_=get("compression-dim-wrap");v&&
(v.style.opacity=m?"0.4":"1"),_&&(_.style.opacity=m?"0.4":"1")});const Q=l(()=>{const m=get("enable-\
temporary-chat");!m||m.dataset.bound==="1"||(m.dataset.bound="1",m.checked=!!temporaryChatEnabled,m.
onchange=async()=>{const h=temporaryChatEnabled;await applyTemporaryChatSetting(m.checked)||(setTemporaryChatUiState(
h),ensureTemporaryChatHeartbeat(!1))})},"bindTemporaryChatToggle");Q(),document.addEventListener("vi\
sibilitychange",()=>{document.visibilityState==="visible"&&ensureTemporaryChatHeartbeat(!0)}),window.
addEventListener("focus",()=>{ensureTemporaryChatHeartbeat(!0)}),window.addEventListener("beforeunlo\
ad",()=>{stopTemporaryChatHeartbeat(),stopCameraCaptureStream()});const se=get("storage-usage-refres\
h");se&&(se.onclick=()=>loadStorageUsage());let de=null;const ye=l(()=>{const m=new Uint8Array(16);return window.
crypto.getRandomValues(m),Array.from(m,h=>h.toString(16).padStart(2,"0")).join("")},"createAccountTr\
ansferId"),ee=l((m={})=>{const h=get("account-transfer-progress"),y=get("account-transfer-progress-b\
ar"),v=get("account-transfer-progress-percent"),_=get("account-transfer-progress-text"),L=get("accou\
nt-transfer-progress-detail"),A=Math.max(0,Math.min(100,Number(m.progress)||0));if(h&&h.classList.remove(
"hidden"),y&&(y.style.width=`${A}%`),v&&(v.textContent=`${Math.round(A)}%`),_&&(_.textContent=m.message||
"\u51E6\u7406\u72B6\u6CC1\u3092\u78BA\u8A8D\u3057\u3066\u3044\u307E\u3059"),L){const $={queued:"\u9806\u756A\u5F85\u3061",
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
completed:"\u5B8C\u4E86",failed:"\u5931\u6557"};L.textContent=$[m.phase]||"\u51E6\u7406\u72B6\u6CC1\u3092\u78BA\u8A8D\u3057\u3066\u3044\u307E\u3059\u3002"}
const M=get("account-transfer-cancel-btn");M&&M.classList.toggle("hidden",["ready","completed","fail\
ed","cancelled","expired"].includes(m.phase))},"renderAccountTransferProgress"),ue=l(m=>{He&&(He.disabled=
!!m);const h=get("account-import-btn");h&&(h.disabled=!!m);const y=get("account-transfer-cancel-btn");
y&&(y.disabled=!m)},"setAccountTransferControls"),re=l((m={})=>{const h=get("account-export-ready"),
y=get("account-export-ready-text"),v=get("account-export-expiry"),_=get("account-export-download-btn"),
L=!!(m.available&&m.download_url);if(h&&h.classList.toggle("hidden",!L),!L){_&&_.removeAttribute("hr\
ef");return}const A=Math.max(0,Number(m.size_bytes)||0),M=A>=1024*1024*1024?`${(A/(1024*1024*1024)).
toFixed(2)} GB`:`${(A/(1024*1024)).toFixed(1)} MB`;if(y){const $=Number(m.unreadable_count)>0?`\uFF08\u8AAD\u53D6\u4E0D\u80FD\
 ${Number(m.unreadable_count)}\u4EF6\u3092\u5FA9\u65E7\u7528\u3068\u3057\u3066\u53CE\u9332\uFF09`:"";
y.textContent=`\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8ZIP\u3092\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9\u3067\u304D\u307E\u3059\uFF1A${M}${$}`}
if(v){const $=m.expires_at?new Date(m.expires_at):null;v.textContent=$&&!Number.isNaN($.getTime())?`\
\u4FDD\u5B58\u671F\u9650\uFF1A${$.toLocaleString()}\uFF08\u671F\u9650\u5F8C\u306B\u81EA\u52D5\u524A\u9664\uFF09`:
"\u5B8C\u6210\u304B\u30891\u6642\u9593\u5F8C\u306B\u81EA\u52D5\u524A\u9664\u3055\u308C\u307E\u3059\u3002"}
_&&(_.href=m.download_url)},"renderAccountExportAvailability"),$e=l(async m=>{for(;de===m&&!m.stopped;){
try{const h=await apiFetch(`/api/account/transfer/${m.id}`,manualSpinnerRequestOptions({cache:"no-st\
ore"})),y=await h.json().catch(()=>({}));if(h.ok&&(y.state!=="pending"&&ee(y),["ready","completed","\
failed","cancelled","expired"].includes(y.state)))return y}catch{}await new Promise(h=>setTimeout(h,
700))}return null},"pollAccountTransfer"),_e=l((m,h,y=!0)=>{h&&(ee(h),re(h),y&&h.state==="ready"?showToast(
h.message||"\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8ZIP\u306E\u6E96\u5099\u304C\u5B8C\u4E86\u3057\u307E\u3057\u305F",
Number(h.unreadable_count)>0?"warning":"success",Number(h.unreadable_count)>0):y&&h.state==="failed"&&
showToast(h.message||"\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0),De(m))},"handleFinishedAccountExport"),he=l(async()=>{try{const m=await apiFetch("/api/a\
ccount/export/latest",manualSpinnerRequestOptions({cache:"no-store"})),h=await m.json().catch(()=>({}));
if(!m.ok)return;if(re(h),h.state==="ready"){ee(h);return}if(["failed","cancelled","expired"].includes(
h.state)){ee(h);return}if(!["queued","running","cancelling"].includes(h.state)||!h.job_id||de&&de.id===
h.job_id||de)return;const y={id:h.job_id,type:"export",stopped:!1,restored:!0};de=y,ue(!0),ee(h);const v=await $e(
y);v&&_e(y,v,!0)}catch{}},"refreshLatestAccountExport"),De=l(m=>{de===m&&(de=null),m.stopped=!0,ue(!1)},
"finishAccountTransfer"),Oe=get("account-transfer-cancel-btn");Oe&&(Oe.onclick=async()=>{const m=de;
if(!(!m||m.stopped)){m.cancelRequested=!0,Oe.disabled=!0,ee({progress:0,phase:"cancelling",message:"\
\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u3066\u3044\u307E\u3059"});try{await apiFetch(`/api/account/tra\
nsfer/${m.id}/cancel`,manualSpinnerRequestOptions({method:"POST"}))}catch{}m.controller&&m.controller.
abort(),ee({progress:0,phase:"cancelled",message:"\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F"}),
m.type==="export"&&re({available:!1}),De(m),showToast("\u51E6\u7406\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F",
"info")}});const He=get("account-export-btn");He&&(He.onclick=async()=>{if(de)return;const m={id:ye(),
type:"export",stopped:!1};de=m,ue(!0),re({available:!1}),ee({progress:0,phase:"queued",message:"\u30A8\u30AF\u30B9\u30DD\
\u30FC\u30C8\u3092\u53D7\u3051\u4ED8\u3051\u3066\u3044\u307E\u3059"});try{const h=await apiFetch("/a\
pi/account/export",manualSpinnerRequestOptions({method:"POST",headers:{"Content-Type":"application/j\
son"},body:JSON.stringify({job_id:m.id}),keepalive:!0})),y=await h.json().catch(()=>({}));if(h.status===
409&&y.error==="export_in_progress"&&y.job_id)m.id=y.job_id;else if(!h.ok)throw new Error(y.error===
"rate_limit"?"\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8\u56DE\u6570\u306E\u4E0A\u9650\u306B\u9054\u3057\u307E\u3057\u305F":
y.error||"\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8\u3092\u958B\u59CB\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F");
ee({progress:0,phase:"queued",message:"\u30D0\u30C3\u30AF\u30B0\u30E9\u30A6\u30F3\u30C9\u3067\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8\u3057\u3066\u3044\u307E\u3059"});
const v=await $e(m);!m.cancelRequested&&v&&_e(m,v,!0)}catch(h){const y=h&&h.message?h.message:"\u30A8\u30AF\u30B9\u30DD\u30FC\
\u30C8\u3092\u958B\u59CB\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F";ee({progress:0,phase:"fail\
ed",message:y}),showToast(y,"error",!0),De(m)}});const tt=get("account-export-download-btn");tt&&tt.
addEventListener("click",async m=>{const h=tt.getAttribute("href");if(!(!h||h==="#")){m.preventDefault();
try{const y=await apiFetch("/api/account/export/latest",manualSpinnerRequestOptions({cache:"no-store"})),
v=await y.json().catch(()=>({}));y.ok&&v.available&&v.download_url?(tt.href=v.download_url,window.location.
assign(v.download_url)):(re(v),ee(v),showToast("\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8ZIP\u3092\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9\u3067\u304D\u307E\u305B\u3093\u3002\u6700\u65B0\u306E\u72B6\u614B\u3092\u78BA\u8A8D\u3057\u3066\u304F\u3060\u3055\u3044\u3002",
"warning",!0),he())}catch{window.location.assign(h)}}}),ue(!1),he();const me=get("import-files-grid"),
ve=get("import-files-info"),Ie=get("import-files-summary"),Ue=l(m=>{const h=Math.max(0,Number(m)||0);
return h>=1024*1024*1024?`${(h/(1024*1024*1024)).toFixed(2)} GB`:h>=1024*1024?`${(h/(1024*1024)).toFixed(
1)} MB`:h>=1024?`${Math.round(h/1024)} KB`:`${h} B`},"importFormatBytes");let Me=null;const pe=l(()=>{
if(!Me)return;const m=Me.files,h=Me.selection;let y=0;m.forEach(L=>{h.has(L.archive_path)&&(y+=Number(
L.size_bytes)||0)});const v=Number(Me.available_bytes)||0,_=y>v;Ie&&(Ie.textContent=`\u9078\u629E\u4E2D: ${Ue(
y)} / \u5229\u7528\u53EF\u80FD: ${Ue(v)}${_?" \uFF08\u5BB9\u91CF\u8D85\u904E\uFF09":""}`,Ie.classList.
toggle("text-red-300",_)),ve&&(ve.textContent=`${m.length} files`)},"updateImportFileSelectionUi"),vt=l(
()=>{if(!me||!Me)return;me.innerHTML="";const m=Me.files;if(!m.length){me.innerHTML='<div class="tex\
t-xs text-gray-500">\u30A4\u30F3\u30DD\u30FC\u30C8\u53EF\u80FD\u306A\u30D5\u30A1\u30A4\u30EB\u304C\u3042\u308A\u307E\u305B\u3093\u3002</div>',
pe();return}m.forEach(h=>{const y=document.createElement("label"),v=Me.selection.has(h.archive_path);
y.className=`relative bg-gray-800 border rounded flex items-center gap-2 p-2 cursor-pointer transiti\
on hover:border-blue-500 ${v?"border-blue-500":"border-gray-600"}`,y.innerHTML=`<input type="checkbo\
x" class="import-file-check accent-blue-500 w-4 h-4 shrink-0"${v?" checked":""}><div class="min-w-0 \
flex-1"><div class="text-xs text-gray-200 truncate" title="${escapeHtml(h.display_name)}">${escapeHtml(
h.display_name)}</div><div class="text-[10px] text-gray-500">${Ue(h.size_bytes)}</div></div>`;const _=y.
querySelector(".import-file-check");_.addEventListener("change",()=>{_.checked?Me.selection.add(h.archive_path):
Me.selection.delete(h.archive_path),y.classList.toggle("border-blue-500",_.checked),y.classList.toggle(
"border-gray-600",!_.checked),pe()}),me.appendChild(y)}),pe()},"renderImportFileItems"),Be=l(m=>new Promise(
h=>{if(Me={files:m.files||[],selection:new Set((m.files||[]).map(y=>y.archive_path)),available_bytes:m.
available_bytes,resolve:h},vt(),!get("import-files-modal")){h(null);return}showModal("import-files-m\
odal")}),"showImportFileSelection"),st=l(m=>{if(hideModal("import-files-modal"),Me){const h=Me.resolve;
Me=null,h(m)}},"closeImportFileSelection"),ze=get("import-files-close");ze&&(ze.onclick=()=>st(null));
const pt=get("import-files-cancel");pt&&(pt.onclick=()=>st(null));const xt=get("import-files-confirm");
xt&&(xt.onclick=()=>{if(!Me)return;const m=Array.from(Me.selection);st(m.length?m.join(","):"__none_\
_")});const Pt=get("import-files-select-all");Pt&&(Pt.onclick=()=>{Me&&(Me.files.forEach(m=>Me.selection.
add(m.archive_path)),vt())});const Ke=get("import-files-none");Ke&&(Ke.onclick=()=>{Me&&(Me.selection.
clear(),vt())});const At={system_prompt:"\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8",system_prompt_enabled:"\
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
Ge=l(m=>{if(m===!0)return"ON";if(m===!1)return"OFF";if(m==null||m==="")return"\u672A\u8A2D\u5B9A";const h=String(
m);return h.length>60?h.slice(0,60)+"\u2026":h},"formatAccountSettingValue");let yt=null;const ut=l(
m=>{if(yt){const h=yt;yt=null,hideModal("settings-confirmation-modal"),h(m)}},"resolveSettingsImport\
Confirmation"),wt=l(m=>new Promise(h=>{if(!get("settings-confirmation-modal")){h(!0);return}yt=h;const v=Array.
isArray(m&&m.settings_changes)?m.settings_changes:[],_=get("settings-confirmation-list");_&&(v.length?
_.innerHTML=v.map(A=>{const M=At[A.field]||A.field,$=Ge(A.current),B=Ge(A.incoming);return`<div clas\
s="rounded border border-gray-700 bg-gray-800/60 p-2">
                                <div class="text-xs font-bold text-gray-100">${escapeHtml(M)}</div>
                                <div class="text-[11px] text-gray-400 mt-1">\u73FE\u5728: ${escapeHtml(
$)}</div>
                                <div class="text-[11px] text-emerald-300">\u2192 ${escapeHtml(B)}</d\
iv>
                            </div>`}).join(""):_.innerHTML='<div class="text-xs text-gray-400">\u5909\u66F4\u3055\u308C\u308B\
\u8A2D\u5B9A\u306F\u3042\u308A\u307E\u305B\u3093\u3067\u3057\u305F\u3002</div>');const L=get("settin\
gs-confirmation-count");L&&(L.textContent=`${v.length}\u4EF6\u306E\u8A2D\u5B9A\u304C\u5909\u66F4\u3055\u308C\u307E\u3059`),
showModal("settings-confirmation-modal")}),"showSettingsImportConfirmation"),It=get("settings-confir\
mation-modal");It&&It.addEventListener("click",m=>{m.target===It&&ut(!1)});const kt=get("settings-co\
nfirmation-close");kt&&(kt.onclick=()=>ut(!1));const jt=get("settings-confirmation-cancel");jt&&(jt.
onclick=()=>ut(!1));const Kt=get("settings-confirmation-confirm");Kt&&(Kt.onclick=()=>ut(!0));const Bt=get(
"account-import-btn"),Et=get("account-import-inplace"),Xt=get("account-import-inplace-warning");if(Et&&
Xt){const m=l(()=>Xt.classList.toggle("hidden",!Et.checked),"syncInplaceWarn");Et.addEventListener("\
change",m),m()}Bt&&(Bt.onclick=async()=>{const m=get("account-import-file"),h=m&&m.files?m.files[0]:
null,y=get("account-import-categories"),v=y?Array.from(y.querySelectorAll('input[type="checkbox"]:ch\
ecked')).map(X=>X.value):[],_=get("account-import-inplace"),L=!!(_&&_.checked),A=get("account-import\
-settings-bypass"),M=!!(A&&A.checked);let $=!1;if(!h){showToast("\u30A4\u30F3\u30DD\u30FC\u30C8\u3059\u308BZIP\u30D5\u30A1\u30A4\u30EB\u3092\u9078\u629E\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}if(!v.length){showToast("\u30A4\u30F3\u30DD\u30FC\u30C8\u3059\u308B\u30C7\u30FC\u30BF\u30921\u3064\u4EE5\u4E0A\u9078\u629E\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}const B=y?Array.from(y.querySelectorAll('input[type="checkbox"]:checked')).map(X=>(X.
closest("label")&&X.closest("label").textContent||X.value).trim()):v;if(!confirm(`\u6B21\u306E\u30C7\u30FC\u30BF\u3092\u30A4\u30F3\u30DD\u30FC\u30C8\u3057\u307E\u3059\u3002\u65E2\u5B58\u30C7\
\u30FC\u30BF\u306F\u524A\u9664\u3055\u308C\u307E\u305B\u3093\u3002\u3059\u3067\u306B\u540C\u3058\u5185\u5BB9\u306E\u30C7\u30FC\u30BF\u304C\u3042\u308B\u5834\u5408\u306F\u30B9\u30AD\u30C3\u30D7\u3055\u308C\u307E\u3059\u3002

${B.join("\u3001")}${L?`
\u203B\u300C\u5143\u306E\u5834\u6240\u3078\u5FA9\u5143\u300D: \u3053\u306E\u30A2\u30AB\u30A6\u30F3\u30C8\u306E\u540C\u540D\u30D5\u30A1\u30A4\u30EB\u3092\u4E0A\u66F8\u304D\u3057\u307E\u3059`:
""}

\u7D9A\u884C\u3057\u307E\u3059\u304B\uFF1F`))return;const F={id:ye(),type:"import",stopped:!1,controller:new AbortController};
de=F,ue(!0),ee({progress:0,phase:"uploading",message:"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u3092\u6E96\u5099\u3057\u3066\u3044\u307E\u3059"});
const V=get("account-import-result");let te=Promise.resolve(null);try{const K=Math.max(1,Math.ceil(h.
size/10485760)),ie=await apiFetch("/api/account/import/upload/start",manualSpinnerRequestOptions({method:"\
POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({size:h.size}),signal:F.controller.
signal})),Z=await ie.json().catch(()=>({}));if(!ie.ok)throw new Error(Z.error||"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u3092\u958B\u59CB\u3067\u304D\u307E\u305B\u3093");
F.uploadId=Z.upload_id;const fe=Z.chunk_size||10485760;let le=0,ge=0;const be=l(async()=>{for(;;){const Ee=ge++;
if(Ee>=K)return;const we=h.slice(Ee*fe,Math.min(h.size,(Ee+1)*fe)),We=new FormData;We.append("chunk",
we,h.name),We.append("index",String(Ee));const lt=await apiFetch(`/api/account/import/upload/${encodeURIComponent(
F.uploadId)}/chunk`,manualSpinnerRequestOptions({method:"POST",body:We,signal:F.controller.signal})),
$t=await lt.json().catch(()=>({}));if(!lt.ok)throw new Error($t.error||"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
le++,ee({progress:Math.min(35,Math.round(le/K*35)),phase:"uploading",message:`ZIP\u3092\u4E26\u5217\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u3057\u3066\u3044\u307E\u3059\uFF08${le}\
/${K}\uFF09`}),window.ConnectionMonitor&&window.ConnectionMonitor.reportActivity()}},"uploadWorker");
let Pe=!1;window.ConnectionMonitor&&(window.ConnectionMonitor.operationStarted(),Pe=!0);try{await Promise.
all([be(),be(),be()]);const Ee=await apiFetch(`/api/account/import/upload/${encodeURIComponent(F.uploadId)}\
/complete`,manualSpinnerRequestOptions({method:"POST",signal:F.controller.signal})),we=await Ee.json().
catch(()=>({}));if(!Ee.ok)throw new Error(we.error||"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u3092\u5B8C\u4E86\u3067\u304D\u307E\u305B\u3093");
ee({progress:35,phase:"validating",message:"ZIP\u3092\u691C\u8A3C\u3057\u3066\u3044\u307E\u3059"})}finally{
Pe&&window.ConnectionMonitor&&window.ConnectionMonitor.operationEnded()}let Je="",et=!1,ot=0;const St=l(
async()=>{let Ee=!1;const we=l(()=>{Ee||(Ee=!0,setTimeout(()=>{location.reload()},1100))},"scheduleR\
eload");try{const We=await apiFetch(CHAT_CONFIG.urls.handleSettingsQuery,{cache:"no-store"}),lt=await We.
json().catch(()=>null);if(!We.ok||!lt){we();return}cacheUserSettings(lt);const $t=get("settings-moda\
l");if($t&&$t.classList.contains("modal-open"))try{Ne(lt)}catch{}lt.theme_color&&applyThemeColor(lt.
theme_color,!0),Object.prototype.hasOwnProperty.call(lt,"minimal_prompt_mode")&&lt.minimal_prompt_mode?
setMinimalPromptMode(!0):Object.prototype.hasOwnProperty.call(lt,"compact_prompt_mode")&&setCompactPromptMode(
!!lt.compact_prompt_mode)}catch{}we()},"refreshSettingsFormAfterImport"),Ht=l(Ee=>{const we=Ee&&Ee.message||
"\u30A4\u30F3\u30DD\u30FC\u30C8\u304C\u5B8C\u4E86\u3057\u307E\u3057\u305F";V&&(V.textContent=`\u5B8C\u4E86: ${we}`,
V.classList.remove("hidden","text-red-300"),V.classList.add("text-emerald-300")),ee({progress:100,phase:"\
completed",message:we}),showToast("\u9078\u629E\u3057\u305F\u30A2\u30AB\u30A6\u30F3\u30C8\u30C7\u30FC\u30BF\u3092\u30A4\u30F3\u30DD\u30FC\u30C8\u3057\u307E\u3057\u305F",
"success"),v.includes("chats")&&loadThreads(),v.includes("skills")&&loadSkills(),v.includes("project\
s")&&typeof window.loadProjects=="function"&&window.loadProjects(),v.includes("files")&&loadStorageUsage(),
(v.includes("settings")||v.includes("api_credentials"))&&St()},"finishImportSuccess"),Rt=l(async()=>{
try{const we=await(await apiFetch(`/api/account/transfer/${F.id}`,manualSpinnerRequestOptions({cache:"\
no-store"}))).json().catch(()=>null);return we&&we.state?we:null}catch{return null}},"fetchImportSta\
tus"),qt=l(async()=>{const Ee=await Rt();if(!Ee)return{status:"unknown"};if(Ee.state==="completed")return Ht(
Ee),{status:"done"};if(["failed","cancelled","expired"].includes(Ee.state))throw new Error(Ee.message||
"\u30A4\u30F3\u30DD\u30FC\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F");if(Ee.state==="needs_sel\
ection"&&Array.isArray(Ee.files)){const we=await Be({files:Ee.files,available_bytes:Ee.available_bytes});
return we===null?(ee({progress:0,phase:"cancelled",message:"\u30D5\u30A1\u30A4\u30EB\u9078\u629E\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F"}),
F.uploadId&&apiFetch(`/api/account/import/upload/${encodeURIComponent(F.uploadId)}`,manualSpinnerRequestOptions(
{method:"DELETE"})).catch(()=>null),{status:"cancelled"}):(Je=we,{status:"reselect"})}if(Ee.state===
"needs_settings_confirmation"&&Array.isArray(Ee.settings_changes))return await wt({settings_changes:Ee.
settings_changes})?($=!0,{status:"reselect"}):(ee({progress:0,phase:"cancelled",message:"\u8A2D\u5B9A\u306E\u30A4\u30F3\u30DD\u30FC\u30C8\u3092\u30AD\u30E3\
\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F"}),F.uploadId&&apiFetch(`/api/account/import/upload/${encodeURIComponent(
F.uploadId)}`,manualSpinnerRequestOptions({method:"DELETE"})).catch(()=>null),{status:"cancelled"});
if(Ee.state==="running"){const we=await Promise.race([te.catch(()=>null),new Promise(We=>setTimeout(
()=>We(null),6e4))]);if(we&&we.state==="completed")return Ht(we),{status:"done"};throw we&&["failed",
"cancelled","expired"].includes(we.state)?new Error(we.message||"\u30A4\u30F3\u30DD\u30FC\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F"):
new Error("\u30A4\u30F3\u30DD\u30FC\u30C8\u51E6\u7406\u304C\u30B5\u30FC\u30D0\u30FC\u5074\u3067\u7D99\u7D9A\u4E2D\u3067\u3059\u3002\u3057\u3070\u3089\u304F\u3057\u3066\u304B\u3089\u30DA\u30FC\u30B8\u3092\u518D\u8AAD\u307F\u8FBC\u307F\u3057\u3066\u78BA\u8A8D\u3057\u3066\u304F\u3060\u3055\u3044")}
return{status:"unknown"}},"settleUnreadableImport");for(;!et;){F.stopped=!0,await te.catch(()=>null),
F.stopped=!1,te=$e(F);let Ee;try{Ee=await apiFetch("/api/account/import",manualSpinnerRequestOptions(
{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({upload_id:F.uploadId,
categories:v.join(","),job_id:F.id,selected_files:Je,restore_inplace:L,confirm_settings:$||M}),signal:F.
controller.signal}))}catch(Se){if(F.cancelRequested||Se&&Se.name==="AbortError")throw Se;const rt=await qt();
if(rt.status==="done"){et=!0;break}if(rt.status==="cancelled")return;if(rt.status==="reselect")continue;
if(ot<2){ot++;continue}throw new Error("\u30A4\u30F3\u30DD\u30FC\u30C8\u5FDC\u7B54\u3092\u53D6\u5F97\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\u3002\u901A\u4FE1\u74B0\u5883\u3092\u3054\u78BA\u8A8D\u306E\u3046\u3048\u3001\u3082\u3046\u4E00\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044")}
let we=null;try{we=await Ee.json()}catch{we=null}if(we===null){const Se=await qt();if(Se.status==="d\
one"){et=!0;break}if(Se.status==="cancelled")return;if(Se.status==="reselect")continue;if(Ee.ok)throw new Error(
"\u30A4\u30F3\u30DD\u30FC\u30C8\u7D50\u679C\u3092\u78BA\u8A8D\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\u3002\u30DA\u30FC\u30B8\u3092\u518D\u8AAD\u307F\u8FBC\u307F\u3057\u3066\u78BA\u8A8D\u3057\u3066\u304F\u3060\u3055\u3044");
if(ot<2){ot++;continue}throw new Error("\u30A4\u30F3\u30DD\u30FC\u30C8\u5FDC\u7B54\u3092\u53D6\u5F97\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\u3002\u901A\u4FE1\u74B0\u5883\u3092\u3054\u78BA\u8A8D\u306E\u3046\u3048\u3001\u3082\u3046\u4E00\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044")}
if(!Ee.ok&&we.error==="storage_limit_files"&&we.files){const Se=await Be(we);if(Se===null){ee({progress:0,
phase:"cancelled",message:"\u30D5\u30A1\u30A4\u30EB\u9078\u629E\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F"}),
F.uploadId&&apiFetch(`/api/account/import/upload/${encodeURIComponent(F.uploadId)}`,manualSpinnerRequestOptions(
{method:"DELETE"})).catch(()=>null);return}Je=Se;continue}if(we&&we.status==="settings_confirmation"&&
Array.isArray(we.settings_changes)){if(!await wt(we)){ee({progress:0,phase:"cancelled",message:"\u8A2D\u5B9A\u306E\u30A4\
\u30F3\u30DD\u30FC\u30C8\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F"}),F.uploadId&&
apiFetch(`/api/account/import/upload/${encodeURIComponent(F.uploadId)}`,manualSpinnerRequestOptions(
{method:"DELETE"})).catch(()=>null);return}$=!0;continue}if(!Ee.ok)throw new Error(we.error||"\u30A4\u30F3\u30DD\u30FC\u30C8\u306B\
\u5931\u6557\u3057\u307E\u3057\u305F");const We=we.imported||{},lt=[`\u8A2D\u5B9A ${We.settings||0}\u4EF6`,
`API\u8A8D\u8A3C ${We.api_credentials||0}\u4EF6`,`\u30C1\u30E3\u30C3\u30C8 ${We.chats||0}\u4EF6`,`Sk\
ill ${We.skills||0}\u4EF6`,`\u30D5\u30A1\u30A4\u30EB ${We.files||0}\u4EF6`,`\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF ${We.
feedback||0}\u4EF6`,`\u8A3A\u65AD\u30C7\u30FC\u30BF ${We.diagnostics||0}\u4EF6`].join(" / "),$t=we.duplicates||
{},Ut={chats:"\u30C1\u30E3\u30C3\u30C8",skills:"Skill",files:"\u30D5\u30A1\u30A4\u30EB",feedback:"\u30D5\u30A3\
\u30FC\u30C9\u30D0\u30C3\u30AF",diagnostics:"\u8A3A\u65AD\u30C7\u30FC\u30BF"},sn=[];for(const Se of Object.
keys(Ut)){const rt=Number($t[Se])||0;rt>0&&sn.push(`${Ut[Se]} ${rt}\u4EF6`)}const Te=sn.length?`\uFF08\u91CD\u8907\u3092\
\u30B9\u30AD\u30C3\u30D7: ${sn.join("\u3001")}\uFF09`:"";V&&(V.textContent=`\u5B8C\u4E86: ${lt}${Te}`,
V.classList.remove("hidden","text-red-300"),V.classList.add("text-emerald-300")),ee({progress:100,phase:"\
completed",message:"\u30A4\u30F3\u30DD\u30FC\u30C8\u304C\u5B8C\u4E86\u3057\u307E\u3057\u305F"}),showToast(
"\u9078\u629E\u3057\u305F\u30A2\u30AB\u30A6\u30F3\u30C8\u30C7\u30FC\u30BF\u3092\u30A4\u30F3\u30DD\u30FC\u30C8\u3057\u307E\u3057\u305F",
"success"),v.includes("chats")&&loadThreads(),v.includes("skills")&&loadSkills(),v.includes("project\
s")&&typeof window.loadProjects=="function"&&window.loadProjects(),v.includes("files")&&loadStorageUsage(),
(v.includes("settings")||v.includes("api_credentials"))&&St(),et=!0}}catch(X){if(F.uploadId&&apiFetch(
`/api/account/import/upload/${encodeURIComponent(F.uploadId)}`,manualSpinnerRequestOptions({method:"\
DELETE"})).catch(()=>null),F.cancelRequested||X&&X.name==="AbortError")return;const K=X&&X.message?X.
message:"",ie=K==="storage_limit_exceeded"?"\u30B9\u30C8\u30EC\u30FC\u30B8\u4E0A\u9650\u3092\u8D85\u3048\u308B\u305F\u3081\u30A4\u30F3\u30DD\u30FC\u30C8\u3067\u304D\u307E\u305B\u3093":
K||"\u30A4\u30F3\u30DD\u30FC\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F";ee({progress:0,phase:"\
failed",message:ie}),V&&(V.textContent=ie,V.classList.remove("hidden","text-emerald-300"),V.classList.
add("text-red-300")),showToast(ie,"error",!0)}finally{F.stopped=!0,await te.catch(()=>null),De(F)}});
const Ot=get("account-dedupe-btn"),Nt=get("account-dedupe-result"),Ft=l((m,h=!1)=>{Nt&&(Nt.textContent=
m,Nt.classList.remove("hidden"),Nt.classList.toggle("text-red-300",!!h),Nt.classList.toggle("text-em\
erald-300",!h))},"showDedupeResult");Ot&&(Ot.onclick=async()=>{const m=l(async()=>{const h=await apiFetch(
"/api/account/dedupe/preview",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(
{})}),y=await h.json().catch(()=>null);if(!h.ok||!y)throw new Error(y&&y.error||"\u91CD\u8907\u30C7\u30FC\u30BF\u3092\u78BA\u8A8D\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F");
if(!y.has_duplicates){Ft("\u91CD\u8907\u30C7\u30FC\u30BF\u306F\u898B\u3064\u304B\u308A\u307E\u305B\u3093\u3067\u3057\u305F");
return}const v=[],_={chats:"\u30C1\u30E3\u30C3\u30C8",skills:"Skill",files:"\u30D5\u30A1\u30A4\u30EB",
feedback:"\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF",diagnostics:"\u8A3A\u65AD\u30C7\u30FC\u30BF"};
for(const F of["chats","skills","files","feedback","diagnostics"]){const V=Number(y.duplicates&&y.duplicates[F])||
0;V>0&&v.push(`${_[F]} ${V}\u4EF6`)}const L=Number(y.kept_referenced_files)>0?`
\u203B\u30C1\u30E3\u30C3\u30C8\u304B\u3089\u53C2\u7167\u3055\u308C\u3066\u3044\u308B\u305F\u3081\u3001\u30D5\u30A1\u30A4\u30EB ${y.
kept_referenced_files}\u4EF6\u306F\u524A\u9664\u305B\u305A\u6B8B\u3057\u307E\u3059\u3002`:"";if(!confirm(
`\u91CD\u8907\u30C7\u30FC\u30BF\u304C ${y.total}\u4EF6 \u898B\u3064\u304B\u308A\u307E\u3057\u305F\u3002

${v.join("\u3001")}${L}

\u540C\u3058\u5185\u5BB9\u306E\u30C7\u30FC\u30BF\u306F\u6700\u3082\u53E4\u30441\u4EF6\u3092\u6B8B\u3057\u3066\u524A\u9664\u3057\u307E\u3059\u3002\u7D9A\u884C\u3057\u307E\u3059\u304B\uFF1F`))
return;const A=await apiFetch("/api/account/dedupe/execute",{method:"POST",headers:{"Content-Type":"\
application/json"},body:JSON.stringify({})}),M=await A.json().catch(()=>null);if(!A.ok||!M)throw new Error(
M&&M.error||"\u91CD\u8907\u30C7\u30FC\u30BF\u306E\u4FEE\u5FA9\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
const $=[];for(const F of["chats","skills","files","feedback","diagnostics"]){const V=Number(M.removed&&
M.removed[F])||0;V>0&&$.push(`${_[F]} ${V}\u4EF6`)}const B=Number(M.kept_referenced_files)>0?`\uFF08\u53C2\u7167\u306E\u305F\u3081\
\u6B8B\u3057\u305F\u30D5\u30A1\u30A4\u30EB ${M.kept_referenced_files}\u4EF6\uFF09`:"";Ft(`\u91CD\u8907\u30C7\u30FC\u30BF\u3092\u4FEE\u5FA9\u3057\u307E\
\u3057\u305F: ${$.join("\u3001")||"0\u4EF6"}${B}`),loadThreads(),loadSkills(),loadStorageUsage()},"r\
un");if(!Ot.disabled){Ot.disabled=!0,Ft("\u91CD\u8907\u30C7\u30FC\u30BF\u3092\u78BA\u8A8D\u3057\u3066\u3044\u307E\u3059...");
try{await m()}catch(h){Ft(h&&h.message||"\u91CD\u8907\u30C7\u30FC\u30BF\u306E\u4FEE\u5FA9\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
!0)}finally{Ot.disabled=!1}}});const Yt=get("site-cache-usage-refresh");Yt&&(Yt.onclick=()=>loadSiteCacheUsage());
const Wt=get("clear-site-cache-btn");Wt&&(Wt.onclick=async()=>{confirm(`\u30B5\u30A4\u30C8\u30AD\u30E3\u30C3\u30B7\u30E5\u3092\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F
Cookie \u306F\u524A\u9664\u3055\u308C\u307E\u305B\u3093\u3002`)&&await clearSiteCacheAndReload(Wt)});
const ne=get("enc-scan-result"),xe=l(async(m=null)=>{ne&&(ne.textContent="\u30B9\u30AD\u30E3\u30F3\u4E2D...");
let h="/api/encryption_scan";m&&(h+=`?thread_id=${encodeURIComponent(m)}`);try{const y=await apiFetch(
h,{cache:"no-store"}),v=await y.json();if(!y.ok){ne&&(ne.textContent=v.error||"\u5931\u6557\u3057\u307E\u3057\u305F");
return}const _=v.total||0,L=v.encrypted||0,A=v.unencrypted||0;let M=`Total: ${_} / Encrypted: ${L} /\
 Plain: ${A}`;if(v.samples&&v.samples.length){const $=v.samples.slice(0,8).map(B=>{const F=B.timestamp?
new Date(B.timestamp).toLocaleString():"";return`#${B.id} (${B.role||""}) ${F}`}).join(" / ");M+=`<d\
iv class="text-[10px] text-gray-400 mt-1">\u4F8B: ${$}</div>`}ne&&(ne.innerHTML=M)}catch{ne&&(ne.textContent=
"\u5931\u6557\u3057\u307E\u3057\u305F")}},"runEncScan"),Fe=get("enc-scan-all");Fe&&(Fe.onclick=()=>xe(
null));const qe=get("enc-scan-thread");qe&&(qe.onclick=()=>currentThreadId?xe(currentThreadId):showToast(
"\u30B9\u30EC\u30C3\u30C9\u304C\u3042\u308A\u307E\u305B\u3093","error",!0));const it=get("admin-enc-\
list");let ke=null,je=!1;const Xe=l(m=>!m||!m.length?null:m.some(h=>!!h.is_encrypted),"computeThread\
EncryptedFromMessages"),mt=l(()=>{ke=Xe(allMessages)},"refreshCurrentThreadEncStateFromMessages"),Ye=l(
async(m,h,{confirmPrompt:y=!0,reloadCurrent:v=!0}={})=>{if(!m)return showToast("\u30C1\u30E3\u30C3\u30C8\u304C\u3042\u308A\u307E\u305B\u3093",
"error",!0),!1;const _=h?"\u518D\u6697\u53F7\u5316":"\u5FA9\u53F7\u5316";if(y&&!confirm(`\u3053\u306E\u30C1\u30E3\u30C3\u30C8\u3092${_}\
\u3057\u307E\u3059\u304B\uFF1F`))return!1;je=!0;try{const L=await apiFetch(`/api/admin/threads/${encodeURIComponent(
m)}/encryption`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({enable:h})}),
A=await L.json().catch(()=>({}));return L.ok?(showToast(`${_}\u3057\u307E\u3057\u305F\uFF08${A.changed||
0}\u4EF6\u3092\u5909\u63DB\uFF09`,"success"),ke=!!h,v&&currentThreadId&&String(currentThreadId)===String(
m)&&await loadMessages(currentThreadId,{preserveDraft:!0,silent:!0,skipHistory:!0}),it&&await ft(),!0):
(showToast(A.error||`${_}\u306B\u5931\u6557\u3057\u307E\u3057\u305F`,"error",!0),!1)}catch{return showToast(
`${_}\u306B\u5931\u6557\u3057\u307E\u3057\u305F`,"error",!0),!1}finally{je=!1}},"setAdminThreadEncry\
ption"),Qe=l(m=>{if(!it)return;const h=m.threads||[];if(!h.length){it.innerHTML='<div class="text-[1\
1px] text-gray-400">\u30C1\u30E3\u30C3\u30C8\u304C\u3042\u308A\u307E\u305B\u3093\u3002</div>';return}
it.innerHTML=h.map(y=>{const v=y.encrypted_count>0?"enc":"plain",_=v==="enc"?"\u5FA9\u53F7\u5316":"\u518D\
\u6697\u53F7\u5316",L=v==="enc"?"bg-amber-600 hover:bg-amber-500":"bg-cyan-700 hover:bg-cyan-600",A=y.
updated_at?new Date(y.updated_at).toLocaleString():"",M=escapeHtml(String(y.thread_id)),$=currentThreadId&&
String(currentThreadId)===String(y.thread_id);return`<div class="flex items-center gap-2 bg-gray-800\
/60 border border-gray-700 rounded p-2">
                        <div class="flex-1 min-w-0">
                            <div class="font-bold text-gray-200 truncate" title="${escapeHtml(y.title||
"")}">${escapeHtml(y.title||"(\u7121\u984C)")}${$?' <span class="text-[10px] text-cyan-300 font-norm\
al">\uFF08\u8868\u793A\u4E2D\uFF09</span>':""}</div>
                            <div class="text-[10px] text-gray-500">${A} / \u30E1\u30C3\u30BB\u30FC\u30B8: ${y.
message_count} / \u6697\u53F7\u5316: ${y.encrypted_count}</div>
                        </div>
                        <button type="button" class="admin-enc-open bg-gray-700 hover:bg-gray-600 te\
xt-white px-2 py-1 rounded shrink-0" data-id="${M}" title="\u3053\u306E\u30C1\u30E3\u30C3\u30C8\u3092\u958B\u304F"><i class="fas fa-external-link\
-alt mr-1"></i>\u958B\u304F</button>
                        <button type="button" class="admin-enc-toggle ${L} text-white px-2 py-1 roun\
ded shrink-0" data-id="${M}" data-enable="${v==="enc"?"0":"1"}" data-progress-expected-slow="true">${_}\
</button>
                    </div>`}).join("")},"renderAdminEncThreads"),ft=l(async()=>{if(it){it.innerHTML=
'<div class="text-[11px] text-gray-400"><i class="fas fa-spinner fa-spin mr-1"></i>\u8AAD\u307F\u8FBC\u307F\u4E2D...</div>';
try{const m=await apiFetch("/api/admin/threads",{cache:"no-store"}),h=await m.json().catch(()=>({}));
if(!m.ok){it.innerHTML=`<div class="text-[11px] text-red-400">${escapeHtml(h.error||"\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F")}\
</div>`;return}if(Qe(h),currentThreadId&&Array.isArray(h.threads)){const y=h.threads.find(v=>String(
v.thread_id)===String(currentThreadId));y&&(ke=!!y.encrypted)}}catch{it.innerHTML='<div class="text-\
[11px] text-red-400">\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F</div>'}}},"l\
oadAdminEncThreads");get("admin-enc-load")&&(get("admin-enc-load").onclick=()=>ft()),window.__loadAdminEncThreads=
ft,window.__refreshAdminThreadEncState=mt,window.__setAdminThreadEncryption=Ye;const Ct=get("encrypt\
ion-status-admin-toggle");Ct&&Ct.addEventListener("click",m=>{m.preventDefault(),typeof toggleThreadEncryptionFromModal==
"function"&&toggleThreadEncryptionFromModal()}),it&&(it.onclick=async m=>{const h=m.target.closest("\
.admin-enc-open");if(h){m.preventDefault();const M=h.getAttribute("data-id");if(!M)return;typeof ct==
"function"?ct():typeof hideModal=="function"&&hideModal("settings-modal");try{await loadMessages(M)}catch{
showToast("\u30C1\u30E3\u30C3\u30C8\u3092\u958B\u3051\u307E\u305B\u3093\u3067\u3057\u305F","error",!0)}
return}const y=m.target.closest(".admin-enc-toggle");if(!y||je)return;const v=y.getAttribute("data-i\
d"),_=y.getAttribute("data-enable")==="1";if(!confirm(`\u3053\u306E\u30C1\u30E3\u30C3\u30C8\u3092${_?
"\u518D\u6697\u53F7\u5316":"\u5FA9\u53F7\u5316"}\u3057\u307E\u3059\u304B\uFF1F`))return;y.disabled=!0;
const A=y.textContent;y.textContent="\u51E6\u7406\u4E2D...";try{await Ye(v,_,{confirmPrompt:!1,reloadCurrent:!0})}finally{
y.disabled=!1,y.textContent=A,await ft()}}),get("file-input").onchange=m=>{const h=Array.from(m.target.
files||[]);m.target.value="",h.length&&handleFiles(h)},get("photo-input")&&(get("photo-input").onchange=
m=>{const h=Array.from(m.target.files||[]);m.target.value="",h.length&&handleFiles(h)});const xn=l(m=>{
const h=get("ban-appeal-list");if(h){if(!m||!m.length){h.innerHTML='<div class="text-[11px] text-gra\
y-500">\u73FE\u5728\u3001\u7533\u3057\u7ACB\u3066\u306F\u3042\u308A\u307E\u305B\u3093\u3002</div>';return}
h.innerHTML=m.map(y=>{const v=y.status||"new",_=y.admin_read_at?'<span class="text-[10px] text-gray-\
500 ml-2">\u65E2\u8AAD</span>':'<span class="text-[10px] text-yellow-300 ml-2">\u672A\u8AAD</span>',
L=y.created_at?new Date(y.created_at).toLocaleString():"",A=y.replied_at?new Date(y.replied_at).toLocaleString():
"",M=y.admin_reply||"";return`
                        <div class="border border-gray-700/70 rounded p-2 bg-gray-900/60" data-appea\
l-id="${y.id}">
                            <div class="flex items-center justify-between">
                                <div class="text-xs text-blue-200 font-bold">${escapeHtml(y.username||
"")}${_}</div>
                                <div class="text-[10px] text-gray-500">${escapeHtml(L)}</div>
                            </div>
                            <div class="text-[11px] text-gray-400 mt-1">Status: ${escapeHtml(v)}</di\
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
A)}</div>`:""}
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
                    `}).join("")}},"renderBanAppeals"),kn=l(async(m=!1)=>{if(!isAdminUser)return;const h=get(
"ban-appeal-count");if(h)try{const y=await apiFetch("/api/ban/appeals/summary",{cache:"no-store"});if(!y.
ok)return;const _=(await y.json()).unread_count||0;h.textContent=String(_),m&&_>0&&showToast(`BAN\u7570\u8B70\u7533\
\u3057\u7ACB\u3066\u304C${_}\u4EF6\u3042\u308A\u307E\u3059\u3002`,"success")}catch{}},"refreshBanApp\
ealSummary"),on=l(async()=>{if(!isAdminUser)return;const m=get("ban-appeal-list");if(m){m.innerHTML=
'<div class="text-[11px] text-gray-500">\u8AAD\u307F\u8FBC\u307F\u4E2D...</div>';try{const h=await apiFetch(
"/api/ban/appeals?limit=80",{cache:"no-store"});if(!h.ok)return;const y=await h.json();xn(y.items||[]),
await kn(!1)}catch{}}},"loadBanAppeals"),rn=l(async(m=null)=>{if(!isAdminUser)return;const h=m?{ids:m}:
{all:!0};try{(await apiFetch("/api/ban/appeals/mark_read",{method:"POST",headers:{"Content-Type":"ap\
plication/json"},body:JSON.stringify(h)})).ok&&await on()}catch{}},"markBanAppealsRead"),On=l(async m=>{
if(isAdminUser)try{(await apiFetch("/api/ban/appeals/update",{method:"POST",headers:{"Content-Type":"\
application/json"},body:JSON.stringify(m)})).ok&&await on()}catch{}},"updateBanAppealStatus"),Ze=l(()=>{
const m=get("tab-general");if(!m||get("temp-chat-settings-card"))return;const h=document.createElement(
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
                `,m.appendChild(h)},"ensureTemporaryChatSettingsCard"),Ve=l(()=>{const m=get("set-st\
t-model");if(!m||get("set-llm-transcribe-prompt"))return;const h=m.closest(".space-y-2");if(!h)return;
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
                `,h.appendChild(y);const v=get("reset-llm-transcribe-prompt");v&&(v.onclick=()=>{const _=get(
"set-llm-transcribe-prompt");_&&(_.value=""),showToast("LLM\u6587\u5B57\u8D77\u3053\u3057\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u65E2\u5B9A\u5024\u306B\u623B\u3057\u307E\u3057\u305F\uFF08\u4FDD\u5B58\u3057\u3066\u304F\u3060\u3055\u3044\uFF09",
"success")})},"ensureLlmTranscribePromptSettingsUi"),gt=[{key:"python",label:"Python \u5B9F\u884C\u6848\u5185"},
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
n Model\u6307\u793A\u6587\uFF09"},{key:"nano_banana_segmentation",label:"Nano Banana 3 \u7269\u4F53\u30BB\u30B0\u30E1\u30F3\u30C6\u30FC\u30B7\u30E7\u30F3"},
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
(m,h=!1)=>{const y=h?"w-full h-14 bg-gray-950 border border-gray-700 rounded p-2 text-[11px] text-gr\
ay-200":"w-full h-20 bg-gray-950 border border-gray-700 rounded p-2 text-xs text-gray-200";return gt.
map(v=>{const _=v.barLocked===!0,L=v.barLabel||"MCP",A=_?`<div class="text-[10px] text-cyan-300/70 m\
t-1">\u3053\u306E\u9805\u76EE\u306E\u30AA\u30F3\u30FB\u30AA\u30D5\u306F\u30D7\u30ED\u30F3\u30D7\u30C8\u30D0\u30FC\u306E${L}\
\u30B9\u30A4\u30C3\u30C1\u306B\u9023\u52D5\u3057\u307E\u3059\uFF08\u30AA\u30D5\u6642\u306F\u6848\u5185\u6587\u306E\u6CE8\u5165\u3068\u30C4\u30FC\u30EB\u4ED8\u4E0E\u81EA\u4F53\u304C\u7121\u52B9\uFF09\u3002\u6587\u9762\u306F\u7DE8\u96C6\u3067\u304D\u307E\u3059\u3002</div>`:
"",M=_?`<input type="checkbox" id="${m}-auto-sys-${v.key}-enabled" class="accent-yellow-500 w-3 h-3"\
 disabled>`:`<input type="checkbox" id="${m}-auto-sys-${v.key}-enabled" class="accent-yellow-500 w-3\
 h-3">`;return`
                    <div class="rounded border border-gray-700 p-2 bg-gray-950/40">
                        <div class="flex items-center justify-between mb-1">
                            <div class="text-[11px] text-gray-300">${v.label}</div>
                            <label class="flex items-center gap-1 text-[10px] text-gray-500" ${_?`ti\
tle="\u30D7\u30ED\u30F3\u30D7\u30C8\u30D0\u30FC\u306E${L}\u30B9\u30A4\u30C3\u30C1\u306B\u9023\u52D5\u3057\u307E\u3059"`:
""}>
                                ${M}
                                <span>\u9069\u7528</span>
                            </label>
                        </div>
                        <textarea id="${m}-auto-sys-${v.key}-text" class="${y}" placeholder="\u81EA\u52D5\u6CE8\u5165\u6587\u8A00"\
></textarea>
                        ${v.hint?`<div class="text-[10px] text-gray-500 mt-1">${v.hint}</div>`:""}
                        ${A}
                    </div>
                `}).join("")},window.applyAutoSystemPromptConfigToForm=(m,h={})=>{gt.forEach(y=>{const v=h&&
typeof h=="object"?h[y.key]||{}:{},_=get(`${m}-auto-sys-${y.key}-enabled`),L=get(`${m}-auto-sys-${y.
key}-text`);_&&(y.barLocked===!0?_.disabled=!0:_.checked=v.enabled!==!1),L&&(L.value=v.text||"",L.placeholder=
v.default_text||"\u81EA\u52D5\u6CE8\u5165\u6587\u8A00")}),typeof syncMcpAutoSysRows=="function"&&syncMcpAutoSysRows()};
const zt=l((m,h=null)=>{if(h){const y=get(h);y&&(y.checked=!0)}gt.forEach(y=>{const v=get(`${m}-auto\
-sys-${y.key}-enabled`),_=get(`${m}-auto-sys-${y.key}-text`);if(v&&(y.barLocked!==!0?v.checked=!0:v.
disabled=!0),_){const L=_.placeholder||"";_.value=L}}),typeof syncMcpAutoSysRows=="function"&&syncMcpAutoSysRows()},
"resetAutoSystemPromptConfigToCodeDefaults"),_n=l(m=>{const h={};return gt.forEach(y=>{const v=get(`${m}\
-auto-sys-${y.key}-enabled`),_=get(`${m}-auto-sys-${y.key}-text`);h[y.key]={enabled:y.barLocked===!0?
!0:v?v.checked:!0,text:_?_.value:""}}),h},"collectAutoSystemPromptConfigFromForm");window.collectAutoSystemPromptConfigFromForm=
_n,window.ensureAutoSystemPromptSettingsCard=()=>{const m=get("set-global-sys-prompt-enabled"),h=m?m.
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
                `,h.appendChild(y)},window.ensureThreadAutoSystemPromptCard=()=>{const m=get("thread\
-global-sys-prompt"),h=m?m.closest(".space-y-3"):null;if(!h||get("thread-auto-sys-prompt-settings"))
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
                `,h.appendChild(y)},Ze(),Ve(),Q();const ln=l(()=>{const m=get("set-default-model");if(!m)
return;const h=m.value;m.innerHTML="",MODELS.forEach(v=>{const _=document.createElement("optgroup");
_.label=v.category,(v.items||[]).forEach(L=>{const A=document.createElement("option");A.value=L.id,A.
textContent=L.name,_.appendChild(A)}),m.appendChild(_)});const y=userSettingsSnapshot&&userSettingsSnapshot.
default_model||h||"gemini-3.6-flash";y&&Array.from(m.options).some(v=>v.value===y)&&(m.value=y),syncSettingsModelPickerLabels()},
"populateDefaultModelOptions"),Le=l(()=>{const m=get("set-default-vision-model");if(!m)return;const h=m.
value;m.innerHTML="",MODELS.forEach(v=>{const _=(v.items||[]).filter(A=>{const M=(A.id||"").toLowerCase();
return M.startsWith("gemini-")||M.startsWith("gpt-4o")||M.startsWith("claude-")||M.startsWith("grok-\
3")||["glm-5.3-flash","glm-5.3-flashx","glm-4.6v","glm-4.6v-flashx","glm-4.6v-flash","glm-4.5v"].includes(
M)});if(_.length===0)return;const L=document.createElement("optgroup");L.label=v.category,_.forEach(
A=>{const M=document.createElement("option");M.value=A.id,M.textContent=A.name+" \u2605",L.appendChild(
M)}),m.appendChild(L)});const y=userSettingsSnapshot&&userSettingsSnapshot.default_vision_model||h||
"gemini-3-flash-preview";y&&Array.from(m.options).some(v=>v.value===y)&&(m.value=y),syncSettingsModelPickerLabels()},
"populateDefaultVisionModelOptions"),Ne=l(m=>{if(!m)return;cacheUserSettings(m);const h=get("app-glo\
bal-sys-prompt-preview");h&&(h.value=m.global_system_prompt_effective||"");const y=get("app-global-s\
ys-prompt-preview-status");y&&(m.global_system_prompt_enabled===!1?y.textContent="\u73FE\u5728\u306F\u7121\u52B9\u5316\u3055\u308C\u3066\u3044\u307E\u3059\u3002":
m.global_system_prompt_uses_time_fallback?y.textContent="\u7BA1\u7406\u8005\u8A2D\u5B9A\u304C\u7A7A\u6B04\u306E\u305F\u3081\u3001\u6642\u523B\u306E\u65E2\u5B9A\u30D7\u30ED\u30F3\u30D7\u30C8\u304C\u9069\u7528\u3055\u308C\u3066\u3044\u307E\u3059\u3002":
y.textContent="\u7BA1\u7406\u8005\u304C\u8A2D\u5B9A\u3057\u305F\u5168\u4F53\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\u304C\u9069\u7528\u3055\u308C\u3066\u3044\u307E\u3059\u3002"),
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
""),get("set-ideogram")&&(get("set-ideogram").value=m.ideogram_key||""),get("set-sarashina")&&(get("\
set-sarashina").value=m.sarashina_key||""),get("set-anthropic")&&(get("set-anthropic").value=m.anthropic_key||
""),get("set-gemini-backend")&&(get("set-gemini-backend").value=normalizeGeminiBackend(m.gemini_backend||
"gemini_api")),get("set-gemini-vertex-project")&&(get("set-gemini-vertex-project").value=m.gemini_vertex_project||
""),get("set-gemini-vertex-location")&&(get("set-gemini-vertex-location").value=m.gemini_vertex_location||
"global"),ensureGeminiVertexCredentialsField(),get("set-gemini-vertex-credentials-json")&&(get("set-\
gemini-vertex-credentials-json").value=m.gemini_vertex_credentials_json||""),syncGeminiBackendUi(),typeof window.
toggleOptions=="function"&&window.toggleOptions(),get("set-admin-api-key-mode")&&(get("set-admin-api\
-key-mode").value=normalizeAdminApiKeyMode(m.admin_api_key_mode||"env_fallback")),syncAdminApiKeyModeUi(),
get("set-xai")&&(get("set-xai").value=m.xai_key||""),get("set-google-key")&&(get("set-google-key").value=
m.google_key||""),get("set-google-project")&&(get("set-google-project").value=m.google_project||""),
modelApiKeyMap=normalizeModelApiKeyMap(m.model_api_keys||{}),syncModelApiKeyModelOptions(),renderModelApiKeyList(),
setModelApiKeyPanelOpen(!1),get("set-mic-transcribe-mode")&&(get("set-mic-transcribe-mode").value=m.
mic_transcribe_mode||"stt_api"),get("set-stt-model")&&(get("set-stt-model").value=m.stt_model||"gpt-\
4o-mini-transcribe"),get("set-llm-transcribe-prompt")&&(get("set-llm-transcribe-prompt").value=m.llm_transcribe_prompt||
"",get("set-llm-transcribe-prompt").placeholder=m.llm_transcribe_prompt_default||""),syncRichPastePromptPreferencesUi(
m),updateGoogleLinkUI(m),updateMinashinLinkUI(m),get("set-enter-to-send")&&(get("set-enter-to-send").
checked=!!m.enter_to_send),typeof window.applyMathStepsSettings=="function"&&window.applyMathStepsSettings(
m),get("set-math-steps-enabled")&&(get("set-math-steps-enabled").checked=m.math_steps_enabled===!0),
get("set-default-math-steps")&&(get("set-default-math-steps").checked=m.default_math_steps===!0),writePromptBarModeToForm(
!!m.compact_prompt_mode,!!m.minimal_prompt_mode),get("set-use-sw-cache")&&(get("set-use-sw-cache").checked=
!!m.use_sw_cache),get("set-clear-cache-on-version-update")&&(get("set-clear-cache-on-version-update").
checked=!!m.clear_cache_on_version_update),get("set-liquid-glass")&&(get("set-liquid-glass").checked=
!!m.liquid_glass_enabled),get("set-light-mode")&&(get("set-light-mode").checked=!!m.light_mode_enabled),
get("set-auto-search-links")&&(get("set-auto-search-links").checked=m.auto_search_on_links!==!1),get(
"set-use-last-settings")&&(get("set-use-last-settings").checked=!!m.use_last_chat_settings),get("set\
-branch-include-project")&&(get("set-branch-include-project").checked=!!m.branch_include_project),get(
"set-default-model")&&(get("set-default-model").value=m.default_model||"gemini-3.6-flash"),get("set-\
default-vision-model")&&(get("set-default-vision-model").value=m.default_vision_model||"gemini-3-fla\
sh-preview"),syncSettingsModelPickerLabels(),applyTemporaryChatTimeoutSeconds(m.temp_chat_timeout_seconds),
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
ame")&&(get("set-username").value=m.username);const _=get("2fa-badge"),L=get("disable-2fa-btn");m.is_2fa_enabled?
(_.innerText="ENABLED",_.classList.replace("bg-gray-700","bg-green-600"),_.classList.replace("text-g\
ray-400","text-white"),L.classList.remove("hidden")):(_.innerText="DISABLED",_.classList.replace("bg\
-green-600","bg-gray-700"),_.classList.replace("text-white","text-gray-400"),L.classList.add("hidden")),
get("set-skip-2fa-google")&&(get("set-skip-2fa-google").checked=!!m.skip_2fa_on_google_login),get("s\
et-default-2fa-method")&&(get("set-default-2fa-method").value=m.default_2fa_method||"totp");const A=get(
"set-passkey-only-login"),M=get("passkey-only-note"),$=Array.isArray(m.passkey_credentials)?m.passkey_credentials:
[];if(O($),A){A.checked=!!m.passkey_only_login;const X=$.length>0||!!m.has_webauthn;A.disabled=!X,X||
(A.checked=!1),M&&(X?M.classList.add("hidden"):M.classList.remove("hidden"))}const B=get("mig-status\
-box"),F=get("mig-progress-text"),V=get("mig-progress-bar");if((m.migration_status||"idle")==="proce\
ssing"){B.classList.remove("hidden");const X=(m.migration_progress||"").split("/");if(X.length===2){
const K=parseInt(X[0]||"0",10),ie=parseInt(X[1]||"0",10);F&&(F.innerText=`${K} / ${ie}`),V&&ie>0&&(V.
style.width=`${Math.min(100,Math.floor(K/ie*100))}%`)}}else B.classList.add("hidden"),V&&(V.style.width=
"0%"),F&&(F.innerText="");settingsModalLoaded=!0,setSettingsSaveEnabled(!0)},"populateSettingsFormFr\
omData");let at=null;window.openSettingsModal=async(m={})=>{var A;const h=!!(m&&m.feedbackOnly);h&&!((A=
get("settings-modal"))!=null&&A.classList.contains("is-feedback-only"))?at=activeSettingsTab||"gener\
al":h||(at=null),settingsModalLoaded=!1,setSettingsSaveEnabled(!1),setSettingsModalFeedbackOnly(h),h&&
activateSettingsTabImmediate("feedback"),snapshotSidebarHistory("settings-open-before");const y=await ensureUserSettingsSnapshot();
y&&Ne(y);const v=get("search-box"),_=v?v.value:"";clearTimeout(searchTimeout);const L=get("settings-\
search");if(L&&(L.value=""),filterSettings(),h&&activateSettingsTabImmediate("feedback"),ln(),Le(),showModal(
"settings-modal"),refreshSettingsTabsScroll(),requestAnimationFrame(()=>refreshSettingsTabsScroll()),
restoreThreadSearchValue(_,"restored-search-box-open"),revealPersistentSidebarLists(),snapshotSidebarHistory(
"settings-open-after"),[50,200,400,800].forEach(M=>{setTimeout(()=>{restoreThreadSearchValue(_,"rest\
ored-search-box-"+M+"ms"),snapshotSidebarHistory("settings-open-later-"+M+"ms")},M)}),syncAdaptiveBlurSettingsUi(),
loadStorageUsage(),loadSiteCacheUsage(),he(),Ve(),typeof window.__loadAdminEncThreads=="function")try{
window.__loadAdminEncThreads()}catch{}location.pathname!=="/settings"&&history.pushState({modal:"set\
tings",from:location.pathname},"","/settings"),kn(!0),on(),y||(settingsModalLoaded=!1,setSettingsSaveEnabled(
!1),showToast("\u8A2D\u5B9A\u306E\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002\u9589\u3058\u3066\u518D\u5EA6\u958B\u3044\u3066\u304F\u3060\u3055\u3044",
"error",!0)),bn(),U(),Y();try{loadMcpServers()}catch{}},window.openFeedbackOnlyModal=async()=>window.
openSettingsModal({feedbackOnly:!0});const ct=l((m=!1)=>{if(settingsModelPickerTarget&&window.closeModelModal(
!0),snapshotSidebarHistory("settings-close-before"),hideModal("settings-modal"),revealPersistentSidebarLists(),
setSettingsModalFeedbackOnly(!1),at){const h=at;at=null,activateSettingsTabImmediate(h)}snapshotSidebarHistory(
"settings-close-after"),setTimeout(()=>snapshotSidebarHistory("settings-close-later-300ms"),300),!m&&
location.pathname==="/settings"&&history.back()},"closeSettingsModal"),_t=l(()=>{const m=get("set-th\
eme-color"),h=get("set-theme-color-text"),y=get("theme-reset-btn"),v=document.querySelectorAll("#the\
me-presets .theme-swatch"),_=l((L,A=!0)=>{const M=normalizeHex(L);M&&(applyThemeColor(M,A),syncThemeInputs(
M))},"applyFromValue");m&&m.addEventListener("input",()=>_(m.value,!0)),h&&(h.addEventListener("chan\
ge",()=>{const L=normalizeHex(h.value);if(!L){syncThemeInputs(localStorage.getItem(THEME_STORAGE_KEY)||
THEME_DEFAULT);return}_(L,!0)}),h.addEventListener("keydown",L=>{L.key==="Enter"&&(L.preventDefault(),
h.blur())})),y&&(y.onclick=()=>_(THEME_DEFAULT,!0)),v.forEach(L=>{L.addEventListener("click",()=>_(L.
getAttribute("data-color"),!0))})},"bindThemeControls"),Qt=l(()=>{const m=get("reset-global-sys-prom\
pt");m&&(m.onclick=()=>{get("sys-prompt-text")&&(get("sys-prompt-text").value=""),get("set-global-sy\
s-prompt-enabled")&&(get("set-global-sys-prompt-enabled").checked=!1),showToast("\u30E6\u30FC\u30B6\u30FC\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u30EA\u30BB\u30C3\u30C8\u3057\
\u307E\u3057\u305F\uFF08\u4FDD\u5B58\u3057\u3066\u304F\u3060\u3055\u3044\uFF09","success")});const h=get(
"reset-thread-sys-prompt");h&&(h.onclick=()=>{get("thread-global-sys-prompt")&&(get("thread-global-s\
ys-prompt").value=""),get("thread-global-sys-prompt-enabled")&&(get("thread-global-sys-prompt-enable\
d").checked=!1),showToast("\u30E6\u30FC\u30B6\u30FC\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u30EA\u30BB\u30C3\u30C8\u3057\u307E\u3057\u305F\uFF08\u4FDD\u5B58\u3057\u3066\u304F\u3060\u3055\u3044\uFF09",
"success")});const y=get("reset-set-auto-sys-prompt-defaults");y&&(y.onclick=()=>{zt("set","set-appl\
y-auto-sys-prompt-notices"),showToast("\u81EA\u52D5\u6CE8\u5165\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u65E2\u5B9A\u5024\u306B\u623B\u3057\u307E\u3057\u305F\uFF08\u4FDD\u5B58\u3057\u3066\u304F\u3060\u3055\u3044\uFF09",
"success")});const v=get("reset-thread-auto-sys-prompt-defaults");v&&(v.onclick=()=>{zt("thread","th\
read-apply-auto-sys-prompt-notices"),showToast("\u81EA\u52D5\u6CE8\u5165\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u65E2\u5B9A\u5024\u306B\u623B\u3057\u307E\u3057\u305F\uFF08\u4FDD\u5B58\u3057\u3066\u304F\u3060\u3055\u3044\uFF09",
"success")})},"bindSystemPromptControls");get("settings-btn").onclick=()=>{openSettingsModal()},get(
"close-settings-btn").onclick=()=>ct();const Zt=get("settings-header-close");Zt&&(Zt.onclick=()=>ct());
const fn=get("settings-search");fn&&(fn.addEventListener("input",filterSettings),fn.addEventListener(
"keydown",m=>{if(m.key==="Enter"){const h=get("tab-"+activeSettingsTab);if(!h)return;const y=h.querySelector(
":scope > .settings-match");y&&y.scrollIntoView({behavior:"smooth",block:"start"})}}));const di=get(
"settings-search-clear");di&&di.addEventListener("click",()=>{fn&&(fn.value="",filterSettings(),fn.focus())}),
_t(),Qt(),bindModelApiKeySettingsControls(),syncGeminiLocalPyDialogSetting(),syncCompressionSettingsUi();
const Vn=get("set-gemini-local-python-dialog");Vn&&(Vn.onchange=()=>setGeminiLocalPyDialogEnabled(Vn.
checked));const ui=get("set-gemini-backend");ui&&(ui.onchange=()=>{syncGeminiBackendUi(),typeof window.
toggleOptions=="function"&&window.toggleOptions()});const pi=get("set-admin-api-key-mode");pi&&(pi.onchange=
()=>syncAdminApiKeyModeUi());const Jn=get("set-temp-chat-timeout-seconds");Jn&&(Jn.onchange=()=>{applyTemporaryChatTimeoutSeconds(
Jn.value)});const mi=get("slash-command-cancel-btn");mi&&(mi.onclick=()=>{hidePendingSlashCommandIndicator();
const m=get("prompt-input");m&&m.focus()}),syncGeminiBackendUi(),syncAdminApiKeyModeUi(),get("save-s\
ettings-btn").onclick=async()=>{var M;if(!settingsModalLoaded){showToast("\u8A2D\u5B9A\u3092\u8AAD\u307F\u8FBC\u307F\u4E2D\u3067\u3059\u3002\u5B8C\u4E86\u3059\u308B\u307E\u3067\u304A\u5F85\u3061\u304F\u3060\u3055\u3044",
"error",!0);return}const m=get("set-username"),h=get("set-password"),y=readPromptBarModeFromForm(),v={
system_prompt:get("sys-prompt-text")?get("sys-prompt-text").value:"",system_prompt_enabled:get("set-\
global-sys-prompt-enabled")?get("set-global-sys-prompt-enabled").checked:!0,apply_global_system_prompt:get(
"set-apply-global-sys-prompt")?get("set-apply-global-sys-prompt").checked:!0,apply_auto_system_prompt_notices:get(
"set-apply-auto-sys-prompt-notices")?get("set-apply-auto-sys-prompt-notices").checked:!0,auto_system_prompt_notices_config:_n(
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
"set-default-2fa-method").value:"totp",new_username:m?m.value:null,new_password:h?h.value:null},_=get(
"set-e2ee")?get("set-e2ee").checked:!1,L=userSettingsSnapshot&&Object.prototype.hasOwnProperty.call(
userSettingsSnapshot,"enable_e2ee")?!!userSettingsSnapshot.enable_e2ee:!!(window.CHAT_CONFIG&&window.
CHAT_CONFIG.enableE2EE);_!==L&&(v.enable_e2ee=_),get("set-openai")&&(v.openai_key=get("set-openai").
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
try{const te=await A.json();te&&te.message&&($=te.message)}catch{}cacheUserSettings(Object.assign({},
userSettingsSnapshot||{},{light_mode_enabled:!!v.light_mode_enabled,liquid_glass_enabled:!!v.liquid_glass_enabled,
math_steps_enabled:!!v.math_steps_enabled,default_math_steps:!!v.default_math_steps})),typeof window.
applyMathStepsSettings=="function"&&(window.applyMathStepsSettings({math_steps_enabled:!!v.math_steps_enabled}),
v.math_steps_enabled||setMathStepsEnabled(!1,{persist:!1})),window.applySavedUserSystemPromptSettings(
{system_prompt:v.system_prompt,system_prompt_enabled:v.system_prompt_enabled,apply_global_system_prompt:v.
apply_global_system_prompt,apply_auto_system_prompt_notices:v.apply_auto_system_prompt_notices,auto_system_prompt_notices_config:v.
auto_system_prompt_notices_config}),ct();const B=currentUsername,F=CHAT_CONFIG.enableE2EE;enterToSend=
v.enter_to_send,autoSearchOnLinks=v.auto_search_on_links;const V=useSwCache;useSwCache=v.use_sw_cache,
window.CHAT_CONFIG&&(window.CHAT_CONFIG.clearCacheOnVersionUpdate=!!v.clear_cache_on_version_update),
compactPromptMode=v.compact_prompt_mode,minimalPromptMode=v.minimal_prompt_mode,voiceStudioUiEnabled=
v.voice_studio_ui!==!1,temporaryChatTimeoutSeconds=v.temp_chat_timeout_seconds,applyThemeColor(v.theme_color,
!0),syncThemeInputs(v.theme_color),applyLightMode(v.light_mode_enabled),applyLiquidGlassMode(v.liquid_glass_enabled),
applyAdaptiveBlurPreference(get("set-background-blur-mode")?get("set-background-blur-mode").value:adaptiveBlurPreferenceMode),
minimalPromptMode?setMinimalPromptMode(!0):setCompactPromptMode(compactPromptMode),updateStsUi(),V!==
useSwCache&&applyCacheMode(useSwCache,{forceCleanup:!useSwCache}),showToast($,"success"),syncClientDebugLogToggle(
v.enable_client_debug_log,"settings saved"),syncHeaderFeedbackButtonVisibility(v.show_header_feedback_button),
v.new_username&&v.new_username!==B?setTimeout(()=>location.reload(),1e3):v.new_password&&showToast("\
\u30D1\u30B9\u30EF\u30FC\u30C9\u3092\u5909\u66F4\u3057\u307E\u3057\u305F\u3002\u6B21\u56DE\u30ED\u30B0\u30A4\u30F3\u6642\u304B\u3089\u6709\u52B9\u3067\u3059\u3002",
"info")}else{let $={};try{$=await A.json()}catch{}showToast($.error||"\u8A2D\u5B9A\u306E\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}},get("disable-2fa-btn").onclick=async()=>{if(confirm("Disable 2FA?"))if((await apiFetch(
CHAT_CONFIG.urls.handleSettings,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.
stringify({disable_2fa:!0})})).ok){showToast("2FA\u3092\u7121\u52B9\u5316\u3057\u307E\u3057\u305F","\
success"),get("disable-2fa-btn").classList.add("hidden");const h=get("2fa-badge");h&&(h.innerText="D\
ISABLED",h.className="px-2 py-0.5 rounded text-xs font-bold bg-gray-700 text-gray-400")}else showToast(
"2FA\u306E\u7121\u52B9\u5316\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",!0)},get("bot-unban-\
btn")&&(get("bot-unban-btn").onclick=async()=>{const m=get("bot-unban-username"),h=m?m.value.trim():
"";if(!h){showToast("\u30E6\u30FC\u30B6\u30FC\u540D\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}if(!confirm(`\u30E6\u30FC\u30B6\u30FC ${h} \u306EBAN\u3092\u89E3\u9664\u3057\u307E\u3059\u304B\uFF1F`))
return;const y=await apiFetch("/api/bot/unban",{method:"POST",headers:{"Content-Type":"application/j\
son"},body:JSON.stringify({username:h,mode:"single"})}),v=await y.json(),_=get("bot-unban-result");if(y.
ok&&v&&v.status==="ok")_&&(_.textContent=`${h} \u306EBAN\u3092\u5358\u72EC\u89E3\u9664\u3057\u307E\u3057\u305F`,
_.classList.remove("hidden")),m&&(m.value="");else{const L=v&&v.error?v.error:"\u89E3\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F";
showToast(L,"error",!0)}}),get("bot-unban-linked-btn")&&(get("bot-unban-linked-btn").onclick=async()=>{
const m=get("bot-unban-username"),h=m?m.value.trim():"";if(!h){showToast("\u30E6\u30FC\u30B6\u30FC\u540D\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}if(!confirm(`\u30E6\u30FC\u30B6\u30FC ${h} \u306E\u9023\u9396BAN\u3092\u89E3\u9664\u3057\u307E\u3059\u304B\uFF1F`))
return;const y=await apiFetch("/api/bot/unban",{method:"POST",headers:{"Content-Type":"application/j\
son"},body:JSON.stringify({username:h,mode:"linked"})}),v=await y.json(),_=get("bot-unban-result");if(y.
ok&&v&&v.status==="ok")_&&(_.textContent=`${h} \u306E\u9023\u9396BAN\u3092\u89E3\u9664\u3057\u307E\u3057\u305F`,
_.classList.remove("hidden")),m&&(m.value="");else{const L=v&&v.error?v.error:"\u89E3\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F";
showToast(L,"error",!0)}}),get("bot-speed-test-btn")&&(get("bot-speed-test-btn").onclick=async()=>{const m=get(
"bot-speed-test-btn"),h=get("bot-speed-test-result");m&&(m.disabled=!0),m&&m.classList.add("opacity-\
60","cursor-not-allowed"),h&&(h.classList.remove("hidden"),h.textContent="\u5B9F\u884C\u4E2D...");try{
const y=l(le=>{h&&(h.textContent=le)},"setBox"),v=l(()=>`${Date.now()}_${Math.random().toString(36).
slice(2)}`,"cacheBust"),_=l((le,ge)=>!le||!ge||ge<=0?0:le*8/(ge/1e3)/1e3/1e3,"toMbps"),L=l(le=>Number.
isFinite(le)?`${le.toFixed(0)} ms`:"-","fmtMs"),A=l(le=>Number.isFinite(le)?`${le.toFixed(le>=100?0:
1)} Mbps`:"-","fmtMbps"),M=l(async(le,ge)=>{const be=await le.json().catch(()=>({}));return be&&be.error?
be.error:ge},"parseErr"),$=[];y("\u6E2C\u5B9A\u4E2D... ping");for(let le=0;le<4;le++){const ge=performance.
now(),be=await apiFetch(`/api/speedtest/ping?_=${v()}`,{cache:"no-store"}),Pe=performance.now();if(!be.
ok)throw new Error(await M(be,"ping_failed"));await be.json().catch(()=>({})),$.push(Pe-ge)}const B=$.
reduce((le,ge)=>le+ge,0)/Math.max(1,$.length),F=Math.min(...$),V=l(async le=>{const ge=performance.now(),
be=await apiFetch(`/api/speedtest/download?bytes=${le}&_=${v()}`,{cache:"no-store"});if(!be.ok)throw new Error(
await M(be,"download_failed"));const Pe=await be.arrayBuffer(),Je=performance.now();return{bytes:Pe.
byteLength||le,ms:Je-ge,mbps:_(Pe.byteLength||le,Je-ge)}},"runDownload");y(`\u6E2C\u5B9A\u4E2D... ping ${L(
B)}
\u6E2C\u5B9A\u4E2D... download`);const te=[];for(const le of[2*1024*1024,8*1024*1024])te.push(await V(
le)),y(`\u6E2C\u5B9A\u4E2D... ping ${L(B)}
download ${A(Math.max(...te.map(ge=>ge.mbps)))}
\u6E2C\u5B9A\u4E2D... upload`);const X=Math.max(...te.map(le=>le.mbps)),K=l(async le=>{const ge=new Uint8Array(
le),be=performance.now(),Pe=await apiFetch(`/api/speedtest/upload?_=${v()}`,{method:"POST",headers:{
"Content-Type":"application/octet-stream"},body:ge,cache:"no-store"}),Je=performance.now();if(!Pe.ok)
throw new Error(await M(Pe,"upload_failed"));const et=await Pe.json().catch(()=>({})),ot=Number(et.bytes_received||
le)||le;return{bytes:ot,ms:Je-be,mbps:_(ot,Je-be),serverMs:Number(et.server_elapsed_ms||0)||0}},"run\
Upload"),ie=[];for(const le of[1*1024*1024,4*1024*1024])ie.push(await K(le));const Z=Math.max(...ie.
map(le=>le.mbps)),fe=["\u7D50\u679C (\u30D6\u30E9\u30A6\u30B6\u21D4\u3053\u306E\u30B5\u30FC\u30D0\u30FC)",
`Ping (avg/min): ${L(B)} / ${L(F)}`,`Download (best): ${A(X)}`,`Upload (best): ${A(Z)}`,`Download ru\
ns: ${te.map(le=>`${Math.round(le.bytes/1024/1024)}MB=${A(le.mbps)}`).join(", ")}`,`Upload runs: ${ie.
map(le=>`${Math.round(le.bytes/1024/1024)}MB=${A(le.mbps)}`).join(", ")}`,"\u6CE8\u8A18: fast.com \u306E\u3088\u3046\u306A\u30A4\u30F3\u30BF\u30FC\u30CD\u30C3\u30C8\u5168\
\u4F53\u306E\u901F\u5EA6\u3067\u306F\u306A\u304F\u3001\u3053\u306E\u30A2\u30D7\u30EA\u30B5\u30FC\u30D0\u30FC\u307E\u3067\u306E\u56DE\u7DDA\u901F\u5EA6\u306E\u76EE\u5B89\u3067\u3059\u3002"];
y(fe.join(`
`)),showToast("\u56DE\u7DDA\u901F\u5EA6\u30C6\u30B9\u30C8\u3092\u5B9F\u884C\u3057\u307E\u3057\u305F",
"success")}catch(y){h&&(h.textContent=`\u30A8\u30E9\u30FC: ${y&&y.message?y.message:"\u56DE\u7DDA\u901F\u5EA6\u30C6\u30B9\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F"}`),
showToast("\u56DE\u7DDA\u901F\u5EA6\u30C6\u30B9\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F","er\
ror",!0)}finally{m&&(m.disabled=!1,m.classList.remove("opacity-60","cursor-not-allowed"))}}),get("ba\
n-appeal-refresh")&&(get("ban-appeal-refresh").onclick=()=>on()),get("ban-appeal-mark-read")&&(get("\
ban-appeal-mark-read").onclick=()=>rn()),get("ban-appeal-list")&&get("ban-appeal-list").addEventListener(
"click",async m=>{const h=m.target.closest("button");if(!h)return;const y=h.getAttribute("data-id");
if(h.classList.contains("ban-appeal-mark")){y&&await rn([Number(y)]);return}if(h.classList.contains(
"ban-appeal-status")){const v=h.getAttribute("data-status");y&&v&&await On({id:Number(y),status:v});
return}if(h.classList.contains("ban-appeal-reply-send")){const v=h.closest("[data-appeal-id]"),_=v?v.
querySelector(".ban-appeal-reply"):null,L=_?_.value:"";y&&await On({id:Number(y),admin_reply:L});return}
if(h.classList.contains("ban-appeal-block")){if(!confirm("\u3053\u306E\u30E6\u30FC\u30B6\u30FC\u306E\u7570\u8B70\u7533\u3057\u7ACB\u3066\u3092\u30D6\u30ED\u30C3\u30AF\u3057\u307E\u3059\u304B\uFF1F"))
return;const v=prompt("\u30D6\u30ED\u30C3\u30AF\u7406\u7531 (\u4EFB\u610F)")||"";y&&await On({id:Number(
y),block_user:!0,block_reason:v});return}}),get("upload-modal-close")&&(get("upload-modal-close").onclick=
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
"marker-auto-tolerance").oninput=m=>{const h=get("marker-auto-tolerance-value");h&&(h.textContent=String(
m.target.value))});const Kn=get("marker-color-picker");Kn&&(Kn.oninput=m=>setMarkerColor(m.target.value),
Kn.onchange=m=>setMarkerColor(m.target.value));const Xn=get("marker-opacity");Xn&&(Xn.oninput=m=>setMarkerOpacity(
m.target.value),Xn.onchange=m=>setMarkerOpacity(m.target.value));const Nn=get("marker-opacity-number");
Nn&&(Nn.onchange=m=>setMarkerOpacity(m.target.value),Nn.onblur=m=>setMarkerOpacity(m.target.value),Nn.
onkeydown=m=>{m.key==="Enter"&&(setMarkerOpacity(m.target.value),m.target.blur())}),document.querySelectorAll(
"#marker-toolbar .marker-color-chip[data-marker-color]").forEach(m=>{m.onclick=()=>setMarkerColor(m.
getAttribute("data-marker-color"))}),get("marker-view-reset")&&(get("marker-view-reset").onclick=()=>resetMarkerTransform()),
get("marker-crop-reset")&&(get("marker-crop-reset").onclick=()=>clearCropRect()),get("marker-undo")&&
(get("marker-undo").onclick=()=>undoMarkerCanvas()),get("marker-clear")&&(get("marker-clear").onclick=
()=>clearMarkerCanvas()),get("marker-save")&&(get("marker-save").onclick=()=>saveMarkerToRow()),syncMarkerColorControls(),
initMarkerCanvas(),initCropCanvas(),window.addEventListener("resize",()=>{const m=get("marker-modal");
!m||m.classList.contains("hidden")||(applyMarkerTransform(),renderCropOverlay())});const Ui=l(()=>{const m=get(
"upload-modal");return!!(m&&!m.classList.contains("hidden"))},"isUploadModalOpen"),hn=get("drop-over\
lay");let Sn=0;const Gi=l(()=>{Ui()||hn&&(hn.classList.remove("hidden"),hn.classList.add("flex"))},"\
showDropOverlay"),Cn=l(()=>{Sn=0,hn&&(hn.classList.add("hidden"),hn.classList.remove("flex"))},"hide\
DropOverlay");window.hideDropOverlay=Cn;const Vt=get("upload-dropzone");Vt&&(Vt.addEventListener("dr\
agover",m=>{m.preventDefault(),Vt.classList.add("dragover")}),Vt.addEventListener("dragleave",()=>{Vt.
classList.remove("dragover")}),Vt.addEventListener("drop",m=>{m.preventDefault(),m.stopPropagation(),
Vt.classList.remove("dragover"),Cn();const h=m.dataTransfer?m.dataTransfer.files:null;h&&h.length&&handleFiles(
h)})),window.addEventListener("dragenter",m=>{!m.dataTransfer||!m.dataTransfer.types||!m.dataTransfer.
types.includes("Files")||(Sn+=1,Gi())}),window.addEventListener("dragover",m=>{!m.dataTransfer||!m.dataTransfer.
types||!m.dataTransfer.types.includes("Files")||m.preventDefault()}),window.addEventListener("dragle\
ave",m=>{!m.dataTransfer||!m.dataTransfer.types||!m.dataTransfer.types.includes("Files")||(Sn=Math.max(
0,Sn-1),(Sn===0||!m.relatedTarget||m.clientY<=0||m.clientX<=0||m.clientX>=window.innerWidth||m.clientY>=
window.innerHeight)&&Cn())}),window.addEventListener("dragend",()=>{Cn()}),window.addEventListener("\
drop",m=>{Cn(),!(!m.dataTransfer||!m.dataTransfer.files||m.dataTransfer.files.length===0)&&(m.preventDefault(),
!(Vt&&Vt.contains(m.target))&&handleFiles(m.dataTransfer.files))});const fi=get("bot-admin-modal"),Wi=l(
m=>{const h=get("bot-admin-list");if(h){if(h.innerHTML="",!m||!m.length){h.innerHTML='<div class="te\
xt-xs text-gray-400">\u8A72\u5F53\u30E6\u30FC\u30B6\u30FC\u304C\u3044\u307E\u305B\u3093\u3002</div>';
return}m.forEach((y,v)=>{const _=!!y.is_bot_banned,L=y.bot_detection_enabled!==!1,A=Number(y.lock_remaining_seconds)||
0,M=document.createElement("div");M.className="flex flex-wrap items-center gap-2 bg-gray-900 border \
border-gray-700 rounded p-2 text-xs model-list-animate",M.style.animationDelay=`${Math.min(v,12)*.02}\
s`,M.innerHTML=`
                        <div class="flex-1 min-w-0">
                            <div class="text-gray-200 font-bold bot-log-wrap">${escapeHtml(y.username)}\
</div>
                            <div class="text-[10px] text-gray-500">${_?"BAN\u4E2D":"\u6B63\u5E38"}${A?
`\u30FB\u30ED\u30C3\u30AF\u4E2D\uFF08\u6B8B\u308A${Math.ceil(A/60)}\u5206\uFF09`:""} ${y.bot_ban_reason?
" / "+escapeHtml(y.bot_ban_reason):""}</div>
                        </div>
                        <button class="bot-toggle-detect bg-gray-700 hover:bg-gray-600 text-white px\
-2 py-1 rounded" data-user="${escapeHtml(y.username)}" data-enabled="${L?"1":"0"}">${L?"\u691C\u51FAON":
"\u691C\u51FAOFF"}</button>
                        <button class="bot-toggle-ban ${_?"bg-green-600 hover:bg-green-500":"bg-red-\
600 hover:bg-red-500"} text-white px-2 py-1 rounded" data-user="${escapeHtml(y.username)}" data-bann\
ed="${_?"1":"0"}">${_?"\u5358\u72EC\u89E3\u9664":"BAN"}</button>                        ${_?`<button\
 class="bot-toggle-unban-linked bg-rose-600 hover:bg-rose-500 text-white px-2 py-1 rounded" data-use\
r="${escapeHtml(y.username)}">\u9023\u9396\u89E3\u9664</button>`:""}
                        ${y.is_admin?"":`<button class="bot-delete-account bg-red-800 hover:bg-red-7\
00 text-white px-2 py-1 rounded" data-progress-expected-slow="true" data-user="${escapeHtml(y.username)}\
">\u524A\u9664</button>`}
                    `,h.appendChild(M)})}},"renderBotUsers"),Tn=l(async(m="")=>{const h=get("bot-adm\
in-list");h&&(h.innerHTML='<div class="text-xs text-gray-400 py-2"><i class="fas fa-spinner fa-spin \
mr-1"></i>\u8AAD\u307F\u8FBC\u307F\u4E2D...</div>');try{const y=await apiFetch(`/api/bot/users?q=${encodeURIComponent(
m)}`),v=await y.json();y.ok&&v&&v.users?Wi(v.users):(h&&(h.innerHTML='<div class="text-xs text-red-4\
00">\u30E6\u30FC\u30B6\u30FC\u4E00\u89A7\u306E\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002</div>'),
showToast("\u30E6\u30FC\u30B6\u30FC\u4E00\u89A7\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0))}catch{h&&(h.innerHTML='<div class="text-xs text-red-400">\u30E6\u30FC\u30B6\u30FC\u4E00\u89A7\u306E\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002</div>'),
showToast("\u30E6\u30FC\u30B6\u30FC\u4E00\u89A7\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}},"loadBotUsers"),Yn=l(async()=>{if(!isAdminUser||!(get("bot-admin-modal")||fi))return;const h=get(
"settings-modal");h&&(h.classList.contains("modal-open")||h.classList.contains("modal-prep"))&&hideModal(
"settings-modal"),showModal("bot-admin-modal"),location.pathname!=="/admin-bots"&&history.pushState(
{modal:"admin-bots"},"","/admin-bots"),await Tn(get("bot-admin-search")?get("bot-admin-search").value.
trim():"")},"openBotAdminModal");window.openBotAdminModal=Yn;const Qn=l(async()=>{if(!isAdminUser||!get(
"bot-log-modal")||!window.BotAdminLog)return;const m=get("settings-modal");m&&(m.classList.contains(
"modal-open")||m.classList.contains("modal-prep"))&&hideModal("settings-modal"),showModal("bot-log-m\
odal"),location.pathname!=="/admin-bot-logs"&&history.pushState({modal:"admin-bot-logs"},"","/admin-\
bot-logs"),window.BotAdminLog.bind(),await window.BotAdminLog.openList()},"openBotLogModal");window.
openBotLogModal=Qn,window.closeBotLogModal=(m=!1)=>{get("bot-log-modal")&&hideModal("bot-log-modal"),
!m&&location.pathname==="/admin-bot-logs"&&history.back()},get("bot-log-open")&&(get("bot-log-open").
onclick=()=>{Qn()}),get("bot-log-close")&&(get("bot-log-close").onclick=()=>window.closeBotLogModal()),
window.closeBotAdminModal=(m=!1)=>{(get("bot-admin-modal")||fi)&&hideModal("bot-admin-modal"),!m&&location.
pathname==="/admin-bots"&&history.back()},get("bot-admin-open")&&(get("bot-admin-open").onclick=()=>{
Yn()}),get("bot-admin-close")&&(get("bot-admin-close").onclick=()=>closeBotAdminModal()),get("bot-ad\
min-search-btn")&&(get("bot-admin-search-btn").onclick=async()=>{await Tn(get("bot-admin-search")?get(
"bot-admin-search").value.trim():"")}),get("bot-admin-refresh-btn")&&(get("bot-admin-refresh-btn").onclick=
async()=>{await Tn("")}),get("bot-admin-search")&&get("bot-admin-search").addEventListener("keydown",
async m=>{m.key==="Enter"&&await Tn(get("bot-admin-search").value.trim())}),get("bot-admin-list")&&(get(
"bot-admin-list").onclick=async m=>{const h=m.target.closest("button");if(!h)return;const y=h.getAttribute(
"data-user");if(!y)return;let v;if(h.classList.contains("bot-toggle-detect")){const _=h.getAttribute(
"data-enabled")!=="1";v=await apiFetch("/api/bot/update",{method:"POST",headers:{"Content-Type":"app\
lication/json"},body:JSON.stringify({username:y,action:"toggle_detection",enabled:_})})}else if(h.classList.
contains("bot-toggle-ban"))if(h.getAttribute("data-banned")==="1")v=await apiFetch("/api/bot/update",
{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({username:y,action:"u\
nban"})});else{if(!confirm(`\u30E6\u30FC\u30B6\u30FC ${y} \u3092BAN\u3057\u307E\u3059\u304B\uFF1F`))
return;v=await apiFetch("/api/bot/update",{method:"POST",headers:{"Content-Type":"application/json"},
body:JSON.stringify({username:y,action:"ban",reason:"Admin ban"})})}else if(h.classList.contains("bo\
t-toggle-unban-linked")){if(!confirm(`\u30E6\u30FC\u30B6\u30FC ${y} \u306E\u9023\u9396BAN\u3092\u89E3\u9664\u3057\u307E\u3059\u304B\uFF1F`))
return;v=await apiFetch("/api/bot/update",{method:"POST",headers:{"Content-Type":"application/json"},
body:JSON.stringify({username:y,action:"unban_linked"})})}else if(h.classList.contains("bot-delete-a\
ccount")){if(!confirm(`\u30E6\u30FC\u30B6\u30FC ${y} \u306E\u30A2\u30AB\u30A6\u30F3\u30C8\u3092\u5B8C\u5168\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F
\u95A2\u9023\u30C7\u30FC\u30BF\u3082\u5373\u6642\u524A\u9664\u3055\u308C\u3001\u3053\u306E\u64CD\u4F5C\u306F\u53D6\u308A\u6D88\u305B\u307E\u305B\u3093\u3002`))
return;v=await apiFetch("/api/bot/update",{method:"POST",headers:{"Content-Type":"application/json"},
body:JSON.stringify({username:y,action:"delete_account"})})}if(v){if(v.status===404)showToast(`\u30E6\u30FC\u30B6\u30FC ${y}\
 \u306F\u65E2\u306B\u898B\u3064\u304B\u308A\u307E\u305B\u3093\uFF08\u524A\u9664\u3055\u308C\u305F\u53EF\u80FD\u6027\u304C\u3042\u308A\u307E\u3059\uFF09`,
"error",!0);else if(v.ok){if(h.classList.contains("bot-delete-account")&&(showToast(`\u30E6\u30FC\u30B6\u30FC ${y}\
 \u3092\u524A\u9664\u3057\u307E\u3057\u305F`,"success"),y===currentUsername)){location.href="/";return}}else{
let _={};try{_=await v.json()}catch{}showToast(_.error==="admin_account"?"\u7BA1\u7406\u8005\u30A2\u30AB\u30A6\u30F3\u30C8\u306F\u524A\u9664\u3067\u304D\u307E\u305B\u3093":
_.error||"\u30A8\u30E9\u30FC\u304C\u767A\u751F\u3057\u307E\u3057\u305F","error",!0)}await Tn(get("bo\
t-admin-search")?get("bot-admin-search").value.trim():"")}});const en={"/settings":{id:"settings-mod\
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
l",open:l(()=>window.openMathStepsModal(),"open")},"/admin-bots":{id:"bot-admin-modal",open:l(()=>Yn(),
"open")},"/admin-bot-logs":{id:"bot-log-modal",open:l(()=>Qn(),"open")}};en["/gem"]=en["/skill"];const hi=l(
(m,h=!1)=>{switch(m){case"settings-modal":ct(h);break;case"upload-modal":closeUploadModal(h);break;case"\
image-split-modal":closeImageSplit();break;case"image-split-compression-modal":hideModal(m);break;case"\
camera-capture-modal":closeCameraCaptureModal(h?{skipHistory:!0}:{});break;case"history-modal":window.
closeHistoryModal&&window.closeHistoryModal(h);break;case"lib-modal":window.closeLibModal&&window.closeLibModal(
h);break;case"branch-modal":window.closeBranchModal&&window.closeBranchModal(h);break;case"batch-mod\
al":window.closeBatchModal&&window.closeBatchModal(h);break;case"rich-paste-modal":window.closeRichPasteModal&&
window.closeRichPasteModal(h);break;case"marker-modal":window.closeMarkerModal&&window.closeMarkerModal(
h);break;case"thread-modal":window.closeThreadModal&&window.closeThreadModal(h);break;case"model-mod\
al":window.closeModelModal&&window.closeModelModal(h);break;case"token-detail-modal":closeTokenDetail(
h);break;case"encryption-status-modal":closeEncryptionModal(h);break;case"python-exec-modal":closePythonExecDetail(
h);break;case"skill-modal":window.closeSkillModal&&window.closeSkillModal(h);break;case"project-moda\
l":window.closeProjectModal?window.closeProjectModal(h):hideModal(m);break;case"move-thread-project-\
modal":window.closeMoveThreadProjectModal?window.closeMoveThreadProjectModal():hideModal(m);break;case"\
compression-modal":window.closeCompressionModal&&window.closeCompressionModal(h);break;case"math-ste\
ps-config-modal":window.closeMathStepsModal?window.closeMathStepsModal(h):hideModal(m);break;case"bo\
t-admin-modal":window.closeBotAdminModal&&window.closeBotAdminModal(h);break;case"bot-log-modal":window.
closeBotLogModal&&window.closeBotLogModal(h);break;case"mcp-decision-modal":typeof submitMcpDecision==
"function"?submitMcpDecision("deny"):hideModal(m);break;case"api-key-required-modal":{const v=get("a\
pi-key-modal-cancel-btn");v&&typeof v.onclick=="function"?v.click():hideModal(m);break}case"lyria-st\
udio-modal":window.closeLyriaStudio&&window.closeLyriaStudio();break;case"voice-studio-modal":window.
AudioSettingsPopover&&window.AudioSettingsPopover.close();break;case"version-update-modal":const y=localStorage.
getItem("app_version")||"";y&&localStorage.setItem("version_notified",y),hideModal(m);break;default:
hideModal(m);break}},"closeModalById");window.addEventListener("popstate",m=>{var A,M;const h=(A=m.state)==
null?void 0:A.settingsModelPicker;if(location.pathname==="/settings"&&settingsModelPickerTargets.includes(
h)){const $=l(()=>openSettingsModelPicker(h,!0),"restorePicker");(M=get("settings-modal"))!=null&&M.
classList.contains("modal-open")?$():window.openSettingsModal().then(()=>{var B;location.pathname===
"/settings"&&((B=history.state)==null?void 0:B.settingsModelPicker)===h&&$()});return}settingsModelPickerTarget&&
window.closeModelModal(!0);let y=!1;Object.values(en).forEach($=>{const B=get($.id);B&&B.classList.contains(
"modal-open")&&location.pathname!==Object.keys(en).find(F=>en[F].id===$.id)&&(hi($.id,!0),y=!0)});const v=location.
pathname.match(/^\/c\/(.+)$/),_=location.pathname.match(/^\/p\/(.+)$/);if(v){const $=decodeURIComponent(
v[1]);String(currentThreadId)!==String($)&&loadMessages($,{skipHistory:!0})}else if(_){const $=decodeURIComponent(
_[1]);typeof window.openProjectView=="function"&&window.openProjectView($,{skipHistory:!0})}else location.
pathname==="/"&&(typeof window.closeProjectView=="function"&&window.closeProjectView({skipHistory:!0}),
currentThreadId&&startNewChat({skipHistory:!0}));const L=en[location.pathname];if(L){const $=get(L.id);
$&&!$.classList.contains("modal-open")&&L.open()}}),document.addEventListener("keydown",m=>{m.key===
"Escape"&&settingsModelPickerTarget&&(m.preventDefault(),window.closeModelModal())});const gi=location.
pathname;en[gi]&&(history.replaceState({},"","/"),setTimeout(()=>en[gi].open(),500)),get("easy-login\
-generate")&&(get("easy-login-generate").onclick=async()=>{const m=get("easy-login-mins"),h=m?parseInt(
m.value||"5",10):5;if(!confirm(`\u7C21\u6613\u30ED\u30B0\u30A4\u30F3\u3092${h}\u5206\u9593\u6709\u52B9\u306B\u3057\u307E\u3059\u304B\uFF1F`))
return;const v=await(await apiFetch("/api/easy_login",{method:"POST",headers:{"Content-Type":"applic\
ation/json"},body:JSON.stringify({minutes:h})})).json();v&&v.temp_password?(get("easy-login-code").textContent=
v.temp_password,get("easy-login-exp").textContent=v.expires_at||"",get("easy-login-result").classList.
remove("hidden")):showToast("\u7C21\u6613\u30ED\u30B0\u30A4\u30F3\u306E\u767A\u884C\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}),get("easy-login-cancel")&&(get("easy-login-cancel").onclick=async()=>{if(!confirm("\u73FE\u5728\u306E\
\u4E00\u6642\u30D1\u30B9\u30EF\u30FC\u30C9\u767A\u884C\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3059\u304B\uFF1F"))
return;const h=await(await apiFetch("/api/easy_login",{method:"POST",headers:{"Content-Type":"applic\
ation/json"},body:JSON.stringify({cancel:!0})})).json();if(h&&h.cancelled){const y=get("easy-login-r\
esult");y&&y.classList.add("hidden"),showToast("\u7C21\u6613\u30ED\u30B0\u30A4\u30F3\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F",
"success")}else showToast("\u30AD\u30E3\u30F3\u30BB\u30EB\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)});const zi=4,Vi=5*1024*1024;function bi(m,h,y){let v=[];const _=l(()=>{y&&(y.innerHTML="",
v.forEach((L,A)=>{const M=document.createElement("div");M.className="relative w-16 h-16 rounded bord\
er border-gray-600 overflow-hidden";const $=document.createElement("img");$.src=L.url,$.alt=L.file.name,
$.className="w-full h-full object-cover";const B=document.createElement("button");B.type="button",B.
className="absolute top-0 right-0 bg-black/70 text-white text-[10px] leading-none px-1 py-0.5",B.textContent=
"\xD7",B.onclick=()=>{URL.revokeObjectURL(L.url),v.splice(A,1),_()},M.appendChild($),M.appendChild(B),
y.appendChild(M)}))},"render");return m&&h&&(m.onclick=()=>h.click(),h.onchange=L=>{for(const A of Array.
from(L.target.files||[])){if(!/^image\/(png|jpeg|webp|gif)$/.test(A.type)){showToast("PNG\u30FBJPEG\u30FBWebP\u30FB\
GIF \u306E\u753B\u50CF\u3092\u9078\u629E\u3057\u3066\u304F\u3060\u3055\u3044","error",!0);continue}if(A.
size>Vi){showToast("\u753B\u50CF\u306F1\u679A5MB\u307E\u3067\u3067\u3059","error",!0);continue}if(v.
length>=zi){showToast("\u6DFB\u4ED8\u3067\u304D\u308B\u753B\u50CF\u306F4\u679A\u307E\u3067\u3067\u3059",
"error",!0);break}v.push({file:A,url:URL.createObjectURL(A)})}L.target.value="",_()}),{files:l(()=>v.
map(L=>L.file),"files"),clear:l(()=>{v.forEach(L=>URL.revokeObjectURL(L.url)),v=[],_()},"clear")}}l(
bi,"createFbImagePicker");async function yi(m,h){try{const y=new FormData;return h.forEach(v=>y.append(
"images",v,v.name)),(await apiFetch(m,{method:"POST",body:y})).ok}catch{return!1}}l(yi,"uploadFbImag\
es");const vi=bi(get("fb-images-add"),get("fb-images-input"),get("fb-images-list"));function Ji(m){const h=String(
m||"");if(!h)return;const y=`[data-feedback-id="${h.replace(/["\\]/g,"\\$&")}"]`,v=l(()=>document.querySelector(
y),"findRow"),_=l(()=>{const B=v();return B?(B.hidden&&(get("fb-search")&&(get("fb-search").value=""),
get("fb-admin-search")&&(get("fb-admin-search").value=""),get("fb-admin-status-filter")&&(get("fb-ad\
min-status-filter").value="all"),Rn(),Mn()),typeof jumpToSetting=="function"?jumpToSetting("feedback",
B):(B.scrollIntoView({behavior:"smooth",block:"center"}),B.classList.add("settings-jump-highlight"),
setTimeout(()=>B.classList.remove("settings-jump-highlight"),2e3)),!0):!1},"reveal");if(_())return;const L=get(
"settings-modal");!(L&&(L.classList.contains("modal-open")||L.classList.contains("modal-prep")))&&typeof window.
openSettingsModal=="function"&&window.openSettingsModal();let M=0;const $=setInterval(()=>{M++,(_()||
M>=40)&&clearInterval($)},150)}l(Ji,"openFeedbackById"),get("fb-submit").onclick=async()=>{const m=get(
"fb-title").value.trim(),h=get("fb-message").value.trim();if(!h){showToast("\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u5185\u5BB9\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}const y=l(B=>{try{window.ActivityLog&&window.ActivityLog.log("change",{tab:"feedb\
ack",state:B})}catch{}},"logFeedback"),v={title:m,message:h,client:"web",version:window.CHAT_CONFIG&&
window.CHAT_CONFIG.appVersion||""},_=get("fb-attach-logs"),L=_&&_.checked&&window.ActivityLog?window.
ActivityLog.feedbackPayload():null;L&&(v.client_logs=L);const A=get("fb-attach-chat"),M=!!(A&&A.checked);
if(M&&!currentThreadId){showToast("\u30B3\u30D4\u30FC\u3092\u9001\u4FE1\u3059\u308B\u30C1\u30E3\u30C3\u30C8\u304C\u958B\u304B\u308C\u3066\u3044\u307E\u305B\u3093",
"error",!0);return}M&&(v.chat_copy=window.ActivityLog?window.ActivityLog.chatCopyPayload(currentThreadId):
{client:"web",thread_id:String(currentThreadId)});const $=typeof window.showTopProgress=="function"?
window.showTopProgress("\u9001\u4FE1\u5185\u5BB9\u3092\u6E96\u5099\u3057\u3066\u3044\u307E\u3059"):null;
$==null||$.set(8,"\u9001\u4FE1\u5185\u5BB9\u3092\u6E96\u5099\u3057\u3066\u3044\u307E\u3059"),y("star\
t");try{$==null||$.set(22,"\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u3092\u9001\u4FE1\u3057\u3066\u3044\u307E\u3059"),
$==null||$.ramp(58,"\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u3092\u9001\u4FE1\u3057\u3066\u3044\u307E\u3059");
const B=await apiFetch("/api/feedback",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.
stringify(v)}),F=B.ok?await B.clone().json().catch(()=>({})):{};$==null||$.set(B.ok?62:92,B.ok?"\u30D5\u30A3\u30FC\u30C9\
\u30D0\u30C3\u30AF\u3092\u53D7\u3051\u4ED8\u3051\u307E\u3057\u305F":"\u9001\u4FE1\u7D50\u679C\u3092\u78BA\u8A8D\u3057\u3066\u3044\u307E\u3059");
const V=vi.files(),te={count:V.length,saved:!0};B.ok&&te.count&&($==null||$.set(68,`\u753B\u50CF\u3092\u9001\u4FE1\u3057\u3066\u3044\u307E\u3059\uFF08${te.
count}\u679A\uFF09`),$==null||$.ramp(90,`\u753B\u50CF\u3092\u9001\u4FE1\u3057\u3066\u3044\u307E\u3059\uFF08${te.
count}\u679A\uFF09`),te.saved=await yi(`/api/feedback/${F.public_id}/images`,V)),$==null||$.set(92,"\
\u9001\u4FE1\u7D50\u679C\u3092\u78BA\u8A8D\u3057\u3066\u3044\u307E\u3059");const X=B.ok&&F.public_id?
F:null;if(!(window.ActivityLog?await window.ActivityLog.reportFeedback(B,L,M,te,X?()=>Ji(X.public_id):
null):B.ok)){y("error"),$==null||$.fail("\u9001\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F");return}
y("done"),$==null||$.done("\u9001\u4FE1\u3057\u307E\u3057\u305F"),get("fb-title").value="",get("fb-m\
essage").value="",vi.clear(),A&&(A.checked=!1),_&&(_.checked=!0),bn()}catch{y("error"),$==null||$.fail(
"\u9001\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F"),showToast("\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u306E\u9001\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}};async function wi(m){if(!confirm(`\u3053\u306E\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u3092\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F
\u4E00\u7DD2\u306B\u9001\u4FE1\u3057\u305F\u64CD\u4F5C\u30ED\u30B0\u3068\u30C1\u30E3\u30C3\u30C8\u306E\u30B3\u30D4\u30FC\u3082\u524A\u9664\u3055\u308C\u307E\u3059\u3002`))
return;if(!(await apiFetch(`/api/feedback/${m}`,{method:"DELETE"})).ok){showToast("\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u3092\u524A\u9664\u3067\u304D\u307E\u305B\u3093\u3067\u3057\
\u305F","error",!0);return}showToast("\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u3092\u524A\u9664\u3057\u307E\u3057\u305F",
"success"),bn()}l(wi,"deleteFeedback");const Ki="\u4FDD\u5B58\u671F\u9593\u5185\u306E\u64CD\u4F5C\u30ED\u30B0\u3092\u4E00\u7DD2\u306B\u9001\u4FE1\u3059\u308B";
let Zn=[];function xi(m,h){const y=m.replies||[];return y.length?`<div class="fb-replies mt-2 space-\
y-2 border-l-2 border-gray-700 pl-2">${y.map(v=>{const _=v.role==="admin"?h&&v.author?`\u7BA1\u7406\u8005 (${v.
author})`:"\u7BA1\u7406\u8005":h?"\u9001\u4FE1\u8005":"\u3042\u306A\u305F",L=h?[v.log_file&&`\u64CD\u4F5C\u30ED\u30B0: ${v.
log_file}`,v.chat_file&&`\u30C1\u30E3\u30C3\u30C8\u306E\u30B3\u30D4\u30FC: ${v.chat_file}`,v.image_dir&&
`\u6DFB\u4ED8\u753B\u50CF\uFF08${v.image_count}\u679A\uFF09: ${v.image_dir}`]:[v.image_count&&`\u6DFB\u4ED8\u753B\u50CF:\
 ${v.image_count}\u679A`];return`<div class="text-[11px]"><div class="text-gray-400">${escapeHtml(_)}\
 / ${escapeHtml(v.created_at||"")}</div><div class="text-sm whitespace-pre-wrap ${v.role==="admin"?"\
text-green-300":"text-gray-200"}">${escapeHtml(v.message)}</div>${L.filter(Boolean).map(A=>`<div cla\
ss="${h?"text-amber-300":"text-gray-400"}">${escapeHtml(A)}</div>`).join("")}</div>`}).join("")}</di\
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
                            <span class="block text-xs font-bold text-white">${Ki}</span>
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
                </div>`}l(ki,"feedbackReplyFormHtml");function _i(m,h){const y=h.querySelector(".fb-\
reply-form");if(!y)return;const v=y.querySelector(".fb-reply-logs"),_=y.querySelector(".fb-reply-log\
s-note"),L=!!(window.ActivityLog&&window.ActivityLog.canAttach());v.disabled=!L,_.textContent=L?"\u30C1\u30A7\u30C3\
\u30AF\u3057\u305F\u3068\u304D\u3060\u3051\u3001\u300C\u30ED\u30B0\u306E\u53CE\u96C6\u3092\u5F37\u5316\u300D\u3067\u8A18\u9332\u3057\u305F\u4FDD\u5B58\u671F\u9593\u5185\u306E\u30ED\u30B0\u3092\u8FD4\u4FE1\u3068\u4E00\u7DD2\u306B\u9001\u4FE1\u3057\u307E\u3059\u3002":
"\u300C\u30ED\u30B0\u306E\u53CE\u96C6\u3092\u5F37\u5316\u300D\u304C\u30AA\u30D5\u306E\u305F\u3081\u3001\u30ED\u30B0\u306F\u9001\u4FE1\u3067\u304D\u307E\u305B\u3093\u3002";
const A=bi(y.querySelector(".fb-reply-images-add"),y.querySelector(".fb-reply-images-input"),y.querySelector(
".fb-reply-images-list"));Zn.push(A);const M=y.querySelector(".fb-reply-send");M.onclick=async()=>{const $=y.
querySelector(".fb-reply-message").value.trim();if(!$){showToast("\u8FD4\u4FE1\u5185\u5BB9\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}const B={message:$,client:"web",version:window.CHAT_CONFIG&&window.CHAT_CONFIG.appVersion||
""},F=v.checked&&window.ActivityLog?window.ActivityLog.feedbackPayload():null;F&&(B.client_logs=F);const V=y.
querySelector(".fb-reply-chat").checked;if(V&&!currentThreadId){showToast("\u30B3\u30D4\u30FC\u3092\u9001\u4FE1\u3059\u308B\u30C1\u30E3\u30C3\u30C8\u304C\u958B\u304B\u308C\u3066\u3044\u307E\u305B\u3093",
"error",!0);return}V&&(B.chat_copy=window.ActivityLog?window.ActivityLog.chatCopyPayload(currentThreadId):
{client:"web",thread_id:String(currentThreadId)});const te=A.files();M.disabled=!0;try{const X=await apiFetch(
`/api/feedback/${m.public_id}/replies`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.
stringify(B)}),K=await X.json().catch(()=>({}));if(!X.ok){showToast(K.error||"\u8FD4\u4FE1\u3092\u9001\u4FE1\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F",
"error",!0);return}const ie=!te.length||await yi(`/api/feedback/${m.public_id}/replies/${K.reply_id}\
/images`,te),Z=[];if(F&&K.logs_saved===!1&&Z.push("\u30ED\u30B0"),ie||Z.push("\u753B\u50CF"),V&&K.chat_copy_saved!==
!0&&Z.push("\u30C1\u30E3\u30C3\u30C8\u306E\u30B3\u30D4\u30FC"),Z.length)showToast(`\u8FD4\u4FE1\u3092\u9001\u4FE1\u3057\u307E\u3057\u305F\uFF08${Z.
join("\u3068")}\u306F\u4FDD\u5B58\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\uFF09`,"error",!0);else{
const fe=["\u8FD4\u4FE1"];V&&fe.push("\u30C1\u30E3\u30C3\u30C8\u306E\u30B3\u30D4\u30FC"),F&&fe.push(
`\u4FDD\u5B58\u671F\u9593\u5185\u306E\u30ED\u30B0\uFF08${typeof K.logs_count=="number"?K.logs_count:
F.entries.length}\u4EF6\uFF09`),te.length&&fe.push(`\u753B\u50CF\uFF08${te.length}\u679A\uFF09`),showToast(
fe.join(fe.length>2?"\u3001":"\u3068")+"\u3092\u9001\u4FE1\u3057\u307E\u3057\u305F","success")}bn()}finally{
M.disabled=!1}}}l(_i,"bindFeedbackReply");let Dt=[],gn=!1;const Xi="\u6DFB\u4ED8\u3057\u305F\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u4E00\u89A7\u3068\u95A2\u9023\u753B\u50CF\u306E\u5185\u5BB9\u3092\u78BA\u8A8D\u3057\u3001\u5168\u4F53\u306E\u6982\u8981\u3001\
\u4E3B\u306A\u8981\u671B\u30FB\u4E0D\u5177\u5408\u306E\u50BE\u5411\u3001\u512A\u5148\u5EA6\u3084\u5BFE\u5FDC\u72B6\u6CC1\u304C\u5206\u304B\u308B\u3088\u3046\u306B\u8981\u7D04\u3057\u3066\u304F\u3060\u3055\u3044\u3002",
Yi="\u6DFB\u4ED8\u3057\u305F\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u4E00\u89A7\u306E\u5185\u5BB9\u3092\u78BA\u8A8D\u3057\u3001\u5168\u4F53\u306E\u6982\u8981\u3001\u4E3B\u306A\u8981\u671B\u30FB\u4E0D\u5177\u5408\u306E\u50BE\u5411\u3001\u512A\u5148\u5EA6\u3084\u5BFE\u5FDC\u72B6\u6CC1\u304C\u5206\u304B\u308B\u3088\u3046\u306B\u8981\u7D04\u3057\u3066\u304F\u3060\u3055\u3044\u3002";
function Qi(m,h){const y=[m.public_id||"",m.title||"",m.message||"",m.status||"",m.status==="resolve\
d_unreleased"?"resolved\uFF08non-released\uFF09":"",m.created_at||""];return h&&(m.agent_name&&y.push(
`agent:${m.agent_name}`),m.handled_by&&y.push(m.handled_by),m.user_id!==void 0&&m.user_id!==null&&y.
push(`user:${m.user_id}`)),(m.replies||[]).forEach(v=>{y.push(v.message||""),h&&v.author&&y.push(v.author)}),
y.join(`
`).toLowerCase()}l(Qi,"feedbackSearchHaystack");function ei(m,h,y){const v=String(h||"").trim().toLowerCase().
split(/\s+/).filter(Boolean);if(!v.length)return!0;const _=Qi(m,y);return v.every(L=>_.includes(L))}
l(ei,"feedbackMatchesQuery");function Si(m,h){const y=m.status||"new";return h==="all"||(h==="unreso\
lved"?["new","in_review","replied"].includes(y):y===h)}l(Si,"feedbackMatchesStatus");function Rn(){const m=get(
"fb-list"),h=get("fb-empty"),y=get("fb-summarize-btn");if(!m)return;const v=get("fb-search")?get("fb\
-search").value:"",_=typeof Dt!="undefined"&&Array.isArray(Dt)?Dt:[],L=new Map(_.map($=>[String($.public_id||
$.id||""),$]));let A=0;m.querySelectorAll("[data-feedback-id]").forEach($=>{const B=L.get($.dataset.
feedbackId||""),F=!B||ei(B,v,!1);$.hidden=!F,F&&A++});const M=typeof gn!="undefined"&&gn;h&&h.classList.
toggle("hidden",M||A!==0),y&&(y.disabled=A===0)}l(Rn,"filterUserFeedback");function Mn(){const m=get(
"fb-admin-list"),h=get("fb-admin-empty"),y=get("fb-admin-summarize-btn");if(!m)return;const v=get("f\
b-admin-status-filter")?get("fb-admin-status-filter").value:"all",_=get("fb-admin-search")?get("fb-a\
dmin-search").value:"",L=typeof Dt!="undefined"&&Array.isArray(Dt)?Dt:[],A=new Map(L.map($=>[String(
$.public_id||$.id||""),$]));let M=0;m.querySelectorAll("[data-feedback-status]").forEach($=>{const B=A.
get($.dataset.feedbackId||""),F=B?Si(B,v):v==="all"||(v==="unresolved"?["new","in_review","replied"].
includes($.dataset.feedbackStatus):$.dataset.feedbackStatus===v),V=!B||ei(B,_,!0),te=F&&V;$.hidden=!te,
te&&M++}),h&&h.classList.toggle("hidden",M!==0),y&&(y.disabled=M===0)}l(Mn,"filterAdminFeedback");function Zi(m,h){
const y=[`# \u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u4E00\u89A7\uFF08${m.length}\u4EF6\uFF09`,""];
return m.forEach((v,_)=>{const L=String(v.public_id||v.id||""),A=v.status==="resolved_unreleased"?"r\
esolved\uFF08non-released\uFF09":v.status||"new";y.push(`## ${_+1}. ${v.title||"No Title"}`),y.push(
`- ID: ${L}`),y.push(`- \u30B9\u30C6\u30FC\u30BF\u30B9: ${A}`),v.created_at&&y.push(`- \u4F5C\u6210\u65E5\u6642: ${v.
created_at}`);const M=Array.isArray(v.images)?v.images:[];M.length&&y.push(`- \u6DFB\u4ED8\u753B\u50CF: ${M.
map(B=>`feedback_${L}_${B}`).join(", ")}`),y.push("","### \u672C\u6587",String(v.message||""),"");const $=Array.
isArray(v.replies)?v.replies:[];$.length&&(y.push("### \u8FD4\u4FE1",""),$.forEach((B,F)=>{const V=B.
role==="admin"?h&&B.author?`\u7BA1\u7406\u8005 (${B.author})`:"\u7BA1\u7406\u8005":h?"\u9001\u4FE1\u8005":
"\u3042\u306A\u305F";y.push(`#### \u8FD4\u4FE1 ${F+1}\uFF08${V}${B.created_at?` / ${B.created_at}`:""}\
\uFF09`);const te=Array.isArray(B.images)?B.images:[];te.length&&y.push(`- \u6DFB\u4ED8\u753B\u50CF: ${te.
map(X=>`feedback_${L}_reply_${B.id}_${X}`).join(", ")}`),y.push("",String(B.message||""),"")}))}),y.
join(`
`)}l(Zi,"buildFeedbackSummaryMarkdown");function es(m){const h=String(m||"").split(".").pop().toLowerCase();
return h==="png"?"image/png":h==="jpg"||h==="jpeg"?"image/jpeg":h==="webp"?"image/webp":h==="gif"?"i\
mage/gif":"application/octet-stream"}l(es,"feedbackImageMimeFromName");async function Ci(m,h){const y=m&&
get("fb-admin-status-filter")?get("fb-admin-status-filter").value:"all",v=m?get("fb-admin-search")?get(
"fb-admin-search").value:"":get("fb-search")?get("fb-search").value:"",L=(typeof Dt!="undefined"&&Array.
isArray(Dt)?Dt:[]).filter(M=>(!m||Si(M,y))&&ei(M,v,m));if(!L.length){showToast("\u8981\u7D04\u5BFE\u8C61\u306E\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u304C\u3042\u308A\u307E\u305B\u3093",
"error",!0);return}const A=h?h.innerHTML:"";h&&(h.disabled=!0,h.innerHTML='<i class="fas fa-spinner \
fa-spin mr-1"></i>\u6E96\u5099\u4E2D...');try{const M=new Date,$=l(ge=>String(ge).padStart(2,"0"),"p\
ad"),B=`${M.getFullYear()}${$(M.getMonth()+1)}${$(M.getDate())}_${$(M.getHours())}${$(M.getMinutes())}${$(
M.getSeconds())}`,F=Zi(L,m),V=new File([F],`feedback_summary_${B}.md`,{type:"text/markdown;charset=u\
tf-8",lastModified:Date.now()}),te=[];L.forEach(ge=>{const be=String(ge.public_id||ge.id||"");be&&((Array.
isArray(ge.images)?ge.images:[]).forEach(Pe=>{te.push({url:`/api/feedback/${encodeURIComponent(be)}/\
images/${encodeURIComponent(Pe)}`,filename:`feedback_${be}_${Pe}`})}),(Array.isArray(ge.replies)?ge.
replies:[]).forEach(Pe=>{!Pe||!Pe.id||(Array.isArray(Pe.images)?Pe.images:[]).forEach(Je=>{te.push({
url:`/api/feedback/${encodeURIComponent(be)}/replies/${encodeURIComponent(Pe.id)}/images/${encodeURIComponent(
Je)}`,filename:`feedback_${be}_reply_${Pe.id}_${Je}`})})}))});const X=[];let K=0;for(const ge of te)
try{const be=await apiFetch(ge.url);if(!be.ok){K++;continue}const Pe=be.headers?be.headers.get("cont\
ent-type"):null,Je=Pe&&Pe.startsWith("image/")?Pe:es(ge.filename),et=await be.arrayBuffer();X.push(new File(
[et],ge.filename,{type:Je,lastModified:Date.now()}))}catch{K++}const ie=X.length?Xi:Yi,Z=get("prompt\
-input");if(Z){const ge=Z.value||"";Z.value=ge.trim()?`${ge.trimEnd()}

${ie}`:ie,Z.dispatchEvent(new Event("input",{bubbles:!0}))}typeof ct=="function"&&ct();const fe=[V,...X];
if(await handleFiles(fe,{openModal:!1}),Z)try{Z.focus()}catch{}const le=X.length?`\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\uFF08${L.
length}\u4EF6\u30FB\u753B\u50CF${X.length}\u679A\uFF09`:`\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\uFF08${L.
length}\u4EF6\uFF09`;K>0?showToast(`${le}\u3092\u30C1\u30E3\u30C3\u30C8\u306B\u6DFB\u4ED8\u3057\u307E\u3057\u305F\uFF08\u753B\u50CF${K}\
\u679A\u306E\u53D6\u5F97\u306B\u5931\u6557\uFF09\u3002\u5185\u5BB9\u3092\u78BA\u8A8D\u3057\u3066\u9001\u4FE1\u3057\u3066\u304F\u3060\u3055\u3044\u3002`,
"info"):showToast(`${le}\u3092\u30C1\u30E3\u30C3\u30C8\u306B\u6DFB\u4ED8\u3057\u307E\u3057\u305F\u3002\u5185\u5BB9\u3092\u78BA\u8A8D\u3057\u3066\u9001\u4FE1\u3057\u3066\u304F\u3060\u3055\u3044\u3002`,
"success")}catch(M){console.error("[FeedbackSummary] failed:",M),showToast("\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u306E\u8981\u7D04\u6E96\u5099\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}finally{h&&(h.innerHTML=A,h.disabled=!1),Rn(),Mn()}}l(Ci,"prepareFeedbackSummaryInChat"),
get("fb-search")&&(get("fb-search").oninput=Rn),get("fb-summarize-btn")&&(get("fb-summarize-btn").onclick=
()=>Ci(!1,get("fb-summarize-btn"))),get("fb-admin-status-filter")&&(get("fb-admin-status-filter").onchange=
Mn),get("fb-admin-search")&&(get("fb-admin-search").oninput=Mn),get("fb-admin-summarize-btn")&&(get(
"fb-admin-summarize-btn").onclick=()=>Ci(!0,get("fb-admin-summarize-btn")));let ti=0,Ti=!1;function Mi(m,h=3){
const y=[{meta:52,title:68,body1:96,body2:74},{meta:46,title:60,body1:92,body2:64},{meta:58,title:74,
body1:98,body2:80}];return Array.from({length:h},(v,_)=>{const L=y[_%y.length],A=m?'<div class="fb-s\
keleton-actions"><div class="fb-skeleton-pill fb-skeleton-shimmer" style="width:6rem"></div><div cla\
ss="fb-skeleton-pill fb-skeleton-shimmer" style="width:4.5rem"></div><div class="fb-skeleton-pill fb\
-skeleton-shimmer" style="width:3rem"></div></div>':'<div class="fb-skeleton-line fb-skeleton-meta f\
b-skeleton-shimmer" style="width:28%"></div>';return`<div class="fb-skeleton-item" aria-hidden="true\
"><div class="fb-skeleton-line fb-skeleton-meta fb-skeleton-shimmer" style="width:${L.meta}%"></div>\
<div class="fb-skeleton-line fb-skeleton-title fb-skeleton-shimmer" style="width:${L.title}%"></div>\
<div class="fb-skeleton-line fb-skeleton-body fb-skeleton-shimmer" style="width:${L.body1}%"></div><\
div class="fb-skeleton-line fb-skeleton-body fb-skeleton-shimmer" style="width:${L.body2}%"></div>${A}\
</div>`}).join("")}l(Mi,"buildFeedbackSkeletonHtml");function ts(){const m=get("fb-list"),h=get("fb-\
empty"),y=get("fb-summarize-btn"),v=get("fb-admin-panel"),_=get("fb-admin-list"),L=get("fb-admin-emp\
ty"),A=get("fb-admin-summarize-btn");gn||!!(v&&!v.classList.contains("hidden"))?(L&&L.classList.add(
"hidden"),A&&(A.disabled=!0),_&&(_.setAttribute("aria-busy","true"),_.innerHTML=Mi(!0)),h&&h.classList.
add("hidden")):(h&&h.classList.add("hidden"),y&&(y.disabled=!0),m&&(m.setAttribute("aria-busy","true"),
m.innerHTML=Mi(!1)))}l(ts,"renderFeedbackLoadingSkeleton");function ns(m){if(!m)return;m.innerHTML="";
const h=document.createElement("div");h.className="p-2 rounded border border-gray-700 bg-gray-800/50\
 flex items-center justify-between gap-2 text-xs text-gray-300";const y=document.createElement("span");
y.textContent="\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u4E00\u89A7\u306E\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002";
const v=document.createElement("button");v.type="button",v.className="bg-gray-700 hover:bg-gray-600 \
text-white px-2 py-1 rounded text-xs shrink-0",v.textContent="\u518D\u8AAD\u307F\u8FBC\u307F",v.onclick=
()=>bn(),h.appendChild(y),h.appendChild(v),m.appendChild(h)}l(ns,"renderFeedbackLoadError");function Li(m){
if(!m)return"";const h=escapeHtml(m);return`<button type="button" class="fb-id-copy font-mono underl\
ine decoration-dotted underline-offset-2 hover:text-gray-200 cursor-pointer bg-transparent border-0 \
p-0 text-inherit" data-feedback-copy-id="${h}" title="\u30BF\u30C3\u30D7\u3057\u3066ID\u3092\u30B3\u30D4\u30FC" aria-label="ID\u3092\u30B3\u30D4\u30FC: ${h}\
">${h}</button>`}l(Li,"feedbackIdButtonHtml");function Ai(m,h){if(!m||!h)return;const y=m.querySelector(
".fb-id-copy");if(!y)return;const v=`ID: ${h}`;y.onclick=()=>{copyToClipboard(v,()=>showToast(`\u30B3\u30D4\u30FC\u3057\u307E\
\u3057\u305F: ${v}`,"success"),()=>showToast("ID\u306E\u30B3\u30D4\u30FC\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0))}}l(Ai,"bindFeedbackIdCopy");async function bn(){const m=++ti,h=get("fb-list"),y=get("fb\
-admin-panel"),v=get("fb-admin-list"),_=!Ti||(!h||!h.querySelector("[data-feedback-id]"))&&(!v||!v.querySelector(
"[data-feedback-id]"));_?ts():(h&&h.setAttribute("aria-busy","true"),v&&v.setAttribute("aria-busy","\
true"));let L;try{const M=await apiFetch("/api/feedback?all=1");if(!M.ok)throw new Error(`HTTP ${M.status}`);
L=await M.json()}catch(M){if(m!==ti)return;if(console.error("[feedback] load failed",M&&M.message?M.
message:M),h&&h.setAttribute("aria-busy","false"),v&&v.setAttribute("aria-busy","false"),_){const $=gn||
!!(y&&!y.classList.contains("hidden"));ns($?v:h)}return}if(m!==ti)return;Zn.forEach(M=>M.clear()),Zn=
[],Dt=Array.isArray(L.items)?L.items:[],gn=!!L.is_admin,Ti=!0;const A=get("fb-mine-controls");A&&A.classList.
toggle("hidden",gn),h&&(h.setAttribute("aria-busy","false"),h.innerHTML="",(L.items||[]).filter(M=>!L.
is_admin||M.user_id===void 0||M.user_id===null||!0).forEach(M=>{if(L.is_admin)return;const $=document.
createElement("div");$.className="p-2 rounded border border-gray-700 bg-gray-800/50",M.public_id?$.dataset.
feedbackId=String(M.public_id):M.id!==void 0&&M.id!==null&&($.dataset.feedbackId=String(M.id)),$.innerHTML=
`<div class="text-[11px] text-gray-400">ID: ${Li(M.public_id)} / ${M.created_at}</div><div class="fo\
nt-bold text-sm">${escapeHtml(M.title||"No Title")}</div><div class="text-sm whitespace-pre-wrap">${escapeHtml(
M.message)}</div><div class="text-[11px] text-gray-400 mt-1">Status: ${escapeHtml(M.status==="resolv\
ed_unreleased"?"resolved\uFF08non-released\uFF09":M.status)}</div>${M.image_count?`<div class="text-\
[11px] text-gray-400 mt-1">\u6DFB\u4ED8\u753B\u50CF: ${M.image_count}\u679A</div>`:""}${xi(M,!1)}${ki()}\
<div class="mt-2"><button type="button" class="fb-delete bg-red-700 hover:bg-red-600 text-white px-2\
 py-1 rounded text-[10px]">\u524A\u9664</button></div>`,Ai($,M.public_id);const B=$.querySelector(".\
fb-delete");B&&(B.onclick=()=>wi(M.public_id)),_i(M,$),h.appendChild($)})),Rn(),y&&v&&(v.setAttribute(
"aria-busy","false"),L.is_admin?(y.classList.remove("hidden"),v.innerHTML="",(L.items||[]).forEach(M=>{
const $=document.createElement("div");$.className="p-2 rounded border border-gray-700 bg-gray-800/50\
 space-y-2",$.dataset.feedbackStatus=M.status||"new",M.public_id?$.dataset.feedbackId=String(M.public_id):
M.id!==void 0&&M.id!==null&&($.dataset.feedbackId=String(M.id)),$.innerHTML=`
                                <div class="text-[11px] text-gray-400">ID: ${Li(M.public_id)} / ${M.
agent_name?`agent:${escapeHtml(M.agent_name)}`:`user:${M.user_id}`} / ${M.created_at}${M.handled_by?
` / \u5BFE\u5FDC: ${escapeHtml(M.handled_by)}`:""}</div>
                                <div class="font-bold text-sm">${escapeHtml(M.title||"No Title")}</d\
iv>
                                <div class="text-sm whitespace-pre-wrap">${escapeHtml(M.message)}</d\
iv>
                                ${[M.log_file&&`\u64CD\u4F5C\u30ED\u30B0: ${M.log_file}`,M.chat_file&&
`\u30C1\u30E3\u30C3\u30C8\u306E\u30B3\u30D4\u30FC: ${M.chat_file}`,M.image_dir&&`\u6DFB\u4ED8\u753B\u50CF\uFF08${M.
image_count}\u679A\uFF09: ${M.image_dir}`].filter(Boolean).map(te=>`<div class="text-[11px] text-amb\
er-300">${escapeHtml(te)}</div>`).join("")}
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
                            `;const B=$.querySelector(".fb-status");B&&(B.value=M.status||"new");const F=$.
querySelector(".fb-save");F&&(F.onclick=async()=>{const te=B?B.value:"new";await apiFetch(`/api/feed\
back/${M.public_id}/update`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(
{status:te})}),bn()});const V=$.querySelector(".fb-delete");V&&(V.onclick=()=>wi(M.public_id)),Ai($,
M.public_id),_i(M,$),v.appendChild($)}),Mn()):y.classList.add("hidden"))}l(bn,"loadFeedback"),window.
setupTOTP=async()=>{const h=await(await apiFetch("/api/2fa/totp/setup",{method:"POST"})).json();get(
"totp-qr").src=h.qr_image,get("totp-secret-disp").innerText=h.secret,get("totp-setup-area").classList.
remove("hidden")},window.enableTOTP=async()=>{const m=get("totp-verify-code").value;if(!m)return;(await apiFetch(
"/api/2fa/totp/enable",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(
{code:m})})).ok?(showToast("TOTP\u304C\u6709\u52B9\u306B\u306A\u308A\u307E\u3057\u305F","success"),get(
"totp-setup-area").classList.add("hidden"),get("totp-verify-code").value="",openSettingsModal()):showToast(
"\u8A8D\u8A3C\u30B3\u30FC\u30C9\u304C\u6B63\u3057\u304F\u3042\u308A\u307E\u305B\u3093","error",!0)},
window.registerWebAuthn=async()=>{const m=get("register-webauthn-btn"),h=get("webauthn-name"),y=h?String(
h.value||"").trim():"";try{m&&(m.disabled=!0);const v=await apiFetch("/api/2fa/webauthn/register/opt\
ions",{method:"POST"}),_=await v.json();if(!v.ok){showToast(_.error||"\u30D1\u30B9\u30AD\u30FC\u767B\u9332\u306E\u6E96\u5099\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0);return}const A=await(await ensureWebAuthnJson()).create({publicKey:_}),M=await apiFetch(
"/api/2fa/webauthn/register/verify",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.
stringify(Object.assign({},A,{name:y}))}),$=await M.json().catch(()=>({}));M.ok?(h&&(h.value=""),showToast(
"\u30D1\u30B9\u30AD\u30FC\u3092\u767B\u9332\u3057\u307E\u3057\u305F","success"),openSettingsModal()):
showToast($.error||"\u30D1\u30B9\u30AD\u30FC\u767B\u9332\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}catch(v){showToast(`WebAuthn Error: ${v}`,"error",!0)}finally{m&&(m.disabled=!1)}},window.
removeWebAuthnCredential=async m=>{if(!m||!confirm("\u3053\u306E\u30D1\u30B9\u30AD\u30FC\u3092\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F"))
return;const h=await apiFetch("/api/2fa/webauthn/remove",{method:"POST",headers:{"Content-Type":"app\
lication/json"},body:JSON.stringify({id:m})}),y=await h.json().catch(()=>({}));if(h.ok){showToast("\u30D1\
\u30B9\u30AD\u30FC\u3092\u524A\u9664\u3057\u307E\u3057\u305F","success"),openSettingsModal();return}
showToast(y.error||"\u30D1\u30B9\u30AD\u30FC\u524A\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)},get("delete-account-btn")&&(get("delete-account-btn").onclick=async()=>{if(!confirm(`\u672C\u5F53\
\u306B\u30A2\u30AB\u30A6\u30F3\u30C8\u3092\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F
\u3053\u306E\u64CD\u4F5C\u306F\u53D6\u308A\u6D88\u305B\u307E\u305B\u3093\u3002`))return;let m;try{m=
await apiFetch(CHAT_CONFIG.urls.deleteAccount,{method:"POST"})}catch{showToast("\u901A\u4FE1\u30A8\u30E9\u30FC\u304C\u767A\u751F\u3057\u307E\u3057\u305F\u3002\u6642\u9593\u3092\u304A\u3044\u3066\u518D\
\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044\u3002","error",!0);return}if(m.ok){location.href="/";
return}let h={};try{h=await m.json()}catch{}if(h&&h.error==="turnstile_required"){showToast("\u30A2\u30AB\u30A6\u30F3\u30C8\u3092\u524A\
\u9664\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\u3002\u3057\u3070\u3089\u304F\u5F85\u3063\u3066\u304B\u3089\u518D\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044\u3002",
"error",!0);return}showToast(h.error||"\u30A2\u30AB\u30A6\u30F3\u30C8\u3092\u524A\u9664\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\u3002\u6642\u9593\u3092\u304A\u3044\u3066\u518D\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044\u3002",
"error",!0)}),get("prompt-input").onkeydown=m=>{if(m.isComposing)return;const h=get("prompt-input");
if(slashSuggestionsVisible){const y=get("slash-command-suggestions");if(m.key==="ArrowDown"){m.preventDefault(),
slashSelectedIndex=Math.min(slashSelectedIndex+1,visibleSlashCommands(lastSlashFilter||"").length-1),
showSlashCommandSuggestions(slashCommandSuggestionFilter(extractSlashCommandToken(h.value),h.value));
return}if(m.key==="ArrowUp"){m.preventDefault(),slashSelectedIndex=Math.max(slashSelectedIndex-1,0),
showSlashCommandSuggestions(slashCommandSuggestionFilter(extractSlashCommandToken(h.value),h.value));
return}if(m.key==="Enter"){m.preventDefault();const v=visibleSlashCommands(slashCommandSuggestionFilter(
extractSlashCommandToken(h.value),h.value));v[slashSelectedIndex]?selectSlashCommand(v[slashSelectedIndex].
id):v.length>0&&selectSlashCommand(v[0].id);return}if(m.key==="Escape"){m.preventDefault(),hideSlashCommandSuggestions();
return}}if(skillSuggestionsVisible){const y=h.value.trim();if(m.key==="ArrowDown"){m.preventDefault(),
skillSelectedIndex=skillSelectedIndex+1,showSkillSuggestions(y.substring(1));return}if(m.key==="Arro\
wUp"){m.preventDefault(),skillSelectedIndex=Math.max(skillSelectedIndex-1,0),showSkillSuggestions(y.
substring(1));return}if(m.key==="Enter"){m.preventDefault();const v=y.substring(1).toLowerCase(),_=loadedSkills.
filter(L=>L.name.toLowerCase().includes(v)||L.description&&L.description.toLowerCase().includes(v));
_[skillSelectedIndex]?selectSkillSuggestion(_[skillSelectedIndex]):_.length>0&&selectSkillSuggestion(
_[0]);return}if(m.key==="Escape"){m.preventDefault(),hideSkillSuggestions();return}}if(m.key==="Esca\
pe"&&pendingSlashCommand){m.preventDefault(),hidePendingSlashCommandIndicator();return}if(m.key==="E\
scape"&&tn){m.preventDefault(),Bn(!1,{focus:!0});return}m.key==="ArrowUp"&&(h.selectionStart===0||m.
ctrlKey)?promptHistory.length>0&&(historyIndex===-1&&(tempPrompt=h.value),historyIndex<promptHistory.
length-1&&(m.preventDefault(),historyIndex++,h.value=promptHistory[historyIndex],h.dispatchEvent(new Event(
"input")))):m.key==="ArrowDown"&&(h.selectionEnd===h.value.length||m.ctrlKey)&&historyIndex>-1&&(m.preventDefault(),
historyIndex--,historyIndex===-1?h.value=tempPrompt:h.value=promptHistory[historyIndex],h.dispatchEvent(
new Event("input"))),enterToSend?m.key==="Enter"&&!m.shiftKey&&(m.preventDefault(),sendMessage()):(m.
metaKey||m.ctrlKey)&&m.key==="Enter"&&(m.preventDefault(),sendMessage())};let tn=!1,Ln=null,An=0;function is(){
try{return!!(window.matchMedia&&window.matchMedia("(prefers-reduced-motion: reduce)").matches)}catch{
return!1}}l(is,"prefersReducedPromptMotion");function Ei(m){const h=get("prompt-expand-btn");if(!h)return;
const y=m?"\u5165\u529B\u6B04\u3092\u5143\u306B\u623B\u3059":"\u5165\u529B\u6B04\u3092\u62E1\u5927";
h.setAttribute("aria-expanded",m?"true":"false"),h.setAttribute("title",y),h.setAttribute("aria-labe\
l",y);const v=h.querySelector("i");v&&(v.classList.toggle("fa-expand-alt",!m),v.classList.toggle("fa\
-compress-alt",m))}l(Ei,"syncPromptExpandButton");function Bn(m,{focus:h=!1,immediate:y=!1}={}){const v=!!m,
_=document.body,L=get("prompt-expand-backdrop"),A=get("prompt-input");Ln!==null&&(clearTimeout(Ln),Ln=
null),An&&(cancelAnimationFrame(An),An=0);const M=!!(y||is());if(v){if(tn=!0,Ei(!0),L&&(L.classList.
remove("hidden"),L.setAttribute("aria-hidden","false")),_){_.classList.remove("prompt-expanded-closi\
ng");const F=_.classList.contains("prompt-expanded");F||(_.classList.remove("prompt-expanded-open"),
_.classList.add("prompt-expanded")),M||F?_.classList.add("prompt-expanded-open"):(_.offsetWidth,An=requestAnimationFrame(
()=>{An=0,tn&&document.body&&document.body.classList.add("prompt-expanded-open")}))}if(A&&(A.style.height=
"",h))try{A.focus()}catch{}return}const $=tn||!!(_&&_.classList.contains("prompt-expanded"));tn=!1,Ei(
!1);const B=l(()=>{document.body&&document.body.classList.remove("prompt-expanded","prompt-expanded-\
open","prompt-expanded-closing");const F=get("prompt-expand-backdrop");F&&(F.classList.add("hidden"),
F.setAttribute("aria-hidden","true"));const V=get("prompt-input");if(V&&(V.style.height="auto",V.style.
height=V.scrollHeight+"px",h))try{V.focus()}catch{}},"finishClose");if(!$||M){B();return}_&&(_.classList.
remove("prompt-expanded-open"),_.classList.add("prompt-expanded-closing")),Ln=setTimeout(()=>{Ln=null,
B()},220)}l(Bn,"setPromptExpanded"),window.setPromptExpanded=Bn;const ni=get("prompt-expand-btn");ni&&
(ni.addEventListener("mousedown",m=>{m.preventDefault()}),ni.addEventListener("click",()=>{Bn(!tn,{focus:!0})}));
const $i=get("prompt-expand-backdrop");if($i&&$i.addEventListener("click",()=>{tn&&Bn(!1)}),get("pro\
mpt-input")&&(get("prompt-input").addEventListener("input",function(){tn||(this.style.height="auto",
this.style.height=this.scrollHeight+"px"),schedulePromptTokenEstimate(),codingModeEnabled&&syncCodingModeUi(
!0,{persist:!1});const m=this.value.trim();if(pendingSlashCommand)skillSuggestionsVisible&&hideSkillSuggestions(),
slashSuggestionsVisible&&hideSlashCommandSuggestions(),lastSlashFilter=null;else if(m.startsWith("@")){
const h=m.substring(1);showSkillSuggestions(h),slashSuggestionsVisible&&hideSlashCommandSuggestions(),
lastSlashFilter=null}else if(m.startsWith("/")){const h=slashCommandSuggestionFilter(extractSlashCommandToken(
m),this.value);(!slashSuggestionsVisible||h!==lastSlashFilter)&&(lastSlashFilter=h,showSlashCommandSuggestions(
h)),skillSuggestionsVisible&&hideSkillSuggestions()}else skillSuggestionsVisible&&hideSkillSuggestions(),
slashSuggestionsVisible&&hideSlashCommandSuggestions(),lastSlashFilter=null}),get("prompt-input").addEventListener(
"blur",()=>{setTimeout(()=>{slashSuggestionsVisible&&hideSlashCommandSuggestions(),skillSuggestionsVisible&&
hideSkillSuggestions()},150)})),get("cancel-edit-btn")&&(get("cancel-edit-btn").onclick=cancelEdit),
updatePromptPlaceholder(),aiSettingsConversation.length>0&&(pendingSlashCommand="settings",showPendingSlashCommandIndicator(
"settings")),get("search-box")&&(get("search-box").addEventListener("input",m=>{const h=get("search-\
box");if(h&&isUserInitiatedSearchInput(m))markThreadSearchUserEdited(h);else if(h&&!h.dataset.userEdited){
discardAutofilledThreadSearch("cleared-autofill-search-box-input");return}if(isSettingsModalOpen()){
snapshotSidebarHistory("ignore-search-input-settings-open");return}clearTimeout(searchTimeout),searchTimeout=
setTimeout(()=>{loadThreads(!1)},300)}),hardenThreadSearchInputs()),get("mobile-new-chat-btn")&&(get(
"mobile-new-chat-btn").onclick=()=>startNewChat()),get("sts-mic-btn")&&(get("sts-mic-btn").onclick=()=>{
isStsModel()&&get("mic-btn").click()}),get("sts-cancel-btn")&&(get("sts-cancel-btn").onclick=()=>{isStsModel()&&
Ni()}),get("voice-only-cancel-btn")&&(get("voice-only-cancel-btn").onclick=()=>{isStsModel()&&Ni()}),
get("sts-mute-btn")&&(get("sts-mute-btn").onclick=()=>{isStsModel()&&typeof Mt!="undefined"&&Mt.isActive()&&
Mt.toggleMicMute()}),get("sts-stop-btn")&&(get("sts-stop-btn").onclick=()=>{isStsModel()&&typeof Mt!=
"undefined"&&Mt.isActive()&&Mt.stop()}),get("prompt-input")&&get("prompt-input").addEventListener("p\
aste",async m=>{const h=(m.clipboardData||window.clipboardData).items,y=[];for(let v=0;v<h.length;v++)
if(h[v].kind==="file"){const _=h[v].getAsFile();_&&y.push(_)}y.length>0&&(m.preventDefault(),await handleFiles(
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
"warning",!0)}catch(m){const h=m&&m.message?m.message:"\u30AF\u30EA\u30C3\u30D7\u30DC\u30FC\u30C9\u306E\u53D6\u308A\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F";
showToast(h,"error",!0)}}),get("rich-paste-prompt")&&get("rich-paste-prompt").addEventListener("inpu\
t",()=>{richPastePromptPreferenceSyncing||queueRichPastePromptPreferenceSave()}),get("rich-paste-use\
-default")&&get("rich-paste-use-default").addEventListener("change",()=>{richPastePromptPreferenceSyncing||
queueRichPastePromptPreferenceSave()}),get("rich-paste-capture")){const m=get("rich-paste-capture");
m.addEventListener("paste",async h=>{const y=h.clipboardData||window.clipboardData;if(y){h.preventDefault();
try{await ingestRichPasteClipboardData(y)||showToast("\u30AF\u30EA\u30C3\u30D7\u30DC\u30FC\u30C9\u306B\u8CBC\u308A\u4ED8\u3051\u53EF\u80FD\u306A\u5185\u5BB9\u304C\u3042\u308A\u307E\u305B\u3093\u3067\u3057\u305F",
"warning",!0),updateRichPasteStatus()}catch{showToast("\u8CBC\u308A\u4ED8\u3051\u306E\u53D6\u308A\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}}}),m.addEventListener("input",()=>{m.value=""})}get("chat-container").addEventListener(
"click",m=>{const h=m.target.closest("img.chat-image"),y=h?h.dataset.viewerSrc||h.currentSrc||h.src:
"";h&&y&&(m.preventDefault(),openImageViewer(y,".chat-image",h))});const En=document.querySelector("\
.viewer-content");En&&(En.addEventListener("touchstart",onViewerTouchStart,{passive:!1}),En.addEventListener(
"touchmove",onViewerTouchMove,{passive:!1}),En.addEventListener("touchend",onViewerTouchEnd),En.addEventListener(
"touchcancel",onViewerTouchEnd)),get("image-viewer").addEventListener("click",m=>{if(suppressViewerCloseClick){
suppressViewerCloseClick=!1;return}(m.target.id==="image-viewer"||m.target.classList.contains("viewe\
r-content"))&&closeImageViewer()}),get("file-viewer").addEventListener("click",m=>{m.target.id==="fi\
le-viewer"&&closeFileViewer()}),document.addEventListener("keydown",m=>{m.key==="Escape"&&closeImageViewer()});
let Tt,Fn=[],ii=!1,Dn=null,yn=null,cn=null,$n=null,si=0,Hn=!1,qn=null,vn=null,nn=null,Pn=null,Un=null,
dn=null,Gn=null,Wn=null;function Pi(){const m=get("mic-waveform");if(!m)return[];if(Array.isArray(Gn)&&
Gn.length)return Gn;m.innerHTML="";const h=[];for(let y=0;y<24;y++){const v=document.createElement("\
span");v.className="block rounded-full",v.style.background="rgba(252, 165, 165, 0.92)",v.style.width=
"2px",v.style.transition="height 75ms linear, opacity 75ms linear",v.style.height="2px",v.style.opacity=
"0.4",h.push(v),m.appendChild(v)}return Gn=h,h}l(Pi,"ensureMicWaveformBars");function un(m,h="hidden"){
const y=get("mic-recording-indicator"),v=get("mic-recording-text");if(y){if(Wn&&(clearTimeout(Wn),Wn=
null),h==="hidden"){y.classList.add("hidden");return}v&&m&&(v.innerText=m),y.classList.remove("hidde\
n"),h==="recording"?y.style.color="rgb(252 165 165)":h==="processing"?y.style.color="rgb(253 224 71)":
y.style.color="rgb(209 213 219)"}}l(un,"setMicRecordingIndicator");function Ii(){Pi().forEach(h=>{h.
style.height="2px",h.style.opacity="0.35"})}l(Ii,"resetMicWaveformBars");function wn(){if(Un&&(cancelAnimationFrame(
Un),Un=null),Pn){try{Pn.disconnect()}catch{}Pn=null}if(vn){try{vn.close()}catch{}vn=null}nn=null,dn=
null,Ii()}l(wn,"stopMicWaveform");function ss(m){wn();const h=Pi();if(!h.length)return;const y=window.
AudioContext||window.webkitAudioContext;if(!y)return;try{vn=new y,nn=vn.createAnalyser(),nn.fftSize=
256,nn.smoothingTimeConstant=0,Pn=vn.createMediaStreamSource(m),Pn.connect(nn),dn=new Uint8Array(nn.
frequencyBinCount)}catch{wn();return}const v=l(()=>{if(!nn||!dn)return;nn.getByteFrequencyData(dn);const _=Math.
max(1,Math.floor(dn.length/h.length));for(let L=0;L<h.length;L++){const M=(dn[Math.min(dn.length-1,L*
_)]||0)/255,$=Math.max(2,Math.round(2+M*10));h[L].style.height=`${$}px`,h[L].style.opacity=`${.35+M*
.65}`}Un=requestAnimationFrame(v)},"render");v()}l(ss,"startMicWaveform");function zn(){if(Dn&&(clearInterval(
Dn),Dn=null),$n){try{$n.disconnect()}catch{}$n=null}if(yn){try{yn.close()}catch{}yn=null}cn=null}l(zn,
"stopSilenceMonitor");function as(m){if(!isStsModel()||!stsOpt("sts-auto-send"))return;zn();const h=window.
AudioContext||window.webkitAudioContext;if(!h)return;yn=new h,cn=yn.createAnalyser(),cn.fftSize=2048,
$n=yn.createMediaStreamSource(m),$n.connect(cn);const y=new Uint8Array(cn.fftSize),v=getStsSilenceMs(),
_=.02;si=0,Hn=!1,Dn=setInterval(()=>{if(!cn)return;cn.getByteTimeDomainData(y);let L=0;for(let M=0;M<
y.length;M++){const $=(y[M]-128)/128;L+=$*$}if(Math.sqrt(L/y.length)>_){Hn||(Hn=!0),si=Date.now();return}
Hn&&Date.now()-si>v&&Tt&&Tt.state==="recording"&&Tt.stop()},200)}l(as,"startSilenceMonitor");const ri=class ri{constructor(h=24e3,y=null){
const v=window.AudioContext||window.webkitAudioContext;this.ctx=new v({sampleRate:h}),this.nextStartTime=
0,this.bufferDelay=.06,this.started=!1,this.sources=new Set,this.onIdle=typeof y=="function"?y:null,
this._idleTimer=null}isPlaying(){return this.sources.size>0}async addChunk(h){if(!this.ctx)return;this.
_idleTimer&&(clearTimeout(this._idleTimer),this._idleTimer=null);const y=atob(h),v=new Uint8Array(y.
length);for(let B=0;B<y.length;B++)v[B]=y.charCodeAt(B);const _=new Int16Array(v.buffer);if(!_.length)
return;const L=new Float32Array(_.length);for(let B=0;B<_.length;B++)L[B]=_[B]/32768;const A=this.ctx.
createBuffer(1,L.length,this.ctx.sampleRate);A.getChannelData(0).set(L),this.ctx.state==="suspended"&&
await this.ctx.resume();const M=this.ctx.createBufferSource();M.buffer=A,M.connect(this.ctx.destination),
this.sources.add(M),M.onended=()=>{this.sources.delete(M),this.sources.size===0&&this.ctx&&this.onIdle&&
(this._idleTimer&&clearTimeout(this._idleTimer),this._idleTimer=setTimeout(()=>{this._idleTimer=null,
this.sources.size===0&&this.ctx&&this.onIdle&&this.onIdle()},280))},(!this.started||this.nextStartTime<
this.ctx.currentTime)&&(this.nextStartTime=this.ctx.currentTime+this.bufferDelay,this.started=!0);const $=Math.
max(this.ctx.currentTime,this.nextStartTime);M.start($),this.nextStartTime=$+A.duration}flush(){this.
_idleTimer&&(clearTimeout(this._idleTimer),this._idleTimer=null),this.sources.forEach(h=>{try{h.onended=
null,h.stop(),h.disconnect()}catch{}}),this.sources.clear(),this.nextStartTime=0,this.started=!1}stop(){
if(this.flush(),this.ctx){try{this.ctx.close()}catch{}this.ctx=null}}};l(ri,"RealTimeAudioPlayer");let In=ri;
const li=class li{constructor(){this.active=!1,this.capturing=!1,this.sessionId=null,this.abortCtrl=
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
"warning",!0);return}const v=get("model-select")?get("model-select").value:"";if(!isRealtimeSessionModel()){
showToast("\u3053\u306E\u30E2\u30C7\u30EB\u306F\u30EA\u30A2\u30EB\u30BF\u30A4\u30E0\u4F1A\u8A71\u306B\u5BFE\u5FDC\u3057\u3066\u3044\u307E\u305B\u3093",
"warning",!0);return}if(window.LiveChatTranscript&&window.LiveChatTranscript.reset(),!currentThreadId)
try{const V=await(await apiFetch(CHAT_CONFIG.urls.handleThreads,{method:"POST",headers:{"Content-Typ\
e":"application/json"},body:JSON.stringify({is_temporary:temporaryChatEnabled})})).json();currentThreadId=
V.id!==null&&V.id!==void 0?String(V.id):V.id,setTemporaryChatUiState(!!(V&&V.is_temporary)),setCurrentChatHeaderTitle(
V&&V.title),applyTemporaryChatRuntimeMeta(V||{}),ensureTemporaryChatHeartbeat(!0),history.pushState(
{},"","/c/"+V.id),get("welcome-screen").classList.add("hidden")}catch(F){showToast("\u30B9\u30EC\u30C3\u30C9\u306E\u4F5C\u6210\u306B\u5931\u6557\u3057\u307E\u3057\u305F: "+
F.message,"error",!0);return}const _=typeof OPENAI_LIVE_STS_MODELS!="undefined"&&OPENAI_LIVE_STS_MODELS.
has(v),L=typeof OPENAI_LIVE_EAGERNESS_MODELS!="undefined"&&OPENAI_LIVE_EAGERNESS_MODELS.has(v),A=_&&
get("sts-live-mode")&&get("sts-live-mode").value||"conversation",M=L&&get("sts-speech-eagerness")&&get(
"sts-speech-eagerness").value||"",$={model:v,thread_id:currentThreadId,voice:get("sts-voice")?get("s\
ts-voice").value:"",speed:get("sts-speed")?get("sts-speed").value:"",rate_in:get("sts-rate-in")?get(
"sts-rate-in").value:"",rate_out:get("sts-rate-out")?get("sts-rate-out").value:"",thinking_level:get(
"sts-thinking-level")?get("sts-thinking-level").value:"",include_thoughts:get("sts-include-thoughts")?
get("sts-include-thoughts").checked:!1,reasoning_effort:get("sts-reasoning-effort")?get("sts-reasoni\
ng-effort").value:"",live_mode:_?A:"",speech_eagerness:M,target_lang:(isGeminiLiveTranslateModel()||
v==="gpt-realtime-translate"||_&&A==="translate")&&get("sts-target-lang")?get("sts-target-lang").value:
""};isXaiLiveTranscribeModel()&&get("sts-custom-vocab")&&($.custom_vocabulary=get("sts-custom-vocab").
value.split(/[,、\n]/)),isGeminiLiveTranscribeModel()&&($.transcription_mode=get("sts-transcribe-mo\
de")?get("sts-transcribe-mode").value:"VERBATIM",$.custom_vocabulary=get("sts-custom-vocab")?get("st\
s-custom-vocab").value.split(/[,、\n]/).map(F=>F.trim()).filter(Boolean).slice(0,1e3):[]),this.saved=
!1,this.userTranscript="",this.assistantTranscript="",this.assistantThought="",this.responseDoneCount=
0,this.lastAudioAt=0,this.streamError=null,this.rtPlayer=null,this.audioQueue=[],this.audioFlush=null,
this.assistantAudioChunks=[],this.assistantAudioBytes=0,this.userAudioChunks=[],this.userTurnBreak=!1,
this.assistantTurnBreak=!1,this.userInterim="",this.fullDuplex=_,this.liveMode=_?A:"conversation",this.
micMuted=!1,this.audioGen=0,this.liveTurns=[],this.liveTurnMap=new Map,this.directTurnSeq=0,this.activeDirectUserTurnId=
null,this.activeDirectAssistantTurnId=null,this.directTurnAudioChunks=new Map,setStsStatus("\u63A5\u7D9A\u4E2D...",
!0);let B=!1;if(isGeminiLiveModel()&&(B=await this._tryStartDirect($)),!B){try{const F=await apiFetch(
"/api/realtime/start",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(
$)}),V=await F.json().catch(()=>({}));if(!F.ok)throw new Error(V.error||"\u30BB\u30C3\u30B7\u30E7\u30F3\u958B\u59CB\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
this.sessionId=V.session_id,this.rateIn=V.rate_in||this.rateIn,this.rateOut=V.rate_out||this.rateOut,
typeof V.full_duplex=="boolean"&&(this.fullDuplex=V.full_duplex),typeof V.live_mode=="string"&&V.live_mode&&
(this.liveMode=V.live_mode)}catch(F){setStsStatus("\u63A5\u7D9A\u30A8\u30E9\u30FC",!1),showToast("\u30EA\u30A2\
\u30EB\u30BF\u30A4\u30E0\u30BB\u30C3\u30B7\u30E7\u30F3\u3092\u958B\u59CB\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F: "+
F.message,"error",!0);return}this.abortCtrl=new AbortController,this._openStream()}if(this.active=!0,
this.capturing=!1,typeof this._syncMuteUi=="function"&&this._syncMuteUi(),y)setStsStatus("\u30E9\u30A4\u30D6\u63A5\u7D9A\u4E2D\uFF08\u30C6\u30AD\u30B9\
\u30C8/\u97F3\u58F0\uFF09",!0);else{try{await this._startCapture(),this.capturing=!0}catch(F){setStsStatus(
"\u30DE\u30A4\u30AF\u30A8\u30E9\u30FC",!1),showToast("\u30DE\u30A4\u30AF\u3092\u5229\u7528\u3067\u304D\u307E\u305B\u3093: "+
F.message,"error",!0),this._cancel();return}get("mic-btn")&&(get("mic-btn").classList.remove("bg-gra\
y-700"),get("mic-btn").classList.add("bg-red-600","animate-pulse")),setStsStatus(this.fullDuplex?this.
liveMode==="translate"?"\u540C\u6642\u901A\u8A33\u4E2D\uFF08\u8A71\u3057\u306A\u304C\u3089\u7FFB\u8A33\u3057\u307E\u3059\uFF09":
"\u4F1A\u8A71\u4E2D\uFF08\u805E\u304D\u306A\u304C\u3089\u8A71\u305B\u307E\u3059\uFF09":"\u8A71\u3057\u3066\u304F\u3060\u3055\u3044...",
!0)}}_buildDirectSetup(h){const y=h.model,v=this.directTranscribe,_=this.directTranslate,L={responseModalities:v?
["TEXT"]:["AUDIO"]},A={model:"models/"+y,generationConfig:L,sessionResumption:{}};return v?(A.inputAudioTranscription=
{mode:h.transcription_mode||"VERBATIM",languageCodes:[]},h.custom_vocabulary&&h.custom_vocabulary.length&&
(A.inputAudioTranscription.customVocabulary=h.custom_vocabulary)):(A.inputAudioTranscription={},A.outputAudioTranscription=
{},_?L.translationConfig={targetLanguageCode:normalizeGeminiTargetLang(h.target_lang),echoTargetLanguage:!1}:
h.voice&&(L.speechConfig={voiceConfig:{prebuiltVoiceConfig:{voiceName:h.voice}}}),this.directThinking&&
h.thinking_level&&(L.thinkingConfig={thinkingLevel:h.thinking_level,includeThoughts:!!h.include_thoughts})),
{setup:A}}async _tryStartDirect(h){let y=null;this.directModel=h.model,this.directTranscribe=isGeminiLiveTranscribeModel(),
this.directTranslate=isGeminiLiveTranslateModel(),this.directThinking=isGeminiLiveThinkingModel();const v={
model:h.model};this.directTranscribe?(v.transcription_mode=h.transcription_mode||"VERBATIM",v.custom_vocabulary=
h.custom_vocabulary||[]):(v.voice=h.voice,v.thinking_level=h.thinking_level,v.include_thoughts=h.include_thoughts,
v.target_lang=h.target_lang);try{const _=await apiFetch("/api/gemini/session",{method:"POST",headers:{
"Content-Type":"application/json"},body:JSON.stringify(v)}),L=await _.json().catch(()=>({}));if(!_.ok||
!L.direct||!L.token)return L.reason!=="vertex_ai"&&console.warn("Gemini Live: browser-direct unavail\
able, using the server session",L.reason||L.error||_.status),!1;y=L}catch(_){return console.warn("Ge\
mini Live: token request failed, using the server session",_),!1}this.rateIn=y.rate_in||16e3,this.rateOut=
y.rate_out||24e3,this.directUrl=y.url,this.directToken=y.token,this.directExpiresAt=Date.parse(y.expires_at||
"")||0,this.directSetup=this._buildDirectSetup(h),this.transcriptionMode=(h.transcription_mode||"VER\
BATIM").toUpperCase(),this.resumeHandle=null,this.directResumes=0,this.goAwayNotified=!1,this.usageMetadata=
null,this.directStartedAt=Date.now();try{return await this._connectDirect(),!0}catch(_){if(console.warn(
"Gemini Live: direct connection failed, using the server session",_),this.direct=!1,this.directSetup=
null,this.ws){try{this.ws.close()}catch{}this.ws=null}return this.rateIn=24e3,this.rateOut=24e3,!1}}_connectDirect(){
return new Promise((h,y)=>{let v=!1;const _=l(M=>{v||(v=!0,clearTimeout(L),M?y(M):h())},"finish"),L=setTimeout(
()=>_(new Error("\u63A5\u7D9A\u304C\u30BF\u30A4\u30E0\u30A2\u30A6\u30C8\u3057\u307E\u3057\u305F")),12e3);
let A;try{A=new WebSocket(this.directUrl+"?access_token="+encodeURIComponent(this.directToken))}catch(M){
_(M);return}this.ws=A,this.direct=!0,this.directReady=_,A.binaryType="arraybuffer",A.onopen=()=>{if(this.
ws!==A)return;const M=JSON.parse(JSON.stringify(this.directSetup));this.resumeHandle&&(M.setup.sessionResumption=
{handle:this.resumeHandle});try{A.send(JSON.stringify(M))}catch($){_($)}},A.onmessage=M=>{this.ws===
A&&this._handleDirectMessage(M)},A.onerror=()=>_(new Error("\u63A5\u7D9A\u306B\u5931\u6557\u3057\u307E\u3057\u305F")),
A.onclose=M=>{this.ws===A&&this._directClosed(M)}})}_handleDirectMessage(h){let y=null;try{y=JSON.parse(
typeof h.data=="string"?h.data:new TextDecoder().decode(h.data))}catch{return}if(y.setupComplete!==void 0){
const M=this.directReady;this.directReady=null,M&&M()}const v=y.usageMetadata||y.usage_metadata;v&&typeof v==
"object"&&(this.usageMetadata=v);const _=y.serverContent;if(_){if(_.modelTurn&&(_.modelTurn.parts||[]).
forEach(M=>{const $=M.inlineData||{};if($.data&&this._playDirectAudio($.data),M.text)if(M.thought)if(this.
assistantThought+=M.text,this.directTranscribe)window.LiveChatTranscript&&window.LiveChatTranscript.
logThought(this.assistantThought);else{const B=this._ensureDirectTurn("assistant");B.thought+=M.text,
window.LiveChatTranscript&&window.LiveChatTranscript.upsertThought&&window.LiveChatTranscript.upsertThought(
B.id,B.thought)}else this.directTranscribe||this._appendDirectAssistant(M.text)}),_.outputTranscription&&
_.outputTranscription.text&&this._appendDirectAssistant(_.outputTranscription.text),_.inputTranscription&&
_.inputTranscription.text){const M=String(_.inputTranscription.text);if(this.directTranscribe&&this.
transcriptionMode==="SMART"?this.userTranscript=M:this.userTranscript+=(this.userTurnBreak&&this.userTranscript?
`
`:"")+M,this.userInterim="",this.userTurnBreak=!1,!this.directTranscribe&&window.LiveChatTranscript&&
window.LiveChatTranscript.upsertTurn){const B=this._ensureDirectTurn("user");B.text+=M,window.LiveChatTranscript.
upsertTurn(B.id,"user",B.text)}else window.VoiceStudio&&window.VoiceStudio.log("user",this.userTranscript)}else if(_.
interimInputTranscription&&typeof _.interimInputTranscription.text=="string")if(this.userInterim=_.interimInputTranscription.
text,!this.directTranscribe&&window.LiveChatTranscript&&window.LiveChatTranscript.upsertTurn){const M=this.
_ensureDirectTurn("user"),$=this.userInterim?M.text?M.text+" "+this.userInterim:this.userInterim:M.text;
$&&window.LiveChatTranscript.upsertTurn(M.id,"user",$)}else{const M=this.userInterim?this.userTranscript?
this.userTranscript+`
`+this.userInterim:this.userInterim:this.userTranscript;window.VoiceStudio&&window.VoiceStudio.log("\
user",M)}_.interrupted&&this._flushPlayback(),_.turnComplete&&(this.userTurnBreak=!0,this.assistantTurnBreak=
!0,this.activeDirectUserTurnId=null,this.activeDirectAssistantTurnId=null,this.responseDoneCount+=1,
this.active&&(!this.rtPlayer||!this.rtPlayer.isPlaying())&&setStsStatus(this.micMuted?"\u30DE\u30A4\u30AF\u30DF\u30E5\u30FC\u30C8\u4E2D":
"\u8A71\u3057\u3066\u304F\u3060\u3055\u3044...",!0))}const L=y.interactionStatus||y.serverContent&&y.
serverContent.interactionStatus;if(L){const M=String(L).toUpperCase();setStsStatus(M==="IN_PROGRESS"?
"\u8003\u3048\u4E2D...":this.micMuted?"\u30DE\u30A4\u30AF\u30DF\u30E5\u30FC\u30C8\u4E2D":"\u8A71\u3057\u3066\u304F\u3060\u3055\u3044...",
!0),M==="IDLE"&&(this.activeDirectAssistantTurnId=null,this.assistantTurnBreak=!0,this.responseDoneCount+=
1)}const A=y.sessionResumptionUpdate;A&&A.resumable&&A.newHandle&&(this.resumeHandle=A.newHandle),y.
goAway&&!this.goAwayNotified&&(this.goAwayNotified=!0,showToast("Gemini Live\u306E\u30BB\u30C3\u30B7\u30E7\u30F3\u4E0A\u9650\u304C\u8FD1\u3065\u3044\u3066\u3044\u307E\u3059\u3002\u307E\u3082\u306A\u304F\u81EA\u52D5\u3067\
\u7D42\u4E86\u3057\u307E\u3059\u3002","warning",!0)),y.error&&(this.streamError=y.error&&y.error.message||
"Gemini Live \u30A8\u30E9\u30FC",setStsStatus("\u30A8\u30E9\u30FC",!1))}_ensureDirectTurn(h,y=!1){const v=h===
"user"?this.activeDirectUserTurnId:this.activeDirectAssistantTurnId;if(!y&&v&&this.liveTurnMap.has(v))
return this.liveTurnMap.get(v);this.directTurnSeq+=1;const _=(h==="user"?"du":"da")+this.directTurnSeq,
L={id:_,role:h,text:"",thought:""};return this.liveTurns.push(L),this.liveTurnMap.set(_,L),h==="user"?
this.activeDirectUserTurnId=_:this.activeDirectAssistantTurnId=_,L}_appendDirectAssistant(h){if(!h)return;
const y=this.assistantTurnBreak||!this.activeDirectAssistantTurnId,v=String(h);if(this.assistantTurnBreak&&
this.assistantTranscript&&!this.assistantTranscript.endsWith(`
`)&&(h=`
`+h),this.assistantTurnBreak=!1,this.assistantTranscript+=h,!this.directTranscribe&&window.LiveChatTranscript&&
window.LiveChatTranscript.upsertTurn){const _=this._ensureDirectTurn("assistant",y);_.text+=v,window.
LiveChatTranscript.upsertTurn(_.id,"assistant",_.text)}else window.VoiceStudio&&window.VoiceStudio.log(
"assistant",this.assistantTranscript)}_playDirectAudio(h){this.lastAudioAt=Date.now();const y=atob(h),
v=new Uint8Array(y.length);for(let _=0;_<y.length;_++)v[_]=y.charCodeAt(_);if(this.assistantAudioBytes+
v.length<=20*1024*1024&&(this.assistantAudioChunks.push(v),this.assistantAudioBytes+=v.length,!this.
directTranscribe)){const _=this._ensureDirectTurn("assistant",this.assistantTurnBreak&&!this.activeDirectAssistantTurnId);
let L=this.directTurnAudioChunks.get(_.id);L||(L=[],this.directTurnAudioChunks.set(_.id,L)),L.push(v)}
stsOpt("sts-auto-play")&&(this.rtPlayer||(this.rtPlayer=new In(this.rateOut||24e3,()=>{this.active&&
!this.stopping&&setStsStatus(this.micMuted?"\u30DE\u30A4\u30AF\u30DF\u30E5\u30FC\u30C8\u4E2D":"\u8A71\u3057\u3066\u304F\u3060\
\u3055\u3044...",!0)}),pn=this.rtPlayer),setStsStatus("\u518D\u751F\u4E2D...",!0),this.rtPlayer.addChunk(
h))}_directClosed(h){const y=this.directReady;if(this.directReady=null,y&&y(new Error("\u63A5\u7D9A\u304C\u7D42\u4E86\u3057\u307E\u3057\u305F")),
this.ws=null,!(!this.direct||!this.active||this.saved||this.stopping)){if(this.resumeHandle&&(!this.
directExpiresAt||Date.now()<this.directExpiresAt)&&this.directResumes<3){this.directResumes+=1,setStsStatus(
"\u518D\u63A5\u7D9A\u4E2D...",!0),this._connectDirect().catch(()=>{this.streamError="Gemini Live \u306E\u518D\u63A5\
\u7D9A\u306B\u5931\u6557\u3057\u307E\u3057\u305F",this.stop()});return}h&&h.code&&h.code!==1e3&&(this.
streamError="Gemini Live \u306E\u63A5\u7D9A\u304C\u7D42\u4E86\u3057\u307E\u3057\u305F"+(h.reason?": "+
h.reason:" (code "+h.code+")")),this.stop()}}_openStream(){const h="/api/realtime/stream?session_id="+
encodeURIComponent(this.sessionId),y=window.ProgressSpinner&&typeof window.ProgressSpinner.manualRequestOptions==
"function"?window.ProgressSpinner.manualRequestOptions({credentials:"include",signal:this.abortCtrl.
signal}):{credentials:"include",signal:this.abortCtrl.signal};fetch(h,y).then(v=>{if(!v.ok)throw new Error(
"SSE stream failed ("+v.status+")");this.reader=v.body.getReader(),this._readLoop()}).catch(v=>{v&&v.
name==="AbortError"||(this.streamError=v&&v.message?v.message:"\u30B9\u30C8\u30EA\u30FC\u30E0\u30A8\u30E9\u30FC",
this.active&&(setStsStatus("\u30B9\u30C8\u30EA\u30FC\u30E0\u30A8\u30E9\u30FC",!1),showToast("\u30EA\u30A2\u30EB\u30BF\u30A4\u30E0\u63A5\
\u7D9A\u304C\u5207\u65AD\u3055\u308C\u307E\u3057\u305F","error",!0)))})}async _readLoop(){const h=new TextDecoder;
let y="";try{for(;this.reader;){const{done:v,value:_}=await this.reader.read();if(v)break;y+=h.decode(
_,{stream:!0});let L;for(;(L=y.indexOf(`

`))>=0;){const A=y.slice(0,L);y=y.slice(L+2);for(const M of A.split(`
`)){if(!M.startsWith("data: "))continue;let $=null;try{$=JSON.parse(M.slice(6))}catch{continue}this.
_handleEvent($)}}}}catch(v){if(v&&v.name==="AbortError")return;this.active&&(this.streamError=v&&v.message?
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
rtPlayer||(this.rtPlayer=new In(this.rateOut||24e3,()=>{this.active&&!this.stopping&&setStsStatus(this.
_readyStatusLabel(),!0)}),pn=this.rtPlayer),this.stopping||setStsStatus(this.fullDuplex?this.liveMode===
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
pn=null}_startCapture(){return navigator.mediaDevices.getUserMedia(Ri()).then(h=>{if(this.stream=h,this.
direct&&window.MediaRecorder)try{this.userAudioChunks=[];try{this.userRecorder=new MediaRecorder(h,{
audioBitsPerSecond:32e3})}catch{this.userRecorder=new MediaRecorder(h)}this.userRecorder.ondataavailable=
$=>{$.data&&$.data.size&&this.userAudioChunks.push($.data)},this.userRecorder.start(500)}catch{this.
userRecorder=null}const y=this.rateIn||24e3,v=os(h,y);this.audioCtx=v.ctx;const _=v.source,L=this.audioCtx.
sampleRate,A=4096;this.processor=this.audioCtx.createScriptProcessor(A,1,1),this.processor.onaudioprocess=
$=>{if(!this.active||!this.capturing||this.micMuted)return;const B=$.inputBuffer.getChannelData(0),F=rs(
B,L,y);!F||!F.byteLength||this._sendAudio(F)},_.connect(this.processor);const M=this.audioCtx.createGain();
M.gain.value=0,this.processor.connect(M),M.connect(this.audioCtx.destination)})}_sendAudio(h){if(this.
active){if(this.direct){if(!this.ws||this.ws.readyState!==WebSocket.OPEN)return;try{this.ws.send(JSON.
stringify({realtimeInput:{audio:{data:oi(new Uint8Array(h)),mimeType:"audio/pcm;rate="+(this.rateIn||
16e3)}}}))}catch{}return}this.sessionId&&(this.audioQueue.push(new Uint8Array(h)),this.audioQueue.length>
24&&this.audioQueue.splice(0,this.audioQueue.length-24),this.audioFlush||(this.audioFlush=this._flushAudio()))}}async _flushAudio(){
try{for(;this.audioQueue.length&&this.sessionId;){const h=this.audioQueue.splice(0,this.audioQueue.length),
y=h.reduce(($,B)=>$+B.byteLength,0),v=new Uint8Array(y);let _=0;h.forEach($=>{v.set($,_),_+=$.byteLength});
const L="/api/realtime/audio?session_id="+encodeURIComponent(this.sessionId),A={method:"POST",credentials:"\
include",headers:{"X-CSRF-Token":csrfToken,"Content-Type":"application/octet-stream"},body:v.buffer},
M=window.ProgressSpinner&&typeof window.ProgressSpinner.manualRequestOptions=="function"?window.ProgressSpinner.
manualRequestOptions(A):A;try{await fetch(L,M)}catch{}}}finally{this.audioFlush=null}}_stopCapture(){
if(this.capturing=!1,this.processor){try{this.processor.disconnect()}catch{}this.processor=null}if(this.
userRecorder){const h=this.userRecorder;this.userRecorder=null,this.userRecorderDone=new Promise(y=>{
let v=!1;const _=l(()=>{v||(v=!0,y())},"finish");h.addEventListener("stop",_,{once:!0});try{h.stop()}catch{
_()}setTimeout(_,1500)})}if(this.stream){try{this.stream.getTracks().forEach(h=>h.stop())}catch{}this.
stream=null}if(this.audioCtx){try{this.audioCtx.close()}catch{}this.audioCtx=null}zn(),wn()}async enableMicCapture(){
if(!(!this.active||this.capturing))try{await this._startCapture(),this.capturing=!0,get("mic-btn")&&
(get("mic-btn").classList.remove("bg-gray-700"),get("mic-btn").classList.add("bg-red-600","animate-p\
ulse")),setStsStatus("\u8A71\u3057\u3066\u304F\u3060\u3055\u3044...",!0)}catch(h){showToast("\u30DE\u30A4\u30AF\u3092\u5229\u7528\u3067\
\u304D\u307E\u305B\u3093: "+(h&&h.message?h.message:h),"error",!0)}}async sendText(h){const y=String(
h||"").trim();if(!y||!this.active)return!1;if(!supportsLiveTextInput())return showToast("\u3053\u306E\u30E2\u30C7\u30EB\u306F\u97F3\u58F0\u5165\u529B\u5C02\
\u7528\u3067\u3059","warning",!0),!1;if(this.direct){if(!this.ws||this.ws.readyState!==WebSocket.OPEN)
return showToast("\u30E9\u30A4\u30D6\u63A5\u7D9A\u304C\u78BA\u7ACB\u3055\u308C\u3066\u3044\u307E\u305B\u3093",
"error",!0),!1;try{if(this.ws.send(JSON.stringify({clientContent:{turns:[{role:"user",parts:[{text:y}]}],
turnComplete:!0}})),this.userTranscript+=(this.userTranscript?`
`:"")+y,!this.directTranscribe&&window.LiveChatTranscript&&window.LiveChatTranscript.upsertTurn){const v=this.
_ensureDirectTurn("user",!0);v.text=y,this.activeDirectUserTurnId=null,window.LiveChatTranscript.upsertTurn(
v.id,"user",y)}else window.LiveChatTranscript&&window.LiveChatTranscript.log("user",this.userTranscript);
return setStsStatus("\u5FDC\u7B54\u5F85\u3061...",!0),!0}catch(v){return showToast("\u30C6\u30AD\u30B9\u30C8\u9001\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F: "+
(v&&v.message?v.message:v),"error",!0),!1}}try{const v=await apiFetch("/api/realtime/text",{method:"\
POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({session_id:this.sessionId,text:y})}),
_=await v.json().catch(()=>({}));if(!v.ok)throw new Error(_.error||"\u30C6\u30AD\u30B9\u30C8\u9001\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
return setStsStatus("\u5FDC\u7B54\u5F85\u3061...",!0),!0}catch(v){return showToast("\u30C6\u30AD\u30B9\u30C8\u9001\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F: "+
(v&&v.message?v.message:v),"error",!0),!1}}async sendTextOrStart(h){const y=String(h||"").trim();return!y||
!this.active&&(await this.start({textOnly:!0}),!this.active)?!1:await this.sendText(y)}async stop(){
if(!this.active)return;if(this.active=!1,this.stopping=!0,this._stopCapture(),setStsStatus("\u5FDC\u7B54\u3092\u5F85\u3063\u3066\u3044\u307E\
\u3059...",!0),this.audioFlush)try{await this.audioFlush}catch{}if(this.direct){if(this.ws&&this.ws.
readyState===WebSocket.OPEN)try{this.ws.send(JSON.stringify({realtimeInput:{audioStreamEnd:!0}}))}catch{}}else
try{await apiFetch("/api/realtime/commit",{method:"POST",headers:{"Content-Type":"application/json"},
body:JSON.stringify({session_id:this.sessionId})})}catch{}const h=Date.now(),y=this.responseDoneCount;
let v=this.lastAudioAt;for(;Date.now()-h<2e4&&!(this.responseDoneCount>y||(this.lastAudioAt>v&&(v=this.
lastAudioAt),!this.speechActive&&Date.now()-h>2e3&&Date.now()-v>2500));)await new Promise(_=>setTimeout(
_,250));await this._save()}async _save(){if(!this.saved){this.saved=!0,this.saving=!0;try{if(this.direct)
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
let h="";if(this.assistantAudioChunks.length){const A=this.assistantAudioChunks.reduce((B,F)=>B+F.byteLength,
0),M=new Uint8Array(A);let $=0;this.assistantAudioChunks.forEach(B=>{M.set(B,$),$+=B.byteLength}),h=
oi(M)}if(this.userRecorderDone)try{await this.userRecorderDone}catch{}const y=this.userAudioChunks.length?
await ls(new Blob(this.userAudioChunks)):"",v=!this.directTranscribe&&this.liveTurns.length?this.liveTurns.
map(A=>{const M={role:A.role,text:(A.text||"").trim()};if(A.role==="assistant"){A.thought&&A.thought.
trim()&&(M.thought=A.thought.trim());const $=this.directTurnAudioChunks.get(A.id)||[];if($.length){const B=$.
reduce((te,X)=>te+X.byteLength,0),F=new Uint8Array(B);let V=0;$.forEach(te=>{F.set(te,V),V+=te.byteLength}),
M.audio_base64=oi(F)}}return M}).filter(A=>A.text||A.thought||A.audio_base64):null,_=await apiFetch(
"/api/gemini/save_sts",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(
{thread_id:currentThreadId,model:this.directModel||get("model-select").value,user_text:this.userTranscript,
assistant_text:this.assistantTranscript,assistant_thought:this.assistantThought,audio_base64:h,user_audio_base64:y,
turns:v&&v.length?v:null,usage_metadata:this.usageMetadata||null,duration_ms:this.directStartedAt?Math.
max(0,Date.now()-this.directStartedAt):null})}),L=await _.json().catch(()=>({}));if(!_.ok)throw new Error(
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
-gray-700"))}};l(li,"RealtimeVoiceSession");let ai=li;function os(m,h){const y=window.AudioContext||
window.webkitAudioContext;if(!y)throw new Error("AudioContext not supported");let v=null;try{return v=
new y({sampleRate:h}),{ctx:v,source:v.createMediaStreamSource(m)}}catch{if(v)try{v.close()}catch{}return v=
new y,{ctx:v,source:v.createMediaStreamSource(m)}}}l(os,"openMicAudioSource");function rs(m,h,y){let v=m;
if(h!==y&&h>0&&y>0){const L=h/y,A=Math.floor(v.length/L),M=new Float32Array(A);for(let $=0;$<A;$++)M[$]=
v[Math.min(Math.floor($*L),v.length-1)];v=M}const _=new Int16Array(v.length);for(let L=0;L<v.length;L++){
const A=Math.max(-1,Math.min(1,v[L]));_[L]=A<0?A*32768:A*32767}return _.buffer}l(rs,"pcm16FromFloat3\
2");function oi(m){let h="";for(let v=0;v<m.length;v+=32768)h+=String.fromCharCode.apply(null,m.subarray(
v,v+32768));return btoa(h)}l(oi,"bytesToBase64");function ls(m){return new Promise((h,y)=>{const v=new FileReader;
v.onload=()=>h(String(v.result||"").split(",")[1]||""),v.onerror=()=>y(v.error||new Error("\u97F3\u58F0\u306E\u8AAD\u307F\u53D6\u308A\u306B\u5931\
\u6557\u3057\u307E\u3057\u305F")),v.readAsDataURL(m)})}l(ls,"blobToBase64");const Mt=new ai,ji=(()=>{
const y={idle:"bg-gray-600",connecting:"bg-amber-500 animate-pulse",streaming:"bg-emerald-600 animat\
e-pulse",paused:"bg-amber-500",stopped:"bg-gray-600",error:"bg-red-600",closed:"bg-gray-600"};let v=null,
_=null,L=!1,A=null,M=!1,$=0,B=0,F=null,V="idle",te=!1,X=null;const K=l(ae=>document.getElementById(ae),
"$"),ie=l(ae=>{const ce=Object.assign({},ae||{});return window.ProgressSpinner&&typeof window.ProgressSpinner.
manualRequestOptions=="function"?window.ProgressSpinner.manualRequestOptions(ce):(ce.progressSpinner=
!1,ce)},"noSpinner");function Z(ae,ce){V=ce;const Ae=K("lyria-status-text"),Ce=K("lyria-status-dot");
Ae&&(Ae.textContent=ae),Ce&&(Ce.className="w-2 h-2 rounded-full inline-block "+(y[ce]||y.idle)),be(),
Pe()}l(Z,"setStatus");function fe(){const ae=B?Math.floor((Date.now()-B)/1e3):0,ce=String(Math.floor(
ae/60)).padStart(2,"0"),Ae=String(ae%60).padStart(2,"0");return`${ce}:${Ae}`}l(fe,"formatElapsed");function le(){
B||(B=Date.now());const ae=K("lyria-elapsed");ae&&(ae.textContent=fe()),F||(F=window.setInterval(()=>{
const ce=K("lyria-elapsed");ce&&(ce.textContent=fe())},1e3))}l(le,"startElapsedTimer");function ge(){
F&&(window.clearInterval(F),F=null)}l(ge,"stopElapsedTimer");function be(){const ae=K("lyria-play-bt\
n"),ce=K("lyria-pause-btn"),Ae=K("lyria-stop-btn"),Ce=K("lyria-reset-btn"),Re=!!v,nt=V==="streaming"||
V==="connecting";if(ae){ae.disabled=te;const bt=ae.querySelector("i");bt&&(bt.className="fas fa-play")}
ce&&(ce.disabled=te||!nt),Ae&&(Ae.disabled=te||!Re||!nt),Ce&&(Ce.disabled=te||!Re||!nt)}l(be,"update\
TransportButtons");function Pe(){const ae=K("lyria-save-btn");if(!ae)return;const ce=!!v&&V!=="idle"&&
V!=="connecting"&&V!=="error";ae.classList.toggle("hidden",!ce)}l(Pe,"updateSaveButton");function Je(ae,ce){
const Ae=K("lyria-prompt-rows");if(!Ae)return;const Ce=document.createElement("div");Ce.className="f\
lex items-center gap-2",Ce.innerHTML=`
                        <input type="text" value="${escapeHtml(ae||"")}" placeholder="\u4F8B: minimal tec\
hno / warm acoustic guitar" class="flex-1 bg-gray-700 border border-gray-600 rounded px-2 py-1.5 tex\
t-[11px] text-white outline-none min-w-0" maxlength="4000">
                        <label class="flex items-center gap-1 text-[10px] text-gray-400 shrink-0">
                            <span>w</span>
                            <input type="range" min="0.1" max="5" step="0.1" value="${typeof ce=="nu\
mber"?ce:1}" class="accent-purple-400 w-16">
                            <span class="lyria-weight-label font-mono text-purple-300 w-8 text-right\
">${(typeof ce=="number"?ce:1).toFixed(1)}</span>
                        </label>
                        <button type="button" data-progress-no-spinner="true" class="lyria-prompt-re\
move shrink-0 w-6 h-6 rounded-full bg-gray-800 hover:bg-red-600 text-gray-400 hover:text-white text-\
[10px] flex items-center justify-center transition btn-hover"><i class="fas fa-times"></i></button>
                    `;const Re=Ce.querySelector('input[type="range"]'),nt=Ce.querySelector(".lyria-w\
eight-label");Re&&nt&&Re.addEventListener("input",()=>{nt.textContent=parseFloat(Re.value).toFixed(1)});
const bt=Ce.querySelector(".lyria-prompt-remove");bt&&bt.addEventListener("click",()=>{Ae.querySelectorAll(
".lyria-prompt-row-wrap").length<=1||Ce.remove()}),Ce.classList.add("lyria-prompt-row-wrap"),Ae.appendChild(
Ce)}l(Je,"addPromptRow");function et(){const ae=document.querySelectorAll("#lyria-prompt-rows .lyria\
-prompt-row-wrap"),ce=[];return ae.forEach(Ae=>{const Ce=Ae.querySelector('input[type="text"]'),Re=Ae.
querySelector('input[type="range"]'),nt=(Ce?Ce.value:"").trim();nt&&ce.push({text:nt,weight:parseFloat(
Re?Re.value:1)||1})}),ce}l(et,"collectPrompts");function ot(){const ae={},ce=l(ds=>{const ci=K(ds);return ci&&
ci.value!==""?parseFloat(ci.value):void 0},"num"),Ae=ce("lyria-bpm");Ae!==void 0&&(ae.bpm=Math.round(
Ae));const Ce=ce("lyria-guidance");Ce!==void 0&&(ae.guidance=Ce);const Re=ce("lyria-density");Re!==void 0&&
(ae.density=Re);const nt=ce("lyria-brightness");nt!==void 0&&(ae.brightness=nt);const bt=ce("lyria-t\
emperature");bt!==void 0&&(ae.temperature=bt);const dt=K("lyria-scale");dt&&dt.value&&(ae.scale=dt.value);
const Lt=K("lyria-mode");Lt&&Lt.value&&(ae.music_generation_mode=Lt.value);const Jt=K("lyria-mute-ba\
ss"),mn=K("lyria-mute-drums"),qi=K("lyria-only-bass-drums");return Jt&&(ae.mute_bass=Jt.checked),mn&&
(ae.mute_drums=mn.checked),qi&&(ae.only_bass_and_drums=qi.checked),ae}l(ot,"collectConfig");function St(){
[["lyria-bpm","lyria-bpm-label"],["lyria-guidance","lyria-guidance-label"],["lyria-density","lyria-d\
ensity-label"],["lyria-brightness","lyria-brightness-label"],["lyria-temperature","lyria-temperature\
-label"]].forEach(([ce,Ae])=>{const Ce=K(ce),Re=K(Ae);!Ce||!Re||Ce.addEventListener("input",()=>{const nt=parseFloat(
Ce.value);Re.textContent=ce==="lyria-bpm"?String(Math.round(nt)):nt.toFixed(1)})})}l(St,"bindRangeLa\
bels");function Ht(){if(A){try{A.close()}catch{}A=null}M=!1,$=0}l(Ht,"resetPlayback");function Rt(){
if(L=!1,_&&typeof _.abort=="function")try{_.abort()}catch{}_=null}l(Rt,"closeStream");async function qt(){
Rt(),_=new AbortController,L=!0;try{const ae=await fetch(`/api/gemini/music/stream?session_id=${encodeURIComponent(
v)}`,ie({method:"GET",signal:_.signal,headers:{Accept:"text/event-stream"},cache:"no-store"}));if(!ae.
ok){const Re=await ae.json().catch(()=>({}));throw new Error(Re.error||"\u30B9\u30C8\u30EA\u30FC\u30E0\u63A5\u7D9A\u306B\u5931\u6557\u3057\u307E\u3057\u305F")}
const ce=ae.body.getReader(),Ae=new TextDecoder;let Ce="";for(;L;){const{done:Re,value:nt}=await ce.
read();if(Re)break;Ce+=Ae.decode(nt,{stream:!0});const bt=Ce.split(`

`);Ce=bt.pop();for(const dt of bt){const Lt=dt.split(`
`).find(mn=>mn.startsWith("data: "));if(!Lt)continue;const Jt=Lt.slice(6);try{const mn=JSON.parse(Jt);
Ee(mn)}catch{}}}}catch(ae){if(ae&&ae.name==="AbortError")return;L&&(Z("\u30B9\u30C8\u30EA\u30FC\u30E0\u5207\u65AD\u3002\u518D\u63A5\u7D9A\u3057\u307E\u3059\u2026",
"connecting"),window.setTimeout(()=>{L&&v&&qt()},1200))}finally{L=!1}}l(qt,"openStream");function Ee(ae){
if(ae&&ae.snapshot){const ce=ae.status;if(ce==="error"){Z("\u30A8\u30E9\u30FC","error"),ge();return}
if(ce==="closed"||ce==="stopped"){Z("\u7D42\u4E86","closed"),ge();return}Z(ce==="paused"?"\u4E00\u6642\u505C\u6B62\u4E2D":
"\u63A5\u7D9A\u4E2D...",ce==="paused"?"paused":"connecting");return}if(ae&&ae.audio){Z("\u518D\u751F\u4E2D...",
"streaming"),le(),we(ae.audio);return}if(ae&&ae.error){Z("\u30A8\u30E9\u30FC: "+ae.error,"error"),ge();
return}if(ae&&ae.final){Z("\u7D42\u4E86","closed"),ge(),be();return}}l(Ee,"handleStreamMessage");function we(ae){
if(!ae)return;if(!A){const dt=window.AudioContext||window.webkitAudioContext;if(!dt)return;A=new dt(
{sampleRate:48e3}),M=!1,$=0}let ce;try{const dt=atob(ae);ce=new Uint8Array(dt.length);for(let Lt=0;Lt<
dt.length;Lt++)ce[Lt]=dt.charCodeAt(Lt)}catch{return}const Ae=new Int16Array(ce.buffer),Ce=Math.floor(
Ae.length/2);if(Ce<1)return;const Re=A.createBuffer(2,Ce,48e3);for(let dt=0;dt<2;dt++){const Lt=Re.getChannelData(
dt);for(let Jt=0;Jt<Ce;Jt++)Lt[Jt]=Ae[Jt*2+dt]/32768}A.state==="suspended"&&A.resume();const nt=A.createBufferSource();
nt.buffer=Re,nt.connect(A.destination),M||($=A.currentTime+.08,M=!0);const bt=Math.max(A.currentTime,
$);nt.start(bt),$=bt+Re.duration}l(we,"playChunk");async function We(ae,ce){const Ae=await fetch("/a\
pi/gemini/music/command",ie({method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(
Object.assign({session_id:v,type:ae},ce||{}))})),Ce=await Ae.json().catch(()=>({}));if(!Ae.ok)throw new Error(
Ce.error||"\u30B3\u30DE\u30F3\u30C9\u9001\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F");return Ce}
l(We,"apiCommand");async function lt(){if(te)return;const ae=et();if(!ae.length){showToast("\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u5165\u529B\
\u3057\u3066\u304F\u3060\u3055\u3044","warning",!0);return}te=!0,be(),Z("\u63A5\u7D9A\u4E2D...","con\
necting");try{const ce=await fetch("/api/gemini/music/start",ie({method:"POST",headers:{"Content-Typ\
e":"application/json"},body:JSON.stringify({weighted_prompts:ae,config:ot()})})),Ae=await ce.json().
catch(()=>({}));if(!ce.ok)throw new Error(Ae.error||"\u30BB\u30C3\u30B7\u30E7\u30F3\u958B\u59CB\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
v=Ae.session_id,X=ot(),Z("\u63A5\u7D9A\u4E2D...","connecting"),qt()}catch(ce){Z("\u30A8\u30E9\u30FC: "+
ce.message,"error"),showToast("Lyria RealTime: "+ce.message,"error",!0)}finally{te=!1,be()}}l(lt,"st\
artSession");async function $t(ae){if(v){te=!0,be();try{await We("control",{action:ae}),ae==="PLAY"?
Z("\u518D\u751F\u4E2D...","streaming"):ae==="PAUSE"?Z("\u4E00\u6642\u505C\u6B62\u4E2D","paused"):ae===
"STOP"?Z("\u505C\u6B62\u4E2D","stopped"):ae==="RESET_CONTEXT"&&Z("\u30B3\u30F3\u30C6\u30AD\u30B9\u30C8\u3092\u30EA\u30BB\u30C3\u30C8...",
"connecting")}catch(ce){showToast("Lyria RealTime: "+ce.message,"error",!0),Z("\u30A8\u30E9\u30FC: "+
ce.message,"error")}finally{te=!1,be()}}}l($t,"control");async function Ut(){if(!v)return;const ae=et();
if(!ae.length){showToast("\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"warning",!0);return}te=!0;try{await We("prompts",{weighted_prompts:ae}),Z("\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u9069\u7528\u3057\u307E\u3057\u305F",
V==="paused"?"paused":"streaming"),showToast("\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u9069\u7528\u3057\u307E\u3057\u305F",
"success")}catch(ce){showToast("Lyria RealTime: "+ce.message,"error",!0)}finally{te=!1,be()}}l(Ut,"a\
pplyPrompts");async function sn(){if(!v)return;const ae=ot(),ce=X||{},Ae=ae.bpm!==void 0&&ae.bpm!==ce.
bpm,Ce=ae.scale!==void 0&&ae.scale!==ce.scale,Re=Ae||Ce;te=!0;try{await We("config",{config:ae,reset_context:Re}),
X=ae,Z(Re?"\u8A2D\u5B9A\u3092\u9069\u7528\u3057\u307E\u3057\u305F\uFF08\u30B3\u30F3\u30C6\u30AD\u30B9\u30C8\u3092\u30EA\u30BB\u30C3\u30C8\uFF09":
"\u8A2D\u5B9A\u3092\u9069\u7528\u3057\u307E\u3057\u305F",V==="paused"?"paused":"streaming"),showToast(
Re?"\u8A2D\u5B9A\u3092\u9069\u7528\u3057\u307E\u3057\u305F\uFF08\u30B3\u30F3\u30C6\u30AD\u30B9\u30C8\u3092\u30EA\u30BB\u30C3\u30C8\uFF09":
"\u8A2D\u5B9A\u3092\u9069\u7528\u3057\u307E\u3057\u305F","success")}catch(nt){showToast("Lyria RealT\
ime: "+nt.message,"error",!0)}finally{te=!1,be()}}l(sn,"applyConfig");async function Te(){if(v){te=!0,
Z("\u4FDD\u5B58\u4E2D...","connecting"),be();try{const ae=await fetch("/api/gemini/music/save",ie({method:"\
POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({session_id:v,thread_id:currentThreadId||
null})})),ce=await ae.json().catch(()=>({}));if(!ae.ok)throw new Error(ce.error||"\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
Z("\u4FDD\u5B58\u3057\u307E\u3057\u305F","closed"),ge(),showToast("\u30C1\u30E3\u30C3\u30C8\u306B\u4FDD\u5B58\u3057\u307E\u3057\u305F",
"success"),ce.thread_id&&(currentThreadId=String(ce.thread_id),history.pushState({},"","/c/"+ce.thread_id),
get("welcome-screen").classList.add("hidden")),await loadMessages(ce.thread_id||currentThreadId),rt(
!0)}catch(ae){Z("\u30A8\u30E9\u30FC: "+ae.message,"error"),showToast("Lyria RealTime: "+ae.message,"\
error",!0)}finally{te=!1,be()}}}l(Te,"saveSession");function Se(){const ae=K("lyria-prompt-rows");ae&&
(ae.innerHTML=""),Je("",1),X=null,B=0,["lyria-bpm","lyria-guidance","lyria-density","lyria-brightnes\
s","lyria-temperature"].forEach(Ce=>{const Re=K(Ce);Re&&(Re.value=Ce==="lyria-bpm"?"120":Ce==="lyria\
-guidance"?"4":Ce==="lyria-temperature"?"1.1":"0.5")});const ce=K("lyria-scale");ce&&(ce.value="");const Ae=K(
"lyria-mode");Ae&&(Ae.value="QUALITY"),["lyria-mute-bass","lyria-mute-drums","lyria-only-bass-drums"].
forEach(Ce=>{const Re=K(Ce);Re&&(Re.checked=!1)}),St()}l(Se,"resetControls");function rt(ae){Rt(),v&&
fetch("/api/gemini/music/cancel",ie({method:"POST",headers:{"Content-Type":"application/json"},body:JSON.
stringify({session_id:v})})).catch(()=>{}),v=null,L=!1,ge(),Ht()}l(rt,"closeAndCleanup");async function Gt(ae){
if(!isLyriaRealtimeModel()){showToast("Lyria RealTime \u30E2\u30C7\u30EB\u3092\u9078\u629E\u3057\u3066\u304F\u3060\u3055\u3044",
"warning",!0);return}const ce=String(ae||"").trim(),Ae=K("lyria-prompt-rows");if(ce&&Ae&&(Ae.innerHTML=
"",Je(ce,1)),v){await Ut();return}!ce&&Ae&&!Ae.children.length&&Je("ambient electronic",1),await lt()}
l(Gt,"sendPromptFromChat");function an(){const ae=K("lyria-play-btn");ae&&ae.addEventListener("click",
()=>{if(!v){lt();return}$t("PLAY")});const ce=K("lyria-pause-btn");ce&&ce.addEventListener("click",()=>$t(
"PAUSE"));const Ae=K("lyria-stop-btn");Ae&&Ae.addEventListener("click",()=>$t("STOP"));const Ce=K("l\
yria-reset-btn");Ce&&Ce.addEventListener("click",()=>$t("RESET_CONTEXT"));const Re=K("lyria-add-prom\
pt-btn");Re&&Re.addEventListener("click",()=>Je("",1));const nt=K("lyria-apply-prompts-btn");nt&&nt.
addEventListener("click",Ut);const bt=K("lyria-apply-config-btn");bt&&bt.addEventListener("click",sn);
const dt=K("lyria-save-btn");dt&&dt.addEventListener("click",Te),St(),Se(),window.openLyriaStudio=Gt,
window.sendLyriaRealtimePrompt=Gt}l(an,"init");function ht(){te||rt(!1)}return l(ht,"requestClose"),
{init:an,open:Gt,sendPromptFromChat:Gt,requestClose:ht}})();ji.init(),window.closeLyriaStudio=()=>ji.
requestClose();const Oi=(()=>{const m="live-chat-turn-container",h=l(X=>document.getElementById(X),"\
$");function y(){const X=h("chat-container");if(!X)return null;const K=h("welcome-screen");K&&K.classList.
add("hidden");let ie=h(m);return ie||(ie=document.createElement("div"),ie.id=m,ie.className="live-ch\
at-turn max-w-3xl mx-auto w-full",X.appendChild(ie)),ie}l(y,"ensureContainer");function v(){const X=h(
"chat-container");X&&(X.scrollTop=X.scrollHeight)}l(v,"scrollChat");function _(){L()}l(_,"reset");function L(){
const X=h(m);X&&X.remove()}l(L,"clear");function A(X,K){X&&(X.querySelectorAll(".live-chat-row.is-ac\
tive").forEach(ie=>{ie!==K&&ie.classList.remove("is-active")}),K&&K.classList.add("is-active"))}l(A,
"markLatestActive");function M(X,K){const ie=document.createElement("div");return ie.dataset.liveRole=
X,K&&(ie.dataset.liveTurnId=String(K)),ie.className=X==="user"?"live-chat-row flex justify-end":"liv\
e-chat-row flex justify-start",X==="user"?ie.innerHTML='<div class="max-w-[85%] rounded-2xl px-4 py-\
2.5 bg-blue-600/85 text-white text-sm shadow"><div class="live-chat-badge"><span class="audio-live-d\
ot"></span><span>Live \u767A\u8A71</span></div><div class="live-chat-text whitespace-pre-wrap break-words"></d\
iv></div>':ie.innerHTML='<div class="max-w-[90%] rounded-2xl px-4 py-3 bg-gray-800/85 border border-\
gray-700/80 text-gray-100 text-sm shadow"><div class="live-chat-badge"><span class="audio-live-dot">\
</span><span>Live \u5FDC\u7B54</span></div><div class="live-chat-thought hidden"></div><div class="live-chat-t\
ext whitespace-pre-wrap break-words"></div></div>',ie}l(M,"buildRow");function $(X,K){const ie=String(
K);return Array.from(X.children).find(Z=>Z.dataset&&Z.dataset.liveTurnId===ie)||null}l($,"findTurnRo\
w");function B(X,K,ie){if(!X||!ie||!String(ie).trim())return;const Z=y();if(!Z)return;let fe=$(Z,X);
fe||(fe=M(K==="user"?"user":"assistant",X),Z.appendChild(fe));const le=fe.querySelector(".live-chat-\
text");le&&(le.textContent=String(ie)),A(Z,fe),v()}l(B,"upsertTurn");function F(X,K){if(!X||!K||!String(
K).trim())return;const ie=y();if(!ie)return;let Z=$(ie,X);Z||(Z=M("assistant",X),ie.appendChild(Z));
const fe=Z.querySelector(".live-chat-thought");fe&&(fe.textContent=String(K),fe.classList.remove("hi\
dden")),A(ie,Z),v()}l(F,"upsertThought");function V(X,K){if(!K||!String(K).trim())return;const ie=y();
if(!ie)return;const Z=X==="user"?'[data-live-role="user"]':'[data-live-role="assistant"]';let fe=ie.
querySelector(Z);fe||(fe=M(X==="user"?"user":"assistant",null),ie.appendChild(fe));const le=fe.querySelector(
".live-chat-text");le&&(le.textContent=String(K)),A(ie,fe),v()}l(V,"log");function te(X){if(!X||!String(
X).trim())return;const K=y();if(!K)return;let ie=K.querySelector('[data-live-role="assistant"]');if(ie||
(V("assistant","\u2026"),ie=K.querySelector('[data-live-role="assistant"]')),!ie)return;const Z=ie.querySelector(
".live-chat-thought");Z&&(Z.textContent=String(X),Z.classList.remove("hidden")),v()}return l(te,"log\
Thought"),window.LiveChatTranscript={reset:_,clear:L,log:V,logThought:te,upsertTurn:B,upsertThought:F},
{reset:_,clear:L,log:V,logThought:te,upsertTurn:B,upsertThought:F}})();(()=>{const m=l(B=>document.getElementById(
B),"$");let h=!1,y=null;function v(){const B=m("audio-settings-popover"),F=m("audio-settings-trigger");
!B||h||(typeof closeMinimalOptions=="function"&&closeMinimalOptions(),typeof hideThinkingSlider=="fu\
nction"&&hideThinkingSlider(),y&&(clearTimeout(y),y=null),B.classList.remove("hidden"),h=!0,F&&F.setAttribute(
"aria-expanded","true"),requestAnimationFrame(()=>{requestAnimationFrame(()=>{h&&B.classList.add("is\
-open")})}))}l(v,"open");function _(){const B=m("audio-settings-popover"),F=m("audio-settings-trigge\
r");!B||!h||(h=!1,B.classList.remove("is-open"),F&&F.setAttribute("aria-expanded","false"),y&&clearTimeout(
y),y=setTimeout(()=>{h||B.classList.add("hidden"),y=null},260))}l(_,"close");function L(){h?_():v()}
l(L,"toggle");function A(){var X,K,ie;const B=typeof getAudioUiMode=="function"?getAudioUiMode():"no\
ne",F=m("sts-mode-label"),V=m("audio-settings-summary-text");if(!V)return;const te=[];if(B==="live-h\
ybrid"||B==="voice-only"){const Z=m("model-select")?m("model-select").value:"",fe=typeof OPENAI_LIVE_STS_MODELS!=
"undefined"&&OPENAI_LIVE_STS_MODELS.has(Z),le=m("sts-live-mode"),ge=fe&&!!(le&&le.value==="translate");
F&&(isGeminiLiveTranslateModel()||Z==="gpt-realtime-translate"||ge?F.textContent="Translate":isGeminiLiveTranscribeModel()||
isXaiLiveTranscribeModel()||isTranscriptionModel()?F.textContent="STT":F.textContent="Live");const be=m(
"sts-voice-wrap"),Pe=m("sts-voice");be&&!be.classList.contains("hidden")&&Pe&&Pe.value&&te.push(((X=
Pe.options[Pe.selectedIndex])==null?void 0:X.text)||Pe.value);const Je=m("sts-lang-wrap"),et=m("sts-\
target-lang");Je&&!Je.classList.contains("hidden")&&et&&te.push(`\u2192 ${((K=et.options[et.selectedIndex])==
null?void 0:K.text)||et.value}`);const ot=m("sts-speed-wrap"),St=m("sts-speed");ot&&!ot.classList.contains(
"hidden")&&St&&te.push(`${Number(St.value||1).toFixed(2)}x`),fe&&te.push(ge?"\u540C\u6642\u901A\u8A33":
"\u540C\u6642\u767A\u8A71")}else if(B==="tts"){F&&(F.textContent="TTS");const Z=m("tts-voice");Z&&Z.
value&&te.push(((ie=Z.options[Z.selectedIndex])==null?void 0:ie.text)||Z.value);const fe=m("tts-spee\
d");fe&&!fe.disabled&&te.push(`${Number(fe.value||1).toFixed(2)}x`)}else if(B==="asr"){F&&(F.textContent=
"ASR");const Z=m("sarashina-asr-format");Z&&Z.value&&te.push(Z.value)}else if(B==="lyria"){F&&(F.textContent=
"Music");const Z=m("music-instrumental");te.push(Z&&Z.checked?"\u30A4\u30F3\u30B9\u30C8\u30A5\u30EB\u30E1\u30F3\u30BF\u30EB":
"\u30DC\u30FC\u30AB\u30EB\u3042\u308A")}else if(B==="lyria-realtime"){F&&(F.textContent="Lyria Live");
const Z=m("lyria-bpm");Z&&te.push(`${Z.value} BPM`)}V.textContent=te.length?te.join(" \xB7 "):"\u8A2D\u5B9A"}
l(A,"updateSummary");function M(B){B==="none"&&_(),A()}l(M,"syncModel");function $(){const B=m("audi\
o-settings-trigger"),F=m("audio-settings-summary"),V=m("audio-settings-popover-close"),te=m("audio-s\
ettings-popover");B&&B.addEventListener("click",X=>{X.stopPropagation(),L()}),F&&F.addEventListener(
"click",X=>{X.stopPropagation(),L()}),V&&V.addEventListener("click",()=>_()),te&&(te.addEventListener(
"change",X=>{X&&X.target&&X.target.id==="sts-live-mode"&&typeof updateStsOptions=="function"&&updateStsOptions(),
A()}),te.addEventListener("input",()=>A())),document.addEventListener("click",X=>{if(!h)return;const K=m(
"audio-composer-wrap");K&&!K.contains(X.target)&&_()}),document.addEventListener("keydown",X=>{h&&X.
key==="Escape"&&_()}),window.AudioSettingsPopover={open:v,close:_,toggle:L,updateSummary:A,syncModel:M},
window.VoiceStudioOpen=!1,window.VoiceStudio={open:v,close:_,closeIfOpen:_,log:Oi.log,logThought:Oi.
logThought,isStudioMode:l(()=>isStsModel(),"isStudioMode"),syncDock:l(()=>A(),"syncDock")},A()}return l(
$,"init"),{init:$,open:v,close:_,toggle:L,updateSummary:A,syncModel:M}})().init();let pn=null;function ms(){
if(pn&&(pn.stop(),pn=null),qn){try{qn.pause()}catch{}try{qn.src=""}catch{}qn=null}}l(ms,"stopStsPlay\
back");function Ni(){if(Mt.isActive()){Mt._cancel();return}Tt&&Tt.state==="recording"&&(ii=!0,Tt.stop())}
l(Ni,"cancelRecording");function Ri(){const m=isStsModel(),h=navigator.mediaDevices&&navigator.mediaDevices.
getSupportedConstraints?navigator.mediaDevices.getSupportedConstraints():{},y={channelCount:1};return m&&
!isTranscriptionModel()&&!isGeminiLiveTranscribeModel()&&!isXaiLiveTranscribeModel()?(h.echoCancellation!==
!1&&(y.echoCancellation=!0),h.noiseSuppression!==!1&&(y.noiseSuppression=!0),h.autoGainControl!==!1&&
(y.autoGainControl=!0),{audio:y}):m?{audio:!0}:(h.echoCancellation&&(y.echoCancellation=!1),h.noiseSuppression&&
(y.noiseSuppression=!1),h.autoGainControl&&(y.autoGainControl=!1),{audio:y})}l(Ri,"getMicCaptureCons\
traints"),get("mic-btn").onclick=async()=>{if(abortController){showToast("\u56DE\u7B54\u751F\u6210\u4E2D\u3067\u3059\u3002\u5B8C\u4E86\u307E\u3067\u304A\u5F85\u3061\u3044\u305F\u3060\u304F\u304B\u3001\u505C\u6B62\u3057\u3066\u304F\
\u3060\u3055\u3044\u3002","warning",!0);return}if(uploadProgressState.active>0){showToast("\u30D5\u30A1\u30A4\u30EB\u306E\u9001\u4FE1\u30FB\u51E6\
\u7406\u4E2D\u3067\u3059\u3002\u3057\u3070\u3089\u304F\u304A\u5F85\u3061\u304F\u3060\u3055\u3044\u3002",
"warning",!0);return}if(Mt.isActive()){if(!Mt.capturing){await Mt.enableMicCapture();return}get("mic\
-btn").classList.remove("bg-red-600","animate-pulse","is-live-active"),get("mic-btn").classList.add(
"bg-gray-700"),Mt.stop();return}if(Tt&&Tt.state==="recording"){Tt.stop(),get("mic-btn").classList.remove(
"bg-red-600","animate-pulse"),get("mic-btn").classList.add("bg-gray-700"),isStsModel()||un("\u9332\u97F3\u3092\u51E6\u7406\u4E2D\u2026",
"processing"),isStsModel()&&setStsStatus("Processing...",!0);return}try{if(isStsModel())try{const y=new Audio;
y.src="data:audio/wav;base64,UklGRiQAAABXQVZFRm10IBAAAAABAAEARKwAAIhYAQACABAAZGF0YQAAAAA=",y.play().
catch(()=>{})}catch{}if(isRealtimeSessionModel()){await Mt.start();return}isStsModel()||(Ii(),un("\u9332\u97F3\
\u6E96\u5099\u4E2D\u2026","processing"));const m=await navigator.mediaDevices.getUserMedia(Ri());Tt=
new MediaRecorder(m),Fn=[],ii=!1;const h=isStsModel();Tt.ondataavailable=y=>Fn.push(y.data),Tt.onstop=
async()=>{if(ii){Fn=[],get("file-preview").classList.add("hidden"),m.getTracks().forEach(A=>A.stop()),
zn(),wn(),h||(un("\u9332\u97F3\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F","idle"),
Wn=setTimeout(()=>un("","hidden"),900)),isStsModel()&&setStsStatus("Canceled",!1),setTimeout(()=>{isStsModel()&&
setStsStatus("Tap to speak",!1)},800);return}const y=new Blob(Fn,{type:"audio/webm"}),v=new File([y],
"recording.webm",{type:"audio/webm"}),_=new FormData;_.append("file",v),get("file-preview").classList.
remove("hidden");const L=h;get("file-name").innerText=L?"Processing voice...":"Transcribing...";try{
if(L){if(!currentThreadId){const Z=await(await apiFetch(CHAT_CONFIG.urls.handleThreads,{method:"POST",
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
"/sts",{method:"POST",body:_});if(!A.ok){const ie=await A.json().catch(()=>({}));throw new Error(ie.
error||"Speech-to-speech failed")}const M=A.body.getReader(),$=new TextDecoder;let B="",F=null,V=null;
stsOpt("sts-auto-play")&&(V=new In,pn=V),setStsStatus(isTranscriptionModel()?"Transcribing...":"Proc\
essing audio...",!0);let te=!0,X="",K="";for(;;){const{done:ie,value:Z}=await M.read();if(ie)break;B+=
$.decode(Z,{stream:!0});const fe=B.split(`
`);B=fe.pop();for(const le of fe){if(!le.trim())continue;const ge=JSON.parse(le);if(ge.error)throw new Error(
ge.error);ge.audio_delta&&V&&(te&&(setStsStatus("Playing response...",!1),te=!1),await V.addChunk(ge.
audio_delta)),ge.input_delta&&(X+=ge.input_delta,window.VoiceStudio&&window.VoiceStudio.log("user",X)),
ge.transcript_delta&&(K+=ge.transcript_delta,window.VoiceStudio&&window.VoiceStudio.log("assistant",
K)),(ge.final||ge.audio_url)&&(F=ge)}}window.VoiceStudio&&!X.trim()&&window.VoiceStudio.log("user","\
\uFF08\u97F3\u58F0\u30E1\u30C3\u30BB\u30FC\u30B8\uFF09"),F&&(F.audio_url||F.transcription_only)&&(stsOpt(
"sts-auto-restart")&&isStsModel()?setTimeout(()=>{setStsStatus("Listening...",!0),get("mic-btn").click()},
500):setStsStatus("Tap to speak",!1),await loadMessages(currentThreadId))}else{const A=get("set-mic-\
transcribe-mode");if(!!(A&&A.value==="llm")&&!supportsAudioInputModel()){showToast("\u73FE\u5728\u306E\u30E2\u30C7\u30EB\u306FLLM\u97F3\u58F0\u6587\u5B57\u8D77\u3053\
\u3057\uFF08\u97F3\u58F0\u5165\u529B\uFF09\u306B\u5BFE\u5FDC\u3057\u3066\u3044\u307E\u305B\u3093","e\
rror",!0);return}_.append("llm_model",get("model-select")&&get("model-select").value||"");const B=await(await apiFetch(
CHAT_CONFIG.urls.transcribe,{method:"POST",body:_})).json();if(B.transcript){const F=get("prompt-inp\
ut");F.value+=(F.value?" ":"")+B.transcript,F.style.height="auto",F.style.height=F.scrollHeight+"px"}else
showToast(B.error||"Transcription failed","error",!0)}}catch(A){showToast("Audio processing error: "+
A.message,"error",!0)}finally{get("file-preview").classList.add("hidden"),m.getTracks().forEach(A=>A.
stop()),zn(),wn(),L||un("","hidden"),L&&setStsStatus("Tap to speak",!1)}},Tt.start(),get("mic-btn").
classList.remove("bg-gray-700"),get("mic-btn").classList.add("bg-red-600","animate-pulse"),isStsModel()||
(un("\u9332\u97F3\u4E2D\u2026","recording"),ss(m)),as(m),isStsModel()&&setStsStatus("Recording... Ta\
p to stop",!0)}catch{wn(),isStsModel()||un("","hidden"),alert("Microphone access denied or not avail\
able.")}};const jn=l((m,h)=>{if(!m)return;const y=m.querySelector("span");y?y.textContent=h:m.textContent=
h},"setLibBtnLabel");window.updateLibSelectionUi=function(){lib.selected||(lib.selected=new Set);const m=lib.
selected.size,h=get("lib-del-btn"),y=get("lib-download-btn"),v=get("lib-attach-btn"),_=get("lib-rena\
me-btn"),L=get("lib-usage-btn");if(h&&(h.disabled=m===0,jn(h,m?`\u524A\u9664 (${m})`:"\u524A\u9664")),
y&&(y.disabled=m===0,jn(y,m?`\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9 (${m})`:"\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9")),
v&&(v.disabled=m===0,jn(v,m?`\u6DFB\u4ED8 (${m})`:"\u6DFB\u4ED8")),_&&(_.disabled=m!==1,jn(_,"\u540D\u524D\u5909\u66F4")),
L&&(L.disabled=m!==1,jn(L,"\u4F7F\u7528\u30C1\u30E3\u30C3\u30C8")),lib.modal){const A=window.matchMedia(
"(max-width: 768px)").matches;lib.modal.classList.toggle("lib-selecting",A&&m>0)}};function Bi(m){lib.
attachMode=!!m}l(Bi,"setLibAttachMode");const Fi=l((m=!1)=>{Bi(m),showModal("lib-modal"),loadLibraryFiles(),
location.pathname!=="/library"&&history.pushState({modal:"library"},"","/library")},"openLibModal");
if(window.closeLibModal=(m=!1)=>{window.__libProjectAttachCallback=null,hideModal("lib-modal"),!m&&location.
pathname==="/library"&&history.back()},get("lib-btn").onclick=()=>Fi(!1),get("lib-del-btn").onclick=
deleteSelectedFiles,get("lib-download-btn")&&(get("lib-download-btn").onclick=()=>downloadSelectedLibraryFiles()),
get("lib-attach-btn")&&(get("lib-attach-btn").onclick=()=>{if(typeof window.__libProjectAttachCallback==
"function"){const m=window.__libProjectAttachCallback;window.__libProjectAttachCallback=null,m(Array.
from(lib.selected||[]));return}attachSelectedLibraryFiles()}),get("lib-rename-btn")&&(get("lib-renam\
e-btn").onclick=()=>renameSelectedLibraryFile()),get("lib-usage-btn")&&(get("lib-usage-btn").onclick=
()=>showSelectedFileUsage()),get("upload-lib-btn")&&(get("upload-lib-btn").onclick=()=>Fi(!0)),get("\
lib-search")){let m=null;get("lib-search").oninput=()=>{lib.searchQuery=(get("lib-search").value||"").
trim(),m&&clearTimeout(m),m=setTimeout(()=>loadLibraryFiles(),250)}}if(get("lib-sort")){const m=localStorage.
getItem(LIB_SORT_KEY)||"newest";get("lib-sort").value=m,get("lib-sort").onchange=()=>{const h=get("l\
ib-sort").value||"newest";localStorage.setItem(LIB_SORT_KEY,h),loadLibraryFiles()}}get("lib-favorite\
-filter-btn")&&(lib.favoritesOnly=localStorage.getItem(LIB_FAVORITES_ONLY_KEY)==="true",get("lib-fav\
orite-filter-btn").onclick=()=>{lib.favoritesOnly=!lib.favoritesOnly,localStorage.setItem(LIB_FAVORITES_ONLY_KEY,
String(lib.favoritesOnly)),loadLibraryFiles()}),get("lib-load-more-btn")&&(get("lib-load-more-btn").
onclick=()=>loadLibraryFiles(!0));const cs=l(()=>{editingSkillUuid=null,get("skill-modal-title").textContent=
"Create New Skill",get("save-skill-btn").innerText="Create Skill",showModal("skill-modal"),get("skil\
l-name").value="",get("skill-desc").value="",get("skill-inst").value="",location.pathname!=="/skill"&&
history.pushState({modal:"skill"},"","/skill")},"openSkillModal");window.closeSkillModal=(m=!1)=>{hideModal(
"skill-modal"),!m&&location.pathname==="/skill"&&history.back()},get("add-skill-btn").onclick=()=>cs(),
get("save-skill-btn").onclick=async()=>{const m=get("skill-name").value,h=get("skill-desc").value,y=get(
"skill-inst").value;if(m&&y){const v=editingSkillUuid?"PUT":"POST",_=editingSkillUuid?`/api/skills/${editingSkillUuid}`:
CHAT_CONFIG.urls.handleSkills;await apiFetch(_,{method:v,headers:{"Content-Type":"application/json"},
body:JSON.stringify({name:m,description:h,instruction:y})}),window.closeSkillModal(),loadSkills(),editingSkillUuid&&
activeSkill&&activeSkill.uuid===editingSkillUuid&&(activeSkill.name=m,activeSkill.instruction=y,applyActiveSkill(
activeSkill))}else alert("Name and Instruction are required.")},document.addEventListener("click",function(m){
if(m.target.closest(".edit-btn")){const y=m.target.closest(".edit-btn").getAttribute("data-id");beginEditMessage(
y)}if(m.target.closest(".code-toggle")){const h=m.target.closest(".code-toggle"),y=h.closest(".code-\
wrapper");if(!y)return;const v=y.classList.toggle("collapsed");y.setAttribute("data-collapsed",v?"tr\
ue":"false"),h.setAttribute("aria-expanded",v?"false":"true"),h.innerHTML=v?'<i class="fas fa-chevro\
n-down"></i>':'<i class="fas fa-chevron-up"></i>',h.title=v?"\u5C55\u958B":"\u6298\u308A\u305F\u305F\u3080",
h.setAttribute("aria-label",v?"\u5C55\u958B":"\u6298\u308A\u305F\u305F\u3080")}if(m.target.closest("\
.download-btn")){const h=m.target.closest(".download-btn"),y=h.getAttribute("data-code"),v=(h.getAttribute(
"data-lang")||"txt").toLowerCase();if(y)try{const _=decodeURIComponent(y),L=new Blob([_],{type:"text\
/plain"}),A=URL.createObjectURL(L),M=document.createElement("a");M.href=A;let B={python:"py",javascript:"\
js",typescript:"ts",markdown:"md",html:"html",css:"css",json:"json",xml:"xml",sql:"sql",bash:"sh",sh:"\
sh",shell:"sh",zsh:"sh",c:"c",cpp:"cpp",csharp:"cs",cs:"cs",java:"java",kotlin:"kt",swift:"swift",go:"\
go",rust:"rs",ruby:"rb",php:"php",perl:"pl",lua:"lua",r:"r",matlab:"m",yaml:"yaml",yml:"yaml",toml:"\
toml",ini:"ini",plaintext:"txt",text:"txt"}[v]||v;(v.length>8||/[^a-z0-9]/.test(v))&&(B="txt");let F=`\
code.${B}`;v==="dockerfile"&&(F="Dockerfile"),v==="makefile"&&(F="Makefile"),M.download=F,document.body.
appendChild(M),M.click(),document.body.removeChild(M),URL.revokeObjectURL(A)}catch(_){console.error(
"Download failed",_)}}if(m.target.closest(".coding-target-btn")&&selectCodingTargetFromButton(m.target.
closest(".coding-target-btn")),m.target.closest(".copy-btn")){const h=m.target.closest(".copy-btn"),
y=h.getAttribute("data-code");y&&window.copyCode(h,y)}if(m.target.closest(".html-preview-btn")){const y=m.
target.closest(".html-preview-btn").getAttribute("data-code");y&&openHtmlCodePreview(y)}if(m.target.
closest(".canvas-preview-btn")){const h=m.target.closest(".canvas-preview-btn");previewCanvasCodeFromButton(
h)}}),document.querySelectorAll(".modal-overlay").forEach(m=>{m.addEventListener("click",h=>{h.target===
m&&hi(m.id)})}),currentThreadId?loadMessages(currentThreadId):schedulePromptTokenEstimate(!0)});function updateFilePreview(){
const e=get("file-preview"),t=get("file-name"),n=get("upload-total-progress"),i=get("upload-total-pr\
ogress-bar"),a=get("file-preview-thumbs"),o=get("upload-modal-status-text"),r=get("upload-modal-tota\
l-progress"),c=get("upload-modal-total-progress-bar");if(!e||!t)return;if(a){const C=document.querySelectorAll(
"#upload-list .upload-row");a.innerHTML="",C.forEach((E,N)=>{const D=E.getAttribute("data-local-url"),
G=E.getAttribute("data-filename"),I=E.querySelector("img.upload-preview")!==null;let j;if(I){let T=D;
if(!T&&G){const P=G.replace(/^\d+\//,"");T=buildAttachmentPreviewUrl(P)}T&&(j=document.createElement(
"img"),j.src=T,j.className="thumb-item shadow-sm",j.dataset.viewerSrc=T,j.dataset.viewerFilename=G||
T.split("/").pop(),j.uploadRow=E,j.onclick=function(P){P.preventDefault(),openImageViewer(this.dataset.
viewerSrc,".thumb-item",this)},j.onerror=function(){this.parentElement.replaceChild(d("ERR"),this)})}
j||(j=d("FILE")),j.style.animationDelay=`${N*32}ms`,a.appendChild(j)}),C.length>0?a.classList.remove(
"hidden"):a.classList.add("hidden")}function d(C){const E=document.createElement("div");return E.className=
"thumb-item bg-gray-800 flex items-center justify-center text-gray-500 text-[9px] shadow-sm font-bol\
d",E.innerText=C,E}l(d,"createFileThumb");const u=collectImageUrlsForSend(),f=uploadProgressState.total,
g=uploadProgressState.completed,b=uploadProgressState.active;f===0&&(e.classList.add("hidden"),n&&n.
classList.add("hidden"),r&&r.classList.add("hidden"),a&&a.classList.add("hidden"));const w=get("send\
-btn"),x=get("mic-btn"),k=get("mask-btn"),S=isStopMode;if(b>0?(w&&(w.disabled=!0),x&&(x.disabled=!0),
k&&(k.disabled=!0)):S||(w&&(w.disabled=!1),x&&(x.disabled=!1),k&&(k.disabled=!1)),b>0){const C=`Prep\
aring... (${g}/${f})`;e.classList.remove("hidden"),t.innerText=C,o&&(o.innerText=`(${g}/${f})`);let E=g*
100,N=0;for(let I in uploadProgressState.perFilePct)E+=uploadProgressState.perFilePct[I],N++;const D=f>
0?E/(f*100)*100:0,G=`${Math.min(100,D)}%`;n&&i&&(n.classList.remove("hidden"),i.style.width=G),r&&c&&
(r.classList.remove("hidden"),c.style.width=G)}else o&&(o.innerText=""),r&&r.classList.add("hidden"),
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
u=>{const f=normalizeMarkerHexColor(u.getAttribute("data-marker-color"));u.classList.toggle("active",
f===e)})}l(syncMarkerColorControls,"syncMarkerColorControls");function setMarkerColor(e){markerState.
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
classList.toggle("active",e==="draw");const f=get("marker-brush-control");f&&f.classList.toggle("hid\
den",markerState.maskMode&&e==="auto");const g=get("marker-auto-tolerance-control");g&&g.classList.toggle(
"hidden",!markerState.maskMode||e!=="auto");const b=get("marker-modal-title"),w=get("marker-modal-de\
scription"),x=get("marker-save");b&&(b.textContent=markerState.maskMode?"\u30DE\u30B9\u30AF\u4F5C\u6210":
"\u753B\u50CF\u7DE8\u96C6"),w&&(w.textContent=markerState.maskMode?"\u767D\u304F\u5857\u3063\u305F\u9818\u57DF\u304C\u524A\u9664\u5BFE\u8C61\u3067\u3059\u3002\u30D6\u30E9\u30B7\u307E\u305F\u306F\u81EA\u52D5\u5857\u308A\u3092\u4F7F\u3048\u307E\u3059\u3002\u30DE\
\u30B9\u30AF\u306F\u5BFE\u8C61\u753B\u50CF\u3068\u540C\u3058\u30B5\u30A4\u30BA\u3067\u4F5C\u6210\u3055\u308C\u307E\u3059\u3002":
"\u30DE\u30FC\u30AB\u30FC\u30FB\u30E2\u30B6\u30A4\u30AF\u30FB\u30C8\u30EA\u30DF\u30F3\u30B0\u304C\u53EF\u80FD\u3067\u3059\u3002\u9001\u4FE1\u6642\u306B\u7DE8\u96C6\u6E08\u307F\u753B\u50CF\u306E\u78BA\u8A8D\u3092\u4FC3\u3057\u307E\u3059\u3002"),
x&&(x.textContent=markerState.maskMode?"\u30DE\u30B9\u30AF\u3092\u4F5C\u6210":"\u4FDD\u5B58\u3057\u3066\u53CD\u6620");
const k=get("marker-canvas");k&&(k.style.pointerEvents=e==="crop"?"none":"auto");const S=get("marker\
-crop-canvas");S&&(S.style.pointerEvents=e==="crop"?"auto":"none"),e==="crop"&&(!markerState.cropRect||
markerState.cropRect.w<=1||markerState.cropRect.h<=1)&&resetCropRectToFull(),renderCropOverlay()}l(setMarkerMode,
"setMarkerMode");function clearCropRect(){resetCropRectToFull(),renderCropOverlay()}l(clearCropRect,
"clearCropRect");function resetCropRectToFull(){const e=get("marker-crop-canvas");if(!e)return;const t=Math.
max(1,e.width||0),n=Math.max(1,e.height||0);t<=1||n<=1||(markerState.cropRect={x:0,y:0,w:t,h:n})}l(resetCropRectToFull,
"resetCropRectToFull");function clampMarkerViewOffset(){if(markerView.scale=Math.min(markerView.maxScale,
Math.max(markerView.minScale,Number(markerView.scale)||1)),markerView.scale<=markerView.minScale+1e-4){
markerView.offsetX=0,markerView.offsetY=0;return}const e=get("marker-stage"),t=get("marker-viewport");
if(!e||!t)return;const n=Math.max(1,e.clientWidth||0),i=Math.max(1,e.clientHeight||0),a=Math.max(1,t.
offsetWidth||t.clientWidth||0),o=Math.max(1,t.offsetHeight||t.clientHeight||0);if(n<=1||i<=1||a<=1||
o<=1)return;const r=(n-a)/2,c=(i-o)/2,d=a*markerView.scale,u=o*markerView.scale,f=Math.min(n*.45,Math.
max(24,n*.12)),g=Math.min(i*.45,Math.max(24,i*.12)),b=f-r-d,w=n-f-r,x=g-c-u,k=i-g-c,S=l((C,E,N)=>Number.
isFinite(C)?E>N?(E+N)/2:Math.min(N,Math.max(E,C)):0,"clampOffset");markerView.offsetX=S(markerView.offsetX,
b,w),markerView.offsetY=S(markerView.offsetY,x,k)}l(clampMarkerViewOffset,"clampMarkerViewOffset");function applyMarkerTransform(){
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
height);const n=l((r,c,d=null,u=!1)=>{if(!r)return;const f=Math.max(0,r.x),g=Math.max(0,r.y),b=Math.
max(1,r.w),w=Math.max(1,r.h);d&&(t.fillStyle=d,t.fillRect(f,g,b,w)),t.save(),u&&t.setLineDash([6,4]),
t.strokeStyle=c,t.lineWidth=2,t.strokeRect(f+.5,g+.5,Math.max(1,b-1),Math.max(1,w-1)),t.restore()},"\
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
o),u=normalizeAttachmentDisplayName(r)||getAttachmentNameForPath(c),f=t.get(c);if(f===void 0){const w=e.
length;t.set(c,w),e.push({path:c,source:d,name:u});return}const g=e[f];if(!g)return;const b=normalizeAttachmentSource(
g.source);(b==="unknown"&&d!=="unknown"||b==="library"&&d==="upload")&&(g.source=d),!normalizeAttachmentDisplayName(
g.name)&&u&&(g.name=u)},"pushItem"),i=get("upload-list");return i&&i.querySelectorAll("[data-filenam\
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
max(1,Math.floor(o.clientWidth)),f=Math.max(1,Math.floor(o.clientHeight));r.width=u,r.height=f,r.style.
width=`${u}px`,r.style.height=`${f}px`,r.style.left="0px",r.style.top="0px",c&&(c.width=u,c.height=f,
c.style.width=`${u}px`,c.style.height=`${f}px`,c.style.left="0px",c.style.top="0px"),markerState.naturalWidth=
o.naturalWidth||u,markerState.naturalHeight=o.naturalHeight||f;const g=r.getContext("2d");g&&g.clearRect(
0,0,r.width,r.height),prepareMarkerBaseCanvas(o,u,f),saveMarkerHistory(),markerState.mode==="crop"&&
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
e;const f=get("camera-capture-btn");return f&&(f.disabled=!1),n&&(n.disabled=!1),setCameraCaptureStatus(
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
const r=await new Promise((d,u)=>{t.toBlob(f=>{f?d(f):u(new Error("\u753B\u50CF\u306E\u751F\u6210\u306B\u5931\u6557\u3057\u307E\u3057\u305F"))},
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
l(closeUploadModal,"closeUploadModal");function syncUploadRowsFromCurrent(){const e=get("upload-list");
if(!e)return;const t=new Set;e.querySelectorAll("[data-filename]").forEach(n=>{const i=n.getAttribute(
"data-filename");i&&t.add(i)}),currentImageUrls.forEach(n=>{t.has(n)||addStoredUploadRow(n,{source:getAttachmentSourceForPath(
n),displayName:getAttachmentNameForPath(n)})}),e.children.length===0&&(e.innerHTML='<div class="text\
-xs text-gray-500">\u307E\u3060\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u304C\u3042\u308A\u307E\u305B\u3093\u3002</div>')}
l(syncUploadRowsFromCurrent,"syncUploadRowsFromCurrent");function decrementUploadTotal(e){uploadProgressState.
total>0&&uploadProgressState.total--,uploadProgressState.perFilePct.hasOwnProperty(e)&&(delete uploadProgressState.
perFilePct[e],uploadProgressState.active>0&&uploadProgressState.active--),uploadProgressState.active<=
0&&(uploadProgressState.total=0,uploadProgressState.completed=0,uploadProgressState.active=0,uploadProgressState.
perFilePct={}),updateFilePreview()}l(decrementUploadTotal,"decrementUploadTotal");function addStoredUploadRow(e,t={}){
if(!e||(e=normalizeAttachmentPath(e),!e))return null;const n=normalizeAttachmentSource(t.source),i=get(
"upload-list");if(!i)return null;i.children.length===1&&i.children[0].classList.contains("text-gray-\
500")&&(i.innerHTML="");const a=e.split("/").pop()||e,o=normalizeAttachmentDisplayName(t.displayName)||
getAttachmentNameForPath(e)||a,r=(a.split(".").pop()||"").toLowerCase(),c=["png","jpg","jpeg","webp",
"gif"].includes(r),d=buildFileUrl(e),u=c?buildAttachmentPreviewUrl(e):d,f=`lib_${Date.now()}_${Math.
random().toString(36).slice(2,8)}`,g=document.createElement("div");g.className="upload-row ui-enter \
bg-gray-900/60 rounded p-2",g.dataset.uploadId=f,g.setAttribute("data-filename",e),g.dataset.fileSource=
n,g.dataset.displayName=o,g.dataset.defaultDisplayName=o,g.dataset.sendNameCustomized="";const b=escapeHtml(
o),w=c&&!browserFastModeEnabled?'<button class="upload-marker text-[10px] border rounded px-2 py-1">\
\u753B\u50CF\u7DE8\u96C6</button>':"",x=c&&isDenoisableStaticImageUrl(d,o)?'<button class="upload-de\
noise text-[10px] border rounded px-2 py-1" title="\u7AEF\u672B\u5185\u3067\u30CE\u30A4\u30BA\u9664\u53BB">\u30CE\u30A4\u30BA\u9664\u53BB</button>':
"",k=c?`<img src="${u}" loading="lazy" decoding="async" class="upload-preview w-12 h-12 object-cover\
 rounded border border-gray-700 cursor-pointer" alt="${b}">`:'<div class="upload-preview w-12 h-12 b\
g-gray-800 rounded border border-gray-700 flex items-center justify-center text-gray-400 text-sm cur\
sor-pointer">FILE</div>';g.innerHTML=`
                <div class="flex items-center gap-3">
                    ${k}
                    <div class="flex-1 min-w-0">
                        <div class="truncate text-xs text-gray-200">${b}</div>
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
            `;const S=g.querySelector(".upload-preview");S&&(S.onclick=()=>openFileViewer(d,getRowAttachmentName(
g)||o));const C=g.querySelector(".upload-send-name");C&&(C.onclick=()=>promptRowAttachmentName(g));const E=g.
querySelector(".upload-remove");E&&(E.onclick=()=>{uploadCancelTokens.add(f),browserFastLocalFiles.delete(
f),waifu2xLocalFiles.delete(f),decrementUploadTotal(f);const G=g.getAttribute("data-filename");G&&(currentImageUrls=
currentImageUrls.filter(I=>I!==G)),setRowMarkerState(g,!1),g.remove(),updateFilePreview(),i.children.
length===0&&(i.innerHTML='<div class="text-xs text-gray-500">\u307E\u3060\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u304C\u3042\u308A\u307E\u305B\u3093\u3002</div>')});
const N=g.querySelector(".upload-marker");N&&(N.onclick=()=>openMarkerModalForRow(g));const D=g.querySelector(
".upload-denoise");return D&&(D.onclick=()=>openAnimeDenoiseForRow(g)),setAttachmentSourceForPath(e,
n),setAttachmentNameForPath(e,o),i.prepend(g),{row:g,bar:g.querySelector(".upload-progress > div"),status:g.
querySelector(".upload-status"),uploadId:f}}l(addStoredUploadRow,"addStoredUploadRow");function addUploadRow(e){
const t=get("upload-list");if(!t)return null;t.children.length===1&&t.children[0].classList.contains(
"text-gray-500")&&(t.innerHTML="");const n=`up_${Date.now()}_${Math.random().toString(36).slice(2,8)}`,
i=document.createElement("div");i.className="upload-row ui-enter bg-gray-900/60 rounded p-2",i.dataset.
uploadId=n,i.dataset.fileSource="upload";const a=normalizeAttachmentDisplayName(e.name||"file")||"fi\
le";i.dataset.displayName=a,i.dataset.defaultDisplayName=a,i.dataset.sendNameCustomized="";const o=escapeHtml(
a),r=e&&e.type&&e.type.startsWith("image/");let c='<div class="upload-preview w-12 h-12 bg-gray-800 \
rounded border border-gray-700 flex items-center justify-center text-gray-400 text-sm">FILE</div>';const d=r&&
!browserFastModeEnabled?'<button class="upload-marker text-[10px] border rounded px-2 py-1">\u753B\u50CF\u7DE8\u96C6</bu\
tton>':"",u=r&&isDenoisableStaticImageUrl("",a)?'<button class="upload-denoise text-[10px] border ro\
unded px-2 py-1" title="\u7AEF\u672B\u5185\u3067\u30CE\u30A4\u30BA\u9664\u53BB">\u30CE\u30A4\u30BA\u9664\u53BB</button>':
"";let f="";r?(f=URL.createObjectURL(e),c=`<img src="${f}" class="upload-preview w-12 h-12 object-co\
ver rounded border border-gray-700 cursor-pointer" alt="${o}">`):(f=URL.createObjectURL(e),c='<div c\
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
            `,f&&i.setAttribute("data-local-url",f);const g=i.querySelector(".upload-preview");g&&(g.
onclick=()=>{const S=i.getAttribute("data-filename"),C=S?buildFileUrl(S):i.getAttribute("data-local-\
url"),E=normalizeAttachmentDisplayName(i.dataset.displayName)||e.name||S||"";openFileViewer(C,E)});const b=i.
querySelector(".upload-remove");b&&(b.onclick=()=>{uploadCancelTokens.add(n),browserFastLocalFiles.delete(
n),waifu2xLocalFiles.delete(n),decrementUploadTotal(n);const S=i.getAttribute("data-local-url");S&&URL.
revokeObjectURL(S);const C=i.getAttribute("data-filename");C&&(currentImageUrls=currentImageUrls.filter(
E=>E!==C)),setRowMarkerState(i,!1),i.remove(),updateFilePreview(),t.children.length===0&&(t.innerHTML=
'<div class="text-xs text-gray-500">\u307E\u3060\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u304C\u3042\u308A\u307E\u305B\u3093\u3002</div>')});
const w=i.querySelector(".upload-marker");w&&(w.onclick=()=>openMarkerModalForRow(i));const x=i.querySelector(
".upload-denoise");x&&(x.onclick=()=>openAnimeDenoiseForRow(i));const k=i.querySelector(".upload-sen\
d-name");return k&&(k.onclick=()=>promptRowAttachmentName(i)),t.prepend(i),{uploadId:n,row:i,status:i.
querySelector(".upload-status"),bar:i.querySelector(".upload-progress > div")}}l(addUploadRow,"addUp\
loadRow");const CHUNK_THRESHOLD_BYTES=20*1024*1024;async function uploadFileChunked(e,t){if(isUploadCancelled(
t)||!e)return!1;let n=!1;window.ConnectionMonitor&&(window.ConnectionMonitor.operationStarted(),n=!0);
try{const i=await apiFetch("/upload/init",{method:"POST",headers:{"Content-Type":"application/json",
"X-CSRF-Token":csrfToken},body:JSON.stringify({filename:e.name,size:e.size})}),a=await i.json();if(!i.
ok){const g=a&&a.error?a.error:"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u306B\u5931\u6557\u3057\u307E\u3057\u305F";
return t&&t.status&&(t.status.textContent="\u5931\u6557"),showToast(g,"error",!0),!1}const o=a.upload_id,
r=a.chunk_size||10*1024*1024,c=Math.ceil(e.size/r);for(let g=0;g<c;g++){const b=g*r,w=Math.min(e.size,
b+r),x=e.slice(b,w);if(!await new Promise(S=>{const C=new XMLHttpRequest;C.open("POST","/upload/chun\
k",!0),C.setRequestHeader("X-CSRF-Token",csrfToken),C.upload.onprogress=N=>{if(N.lengthComputable&&t&&
t.bar){const D=b+N.loaded,G=Math.min(100,Math.floor(D/e.size*100));t.bar.style.width=`${G}%`,t.status&&
(t.status.textContent=`${G}%`),t.uploadId&&updateGlobalUploadProgress(t.uploadId,G)}window.ConnectionMonitor&&
window.ConnectionMonitor.reportActivity()},C.onload=()=>{C.status>=200&&C.status<300?S(!0):S(!1)},C.
onerror=()=>S(!1);const E=new FormData;E.append("upload_id",o),E.append("index",String(g)),E.append(
"total",String(c)),E.append("chunk",x,e.name),C.send(E)}))return t&&t.status&&(t.status.textContent=
"\u5931\u6557"),showToast("\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0),!1}t&&t.status&&(t.status.textContent="\u51E6\u7406\u4E2D...");const d=await apiFetch("/\
upload/complete",{method:"POST",headers:{"Content-Type":"application/json","X-CSRF-Token":csrfToken},
body:JSON.stringify({upload_id:o})}),u=await d.json();if(d.ok&&u&&u.filename){if(isUploadCancelled(t))
return t.row&&t.row.parentNode&&t.row.remove(),!1;if(t&&t.row){const w=t.row.getAttribute("data-loca\
l-url");w&&URL.revokeObjectURL(w),t.row.removeAttribute("data-local-url");const x=t.row.querySelector(
"img.upload-preview");if(x){const k=u.filename.replace(/^\d+\//,"");x.src=buildAttachmentPreviewUrl(
k)}}const g=normalizeAttachmentPath(u.filename);if(g&&currentImageUrls.push(g),t&&t.row&&(t.row.setAttribute(
"data-filename",g||u.filename),setRowAttachmentSource(t.row,"upload"),g)){const w=isRowAttachmentNameCustomized(
t.row),x=defaultAttachmentDisplayName(g),k=w&&normalizeAttachmentDisplayName(t.row.dataset.displayName)||
x;t.row.dataset.defaultDisplayName=x,setRowAttachmentName(t.row,k)}return g&&setAttachmentSourceForPath(
g,"upload"),t&&t.status&&(t.status.textContent="\u5B8C\u4E86"),updateFilePreview(),(Array.isArray(u.
filenames)&&u.filenames.length?u.filenames:[u.filename]).forEach(w=>addLibraryFileFromPath(w)),!0}const f=u&&
u.error?u.error:"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u306B\u5931\u6557\u3057\u307E\u3057\u305F";return t&&
t.status&&(t.status.textContent="\u5931\u6557"),showToast(f,"error",!0),!1}catch{return t&&t.status&&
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
t.row.remove(),o(),i(!1);return}if(t&&t.row){const g=t.row.getAttribute("data-local-url");g&&URL.revokeObjectURL(
g),t.row.removeAttribute("data-local-url");const b=t.row.querySelector("img.upload-preview");if(b){const w=d.
filename.replace(/^\d+\//,"");b.src=buildAttachmentPreviewUrl(w)}}const u=normalizeAttachmentPath(d.
filename);if(u&&currentImageUrls.push(u),t&&t.row&&(t.row.setAttribute("data-filename",u||d.filename),
setRowAttachmentSource(t.row,"upload"),u)){const g=isRowAttachmentNameCustomized(t.row),b=defaultAttachmentDisplayName(
u),w=g&&normalizeAttachmentDisplayName(t.row.dataset.displayName)||b;t.row.dataset.defaultDisplayName=
b,setRowAttachmentName(t.row,w)}u&&setAttachmentSourceForPath(u,"upload"),t&&t.status&&(t.status.textContent=
"\u5B8C\u4E86"),updateFilePreview(),(Array.isArray(d.filenames)&&d.filenames.length?d.filenames:[d.filename]).
forEach(g=>addLibraryFileFromPath(g)),o(),i(!0)}else{const u=[502,503,504].includes(r.status)||r.status>=
520&&r.status<=527;if(n.cameraCapture&&u&&!d.error&&!isUploadCancelled(t)){t&&t.status&&(t.status.textContent=
"\u5206\u5272\u3057\u3066\u518D\u9001\u4E2D..."),o(),uploadFileChunked(e,t).then(i);return}const f=d&&
d.error?d.error:"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u306B\u5931\u6557\u3057\u307E\u3057\u305F";t&&
t.status&&(t.status.textContent="\u5931\u6557"),showToast(f,"error",!0),o(),i(!1)}},r.onerror=()=>{t&&
t.status&&(t.status.textContent="\u5931\u6557"),showToast("\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u4E2D\u306B\u30A8\u30E9\u30FC\u304C\u767A\u751F\u3057\u307E\u3057\u305F",
"error",!0),o(),i(!1)};const c=new FormData;c.append("file",e),r.send(c)})}l(uploadFileWithProgress,
"uploadFileWithProgress");function isVideoFile(e){return e?e.type&&e.type.startsWith("video/")?!0:VIDEO_EXTS.
includes(getFileExt(e.name||"")):!1}l(isVideoFile,"isVideoFile");function isAudioFile(e){return e?e.
type&&e.type.startsWith("audio/")?!0:AUDIO_EXTS.includes(getFileExt(e.name||"")):!1}l(isAudioFile,"i\
sAudioFile");function encodeWav(e,t){let n=0;e.forEach(u=>{n+=u.length});const i=new Float32Array(n);
let a=0;e.forEach(u=>{i.set(u,a),a+=u.length});const o=new ArrayBuffer(44+i.length*2),r=new DataView(
o),c=l((u,f)=>{for(let g=0;g<f.length;g++)r.setUint8(u+g,f.charCodeAt(g))},"writeString");c(0,"RIFF"),
r.setUint32(4,36+i.length*2,!0),c(8,"WAVE"),c(12,"fmt "),r.setUint32(16,16,!0),r.setUint16(20,1,!0),
r.setUint16(22,1,!0),r.setUint32(24,t,!0),r.setUint32(28,t*2,!0),r.setUint16(32,2,!0),r.setUint16(34,
16,!0),c(36,"data"),r.setUint32(40,i.length*2,!0);let d=44;for(let u=0;u<i.length;u++){const f=Math.
max(-1,Math.min(1,i[u]));r.setInt16(d,f<0?f*32768:f*32767,!0),d+=2}return new Blob([r],{type:"audio/\
wav"})}l(encodeWav,"encodeWav");function updateUploadRowFile(e,t){if(!e||!e.row||!t)return;const n=e.
row.querySelector(".truncate"),i=isRowAttachmentNameCustomized(e.row),a=i?normalizeAttachmentDisplayName(
e.row.dataset.displayName)||"file":normalizeAttachmentDisplayName(t.name||"file")||"file";n&&(n.textContent=
a),e.row.dataset.displayName=a,i||(e.row.dataset.defaultDisplayName=a);const o=e.row.getAttribute("d\
ata-local-url");o&&URL.revokeObjectURL(o);const r=URL.createObjectURL(t);e.row.setAttribute("data-lo\
cal-url",r);const c=t.type&&t.type.startsWith("image/"),d=escapeHtml(a),u=c?`<img src="${r}" class="\
upload-preview w-12 h-12 object-cover rounded border border-gray-700 cursor-pointer" alt="${d}">`:'<\
div class="upload-preview w-12 h-12 bg-gray-800 rounded border border-gray-700 flex items-center jus\
tify-center text-gray-400 text-sm cursor-pointer">FILE</div>',f=e.row.querySelector(".upload-preview");
f&&(f.outerHTML=u);const g=e.row.querySelector(".upload-preview");g&&(g.onclick=()=>{const x=e.row.getAttribute(
"data-filename"),k=x?buildFileUrl(x):e.row.getAttribute("data-local-url");openFileViewer(k,getRowAttachmentName(
e.row)||a||x||"")});const b=e.row.querySelector(".upload-marker");b&&b.classList.toggle("hidden",!c);
const w=e.row.querySelector(".upload-denoise");w&&w.classList.toggle("hidden",!(c&&isDenoisableStaticImageUrl(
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
r=markerView.scale,c={x:0,y:0},d={x:0,y:0},u=[],f=16,g="",b=null,w=null,x=null,k=null,S=null,C=!1,E=null;
const N=l(Q=>{const se=e.getBoundingClientRect(),de=(Q.clientX-se.left)*(e.width/se.width),ye=(Q.clientY-
se.top)*(e.height/se.height);return{x:de,y:ye}},"getPoint"),D=l((Q,se)=>({x:(Q.x+se.x)/2,y:(Q.y+se.y)/
2}),"getMid"),G=l((Q,se)=>Math.hypot(Q.x-se.x,Q.y-se.y),"getDist");let I=!1;const j=l(()=>{w||(w=document.
createElement("canvas"),x=w.getContext("2d")),k||(k=document.createElement("canvas"),S=k.getContext(
"2d")),(w.width!==e.width||w.height!==e.height)&&(w.width=e.width,w.height=e.height),(k.width!==e.width||
k.height!==e.height)&&(k.width=e.width,k.height=e.height)},"ensureDrawBuffers"),T=l(()=>{if(!t||!w||
!k)return;const Q=markerState.maskMode?1:Math.max(MARKER_OPACITY_MIN_ALPHA,Math.min(1,Number(markerState.
opacity)||.6));t.clearRect(0,0,e.width,e.height),t.drawImage(w,0,0),t.save(),t.globalAlpha=Q,t.drawImage(
k,0,0),t.restore()},"renderDrawPreview"),P=l(()=>{S&&(S.strokeStyle=g,S.fillStyle=g,S.lineWidth=f,S.
lineCap="round",S.lineJoin="round")},"applyMarkerBrush"),R=l(Q=>{if(!Q)return!1;if(u.length===0)return u.
push(Q),!0;const se=u[u.length-1],de=Q.x-se.x,ye=Q.y-se.y,ee=Math.hypot(de,ye),ue=Math.max(.35,f*.04);
if(ee<ue)return!1;const re=Math.max(1,f*.25),$e=Math.max(1,Math.ceil(ee/re));for(let _e=1;_e<=$e;_e++){
const he=_e/$e;u.push({x:se.x+de*he,y:se.y+ye*he})}return!0},"appendStrokePoint"),H=l(()=>{if(S&&(S.
clearRect(0,0,k.width,k.height),u.length!==0)){if(P(),u.length===1){const Q=u[0];S.beginPath(),S.arc(
Q.x,Q.y,f/2,0,Math.PI*2),S.fill();return}if(S.beginPath(),S.moveTo(u[0].x,u[0].y),u.length===2)S.lineTo(
u[1].x,u[1].y);else{for(let de=1;de<u.length-2;de++){const ye=u[de],ee=u[de+1],ue=D(ye,ee);S.quadraticCurveTo(
ye.x,ye.y,ue.x,ue.y)}const Q=u[u.length-2],se=u[u.length-1];S.quadraticCurveTo(Q.x,Q.y,se.x,se.y)}S.
stroke()}},"renderStrokeLayer"),q=l((Q,se)=>{if(!Q||!se)return null;const de=Math.min(Q.x,se.x),ye=Math.
min(Q.y,se.y),ee=Math.abs(Q.x-se.x),ue=Math.abs(Q.y-se.y);return{x:de,y:ye,w:ee,h:ue}},"normalizeMos\
aicRect"),O=l(Q=>{const se=n?Number(n.value||16):16,de=Math.max(6,Math.floor(se)),ye=Math.floor(de/2);
return{x:Q.x-ye,y:Q.y-ye,w:de,h:de}},"buildMosaicRectFromPoint"),W=l(()=>{const Q=document.createElement(
"canvas");Q.width=e.width,Q.height=e.height;const se=Q.getContext("2d");if(!se)return null;markerState.
baseCanvas&&se.drawImage(markerState.baseCanvas,0,0),se.drawImage(e,0,0);try{return se.getImageData(
0,0,e.width,e.height)}catch{return null}},"getMosaicSourceImageData"),Y=l(Q=>{if(!t||!Q)return!1;const se=W();
if(!se)return!1;const de=n?Number(n.value||16):16,ye=Math.max(4,Math.floor(de/2)),ee=Math.max(0,Math.
floor(Q.x)),ue=Math.max(0,Math.floor(Q.y)),re=Math.min(e.width,Math.ceil(Q.x+Q.w)),$e=Math.min(e.height,
Math.ceil(Q.y+Q.h));if(re<=ee||$e<=ue)return!1;for(let _e=ue;_e<$e;_e+=ye)for(let he=ee;he<re;he+=ye){
const De=Math.min(ye,re-he),Oe=Math.min(ye,$e-_e),He=Math.min(e.width-1,Math.max(0,he+Math.floor(De/
2))),me=(Math.min(e.height-1,Math.max(0,_e+Math.floor(Oe/2)))*e.width+He)*4,ve=se.data[me],Ie=se.data[me+
1],Ue=se.data[me+2];t.fillStyle=`rgb(${ve},${Ie},${Ue})`,t.fillRect(he,_e,De,Oe)}return!0},"applyMos\
aicRect"),U=l(Q=>{if(!t)return;if(i.set(Q.pointerId,{x:Q.clientX,y:Q.clientY}),i.size>=2){const de=Array.
from(i.values()),ye=de[0],ee=de[1];a=!0,I=!1,u=[],C=!1,E=null,b=null,markerState.mosaicPreviewRect=null,
o=G(ye,ee)||1,r=markerView.scale,c={x:markerView.offsetX,y:markerView.offsetY},d=D(ye,ee),renderCropOverlay(),
e.setPointerCapture&&e.setPointerCapture(Q.pointerId),Q.preventDefault();return}if(a||markerState.mode===
"crop")return;I=!0;const se=N(Q);if(markerState.mode==="auto"&&markerState.maskMode)b=se;else if(markerState.
mode==="mosaic")C=!0,E=se,markerState.mosaicPreviewRect=O(se),renderCropOverlay();else{if(j(),!x||!S)
return;x.clearRect(0,0,w.width,w.height),x.drawImage(e,0,0),S.clearRect(0,0,k.width,k.height),f=n?Number(
n.value||16):16,g=markerState.maskMode?"#ffffff":normalizeMarkerHexColor(markerState.colorHex),u=[],
R(se),H(),markerState.hasStroke=!0,T()}e.setPointerCapture&&e.setPointerCapture(Q.pointerId),Q.preventDefault()},
"start"),J=l(Q=>{if(i.has(Q.pointerId)&&i.set(Q.pointerId,{x:Q.clientX,y:Q.clientY}),a&&i.size>=2){const de=Array.
from(i.values()),ye=de[0],ee=de[1],ue=D(ye,ee),re=G(ye,ee)||1,$e=r*(re/o);markerView.scale=Math.min(
markerView.maxScale,Math.max(markerView.minScale,$e)),markerView.offsetX=c.x+(ue.x-d.x),markerView.offsetY=
c.y+(ue.y-d.y),applyMarkerTransform(),Q.preventDefault();return}if(!I||!t)return;if(markerState.mode===
"auto"&&markerState.maskMode){Q.preventDefault();return}const se=N(Q);if(markerState.mode==="mosaic"){
if(!C||!E)return;markerState.mosaicPreviewRect=q(E,se)||O(se),renderCropOverlay()}else R(se)&&(H(),T());
Q.preventDefault()},"move"),oe=l(Q=>{const se=I;if(i.delete(Q.pointerId),i.size<2&&(a=!1),i.size===0){
I=!1;const de=se&&Q.type!=="pointercancel"&&markerState.mode==="auto"&&markerState.maskMode&&b?fillMaskSimilarRegion(
b):!1;if(b=null,se&&t&&markerState.mode==="draw"&&u.length>0&&(H(),T()),se&&markerState.mode==="mosa\
ic"&&E){const ye=N(Q);let ee=q(E,ye);(!ee||ee.w<2||ee.h<2)&&(ee=O(E)),Y(ee)&&(markerState.hasStroke=
!0,markerState.mosaicRects.push(ee))}u=[],C=!1,E=null,markerState.mosaicPreviewRect=null,renderCropOverlay(),
se&&(markerState.mode!=="auto"||de)&&saveMarkerHistory()}e.releasePointerCapture&&e.releasePointerCapture(
Q.pointerId),Q.preventDefault()},"end");e.addEventListener("pointerdown",U),e.addEventListener("poin\
termove",J),e.addEventListener("pointerup",oe),e.addEventListener("pointercancel",oe)}l(initMarkerCanvas,
"initMarkerCanvas");function fillMaskSimilarRegion(e){var I;const t=get("marker-canvas"),n=markerState.
baseImageData;if(!t||!n)return showToast("\u753B\u50CF\u306E\u8272\u3092\u8AAD\u307F\u53D6\u308C\u307E\u305B\u3093\u3067\u3057\u305F",
"error",!0),!1;const i=n.width,a=n.height,o=Math.floor(e.x),r=Math.floor(e.y);if(o<0||r<0||o>=i||r>=
a)return!1;const c=n.data,d=r*i+o,u=d*4;if(c[u+3]<16)return!1;const f=c[u],g=c[u+1],b=c[u+2],w=Number(
((I=get("marker-auto-tolerance"))==null?void 0:I.value)||32),x=new Uint8Array(i*a),k=[d],S=[],C=25e4,
E=l(j=>{const T=j*4;return c[T+3]>=16&&Math.max(Math.abs(c[T]-f),Math.abs(c[T+1]-g),Math.abs(c[T+2]-
b))<=w},"matches");for(x[d]=1;k.length;){const j=k.pop();if(x[j]===2||!E(j))continue;const T=Math.floor(
j/i);let P=j%i,R=P;for(;P>0&&x[T*i+P-1]!==2&&E(T*i+P-1);)P--;for(;R+1<i&&x[T*i+R+1]!==2&&E(T*i+R+1);)
R++;for(let H=P;H<=R;H++)x[T*i+H]=2;if(S.push(T,P,R+1),S.length/3>C)return showToast("\u7BC4\u56F2\u304C\u8907\u96D1\u3067\u3059\u3002\u8A31\u5BB9\u5DEE\u3092\u4E0B\u3052\
\u3066\u304F\u3060\u3055\u3044","error",!0),!1;for(const H of[T-1,T+1]){if(H<0||H>=a)continue;let q=P;
for(;q<=R;){const O=H*i+q;if(x[O]===0&&E(O))for(x[O]=1,k.push(O);q+1<=R&&x[H*i+q+1]===0&&E(H*i+q+1);)
q++,x[H*i+q]=1;q++}}}if(!S.length)return!1;const N=t.getContext("2d");if(!N)return!1;const D=N.getImageData(
0,0,i,a),G=D.data;for(let j=0;j<S.length;j+=3){const T=S[j]*i+S[j+1],P=S[j]*i+S[j+2];for(let R=T;R<P;R++){
const H=R*4;G[H]=G[H+1]=G[H+2]=G[H+3]=255}}return N.putImageData(D,0,0),markerState.hasStroke=!0,!0}
l(fillMaskSimilarRegion,"fillMaskSimilarRegion");function initCropCanvas(){const e=get("marker-crop-\
canvas");if(!e)return;const t=e.getContext("2d"),n=new Map;let i=!1,a=null,o=null,r=null,c=!1,d=0,u=markerView.
scale,f={x:0,y:0},g={x:0,y:0};const b=8,w=14,x=l((j,T,P)=>Math.min(P,Math.max(T,j)),"clamp"),k=l(j=>{
const T=e.getBoundingClientRect(),P=(j.clientX-T.left)*(e.width/T.width),R=(j.clientY-T.top)*(e.height/
T.height);return{x:P,y:R}},"getPoint"),S=l((j,T)=>({x:(j.x+T.x)/2,y:(j.y+T.y)/2}),"getMid"),C=l((j,T)=>Math.
hypot(j.x-T.x,j.y-T.y),"getDist"),E=l(()=>(markerState.cropRect||resetCropRectToFull(),markerState.cropRect),
"ensureCropRect"),N=l((j,T)=>{if(!T)return"move";const P=T.x,R=T.y,H=T.x+T.w,q=T.y+T.h,O=Math.abs(j.
x-P)<=w,W=Math.abs(j.x-H)<=w,Y=Math.abs(j.y-R)<=w,U=Math.abs(j.y-q)<=w;if(O&&Y)return"nw";if(W&&Y)return"\
ne";if(O&&U)return"sw";if(W&&U)return"se";if(Y)return"n";if(U)return"s";if(O)return"w";if(W)return"e";
if(j.x>P+w&&j.x<H-w&&j.y>R+w&&j.y<q-w)return"move";const oe=j.x<P?"left":j.x>H?"right":null,Q=j.y<R?
"top":j.y>q?"bottom":null;if(oe&&Q){if(oe==="left"&&Q==="top")return"nw";if(oe==="right"&&Q==="top")
return"ne";if(oe==="left"&&Q==="bottom")return"sw";if(oe==="right"&&Q==="bottom")return"se"}return oe?
oe==="left"?"w":"e":Q?Q==="top"?"n":"s":"move"},"hitTest"),D=l(j=>{if(markerState.mode!=="crop")return;
if(n.set(j.pointerId,{x:j.clientX,y:j.clientY}),n.size>=2){const R=Array.from(n.values()),H=R[0],q=R[1];
c=!0,i=!1,d=C(H,q)||1,u=markerView.scale,f={x:markerView.offsetX,y:markerView.offsetY},g=S(H,q),e.setPointerCapture&&
e.setPointerCapture(j.pointerId),j.preventDefault();return}if(c)return;i=!0;const T=k(j),P=E();o=N(T,
P),a=T,r=P?{x:P.x,y:P.y,w:P.w,h:P.h}:null,renderCropOverlay(),e.setPointerCapture&&e.setPointerCapture(
j.pointerId),j.preventDefault()},"start"),G=l(j=>{if(markerState.mode!=="crop")return;if(n.has(j.pointerId)&&
n.set(j.pointerId,{x:j.clientX,y:j.clientY}),c&&n.size>=2){const oe=Array.from(n.values()),Q=oe[0],se=oe[1],
de=S(Q,se),ye=C(Q,se)||1,ee=u*(ye/d);markerView.scale=Math.min(markerView.maxScale,Math.max(markerView.
minScale,ee)),markerView.offsetX=f.x+(de.x-g.x),markerView.offsetY=f.y+(de.y-g.y),applyMarkerTransform(),
renderCropOverlay(),j.preventDefault();return}if(!i||!a||!r)return;const T=k(j),P=e.width,R=e.height,
H={x:r.x,y:r.y,w:r.w,h:r.h},q=r.x+r.w,O=r.y+r.h,W=l(()=>{const oe=x(T.x,0,q-b);H.x=oe,H.w=q-oe},"app\
lyW"),Y=l(()=>{H.w=x(T.x-r.x,b,P-r.x)},"applyE"),U=l(()=>{const oe=x(T.y,0,O-b);H.y=oe,H.h=O-oe},"ap\
plyN"),J=l(()=>{H.h=x(T.y-r.y,b,R-r.y)},"applyS");switch(o){case"move":{const oe=T.x-a.x,Q=T.y-a.y;H.
x=x(r.x+oe,0,P-r.w),H.y=x(r.y+Q,0,R-r.h);break}case"w":W();break;case"e":Y();break;case"n":U();break;case"\
s":J();break;case"nw":U(),W();break;case"ne":U(),Y();break;case"sw":J(),W();break;case"se":J(),Y();break;default:
break}H.x=x(H.x,0,P-H.w),H.y=x(H.y,0,R-H.h),markerState.cropRect=H,renderCropOverlay(),j.preventDefault()},
"move"),I=l(j=>{n.delete(j.pointerId),n.size<2&&(c=!1),n.size===0&&(renderCropOverlay(),i=!1,a=null,
o=null,r=null),e.releasePointerCapture&&e.releasePointerCapture(j.pointerId),j.preventDefault()},"en\
d");e.addEventListener("pointerdown",D),e.addEventListener("pointermove",G),e.addEventListener("poin\
terup",I),e.addEventListener("pointercancel",I),e.addEventListener("pointerleave",I)}l(initCropCanvas,
"initCropCanvas");async function saveMarkerToRow(){const e=markerState.row,t=get("marker-image"),n=get(
"marker-canvas");if(!e||!t||!n)return;const i=get("marker-attach-original");i&&(e.dataset.attachOriginal=
i.checked?"1":"");let a=document.createElement("canvas");const o=markerState.naturalWidth||t.naturalWidth||
n.width,r=markerState.naturalHeight||t.naturalHeight||n.height;if(markerState.maskMode){if(!markerState.
hasStroke){showToast("\u524A\u9664\u3059\u308B\u7BC4\u56F2\u3092\u767D\u304F\u5857\u3063\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}const S=document.createElement("canvas");S.width=o,S.height=r;const C=S.getContext(
"2d");if(!C)return;C.fillStyle="#000000",C.fillRect(0,0,o,r),C.drawImage(n,0,0,o,r);const E=await new Promise(
G=>S.toBlob(G,"image/png"));if(!E){showToast("\u30DE\u30B9\u30AF\u753B\u50CF\u306E\u751F\u6210\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0);return}const N=(markerState.filename||"image").replace(/\.[^/.]+$/,"");await uploadMaskFile(
new File([E],`${N}_mask.png`,{type:"image/png"}))&&(window.closeMarkerModal(),markerState.row=null,markerState.
maskMode=!1);return}a.width=o,a.height=r;const c=a.getContext("2d");if(!c)return;if(c.drawImage(t,0,
0,o,r),c.drawImage(n,0,0,o,r),markerState.cropRect){const S=o/n.width,C=r/n.height,E=Math.max(0,Math.
floor(markerState.cropRect.x*S)),N=Math.max(0,Math.floor(markerState.cropRect.y*C)),D=Math.min(o,Math.
max(1,Math.floor(markerState.cropRect.w*S))),G=Math.min(r,Math.max(1,Math.floor(markerState.cropRect.
h*C))),I=document.createElement("canvas");I.width=D,I.height=G;const j=I.getContext("2d");j&&(j.drawImage(
a,E,N,D,G,0,0,D,G),a=I)}const d=await new Promise(S=>a.toBlob(S,"image/png",.92));if(!d){showToast("\
\u7DE8\u96C6\u753B\u50CF\u306E\u751F\u6210\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",!0);return}
const f=(markerState.filename||"marked.png").replace(/\.[^/.]+$/,""),g=new File([d],`${f}_marked.png`,
{type:"image/png"}),b={row:e,uploadId:e.dataset.uploadId,status:e.querySelector(".upload-status"),bar:e.
querySelector(".upload-progress > div")};b.status&&(b.status.textContent="\u7DE8\u96C6\u53CD\u6620\u4E2D..."),
updateUploadRowFile(b,g);const w=e.getAttribute("data-filename"),x=getRowAttachmentSource(e);w&&!e.dataset.
originalFilename&&(e.dataset.originalFilename=w,e.dataset.originalSource=x,setAttachmentSourceForPath(
w,x)),await uploadFileWithProgress(g,b)?(w&&(currentImageUrls=currentImageUrls.filter(S=>S!==w)),setRowAttachmentSource(
e,"upload"),setRowMarkerState(e,!0)):showToast("\u7DE8\u96C6\u753B\u50CF\u306E\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0),updateFilePreview(),window.closeMarkerModal(),markerState.row=null,markerState.maskMode=
!1}l(saveMarkerToRow,"saveMarkerToRow");async function extractAudioFromVideo(e,t){return!isVideoFile(
e)||!HTMLMediaElement.prototype.captureStream?null:(t&&t.status&&(t.status.textContent="\u97F3\u58F0\u62BD\u51FA\u4E2D..."),
new Promise(n=>{const i=document.createElement("video");i.preload="auto",i.muted=!0,i.playsInline=!0,
i.src=URL.createObjectURL(e);let a=null,o=null,r=null,c=null,d=[],u=null;const f=l(()=>{u&&clearTimeout(
u);try{URL.revokeObjectURL(i.src)}catch{}try{i.remove()}catch{}if(a&&a.getTracks().forEach(b=>b.stop()),
r)try{r.disconnect()}catch{}if(c)try{c.disconnect()}catch{}if(o)try{o.close()}catch{}},"cleanup"),g=l(
()=>{f(),n(null)},"fail");i.onloadedmetadata=async()=>{try{a=i.captureStream();const b=a.getAudioTracks();
if(!b||!b.length)return g();o=new(window.AudioContext||window.webkitAudioContext)({sampleRate:16e3}),
c=o.createMediaStreamSource(new MediaStream(b)),r=o.createScriptProcessor(4096,1,1),r.onaudioprocess=
x=>{const k=x.inputBuffer.getChannelData(0);d.push(new Float32Array(k))},c.connect(r),r.connect(o.destination);
const w=isFinite(i.duration)?Math.max(1,Math.ceil(i.duration*1e3)):0;w>0&&(u=setTimeout(()=>{const x=(e.
name||"video").replace(/\.[^/.]+$/,""),k=encodeWav(d,o.sampleRate),S=new File([k],`${x}.audio.wav`,{
type:"audio/wav"});f(),n(S)},w+250)),await i.play(),i.onended=()=>{const x=(e.name||"video").replace(
/\.[^/.]+$/,""),k=encodeWav(d,o.sampleRate),S=new File([k],`${x}.audio.wav`,{type:"audio/wav"});f(),
n(S)}}catch{g()}},i.onerror=()=>g()}))}l(extractAudioFromVideo,"extractAudioFromVideo");async function handleFiles(e,t={}){
if(!e||!e.length)return;const n=Array.from(e).filter(Boolean);if(!n.length)return;const i=n,a=uploadGeneration;
t.openModal!==!1?openUploadModal():syncUploadRowsFromCurrent(),uploadProgressState.total+=i.length,uploadProgressState.
active+=i.length,updateFilePreview();const o=!!(get("upload-audio-only")&&get("upload-audio-only").checked),
r=getModelMediaSupport(get("model-select").value),c=l(async b=>{let w=null;if(a!==uploadGeneration)return!1;
try{if(isAudioFile(b)&&!r.audio)return showToast("\u3053\u306E\u30E2\u30C7\u30EB\u306F\u97F3\u58F0\u5165\u529B\u306B\u5BFE\u5FDC\u3057\u3066\u3044\u307E\u305B\u3093",
"error",!0),uploadProgressState.total>0&&uploadProgressState.total--,uploadProgressState.active>0&&uploadProgressState.
active--,!1;if(isVideoFile(b)&&!r.video)return showToast("\u3053\u306E\u30E2\u30C7\u30EB\u306F\u52D5\u753B\u5165\u529B\u306B\u5BFE\u5FDC\u3057\u3066\u3044\u307E\u305B\u3093",
"error",!0),uploadProgressState.total>0&&uploadProgressState.total--,uploadProgressState.active>0&&uploadProgressState.
active--,!1;if(browserFastModeEnabled&&(!b.type||!b.type.startsWith("image/")))return showToast("\u9AD8\u901F\u30E2\
\u30FC\u30C9\u3067\u306F\u753B\u50CF\u30D5\u30A1\u30A4\u30EB\u3060\u3051\u3092\u6DFB\u4ED8\u3067\u304D\u307E\u3059",
"error",!0),uploadProgressState.total>0&&uploadProgressState.total--,uploadProgressState.active>0&&uploadProgressState.
active--,!1;if(isLocalUpscalerModel()&&(!b.type||!b.type.startsWith("image/"))){const C=isRealEsrganModel()?
"Real-ESRGAN":"Waifu2x";return showToast(`${C} \u306F\u753B\u50CF\u30D5\u30A1\u30A4\u30EB\uFF08PNG / JPEG / WebP\uFF09\u306E\u307F\u5BFE\u5FDC\u3057\u3066\u3044\u307E\u3059`,
"error",!0),uploadProgressState.total>0&&uploadProgressState.total--,uploadProgressState.active>0&&uploadProgressState.
active--,!1}const x=addUploadRow(b);x.generation=a,updateFilePreview(),w=x.uploadId,uploadProgressState.
perFilePct[w]=0;let k=b;if(o&&isVideoFile(b)){const C=await extractAudioFromVideo(b,x);C?(k=C,updateUploadRowFile(
x,C),x&&x.status&&(x.status.textContent="\u97F3\u58F0\u306E\u307F")):(x&&x.status&&(x.status.textContent=
"\u62BD\u51FA\u5931\u6557: \u52D5\u753B\u9001\u4FE1"),showToast("\u97F3\u58F0\u62BD\u51FA\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002\u52D5\u753B\u306E\u307E\u307E\u9001\u4FE1\u3057\u307E\u3059\u3002",
"error",!0))}if(!t.skipCompression&&!isLocalUpscalerModel()&&b.type.startsWith("image/"))try{k=await applyImageCompression(
b,readComposerCompression()),k!==b&&updateUploadRowFile(x,k)}catch{}if(isUploadCancelled(x))return!1;
if(isLocalUpscalerModel()){const C=isRealEsrganModel()?"Real-ESRGAN":"Waifu2x";return waifu2xLocalFiles.
size>=4?(x&&x.status&&(x.status.textContent="\u4E0A\u9650\u8D85\u904E"),x&&x.row&&x.row.remove(),showToast(
`${C} \u306F\u4E00\u5EA6\u306B4\u679A\u307E\u3067\u6DFB\u4ED8\u3067\u304D\u307E\u3059`,"error",!0),!1):
(waifu2xLocalFiles.set(x.uploadId,{file:k,rowObj:x}),x.status&&(x.status.textContent="\u7AEF\u672B\u5185\u30ED\u30FC\u30AB\u30EB\u6E96\u5099\u5B8C\u4E86"),
x.bar&&(x.bar.style.width="100%"),x.row&&(x.row.dataset.waifu2xLocal="1"),!0)}if(browserFastModeEnabled){
const C=Array.from(browserFastLocalFiles.values()).reduce((E,N)=>E+Number(N.file&&N.file.size||0),0);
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
perFilePct={}),updateFilePreview())}},"processOne"),d=new Array(i.length).fill(!1);let u=0;const f=Math.
min(UPLOAD_CONCURRENCY,i.length),g=Array.from({length:f}).map(async()=>{for(;;){const b=u++;if(b>=i.
length)break;d[b]=await c(i[b])}});return await Promise.all(g),d}l(handleFiles,"handleFiles"),get("c\
lear-file-btn").onclick=e=>{e.stopPropagation(),resetUploadState()},get("clear-mask-btn")&&(get("cle\
ar-mask-btn").onclick=()=>{currentMaskImage=null,updateMaskPreview()}),get("mask-btn")&&get("mask-in\
put")&&(get("mask-btn").onclick=()=>{if(isIdeogramObjectRemoval()||isNanoBanana3MaskEnabled()){const e=Array.
from(document.querySelectorAll("#upload-list .upload-row")).find(t=>getRowImageSource(t));if(!e){showToast(
"\u5148\u306B\u30DE\u30B9\u30AF\u5BFE\u8C61\u306E\u753B\u50CF\u3092\u6DFB\u4ED8\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}openMarkerModalForRow(e,!0);return}get("mask-input").click()},get("mask-input").addEventListener(
"change",async e=>{const t=e.target.files&&e.target.files[0];t&&(await uploadMaskFile(t),e.target.value=
"")}));function extractMarkdownFootnotes(e){const t=String(e||"").split(/\r?\n/),n=new Map,i=[];let a=null;
for(let f=0;f<t.length;f++){const g=t[f];if(a){i.push(g);const x=g.trimStart();x.startsWith(a)&&x.trimEnd().
split("").every(k=>k===a[0])&&(a=null);continue}const b=g.match(/^\s*(`{3,}|~{3,})(.*)$/);if(b&&!(b[1][0]===
"`"&&b[2].includes("`"))){a=b[1],i.push(g);continue}const w=g.match(/^ {0,3}\[\^([^\s\]]+)\]:[ \t]*(.*)$/);
if(w){const x=w[1],k=[w[2]];for(;f+1<t.length;){const S=t[f+1];if(/^(?: {2,}|\t)\S/.test(S))k.push(S.
replace(/^(?: {2,4}|\t)/,"")),f++;else if(S.trim()===""&&f+2<t.length&&/^(?: {2,}|\t)\S/.test(t[f+2]))
k.push(""),f++;else break}n.has(x)||n.set(x,k.join(`
`).trim());continue}i.push(g)}if(n.size===0)return{text:e,footnotes:[]};const o=new Map,r=l(f=>n.has(
f)?(o.has(f)||o.set(f,o.size+1),o.get(f)):null,"assignNumber"),c=[];let d=null;for(const f of i){if(d){
c.push(f);const x=f.trimStart();x.startsWith(d)&&x.trimEnd().split("").every(k=>k===d[0])&&(d=null);
continue}const g=f.match(/^\s*(`{3,}|~{3,})(.*)$/);if(g&&!(g[1][0]==="`"&&g[2].includes("`"))){d=g[1],
c.push(f);continue}let b="",w=0;for(;w<f.length;){if(f[w]==="\\"&&w+1<f.length){b+=f.slice(w,w+2),w+=
2;continue}if(f[w]==="`"){let x=0;for(;w+x<f.length&&f[w+x]==="`";)x++;const k="`".repeat(x),S=f.indexOf(
k,w+x);if(S>=0){b+=f.slice(w,S+x),w=S+x;continue}b+=k,w+=x;continue}if(f[w]==="["&&f[w+1]==="^"){const x=f.
slice(w).match(/^\[\^([^\s\]]+)\]/);if(x&&n.has(x[1])&&f[w+x[0].length]!==":"){const k=r(x[1]);b+=`<\
sup class="footnote-ref">[${k}]</sup>`,w+=x[0].length;continue}}b+=f[w],w++}c.push(b)}for(const f of n.
keys())r(f);const u=Array.from(o.entries()).sort((f,g)=>f[1]-g[1]).map(([f,g])=>({id:f,num:g,text:n.
get(f)}));return{text:c.join(`
`),footnotes:u}}l(extractMarkdownFootnotes,"extractMarkdownFootnotes");const messageMeta={};let markdownLibraryFallbackReported=!1;
function sanitizeMarkdownHtml(e,t={}){const n=String(e||"");if(!window.marked||typeof window.marked.
parse!="function"||!window.DOMPurify||typeof window.DOMPurify.sanitize!="function")return markdownLibraryFallbackReported||
(markdownLibraryFallbackReported=!0,console.error("Markdown sanitizer is unavailable; rendering esca\
ped plain text.")),escapeHtml(n).replace(/\n/g,"<br>");const i=protectMathSegments(n);if(t.inline===
!0&&typeof window.marked.parseInline=="function")return window.DOMPurify.sanitize(restoreMathSegments(
window.marked.parseInline(i.text),i.blocks,t));const o=extractMarkdownFootnotes(i.text);markdownOpenFenceBody=
/<\/svg/i.test(n)?findOpenMarkdownFenceBody(n):null;let r="";try{r=window.marked.parse(o.text)}finally{
markdownOpenFenceBody=null}if(o.footnotes.length>0){const d=o.footnotes.map(u=>`<li>${typeof window.
marked.parseInline=="function"?window.marked.parseInline(u.text):window.marked.parse(u.text)}</li>`).
join("");r+=`<section class="footnotes"><hr><ol>${d}</ol></section>`}const c=restoreMathSegments(r,i.
blocks,t);return window.DOMPurify.sanitize(c)}l(sanitizeMarkdownHtml,"sanitizeMarkdownHtml");let markdownOpenFenceBody=null;
function findOpenMarkdownFenceBody(e){const t=String(e||"").split(/\r?\n/);let n=null,i=[];for(const a of t){
if(!n){const r=a.match(/^\s*(`{3,}|~{3,})(.*)$/);r&&!(r[1][0]==="`"&&r[2].includes("`"))&&(n=r[1],i=
[]);continue}const o=a.trim();if(o.length>=n.length&&o[0]===n[0]&&/^(`+|~+)$/.test(o)){n=null;continue}
i.push(a)}return n?i.join(`
`):null}l(findOpenMarkdownFenceBody,"findOpenMarkdownFenceBody");const SVG_CODE_RENDER_MAX_CHARS=3e5;
function getRenderableSvgCode(e,t){const n=String(e||"").trim().toLowerCase();if(n!=="svg"&&n!=="xml"&&
n!=="image/svg+xml"&&n!=="mathsvg")return"";const i=String(t||"").trim();if(!i||i.length>SVG_CODE_RENDER_MAX_CHARS)
return"";const a=i.replace(/^(?:<\?xml[\s\S]*?\?>\s*|<!--[\s\S]*?-->\s*|<!DOCTYPE[^>]*>\s*)*/i,"");return!/^<svg[\s>]/i.
test(a)||!/<\/svg\s*>$/i.test(a)||markdownOpenFenceBody!==null&&markdownOpenFenceBody.replace(/\s+/g,
"")===i.replace(/\s+/g,"")?"":i}l(getRenderableSvgCode,"getRenderableSvgCode");
