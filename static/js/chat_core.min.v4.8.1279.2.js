function getModelCapabilitySearchTerms(e){const t=String(e.id||"").toLowerCase(),n=[],i=t.includes("\
deepseek"),a=t.includes("tts"),o=t.startsWith("mistral-ocr"),r=a||o||t.startsWith("ideogram-")||t.includes(
"transcribe")||t.includes("realtime")||t.includes("voice-agent")||t.includes("native-audio")||t.includes(
"live")||t.includes("image")||t.includes("video")||t.includes("gemini")&&t.includes("nano")||t.startsWith(
"veo-")||t.includes("omni-flash")||t.startsWith("lyria-")||t.includes("embedding"),c=!r&&(t.includes(
"gpt")||t.includes("gemini")||t.includes("grok")||i||t.startsWith("glm-")||t.startsWith("deep-resear\
ch-")||t.startsWith("antigravity-")),d=l((...m)=>m.forEach(g=>n.push(g,g.replace(/-/g," "))),"add");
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
"reasoning effort","low","high");const m=t==="gpt-5.6"||t.startsWith("gpt-5.6-"),g=t.startsWith("gpt\
-6"),b=t.includes("grok-4.6"),w=t.includes("grok-4.3")||t.includes("grok-4.5")||b||t.includes("grok-\
4.20-0309-reasoning")||t.includes("grok-build")||t.includes("multi-agent")||t.includes("gpt-5")||g||
t.includes("o1")||t.includes("o3"),x=t.includes("grok-4.3")||t.includes("grok-build")||t.includes("g\
pt-5")||t==="gpt-6-sol"||t==="gpt-6-luna"||t==="gpt-6.1-terra"||i;w&&d("medium"),x&&d("none"),(m||g||
i)&&d("max"),(b||t.includes("multi-agent")||m||g)&&d("xhigh")}return t.includes("claude")&&d("thinki\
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
provider:m})=>{const g=document.createElement("button"),b=String(d.apiId||d.id||"").trim(),w=d.agenticView?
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
\u53EF\uFF09`),modelListGroups.forEach(d=>{let u=0;d.entries.forEach(m=>{const g=settingsModelPickerAllows(
m.model.id)&&m.searchText.includes(i)&&(!a||m.provider===a)&&(activeModelTag==="all"||m.tags.has(activeModelTag));
m.button.classList.toggle("hidden",!g),updateModelButtonSelection(m,r),g&&(u+=1)}),d.element.classList.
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
now(),m=160,g=l(b=>{const w=Math.min(1,(b-u)/m),x=1-Math.pow(1-w,3);e.scrollTop=c+d*x,w<1?modelListScrollFrame=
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
if(e.checked){const f=get("enable-batch-mode");f&&f.checked&&(f.checked=!1),requestBrowserFastModeEnable()}else
setBrowserFastModeEnabled(!1)});const t=get("enable-gemini-free-tier");t&&t.addEventListener("change",
()=>{if(browserFastApiKey="",browserFastApiKeyModel="",browserFastBootstrap=null,t.checked){const f=get(
"enable-gemini-flex");f&&f.checked&&(f.checked=!1)}typeof updateGeminiFlexUi=="function"&&updateGeminiFlexUi(
get("model-select")?get("model-select").value:""),typeof schedulePromptTokenEstimate=="function"&&schedulePromptTokenEstimate(
!0)});const n=get("enable-gemini-flex");n&&n.addEventListener("change",()=>{const f=get("gemini-flex\
-container");if(f&&(f.classList.toggle("ring-1",n.checked),f.classList.toggle("ring-lime-300",n.checked)),
n.checked){const h=get("enable-gemini-free-tier");h&&h.checked&&(h.checked=!1,showToast("Flex\u306F\u6709\u6599\u67A0\u306E\u307F\u306E\
\u305F\u3081\u3001\u7121\u6599\u67A0\u3092\u89E3\u9664\u3057\u307E\u3057\u305F","info",!1));const y=get(
"enable-batch-mode");y&&y.checked&&(y.checked=!1),typeof updateBatchUi=="function"&&updateBatchUi(get(
"model-select")?get("model-select").value:"")}});const i=get("enable-batch-mode");i&&(i.onchange=()=>{
if(i.checked){browserFastModeEnabled&&setBrowserFastModeEnabled(!1);const f=get("enable-coding-mode");
f&&f.checked&&(f.checked=!1,typeof syncCodingModeUi=="function"&&syncCodingModeUi(!1),showToast("Bat\
ch API\u3067\u306FCoding Mode\u3092\u5229\u7528\u3067\u304D\u306A\u3044\u305F\u3081\u89E3\u9664\u3057\u307E\u3057\u305F",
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
getBoundingClientRect(),y=f.getBoundingClientRect(),v=y.left+y.width/2-(h.left+h.width/2),_=y.top+y.
height/2-(h.top+h.height/2);c.style.transform=`translate(${v}px, ${_}px) scale(0.1)`,c.style.opacity=
"0",setTimeout(()=>{f.classList.add("pulse-target"),setTimeout(()=>f.classList.remove("pulse-target"),
2e3),c.remove()},800)}else c.style.opacity="0",setTimeout(()=>c.remove(),1e3)}},3e3);function d(){const f=get(
"gpt-image-options");if(!f)return;isGptImageModel()?f.classList.remove("hidden"):f.classList.add("hi\
dden");const y=(get("model-select").value||"").toLowerCase().includes("gpt-image-2.6"),v=get("gpt-im\
age-format");get("gpt-image-complexity-wrap")&&get("gpt-image-complexity-wrap").classList.toggle("hi\
dden",!y),v&&(Array.from(v.options).forEach(E=>{E.hasAttribute("data-gpt-image-26")&&(E.hidden=!y)}),
!y&&v.value==="gif"&&(v.value="jpeg"));const _=y&&v&&v.value==="gif",L=get("gpt-image-compression-wr\
ap");v&&L&&(v.value==="png"||v.value==="gif"?L.classList.add("hidden"):L.classList.remove("hidden")),
get("gpt-image-gif-wrap")&&get("gpt-image-gif-wrap").classList.toggle("hidden",!_)}l(d,"updateGptIma\
geUi");function u(){var $;const f=get("gemini-image-options");if(!f)return;f.classList.toggle("hidde\
n",!isGeminiImageModel());const h=((($=get("model-select"))==null?void 0:$.value)||"").toLowerCase(),
y=h.includes("gemini-3.1-flash-lite-image"),v=h==="gemini-nano-banana-3",_=v||h==="gemini-nano-banan\
a-2.1"||h.includes("gemini-3.1-flash-image")&&!y,L=l(F=>{var at,Ct,Ut,Ft,Gt,$e;const D=l(_e=>get(`${F}\
gemini-image-${_e}`),"g"),V=v&&D("task")?D("task").value:"auto",ee=v&&V==="upscale",Y=v&&V==="svg_la\
yering",X=v&&["segmentation","layer_decomposition","instance_segmentation","depth_map","normal_map"].
includes(V),ne=X&&V==="segmentation",Q=X&&V==="layer_decomposition",he=X&&!ne&&!Q,re=v&&!ee&&!Y&&D("\
background")?D("background").value:"auto",be=v&&!ee&&!Y&&D("size")&&D("size").value==="custom";(at=D(
"task-wrap"))==null||at.classList.toggle("hidden",!v),(Ct=D("aspect-wrap"))==null||Ct.classList.toggle(
"hidden",ee||be),(Ut=D("custom-wrap"))==null||Ut.classList.toggle("hidden",!be),(Ft=D("background-wr\
ap"))==null||Ft.classList.toggle("hidden",!v||ee||Y||X),(Gt=D("format-wrap"))==null||Gt.classList.toggle(
"hidden",!v||Y||X),($e=D("person-wrap"))==null||$e.classList.toggle("hidden",!v||ee||Y);const ve=D("\
size");ve&&(Array.from(ve.options).forEach(_e=>{_e.disabled=y?_e.value!=="1K":ee?_e.value==="1K"||_e.
value==="custom":!v&&(_e.value==="8K"||_e.value==="custom"),_e.hasAttribute("data-nb3-only")&&(_e.hidden=
!v)}),y&&ve.value!=="1K"?ve.value="1K":ee&&(ve.value==="1K"||ve.value==="custom")?ve.value="2K":!v&&
(ve.value==="8K"||ve.value==="custom")&&(ve.value="4K"));const Ie=D("format");if(Ie){const _e=v&&re===
"transparent";Array.from(Ie.options).forEach(Ve=>{Ve.value==="image/jpeg"&&(Ve.disabled=_e)}),_e&&Ie.
value==="image/jpeg"&&(Ie.value="image/png")}const Ye=D("search-wrap");Ye&&Ye.classList.toggle("hidd\
en",!_||ee||Y||X);const tt=D("image-search");return tt&&(tt.disabled=!_||ee||Y||X,tt.disabled&&(tt.checked=
!1)),{up:ee,svg:Y,custom:be,preset:X,segment:ne,layer:Q,perception:he}},"syncPair"),E=L("");L("modal\
-");const M=get("gemini-image-note");if(M&&(M.textContent=E.up?"\u203B Direct Upsampling: 1\u301C14\u679A\u306E\u753B\u50CF\u306E\u307F\u5165\u529B\uFF08\u6307\u793A\
\u6587\u4E0D\u8981 / 8K\u306F2K\u4EE5\u4E0A\u306E\u5165\u529B\u304C\u5FC5\u8981 / \u30A2\u30B9\u30DA\u30AF\u30C8\u6BD4\u7DAD\u6301\uFF09":
E.svg?"\u203B Layered SVG: \u7DE8\u96C6\u53EF\u80FD\u306ASVG\u3068PNG\u30D7\u30EC\u30D3\u30E5\u30FC\u3092\u540C\u6642\u751F\u6210\uFF08\u5358\u4E00\u30BF\u30FC\u30F3\u30FB\u691C\u7D22\u7121\u52B9\uFF09":
E.segment?"\u203B Object cutout: \u900F\u904EPNG\u3067\u5207\u308A\u629C\u304D\uFF08\u5BFE\u8C61\u306F\u30D7\u30ED\u30F3\u30D7\u30C8\u3067\u6307\u5B9A / \u81EA\u52D5\u3067PNG\u30FB\u900F\u904E\uFF09":
E.layer?"\u203B Layer decomposition: 3\u301C6\u679A\u306E\u900F\u904EPNG\u30EC\u30A4\u30E4\u30FC\uFF08\u80CC\u666F\u3092\u81EA\u52D5\u751F\u6210 / \u81EA\u52D5\u3067PNG\uFF09":
E.perception?"\u203B Dense Visual Perception: PNG\u30DE\u30C3\u30D7\u3092\u751F\u6210\uFF08\u5BFE\u8C61\u306F\u30D7\u30ED\u30F3\u30D7\u30C8\u3067\u6307\u5B9A / \u81EA\u52D5\u3067PNG\uFF09":
E.custom?"\u203B Custom WxH: 16\u301C2048px / 0.26\u301C4.2MP / \u30A2\u30B9\u30DA\u30AF\u30C8\u6BD41:8\u301C8:1\uFF08Aspect\u3068\u306F\u4F75\u7528\u4E0D\u53EF\uFF09":
v?"\u203B Nano Banana 3: 1K\u301C8K\u30FB\u30AB\u30B9\u30BF\u30E0WxH\u30FB\u900F\u904EPNG\u30FB\u30EC\u30A4\u30E4\u30FC\u5206\u89E3\u30FB\u30DE\u30B9\u30AF\u7DE8\u96C6\u30FB\u52D5\u753B\u5165\u529B\u30FBImage\u691C\u7D22\u5BFE\u5FDC":
_?"\u203B Nano Banana: Image\u691C\u7D22\u30B0\u30E9\u30A6\u30F3\u30C7\u30A3\u30F3\u30B0\u5BFE\u5FDC":
"\u203B Nano Banana \u7CFB\u306E\u307F\u6709\u52B9"),v){const F=E.up||E.svg||E.preset,D=get("enable-\
search"),V=get("search-container");D&&(F&&(D.checked=!1),D.disabled=F),V&&(V.classList.toggle("opaci\
ty-50",F),V.classList.toggle("pointer-events-none",F));const ee=get("mask-btn");if(ee){const Y=isNanoBanana3MaskEnabled();
ee.classList.toggle("hidden",!Y),!Y&&currentMaskImage&&(currentMaskImage=null,updateMaskPreview())}}
typeof updateIdeogramPromptInputUi=="function"&&updateIdeogramPromptInputUi()}l(u,"updateGeminiImage\
Ui");function m(){const f=get("grok-image-options");if(!f)return;const h=(get("model-select").value||
"").toLowerCase(),y=isGrokImageModel(),v=h==="grok-imagine-image-quality"||h==="grok-imagine-image-2\
.0",_=h==="grok-imagine-image-2.0";if(y){f.classList.remove("hidden");const E=get("grok-image-resolu\
tion")?get("grok-image-resolution").parentElement:null;E&&E.classList.toggle("hidden",!v);const M=get(
"grok-image-quality")?get("grok-image-quality").parentElement:null;M&&M.classList.toggle("hidden",!_)}else
f.classList.add("hidden");if(get("modal-grok-image-options")){const E=get("modal-grok-image-resoluti\
on")?get("modal-grok-image-resolution").parentElement:null;E&&E.classList.toggle("hidden",!v);const M=get(
"modal-grok-image-quality")?get("modal-grok-image-quality").parentElement:null;M&&M.classList.toggle(
"hidden",!_)}}l(m,"updateGrokImageUi");function g(f,h){const y=get(f);y&&y.classList.toggle("hidden",
!h);const v=get("enable-compress"),_=v?v.closest("label"):null;if(v&&_){const E=isLocalUpscalerModel();
_.classList.toggle("opacity-50",E),_.classList.toggle("pointer-events-none",E)}const L=get("prompt-i\
nput");L&&h&&!L.disabled&&(L.placeholder="\u753B\u50CF\u3092\u6DFB\u4ED8\u3057\u3066\u9001\u4FE1\uFF08\u30E1\u30E2\u306F\u4EFB\u610F\u30FB\u7AEF\u672B\u5185\u3067\u30ED\u30FC\u30AB\u30EB\u51E6\u7406\uFF09")}
l(g,"syncLocalUpscalerPanelState");function b(){const f=isWaifu2xModel();if(g("waifu2x-options",f),!f)
return;const h=get("waifu2x-arch"),y=get("waifu2x-style"),v=get("waifu2x-scale"),_=get("waifu2x-nois\
e"),L=h&&h.value==="cunet";y&&(Array.from(y.options||[]).forEach($=>{$.disabled=L&&$.value!=="art"}),
L&&y.value!=="art"&&(y.value="art")),v&&(Array.from(v.options||[]).forEach($=>{$.disabled=L&&$.value===
"4"}),L&&v.value==="4"&&(v.value="2"));const E=v&&v.value==="1";_&&(Array.from(_.options||[]).forEach(
$=>{$.disabled=E&&$.value==="-1"}),E&&_.value==="-1"&&(_.value="1")),[h,y,v,_].forEach($=>{$&&$.dataset.
waifu2xBound!=="1"&&($.dataset.waifu2xBound="1",$.addEventListener("change",b))});const M=get("waifu\
2x-clear-cache-btn");M&&M.dataset.waifu2xBound!=="1"&&(M.dataset.waifu2xBound="1",M.addEventListener(
"click",async()=>{try{await(await ensureWaifu2xLoaded()).clearModelCache(),showToast("Waifu2x \u30E2\u30C7\u30EB\u30AD\u30E3\u30C3\
\u30B7\u30E5\u3092\u524A\u9664\u3057\u307E\u3057\u305F","success")}catch($){showToast($&&$.message||
"\u30AD\u30E3\u30C3\u30B7\u30E5\u524A\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",!0)}}))}
l(b,"updateWaifu2xUi");function w(){const f=isRealEsrganModel();if(g("realesrgan-options",f),!f)return;
const h=get("realesrgan-model"),y=get("realesrgan-outscale"),v=get("realesrgan-denoise"),_=!h||h.value===
"realesr-general-x4v3";if(v){v.disabled=!_;const E=v.parentElement;E&&E.classList.toggle("opacity-50",
!_)}[h,y,v].forEach(E=>{E&&E.dataset.realesrganBound!=="1"&&(E.dataset.realesrganBound="1",E.addEventListener(
"change",w))});const L=get("realesrgan-clear-cache-btn");L&&L.dataset.realesrganBound!=="1"&&(L.dataset.
realesrganBound="1",L.addEventListener("click",async()=>{try{await(await ensureRealEsrganLoaded()).clearModelCache(),
showToast("Real-ESRGAN \u30E2\u30C7\u30EB\u30AD\u30E3\u30C3\u30B7\u30E5\u3092\u524A\u9664\u3057\u307E\u3057\u305F",
"success")}catch(E){showToast(E&&E.message||"\u30AD\u30E3\u30C3\u30B7\u30E5\u524A\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}}))}l(w,"updateRealEsrganUi");function x(){var V,ee,Y;const f=get("ideogram-image-option\
s"),h=get("modal-ideogram-image-options"),y=get("model-select")&&get("model-select").value||"",v=isIdeogramModel(
y),_=ideogramModelTraits(y),L={resolution:_.resolution,quality:_.quality,speed:_.speed,style:_.style,
negative:_.negative};if(f&&f.classList.toggle("hidden",!v),h&&h.classList.toggle("hidden",!v),updateIdeogramPromptInputUi(),
!v)return;const E=((V=get("ideogram-image-operation"))==null?void 0:V.value)==="remove_background",M=((ee=
get("ideogram-image-operation"))==null?void 0:ee.value)==="remove_object";IDEOGRAM_IMAGE_FIELDS.forEach(
X=>{const ne=X==="operation"||M&&X==="seed"||!(E||M)&&L[X]!==!1;["ideogram-image-","modal-ideogram-i\
mage-"].forEach(Q=>{const he=get(Q+X);!he||!he.parentElement||he.parentElement.classList.toggle("hid\
den",!ne)})}),["ideogram-image-style","modal-ideogram-image-style"].forEach(X=>{const ne=get(X);if(!ne)
return;const Q=_.styleOptions.join("|");if(ne.dataset.options!==Q){const he=ne.value;ne.innerHTML=_.
styleOptions.map(re=>`<option value="${re}">${re==="auto"?"Auto":re}</option>`).join(""),ne.dataset.
options=Q,ne.value=_.styleOptions.includes(he)?he:"auto"}});const $=String(((Y=get("ideogram-image-q\
uality"))==null?void 0:Y.value)||"").toLowerCase(),F=!!_.resolution4k&&$!=="very_low";["ideogram-ima\
ge-resolution","modal-ideogram-image-resolution"].forEach(X=>{const ne=get(X);if(!ne)return;const Q=Array.
from(ne.options||[]).find(he=>he.value==="4k");Q&&(Q.disabled=!F),!F&&ne.value==="4k"&&(ne.value="2k")});
const D=get("ideogram-image-note");D&&(D.textContent=E?"\u203B \u80CC\u666F\u3092\u524A\u9664: \u753B\u50CF1\u679A / 25MB\u307E\u3067 / PNG\u30FBJPEG\u30FBWEBP\u3002\u6DFB\u4ED8\u304C\u306A\u3044\
\u5834\u5408\u306F\u8868\u793A\u4E2D\u306E\u30D6\u30E9\u30F3\u30C1\u306E\u6700\u5F8C\u306E\u753B\u50CF\u3002\u9001\u4FE1\u30DC\u30BF\u30F3\u3060\u3051\u3067\u5B9F\u884C\u3057\u3001\u900F\u904EPNG\u3067\u51FA\u529B":
M?"\u203B Object Remover: \u753B\u50CF1\u679A + \u540C\u3058\u30B5\u30A4\u30BA\u306E\u767D\u9ED2\u30DE\u30B9\u30AF\u753B\u50CF\u304C\u5FC5\u8981\u3067\u3059\u3002\u30DE\u30B9\u30AF\u306E\u767D\u3044\u90E8\u5206\u3092\u524A\u9664\u3057\u307E\u3059":
y.toLowerCase()==="ideogram-4.6"?"\u203B Ideogram 4.6: 4K\u51FA\u529B\u5BFE\u5FDC\uFF08Very low\u306F2K\u307E\u3067\uFF09\u3002\u753B\u50CF\u3042\u308A\u30FBAspect\u304CAuto\u306E\u3068\u304D\u306F Precise\
 Edit\uFF08\u5143\u753B\u50CF\u3068\u540C\u30B5\u30A4\u30BA\uFF09\u3001Aspect\u6307\u5B9A\u6642\u306F\u751F\u6210API\uFF08images\uFF09\u3067\u30EA\u30B5\u30A4\u30BA\u7DE8\u96C6":
_.edit?"\u203B Ideogram 4.5: \u753B\u50CF\u3042\u308A\u30FBAspect\u304CAuto\u306E\u3068\u304D\u306F Precise Edit\uFF08\u5143\u753B\u50CF\u3068\u540C\u30B5\u30A4\u30BA\uFF09\u3001Aspect\u6307\u5B9A\u6642\u306F\u751F\u6210API\uFF08images\uFF09\u3067\u30EA\u30B5\u30A4\u30BA\u7DE8\u96C6":
"\u203B Ideogram: \u30C6\u30AD\u30B9\u30C8\u304B\u3089\u306E\u751F\u6210\u306E\u307F\uFF08\u753B\u50CF\u7DE8\u96C6\u306F Ideogram 4.6 / 4.5 \u306E\u307F\uFF09")}
l(x,"updateIdeogramImageUi"),["ideogram-image-operation","modal-ideogram-image-operation","ideogram-\
image-quality","modal-ideogram-image-quality"].forEach(f=>{var h;(h=get(f))==null||h.addEventListener(
"change",()=>{const y=f.startsWith("modal-")?f.slice(6):`modal-${f}`,v=get(y);v&&(v.value=get(f).value),
x(),f.endsWith("operation")&&U()})});function k(){var v;const f=get("grok-video-options");if(!f)return;
const h=String(((v=get("model-select"))==null?void 0:v.value)||"").toLowerCase();isGrokVideoModel()?
f.classList.remove("hidden"):f.classList.add("hidden");const y=get("grok-video-resolution");if(y){const _=Array.
from(y.options).find(E=>E.value==="1080p"),L=["grok-imagine-video-1.5","grok-imagine-video-1.5-lite"].
includes(h);_&&(_.disabled=!L),!L&&y.value==="1080p"&&(y.value="720p")}}l(k,"updateGrokVideoUi");function S(){
var _;const f=get("gemini-video-options");if(!f)return;const h=String(((_=get("model-select"))==null?
void 0:_.value)||"").toLowerCase();isGeminiVideoModel()?f.classList.remove("hidden"):f.classList.add(
"hidden");const y=get("gemini-video-resolution");if(y){const L=Array.from(y.options).find(M=>M.value===
"4K"),E=h==="veo-3.1-lite-generate-preview"||h==="veo-3.1-fast-generate-preview"||h==="gemini-omni-f\
lash";L&&(L.disabled=E),E&&y.value==="4K"&&(y.value="1080p")}const v=get("gemini-video-duration-wrap");
v&&v.classList.toggle("hidden",h==="gemini-omni-1.1-flash")}l(S,"updateGeminiVideoUi");function C(){
window.AudioSettingsPopover&&window.AudioSettingsPopover.updateSummary()}l(C,"updateGeminiMusicUi");
function A(){var E;const f=get("xai-chat-options");if(!f)return;const h=String(((E=get("model-select"))==
null?void 0:E.value)||"").toLowerCase(),y=h.startsWith("grok-")&&!isGrokImageModel(h)&&!isGrokVideoModel(
h)&&!h.includes("voice");f.classList.toggle("hidden",!y);const v=get("xai-logprobs"),_=get("xai-top-\
logprobs"),L=h.includes("grok-4.20");v&&(v.disabled=L,L&&(v.checked=!1)),_&&(_.disabled=L,L&&(_.value=
""))}l(A,"updateXaiChatUi");function O(){const f=isMistralOcrModel(),h=get("mistral-ocr-options");h&&
h.classList.toggle("hidden",!f);const y=get("modal-mistral-ocr-options");y&&y.classList.toggle("hidd\
en",!f),["canvas-mode-container","coding-mode-container","browser-fast-mode-container"].forEach(v=>{
const _=get(v);_&&(_.classList.toggle("opacity-50",f),_.classList.toggle("pointer-events-none",f))}),
f&&(canvasModeEnabled&&syncCanvasModeUi(!1,{persist:!1}),codingModeEnabled&&syncCodingModeUi(!1,{persist:!1}),
typeof browserFastModeEnabled!="undefined"&&browserFastModeEnabled&&setBrowserFastModeEnabled(!1))}l(
O,"updateMistralOcrUi");function N(){const f=get("image-input-limits");if(!f)return;const h=(get("mo\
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
join(""));v?(f.innerHTML=y,f.classList.remove("hidden")):(f.classList.add("hidden"),f.innerHTML="")}
l(N,"updateImageInputLimits");function U(){const f=get("enable-sys-prompt"),h=!!(f&&f.disabled),y=!!(f&&
f.checked);j(),f&&(f.disabled?!h&&y?f.dataset.restoreChecked="1":h||delete f.dataset.restoreChecked:
(h&&f.dataset.restoreChecked==="1"&&(f.checked=!0),delete f.dataset.restoreChecked))}l(U,"toggleOpti\
ons"),window.toggleOptions=U;function P(f){const h=get("thinking-options"),y=get("thinking-level"),v=get(
"reasoning-effort"),_=get("enable-thinking"),L=get("thinking-budget-label"),E=get("thinking-budget"),
M=f==="effort";if(h&&(h.dataset.thinkingMode=M?"effort":"thinking"),y&&y.classList.toggle("hidden",M),
v&&v.classList.toggle("hidden",!M),L&&L.classList.toggle("hidden",M),E&&E.classList.toggle("hidden",
M),!!_)if(M){_.dataset.thinkingChecked===void 0&&(_.dataset.thinkingChecked=_.checked?"1":"0");const $=v?
Array.from(v.options).find(D=>D.value==="none"):null,F=!!($&&!$.disabled&&!$.classList.contains("hid\
den"));_.checked=F?!!(v&&String(v.value||"").toLowerCase()!=="none"):!0,_.disabled=!F}else _.dataset.
thinkingChecked!==void 0&&(_.checked=_.dataset.thinkingChecked==="1",delete _.dataset.thinkingChecked)}
l(P,"setComposerThinkingMode");function j(){const f=get("model-select");if(!f)return;const h=f.value,
y=String(h||"").toLowerCase(),v=y.includes("deepseek"),_=y.startsWith("glm-"),L=get("thinking-option\
s"),E=get("reasoning-effort-container"),M=get("enable-thinking"),$=get("thinking-level"),F=get("thin\
king-budget"),D=get("enable-search"),V=get("search-container"),ee=get("url-context-container"),Y=get(
"enable-maps"),X=get("maps-grounding-container"),ne=get("enable-sys-prompt"),Q=get("sys-prompt-optio\
n"),he=get("enable-python"),re=get("python-container"),be=get("prompt-cache-container"),ve=get("enab\
le-prompt-cache"),Ie=h==="gpt-5-search-api",Ye=h.includes("tts"),tt=isMistralOcrModel(h),at=y.includes(
"gemini-3.1-flash-lite-image"),Ct=y==="gemini-nano-banana-3",Ut=y==="gemini-nano-banana-2.1",Ft=y.includes(
"gemini-3.1-flash-image")&&!at||Ut||Ct,Gt=isClaudeModelKey(h),$e=y==="gemini-3.8-flash-cyber",_e=isLlmModel()&&
!v&&!Ye&&!y.includes("realtime")&&!y.includes("native-audio")&&!y.includes("live");be&&(_e?(be.classList.
remove("hidden","opacity-50","pointer-events-none"),ve&&(ve.disabled=!1)):(ve&&(ve.checked=!1,ve.disabled=
!0),be.classList.add("opacity-50","pointer-events-none"))),updatePromptCacheUi(),L&&L.classList.add(
"hidden"),E&&E.classList.add("hidden"),P("thinking");const Ve=get("vision-model-info");if(Ve&&Ve.classList.
add("hidden"),E){const Ae=get("reasoning-effort");if(Ae){Array.from(Ae.options).forEach(ot=>{const zt=y===
"gpt-5.6"||y.startsWith("gpt-5.6-"),ln=y.startsWith("gpt-6"),ft=y==="gpt-6-sol"||y==="gpt-6-luna"||y===
"gpt-6.1-terra",se=y==="deepseek-v4.1-flash"||y==="deepseek-v4-flash-0731"||y==="deepseek-v4-flash"||
y==="deepseek-v4-flash-vision-exp",de=y==="deepseek-v4-pro",Ee=y.includes("grok-4.5"),Te=y.includes(
"grok-4.6");ot.value==="max"?ot.classList.toggle("hidden",!zt&&!ln&&!se&&!de):ot.value==="xhigh"?ot.
classList.toggle("hidden",!Te&&!y.includes("multi-agent")&&!zt&&!ln):ot.value==="medium"?ot.classList.
toggle("hidden",!(isSarashinaThinkingModel(h)||y.includes("grok-4.3")||Ee||Te||y.includes("grok-4.20\
-0309-reasoning")||y.includes("grok-build")||y.includes("multi-agent")||y.includes("gpt-5")||ln||y.includes(
"o1")||y.includes("o3"))):ot.value==="none"?ot.classList.toggle("hidden",!y.includes("grok-4.3")&&!y.
includes("grok-build")&&!y.includes("gpt-5")&&!ft&&!se&&!de):ot.value==="low"&&ot.classList.toggle("\
hidden",de)});const Ce=Ae.selectedOptions&&Ae.selectedOptions[0];Ce&&Ce.classList.contains("hidden")&&
(Ae.value=v?"high":"medium")}}ee&&ee.classList.add("hidden"),X&&X.classList.add("hidden"),M&&(M.disabled=
!1),F&&(F.disabled=!0,F.classList.add("opacity-50"));const ct=isGeminiImageModelKey(h);if(Ye||tt)V&&
(get("enable-search").checked=!1,V.classList.add("opacity-50","pointer-events-none")),ee&&(get("enab\
le-url-context").checked=!1,ee.classList.add("opacity-50","pointer-events-none")),X&&Y&&(Y.checked=!1,
X.classList.add("opacity-50","pointer-events-none")),re&&(he.checked=!1,re.classList.add("opacity-50",
"pointer-events-none")),ne&&Q&&(ne.checked=!1,ne.disabled=!0,Q.classList.add("opacity-50"));else if(Ft||
at)X&&Y&&(Y.checked=!1,X.classList.add("hidden","opacity-50","pointer-events-none")),L.classList.remove(
"hidden"),Ut||Ct?(Array.from($.options).forEach(Ae=>{Ae.disabled=Ae.value==="low"}),["minimal","medi\
um","high"].includes($.value)||($.value="medium")):(Array.from($.options).forEach(Ae=>{["low","mediu\
m"].includes(Ae.value)&&(Ae.disabled=!0),["minimal","high"].includes(Ae.value)&&(Ae.disabled=!1)}),[
"minimal","high"].includes($.value)||($.value=at?"minimal":"high")),M&&(M.disabled=!1),at&&(D&&(D.checked=
!1,D.disabled=!0),V&&V.classList.add("opacity-50","pointer-events-none"));else if(ct)X&&Y&&(Y.checked=
!1,X.classList.add("hidden","opacity-50","pointer-events-none"));else if(Gt)L.classList.remove("hidd\
en"),F&&(F.disabled=!1,F.classList.remove("opacity-50")),Array.from($.options).forEach(Ae=>{Ae.disabled=
!0}),re&&(he.checked=!1,re.classList.add("opacity-50","pointer-events-none"));else if($e){L&&L.classList.
remove("hidden"),M&&(M.checked=!0,M.disabled=!0),Array.from($.options).forEach(Ce=>{Ce.disabled=!["l\
ow","medium","high"].includes(Ce.value)}),["low","medium","high"].includes($.value)||($.value="mediu\
m"),[V,ee,X,re].forEach(Ce=>{Ce&&Ce.classList.add("opacity-50","pointer-events-none")}),[D,Y,he].forEach(
Ce=>{Ce&&(Ce.checked=!1,Ce.disabled=!0)});const Ae=get("enable-url-context");Ae&&(Ae.checked=!1,Ae.disabled=
!0),ne&&Q&&(ne.disabled=!1,Q.classList.remove("opacity-50"))}else if(h.includes("gemini")&&!ct){L.classList.
remove("hidden"),ee&&ee.classList.remove("hidden","opacity-50","pointer-events-none");const Ae=h.includes(
"gemini-3")||h.includes("gemini-4");X&&(Ae?X.classList.remove("hidden","opacity-50","pointer-events-\
none"):(Y&&(Y.checked=!1),X.classList.add("hidden","opacity-50","pointer-events-none")));const Ce=h.
includes("flash"),ot=h==="gemini-4-helium",zt=h==="gemini-4-hydrogen",ln=h==="gemini-4-neon";Array.from(
$.options).forEach(ft=>{ot?ft.disabled=!["minimal","low","medium","high","xhigh"].includes(ft.value):
zt||ln?ft.disabled=!["low","medium","high","xhigh"].includes(ft.value):h==="gemini-4-carbon"||h==="g\
emini-4-argon"||h==="gemini-3.8-flash"||h==="gemini-3.7-flash"?ft.disabled=!["low","medium","high"].
includes(ft.value):h==="gemini-3.6-flash"?ft.disabled=!["medium","high"].includes(ft.value):h==="gem\
ini-3.5-flash-lite"?ft.disabled=!["minimal","medium","high"].includes(ft.value):ft.value==="xhigh"?ft.
disabled=!0:["minimal","medium"].includes(ft.value)?ft.disabled=!Ce:ft.disabled=!1}),ot&&!["minimal",
"low","medium","high","xhigh"].includes($.value)||(zt||ln)&&!["low","medium","high","xhigh"].includes(
$.value)?$.value="high":(h==="gemini-4-carbon"||h==="gemini-4-argon"||h==="gemini-3.8-flash"||h==="g\
emini-3.7-flash")&&!["low","medium","high"].includes($.value)||h==="gemini-3.6-flash"&&!["medium","h\
igh"].includes($.value)?$.value="medium":h==="gemini-3.5-flash-lite"&&!["minimal","medium","high"].includes(
$.value)?$.value="minimal":!Ce&&["minimal","medium"].includes($.value)&&($.value="high"),Ae?M&&(M.checked=
!0,M.disabled=!0):M&&(M.disabled=!1),F&&h.includes("gemini-2.5")&&(F.disabled=!1,F.classList.remove(
"opacity-50")),F&&!h.includes("gemini-2.5")&&(F.disabled=!0,F.classList.add("opacity-50"))}if(isLlmModel()&&
(y.includes("gpt-5")||y.includes("o1")||y.includes("o3")||y.includes("grok-4.3")||y.includes("grok-4\
.5")||y.includes("grok-4.6")||y.includes("grok-4.20-0309-reasoning")||y.includes("grok-build")||y.includes(
"multi-agent")||y.includes("gpt")&&!y.includes("tts")))L&&L.classList.remove("hidden"),P("effort"),V&&
V.classList.remove("opacity-50","pointer-events-none");else if(v){L&&L.classList.remove("hidden"),P(
"effort");const Ae=get("vision-model-info");if(Ae&&Ae.classList.toggle("hidden",y==="deepseek-v4.1-f\
lash"||y==="deepseek-v4-flash-vision-exp"),D&&(D.disabled=!1),V&&V.classList.remove("opacity-50","po\
inter-events-none"),ee){const Ce=get("enable-url-context");Ce&&(Ce.checked=!1),ee.classList.add("opa\
city-50","pointer-events-none")}X&&Y&&(Y.checked=!1,X.classList.add("opacity-50","pointer-events-non\
e"))}else tt||(V&&V.classList.remove("opacity-50","pointer-events-none"),X&&Y&&(Y.checked=!1,X.classList.
add("hidden","opacity-50","pointer-events-none")));if(Ye?re&&re.classList.add("opacity-50","pointer-\
events-none"):(re&&re.classList.remove("opacity-50","pointer-events-none"),(!ct||Ft)&&!h.includes("g\
pt-image")&&(ne.disabled=!1,Q.classList.remove("opacity-50"))),(ct&&!Ft||h.includes("gpt-image")||isGrokImageModel()||
isIdeogramModel(h)||isLocalUpscalerModel(h)||isGrokVideoModel()||tt)&&ne&&Q&&(ne.checked=!1,ne.disabled=
!0,Q.classList.add("opacity-50")),isLocalUpscalerModel(h)){[D,Y,he].forEach(Ce=>{Ce&&(Ce.checked=!1,
Ce.disabled=!0)});const Ae=get("enable-url-context");Ae&&(Ae.checked=!1,Ae.disabled=!0),[V,ee,X,re].
forEach(Ce=>{Ce&&Ce.classList.add("opacity-50","pointer-events-none")})}if(re&&(isLlmModel()?(re.classList.
remove("hidden"),he.disabled=!1):(he.checked=!1,he.disabled=!0,re.classList.add("hidden"))),Ie?(D&&(D.
checked=!0,D.disabled=!0),V&&V.classList.add("opacity-50","pointer-events-none"),re&&(he.checked=!1,
he.disabled=!0,re.classList.add("opacity-50","pointer-events-none"))):D&&!h.includes("tts")&&!tt&&!at&&
!isLocalUpscalerModel(h)&&(D.disabled=!1),$e){[D,Y,he].forEach(Ce=>{Ce&&(Ce.checked=!1,Ce.disabled=!0)});
const Ae=get("enable-url-context");Ae&&(Ae.checked=!1,Ae.disabled=!0),[V,ee,X,re].forEach(Ce=>{Ce&&Ce.
classList.add("opacity-50","pointer-events-none")})}_&&(Ve&&Ve.classList.toggle("hidden",["glm-5.3-f\
lash","glm-5.3-flashx","glm-4.6v","glm-4.6v-flashx","glm-4.6v-flash","glm-4.5v"].includes(y)),[D,he].
forEach(Ae=>{Ae&&(Ae.checked=!1,Ae.disabled=!0)}),[V,re].forEach(Ae=>{Ae&&Ae.classList.add("opacity-\
50","pointer-events-none")})),applySarashinaToggleOptions(h,y,{searchChk:D,pyChk:he,searchCont:V,pyCont:re,
thinkOpts:L,thinkChk:M,reasonOpts:E,sysChk:ne,sysLbl:Q,vmi:Ve,setMode:P}),updateSarashinaTaskUi(h);const Wt=get(
"mask-btn");Wt&&(isGptImageModel()||isIdeogramObjectRemoval()||isNanoBanana3MaskEnabled()?Wt.classList.
remove("hidden"):(Wt.classList.add("hidden"),currentMaskImage=null,updateMaskPreview())),updateTtsUi(),
updateStsUi(),updateStsOptions(),d(),u(),m(),x(),b(),w(),k(),S(),C(),updateBatchUi(h);const rn=get("\
gemini-free-tier-container");if(rn){const Ae=typeof isGeminiApiModel=="function"&&isGeminiApiModel(h)&&
(typeof currentGeminiBackend!="function"||currentGeminiBackend()!=="vertex_ai");rn.classList.toggle(
"hidden",!Ae)}A(),O(),N(),purgeUnsupportedAttachments(!0),refreshMinimalOptionsIfOpen(),applyMcpPromptChipUi()}
l(j,"toggleOptionsForModel"),get("model-select")&&(get("model-select").addEventListener("change",U),
get("model-select").addEventListener("change",()=>schedulePromptTokenEstimate(!0))),bindPromptCacheControls(),
U(),minimalPromptMode?setMinimalPromptMode(!0):setCompactPromptMode(compactPromptMode,!0),renderWelcomeQuickStart();
const T=get("enable-canvas-mode");T&&(T.checked=canvasModeEnabled,T.addEventListener("change",()=>syncCanvasModeUi(
T.checked))),syncCanvasModeUi(canvasModeEnabled,{persist:!1,skipReset:!1});const I=get("enable-codin\
g-mode");I&&(I.checked=codingModeEnabled,I.addEventListener("change",()=>syncCodingModeUi(I.checked))),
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
marked.use=="function"&&window.marked.use({renderer:{code(f,h,y){const v=(h||"").match(/\S*/)[0];if(v===
"pyexec")return"";if(v==="chat_error")return buildChatErrorBubbleHtml(f||"");const _=f||"",L=(v||"").
toLowerCase();if(L==="mathsvg"){const Q=getRenderableSvgCode("mathsvg",_);return Q&&typeof window.buildMathSvgRenderHtml==
"function"?window.buildMathSvgRenderHtml(Q):""}if(L==="mathcalc"||L==="math_calc"||L==="math-calc"){
if(markdownOpenFenceBody!==null&&markdownOpenFenceBody.replace(/\s+/g,"")===_.replace(/\s+/g,""))return"";
if(window.MathCalc&&typeof window.MathCalc.renderHtml=="function"){const Q=window.MathCalc.renderHtml(
_);if(Q)return Q}}let E="";try{const Q=hljs.getLanguage(v)?v:"plaintext";activeStreamingBubbleId&&_.
length>2e4?E=escapeHtml(_):E=hljs.highlight(_,{language:Q}).value}catch{E=escapeHtml(_)}const M=encodeURIComponent(
_).replace(/'/g,"%27"),$=detectBlockedScriptsInCode(_),F=hashString(`${v||"TEXT"}
${_||""}`);let D="";if(canvasModeEnabled){const Q=String(canvasPreviewState.selectedKey||"")===F,he=Q?
"Canvas\u3067\u8868\u793A\u4E2D":"Canvas\u3067\u30D7\u30EC\u30D3\u30E5\u30FC\u3059\u308B";D=`<button\
 class="canvas-preview-btn${Q?" canvas-active":""}" data-code="${M}" data-code-key="${F}" data-canva\
s-lang="${escapeHtml(v||"txt")}" title="${he}" aria-label="${he}" aria-pressed="${Q?"true":"false"}"\
><i class="fas ${Q?"fa-layer-group":"fa-window-restore"}"></i></button>`}else if(isHtmlPreviewCandidate(
L,_)){const Q=$?"\u30BB\u30FC\u30D5\u30D7\u30EC\u30D3\u30E5\u30FC":"\u30D7\u30EC\u30D3\u30E5\u30FC";
D=`<button class="html-preview-btn" data-code="${M}" ${$?'data-suspicious="1"':""} title="${Q}" aria\
-label="${Q}"><i class="fas ${$?"fa-shield-halved":"fa-up-right-from-square"}"></i></button>`}const V=`\
<button class="download-btn" data-code="${M}" data-lang="${v||"txt"}" title="\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9" aria-label="\u30C0\u30A6\u30F3\
\u30ED\u30FC\u30C9"><i class="fas fa-download"></i></button>`,ee=L==="diff"?"":`<button class="codin\
g-target-btn" data-code="${M}" data-code-key="${F}" data-coding-lang="${escapeHtml(v||"text")}" aria\
-pressed="false" title="Coding Mode\u306E\u7DE8\u96C6\u5BFE\u8C61\u306B\u6307\u5B9A" aria-label="\u7DE8\u96C6\u5BFE\u8C61\u306B\u6307\u5B9A"><i class="fas fa-quote-right"></i>\
</button>`,Y=(v||"TEXT")+($?' <span class="suspicious-badge" title="polyfill.io \u306A\u3069\u306E\u5371\u967A\u30B9\u30AF\u30EA\u30D7\u30C8URL\u3092\u691C\u51FA\u3057\u307E\u3057\u305F\
">\u26A0</span>':""),X=getRenderableSvgCode(L,_);return`${X?buildSvgCodeRenderHtml(X,F):""}<div clas\
s="code-wrapper collapsed" data-collapsed="true" data-code-key="${F}"><div class="code-header"><span\
 class="code-lang">${Y}</span><div class="code-actions"><button class="code-toggle" aria-expanded="f\
alse" title="\u5C55\u958B" aria-label="\u5C55\u958B"><i class="fas fa-chevron-down"></i></button>${ee}${D}${V}\
<button class="copy-btn" data-code="${M}" title="\u30B3\u30D4\u30FC" aria-label="\u30B3\u30D4\u30FC"><i class="fas fa-copy"></i></\
button></div></div><div class="code-body"><pre><code class="hljs language-${v}">${E}</code></pre></d\
iv></div>`},link(f,h,y){return`<a href="${f}" title="${h||""}" target="_blank">${y}</a>`},image(f,h,y){
return buildChatImageHtml(f,{alt:y,title:h})}},breaks:!0,gfm:!0}),threadObserver=new IntersectionObserver(
f=>{f[0].isIntersecting&&hasMoreThreads&&loadThreads(!0)},{root:get("thread-list"),threshold:.1}),threadObserver.
observe(get("scroll-sentinel")),initLowBandwidthMode(),checkVersion(),(Di=get("version-update-dismis\
s"))==null||Di.addEventListener("click",()=>{const f=localStorage.getItem("app_version")||"";f&&localStorage.
setItem("version_notified",f),hideModal("version-update-modal")});const H=get("version-update-clear-\
cache");if(H&&(H.checked=!!(window.CHAT_CONFIG&&window.CHAT_CONFIG.clearCacheOnVersionUpdate),H.addEventListener(
"change",()=>{versionUpdateCachePreferenceSavePromise=saveVersionUpdateCachePreference(H.checked)})),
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
ionTime"),R=l(f=>{const h=Array.isArray(f)?f:[],y=get("passkey-list"),v=get("passkey-count");if(v&&(v.
innerText=String(h.length)),!!y){if(!h.length){y.innerHTML='<div class="text-[11px] text-gray-500">\u767B\
\u9332\u6E08\u307F\u306E\u30D1\u30B9\u30AD\u30FC\u306F\u3042\u308A\u307E\u305B\u3093\u3002</div>';return}
y.innerHTML="",h.forEach((_,L)=>{const E=_&&_.id?String(_.id):"",M=document.createElement("div");M.className=
"bg-gray-800/60 border border-gray-700 rounded p-2 flex items-center justify-between gap-2";const $=document.
createElement("div");$.className="min-w-0";const F=document.createElement("div");F.className="text-x\
s text-gray-200 truncate",F.innerText=_&&_.name?String(_.name):`Security Key ${L+1}`;const D=document.
createElement("div");D.className="text-[10px] text-gray-500 mt-1",D.innerText=_&&_.created_at?`\u767B\u9332\u65E5\u6642:\
 ${q(_.created_at)}`:"\u767B\u9332\u65E5\u6642: \u4E0D\u660E",$.appendChild(F),$.appendChild(D),M.appendChild(
$);const V=document.createElement("button");V.type="button",V.className="bg-red-700 hover:bg-red-600\
 text-white px-2 py-1 rounded text-[10px] font-bold btn-hover shrink-0",V.innerText="\u524A\u9664",V.
disabled=!E,E&&(V.onclick=()=>window.removeWebAuthnCredential(E)),M.appendChild(V),y.appendChild(M)})}},
"renderPasskeyList"),G=l(f=>{const h=get("session-list");if(h){if(!f||!f.length){h.innerHTML='<div c\
lass="text-xs text-gray-500">\u30A2\u30AF\u30C6\u30A3\u30D6\u306A\u30BB\u30C3\u30B7\u30E7\u30F3\u306F\u3042\u308A\u307E\u305B\u3093\u3002</div>';
return}h.innerHTML=f.map(y=>{const v=y.is_current?'<span class="text-[10px] bg-blue-600 text-white p\
x-1.5 py-0.5 rounded">\u73FE\u5728</span>':"",_=y.is_revoked?'<span class="text-[10px] bg-gray-700 t\
ext-gray-300 px-1.5 py-0.5 rounded">\u5931\u52B9</span>':"",L=!y.is_current&&!y.is_revoked?`<button \
data-session-id="${escapeHtml(y.id)}" class="session-revoke-btn bg-gray-700 hover:bg-gray-600 text-w\
hite px-3 py-1 rounded text-[11px] font-bold btn-hover">\u30ED\u30B0\u30A2\u30A6\u30C8</button>`:"",
E=(y.user_agent||"Unknown").slice(0,120),M=y.ip_address||"Unknown";return`<div class="ui-enter-item \
bg-gray-800/60 border border-gray-700 rounded p-3 flex items-center justify-between gap-3"><div clas\
s="min-w-0"><div class="flex items-center gap-2 mb-1">${v}${_}<div class="text-xs text-gray-200">${escapeHtml(
M)}</div></div><div class="text-[11px] text-gray-400 truncate">${escapeHtml(E)}</div><div class="tex\
t-[10px] text-gray-500 mt-1">\u6700\u7D42\u30A2\u30AF\u30BB\u30B9: ${escapeHtml(q(y.last_seen_at))} \
/ \u4F5C\u6210: ${escapeHtml(q(y.created_at))}</div></div>${L}</div>`}).join(""),h.querySelectorAll(
".session-revoke-btn").forEach(y=>{y.onclick=async()=>{const v=y.getAttribute("data-session-id");if(!v||
!confirm("\u3053\u306E\u30BB\u30C3\u30B7\u30E7\u30F3\u3092\u30ED\u30B0\u30A2\u30A6\u30C8\u3057\u307E\u3059\u304B\uFF1F"))
return;const _=await apiFetch("/api/sessions/revoke",{method:"POST",headers:{"Content-Type":"applica\
tion/json"},body:JSON.stringify({id:v})});let L={};try{L=await _.json()}catch{}if(_.ok){if(L.logged_out){
location.href="/login";return}await J()}else showToast(L&&L.error||"\u30ED\u30B0\u30A2\u30A6\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}})}},"renderSessions"),J=l(async()=>{const f=get("session-list");f&&(f.innerHTML='<div c\
lass="text-xs text-gray-500">\u8AAD\u307F\u8FBC\u307F\u4E2D...</div>');const h=await apiFetch("/api/\
sessions");let y={};try{y=await h.json()}catch{}if(!h.ok){if(y&&y.error==="session_revoked"){location.
href="/login";return}f&&(f.innerHTML='<div class="text-xs text-red-400">\u30BB\u30C3\u30B7\u30E7\u30F3\u306E\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002</div>');
return}const v=(y.sessions||[]).filter(_=>!_.is_revoked);G(v)},"loadSessions"),W=l(()=>{const f=get(
"session-refresh-btn");f&&(f.onclick=()=>J());const h=get("session-revoke-others-btn");h&&(h.onclick=
async()=>{if(!confirm("\u73FE\u5728\u306E\u7AEF\u672B\u4EE5\u5916\u3092\u30ED\u30B0\u30A2\u30A6\u30C8\u3057\u307E\u3059\u304B\uFF1F"))
return;(await apiFetch("/api/sessions/revoke_others",{method:"POST"})).ok?await J():showToast("\u64CD\u4F5C\u306B\u5931\u6557\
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
bindUploadButton(),bindThinkingEffortSync(),bindMinimalOptionsEvents();const K=get("vision-model-cha\
nge-btn");K&&(K.onclick=()=>_openVisionModelSelector());const ae=get("compression-format-only");ae&&
(ae.onchange=()=>{const f=ae.checked,h=get("compression-max-size"),y=get("compression-max-dim");h&&(h.
disabled=f),y&&(y.disabled=f);const v=get("compression-size-wrap"),_=get("compression-dim-wrap");v&&
(v.style.opacity=f?"0.4":"1"),_&&(_.style.opacity=f?"0.4":"1")});const Z=l(()=>{const f=get("enable-\
temporary-chat");!f||f.dataset.bound==="1"||(f.dataset.bound="1",f.checked=!!temporaryChatEnabled,f.
onchange=async()=>{const h=temporaryChatEnabled;await applyTemporaryChatSetting(f.checked)||(setTemporaryChatUiState(
h),ensureTemporaryChatHeartbeat(!1))})},"bindTemporaryChatToggle");Z(),document.addEventListener("vi\
sibilitychange",()=>{document.visibilityState==="visible"&&ensureTemporaryChatHeartbeat(!0)}),window.
addEventListener("focus",()=>{ensureTemporaryChatHeartbeat(!0)}),window.addEventListener("beforeunlo\
ad",()=>{stopTemporaryChatHeartbeat(),stopCameraCaptureStream()});const ie=get("storage-usage-refres\
h");ie&&(ie.onclick=()=>loadStorageUsage());let le=null;const xe=l(()=>{const f=new Uint8Array(16);return window.
crypto.getRandomValues(f),Array.from(f,h=>h.toString(16).padStart(2,"0")).join("")},"createAccountTr\
ansferId"),fe=l((f={})=>{const h=get("account-transfer-progress"),y=get("account-transfer-progress-b\
ar"),v=get("account-transfer-progress-percent"),_=get("account-transfer-progress-text"),L=get("accou\
nt-transfer-progress-detail"),E=Math.max(0,Math.min(100,Number(f.progress)||0));if(h&&h.classList.remove(
"hidden"),y&&(y.style.width=`${E}%`),v&&(v.textContent=`${Math.round(E)}%`),_&&(_.textContent=f.message||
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
completed:"\u5B8C\u4E86",failed:"\u5931\u6557"};L.textContent=$[f.phase]||"\u51E6\u7406\u72B6\u6CC1\u3092\u78BA\u8A8D\u3057\u3066\u3044\u307E\u3059\u3002"}
const M=get("account-transfer-cancel-btn");M&&M.classList.toggle("hidden",["ready","completed","fail\
ed","cancelled","expired"].includes(f.phase))},"renderAccountTransferProgress"),ue=l(f=>{je&&(je.disabled=
!!f);const h=get("account-import-btn");h&&(h.disabled=!!f);const y=get("account-transfer-cancel-btn");
y&&(y.disabled=!f)},"setAccountTransferControls"),oe=l((f={})=>{const h=get("account-export-ready"),
y=get("account-export-ready-text"),v=get("account-export-expiry"),_=get("account-export-download-btn"),
L=!!(f.available&&f.download_url);if(h&&h.classList.toggle("hidden",!L),!L){_&&_.removeAttribute("hr\
ef");return}const E=Math.max(0,Number(f.size_bytes)||0),M=E>=1024*1024*1024?`${(E/(1024*1024*1024)).
toFixed(2)} GB`:`${(E/(1024*1024)).toFixed(1)} MB`;if(y){const $=Number(f.unreadable_count)>0?`\uFF08\u8AAD\u53D6\u4E0D\u80FD\
 ${Number(f.unreadable_count)}\u4EF6\u3092\u5FA9\u65E7\u7528\u3068\u3057\u3066\u53CE\u9332\uFF09`:"";
y.textContent=`\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8ZIP\u3092\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9\u3067\u304D\u307E\u3059\uFF1A${M}${$}`}
if(v){const $=f.expires_at?new Date(f.expires_at):null;v.textContent=$&&!Number.isNaN($.getTime())?`\
\u4FDD\u5B58\u671F\u9650\uFF1A${$.toLocaleString()}\uFF08\u671F\u9650\u5F8C\u306B\u81EA\u52D5\u524A\u9664\uFF09`:
"\u5B8C\u6210\u304B\u30891\u6642\u9593\u5F8C\u306B\u81EA\u52D5\u524A\u9664\u3055\u308C\u307E\u3059\u3002"}
_&&(_.href=f.download_url)},"renderAccountExportAvailability"),ge=l(async f=>{for(;le===f&&!f.stopped;){
try{const h=await apiFetch(`/api/account/transfer/${f.id}`,manualSpinnerRequestOptions({cache:"no-st\
ore"})),y=await h.json().catch(()=>({}));if(h.ok&&(y.state!=="pending"&&fe(y),["ready","completed","\
failed","cancelled","expired"].includes(y.state)))return y}catch{}await new Promise(h=>setTimeout(h,
700))}return null},"pollAccountTransfer"),ye=l((f,h,y=!0)=>{h&&(fe(h),oe(h),y&&h.state==="ready"?showToast(
h.message||"\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8ZIP\u306E\u6E96\u5099\u304C\u5B8C\u4E86\u3057\u307E\u3057\u305F",
Number(h.unreadable_count)>0?"warning":"success",Number(h.unreadable_count)>0):y&&h.state==="failed"&&
showToast(h.message||"\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0),He(f))},"handleFinishedAccountExport"),me=l(async()=>{try{const f=await apiFetch("/api/a\
ccount/export/latest",manualSpinnerRequestOptions({cache:"no-store"})),h=await f.json().catch(()=>({}));
if(!f.ok)return;if(oe(h),h.state==="ready"){fe(h);return}if(["failed","cancelled","expired"].includes(
h.state)){fe(h);return}if(!["queued","running","cancelling"].includes(h.state)||!h.job_id||le&&le.id===
h.job_id||le)return;const y={id:h.job_id,type:"export",stopped:!1,restored:!0};le=y,ue(!0),fe(h);const v=await ge(
y);v&&ye(y,v,!0)}catch{}},"refreshLatestAccountExport"),He=l(f=>{le===f&&(le=null),f.stopped=!0,ue(!1)},
"finishAccountTransfer"),Be=get("account-transfer-cancel-btn");Be&&(Be.onclick=async()=>{const f=le;
if(!(!f||f.stopped)){f.cancelRequested=!0,Be.disabled=!0,fe({progress:0,phase:"cancelling",message:"\
\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u3066\u3044\u307E\u3059"});try{await apiFetch(`/api/account/tra\
nsfer/${f.id}/cancel`,manualSpinnerRequestOptions({method:"POST"}))}catch{}f.controller&&f.controller.
abort(),fe({progress:0,phase:"cancelled",message:"\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F"}),
f.type==="export"&&oe({available:!1}),He(f),showToast("\u51E6\u7406\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F",
"info")}});const je=get("account-export-btn");je&&(je.onclick=async()=>{if(le)return;const f={id:xe(),
type:"export",stopped:!1};le=f,ue(!0),oe({available:!1}),fe({progress:0,phase:"queued",message:"\u30A8\u30AF\u30B9\u30DD\
\u30FC\u30C8\u3092\u53D7\u3051\u4ED8\u3051\u3066\u3044\u307E\u3059"});try{const h=await apiFetch("/a\
pi/account/export",manualSpinnerRequestOptions({method:"POST",headers:{"Content-Type":"application/j\
son"},body:JSON.stringify({job_id:f.id}),keepalive:!0})),y=await h.json().catch(()=>({}));if(h.status===
409&&y.error==="export_in_progress"&&y.job_id)f.id=y.job_id;else if(!h.ok)throw new Error(y.error===
"rate_limit"?"\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8\u56DE\u6570\u306E\u4E0A\u9650\u306B\u9054\u3057\u307E\u3057\u305F":
y.error||"\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8\u3092\u958B\u59CB\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F");
fe({progress:0,phase:"queued",message:"\u30D0\u30C3\u30AF\u30B0\u30E9\u30A6\u30F3\u30C9\u3067\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8\u3057\u3066\u3044\u307E\u3059"});
const v=await ge(f);!f.cancelRequested&&v&&ye(f,v,!0)}catch(h){const y=h&&h.message?h.message:"\u30A8\u30AF\u30B9\u30DD\u30FC\
\u30C8\u3092\u958B\u59CB\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F";fe({progress:0,phase:"fail\
ed",message:y}),showToast(y,"error",!0),He(f)}});const Ue=get("account-export-download-btn");Ue&&Ue.
addEventListener("click",async f=>{const h=Ue.getAttribute("href");if(!(!h||h==="#")){f.preventDefault();
try{const y=await apiFetch("/api/account/export/latest",manualSpinnerRequestOptions({cache:"no-store"})),
v=await y.json().catch(()=>({}));y.ok&&v.available&&v.download_url?(Ue.href=v.download_url,window.location.
assign(v.download_url)):(oe(v),fe(v),showToast("\u30A8\u30AF\u30B9\u30DD\u30FC\u30C8ZIP\u3092\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9\u3067\u304D\u307E\u305B\u3093\u3002\u6700\u65B0\u306E\u72B6\u614B\u3092\u78BA\u8A8D\u3057\u3066\u304F\u3060\u3055\u3044\u3002",
"warning",!0),me())}catch{window.location.assign(h)}}}),ue(!1),me();const ce=get("import-files-grid"),
ke=get("import-files-info"),Ne=get("import-files-summary"),Je=l(f=>{const h=Math.max(0,Number(f)||0);
return h>=1024*1024*1024?`${(h/(1024*1024*1024)).toFixed(2)} GB`:h>=1024*1024?`${(h/(1024*1024)).toFixed(
1)} MB`:h>=1024?`${Math.round(h/1024)} KB`:`${h} B`},"importFormatBytes");let Me=null;const pe=l(()=>{
if(!Me)return;const f=Me.files,h=Me.selection;let y=0;f.forEach(L=>{h.has(L.archive_path)&&(y+=Number(
L.size_bytes)||0)});const v=Number(Me.available_bytes)||0,_=y>v;Ne&&(Ne.textContent=`\u9078\u629E\u4E2D: ${Je(
y)} / \u5229\u7528\u53EF\u80FD: ${Je(v)}${_?" \uFF08\u5BB9\u91CF\u8D85\u904E\uFF09":""}`,Ne.classList.
toggle("text-red-300",_)),ke&&(ke.textContent=`${f.length} files`)},"updateImportFileSelectionUi"),ht=l(
()=>{if(!ce||!Me)return;ce.innerHTML="";const f=Me.files;if(!f.length){ce.innerHTML='<div class="tex\
t-xs text-gray-500">\u30A4\u30F3\u30DD\u30FC\u30C8\u53EF\u80FD\u306A\u30D5\u30A1\u30A4\u30EB\u304C\u3042\u308A\u307E\u305B\u3093\u3002</div>',
pe();return}f.forEach(h=>{const y=document.createElement("label"),v=Me.selection.has(h.archive_path);
y.className=`relative bg-gray-800 border rounded flex items-center gap-2 p-2 cursor-pointer transiti\
on hover:border-blue-500 ${v?"border-blue-500":"border-gray-600"}`,y.innerHTML=`<input type="checkbo\
x" class="import-file-check accent-blue-500 w-4 h-4 shrink-0"${v?" checked":""}><div class="min-w-0 \
flex-1"><div class="text-xs text-gray-200 truncate" title="${escapeHtml(h.display_name)}">${escapeHtml(
h.display_name)}</div><div class="text-[10px] text-gray-500">${Je(h.size_bytes)}</div></div>`;const _=y.
querySelector(".import-file-check");_.addEventListener("change",()=>{_.checked?Me.selection.add(h.archive_path):
Me.selection.delete(h.archive_path),y.classList.toggle("border-blue-500",_.checked),y.classList.toggle(
"border-gray-600",!_.checked),pe()}),ce.appendChild(y)}),pe()},"renderImportFileItems"),Ze=l(f=>new Promise(
h=>{if(Me={files:f.files||[],selection:new Set((f.files||[]).map(y=>y.archive_path)),available_bytes:f.
available_bytes,resolve:h},ht(),!get("import-files-modal")){h(null);return}showModal("import-files-m\
odal")}),"showImportFileSelection"),yt=l(f=>{if(hideModal("import-files-modal"),Me){const h=Me.resolve;
Me=null,h(f)}},"closeImportFileSelection"),Et=get("import-files-close");Et&&(Et.onclick=()=>yt(null));
const qe=get("import-files-cancel");qe&&(qe.onclick=()=>yt(null));const rt=get("import-files-confirm");
rt&&(rt.onclick=()=>{if(!Me)return;const f=Array.from(Me.selection);yt(f.length?f.join(","):"__none_\
_")});const et=get("import-files-select-all");et&&(et.onclick=()=>{Me&&(Me.files.forEach(f=>Me.selection.
add(f.archive_path)),ht())});const $t=get("import-files-none");$t&&($t.onclick=()=>{Me&&(Me.selection.
clear(),ht())});const Dt={system_prompt:"\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8",system_prompt_enabled:"\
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
It=l(f=>{if(f===!0)return"ON";if(f===!1)return"OFF";if(f==null||f==="")return"\u672A\u8A2D\u5B9A";const h=String(
f);return h.length>60?h.slice(0,60)+"\u2026":h},"formatAccountSettingValue");let We=null;const gt=l(
f=>{if(We){const h=We;We=null,hideModal("settings-confirmation-modal"),h(f)}},"resolveSettingsImport\
Confirmation"),Ge=l(f=>new Promise(h=>{if(!get("settings-confirmation-modal")){h(!0);return}We=h;const v=Array.
isArray(f&&f.settings_changes)?f.settings_changes:[],_=get("settings-confirmation-list");_&&(v.length?
_.innerHTML=v.map(E=>{const M=Dt[E.field]||E.field,$=It(E.current),F=It(E.incoming);return`<div clas\
s="rounded border border-gray-700 bg-gray-800/60 p-2">
                                <div class="text-xs font-bold text-gray-100">${escapeHtml(M)}</div>
                                <div class="text-[11px] text-gray-400 mt-1">\u73FE\u5728: ${escapeHtml(
$)}</div>
                                <div class="text-[11px] text-emerald-300">\u2192 ${escapeHtml(F)}</d\
iv>
                            </div>`}).join(""):_.innerHTML='<div class="text-xs text-gray-400">\u5909\u66F4\u3055\u308C\u308B\
\u8A2D\u5B9A\u306F\u3042\u308A\u307E\u305B\u3093\u3067\u3057\u305F\u3002</div>');const L=get("settin\
gs-confirmation-count");L&&(L.textContent=`${v.length}\u4EF6\u306E\u8A2D\u5B9A\u304C\u5909\u66F4\u3055\u308C\u307E\u3059`),
showModal("settings-confirmation-modal")}),"showSettingsImportConfirmation"),vt=get("settings-confir\
mation-modal");vt&&vt.addEventListener("click",f=>{f.target===vt&&gt(!1)});const lt=get("settings-co\
nfirmation-close");lt&&(lt.onclick=()=>gt(!1));const pt=get("settings-confirmation-cancel");pt&&(pt.
onclick=()=>gt(!1));const jt=get("settings-confirmation-confirm");jt&&(jt.onclick=()=>gt(!0));const Xt=get(
"account-import-btn"),Ot=get("account-import-inplace"),Nt=get("account-import-inplace-warning");if(Ot&&
Nt){const f=l(()=>Nt.classList.toggle("hidden",!Ot.checked),"syncInplaceWarn");Ot.addEventListener("\
change",f),f()}Xt&&(Xt.onclick=async()=>{const f=get("account-import-file"),h=f&&f.files?f.files[0]:
null,y=get("account-import-categories"),v=y?Array.from(y.querySelectorAll('input[type="checkbox"]:ch\
ecked')).map(Y=>Y.value):[],_=get("account-import-inplace"),L=!!(_&&_.checked),E=get("account-import\
-settings-bypass"),M=!!(E&&E.checked);let $=!1;if(!h){showToast("\u30A4\u30F3\u30DD\u30FC\u30C8\u3059\u308BZIP\u30D5\u30A1\u30A4\u30EB\u3092\u9078\u629E\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}if(!v.length){showToast("\u30A4\u30F3\u30DD\u30FC\u30C8\u3059\u308B\u30C7\u30FC\u30BF\u30921\u3064\u4EE5\u4E0A\u9078\u629E\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}const F=y?Array.from(y.querySelectorAll('input[type="checkbox"]:checked')).map(Y=>(Y.
closest("label")&&Y.closest("label").textContent||Y.value).trim()):v;if(!confirm(`\u6B21\u306E\u30C7\u30FC\u30BF\u3092\u30A4\u30F3\u30DD\u30FC\u30C8\u3057\u307E\u3059\u3002\u65E2\u5B58\u30C7\
\u30FC\u30BF\u306F\u524A\u9664\u3055\u308C\u307E\u305B\u3093\u3002\u3059\u3067\u306B\u540C\u3058\u5185\u5BB9\u306E\u30C7\u30FC\u30BF\u304C\u3042\u308B\u5834\u5408\u306F\u30B9\u30AD\u30C3\u30D7\u3055\u308C\u307E\u3059\u3002

${F.join("\u3001")}${L?`
\u203B\u300C\u5143\u306E\u5834\u6240\u3078\u5FA9\u5143\u300D: \u3053\u306E\u30A2\u30AB\u30A6\u30F3\u30C8\u306E\u540C\u540D\u30D5\u30A1\u30A4\u30EB\u3092\u4E0A\u66F8\u304D\u3057\u307E\u3059`:
""}

\u7D9A\u884C\u3057\u307E\u3059\u304B\uFF1F`))return;const D={id:xe(),type:"import",stopped:!1,controller:new AbortController};
le=D,ue(!0),fe({progress:0,phase:"uploading",message:"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u3092\u6E96\u5099\u3057\u3066\u3044\u307E\u3059"});
const V=get("account-import-result");let ee=Promise.resolve(null);try{const X=Math.max(1,Math.ceil(h.
size/10485760)),ne=await apiFetch("/api/account/import/upload/start",manualSpinnerRequestOptions({method:"\
POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({size:h.size}),signal:D.controller.
signal})),Q=await ne.json().catch(()=>({}));if(!ne.ok)throw new Error(Q.error||"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u3092\u958B\u59CB\u3067\u304D\u307E\u305B\u3093");
D.uploadId=Q.upload_id;const he=Q.chunk_size||10485760;let re=0,be=0;const ve=l(async()=>{for(;;){const $e=be++;
if($e>=X)return;const _e=h.slice($e*he,Math.min(h.size,($e+1)*he)),Ve=new FormData;Ve.append("chunk",
_e,h.name),Ve.append("index",String($e));const ct=await apiFetch(`/api/account/import/upload/${encodeURIComponent(
D.uploadId)}/chunk`,manualSpinnerRequestOptions({method:"POST",body:Ve,signal:D.controller.signal})),
Pt=await ct.json().catch(()=>({}));if(!ct.ok)throw new Error(Pt.error||"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
re++,fe({progress:Math.min(35,Math.round(re/X*35)),phase:"uploading",message:`ZIP\u3092\u4E26\u5217\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u3057\u3066\u3044\u307E\u3059\uFF08${re}\
/${X}\uFF09`}),window.ConnectionMonitor&&window.ConnectionMonitor.reportActivity()}},"uploadWorker");
let Ie=!1;window.ConnectionMonitor&&(window.ConnectionMonitor.operationStarted(),Ie=!0);try{await Promise.
all([ve(),ve(),ve()]);const $e=await apiFetch(`/api/account/import/upload/${encodeURIComponent(D.uploadId)}\
/complete`,manualSpinnerRequestOptions({method:"POST",signal:D.controller.signal})),_e=await $e.json().
catch(()=>({}));if(!$e.ok)throw new Error(_e.error||"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u3092\u5B8C\u4E86\u3067\u304D\u307E\u305B\u3093");
fe({progress:35,phase:"validating",message:"ZIP\u3092\u691C\u8A3C\u3057\u3066\u3044\u307E\u3059"})}finally{
Ie&&window.ConnectionMonitor&&window.ConnectionMonitor.operationEnded()}let Ye="",tt=!1,at=0;const Ct=l(
async()=>{let $e=!1;const _e=l(()=>{$e||($e=!0,setTimeout(()=>{location.reload()},1100))},"scheduleR\
eload");try{const Ve=await apiFetch(CHAT_CONFIG.urls.handleSettingsQuery,{cache:"no-store"}),ct=await Ve.
json().catch(()=>null);if(!Ve.ok||!ct){_e();return}cacheUserSettings(ct);const Pt=get("settings-moda\
l");if(Pt&&Pt.classList.contains("modal-open"))try{tn(ct)}catch{}ct.theme_color&&applyThemeColor(ct.
theme_color,!0),Object.prototype.hasOwnProperty.call(ct,"minimal_prompt_mode")&&ct.minimal_prompt_mode?
setMinimalPromptMode(!0):Object.prototype.hasOwnProperty.call(ct,"compact_prompt_mode")&&setCompactPromptMode(
!!ct.compact_prompt_mode)}catch{}_e()},"refreshSettingsFormAfterImport"),Ut=l($e=>{const _e=$e&&$e.message||
"\u30A4\u30F3\u30DD\u30FC\u30C8\u304C\u5B8C\u4E86\u3057\u307E\u3057\u305F";V&&(V.textContent=`\u5B8C\u4E86: ${_e}`,
V.classList.remove("hidden","text-red-300"),V.classList.add("text-emerald-300")),fe({progress:100,phase:"\
completed",message:_e}),showToast("\u9078\u629E\u3057\u305F\u30A2\u30AB\u30A6\u30F3\u30C8\u30C7\u30FC\u30BF\u3092\u30A4\u30F3\u30DD\u30FC\u30C8\u3057\u307E\u3057\u305F",
"success"),v.includes("chats")&&loadThreads(),v.includes("skills")&&loadSkills(),v.includes("project\
s")&&typeof window.loadProjects=="function"&&window.loadProjects(),v.includes("files")&&loadStorageUsage(),
(v.includes("settings")||v.includes("api_credentials"))&&Ct()},"finishImportSuccess"),Ft=l(async()=>{
try{const _e=await(await apiFetch(`/api/account/transfer/${D.id}`,manualSpinnerRequestOptions({cache:"\
no-store"}))).json().catch(()=>null);return _e&&_e.state?_e:null}catch{return null}},"fetchImportSta\
tus"),Gt=l(async()=>{const $e=await Ft();if(!$e)return{status:"unknown"};if($e.state==="completed")return Ut(
$e),{status:"done"};if(["failed","cancelled","expired"].includes($e.state))throw new Error($e.message||
"\u30A4\u30F3\u30DD\u30FC\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F");if($e.state==="needs_sel\
ection"&&Array.isArray($e.files)){const _e=await Ze({files:$e.files,available_bytes:$e.available_bytes});
return _e===null?(fe({progress:0,phase:"cancelled",message:"\u30D5\u30A1\u30A4\u30EB\u9078\u629E\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F"}),
D.uploadId&&apiFetch(`/api/account/import/upload/${encodeURIComponent(D.uploadId)}`,manualSpinnerRequestOptions(
{method:"DELETE"})).catch(()=>null),{status:"cancelled"}):(Ye=_e,{status:"reselect"})}if($e.state===
"needs_settings_confirmation"&&Array.isArray($e.settings_changes))return await Ge({settings_changes:$e.
settings_changes})?($=!0,{status:"reselect"}):(fe({progress:0,phase:"cancelled",message:"\u8A2D\u5B9A\u306E\u30A4\u30F3\u30DD\u30FC\u30C8\u3092\u30AD\u30E3\
\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F"}),D.uploadId&&apiFetch(`/api/account/import/upload/${encodeURIComponent(
D.uploadId)}`,manualSpinnerRequestOptions({method:"DELETE"})).catch(()=>null),{status:"cancelled"});
if($e.state==="running"){const _e=await Promise.race([ee.catch(()=>null),new Promise(Ve=>setTimeout(
()=>Ve(null),6e4))]);if(_e&&_e.state==="completed")return Ut(_e),{status:"done"};throw _e&&["failed",
"cancelled","expired"].includes(_e.state)?new Error(_e.message||"\u30A4\u30F3\u30DD\u30FC\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F"):
new Error("\u30A4\u30F3\u30DD\u30FC\u30C8\u51E6\u7406\u304C\u30B5\u30FC\u30D0\u30FC\u5074\u3067\u7D99\u7D9A\u4E2D\u3067\u3059\u3002\u3057\u3070\u3089\u304F\u3057\u3066\u304B\u3089\u30DA\u30FC\u30B8\u3092\u518D\u8AAD\u307F\u8FBC\u307F\u3057\u3066\u78BA\u8A8D\u3057\u3066\u304F\u3060\u3055\u3044")}
return{status:"unknown"}},"settleUnreadableImport");for(;!tt;){D.stopped=!0,await ee.catch(()=>null),
D.stopped=!1,ee=ge(D);let $e;try{$e=await apiFetch("/api/account/import",manualSpinnerRequestOptions(
{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({upload_id:D.uploadId,
categories:v.join(","),job_id:D.id,selected_files:Ye,restore_inplace:L,confirm_settings:$||M}),signal:D.
controller.signal}))}catch(Ce){if(D.cancelRequested||Ce&&Ce.name==="AbortError")throw Ce;const ot=await Gt();
if(ot.status==="done"){tt=!0;break}if(ot.status==="cancelled")return;if(ot.status==="reselect")continue;
if(at<2){at++;continue}throw new Error("\u30A4\u30F3\u30DD\u30FC\u30C8\u5FDC\u7B54\u3092\u53D6\u5F97\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\u3002\u901A\u4FE1\u74B0\u5883\u3092\u3054\u78BA\u8A8D\u306E\u3046\u3048\u3001\u3082\u3046\u4E00\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044")}
let _e=null;try{_e=await $e.json()}catch{_e=null}if(_e===null){const Ce=await Gt();if(Ce.status==="d\
one"){tt=!0;break}if(Ce.status==="cancelled")return;if(Ce.status==="reselect")continue;if($e.ok)throw new Error(
"\u30A4\u30F3\u30DD\u30FC\u30C8\u7D50\u679C\u3092\u78BA\u8A8D\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\u3002\u30DA\u30FC\u30B8\u3092\u518D\u8AAD\u307F\u8FBC\u307F\u3057\u3066\u78BA\u8A8D\u3057\u3066\u304F\u3060\u3055\u3044");
if(at<2){at++;continue}throw new Error("\u30A4\u30F3\u30DD\u30FC\u30C8\u5FDC\u7B54\u3092\u53D6\u5F97\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\u3002\u901A\u4FE1\u74B0\u5883\u3092\u3054\u78BA\u8A8D\u306E\u3046\u3048\u3001\u3082\u3046\u4E00\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044")}
if(!$e.ok&&_e.error==="storage_limit_files"&&_e.files){const Ce=await Ze(_e);if(Ce===null){fe({progress:0,
phase:"cancelled",message:"\u30D5\u30A1\u30A4\u30EB\u9078\u629E\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F"}),
D.uploadId&&apiFetch(`/api/account/import/upload/${encodeURIComponent(D.uploadId)}`,manualSpinnerRequestOptions(
{method:"DELETE"})).catch(()=>null);return}Ye=Ce;continue}if(_e&&_e.status==="settings_confirmation"&&
Array.isArray(_e.settings_changes)){if(!await Ge(_e)){fe({progress:0,phase:"cancelled",message:"\u8A2D\u5B9A\u306E\u30A4\
\u30F3\u30DD\u30FC\u30C8\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F"}),D.uploadId&&
apiFetch(`/api/account/import/upload/${encodeURIComponent(D.uploadId)}`,manualSpinnerRequestOptions(
{method:"DELETE"})).catch(()=>null);return}$=!0;continue}if(!$e.ok)throw new Error(_e.error||"\u30A4\u30F3\u30DD\u30FC\u30C8\u306B\
\u5931\u6557\u3057\u307E\u3057\u305F");const Ve=_e.imported||{},ct=[`\u8A2D\u5B9A ${Ve.settings||0}\u4EF6`,
`API\u8A8D\u8A3C ${Ve.api_credentials||0}\u4EF6`,`\u30C1\u30E3\u30C3\u30C8 ${Ve.chats||0}\u4EF6`,`Sk\
ill ${Ve.skills||0}\u4EF6`,`\u30D5\u30A1\u30A4\u30EB ${Ve.files||0}\u4EF6`,`\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF ${Ve.
feedback||0}\u4EF6`,`\u8A3A\u65AD\u30C7\u30FC\u30BF ${Ve.diagnostics||0}\u4EF6`].join(" / "),Pt=_e.duplicates||
{},Wt={chats:"\u30C1\u30E3\u30C3\u30C8",skills:"Skill",files:"\u30D5\u30A1\u30A4\u30EB",feedback:"\u30D5\u30A3\
\u30FC\u30C9\u30D0\u30C3\u30AF",diagnostics:"\u8A3A\u65AD\u30C7\u30FC\u30BF"},rn=[];for(const Ce of Object.
keys(Wt)){const ot=Number(Pt[Ce])||0;ot>0&&rn.push(`${Wt[Ce]} ${ot}\u4EF6`)}const Ae=rn.length?`\uFF08\u91CD\u8907\u3092\
\u30B9\u30AD\u30C3\u30D7: ${rn.join("\u3001")}\uFF09`:"";V&&(V.textContent=`\u5B8C\u4E86: ${ct}${Ae}`,
V.classList.remove("hidden","text-red-300"),V.classList.add("text-emerald-300")),fe({progress:100,phase:"\
completed",message:"\u30A4\u30F3\u30DD\u30FC\u30C8\u304C\u5B8C\u4E86\u3057\u307E\u3057\u305F"}),showToast(
"\u9078\u629E\u3057\u305F\u30A2\u30AB\u30A6\u30F3\u30C8\u30C7\u30FC\u30BF\u3092\u30A4\u30F3\u30DD\u30FC\u30C8\u3057\u307E\u3057\u305F",
"success"),v.includes("chats")&&loadThreads(),v.includes("skills")&&loadSkills(),v.includes("project\
s")&&typeof window.loadProjects=="function"&&window.loadProjects(),v.includes("files")&&loadStorageUsage(),
(v.includes("settings")||v.includes("api_credentials"))&&Ct(),tt=!0}}catch(Y){if(D.uploadId&&apiFetch(
`/api/account/import/upload/${encodeURIComponent(D.uploadId)}`,manualSpinnerRequestOptions({method:"\
DELETE"})).catch(()=>null),D.cancelRequested||Y&&Y.name==="AbortError")return;const X=Y&&Y.message?Y.
message:"",ne=X==="storage_limit_exceeded"?"\u30B9\u30C8\u30EC\u30FC\u30B8\u4E0A\u9650\u3092\u8D85\u3048\u308B\u305F\u3081\u30A4\u30F3\u30DD\u30FC\u30C8\u3067\u304D\u307E\u305B\u3093":
X||"\u30A4\u30F3\u30DD\u30FC\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F";fe({progress:0,phase:"\
failed",message:ne}),V&&(V.textContent=ne,V.classList.remove("hidden","text-emerald-300"),V.classList.
add("text-red-300")),showToast(ne,"error",!0)}finally{D.stopped=!0,await ee.catch(()=>null),He(D)}});
const Rt=get("account-dedupe-btn"),Bt=get("account-dedupe-result"),Ht=l((f,h=!1)=>{Bt&&(Bt.textContent=
f,Bt.classList.remove("hidden"),Bt.classList.toggle("text-red-300",!!h),Bt.classList.toggle("text-em\
erald-300",!h))},"showDedupeResult");Rt&&(Rt.onclick=async()=>{const f=l(async()=>{const h=await apiFetch(
"/api/account/dedupe/preview",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(
{})}),y=await h.json().catch(()=>null);if(!h.ok||!y)throw new Error(y&&y.error||"\u91CD\u8907\u30C7\u30FC\u30BF\u3092\u78BA\u8A8D\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F");
if(!y.has_duplicates){Ht("\u91CD\u8907\u30C7\u30FC\u30BF\u306F\u898B\u3064\u304B\u308A\u307E\u305B\u3093\u3067\u3057\u305F");
return}const v=[],_={chats:"\u30C1\u30E3\u30C3\u30C8",skills:"Skill",files:"\u30D5\u30A1\u30A4\u30EB",
feedback:"\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF",diagnostics:"\u8A3A\u65AD\u30C7\u30FC\u30BF"};
for(const D of["chats","skills","files","feedback","diagnostics"]){const V=Number(y.duplicates&&y.duplicates[D])||
0;V>0&&v.push(`${_[D]} ${V}\u4EF6`)}const L=Number(y.kept_referenced_files)>0?`
\u203B\u30C1\u30E3\u30C3\u30C8\u304B\u3089\u53C2\u7167\u3055\u308C\u3066\u3044\u308B\u305F\u3081\u3001\u30D5\u30A1\u30A4\u30EB ${y.
kept_referenced_files}\u4EF6\u306F\u524A\u9664\u305B\u305A\u6B8B\u3057\u307E\u3059\u3002`:"";if(!confirm(
`\u91CD\u8907\u30C7\u30FC\u30BF\u304C ${y.total}\u4EF6 \u898B\u3064\u304B\u308A\u307E\u3057\u305F\u3002

${v.join("\u3001")}${L}

\u540C\u3058\u5185\u5BB9\u306E\u30C7\u30FC\u30BF\u306F\u6700\u3082\u53E4\u30441\u4EF6\u3092\u6B8B\u3057\u3066\u524A\u9664\u3057\u307E\u3059\u3002\u7D9A\u884C\u3057\u307E\u3059\u304B\uFF1F`))
return;const E=await apiFetch("/api/account/dedupe/execute",{method:"POST",headers:{"Content-Type":"\
application/json"},body:JSON.stringify({})}),M=await E.json().catch(()=>null);if(!E.ok||!M)throw new Error(
M&&M.error||"\u91CD\u8907\u30C7\u30FC\u30BF\u306E\u4FEE\u5FA9\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
const $=[];for(const D of["chats","skills","files","feedback","diagnostics"]){const V=Number(M.removed&&
M.removed[D])||0;V>0&&$.push(`${_[D]} ${V}\u4EF6`)}const F=Number(M.kept_referenced_files)>0?`\uFF08\u53C2\u7167\u306E\u305F\u3081\
\u6B8B\u3057\u305F\u30D5\u30A1\u30A4\u30EB ${M.kept_referenced_files}\u4EF6\uFF09`:"";Ht(`\u91CD\u8907\u30C7\u30FC\u30BF\u3092\u4FEE\u5FA9\u3057\u307E\
\u3057\u305F: ${$.join("\u3001")||"0\u4EF6"}${F}`),loadThreads(),loadSkills(),loadStorageUsage()},"r\
un");if(!Rt.disabled){Rt.disabled=!0,Ht("\u91CD\u8907\u30C7\u30FC\u30BF\u3092\u78BA\u8A8D\u3057\u3066\u3044\u307E\u3059...");
try{await f()}catch(h){Ht(h&&h.message||"\u91CD\u8907\u30C7\u30FC\u30BF\u306E\u4FEE\u5FA9\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
!0)}finally{Rt.disabled=!1}}});const Yt=get("site-cache-usage-refresh");Yt&&(Yt.onclick=()=>loadSiteCacheUsage());
const Vt=get("clear-site-cache-btn");Vt&&(Vt.onclick=async()=>{confirm(`\u30B5\u30A4\u30C8\u30AD\u30E3\u30C3\u30B7\u30E5\u3092\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F
Cookie \u306F\u524A\u9664\u3055\u308C\u307E\u305B\u3093\u3002`)&&await clearSiteCacheAndReload(Vt)});
const kt=get("enc-scan-result"),te=l(async(f=null)=>{kt&&(kt.textContent="\u30B9\u30AD\u30E3\u30F3\u4E2D...");
let h="/api/encryption_scan";f&&(h+=`?thread_id=${encodeURIComponent(f)}`);try{const y=await apiFetch(
h,{cache:"no-store"}),v=await y.json();if(!y.ok){kt&&(kt.textContent=v.error||"\u5931\u6557\u3057\u307E\u3057\u305F");
return}const _=v.total||0,L=v.encrypted||0,E=v.unencrypted||0;let M=`Total: ${_} / Encrypted: ${L} /\
 Plain: ${E}`;if(v.samples&&v.samples.length){const $=v.samples.slice(0,8).map(F=>{const D=F.timestamp?
new Date(F.timestamp).toLocaleString():"";return`#${F.id} (${F.role||""}) ${D}`}).join(" / ");M+=`<d\
iv class="text-[10px] text-gray-400 mt-1">\u4F8B: ${$}</div>`}kt&&(kt.innerHTML=M)}catch{kt&&(kt.textContent=
"\u5931\u6557\u3057\u307E\u3057\u305F")}},"runEncScan"),we=get("enc-scan-all");we&&(we.onclick=()=>te(
null));const Re=get("enc-scan-thread");Re&&(Re.onclick=()=>currentThreadId?te(currentThreadId):showToast(
"\u30B9\u30EC\u30C3\u30C9\u304C\u3042\u308A\u307E\u305B\u3093","error",!0));const Oe=get("admin-enc-\
list");let Se=null,Fe=!1;const dt=l(f=>!f||!f.length?null:f.some(h=>!!h.is_encrypted),"computeThread\
EncryptedFromMessages"),Qe=l(()=>{Se=dt(allMessages)},"refreshCurrentThreadEncStateFromMessages"),mt=l(
async(f,h,{confirmPrompt:y=!0,reloadCurrent:v=!0}={})=>{if(!f)return showToast("\u30C1\u30E3\u30C3\u30C8\u304C\u3042\u308A\u307E\u305B\u3093",
"error",!0),!1;const _=h?"\u518D\u6697\u53F7\u5316":"\u5FA9\u53F7\u5316";if(y&&!confirm(`\u3053\u306E\u30C1\u30E3\u30C3\u30C8\u3092${_}\
\u3057\u307E\u3059\u304B\uFF1F`))return!1;Fe=!0;try{const L=await apiFetch(`/api/admin/threads/${encodeURIComponent(
f)}/encryption`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({enable:h})}),
E=await L.json().catch(()=>({}));return L.ok?(showToast(`${_}\u3057\u307E\u3057\u305F\uFF08${E.changed||
0}\u4EF6\u3092\u5909\u63DB\uFF09`,"success"),Se=!!h,v&&currentThreadId&&String(currentThreadId)===String(
f)&&await loadMessages(currentThreadId,{preserveDraft:!0,silent:!0,skipHistory:!0}),Oe&&await Ke(),!0):
(showToast(E.error||`${_}\u306B\u5931\u6557\u3057\u307E\u3057\u305F`,"error",!0),!1)}catch{return showToast(
`${_}\u306B\u5931\u6557\u3057\u307E\u3057\u305F`,"error",!0),!1}finally{Fe=!1}},"setAdminThreadEncry\
ption"),st=l(f=>{if(!Oe)return;const h=f.threads||[];if(!h.length){Oe.innerHTML='<div class="text-[1\
1px] text-gray-400">\u30C1\u30E3\u30C3\u30C8\u304C\u3042\u308A\u307E\u305B\u3093\u3002</div>';return}
Oe.innerHTML=h.map(y=>{const v=y.encrypted_count>0?"enc":"plain",_=v==="enc"?"\u5FA9\u53F7\u5316":"\u518D\
\u6697\u53F7\u5316",L=v==="enc"?"bg-amber-600 hover:bg-amber-500":"bg-cyan-700 hover:bg-cyan-600",E=y.
updated_at?new Date(y.updated_at).toLocaleString():"",M=escapeHtml(String(y.thread_id)),$=currentThreadId&&
String(currentThreadId)===String(y.thread_id);return`<div class="flex items-center gap-2 bg-gray-800\
/60 border border-gray-700 rounded p-2">
                        <div class="flex-1 min-w-0">
                            <div class="font-bold text-gray-200 truncate" title="${escapeHtml(y.title||
"")}">${escapeHtml(y.title||"(\u7121\u984C)")}${$?' <span class="text-[10px] text-cyan-300 font-norm\
al">\uFF08\u8868\u793A\u4E2D\uFF09</span>':""}</div>
                            <div class="text-[10px] text-gray-500">${E} / \u30E1\u30C3\u30BB\u30FC\u30B8: ${y.
message_count} / \u6697\u53F7\u5316: ${y.encrypted_count}</div>
                        </div>
                        <button type="button" class="admin-enc-open bg-gray-700 hover:bg-gray-600 te\
xt-white px-2 py-1 rounded shrink-0" data-id="${M}" title="\u3053\u306E\u30C1\u30E3\u30C3\u30C8\u3092\u958B\u304F"><i class="fas fa-external-link\
-alt mr-1"></i>\u958B\u304F</button>
                        <button type="button" class="admin-enc-toggle ${L} text-white px-2 py-1 roun\
ded shrink-0" data-id="${M}" data-enable="${v==="enc"?"0":"1"}" data-progress-expected-slow="true">${_}\
</button>
                    </div>`}).join("")},"renderAdminEncThreads"),Ke=l(async()=>{if(Oe){Oe.innerHTML=
'<div class="text-[11px] text-gray-400"><i class="fas fa-spinner fa-spin mr-1"></i>\u8AAD\u307F\u8FBC\u307F\u4E2D...</div>';
try{const f=await apiFetch("/api/admin/threads",{cache:"no-store"}),h=await f.json().catch(()=>({}));
if(!f.ok){Oe.innerHTML=`<div class="text-[11px] text-red-400">${escapeHtml(h.error||"\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F")}\
</div>`;return}if(st(h),currentThreadId&&Array.isArray(h.threads)){const y=h.threads.find(v=>String(
v.thread_id)===String(currentThreadId));y&&(Se=!!y.encrypted)}}catch{Oe.innerHTML='<div class="text-\
[11px] text-red-400">\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F</div>'}}},"l\
oadAdminEncThreads");get("admin-enc-load")&&(get("admin-enc-load").onclick=()=>Ke()),window.__loadAdminEncThreads=
Ke,window.__refreshAdminThreadEncState=Qe,window.__setAdminThreadEncryption=mt;const wt=get("encrypt\
ion-status-admin-toggle");wt&&wt.addEventListener("click",f=>{f.preventDefault(),typeof toggleThreadEncryptionFromModal==
"function"&&toggleThreadEncryptionFromModal()}),Oe&&(Oe.onclick=async f=>{const h=f.target.closest("\
.admin-enc-open");if(h){f.preventDefault();const M=h.getAttribute("data-id");if(!M)return;typeof Pe==
"function"?Pe():typeof hideModal=="function"&&hideModal("settings-modal");try{await loadMessages(M)}catch{
showToast("\u30C1\u30E3\u30C3\u30C8\u3092\u958B\u3051\u307E\u305B\u3093\u3067\u3057\u305F","error",!0)}
return}const y=f.target.closest(".admin-enc-toggle");if(!y||Fe)return;const v=y.getAttribute("data-i\
d"),_=y.getAttribute("data-enable")==="1";if(!confirm(`\u3053\u306E\u30C1\u30E3\u30C3\u30C8\u3092${_?
"\u518D\u6697\u53F7\u5316":"\u5FA9\u53F7\u5316"}\u3057\u307E\u3059\u304B\uFF1F`))return;y.disabled=!0;
const E=y.textContent;y.textContent="\u51E6\u7406\u4E2D...";try{await mt(v,_,{confirmPrompt:!1,reloadCurrent:!0})}finally{
y.disabled=!1,y.textContent=E,await Ke()}}),get("file-input").onchange=f=>{const h=Array.from(f.target.
files||[]);f.target.value="",h.length&&handleFiles(h)},get("photo-input")&&(get("photo-input").onchange=
f=>{const h=Array.from(f.target.files||[]);f.target.value="",h.length&&handleFiles(h)});const jn=l(f=>{
const h=get("ban-appeal-list");if(h){if(!f||!f.length){h.innerHTML='<div class="text-[11px] text-gra\
y-500">\u73FE\u5728\u3001\u7533\u3057\u7ACB\u3066\u306F\u3042\u308A\u307E\u305B\u3093\u3002</div>';return}
h.innerHTML=f.map(y=>{const v=y.status||"new",_=y.admin_read_at?'<span class="text-[10px] text-gray-\
500 ml-2">\u65E2\u8AAD</span>':'<span class="text-[10px] text-yellow-300 ml-2">\u672A\u8AAD</span>',
L=y.created_at?new Date(y.created_at).toLocaleString():"",E=y.replied_at?new Date(y.replied_at).toLocaleString():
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
E)}</div>`:""}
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
                    `}).join("")}},"renderBanAppeals"),Qt=l(async(f=!1)=>{if(!isAdminUser)return;const h=get(
"ban-appeal-count");if(h)try{const y=await apiFetch("/api/ban/appeals/summary",{cache:"no-store"});if(!y.
ok)return;const _=(await y.json()).unread_count||0;h.textContent=String(_),f&&_>0&&showToast(`BAN\u7570\u8B70\u7533\
\u3057\u7ACB\u3066\u304C${_}\u4EF6\u3042\u308A\u307E\u3059\u3002`,"success")}catch{}},"refreshBanApp\
ealSummary"),Zt=l(async()=>{if(!isAdminUser)return;const f=get("ban-appeal-list");if(f){f.innerHTML=
'<div class="text-[11px] text-gray-500">\u8AAD\u307F\u8FBC\u307F\u4E2D...</div>';try{const h=await apiFetch(
"/api/ban/appeals?limit=80",{cache:"no-store"});if(!h.ok)return;const y=await h.json();jn(y.items||[]),
await Qt(!1)}catch{}}},"loadBanAppeals"),kn=l(async(f=null)=>{if(!isAdminUser)return;const h=f?{ids:f}:
{all:!0};try{(await apiFetch("/api/ban/appeals/mark_read",{method:"POST",headers:{"Content-Type":"ap\
plication/json"},body:JSON.stringify(h)})).ok&&await Zt()}catch{}},"markBanAppealsRead"),fn=l(async f=>{
if(isAdminUser)try{(await apiFetch("/api/ban/appeals/update",{method:"POST",headers:{"Content-Type":"\
application/json"},body:JSON.stringify(f)})).ok&&await Zt()}catch{}},"updateBanAppealStatus"),hn=l(()=>{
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
                `,f.appendChild(h)},"ensureTemporaryChatSettingsCard"),Vn=l(()=>{const f=get("set-st\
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
                `,h.appendChild(y);const v=get("reset-llm-transcribe-prompt");v&&(v.onclick=()=>{const _=get(
"set-llm-transcribe-prompt");_&&(_.value=""),showToast("LLM\u6587\u5B57\u8D77\u3053\u3057\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u65E2\u5B9A\u5024\u306B\u623B\u3057\u307E\u3057\u305F\uFF08\u4FDD\u5B58\u3057\u3066\u304F\u3060\u3055\u3044\uFF09",
"success")})},"ensureLlmTranscribePromptSettingsUi"),ze=[{key:"python",label:"Python \u5B9F\u884C\u6848\u5185"},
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
ay-200":"w-full h-20 bg-gray-950 border border-gray-700 rounded p-2 text-xs text-gray-200";return ze.
map(v=>{const _=v.barLocked===!0,L=v.barLabel||"MCP",E=_?`<div class="text-[10px] text-cyan-300/70 m\
t-1">\u3053\u306E\u9805\u76EE\u306E\u30AA\u30F3\u30FB\u30AA\u30D5\u306F\u30D7\u30ED\u30F3\u30D7\u30C8\u30D0\u30FC\u306E${L}\
\u30B9\u30A4\u30C3\u30C1\u306B\u9023\u52D5\u3057\u307E\u3059\uFF08\u30AA\u30D5\u6642\u306F\u6848\u5185\u6587\u306E\u6CE8\u5165\u3068\u30C4\u30FC\u30EB\u4ED8\u4E0E\u81EA\u4F53\u304C\u7121\u52B9\uFF09\u3002\u6587\u9762\u306F\u7DE8\u96C6\u3067\u304D\u307E\u3059\u3002</div>`:
"",M=_?`<input type="checkbox" id="${f}-auto-sys-${v.key}-enabled" class="accent-yellow-500 w-3 h-3"\
 disabled>`:`<input type="checkbox" id="${f}-auto-sys-${v.key}-enabled" class="accent-yellow-500 w-3\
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
                        <textarea id="${f}-auto-sys-${v.key}-text" class="${y}" placeholder="\u81EA\u52D5\u6CE8\u5165\u6587\u8A00"\
></textarea>
                        ${v.hint?`<div class="text-[10px] text-gray-500 mt-1">${v.hint}</div>`:""}
                        ${E}
                    </div>
                `}).join("")},window.applyAutoSystemPromptConfigToForm=(f,h={})=>{ze.forEach(y=>{const v=h&&
typeof h=="object"?h[y.key]||{}:{},_=get(`${f}-auto-sys-${y.key}-enabled`),L=get(`${f}-auto-sys-${y.
key}-text`);_&&(y.barLocked===!0?_.disabled=!0:_.checked=v.enabled!==!1),L&&(L.value=v.text||"",L.placeholder=
v.default_text||"\u81EA\u52D5\u6CE8\u5165\u6587\u8A00")}),typeof syncMcpAutoSysRows=="function"&&syncMcpAutoSysRows()};
const Xe=l((f,h=null)=>{if(h){const y=get(h);y&&(y.checked=!0)}ze.forEach(y=>{const v=get(`${f}-auto\
-sys-${y.key}-enabled`),_=get(`${f}-auto-sys-${y.key}-text`);if(v&&(y.barLocked!==!0?v.checked=!0:v.
disabled=!0),_){const L=_.placeholder||"";_.value=L}}),typeof syncMcpAutoSysRows=="function"&&syncMcpAutoSysRows()},
"resetAutoSystemPromptConfigToCodeDefaults"),xt=l(f=>{const h={};return ze.forEach(y=>{const v=get(`${f}\
-auto-sys-${y.key}-enabled`),_=get(`${f}-auto-sys-${y.key}-text`);h[y.key]={enabled:y.barLocked===!0?
!0:v?v.checked:!0,text:_?_.value:""}}),h},"collectAutoSystemPromptConfigFromForm");window.collectAutoSystemPromptConfigFromForm=
xt,window.ensureAutoSystemPromptSettingsCard=()=>{const f=get("set-global-sys-prompt-enabled"),h=f?f.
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
                `,h.appendChild(y)},hn(),Vn(),Z();const en=l(()=>{const f=get("set-default-model");if(!f)
return;const h=f.value;f.innerHTML="",MODELS.forEach(v=>{const _=document.createElement("optgroup");
_.label=v.category,(v.items||[]).forEach(L=>{const E=document.createElement("option");E.value=L.id,E.
textContent=L.name,_.appendChild(E)}),f.appendChild(_)});const y=userSettingsSnapshot&&userSettingsSnapshot.
default_model||h||"gemini-3.6-flash";y&&Array.from(f.options).some(v=>v.value===y)&&(f.value=y),syncSettingsModelPickerLabels()},
"populateDefaultModelOptions"),On=l(()=>{const f=get("set-default-vision-model");if(!f)return;const h=f.
value;f.innerHTML="",MODELS.forEach(v=>{const _=(v.items||[]).filter(E=>{const M=(E.id||"").toLowerCase();
return M.startsWith("gemini-")||M.startsWith("gpt-4o")||M.startsWith("claude-")||M.startsWith("grok-\
3")||["glm-5.3-flash","glm-5.3-flashx","glm-4.6v","glm-4.6v-flashx","glm-4.6v-flash","glm-4.5v"].includes(
M)});if(_.length===0)return;const L=document.createElement("optgroup");L.label=v.category,_.forEach(
E=>{const M=document.createElement("option");M.value=E.id,M.textContent=E.name+" \u2605",L.appendChild(
M)}),f.appendChild(L)});const y=userSettingsSnapshot&&userSettingsSnapshot.default_vision_model||h||
"gemini-3-flash-preview";y&&Array.from(f.options).some(v=>v.value===y)&&(f.value=y),syncSettingsModelPickerLabels()},
"populateDefaultVisionModelOptions"),tn=l(f=>{if(!f)return;cacheUserSettings(f);const h=get("app-glo\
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
f),get("set-math-steps-enabled")&&(get("set-math-steps-enabled").checked=f.math_steps_enabled===!0),
get("set-default-math-steps")&&(get("set-default-math-steps").checked=f.default_math_steps===!0),writePromptBarModeToForm(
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
ame")&&(get("set-username").value=f.username);const _=get("2fa-badge"),L=get("disable-2fa-btn");f.is_2fa_enabled?
(_.innerText="ENABLED",_.classList.replace("bg-gray-700","bg-green-600"),_.classList.replace("text-g\
ray-400","text-white"),L.classList.remove("hidden")):(_.innerText="DISABLED",_.classList.replace("bg\
-green-600","bg-gray-700"),_.classList.replace("text-white","text-gray-400"),L.classList.add("hidden")),
get("set-skip-2fa-google")&&(get("set-skip-2fa-google").checked=!!f.skip_2fa_on_google_login),get("s\
et-default-2fa-method")&&(get("set-default-2fa-method").value=f.default_2fa_method||"totp");const E=get(
"set-passkey-only-login"),M=get("passkey-only-note"),$=Array.isArray(f.passkey_credentials)?f.passkey_credentials:
[];if(R($),E){E.checked=!!f.passkey_only_login;const Y=$.length>0||!!f.has_webauthn;E.disabled=!Y,Y||
(E.checked=!1),M&&(Y?M.classList.add("hidden"):M.classList.remove("hidden"))}const F=get("mig-status\
-box"),D=get("mig-progress-text"),V=get("mig-progress-bar");if((f.migration_status||"idle")==="proce\
ssing"){F.classList.remove("hidden");const Y=(f.migration_progress||"").split("/");if(Y.length===2){
const X=parseInt(Y[0]||"0",10),ne=parseInt(Y[1]||"0",10);D&&(D.innerText=`${X} / ${ne}`),V&&ne>0&&(V.
style.width=`${Math.min(100,Math.floor(X/ne*100))}%`)}}else F.classList.add("hidden"),V&&(V.style.width=
"0%"),D&&(D.innerText="");settingsModalLoaded=!0,setSettingsSaveEnabled(!0)},"populateSettingsFormFr\
omData");let Le=null;window.openSettingsModal=async(f={})=>{var E;const h=!!(f&&f.feedbackOnly);h&&!((E=
get("settings-modal"))!=null&&E.classList.contains("is-feedback-only"))?Le=activeSettingsTab||"gener\
al":h||(Le=null),settingsModalLoaded=!1,setSettingsSaveEnabled(!1),setSettingsModalFeedbackOnly(h),h&&
activateSettingsTabImmediate("feedback"),snapshotSidebarHistory("settings-open-before");const y=await ensureUserSettingsSnapshot();
y&&tn(y);const v=get("search-box"),_=v?v.value:"";clearTimeout(searchTimeout);const L=get("settings-\
search");if(L&&(L.value=""),filterSettings(),h&&activateSettingsTabImmediate("feedback"),en(),On(),showModal(
"settings-modal"),refreshSettingsTabsScroll(),requestAnimationFrame(()=>refreshSettingsTabsScroll()),
restoreThreadSearchValue(_,"restored-search-box-open"),revealPersistentSidebarLists(),snapshotSidebarHistory(
"settings-open-after"),[50,200,400,800].forEach(M=>{setTimeout(()=>{restoreThreadSearchValue(_,"rest\
ored-search-box-"+M+"ms"),snapshotSidebarHistory("settings-open-later-"+M+"ms")},M)}),syncAdaptiveBlurSettingsUi(),
loadStorageUsage(),loadSiteCacheUsage(),me(),Vn(),typeof window.__loadAdminEncThreads=="function")try{
window.__loadAdminEncThreads()}catch{}location.pathname!=="/settings"&&history.pushState({modal:"set\
tings",from:location.pathname},"","/settings"),Qt(!0),Zt(),y||(settingsModalLoaded=!1,setSettingsSaveEnabled(
!1),showToast("\u8A2D\u5B9A\u306E\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002\u9589\u3058\u3066\u518D\u5EA6\u958B\u3044\u3066\u304F\u3060\u3055\u3044",
"error",!0)),yn(),W(),J();try{loadMcpServers()}catch{}},window.openFeedbackOnlyModal=async()=>window.
openSettingsModal({feedbackOnly:!0});const Pe=l((f=!1)=>{if(settingsModelPickerTarget&&window.closeModelModal(
!0),snapshotSidebarHistory("settings-close-before"),hideModal("settings-modal"),revealPersistentSidebarLists(),
setSettingsModalFeedbackOnly(!1),Le){const h=Le;Le=null,activateSettingsTabImmediate(h)}snapshotSidebarHistory(
"settings-close-after"),setTimeout(()=>snapshotSidebarHistory("settings-close-later-300ms"),300),!f&&
location.pathname==="/settings"&&history.back()},"closeSettingsModal"),nt=l(()=>{const f=get("set-th\
eme-color"),h=get("set-theme-color-text"),y=get("theme-reset-btn"),v=document.querySelectorAll("#the\
me-presets .theme-swatch"),_=l((L,E=!0)=>{const M=normalizeHex(L);M&&(applyThemeColor(M,E),syncThemeInputs(
M))},"applyFromValue");f&&f.addEventListener("input",()=>_(f.value,!0)),h&&(h.addEventListener("chan\
ge",()=>{const L=normalizeHex(h.value);if(!L){syncThemeInputs(localStorage.getItem(THEME_STORAGE_KEY)||
THEME_DEFAULT);return}_(L,!0)}),h.addEventListener("keydown",L=>{L.key==="Enter"&&(L.preventDefault(),
h.blur())})),y&&(y.onclick=()=>_(THEME_DEFAULT,!0)),v.forEach(L=>{L.addEventListener("click",()=>_(L.
getAttribute("data-color"),!0))})},"bindThemeControls"),_t=l(()=>{const f=get("reset-global-sys-prom\
pt");f&&(f.onclick=()=>{get("sys-prompt-text")&&(get("sys-prompt-text").value=""),get("set-global-sy\
s-prompt-enabled")&&(get("set-global-sys-prompt-enabled").checked=!1),showToast("\u30E6\u30FC\u30B6\u30FC\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u30EA\u30BB\u30C3\u30C8\u3057\
\u307E\u3057\u305F\uFF08\u4FDD\u5B58\u3057\u3066\u304F\u3060\u3055\u3044\uFF09","success")});const h=get(
"reset-thread-sys-prompt");h&&(h.onclick=()=>{get("thread-global-sys-prompt")&&(get("thread-global-s\
ys-prompt").value=""),get("thread-global-sys-prompt-enabled")&&(get("thread-global-sys-prompt-enable\
d").checked=!1),showToast("\u30E6\u30FC\u30B6\u30FC\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u30EA\u30BB\u30C3\u30C8\u3057\u307E\u3057\u305F\uFF08\u4FDD\u5B58\u3057\u3066\u304F\u3060\u3055\u3044\uFF09",
"success")});const y=get("reset-set-auto-sys-prompt-defaults");y&&(y.onclick=()=>{Xe("set","set-appl\
y-auto-sys-prompt-notices"),showToast("\u81EA\u52D5\u6CE8\u5165\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u65E2\u5B9A\u5024\u306B\u623B\u3057\u307E\u3057\u305F\uFF08\u4FDD\u5B58\u3057\u3066\u304F\u3060\u3055\u3044\uFF09",
"success")});const v=get("reset-thread-auto-sys-prompt-defaults");v&&(v.onclick=()=>{Xe("thread","th\
read-apply-auto-sys-prompt-notices"),showToast("\u81EA\u52D5\u6CE8\u5165\u30B7\u30B9\u30C6\u30E0\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u65E2\u5B9A\u5024\u306B\u623B\u3057\u307E\u3057\u305F\uFF08\u4FDD\u5B58\u3057\u3066\u304F\u3060\u3055\u3044\uFF09",
"success")})},"bindSystemPromptControls");get("settings-btn").onclick=()=>{openSettingsModal()},get(
"close-settings-btn").onclick=()=>Pe();const St=get("settings-header-close");St&&(St.onclick=()=>Pe());
const Tt=get("settings-search");Tt&&(Tt.addEventListener("input",filterSettings),Tt.addEventListener(
"keydown",f=>{if(f.key==="Enter"){const h=get("tab-"+activeSettingsTab);if(!h)return;const y=h.querySelector(
":scope > .settings-match");y&&y.scrollIntoView({behavior:"smooth",block:"start"})}}));const nn=get(
"settings-search-clear");nn&&nn.addEventListener("click",()=>{Tt&&(Tt.value="",filterSettings(),Tt.focus())}),
nt(),_t(),bindModelApiKeySettingsControls(),syncGeminiLocalPyDialogSetting(),syncCompressionSettingsUi();
const Jn=get("set-gemini-local-python-dialog");Jn&&(Jn.onchange=()=>setGeminiLocalPyDialogEnabled(Jn.
checked));const ui=get("set-gemini-backend");ui&&(ui.onchange=()=>{syncGeminiBackendUi(),typeof window.
toggleOptions=="function"&&window.toggleOptions()});const pi=get("set-admin-api-key-mode");pi&&(pi.onchange=
()=>syncAdminApiKeyModeUi());const Kn=get("set-temp-chat-timeout-seconds");Kn&&(Kn.onchange=()=>{applyTemporaryChatTimeoutSeconds(
Kn.value)});const mi=get("slash-command-cancel-btn");mi&&(mi.onclick=()=>{hidePendingSlashCommandIndicator();
const f=get("prompt-input");f&&f.focus()}),syncGeminiBackendUi(),syncAdminApiKeyModeUi(),get("save-s\
ettings-btn").onclick=async()=>{var M;if(!settingsModalLoaded){showToast("\u8A2D\u5B9A\u3092\u8AAD\u307F\u8FBC\u307F\u4E2D\u3067\u3059\u3002\u5B8C\u4E86\u3059\u308B\u307E\u3067\u304A\u5F85\u3061\u304F\u3060\u3055\u3044",
"error",!0);return}const f=get("set-username"),h=get("set-password"),y=readPromptBarModeFromForm(),v={
system_prompt:get("sys-prompt-text")?get("sys-prompt-text").value:"",system_prompt_enabled:get("set-\
global-sys-prompt-enabled")?get("set-global-sys-prompt-enabled").checked:!0,apply_global_system_prompt:get(
"set-apply-global-sys-prompt")?get("set-apply-global-sys-prompt").checked:!0,apply_auto_system_prompt_notices:get(
"set-apply-auto-sys-prompt-notices")?get("set-apply-auto-sys-prompt-notices").checked:!0,auto_system_prompt_notices_config:xt(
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
"set-default-2fa-method").value:"totp",new_username:f?f.value:null,new_password:h?h.value:null},_=get(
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
const E=await apiFetch(CHAT_CONFIG.urls.handleSettings,{method:"POST",headers:{"Content-Type":"appli\
cation/json"},body:JSON.stringify(v)});if(E.ok){let $="\u8A2D\u5B9A\u3092\u4FDD\u5B58\u3057\u307E\u3057\u305F";
try{const ee=await E.json();ee&&ee.message&&($=ee.message)}catch{}cacheUserSettings(Object.assign({},
userSettingsSnapshot||{},{light_mode_enabled:!!v.light_mode_enabled,liquid_glass_enabled:!!v.liquid_glass_enabled,
math_steps_enabled:!!v.math_steps_enabled,default_math_steps:!!v.default_math_steps})),typeof window.
applyMathStepsSettings=="function"&&(window.applyMathStepsSettings({math_steps_enabled:!!v.math_steps_enabled}),
v.math_steps_enabled||setMathStepsEnabled(!1,{persist:!1})),window.applySavedUserSystemPromptSettings(
{system_prompt:v.system_prompt,system_prompt_enabled:v.system_prompt_enabled,apply_global_system_prompt:v.
apply_global_system_prompt,apply_auto_system_prompt_notices:v.apply_auto_system_prompt_notices,auto_system_prompt_notices_config:v.
auto_system_prompt_notices_config}),Pe();const F=currentUsername,D=CHAT_CONFIG.enableE2EE;enterToSend=
v.enter_to_send,autoSearchOnLinks=v.auto_search_on_links;const V=useSwCache;useSwCache=v.use_sw_cache,
window.CHAT_CONFIG&&(window.CHAT_CONFIG.clearCacheOnVersionUpdate=!!v.clear_cache_on_version_update),
compactPromptMode=v.compact_prompt_mode,minimalPromptMode=v.minimal_prompt_mode,voiceStudioUiEnabled=
v.voice_studio_ui!==!1,temporaryChatTimeoutSeconds=v.temp_chat_timeout_seconds,applyThemeColor(v.theme_color,
!0),syncThemeInputs(v.theme_color),applyLightMode(v.light_mode_enabled),applyLiquidGlassMode(v.liquid_glass_enabled),
applyAdaptiveBlurPreference(get("set-background-blur-mode")?get("set-background-blur-mode").value:adaptiveBlurPreferenceMode),
minimalPromptMode?setMinimalPromptMode(!0):setCompactPromptMode(compactPromptMode),updateStsUi(),V!==
useSwCache&&applyCacheMode(useSwCache,{forceCleanup:!useSwCache}),showToast($,"success"),syncClientDebugLogToggle(
v.enable_client_debug_log,"settings saved"),syncHeaderFeedbackButtonVisibility(v.show_header_feedback_button),
v.new_username&&v.new_username!==F?setTimeout(()=>location.reload(),1e3):v.new_password&&showToast("\
\u30D1\u30B9\u30EF\u30FC\u30C9\u3092\u5909\u66F4\u3057\u307E\u3057\u305F\u3002\u6B21\u56DE\u30ED\u30B0\u30A4\u30F3\u6642\u304B\u3089\u6709\u52B9\u3067\u3059\u3002",
"info")}else{let $={};try{$=await E.json()}catch{}showToast($.error||"\u8A2D\u5B9A\u306E\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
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
son"},body:JSON.stringify({username:h,mode:"single"})}),v=await y.json(),_=get("bot-unban-result");if(y.
ok&&v&&v.status==="ok")_&&(_.textContent=`${h} \u306EBAN\u3092\u5358\u72EC\u89E3\u9664\u3057\u307E\u3057\u305F`,
_.classList.remove("hidden")),f&&(f.value="");else{const L=v&&v.error?v.error:"\u89E3\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F";
showToast(L,"error",!0)}}),get("bot-unban-linked-btn")&&(get("bot-unban-linked-btn").onclick=async()=>{
const f=get("bot-unban-username"),h=f?f.value.trim():"";if(!h){showToast("\u30E6\u30FC\u30B6\u30FC\u540D\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}if(!confirm(`\u30E6\u30FC\u30B6\u30FC ${h} \u306E\u9023\u9396BAN\u3092\u89E3\u9664\u3057\u307E\u3059\u304B\uFF1F`))
return;const y=await apiFetch("/api/bot/unban",{method:"POST",headers:{"Content-Type":"application/j\
son"},body:JSON.stringify({username:h,mode:"linked"})}),v=await y.json(),_=get("bot-unban-result");if(y.
ok&&v&&v.status==="ok")_&&(_.textContent=`${h} \u306E\u9023\u9396BAN\u3092\u89E3\u9664\u3057\u307E\u3057\u305F`,
_.classList.remove("hidden")),f&&(f.value="");else{const L=v&&v.error?v.error:"\u89E3\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F";
showToast(L,"error",!0)}}),get("bot-speed-test-btn")&&(get("bot-speed-test-btn").onclick=async()=>{const f=get(
"bot-speed-test-btn"),h=get("bot-speed-test-result");f&&(f.disabled=!0),f&&f.classList.add("opacity-\
60","cursor-not-allowed"),h&&(h.classList.remove("hidden"),h.textContent="\u5B9F\u884C\u4E2D...");try{
const y=l(re=>{h&&(h.textContent=re)},"setBox"),v=l(()=>`${Date.now()}_${Math.random().toString(36).
slice(2)}`,"cacheBust"),_=l((re,be)=>!re||!be||be<=0?0:re*8/(be/1e3)/1e3/1e3,"toMbps"),L=l(re=>Number.
isFinite(re)?`${re.toFixed(0)} ms`:"-","fmtMs"),E=l(re=>Number.isFinite(re)?`${re.toFixed(re>=100?0:
1)} Mbps`:"-","fmtMbps"),M=l(async(re,be)=>{const ve=await re.json().catch(()=>({}));return ve&&ve.error?
ve.error:be},"parseErr"),$=[];y("\u6E2C\u5B9A\u4E2D... ping");for(let re=0;re<4;re++){const be=performance.
now(),ve=await apiFetch(`/api/speedtest/ping?_=${v()}`,{cache:"no-store"}),Ie=performance.now();if(!ve.
ok)throw new Error(await M(ve,"ping_failed"));await ve.json().catch(()=>({})),$.push(Ie-be)}const F=$.
reduce((re,be)=>re+be,0)/Math.max(1,$.length),D=Math.min(...$),V=l(async re=>{const be=performance.now(),
ve=await apiFetch(`/api/speedtest/download?bytes=${re}&_=${v()}`,{cache:"no-store"});if(!ve.ok)throw new Error(
await M(ve,"download_failed"));const Ie=await ve.arrayBuffer(),Ye=performance.now();return{bytes:Ie.
byteLength||re,ms:Ye-be,mbps:_(Ie.byteLength||re,Ye-be)}},"runDownload");y(`\u6E2C\u5B9A\u4E2D... ping ${L(
F)}
\u6E2C\u5B9A\u4E2D... download`);const ee=[];for(const re of[2*1024*1024,8*1024*1024])ee.push(await V(
re)),y(`\u6E2C\u5B9A\u4E2D... ping ${L(F)}
download ${E(Math.max(...ee.map(be=>be.mbps)))}
\u6E2C\u5B9A\u4E2D... upload`);const Y=Math.max(...ee.map(re=>re.mbps)),X=l(async re=>{const be=new Uint8Array(
re),ve=performance.now(),Ie=await apiFetch(`/api/speedtest/upload?_=${v()}`,{method:"POST",headers:{
"Content-Type":"application/octet-stream"},body:be,cache:"no-store"}),Ye=performance.now();if(!Ie.ok)
throw new Error(await M(Ie,"upload_failed"));const tt=await Ie.json().catch(()=>({})),at=Number(tt.bytes_received||
re)||re;return{bytes:at,ms:Ye-ve,mbps:_(at,Ye-ve),serverMs:Number(tt.server_elapsed_ms||0)||0}},"run\
Upload"),ne=[];for(const re of[1*1024*1024,4*1024*1024])ne.push(await X(re));const Q=Math.max(...ne.
map(re=>re.mbps)),he=["\u7D50\u679C (\u30D6\u30E9\u30A6\u30B6\u21D4\u3053\u306E\u30B5\u30FC\u30D0\u30FC)",
`Ping (avg/min): ${L(F)} / ${L(D)}`,`Download (best): ${E(Y)}`,`Upload (best): ${E(Q)}`,`Download ru\
ns: ${ee.map(re=>`${Math.round(re.bytes/1024/1024)}MB=${E(re.mbps)}`).join(", ")}`,`Upload runs: ${ne.
map(re=>`${Math.round(re.bytes/1024/1024)}MB=${E(re.mbps)}`).join(", ")}`,"\u6CE8\u8A18: fast.com \u306E\u3088\u3046\u306A\u30A4\u30F3\u30BF\u30FC\u30CD\u30C3\u30C8\u5168\
\u4F53\u306E\u901F\u5EA6\u3067\u306F\u306A\u304F\u3001\u3053\u306E\u30A2\u30D7\u30EA\u30B5\u30FC\u30D0\u30FC\u307E\u3067\u306E\u56DE\u7DDA\u901F\u5EA6\u306E\u76EE\u5B89\u3067\u3059\u3002"];
y(he.join(`
`)),showToast("\u56DE\u7DDA\u901F\u5EA6\u30C6\u30B9\u30C8\u3092\u5B9F\u884C\u3057\u307E\u3057\u305F",
"success")}catch(y){h&&(h.textContent=`\u30A8\u30E9\u30FC: ${y&&y.message?y.message:"\u56DE\u7DDA\u901F\u5EA6\u30C6\u30B9\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F"}`),
showToast("\u56DE\u7DDA\u901F\u5EA6\u30C6\u30B9\u30C8\u306B\u5931\u6557\u3057\u307E\u3057\u305F","er\
ror",!0)}finally{f&&(f.disabled=!1,f.classList.remove("opacity-60","cursor-not-allowed"))}}),get("ba\
n-appeal-refresh")&&(get("ban-appeal-refresh").onclick=()=>Zt()),get("ban-appeal-mark-read")&&(get("\
ban-appeal-mark-read").onclick=()=>kn()),get("ban-appeal-list")&&get("ban-appeal-list").addEventListener(
"click",async f=>{const h=f.target.closest("button");if(!h)return;const y=h.getAttribute("data-id");
if(h.classList.contains("ban-appeal-mark")){y&&await kn([Number(y)]);return}if(h.classList.contains(
"ban-appeal-status")){const v=h.getAttribute("data-status");y&&v&&await fn({id:Number(y),status:v});
return}if(h.classList.contains("ban-appeal-reply-send")){const v=h.closest("[data-appeal-id]"),_=v?v.
querySelector(".ban-appeal-reply"):null,L=_?_.value:"";y&&await fn({id:Number(y),admin_reply:L});return}
if(h.classList.contains("ban-appeal-block")){if(!confirm("\u3053\u306E\u30E6\u30FC\u30B6\u30FC\u306E\u7570\u8B70\u7533\u3057\u7ACB\u3066\u3092\u30D6\u30ED\u30C3\u30AF\u3057\u307E\u3059\u304B\uFF1F"))
return;const v=prompt("\u30D6\u30ED\u30C3\u30AF\u7406\u7531 (\u4EFB\u610F)")||"";y&&await fn({id:Number(
y),block_user:!0,block_reason:v});return}}),get("upload-modal-close")&&(get("upload-modal-close").onclick=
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
f.target.value),Yn.onchange=f=>setMarkerOpacity(f.target.value));const Nn=get("marker-opacity-number");
Nn&&(Nn.onchange=f=>setMarkerOpacity(f.target.value),Nn.onblur=f=>setMarkerOpacity(f.target.value),Nn.
onkeydown=f=>{f.key==="Enter"&&(setMarkerOpacity(f.target.value),f.target.blur())}),document.querySelectorAll(
"#marker-toolbar .marker-color-chip[data-marker-color]").forEach(f=>{f.onclick=()=>setMarkerColor(f.
getAttribute("data-marker-color"))}),get("marker-view-reset")&&(get("marker-view-reset").onclick=()=>resetMarkerTransform()),
get("marker-crop-reset")&&(get("marker-crop-reset").onclick=()=>clearCropRect()),get("marker-undo")&&
(get("marker-undo").onclick=()=>undoMarkerCanvas()),get("marker-clear")&&(get("marker-clear").onclick=
()=>clearMarkerCanvas()),get("marker-save")&&(get("marker-save").onclick=()=>saveMarkerToRow()),syncMarkerColorControls(),
initMarkerCanvas(),initCropCanvas(),window.addEventListener("resize",()=>{const f=get("marker-modal");
!f||f.classList.contains("hidden")||(applyMarkerTransform(),renderCropOverlay())});const Ui=l(()=>{const f=get(
"upload-modal");return!!(f&&!f.classList.contains("hidden"))},"isUploadModalOpen"),gn=get("drop-over\
lay");let _n=0;const Gi=l(()=>{Ui()||gn&&(gn.classList.remove("hidden"),gn.classList.add("flex"))},"\
showDropOverlay"),Sn=l(()=>{_n=0,gn&&(gn.classList.add("hidden"),gn.classList.remove("flex"))},"hide\
DropOverlay");window.hideDropOverlay=Sn;const Jt=get("upload-dropzone");Jt&&(Jt.addEventListener("dr\
agover",f=>{f.preventDefault(),Jt.classList.add("dragover")}),Jt.addEventListener("dragleave",()=>{Jt.
classList.remove("dragover")}),Jt.addEventListener("drop",f=>{f.preventDefault(),f.stopPropagation(),
Jt.classList.remove("dragover"),Sn();const h=f.dataTransfer?f.dataTransfer.files:null;h&&h.length&&handleFiles(
h)})),window.addEventListener("dragenter",f=>{!f.dataTransfer||!f.dataTransfer.types||!f.dataTransfer.
types.includes("Files")||(_n+=1,Gi())}),window.addEventListener("dragover",f=>{!f.dataTransfer||!f.dataTransfer.
types||!f.dataTransfer.types.includes("Files")||f.preventDefault()}),window.addEventListener("dragle\
ave",f=>{!f.dataTransfer||!f.dataTransfer.types||!f.dataTransfer.types.includes("Files")||(_n=Math.max(
0,_n-1),(_n===0||!f.relatedTarget||f.clientY<=0||f.clientX<=0||f.clientX>=window.innerWidth||f.clientY>=
window.innerHeight)&&Sn())}),window.addEventListener("dragend",()=>{Sn()}),window.addEventListener("\
drop",f=>{Sn(),!(!f.dataTransfer||!f.dataTransfer.files||f.dataTransfer.files.length===0)&&(f.preventDefault(),
!(Jt&&Jt.contains(f.target))&&handleFiles(f.dataTransfer.files))});const fi=get("bot-admin-modal"),Wi=l(
f=>{const h=get("bot-admin-list");if(h){if(h.innerHTML="",!f||!f.length){h.innerHTML='<div class="te\
xt-xs text-gray-400">\u8A72\u5F53\u30E6\u30FC\u30B6\u30FC\u304C\u3044\u307E\u305B\u3093\u3002</div>';
return}f.forEach((y,v)=>{const _=!!y.is_bot_banned,L=y.bot_detection_enabled!==!1,E=Number(y.lock_remaining_seconds)||
0,M=document.createElement("div");M.className="flex flex-wrap items-center gap-2 bg-gray-900 border \
border-gray-700 rounded p-2 text-xs model-list-animate",M.style.animationDelay=`${Math.min(v,12)*.02}\
s`,M.innerHTML=`
                        <div class="flex-1 min-w-0">
                            <div class="text-gray-200 font-bold bot-log-wrap">${escapeHtml(y.username)}\
</div>
                            <div class="text-[10px] text-gray-500">${_?"BAN\u4E2D":"\u6B63\u5E38"}${E?
`\u30FB\u30ED\u30C3\u30AF\u4E2D\uFF08\u6B8B\u308A${Math.ceil(E/60)}\u5206\uFF09`:""} ${y.bot_ban_reason?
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
                    `,h.appendChild(M)})}},"renderBotUsers"),Cn=l(async(f="")=>{const h=get("bot-adm\
in-list");h&&(h.innerHTML='<div class="text-xs text-gray-400 py-2"><i class="fas fa-spinner fa-spin \
mr-1"></i>\u8AAD\u307F\u8FBC\u307F\u4E2D...</div>');try{const y=await apiFetch(`/api/bot/users?q=${encodeURIComponent(
f)}`),v=await y.json();y.ok&&v&&v.users?Wi(v.users):(h&&(h.innerHTML='<div class="text-xs text-red-4\
00">\u30E6\u30FC\u30B6\u30FC\u4E00\u89A7\u306E\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002</div>'),
showToast("\u30E6\u30FC\u30B6\u30FC\u4E00\u89A7\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0))}catch{h&&(h.innerHTML='<div class="text-xs text-red-400">\u30E6\u30FC\u30B6\u30FC\u4E00\u89A7\u306E\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002</div>'),
showToast("\u30E6\u30FC\u30B6\u30FC\u4E00\u89A7\u53D6\u5F97\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}},"loadBotUsers"),Qn=l(async()=>{if(!isAdminUser||!(get("bot-admin-modal")||fi))return;const h=get(
"settings-modal");h&&(h.classList.contains("modal-open")||h.classList.contains("modal-prep"))&&hideModal(
"settings-modal"),showModal("bot-admin-modal"),location.pathname!=="/admin-bots"&&history.pushState(
{modal:"admin-bots"},"","/admin-bots"),await Cn(get("bot-admin-search")?get("bot-admin-search").value.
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
min-search-btn")&&(get("bot-admin-search-btn").onclick=async()=>{await Cn(get("bot-admin-search")?get(
"bot-admin-search").value.trim():"")}),get("bot-admin-refresh-btn")&&(get("bot-admin-refresh-btn").onclick=
async()=>{await Cn("")}),get("bot-admin-search")&&get("bot-admin-search").addEventListener("keydown",
async f=>{f.key==="Enter"&&await Cn(get("bot-admin-search").value.trim())}),get("bot-admin-list")&&(get(
"bot-admin-list").onclick=async f=>{const h=f.target.closest("button");if(!h)return;const y=h.getAttribute(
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
_.error||"\u30A8\u30E9\u30FC\u304C\u767A\u751F\u3057\u307E\u3057\u305F","error",!0)}await Cn(get("bo\
t-admin-search")?get("bot-admin-search").value.trim():"")}});const sn={"/settings":{id:"settings-mod\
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
l",open:l(()=>window.openMathStepsModal(),"open")},"/admin-bots":{id:"bot-admin-modal",open:l(()=>Qn(),
"open")},"/admin-bot-logs":{id:"bot-log-modal",open:l(()=>Zn(),"open")}};sn["/gem"]=sn["/skill"];const hi=l(
(f,h=!1)=>{switch(f){case"settings-modal":Pe(h);break;case"upload-modal":closeUploadModal(h);break;case"\
image-split-modal":closeImageSplit();break;case"image-split-compression-modal":hideModal(f);break;case"\
camera-capture-modal":closeCameraCaptureModal(h?{skipHistory:!0}:{});break;case"history-modal":window.
closeHistoryModal&&window.closeHistoryModal(h);break;case"lib-modal":window.closeLibModal&&window.closeLibModal(
h);break;case"branch-modal":window.closeBranchModal&&window.closeBranchModal(h);break;case"batch-mod\
al":window.closeBatchModal&&window.closeBatchModal(h);break;case"rich-paste-modal":window.closeRichPasteModal&&
window.closeRichPasteModal(h);break;case"marker-modal":window.closeMarkerModal&&window.closeMarkerModal(
h);break;case"thread-modal":window.closeThreadModal&&window.closeThreadModal(h);break;case"model-mod\
al":window.closeModelModal&&window.closeModelModal(h);break;case"token-detail-modal":closeTokenDetail(
h);break;case"encryption-status-modal":closeEncryptionModal(h);break;case"python-exec-modal":closePythonExecDetail(
h);break;case"skill-modal":window.closeSkillModal&&window.closeSkillModal(h);break;case"project-moda\
l":window.closeProjectModal?window.closeProjectModal(h):hideModal(f);break;case"move-thread-project-\
modal":window.closeMoveThreadProjectModal?window.closeMoveThreadProjectModal():hideModal(f);break;case"\
compression-modal":window.closeCompressionModal&&window.closeCompressionModal(h);break;case"math-ste\
ps-config-modal":window.closeMathStepsModal?window.closeMathStepsModal(h):hideModal(f);break;case"bo\
t-admin-modal":window.closeBotAdminModal&&window.closeBotAdminModal(h);break;case"bot-log-modal":window.
closeBotLogModal&&window.closeBotLogModal(h);break;case"mcp-decision-modal":typeof submitMcpDecision==
"function"?submitMcpDecision("deny"):hideModal(f);break;case"api-key-required-modal":{const v=get("a\
pi-key-modal-cancel-btn");v&&typeof v.onclick=="function"?v.click():hideModal(f);break}case"lyria-st\
udio-modal":window.closeLyriaStudio&&window.closeLyriaStudio();break;case"voice-studio-modal":window.
AudioSettingsPopover&&window.AudioSettingsPopover.close();break;case"version-update-modal":const y=localStorage.
getItem("app_version")||"";y&&localStorage.setItem("version_notified",y),hideModal(f);break;default:
hideModal(f);break}},"closeModalById");window.addEventListener("popstate",f=>{var E,M;const h=(E=f.state)==
null?void 0:E.settingsModelPicker;if(location.pathname==="/settings"&&settingsModelPickerTargets.includes(
h)){const $=l(()=>openSettingsModelPicker(h,!0),"restorePicker");(M=get("settings-modal"))!=null&&M.
classList.contains("modal-open")?$():window.openSettingsModal().then(()=>{var F;location.pathname===
"/settings"&&((F=history.state)==null?void 0:F.settingsModelPicker)===h&&$()});return}settingsModelPickerTarget&&
window.closeModelModal(!0);let y=!1;Object.values(sn).forEach($=>{const F=get($.id);F&&F.classList.contains(
"modal-open")&&location.pathname!==Object.keys(sn).find(D=>sn[D].id===$.id)&&(hi($.id,!0),y=!0)});const v=location.
pathname.match(/^\/c\/(.+)$/),_=location.pathname.match(/^\/p\/(.+)$/);if(v){const $=decodeURIComponent(
v[1]);String(currentThreadId)!==String($)&&loadMessages($,{skipHistory:!0})}else if(_){const $=decodeURIComponent(
_[1]);typeof window.openProjectView=="function"&&window.openProjectView($,{skipHistory:!0})}else location.
pathname==="/"&&(typeof window.closeProjectView=="function"&&window.closeProjectView({skipHistory:!0}),
currentThreadId&&startNewChat({skipHistory:!0}));const L=sn[location.pathname];if(L){const $=get(L.id);
$&&!$.classList.contains("modal-open")&&L.open()}}),document.addEventListener("keydown",f=>{f.key===
"Escape"&&settingsModelPickerTarget&&(f.preventDefault(),window.closeModelModal())});const gi=location.
pathname;sn[gi]&&(history.replaceState({},"","/"),setTimeout(()=>sn[gi].open(),500)),get("easy-login\
-generate")&&(get("easy-login-generate").onclick=async()=>{const f=get("easy-login-mins"),h=f?parseInt(
f.value||"5",10):5;if(!confirm(`\u7C21\u6613\u30ED\u30B0\u30A4\u30F3\u3092${h}\u5206\u9593\u6709\u52B9\u306B\u3057\u307E\u3059\u304B\uFF1F`))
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
"error",!0)});const zi=4,Vi=5*1024*1024;function bi(f,h,y){let v=[];const _=l(()=>{y&&(y.innerHTML="",
v.forEach((L,E)=>{const M=document.createElement("div");M.className="relative w-16 h-16 rounded bord\
er border-gray-600 overflow-hidden";const $=document.createElement("img");$.src=L.url,$.alt=L.file.name,
$.className="w-full h-full object-cover";const F=document.createElement("button");F.type="button",F.
className="absolute top-0 right-0 bg-black/70 text-white text-[10px] leading-none px-1 py-0.5",F.textContent=
"\xD7",F.onclick=()=>{URL.revokeObjectURL(L.url),v.splice(E,1),_()},M.appendChild($),M.appendChild(F),
y.appendChild(M)}))},"render");return f&&h&&(f.onclick=()=>h.click(),h.onchange=L=>{for(const E of Array.
from(L.target.files||[])){if(!/^image\/(png|jpeg|webp|gif)$/.test(E.type)){showToast("PNG\u30FBJPEG\u30FBWebP\u30FB\
GIF \u306E\u753B\u50CF\u3092\u9078\u629E\u3057\u3066\u304F\u3060\u3055\u3044","error",!0);continue}if(E.
size>Vi){showToast("\u753B\u50CF\u306F1\u679A5MB\u307E\u3067\u3067\u3059","error",!0);continue}if(v.
length>=zi){showToast("\u6DFB\u4ED8\u3067\u304D\u308B\u753B\u50CF\u306F4\u679A\u307E\u3067\u3067\u3059",
"error",!0);break}v.push({file:E,url:URL.createObjectURL(E)})}L.target.value="",_()}),{files:l(()=>v.
map(L=>L.file),"files"),clear:l(()=>{v.forEach(L=>URL.revokeObjectURL(L.url)),v=[],_()},"clear")}}l(
bi,"createFbImagePicker");async function yi(f,h){try{const y=new FormData;return h.forEach(v=>y.append(
"images",v,v.name)),(await apiFetch(f,{method:"POST",body:y})).ok}catch{return!1}}l(yi,"uploadFbImag\
es");const vi=bi(get("fb-images-add"),get("fb-images-input"),get("fb-images-list"));function Ji(f){const h=String(
f||"");if(!h)return;const y=`[data-feedback-id="${h.replace(/["\\]/g,"\\$&")}"]`,v=l(()=>document.querySelector(
y),"findRow"),_=l(()=>{const F=v();return F?(F.hidden&&(get("fb-search")&&(get("fb-search").value=""),
get("fb-admin-search")&&(get("fb-admin-search").value=""),get("fb-admin-status-filter")&&(get("fb-ad\
min-status-filter").value="all"),Rn(),Tn()),typeof jumpToSetting=="function"?jumpToSetting("feedback",
F):(F.scrollIntoView({behavior:"smooth",block:"center"}),F.classList.add("settings-jump-highlight"),
setTimeout(()=>F.classList.remove("settings-jump-highlight"),2e3)),!0):!1},"reveal");if(_())return;const L=get(
"settings-modal");!(L&&(L.classList.contains("modal-open")||L.classList.contains("modal-prep")))&&typeof window.
openSettingsModal=="function"&&window.openSettingsModal();let M=0;const $=setInterval(()=>{M++,(_()||
M>=40)&&clearInterval($)},150)}l(Ji,"openFeedbackById"),get("fb-submit").onclick=async()=>{const f=get(
"fb-title").value.trim(),h=get("fb-message").value.trim();if(!h){showToast("\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u5185\u5BB9\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}const y=l(F=>{try{window.ActivityLog&&window.ActivityLog.log("change",{tab:"feedb\
ack",state:F})}catch{}},"logFeedback"),v={title:f,message:h,client:"web",version:window.CHAT_CONFIG&&
window.CHAT_CONFIG.appVersion||""},_=get("fb-attach-logs"),L=_&&_.checked&&window.ActivityLog?window.
ActivityLog.feedbackPayload():null;L&&(v.client_logs=L);const E=get("fb-attach-chat"),M=!!(E&&E.checked);
if(M&&!currentThreadId){showToast("\u30B3\u30D4\u30FC\u3092\u9001\u4FE1\u3059\u308B\u30C1\u30E3\u30C3\u30C8\u304C\u958B\u304B\u308C\u3066\u3044\u307E\u305B\u3093",
"error",!0);return}M&&(v.chat_copy=window.ActivityLog?window.ActivityLog.chatCopyPayload(currentThreadId):
{client:"web",thread_id:String(currentThreadId)});const $=typeof window.showTopProgress=="function"?
window.showTopProgress("\u9001\u4FE1\u5185\u5BB9\u3092\u6E96\u5099\u3057\u3066\u3044\u307E\u3059"):null;
$==null||$.set(8,"\u9001\u4FE1\u5185\u5BB9\u3092\u6E96\u5099\u3057\u3066\u3044\u307E\u3059"),y("star\
t");try{$==null||$.set(22,"\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u3092\u9001\u4FE1\u3057\u3066\u3044\u307E\u3059"),
$==null||$.ramp(58,"\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u3092\u9001\u4FE1\u3057\u3066\u3044\u307E\u3059");
const F=await apiFetch("/api/feedback",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.
stringify(v)}),D=F.ok?await F.clone().json().catch(()=>({})):{};$==null||$.set(F.ok?62:92,F.ok?"\u30D5\u30A3\u30FC\u30C9\
\u30D0\u30C3\u30AF\u3092\u53D7\u3051\u4ED8\u3051\u307E\u3057\u305F":"\u9001\u4FE1\u7D50\u679C\u3092\u78BA\u8A8D\u3057\u3066\u3044\u307E\u3059");
const V=vi.files(),ee={count:V.length,saved:!0};F.ok&&ee.count&&($==null||$.set(68,`\u753B\u50CF\u3092\u9001\u4FE1\u3057\u3066\u3044\u307E\u3059\uFF08${ee.
count}\u679A\uFF09`),$==null||$.ramp(90,`\u753B\u50CF\u3092\u9001\u4FE1\u3057\u3066\u3044\u307E\u3059\uFF08${ee.
count}\u679A\uFF09`),ee.saved=await yi(`/api/feedback/${D.public_id}/images`,V)),$==null||$.set(92,"\
\u9001\u4FE1\u7D50\u679C\u3092\u78BA\u8A8D\u3057\u3066\u3044\u307E\u3059");const Y=F.ok&&D.public_id?
D:null;if(!(window.ActivityLog?await window.ActivityLog.reportFeedback(F,L,M,ee,Y?()=>Ji(Y.public_id):
null):F.ok)){y("error"),$==null||$.fail("\u9001\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F");return}
y("done"),$==null||$.done("\u9001\u4FE1\u3057\u307E\u3057\u305F"),get("fb-title").value="",get("fb-m\
essage").value="",vi.clear(),E&&(E.checked=!1),_&&(_.checked=!0),yn()}catch{y("error"),$==null||$.fail(
"\u9001\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F"),showToast("\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u306E\u9001\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}};async function wi(f){if(!confirm(`\u3053\u306E\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u3092\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F
\u4E00\u7DD2\u306B\u9001\u4FE1\u3057\u305F\u64CD\u4F5C\u30ED\u30B0\u3068\u30C1\u30E3\u30C3\u30C8\u306E\u30B3\u30D4\u30FC\u3082\u524A\u9664\u3055\u308C\u307E\u3059\u3002`))
return;if(!(await apiFetch(`/api/feedback/${f}`,{method:"DELETE"})).ok){showToast("\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u3092\u524A\u9664\u3067\u304D\u307E\u305B\u3093\u3067\u3057\
\u305F","error",!0);return}showToast("\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u3092\u524A\u9664\u3057\u307E\u3057\u305F",
"success"),yn()}l(wi,"deleteFeedback");const Ki="\u4FDD\u5B58\u671F\u9593\u5185\u306E\u64CD\u4F5C\u30ED\u30B0\u3092\u4E00\u7DD2\u306B\u9001\u4FE1\u3059\u308B";
let ei=[];function xi(f,h){const y=f.replies||[];return y.length?`<div class="fb-replies mt-2 space-\
y-2 border-l-2 border-gray-700 pl-2">${y.map(v=>{const _=v.role==="admin"?h&&v.author?`\u7BA1\u7406\u8005 (${v.
author})`:"\u7BA1\u7406\u8005":h?"\u9001\u4FE1\u8005":"\u3042\u306A\u305F",L=h?[v.log_file&&`\u64CD\u4F5C\u30ED\u30B0: ${v.
log_file}`,v.chat_file&&`\u30C1\u30E3\u30C3\u30C8\u306E\u30B3\u30D4\u30FC: ${v.chat_file}`,v.image_dir&&
`\u6DFB\u4ED8\u753B\u50CF\uFF08${v.image_count}\u679A\uFF09: ${v.image_dir}`]:[v.image_count&&`\u6DFB\u4ED8\u753B\u50CF:\
 ${v.image_count}\u679A`];return`<div class="text-[11px]"><div class="text-gray-400">${escapeHtml(_)}\
 / ${escapeHtml(v.created_at||"")}</div><div class="text-sm whitespace-pre-wrap ${v.role==="admin"?"\
text-green-300":"text-gray-200"}">${escapeHtml(v.message)}</div>${L.filter(Boolean).map(E=>`<div cla\
ss="${h?"text-amber-300":"text-gray-400"}">${escapeHtml(E)}</div>`).join("")}</div>`}).join("")}</di\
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
                </div>`}l(ki,"feedbackReplyFormHtml");function _i(f,h){const y=h.querySelector(".fb-\
reply-form");if(!y)return;const v=y.querySelector(".fb-reply-logs"),_=y.querySelector(".fb-reply-log\
s-note"),L=!!(window.ActivityLog&&window.ActivityLog.canAttach());v.disabled=!L,_.textContent=L?"\u30C1\u30A7\u30C3\
\u30AF\u3057\u305F\u3068\u304D\u3060\u3051\u3001\u300C\u30ED\u30B0\u306E\u53CE\u96C6\u3092\u5F37\u5316\u300D\u3067\u8A18\u9332\u3057\u305F\u4FDD\u5B58\u671F\u9593\u5185\u306E\u30ED\u30B0\u3092\u8FD4\u4FE1\u3068\u4E00\u7DD2\u306B\u9001\u4FE1\u3057\u307E\u3059\u3002":
"\u300C\u30ED\u30B0\u306E\u53CE\u96C6\u3092\u5F37\u5316\u300D\u304C\u30AA\u30D5\u306E\u305F\u3081\u3001\u30ED\u30B0\u306F\u9001\u4FE1\u3067\u304D\u307E\u305B\u3093\u3002";
const E=bi(y.querySelector(".fb-reply-images-add"),y.querySelector(".fb-reply-images-input"),y.querySelector(
".fb-reply-images-list"));ei.push(E);const M=y.querySelector(".fb-reply-send");M.onclick=async()=>{const $=y.
querySelector(".fb-reply-message").value.trim();if(!$){showToast("\u8FD4\u4FE1\u5185\u5BB9\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}const F={message:$,client:"web",version:window.CHAT_CONFIG&&window.CHAT_CONFIG.appVersion||
""},D=v.checked&&window.ActivityLog?window.ActivityLog.feedbackPayload():null;D&&(F.client_logs=D);const V=y.
querySelector(".fb-reply-chat").checked;if(V&&!currentThreadId){showToast("\u30B3\u30D4\u30FC\u3092\u9001\u4FE1\u3059\u308B\u30C1\u30E3\u30C3\u30C8\u304C\u958B\u304B\u308C\u3066\u3044\u307E\u305B\u3093",
"error",!0);return}V&&(F.chat_copy=window.ActivityLog?window.ActivityLog.chatCopyPayload(currentThreadId):
{client:"web",thread_id:String(currentThreadId)});const ee=E.files();M.disabled=!0;try{const Y=await apiFetch(
`/api/feedback/${f.public_id}/replies`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.
stringify(F)}),X=await Y.json().catch(()=>({}));if(!Y.ok){showToast(X.error||"\u8FD4\u4FE1\u3092\u9001\u4FE1\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F",
"error",!0);return}const ne=!ee.length||await yi(`/api/feedback/${f.public_id}/replies/${X.reply_id}\
/images`,ee),Q=[];if(D&&X.logs_saved===!1&&Q.push("\u30ED\u30B0"),ne||Q.push("\u753B\u50CF"),V&&X.chat_copy_saved!==
!0&&Q.push("\u30C1\u30E3\u30C3\u30C8\u306E\u30B3\u30D4\u30FC"),Q.length)showToast(`\u8FD4\u4FE1\u3092\u9001\u4FE1\u3057\u307E\u3057\u305F\uFF08${Q.
join("\u3068")}\u306F\u4FDD\u5B58\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\uFF09`,"error",!0);else{
const he=["\u8FD4\u4FE1"];V&&he.push("\u30C1\u30E3\u30C3\u30C8\u306E\u30B3\u30D4\u30FC"),D&&he.push(
`\u4FDD\u5B58\u671F\u9593\u5185\u306E\u30ED\u30B0\uFF08${typeof X.logs_count=="number"?X.logs_count:
D.entries.length}\u4EF6\uFF09`),ee.length&&he.push(`\u753B\u50CF\uFF08${ee.length}\u679A\uFF09`),showToast(
he.join(he.length>2?"\u3001":"\u3068")+"\u3092\u9001\u4FE1\u3057\u307E\u3057\u305F","success")}yn()}finally{
M.disabled=!1}}}l(_i,"bindFeedbackReply");let qt=[],bn=!1;const Xi="\u6DFB\u4ED8\u3057\u305F\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u4E00\u89A7\u3068\u95A2\u9023\u753B\u50CF\u306E\u5185\u5BB9\u3092\u78BA\u8A8D\u3057\u3001\u5168\u4F53\u306E\u6982\u8981\u3001\
\u4E3B\u306A\u8981\u671B\u30FB\u4E0D\u5177\u5408\u306E\u50BE\u5411\u3001\u512A\u5148\u5EA6\u3084\u5BFE\u5FDC\u72B6\u6CC1\u304C\u5206\u304B\u308B\u3088\u3046\u306B\u8981\u7D04\u3057\u3066\u304F\u3060\u3055\u3044\u3002",
Yi="\u6DFB\u4ED8\u3057\u305F\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u4E00\u89A7\u306E\u5185\u5BB9\u3092\u78BA\u8A8D\u3057\u3001\u5168\u4F53\u306E\u6982\u8981\u3001\u4E3B\u306A\u8981\u671B\u30FB\u4E0D\u5177\u5408\u306E\u50BE\u5411\u3001\u512A\u5148\u5EA6\u3084\u5BFE\u5FDC\u72B6\u6CC1\u304C\u5206\u304B\u308B\u3088\u3046\u306B\u8981\u7D04\u3057\u3066\u304F\u3060\u3055\u3044\u3002";
function Qi(f,h){const y=[f.public_id||"",f.title||"",f.message||"",f.status||"",f.status==="resolve\
d_unreleased"?"resolved\uFF08non-released\uFF09":"",f.created_at||""];return h&&(f.agent_name&&y.push(
`agent:${f.agent_name}`),f.handled_by&&y.push(f.handled_by),f.user_id!==void 0&&f.user_id!==null&&y.
push(`user:${f.user_id}`)),(f.replies||[]).forEach(v=>{y.push(v.message||""),h&&v.author&&y.push(v.author)}),
y.join(`
`).toLowerCase()}l(Qi,"feedbackSearchHaystack");function ti(f,h,y){const v=String(h||"").trim().toLowerCase().
split(/\s+/).filter(Boolean);if(!v.length)return!0;const _=Qi(f,y);return v.every(L=>_.includes(L))}
l(ti,"feedbackMatchesQuery");function Si(f,h){const y=f.status||"new";return h==="all"||(h==="unreso\
lved"?["new","in_review","replied"].includes(y):y===h)}l(Si,"feedbackMatchesStatus");function Rn(){const f=get(
"fb-list"),h=get("fb-empty"),y=get("fb-summarize-btn");if(!f)return;const v=get("fb-search")?get("fb\
-search").value:"",_=typeof qt!="undefined"&&Array.isArray(qt)?qt:[],L=new Map(_.map($=>[String($.public_id||
$.id||""),$]));let E=0;f.querySelectorAll("[data-feedback-id]").forEach($=>{const F=L.get($.dataset.
feedbackId||""),D=!F||ti(F,v,!1);$.hidden=!D,D&&E++});const M=typeof bn!="undefined"&&bn;h&&h.classList.
toggle("hidden",M||E!==0),y&&(y.disabled=E===0)}l(Rn,"filterUserFeedback");function Tn(){const f=get(
"fb-admin-list"),h=get("fb-admin-empty"),y=get("fb-admin-summarize-btn");if(!f)return;const v=get("f\
b-admin-status-filter")?get("fb-admin-status-filter").value:"all",_=get("fb-admin-search")?get("fb-a\
dmin-search").value:"",L=typeof qt!="undefined"&&Array.isArray(qt)?qt:[],E=new Map(L.map($=>[String(
$.public_id||$.id||""),$]));let M=0;f.querySelectorAll("[data-feedback-status]").forEach($=>{const F=E.
get($.dataset.feedbackId||""),D=F?Si(F,v):v==="all"||(v==="unresolved"?["new","in_review","replied"].
includes($.dataset.feedbackStatus):$.dataset.feedbackStatus===v),V=!F||ti(F,_,!0),ee=D&&V;$.hidden=!ee,
ee&&M++}),h&&h.classList.toggle("hidden",M!==0),y&&(y.disabled=M===0)}l(Tn,"filterAdminFeedback");function Zi(f,h){
const y=[`# \u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u4E00\u89A7\uFF08${f.length}\u4EF6\uFF09`,""];
return f.forEach((v,_)=>{const L=String(v.public_id||v.id||""),E=v.status==="resolved_unreleased"?"r\
esolved\uFF08non-released\uFF09":v.status||"new";y.push(`## ${_+1}. ${v.title||"No Title"}`),y.push(
`- ID: ${L}`),y.push(`- \u30B9\u30C6\u30FC\u30BF\u30B9: ${E}`),v.created_at&&y.push(`- \u4F5C\u6210\u65E5\u6642: ${v.
created_at}`);const M=Array.isArray(v.images)?v.images:[];M.length&&y.push(`- \u6DFB\u4ED8\u753B\u50CF: ${M.
map(F=>`feedback_${L}_${F}`).join(", ")}`),y.push("","### \u672C\u6587",String(v.message||""),"");const $=Array.
isArray(v.replies)?v.replies:[];$.length&&(y.push("### \u8FD4\u4FE1",""),$.forEach((F,D)=>{const V=F.
role==="admin"?h&&F.author?`\u7BA1\u7406\u8005 (${F.author})`:"\u7BA1\u7406\u8005":h?"\u9001\u4FE1\u8005":
"\u3042\u306A\u305F";y.push(`#### \u8FD4\u4FE1 ${D+1}\uFF08${V}${F.created_at?` / ${F.created_at}`:""}\
\uFF09`);const ee=Array.isArray(F.images)?F.images:[];ee.length&&y.push(`- \u6DFB\u4ED8\u753B\u50CF: ${ee.
map(Y=>`feedback_${L}_reply_${F.id}_${Y}`).join(", ")}`),y.push("",String(F.message||""),"")}))}),y.
join(`
`)}l(Zi,"buildFeedbackSummaryMarkdown");function es(f){const h=String(f||"").split(".").pop().toLowerCase();
return h==="png"?"image/png":h==="jpg"||h==="jpeg"?"image/jpeg":h==="webp"?"image/webp":h==="gif"?"i\
mage/gif":"application/octet-stream"}l(es,"feedbackImageMimeFromName");async function Ci(f,h){const y=f&&
get("fb-admin-status-filter")?get("fb-admin-status-filter").value:"all",v=f?get("fb-admin-search")?get(
"fb-admin-search").value:"":get("fb-search")?get("fb-search").value:"",L=(typeof qt!="undefined"&&Array.
isArray(qt)?qt:[]).filter(M=>(!f||Si(M,y))&&ti(M,v,f));if(!L.length){showToast("\u8981\u7D04\u5BFE\u8C61\u306E\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u304C\u3042\u308A\u307E\u305B\u3093",
"error",!0);return}const E=h?h.innerHTML:"";h&&(h.disabled=!0,h.innerHTML='<i class="fas fa-spinner \
fa-spin mr-1"></i>\u6E96\u5099\u4E2D...');try{const M=new Date,$=l(be=>String(be).padStart(2,"0"),"p\
ad"),F=`${M.getFullYear()}${$(M.getMonth()+1)}${$(M.getDate())}_${$(M.getHours())}${$(M.getMinutes())}${$(
M.getSeconds())}`,D=Zi(L,f),V=new File([D],`feedback_summary_${F}.md`,{type:"text/markdown;charset=u\
tf-8",lastModified:Date.now()}),ee=[];L.forEach(be=>{const ve=String(be.public_id||be.id||"");ve&&((Array.
isArray(be.images)?be.images:[]).forEach(Ie=>{ee.push({url:`/api/feedback/${encodeURIComponent(ve)}/\
images/${encodeURIComponent(Ie)}`,filename:`feedback_${ve}_${Ie}`})}),(Array.isArray(be.replies)?be.
replies:[]).forEach(Ie=>{!Ie||!Ie.id||(Array.isArray(Ie.images)?Ie.images:[]).forEach(Ye=>{ee.push({
url:`/api/feedback/${encodeURIComponent(ve)}/replies/${encodeURIComponent(Ie.id)}/images/${encodeURIComponent(
Ye)}`,filename:`feedback_${ve}_reply_${Ie.id}_${Ye}`})})}))});const Y=[];let X=0;for(const be of ee)
try{const ve=await apiFetch(be.url);if(!ve.ok){X++;continue}const Ie=ve.headers?ve.headers.get("cont\
ent-type"):null,Ye=Ie&&Ie.startsWith("image/")?Ie:es(be.filename),tt=await ve.arrayBuffer();Y.push(new File(
[tt],be.filename,{type:Ye,lastModified:Date.now()}))}catch{X++}const ne=Y.length?Xi:Yi,Q=get("prompt\
-input");if(Q){const be=Q.value||"";Q.value=be.trim()?`${be.trimEnd()}

${ne}`:ne,Q.dispatchEvent(new Event("input",{bubbles:!0}))}typeof Pe=="function"&&Pe();const he=[V,...Y];
if(await handleFiles(he,{openModal:!1}),Q)try{Q.focus()}catch{}const re=Y.length?`\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\uFF08${L.
length}\u4EF6\u30FB\u753B\u50CF${Y.length}\u679A\uFF09`:`\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\uFF08${L.
length}\u4EF6\uFF09`;X>0?showToast(`${re}\u3092\u30C1\u30E3\u30C3\u30C8\u306B\u6DFB\u4ED8\u3057\u307E\u3057\u305F\uFF08\u753B\u50CF${X}\
\u679A\u306E\u53D6\u5F97\u306B\u5931\u6557\uFF09\u3002\u5185\u5BB9\u3092\u78BA\u8A8D\u3057\u3066\u9001\u4FE1\u3057\u3066\u304F\u3060\u3055\u3044\u3002`,
"info"):showToast(`${re}\u3092\u30C1\u30E3\u30C3\u30C8\u306B\u6DFB\u4ED8\u3057\u307E\u3057\u305F\u3002\u5185\u5BB9\u3092\u78BA\u8A8D\u3057\u3066\u9001\u4FE1\u3057\u3066\u304F\u3060\u3055\u3044\u3002`,
"success")}catch(M){console.error("[FeedbackSummary] failed:",M),showToast("\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u306E\u8981\u7D04\u6E96\u5099\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}finally{h&&(h.innerHTML=E,h.disabled=!1),Rn(),Tn()}}l(Ci,"prepareFeedbackSummaryInChat"),
get("fb-search")&&(get("fb-search").oninput=Rn),get("fb-summarize-btn")&&(get("fb-summarize-btn").onclick=
()=>Ci(!1,get("fb-summarize-btn"))),get("fb-admin-status-filter")&&(get("fb-admin-status-filter").onchange=
Tn),get("fb-admin-search")&&(get("fb-admin-search").oninput=Tn),get("fb-admin-summarize-btn")&&(get(
"fb-admin-summarize-btn").onclick=()=>Ci(!0,get("fb-admin-summarize-btn")));let ni=0,Ti=!1;function Mi(f,h=3){
const y=[{meta:52,title:68,body1:96,body2:74},{meta:46,title:60,body1:92,body2:64},{meta:58,title:74,
body1:98,body2:80}];return Array.from({length:h},(v,_)=>{const L=y[_%y.length],E=f?'<div class="fb-s\
keleton-actions"><div class="fb-skeleton-pill fb-skeleton-shimmer" style="width:6rem"></div><div cla\
ss="fb-skeleton-pill fb-skeleton-shimmer" style="width:4.5rem"></div><div class="fb-skeleton-pill fb\
-skeleton-shimmer" style="width:3rem"></div></div>':'<div class="fb-skeleton-line fb-skeleton-meta f\
b-skeleton-shimmer" style="width:28%"></div>';return`<div class="fb-skeleton-item" aria-hidden="true\
"><div class="fb-skeleton-line fb-skeleton-meta fb-skeleton-shimmer" style="width:${L.meta}%"></div>\
<div class="fb-skeleton-line fb-skeleton-title fb-skeleton-shimmer" style="width:${L.title}%"></div>\
<div class="fb-skeleton-line fb-skeleton-body fb-skeleton-shimmer" style="width:${L.body1}%"></div><\
div class="fb-skeleton-line fb-skeleton-body fb-skeleton-shimmer" style="width:${L.body2}%"></div>${E}\
</div>`}).join("")}l(Mi,"buildFeedbackSkeletonHtml");function ts(){const f=get("fb-list"),h=get("fb-\
empty"),y=get("fb-summarize-btn"),v=get("fb-admin-panel"),_=get("fb-admin-list"),L=get("fb-admin-emp\
ty"),E=get("fb-admin-summarize-btn");bn||!!(v&&!v.classList.contains("hidden"))?(L&&L.classList.add(
"hidden"),E&&(E.disabled=!0),_&&(_.setAttribute("aria-busy","true"),_.innerHTML=Mi(!0)),h&&h.classList.
add("hidden")):(h&&h.classList.add("hidden"),y&&(y.disabled=!0),f&&(f.setAttribute("aria-busy","true"),
f.innerHTML=Mi(!1)))}l(ts,"renderFeedbackLoadingSkeleton");function ns(f){if(!f)return;f.innerHTML="";
const h=document.createElement("div");h.className="p-2 rounded border border-gray-700 bg-gray-800/50\
 flex items-center justify-between gap-2 text-xs text-gray-300";const y=document.createElement("span");
y.textContent="\u30D5\u30A3\u30FC\u30C9\u30D0\u30C3\u30AF\u4E00\u89A7\u306E\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\u305F\u3002";
const v=document.createElement("button");v.type="button",v.className="bg-gray-700 hover:bg-gray-600 \
text-white px-2 py-1 rounded text-xs shrink-0",v.textContent="\u518D\u8AAD\u307F\u8FBC\u307F",v.onclick=
()=>yn(),h.appendChild(y),h.appendChild(v),f.appendChild(h)}l(ns,"renderFeedbackLoadError");function Li(f){
if(!f)return"";const h=escapeHtml(f);return`<button type="button" class="fb-id-copy font-mono underl\
ine decoration-dotted underline-offset-2 hover:text-gray-200 cursor-pointer bg-transparent border-0 \
p-0 text-inherit" data-feedback-copy-id="${h}" title="\u30BF\u30C3\u30D7\u3057\u3066ID\u3092\u30B3\u30D4\u30FC" aria-label="ID\u3092\u30B3\u30D4\u30FC: ${h}\
">${h}</button>`}l(Li,"feedbackIdButtonHtml");function Ai(f,h){if(!f||!h)return;const y=f.querySelector(
".fb-id-copy");if(!y)return;const v=`ID: ${h}`;y.onclick=()=>{copyToClipboard(v,()=>showToast(`\u30B3\u30D4\u30FC\u3057\u307E\
\u3057\u305F: ${v}`,"success"),()=>showToast("ID\u306E\u30B3\u30D4\u30FC\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0))}}l(Ai,"bindFeedbackIdCopy");async function yn(){const f=++ni,h=get("fb-list"),y=get("fb\
-admin-panel"),v=get("fb-admin-list"),_=!Ti||(!h||!h.querySelector("[data-feedback-id]"))&&(!v||!v.querySelector(
"[data-feedback-id]"));_?ts():(h&&h.setAttribute("aria-busy","true"),v&&v.setAttribute("aria-busy","\
true"));let L;try{const M=await apiFetch("/api/feedback?all=1");if(!M.ok)throw new Error(`HTTP ${M.status}`);
L=await M.json()}catch(M){if(f!==ni)return;if(console.error("[feedback] load failed",M&&M.message?M.
message:M),h&&h.setAttribute("aria-busy","false"),v&&v.setAttribute("aria-busy","false"),_){const $=bn||
!!(y&&!y.classList.contains("hidden"));ns($?v:h)}return}if(f!==ni)return;ei.forEach(M=>M.clear()),ei=
[],qt=Array.isArray(L.items)?L.items:[],bn=!!L.is_admin,Ti=!0;const E=get("fb-mine-controls");E&&E.classList.
toggle("hidden",bn),h&&(h.setAttribute("aria-busy","false"),h.innerHTML="",(L.items||[]).filter(M=>!L.
is_admin||M.user_id===void 0||M.user_id===null||!0).forEach(M=>{if(L.is_admin)return;const $=document.
createElement("div");$.className="p-2 rounded border border-gray-700 bg-gray-800/50",M.public_id?$.dataset.
feedbackId=String(M.public_id):M.id!==void 0&&M.id!==null&&($.dataset.feedbackId=String(M.id)),$.innerHTML=
`<div class="text-[11px] text-gray-400">ID: ${Li(M.public_id)} / ${M.created_at}</div><div class="fo\
nt-bold text-sm">${escapeHtml(M.title||"No Title")}</div><div class="text-sm whitespace-pre-wrap">${escapeHtml(
M.message)}</div><div class="text-[11px] text-gray-400 mt-1">Status: ${escapeHtml(M.status==="resolv\
ed_unreleased"?"resolved\uFF08non-released\uFF09":M.status)}</div>${M.image_count?`<div class="text-\
[11px] text-gray-400 mt-1">\u6DFB\u4ED8\u753B\u50CF: ${M.image_count}\u679A</div>`:""}${xi(M,!1)}${ki()}\
<div class="mt-2"><button type="button" class="fb-delete bg-red-700 hover:bg-red-600 text-white px-2\
 py-1 rounded text-[10px]">\u524A\u9664</button></div>`,Ai($,M.public_id);const F=$.querySelector(".\
fb-delete");F&&(F.onclick=()=>wi(M.public_id)),_i(M,$),h.appendChild($)})),Rn(),y&&v&&(v.setAttribute(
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
                            `;const F=$.querySelector(".fb-status");F&&(F.value=M.status||"new");const D=$.
querySelector(".fb-save");D&&(D.onclick=async()=>{const ee=F?F.value:"new";await apiFetch(`/api/feed\
back/${M.public_id}/update`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(
{status:ee})}),yn()});const V=$.querySelector(".fb-delete");V&&(V.onclick=()=>wi(M.public_id)),Ai($,
M.public_id),_i(M,$),v.appendChild($)}),Tn()):y.classList.add("hidden"))}l(yn,"loadFeedback"),window.
setupTOTP=async()=>{const h=await(await apiFetch("/api/2fa/totp/setup",{method:"POST"})).json();get(
"totp-qr").src=h.qr_image,get("totp-secret-disp").innerText=h.secret,get("totp-setup-area").classList.
remove("hidden")},window.enableTOTP=async()=>{const f=get("totp-verify-code").value;if(!f)return;(await apiFetch(
"/api/2fa/totp/enable",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(
{code:f})})).ok?(showToast("TOTP\u304C\u6709\u52B9\u306B\u306A\u308A\u307E\u3057\u305F","success"),get(
"totp-setup-area").classList.add("hidden"),get("totp-verify-code").value="",openSettingsModal()):showToast(
"\u8A8D\u8A3C\u30B3\u30FC\u30C9\u304C\u6B63\u3057\u304F\u3042\u308A\u307E\u305B\u3093","error",!0)},
window.registerWebAuthn=async()=>{const f=get("register-webauthn-btn"),h=get("webauthn-name"),y=h?String(
h.value||"").trim():"";try{f&&(f.disabled=!0);const v=await apiFetch("/api/2fa/webauthn/register/opt\
ions",{method:"POST"}),_=await v.json();if(!v.ok){showToast(_.error||"\u30D1\u30B9\u30AD\u30FC\u767B\u9332\u306E\u6E96\u5099\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0);return}const E=await(await ensureWebAuthnJson()).create({publicKey:_}),M=await apiFetch(
"/api/2fa/webauthn/register/verify",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.
stringify(Object.assign({},E,{name:y}))}),$=await M.json().catch(()=>({}));M.ok?(h&&(h.value=""),showToast(
"\u30D1\u30B9\u30AD\u30FC\u3092\u767B\u9332\u3057\u307E\u3057\u305F","success"),openSettingsModal()):
showToast($.error||"\u30D1\u30B9\u30AD\u30FC\u767B\u9332\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}catch(v){showToast(`WebAuthn Error: ${v}`,"error",!0)}finally{f&&(f.disabled=!1)}},window.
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
return}if(f.key==="Enter"){f.preventDefault();const v=visibleSlashCommands(slashCommandSuggestionFilter(
extractSlashCommandToken(h.value),h.value));v[slashSelectedIndex]?selectSlashCommand(v[slashSelectedIndex].
id):v.length>0&&selectSlashCommand(v[0].id);return}if(f.key==="Escape"){f.preventDefault(),hideSlashCommandSuggestions();
return}}if(skillSuggestionsVisible){const y=h.value.trim();if(f.key==="ArrowDown"){f.preventDefault(),
skillSelectedIndex=skillSelectedIndex+1,showSkillSuggestions(y.substring(1));return}if(f.key==="Arro\
wUp"){f.preventDefault(),skillSelectedIndex=Math.max(skillSelectedIndex-1,0),showSkillSuggestions(y.
substring(1));return}if(f.key==="Enter"){f.preventDefault();const v=y.substring(1).toLowerCase(),_=loadedSkills.
filter(L=>L.name.toLowerCase().includes(v)||L.description&&L.description.toLowerCase().includes(v));
_[skillSelectedIndex]?selectSkillSuggestion(_[skillSelectedIndex]):_.length>0&&selectSkillSuggestion(
_[0]);return}if(f.key==="Escape"){f.preventDefault(),hideSkillSuggestions();return}}if(f.key==="Esca\
pe"&&pendingSlashCommand){f.preventDefault(),hidePendingSlashCommandIndicator();return}if(f.key==="E\
scape"&&an){f.preventDefault(),Bn(!1,{focus:!0});return}f.key==="ArrowUp"&&(h.selectionStart===0||f.
ctrlKey)?promptHistory.length>0&&(historyIndex===-1&&(tempPrompt=h.value),historyIndex<promptHistory.
length-1&&(f.preventDefault(),historyIndex++,h.value=promptHistory[historyIndex],h.dispatchEvent(new Event(
"input")))):f.key==="ArrowDown"&&(h.selectionEnd===h.value.length||f.ctrlKey)&&historyIndex>-1&&(f.preventDefault(),
historyIndex--,historyIndex===-1?h.value=tempPrompt:h.value=promptHistory[historyIndex],h.dispatchEvent(
new Event("input"))),enterToSend?f.key==="Enter"&&!f.shiftKey&&(f.preventDefault(),sendMessage()):(f.
metaKey||f.ctrlKey)&&f.key==="Enter"&&(f.preventDefault(),sendMessage())};let an=!1,Mn=null,Ln=0;function is(){
try{return!!(window.matchMedia&&window.matchMedia("(prefers-reduced-motion: reduce)").matches)}catch{
return!1}}l(is,"prefersReducedPromptMotion");function Ei(f){const h=get("prompt-expand-btn");if(!h)return;
const y=f?"\u5165\u529B\u6B04\u3092\u5143\u306B\u623B\u3059":"\u5165\u529B\u6B04\u3092\u62E1\u5927";
h.setAttribute("aria-expanded",f?"true":"false"),h.setAttribute("title",y),h.setAttribute("aria-labe\
l",y);const v=h.querySelector("i");v&&(v.classList.toggle("fa-expand-alt",!f),v.classList.toggle("fa\
-compress-alt",f))}l(Ei,"syncPromptExpandButton");function Bn(f,{focus:h=!1,immediate:y=!1}={}){const v=!!f,
_=document.body,L=get("prompt-expand-backdrop"),E=get("prompt-input");Mn!==null&&(clearTimeout(Mn),Mn=
null),Ln&&(cancelAnimationFrame(Ln),Ln=0);const M=!!(y||is());if(v){if(an=!0,Ei(!0),L&&(L.classList.
remove("hidden"),L.setAttribute("aria-hidden","false")),_){_.classList.remove("prompt-expanded-closi\
ng");const D=_.classList.contains("prompt-expanded");D||(_.classList.remove("prompt-expanded-open"),
_.classList.add("prompt-expanded")),M||D?_.classList.add("prompt-expanded-open"):(_.offsetWidth,Ln=requestAnimationFrame(
()=>{Ln=0,an&&document.body&&document.body.classList.add("prompt-expanded-open")}))}if(E&&(E.style.height=
"",h))try{E.focus()}catch{}return}const $=an||!!(_&&_.classList.contains("prompt-expanded"));an=!1,Ei(
!1);const F=l(()=>{document.body&&document.body.classList.remove("prompt-expanded","prompt-expanded-\
open","prompt-expanded-closing");const D=get("prompt-expand-backdrop");D&&(D.classList.add("hidden"),
D.setAttribute("aria-hidden","true"));const V=get("prompt-input");if(V&&(V.style.height="auto",V.style.
height=V.scrollHeight+"px",h))try{V.focus()}catch{}},"finishClose");if(!$||M){F();return}_&&(_.classList.
remove("prompt-expanded-open"),_.classList.add("prompt-expanded-closing")),Mn=setTimeout(()=>{Mn=null,
F()},220)}l(Bn,"setPromptExpanded"),window.setPromptExpanded=Bn;const ii=get("prompt-expand-btn");ii&&
(ii.addEventListener("mousedown",f=>{f.preventDefault()}),ii.addEventListener("click",()=>{Bn(!an,{focus:!0})}));
const $i=get("prompt-expand-backdrop");if($i&&$i.addEventListener("click",()=>{an&&Bn(!1)}),get("pro\
mpt-input")&&(get("prompt-input").addEventListener("input",function(){an||(this.style.height="auto",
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
get("sts-mute-btn")&&(get("sts-mute-btn").onclick=()=>{isStsModel()&&typeof Lt!="undefined"&&Lt.isActive()&&
Lt.toggleMicMute()}),get("sts-stop-btn")&&(get("sts-stop-btn").onclick=()=>{isStsModel()&&typeof Lt!=
"undefined"&&Lt.isActive()&&Lt.stop()}),get("prompt-input")&&get("prompt-input").addEventListener("p\
aste",async f=>{const h=(f.clipboardData||window.clipboardData).items,y=[];for(let v=0;v<h.length;v++)
if(h[v].kind==="file"){const _=h[v].getAsFile();_&&y.push(_)}y.length>0&&(f.preventDefault(),await handleFiles(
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
"";h&&y&&(f.preventDefault(),openImageViewer(y,".chat-image",h))});const An=document.querySelector("\
.viewer-content");An&&(An.addEventListener("touchstart",onViewerTouchStart,{passive:!1}),An.addEventListener(
"touchmove",onViewerTouchMove,{passive:!1}),An.addEventListener("touchend",onViewerTouchEnd),An.addEventListener(
"touchcancel",onViewerTouchEnd)),get("image-viewer").addEventListener("click",f=>{if(suppressViewerCloseClick){
suppressViewerCloseClick=!1;return}(f.target.id==="image-viewer"||f.target.classList.contains("viewe\
r-content"))&&closeImageViewer()}),get("file-viewer").addEventListener("click",f=>{f.target.id==="fi\
le-viewer"&&closeFileViewer()}),document.addEventListener("keydown",f=>{f.key==="Escape"&&closeImageViewer()});
let Mt,Fn=[],si=!1,Dn=null,vn=null,cn=null,En=null,ai=0,Hn=!1,qn=null,wn=null,on=null,$n=null,Un=null,
dn=null,Gn=null,Wn=null;function Pi(){const f=get("mic-waveform");if(!f)return[];if(Array.isArray(Gn)&&
Gn.length)return Gn;f.innerHTML="";const h=[];for(let y=0;y<24;y++){const v=document.createElement("\
span");v.className="block rounded-full",v.style.background="rgba(252, 165, 165, 0.92)",v.style.width=
"2px",v.style.transition="height 75ms linear, opacity 75ms linear",v.style.height="2px",v.style.opacity=
"0.4",h.push(v),f.appendChild(v)}return Gn=h,h}l(Pi,"ensureMicWaveformBars");function un(f,h="hidden"){
const y=get("mic-recording-indicator"),v=get("mic-recording-text");if(y){if(Wn&&(clearTimeout(Wn),Wn=
null),h==="hidden"){y.classList.add("hidden");return}v&&f&&(v.innerText=f),y.classList.remove("hidde\
n"),h==="recording"?y.style.color="rgb(252 165 165)":h==="processing"?y.style.color="rgb(253 224 71)":
y.style.color="rgb(209 213 219)"}}l(un,"setMicRecordingIndicator");function Ii(){Pi().forEach(h=>{h.
style.height="2px",h.style.opacity="0.35"})}l(Ii,"resetMicWaveformBars");function xn(){if(Un&&(cancelAnimationFrame(
Un),Un=null),$n){try{$n.disconnect()}catch{}$n=null}if(wn){try{wn.close()}catch{}wn=null}on=null,dn=
null,Ii()}l(xn,"stopMicWaveform");function ss(f){xn();const h=Pi();if(!h.length)return;const y=window.
AudioContext||window.webkitAudioContext;if(!y)return;try{wn=new y,on=wn.createAnalyser(),on.fftSize=
256,on.smoothingTimeConstant=0,$n=wn.createMediaStreamSource(f),$n.connect(on),dn=new Uint8Array(on.
frequencyBinCount)}catch{xn();return}const v=l(()=>{if(!on||!dn)return;on.getByteFrequencyData(dn);const _=Math.
max(1,Math.floor(dn.length/h.length));for(let L=0;L<h.length;L++){const M=(dn[Math.min(dn.length-1,L*
_)]||0)/255,$=Math.max(2,Math.round(2+M*10));h[L].style.height=`${$}px`,h[L].style.opacity=`${.35+M*
.65}`}Un=requestAnimationFrame(v)},"render");v()}l(ss,"startMicWaveform");function zn(){if(Dn&&(clearInterval(
Dn),Dn=null),En){try{En.disconnect()}catch{}En=null}if(vn){try{vn.close()}catch{}vn=null}cn=null}l(zn,
"stopSilenceMonitor");function as(f){if(!isStsModel()||!stsOpt("sts-auto-send"))return;zn();const h=window.
AudioContext||window.webkitAudioContext;if(!h)return;vn=new h,cn=vn.createAnalyser(),cn.fftSize=2048,
En=vn.createMediaStreamSource(f),En.connect(cn);const y=new Uint8Array(cn.fftSize),v=getStsSilenceMs(),
_=.02;ai=0,Hn=!1,Dn=setInterval(()=>{if(!cn)return;cn.getByteTimeDomainData(y);let L=0;for(let M=0;M<
y.length;M++){const $=(y[M]-128)/128;L+=$*$}if(Math.sqrt(L/y.length)>_){Hn||(Hn=!0),ai=Date.now();return}
Hn&&Date.now()-ai>v&&Mt&&Mt.state==="recording"&&Mt.stop()},200)}l(as,"startSilenceMonitor");const li=class li{constructor(h=24e3,y=null){
const v=window.AudioContext||window.webkitAudioContext;this.ctx=new v({sampleRate:h}),this.nextStartTime=
0,this.bufferDelay=.06,this.started=!1,this.sources=new Set,this.onIdle=typeof y=="function"?y:null,
this._idleTimer=null}isPlaying(){return this.sources.size>0}async addChunk(h){if(!this.ctx)return;this.
_idleTimer&&(clearTimeout(this._idleTimer),this._idleTimer=null);const y=atob(h),v=new Uint8Array(y.
length);for(let F=0;F<y.length;F++)v[F]=y.charCodeAt(F);const _=new Int16Array(v.buffer);if(!_.length)
return;const L=new Float32Array(_.length);for(let F=0;F<_.length;F++)L[F]=_[F]/32768;const E=this.ctx.
createBuffer(1,L.length,this.ctx.sampleRate);E.getChannelData(0).set(L),this.ctx.state==="suspended"&&
await this.ctx.resume();const M=this.ctx.createBufferSource();M.buffer=E,M.connect(this.ctx.destination),
this.sources.add(M),M.onended=()=>{this.sources.delete(M),this.sources.size===0&&this.ctx&&this.onIdle&&
(this._idleTimer&&clearTimeout(this._idleTimer),this._idleTimer=setTimeout(()=>{this._idleTimer=null,
this.sources.size===0&&this.ctx&&this.onIdle&&this.onIdle()},280))},(!this.started||this.nextStartTime<
this.ctx.currentTime)&&(this.nextStartTime=this.ctx.currentTime+this.bufferDelay,this.started=!0);const $=Math.
max(this.ctx.currentTime,this.nextStartTime);M.start($),this.nextStartTime=$+E.duration}flush(){this.
_idleTimer&&(clearTimeout(this._idleTimer),this._idleTimer=null),this.sources.forEach(h=>{try{h.onended=
null,h.stop(),h.disconnect()}catch{}}),this.sources.clear(),this.nextStartTime=0,this.started=!1}stop(){
if(this.flush(),this.ctx){try{this.ctx.close()}catch{}this.ctx=null}}};l(li,"RealTimeAudioPlayer");let Pn=li;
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
"warning",!0);return}const v=get("model-select")?get("model-select").value:"";if(!isRealtimeSessionModel()){
showToast("\u3053\u306E\u30E2\u30C7\u30EB\u306F\u30EA\u30A2\u30EB\u30BF\u30A4\u30E0\u4F1A\u8A71\u306B\u5BFE\u5FDC\u3057\u3066\u3044\u307E\u305B\u3093",
"warning",!0);return}if(window.LiveChatTranscript&&window.LiveChatTranscript.reset(),!currentThreadId)
try{const V=await(await apiFetch(CHAT_CONFIG.urls.handleThreads,{method:"POST",headers:{"Content-Typ\
e":"application/json"},body:JSON.stringify({is_temporary:temporaryChatEnabled})})).json();currentThreadId=
V.id!==null&&V.id!==void 0?String(V.id):V.id,setTemporaryChatUiState(!!(V&&V.is_temporary)),setCurrentChatHeaderTitle(
V&&V.title),applyTemporaryChatRuntimeMeta(V||{}),ensureTemporaryChatHeartbeat(!0),history.pushState(
{},"","/c/"+V.id),get("welcome-screen").classList.add("hidden")}catch(D){showToast("\u30B9\u30EC\u30C3\u30C9\u306E\u4F5C\u6210\u306B\u5931\u6557\u3057\u307E\u3057\u305F: "+
D.message,"error",!0);return}const _=typeof OPENAI_LIVE_STS_MODELS!="undefined"&&OPENAI_LIVE_STS_MODELS.
has(v),L=typeof OPENAI_LIVE_EAGERNESS_MODELS!="undefined"&&OPENAI_LIVE_EAGERNESS_MODELS.has(v),E=_&&
get("sts-live-mode")&&get("sts-live-mode").value||"conversation",M=L&&get("sts-speech-eagerness")&&get(
"sts-speech-eagerness").value||"",$={model:v,thread_id:currentThreadId,voice:get("sts-voice")?get("s\
ts-voice").value:"",speed:get("sts-speed")?get("sts-speed").value:"",rate_in:get("sts-rate-in")?get(
"sts-rate-in").value:"",rate_out:get("sts-rate-out")?get("sts-rate-out").value:"",thinking_level:get(
"sts-thinking-level")?get("sts-thinking-level").value:"",include_thoughts:get("sts-include-thoughts")?
get("sts-include-thoughts").checked:!1,reasoning_effort:get("sts-reasoning-effort")?get("sts-reasoni\
ng-effort").value:"",live_mode:_?E:"",speech_eagerness:M,target_lang:(isGeminiLiveTranslateModel()||
v==="gpt-realtime-translate"||_&&E==="translate")&&get("sts-target-lang")?get("sts-target-lang").value:
""};isXaiLiveTranscribeModel()&&get("sts-custom-vocab")&&($.custom_vocabulary=get("sts-custom-vocab").
value.split(/[,、\n]/)),isGeminiLiveTranscribeModel()&&($.transcription_mode=get("sts-transcribe-mo\
de")?get("sts-transcribe-mode").value:"VERBATIM",$.custom_vocabulary=get("sts-custom-vocab")?get("st\
s-custom-vocab").value.split(/[,、\n]/).map(D=>D.trim()).filter(Boolean).slice(0,1e3):[]),this.saved=
!1,this.userTranscript="",this.assistantTranscript="",this.assistantThought="",this.responseDoneCount=
0,this.lastAudioAt=0,this.streamError=null,this.rtPlayer=null,this.audioQueue=[],this.audioFlush=null,
this.assistantAudioChunks=[],this.assistantAudioBytes=0,this.userAudioChunks=[],this.userTurnBreak=!1,
this.assistantTurnBreak=!1,this.userInterim="",this.fullDuplex=_,this.liveMode=_?E:"conversation",this.
micMuted=!1,this.audioGen=0,this.liveTurns=[],this.liveTurnMap=new Map,this.directTurnSeq=0,this.activeDirectUserTurnId=
null,this.activeDirectAssistantTurnId=null,this.directTurnAudioChunks=new Map,setStsStatus("\u63A5\u7D9A\u4E2D...",
!0);let F=!1;if(isGeminiLiveModel()&&(F=await this._tryStartDirect($)),!F){try{const D=await apiFetch(
"/api/realtime/start",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(
$)}),V=await D.json().catch(()=>({}));if(!D.ok)throw new Error(V.error||"\u30BB\u30C3\u30B7\u30E7\u30F3\u958B\u59CB\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
this.sessionId=V.session_id,this.rateIn=V.rate_in||this.rateIn,this.rateOut=V.rate_out||this.rateOut,
typeof V.full_duplex=="boolean"&&(this.fullDuplex=V.full_duplex),typeof V.live_mode=="string"&&V.live_mode&&
(this.liveMode=V.live_mode)}catch(D){setStsStatus("\u63A5\u7D9A\u30A8\u30E9\u30FC",!1),showToast("\u30EA\u30A2\
\u30EB\u30BF\u30A4\u30E0\u30BB\u30C3\u30B7\u30E7\u30F3\u3092\u958B\u59CB\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F: "+
D.message,"error",!0);return}this.abortCtrl=new AbortController,this._openStream()}if(this.active=!0,
this.capturing=!1,typeof this._syncMuteUi=="function"&&this._syncMuteUi(),y)setStsStatus("\u30E9\u30A4\u30D6\u63A5\u7D9A\u4E2D\uFF08\u30C6\u30AD\u30B9\
\u30C8/\u97F3\u58F0\uFF09",!0);else{try{await this._startCapture(),this.capturing=!0}catch(D){setStsStatus(
"\u30DE\u30A4\u30AF\u30A8\u30E9\u30FC",!1),showToast("\u30DE\u30A4\u30AF\u3092\u5229\u7528\u3067\u304D\u307E\u305B\u3093: "+
D.message,"error",!0),this._cancel();return}get("mic-btn")&&(get("mic-btn").classList.remove("bg-gra\
y-700"),get("mic-btn").classList.add("bg-red-600","animate-pulse")),setStsStatus(this.fullDuplex?this.
liveMode==="translate"?"\u540C\u6642\u901A\u8A33\u4E2D\uFF08\u8A71\u3057\u306A\u304C\u3089\u7FFB\u8A33\u3057\u307E\u3059\uFF09":
"\u4F1A\u8A71\u4E2D\uFF08\u805E\u304D\u306A\u304C\u3089\u8A71\u305B\u307E\u3059\uFF09":"\u8A71\u3057\u3066\u304F\u3060\u3055\u3044...",
!0)}}_buildDirectSetup(h){const y=h.model,v=this.directTranscribe,_=this.directTranslate,L={responseModalities:v?
["TEXT"]:["AUDIO"]},E={model:"models/"+y,generationConfig:L,sessionResumption:{}};return v?(E.inputAudioTranscription=
{mode:h.transcription_mode||"VERBATIM",languageCodes:[]},h.custom_vocabulary&&h.custom_vocabulary.length&&
(E.inputAudioTranscription.customVocabulary=h.custom_vocabulary)):(E.inputAudioTranscription={},E.outputAudioTranscription=
{},_?L.translationConfig={targetLanguageCode:normalizeGeminiTargetLang(h.target_lang),echoTargetLanguage:!1}:
h.voice&&(L.speechConfig={voiceConfig:{prebuiltVoiceConfig:{voiceName:h.voice}}}),this.directThinking&&
h.thinking_level&&(L.thinkingConfig={thinkingLevel:h.thinking_level,includeThoughts:!!h.include_thoughts})),
{setup:E}}async _tryStartDirect(h){let y=null;this.directModel=h.model,this.directTranscribe=isGeminiLiveTranscribeModel(),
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
let E;try{E=new WebSocket(this.directUrl+"?access_token="+encodeURIComponent(this.directToken))}catch(M){
_(M);return}this.ws=E,this.direct=!0,this.directReady=_,E.binaryType="arraybuffer",E.onopen=()=>{if(this.
ws!==E)return;const M=JSON.parse(JSON.stringify(this.directSetup));this.resumeHandle&&(M.setup.sessionResumption=
{handle:this.resumeHandle});try{E.send(JSON.stringify(M))}catch($){_($)}},E.onmessage=M=>{this.ws===
E&&this._handleDirectMessage(M)},E.onerror=()=>_(new Error("\u63A5\u7D9A\u306B\u5931\u6557\u3057\u307E\u3057\u305F")),
E.onclose=M=>{this.ws===E&&this._directClosed(M)}})}_handleDirectMessage(h){let y=null;try{y=JSON.parse(
typeof h.data=="string"?h.data:new TextDecoder().decode(h.data))}catch{return}if(y.setupComplete!==void 0){
const M=this.directReady;this.directReady=null,M&&M()}const v=y.usageMetadata||y.usage_metadata;v&&typeof v==
"object"&&(this.usageMetadata=v);const _=y.serverContent;if(_){if(_.modelTurn&&(_.modelTurn.parts||[]).
forEach(M=>{const $=M.inlineData||{};if($.data&&this._playDirectAudio($.data),M.text)if(M.thought)if(this.
assistantThought+=M.text,this.directTranscribe)window.LiveChatTranscript&&window.LiveChatTranscript.
logThought(this.assistantThought);else{const F=this._ensureDirectTurn("assistant");F.thought+=M.text,
window.LiveChatTranscript&&window.LiveChatTranscript.upsertThought&&window.LiveChatTranscript.upsertThought(
F.id,F.thought)}else this.directTranscribe||this._appendDirectAssistant(M.text)}),_.outputTranscription&&
_.outputTranscription.text&&this._appendDirectAssistant(_.outputTranscription.text),_.inputTranscription&&
_.inputTranscription.text){const M=String(_.inputTranscription.text);if(this.directTranscribe&&this.
transcriptionMode==="SMART"?this.userTranscript=M:this.userTranscript+=(this.userTurnBreak&&this.userTranscript?
`
`:"")+M,this.userInterim="",this.userTurnBreak=!1,!this.directTranscribe&&window.LiveChatTranscript&&
window.LiveChatTranscript.upsertTurn){const F=this._ensureDirectTurn("user");F.text+=M,window.LiveChatTranscript.
upsertTurn(F.id,"user",F.text)}else window.VoiceStudio&&window.VoiceStudio.log("user",this.userTranscript)}else if(_.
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
1)}const E=y.sessionResumptionUpdate;E&&E.resumable&&E.newHandle&&(this.resumeHandle=E.newHandle),y.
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
stsOpt("sts-auto-play")&&(this.rtPlayer||(this.rtPlayer=new Pn(this.rateOut||24e3,()=>{this.active&&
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

`))>=0;){const E=y.slice(0,L);y=y.slice(L+2);for(const M of E.split(`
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
rtPlayer||(this.rtPlayer=new Pn(this.rateOut||24e3,()=>{this.active&&!this.stopping&&setStsStatus(this.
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
sampleRate,E=4096;this.processor=this.audioCtx.createScriptProcessor(E,1,1),this.processor.onaudioprocess=
$=>{if(!this.active||!this.capturing||this.micMuted)return;const F=$.inputBuffer.getChannelData(0),D=rs(
F,L,y);!D||!D.byteLength||this._sendAudio(D)},_.connect(this.processor);const M=this.audioCtx.createGain();
M.gain.value=0,this.processor.connect(M),M.connect(this.audioCtx.destination)})}_sendAudio(h){if(this.
active){if(this.direct){if(!this.ws||this.ws.readyState!==WebSocket.OPEN)return;try{this.ws.send(JSON.
stringify({realtimeInput:{audio:{data:ri(new Uint8Array(h)),mimeType:"audio/pcm;rate="+(this.rateIn||
16e3)}}}))}catch{}return}this.sessionId&&(this.audioQueue.push(new Uint8Array(h)),this.audioQueue.length>
24&&this.audioQueue.splice(0,this.audioQueue.length-24),this.audioFlush||(this.audioFlush=this._flushAudio()))}}async _flushAudio(){
try{for(;this.audioQueue.length&&this.sessionId;){const h=this.audioQueue.splice(0,this.audioQueue.length),
y=h.reduce(($,F)=>$+F.byteLength,0),v=new Uint8Array(y);let _=0;h.forEach($=>{v.set($,_),_+=$.byteLength});
const L="/api/realtime/audio?session_id="+encodeURIComponent(this.sessionId),E={method:"POST",credentials:"\
include",headers:{"X-CSRF-Token":csrfToken,"Content-Type":"application/octet-stream"},body:v.buffer},
M=window.ProgressSpinner&&typeof window.ProgressSpinner.manualRequestOptions=="function"?window.ProgressSpinner.
manualRequestOptions(E):E;try{await fetch(L,M)}catch{}}}finally{this.audioFlush=null}}_stopCapture(){
if(this.capturing=!1,this.processor){try{this.processor.disconnect()}catch{}this.processor=null}if(this.
userRecorder){const h=this.userRecorder;this.userRecorder=null,this.userRecorderDone=new Promise(y=>{
let v=!1;const _=l(()=>{v||(v=!0,y())},"finish");h.addEventListener("stop",_,{once:!0});try{h.stop()}catch{
_()}setTimeout(_,1500)})}if(this.stream){try{this.stream.getTracks().forEach(h=>h.stop())}catch{}this.
stream=null}if(this.audioCtx){try{this.audioCtx.close()}catch{}this.audioCtx=null}zn(),xn()}async enableMicCapture(){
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
let h="";if(this.assistantAudioChunks.length){const E=this.assistantAudioChunks.reduce((F,D)=>F+D.byteLength,
0),M=new Uint8Array(E);let $=0;this.assistantAudioChunks.forEach(F=>{M.set(F,$),$+=F.byteLength}),h=
ri(M)}if(this.userRecorderDone)try{await this.userRecorderDone}catch{}const y=this.userAudioChunks.length?
await ls(new Blob(this.userAudioChunks)):"",v=!this.directTranscribe&&this.liveTurns.length?this.liveTurns.
map(E=>{const M={role:E.role,text:(E.text||"").trim()};if(E.role==="assistant"){E.thought&&E.thought.
trim()&&(M.thought=E.thought.trim());const $=this.directTurnAudioChunks.get(E.id)||[];if($.length){const F=$.
reduce((ee,Y)=>ee+Y.byteLength,0),D=new Uint8Array(F);let V=0;$.forEach(ee=>{D.set(ee,V),V+=ee.byteLength}),
M.audio_base64=ri(D)}}return M}).filter(E=>E.text||E.thought||E.audio_base64):null,_=await apiFetch(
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
-gray-700"))}};l(ci,"RealtimeVoiceSession");let oi=ci;function os(f,h){const y=window.AudioContext||
window.webkitAudioContext;if(!y)throw new Error("AudioContext not supported");let v=null;try{return v=
new y({sampleRate:h}),{ctx:v,source:v.createMediaStreamSource(f)}}catch{if(v)try{v.close()}catch{}return v=
new y,{ctx:v,source:v.createMediaStreamSource(f)}}}l(os,"openMicAudioSource");function rs(f,h,y){let v=f;
if(h!==y&&h>0&&y>0){const L=h/y,E=Math.floor(v.length/L),M=new Float32Array(E);for(let $=0;$<E;$++)M[$]=
v[Math.min(Math.floor($*L),v.length-1)];v=M}const _=new Int16Array(v.length);for(let L=0;L<v.length;L++){
const E=Math.max(-1,Math.min(1,v[L]));_[L]=E<0?E*32768:E*32767}return _.buffer}l(rs,"pcm16FromFloat3\
2");function ri(f){let h="";for(let v=0;v<f.length;v+=32768)h+=String.fromCharCode.apply(null,f.subarray(
v,v+32768));return btoa(h)}l(ri,"bytesToBase64");function ls(f){return new Promise((h,y)=>{const v=new FileReader;
v.onload=()=>h(String(v.result||"").split(",")[1]||""),v.onerror=()=>y(v.error||new Error("\u97F3\u58F0\u306E\u8AAD\u307F\u53D6\u308A\u306B\u5931\
\u6557\u3057\u307E\u3057\u305F")),v.readAsDataURL(f)})}l(ls,"blobToBase64");const Lt=new oi,ji=(()=>{
const y={idle:"bg-gray-600",connecting:"bg-amber-500 animate-pulse",streaming:"bg-emerald-600 animat\
e-pulse",paused:"bg-amber-500",stopped:"bg-gray-600",error:"bg-red-600",closed:"bg-gray-600"};let v=null,
_=null,L=!1,E=null,M=!1,$=0,F=0,D=null,V="idle",ee=!1,Y=null;const X=l(se=>document.getElementById(se),
"$"),ne=l(se=>{const de=Object.assign({},se||{});return window.ProgressSpinner&&typeof window.ProgressSpinner.
manualRequestOptions=="function"?window.ProgressSpinner.manualRequestOptions(de):(de.progressSpinner=
!1,de)},"noSpinner");function Q(se,de){V=de;const Ee=X("lyria-status-text"),Te=X("lyria-status-dot");
Ee&&(Ee.textContent=se),Te&&(Te.className="w-2 h-2 rounded-full inline-block "+(y[de]||y.idle)),ve(),
Ie()}l(Q,"setStatus");function he(){const se=F?Math.floor((Date.now()-F)/1e3):0,de=String(Math.floor(
se/60)).padStart(2,"0"),Ee=String(se%60).padStart(2,"0");return`${de}:${Ee}`}l(he,"formatElapsed");function re(){
F||(F=Date.now());const se=X("lyria-elapsed");se&&(se.textContent=he()),D||(D=window.setInterval(()=>{
const de=X("lyria-elapsed");de&&(de.textContent=he())},1e3))}l(re,"startElapsedTimer");function be(){
D&&(window.clearInterval(D),D=null)}l(be,"stopElapsedTimer");function ve(){const se=X("lyria-play-bt\
n"),de=X("lyria-pause-btn"),Ee=X("lyria-stop-btn"),Te=X("lyria-reset-btn"),De=!!v,it=V==="streaming"||
V==="connecting";if(se){se.disabled=ee;const bt=se.querySelector("i");bt&&(bt.className="fas fa-play")}
de&&(de.disabled=ee||!it),Ee&&(Ee.disabled=ee||!De||!it),Te&&(Te.disabled=ee||!De||!it)}l(ve,"update\
TransportButtons");function Ie(){const se=X("lyria-save-btn");if(!se)return;const de=!!v&&V!=="idle"&&
V!=="connecting"&&V!=="error";se.classList.toggle("hidden",!de)}l(Ie,"updateSaveButton");function Ye(se,de){
const Ee=X("lyria-prompt-rows");if(!Ee)return;const Te=document.createElement("div");Te.className="f\
lex items-center gap-2",Te.innerHTML=`
                        <input type="text" value="${escapeHtml(se||"")}" placeholder="\u4F8B: minimal tec\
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
                    `;const De=Te.querySelector('input[type="range"]'),it=Te.querySelector(".lyria-w\
eight-label");De&&it&&De.addEventListener("input",()=>{it.textContent=parseFloat(De.value).toFixed(1)});
const bt=Te.querySelector(".lyria-prompt-remove");bt&&bt.addEventListener("click",()=>{Ee.querySelectorAll(
".lyria-prompt-row-wrap").length<=1||Te.remove()}),Te.classList.add("lyria-prompt-row-wrap"),Ee.appendChild(
Te)}l(Ye,"addPromptRow");function tt(){const se=document.querySelectorAll("#lyria-prompt-rows .lyria\
-prompt-row-wrap"),de=[];return se.forEach(Ee=>{const Te=Ee.querySelector('input[type="text"]'),De=Ee.
querySelector('input[type="range"]'),it=(Te?Te.value:"").trim();it&&de.push({text:it,weight:parseFloat(
De?De.value:1)||1})}),de}l(tt,"collectPrompts");function at(){const se={},de=l(ds=>{const di=X(ds);return di&&
di.value!==""?parseFloat(di.value):void 0},"num"),Ee=de("lyria-bpm");Ee!==void 0&&(se.bpm=Math.round(
Ee));const Te=de("lyria-guidance");Te!==void 0&&(se.guidance=Te);const De=de("lyria-density");De!==void 0&&
(se.density=De);const it=de("lyria-brightness");it!==void 0&&(se.brightness=it);const bt=de("lyria-t\
emperature");bt!==void 0&&(se.temperature=bt);const ut=X("lyria-scale");ut&&ut.value&&(se.scale=ut.value);
const At=X("lyria-mode");At&&At.value&&(se.music_generation_mode=At.value);const Kt=X("lyria-mute-ba\
ss"),mn=X("lyria-mute-drums"),qi=X("lyria-only-bass-drums");return Kt&&(se.mute_bass=Kt.checked),mn&&
(se.mute_drums=mn.checked),qi&&(se.only_bass_and_drums=qi.checked),se}l(at,"collectConfig");function Ct(){
[["lyria-bpm","lyria-bpm-label"],["lyria-guidance","lyria-guidance-label"],["lyria-density","lyria-d\
ensity-label"],["lyria-brightness","lyria-brightness-label"],["lyria-temperature","lyria-temperature\
-label"]].forEach(([de,Ee])=>{const Te=X(de),De=X(Ee);!Te||!De||Te.addEventListener("input",()=>{const it=parseFloat(
Te.value);De.textContent=de==="lyria-bpm"?String(Math.round(it)):it.toFixed(1)})})}l(Ct,"bindRangeLa\
bels");function Ut(){if(E){try{E.close()}catch{}E=null}M=!1,$=0}l(Ut,"resetPlayback");function Ft(){
if(L=!1,_&&typeof _.abort=="function")try{_.abort()}catch{}_=null}l(Ft,"closeStream");async function Gt(){
Ft(),_=new AbortController,L=!0;try{const se=await fetch(`/api/gemini/music/stream?session_id=${encodeURIComponent(
v)}`,ne({method:"GET",signal:_.signal,headers:{Accept:"text/event-stream"},cache:"no-store"}));if(!se.
ok){const De=await se.json().catch(()=>({}));throw new Error(De.error||"\u30B9\u30C8\u30EA\u30FC\u30E0\u63A5\u7D9A\u306B\u5931\u6557\u3057\u307E\u3057\u305F")}
const de=se.body.getReader(),Ee=new TextDecoder;let Te="";for(;L;){const{done:De,value:it}=await de.
read();if(De)break;Te+=Ee.decode(it,{stream:!0});const bt=Te.split(`

`);Te=bt.pop();for(const ut of bt){const At=ut.split(`
`).find(mn=>mn.startsWith("data: "));if(!At)continue;const Kt=At.slice(6);try{const mn=JSON.parse(Kt);
$e(mn)}catch{}}}}catch(se){if(se&&se.name==="AbortError")return;L&&(Q("\u30B9\u30C8\u30EA\u30FC\u30E0\u5207\u65AD\u3002\u518D\u63A5\u7D9A\u3057\u307E\u3059\u2026",
"connecting"),window.setTimeout(()=>{L&&v&&Gt()},1200))}finally{L=!1}}l(Gt,"openStream");function $e(se){
if(se&&se.snapshot){const de=se.status;if(de==="error"){Q("\u30A8\u30E9\u30FC","error"),be();return}
if(de==="closed"||de==="stopped"){Q("\u7D42\u4E86","closed"),be();return}Q(de==="paused"?"\u4E00\u6642\u505C\u6B62\u4E2D":
"\u63A5\u7D9A\u4E2D...",de==="paused"?"paused":"connecting");return}if(se&&se.audio){Q("\u518D\u751F\u4E2D...",
"streaming"),re(),_e(se.audio);return}if(se&&se.error){Q("\u30A8\u30E9\u30FC: "+se.error,"error"),be();
return}if(se&&se.final){Q("\u7D42\u4E86","closed"),be(),ve();return}}l($e,"handleStreamMessage");function _e(se){
if(!se)return;if(!E){const ut=window.AudioContext||window.webkitAudioContext;if(!ut)return;E=new ut(
{sampleRate:48e3}),M=!1,$=0}let de;try{const ut=atob(se);de=new Uint8Array(ut.length);for(let At=0;At<
ut.length;At++)de[At]=ut.charCodeAt(At)}catch{return}const Ee=new Int16Array(de.buffer),Te=Math.floor(
Ee.length/2);if(Te<1)return;const De=E.createBuffer(2,Te,48e3);for(let ut=0;ut<2;ut++){const At=De.getChannelData(
ut);for(let Kt=0;Kt<Te;Kt++)At[Kt]=Ee[Kt*2+ut]/32768}E.state==="suspended"&&E.resume();const it=E.createBufferSource();
it.buffer=De,it.connect(E.destination),M||($=E.currentTime+.08,M=!0);const bt=Math.max(E.currentTime,
$);it.start(bt),$=bt+De.duration}l(_e,"playChunk");async function Ve(se,de){const Ee=await fetch("/a\
pi/gemini/music/command",ne({method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(
Object.assign({session_id:v,type:se},de||{}))})),Te=await Ee.json().catch(()=>({}));if(!Ee.ok)throw new Error(
Te.error||"\u30B3\u30DE\u30F3\u30C9\u9001\u4FE1\u306B\u5931\u6557\u3057\u307E\u3057\u305F");return Te}
l(Ve,"apiCommand");async function ct(){if(ee)return;const se=tt();if(!se.length){showToast("\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u5165\u529B\
\u3057\u3066\u304F\u3060\u3055\u3044","warning",!0);return}ee=!0,ve(),Q("\u63A5\u7D9A\u4E2D...","con\
necting");try{const de=await fetch("/api/gemini/music/start",ne({method:"POST",headers:{"Content-Typ\
e":"application/json"},body:JSON.stringify({weighted_prompts:se,config:at()})})),Ee=await de.json().
catch(()=>({}));if(!de.ok)throw new Error(Ee.error||"\u30BB\u30C3\u30B7\u30E7\u30F3\u958B\u59CB\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
v=Ee.session_id,Y=at(),Q("\u63A5\u7D9A\u4E2D...","connecting"),Gt()}catch(de){Q("\u30A8\u30E9\u30FC: "+
de.message,"error"),showToast("Lyria RealTime: "+de.message,"error",!0)}finally{ee=!1,ve()}}l(ct,"st\
artSession");async function Pt(se){if(v){ee=!0,ve();try{await Ve("control",{action:se}),se==="PLAY"?
Q("\u518D\u751F\u4E2D...","streaming"):se==="PAUSE"?Q("\u4E00\u6642\u505C\u6B62\u4E2D","paused"):se===
"STOP"?Q("\u505C\u6B62\u4E2D","stopped"):se==="RESET_CONTEXT"&&Q("\u30B3\u30F3\u30C6\u30AD\u30B9\u30C8\u3092\u30EA\u30BB\u30C3\u30C8...",
"connecting")}catch(de){showToast("Lyria RealTime: "+de.message,"error",!0),Q("\u30A8\u30E9\u30FC: "+
de.message,"error")}finally{ee=!1,ve()}}}l(Pt,"control");async function Wt(){if(!v)return;const se=tt();
if(!se.length){showToast("\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"warning",!0);return}ee=!0;try{await Ve("prompts",{weighted_prompts:se}),Q("\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u9069\u7528\u3057\u307E\u3057\u305F",
V==="paused"?"paused":"streaming"),showToast("\u30D7\u30ED\u30F3\u30D7\u30C8\u3092\u9069\u7528\u3057\u307E\u3057\u305F",
"success")}catch(de){showToast("Lyria RealTime: "+de.message,"error",!0)}finally{ee=!1,ve()}}l(Wt,"a\
pplyPrompts");async function rn(){if(!v)return;const se=at(),de=Y||{},Ee=se.bpm!==void 0&&se.bpm!==de.
bpm,Te=se.scale!==void 0&&se.scale!==de.scale,De=Ee||Te;ee=!0;try{await Ve("config",{config:se,reset_context:De}),
Y=se,Q(De?"\u8A2D\u5B9A\u3092\u9069\u7528\u3057\u307E\u3057\u305F\uFF08\u30B3\u30F3\u30C6\u30AD\u30B9\u30C8\u3092\u30EA\u30BB\u30C3\u30C8\uFF09":
"\u8A2D\u5B9A\u3092\u9069\u7528\u3057\u307E\u3057\u305F",V==="paused"?"paused":"streaming"),showToast(
De?"\u8A2D\u5B9A\u3092\u9069\u7528\u3057\u307E\u3057\u305F\uFF08\u30B3\u30F3\u30C6\u30AD\u30B9\u30C8\u3092\u30EA\u30BB\u30C3\u30C8\uFF09":
"\u8A2D\u5B9A\u3092\u9069\u7528\u3057\u307E\u3057\u305F","success")}catch(it){showToast("Lyria RealT\
ime: "+it.message,"error",!0)}finally{ee=!1,ve()}}l(rn,"applyConfig");async function Ae(){if(v){ee=!0,
Q("\u4FDD\u5B58\u4E2D...","connecting"),ve();try{const se=await fetch("/api/gemini/music/save",ne({method:"\
POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({session_id:v,thread_id:currentThreadId||
null})})),de=await se.json().catch(()=>({}));if(!se.ok)throw new Error(de.error||"\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F");
Q("\u4FDD\u5B58\u3057\u307E\u3057\u305F","closed"),be(),showToast("\u30C1\u30E3\u30C3\u30C8\u306B\u4FDD\u5B58\u3057\u307E\u3057\u305F",
"success"),de.thread_id&&(currentThreadId=String(de.thread_id),history.pushState({},"","/c/"+de.thread_id),
get("welcome-screen").classList.add("hidden")),await loadMessages(de.thread_id||currentThreadId),ot(
!0)}catch(se){Q("\u30A8\u30E9\u30FC: "+se.message,"error"),showToast("Lyria RealTime: "+se.message,"\
error",!0)}finally{ee=!1,ve()}}}l(Ae,"saveSession");function Ce(){const se=X("lyria-prompt-rows");se&&
(se.innerHTML=""),Ye("",1),Y=null,F=0,["lyria-bpm","lyria-guidance","lyria-density","lyria-brightnes\
s","lyria-temperature"].forEach(Te=>{const De=X(Te);De&&(De.value=Te==="lyria-bpm"?"120":Te==="lyria\
-guidance"?"4":Te==="lyria-temperature"?"1.1":"0.5")});const de=X("lyria-scale");de&&(de.value="");const Ee=X(
"lyria-mode");Ee&&(Ee.value="QUALITY"),["lyria-mute-bass","lyria-mute-drums","lyria-only-bass-drums"].
forEach(Te=>{const De=X(Te);De&&(De.checked=!1)}),Ct()}l(Ce,"resetControls");function ot(se){Ft(),v&&
fetch("/api/gemini/music/cancel",ne({method:"POST",headers:{"Content-Type":"application/json"},body:JSON.
stringify({session_id:v})})).catch(()=>{}),v=null,L=!1,be(),Ut()}l(ot,"closeAndCleanup");async function zt(se){
if(!isLyriaRealtimeModel()){showToast("Lyria RealTime \u30E2\u30C7\u30EB\u3092\u9078\u629E\u3057\u3066\u304F\u3060\u3055\u3044",
"warning",!0);return}const de=String(se||"").trim(),Ee=X("lyria-prompt-rows");if(de&&Ee&&(Ee.innerHTML=
"",Ye(de,1)),v){await Wt();return}!de&&Ee&&!Ee.children.length&&Ye("ambient electronic",1),await ct()}
l(zt,"sendPromptFromChat");function ln(){const se=X("lyria-play-btn");se&&se.addEventListener("click",
()=>{if(!v){ct();return}Pt("PLAY")});const de=X("lyria-pause-btn");de&&de.addEventListener("click",()=>Pt(
"PAUSE"));const Ee=X("lyria-stop-btn");Ee&&Ee.addEventListener("click",()=>Pt("STOP"));const Te=X("l\
yria-reset-btn");Te&&Te.addEventListener("click",()=>Pt("RESET_CONTEXT"));const De=X("lyria-add-prom\
pt-btn");De&&De.addEventListener("click",()=>Ye("",1));const it=X("lyria-apply-prompts-btn");it&&it.
addEventListener("click",Wt);const bt=X("lyria-apply-config-btn");bt&&bt.addEventListener("click",rn);
const ut=X("lyria-save-btn");ut&&ut.addEventListener("click",Ae),Ct(),Ce(),window.openLyriaStudio=zt,
window.sendLyriaRealtimePrompt=zt}l(ln,"init");function ft(){ee||ot(!1)}return l(ft,"requestClose"),
{init:ln,open:zt,sendPromptFromChat:zt,requestClose:ft}})();ji.init(),window.closeLyriaStudio=()=>ji.
requestClose();const Oi=(()=>{const f="live-chat-turn-container",h=l(Y=>document.getElementById(Y),"\
$");function y(){const Y=h("chat-container");if(!Y)return null;const X=h("welcome-screen");X&&X.classList.
add("hidden");let ne=h(f);return ne||(ne=document.createElement("div"),ne.id=f,ne.className="live-ch\
at-turn max-w-3xl mx-auto w-full",Y.appendChild(ne)),ne}l(y,"ensureContainer");function v(){const Y=h(
"chat-container");Y&&(Y.scrollTop=Y.scrollHeight)}l(v,"scrollChat");function _(){L()}l(_,"reset");function L(){
const Y=h(f);Y&&Y.remove()}l(L,"clear");function E(Y,X){Y&&(Y.querySelectorAll(".live-chat-row.is-ac\
tive").forEach(ne=>{ne!==X&&ne.classList.remove("is-active")}),X&&X.classList.add("is-active"))}l(E,
"markLatestActive");function M(Y,X){const ne=document.createElement("div");return ne.dataset.liveRole=
Y,X&&(ne.dataset.liveTurnId=String(X)),ne.className=Y==="user"?"live-chat-row flex justify-end":"liv\
e-chat-row flex justify-start",Y==="user"?ne.innerHTML='<div class="max-w-[85%] rounded-2xl px-4 py-\
2.5 bg-blue-600/85 text-white text-sm shadow"><div class="live-chat-badge"><span class="audio-live-d\
ot"></span><span>Live \u767A\u8A71</span></div><div class="live-chat-text whitespace-pre-wrap break-words"></d\
iv></div>':ne.innerHTML='<div class="max-w-[90%] rounded-2xl px-4 py-3 bg-gray-800/85 border border-\
gray-700/80 text-gray-100 text-sm shadow"><div class="live-chat-badge"><span class="audio-live-dot">\
</span><span>Live \u5FDC\u7B54</span></div><div class="live-chat-thought hidden"></div><div class="live-chat-t\
ext whitespace-pre-wrap break-words"></div></div>',ne}l(M,"buildRow");function $(Y,X){const ne=String(
X);return Array.from(Y.children).find(Q=>Q.dataset&&Q.dataset.liveTurnId===ne)||null}l($,"findTurnRo\
w");function F(Y,X,ne){if(!Y||!ne||!String(ne).trim())return;const Q=y();if(!Q)return;let he=$(Q,Y);
he||(he=M(X==="user"?"user":"assistant",Y),Q.appendChild(he));const re=he.querySelector(".live-chat-\
text");re&&(re.textContent=String(ne)),E(Q,he),v()}l(F,"upsertTurn");function D(Y,X){if(!Y||!X||!String(
X).trim())return;const ne=y();if(!ne)return;let Q=$(ne,Y);Q||(Q=M("assistant",Y),ne.appendChild(Q));
const he=Q.querySelector(".live-chat-thought");he&&(he.textContent=String(X),he.classList.remove("hi\
dden")),E(ne,Q),v()}l(D,"upsertThought");function V(Y,X){if(!X||!String(X).trim())return;const ne=y();
if(!ne)return;const Q=Y==="user"?'[data-live-role="user"]':'[data-live-role="assistant"]';let he=ne.
querySelector(Q);he||(he=M(Y==="user"?"user":"assistant",null),ne.appendChild(he));const re=he.querySelector(
".live-chat-text");re&&(re.textContent=String(X)),E(ne,he),v()}l(V,"log");function ee(Y){if(!Y||!String(
Y).trim())return;const X=y();if(!X)return;let ne=X.querySelector('[data-live-role="assistant"]');if(ne||
(V("assistant","\u2026"),ne=X.querySelector('[data-live-role="assistant"]')),!ne)return;const Q=ne.querySelector(
".live-chat-thought");Q&&(Q.textContent=String(Y),Q.classList.remove("hidden")),v()}return l(ee,"log\
Thought"),window.LiveChatTranscript={reset:_,clear:L,log:V,logThought:ee,upsertTurn:F,upsertThought:D},
{reset:_,clear:L,log:V,logThought:ee,upsertTurn:F,upsertThought:D}})();(()=>{const f=l(F=>document.getElementById(
F),"$");let h=!1,y=null;function v(){const F=f("audio-settings-popover"),D=f("audio-settings-trigger");
!F||h||(typeof closeMinimalOptions=="function"&&closeMinimalOptions(),typeof hideThinkingSlider=="fu\
nction"&&hideThinkingSlider(),y&&(clearTimeout(y),y=null),F.classList.remove("hidden"),h=!0,D&&D.setAttribute(
"aria-expanded","true"),requestAnimationFrame(()=>{requestAnimationFrame(()=>{h&&F.classList.add("is\
-open")})}))}l(v,"open");function _(){const F=f("audio-settings-popover"),D=f("audio-settings-trigge\
r");!F||!h||(h=!1,F.classList.remove("is-open"),D&&D.setAttribute("aria-expanded","false"),y&&clearTimeout(
y),y=setTimeout(()=>{h||F.classList.add("hidden"),y=null},260))}l(_,"close");function L(){h?_():v()}
l(L,"toggle");function E(){var Y,X,ne;const F=typeof getAudioUiMode=="function"?getAudioUiMode():"no\
ne",D=f("sts-mode-label"),V=f("audio-settings-summary-text");if(!V)return;const ee=[];if(F==="live-h\
ybrid"||F==="voice-only"){const Q=f("model-select")?f("model-select").value:"",he=typeof OPENAI_LIVE_STS_MODELS!=
"undefined"&&OPENAI_LIVE_STS_MODELS.has(Q),re=f("sts-live-mode"),be=he&&!!(re&&re.value==="translate");
D&&(isGeminiLiveTranslateModel()||Q==="gpt-realtime-translate"||be?D.textContent="Translate":isGeminiLiveTranscribeModel()||
isXaiLiveTranscribeModel()||isTranscriptionModel()?D.textContent="STT":D.textContent="Live");const ve=f(
"sts-voice-wrap"),Ie=f("sts-voice");ve&&!ve.classList.contains("hidden")&&Ie&&Ie.value&&ee.push(((Y=
Ie.options[Ie.selectedIndex])==null?void 0:Y.text)||Ie.value);const Ye=f("sts-lang-wrap"),tt=f("sts-\
target-lang");Ye&&!Ye.classList.contains("hidden")&&tt&&ee.push(`\u2192 ${((X=tt.options[tt.selectedIndex])==
null?void 0:X.text)||tt.value}`);const at=f("sts-speed-wrap"),Ct=f("sts-speed");at&&!at.classList.contains(
"hidden")&&Ct&&ee.push(`${Number(Ct.value||1).toFixed(2)}x`),he&&ee.push(be?"\u540C\u6642\u901A\u8A33":
"\u540C\u6642\u767A\u8A71")}else if(F==="tts"){D&&(D.textContent="TTS");const Q=f("tts-voice");Q&&Q.
value&&ee.push(((ne=Q.options[Q.selectedIndex])==null?void 0:ne.text)||Q.value);const he=f("tts-spee\
d");he&&!he.disabled&&ee.push(`${Number(he.value||1).toFixed(2)}x`)}else if(F==="asr"){D&&(D.textContent=
"ASR");const Q=f("sarashina-asr-format");Q&&Q.value&&ee.push(Q.value)}else if(F==="lyria"){D&&(D.textContent=
"Music");const Q=f("music-instrumental");ee.push(Q&&Q.checked?"\u30A4\u30F3\u30B9\u30C8\u30A5\u30EB\u30E1\u30F3\u30BF\u30EB":
"\u30DC\u30FC\u30AB\u30EB\u3042\u308A")}else if(F==="lyria-realtime"){D&&(D.textContent="Lyria Live");
const Q=f("lyria-bpm");Q&&ee.push(`${Q.value} BPM`)}V.textContent=ee.length?ee.join(" \xB7 "):"\u8A2D\u5B9A"}
l(E,"updateSummary");function M(F){F==="none"&&_(),E()}l(M,"syncModel");function $(){const F=f("audi\
o-settings-trigger"),D=f("audio-settings-summary"),V=f("audio-settings-popover-close"),ee=f("audio-s\
ettings-popover");F&&F.addEventListener("click",Y=>{Y.stopPropagation(),L()}),D&&D.addEventListener(
"click",Y=>{Y.stopPropagation(),L()}),V&&V.addEventListener("click",()=>_()),ee&&(ee.addEventListener(
"change",Y=>{Y&&Y.target&&Y.target.id==="sts-live-mode"&&typeof updateStsOptions=="function"&&updateStsOptions(),
E()}),ee.addEventListener("input",()=>E())),document.addEventListener("click",Y=>{if(!h)return;const X=f(
"audio-composer-wrap");X&&!X.contains(Y.target)&&_()}),document.addEventListener("keydown",Y=>{h&&Y.
key==="Escape"&&_()}),window.AudioSettingsPopover={open:v,close:_,toggle:L,updateSummary:E,syncModel:M},
window.VoiceStudioOpen=!1,window.VoiceStudio={open:v,close:_,closeIfOpen:_,log:Oi.log,logThought:Oi.
logThought,isStudioMode:l(()=>isStsModel(),"isStudioMode"),syncDock:l(()=>E(),"syncDock")},E()}return l(
$,"init"),{init:$,open:v,close:_,toggle:L,updateSummary:E,syncModel:M}})().init();let pn=null;function ms(){
if(pn&&(pn.stop(),pn=null),qn){try{qn.pause()}catch{}try{qn.src=""}catch{}qn=null}}l(ms,"stopStsPlay\
back");function Ni(){if(Lt.isActive()){Lt._cancel();return}Mt&&Mt.state==="recording"&&(si=!0,Mt.stop())}
l(Ni,"cancelRecording");function Ri(){const f=isStsModel(),h=navigator.mediaDevices&&navigator.mediaDevices.
getSupportedConstraints?navigator.mediaDevices.getSupportedConstraints():{},y={channelCount:1};return f&&
!isTranscriptionModel()&&!isGeminiLiveTranscribeModel()&&!isXaiLiveTranscribeModel()?(h.echoCancellation!==
!1&&(y.echoCancellation=!0),h.noiseSuppression!==!1&&(y.noiseSuppression=!0),h.autoGainControl!==!1&&
(y.autoGainControl=!0),{audio:y}):f?{audio:!0}:(h.echoCancellation&&(y.echoCancellation=!1),h.noiseSuppression&&
(y.noiseSuppression=!1),h.autoGainControl&&(y.autoGainControl=!1),{audio:y})}l(Ri,"getMicCaptureCons\
traints"),get("mic-btn").onclick=async()=>{if(abortController){showToast("\u56DE\u7B54\u751F\u6210\u4E2D\u3067\u3059\u3002\u5B8C\u4E86\u307E\u3067\u304A\u5F85\u3061\u3044\u305F\u3060\u304F\u304B\u3001\u505C\u6B62\u3057\u3066\u304F\
\u3060\u3055\u3044\u3002","warning",!0);return}if(uploadProgressState.active>0){showToast("\u30D5\u30A1\u30A4\u30EB\u306E\u9001\u4FE1\u30FB\u51E6\
\u7406\u4E2D\u3067\u3059\u3002\u3057\u3070\u3089\u304F\u304A\u5F85\u3061\u304F\u3060\u3055\u3044\u3002",
"warning",!0);return}if(Lt.isActive()){if(!Lt.capturing){await Lt.enableMicCapture();return}get("mic\
-btn").classList.remove("bg-red-600","animate-pulse","is-live-active"),get("mic-btn").classList.add(
"bg-gray-700"),Lt.stop();return}if(Mt&&Mt.state==="recording"){Mt.stop(),get("mic-btn").classList.remove(
"bg-red-600","animate-pulse"),get("mic-btn").classList.add("bg-gray-700"),isStsModel()||un("\u9332\u97F3\u3092\u51E6\u7406\u4E2D\u2026",
"processing"),isStsModel()&&setStsStatus("Processing...",!0);return}try{if(isStsModel())try{const y=new Audio;
y.src="data:audio/wav;base64,UklGRiQAAABXQVZFRm10IBAAAAABAAEARKwAAIhYAQACABAAZGF0YQAAAAA=",y.play().
catch(()=>{})}catch{}if(isRealtimeSessionModel()){await Lt.start();return}isStsModel()||(Ii(),un("\u9332\u97F3\
\u6E96\u5099\u4E2D\u2026","processing"));const f=await navigator.mediaDevices.getUserMedia(Ri());Mt=
new MediaRecorder(f),Fn=[],si=!1;const h=isStsModel();Mt.ondataavailable=y=>Fn.push(y.data),Mt.onstop=
async()=>{if(si){Fn=[],get("file-preview").classList.add("hidden"),f.getTracks().forEach(E=>E.stop()),
zn(),xn(),h||(un("\u9332\u97F3\u3092\u30AD\u30E3\u30F3\u30BB\u30EB\u3057\u307E\u3057\u305F","idle"),
Wn=setTimeout(()=>un("","hidden"),900)),isStsModel()&&setStsStatus("Canceled",!1),setTimeout(()=>{isStsModel()&&
setStsStatus("Tap to speak",!1)},800);return}const y=new Blob(Fn,{type:"audio/webm"}),v=new File([y],
"recording.webm",{type:"audio/webm"}),_=new FormData;_.append("file",v),get("file-preview").classList.
remove("hidden");const L=h;get("file-name").innerText=L?"Processing voice...":"Transcribing...";try{
if(L){if(!currentThreadId){const Q=await(await apiFetch(CHAT_CONFIG.urls.handleThreads,{method:"POST",
headers:{"Content-Type":"application/json"},body:JSON.stringify({is_temporary:temporaryChatEnabled})})).
json();currentThreadId=Q.id!==null&&Q.id!==void 0?String(Q.id):Q.id,setTemporaryChatUiState(!!(Q&&Q.
is_temporary)),setCurrentChatHeaderTitle(Q&&Q.title),applyTemporaryChatRuntimeMeta(Q||{}),ensureTemporaryChatHeartbeat(
!0),history.pushState({},"","/c/"+Q.id),get("welcome-screen").classList.add("hidden")}currentThreadId&&
activeSkill&&(threadSkillMap[currentThreadId]=activeSkill,pendingSkillForNewThread=null),_.append("m\
odel",get("model-select").value),_.append("thread_id",currentThreadId),get("sts-voice")&&_.append("s\
ts_voice",get("sts-voice").value||""),get("sts-reasoning-effort")&&_.append("sts_reasoning_effort",get(
"sts-reasoning-effort").value||""),get("sts-speed")&&_.append("sts_speed",get("sts-speed").value||""),
get("sts-rate-in")&&_.append("sts_rate_in",get("sts-rate-in").value||""),get("sts-rate-out")&&_.append(
"sts_rate_out",get("sts-rate-out").value||""),get("sts-thinking-level")&&_.append("sts_thinking_leve\
l",get("sts-thinking-level").value||""),get("sts-include-thoughts")&&_.append("sts_include_thoughts",
get("sts-include-thoughts").checked?"true":""),setStsStatus("Sending audio...",!0);const E=await apiFetch(
"/sts",{method:"POST",body:_});if(!E.ok){const ne=await E.json().catch(()=>({}));throw new Error(ne.
error||"Speech-to-speech failed")}const M=E.body.getReader(),$=new TextDecoder;let F="",D=null,V=null;
stsOpt("sts-auto-play")&&(V=new Pn,pn=V),setStsStatus(isTranscriptionModel()?"Transcribing...":"Proc\
essing audio...",!0);let ee=!0,Y="",X="";for(;;){const{done:ne,value:Q}=await M.read();if(ne)break;F+=
$.decode(Q,{stream:!0});const he=F.split(`
`);F=he.pop();for(const re of he){if(!re.trim())continue;const be=JSON.parse(re);if(be.error)throw new Error(
be.error);be.audio_delta&&V&&(ee&&(setStsStatus("Playing response...",!1),ee=!1),await V.addChunk(be.
audio_delta)),be.input_delta&&(Y+=be.input_delta,window.VoiceStudio&&window.VoiceStudio.log("user",Y)),
be.transcript_delta&&(X+=be.transcript_delta,window.VoiceStudio&&window.VoiceStudio.log("assistant",
X)),(be.final||be.audio_url)&&(D=be)}}window.VoiceStudio&&!Y.trim()&&window.VoiceStudio.log("user","\
\uFF08\u97F3\u58F0\u30E1\u30C3\u30BB\u30FC\u30B8\uFF09"),D&&(D.audio_url||D.transcription_only)&&(stsOpt(
"sts-auto-restart")&&isStsModel()?setTimeout(()=>{setStsStatus("Listening...",!0),get("mic-btn").click()},
500):setStsStatus("Tap to speak",!1),await loadMessages(currentThreadId))}else{const E=get("set-mic-\
transcribe-mode");if(!!(E&&E.value==="llm")&&!supportsAudioInputModel()){showToast("\u73FE\u5728\u306E\u30E2\u30C7\u30EB\u306FLLM\u97F3\u58F0\u6587\u5B57\u8D77\u3053\
\u3057\uFF08\u97F3\u58F0\u5165\u529B\uFF09\u306B\u5BFE\u5FDC\u3057\u3066\u3044\u307E\u305B\u3093","e\
rror",!0);return}_.append("llm_model",get("model-select")&&get("model-select").value||"");const F=await(await apiFetch(
CHAT_CONFIG.urls.transcribe,{method:"POST",body:_})).json();if(F.transcript){const D=get("prompt-inp\
ut");D.value+=(D.value?" ":"")+F.transcript,D.style.height="auto",D.style.height=D.scrollHeight+"px"}else
showToast(F.error||"Transcription failed","error",!0)}}catch(E){showToast("Audio processing error: "+
E.message,"error",!0)}finally{get("file-preview").classList.add("hidden"),f.getTracks().forEach(E=>E.
stop()),zn(),xn(),L||un("","hidden"),L&&setStsStatus("Tap to speak",!1)}},Mt.start(),get("mic-btn").
classList.remove("bg-gray-700"),get("mic-btn").classList.add("bg-red-600","animate-pulse"),isStsModel()||
(un("\u9332\u97F3\u4E2D\u2026","recording"),ss(f)),as(f),isStsModel()&&setStsStatus("Recording... Ta\
p to stop",!0)}catch{xn(),isStsModel()||un("","hidden"),alert("Microphone access denied or not avail\
able.")}};const In=l((f,h)=>{if(!f)return;const y=f.querySelector("span");y?y.textContent=h:f.textContent=
h},"setLibBtnLabel");window.updateLibSelectionUi=function(){lib.selected||(lib.selected=new Set);const f=lib.
selected.size,h=get("lib-del-btn"),y=get("lib-download-btn"),v=get("lib-attach-btn"),_=get("lib-rena\
me-btn"),L=get("lib-usage-btn");if(h&&(h.disabled=f===0,In(h,f?`\u524A\u9664 (${f})`:"\u524A\u9664")),
y&&(y.disabled=f===0,In(y,f?`\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9 (${f})`:"\u30C0\u30A6\u30F3\u30ED\u30FC\u30C9")),
v&&(v.disabled=f===0,In(v,f?`\u6DFB\u4ED8 (${f})`:"\u6DFB\u4ED8")),_&&(_.disabled=f!==1,In(_,"\u540D\u524D\u5909\u66F4")),
L&&(L.disabled=f!==1,In(L,"\u4F7F\u7528\u30C1\u30E3\u30C3\u30C8")),lib.modal){const E=window.matchMedia(
"(max-width: 768px)").matches;lib.modal.classList.toggle("lib-selecting",E&&f>0)}};function Bi(f){lib.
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
"skill-inst").value;if(f&&y){const v=editingSkillUuid?"PUT":"POST",_=editingSkillUuid?`/api/skills/${editingSkillUuid}`:
CHAT_CONFIG.urls.handleSkills;await apiFetch(_,{method:v,headers:{"Content-Type":"application/json"},
body:JSON.stringify({name:f,description:h,instruction:y})}),window.closeSkillModal(),loadSkills(),editingSkillUuid&&
activeSkill&&activeSkill.uuid===editingSkillUuid&&(activeSkill.name=f,activeSkill.instruction=y,applyActiveSkill(
activeSkill))}else alert("Name and Instruction are required.")},document.addEventListener("click",function(f){
if(f.target.closest(".edit-btn")){const y=f.target.closest(".edit-btn").getAttribute("data-id");beginEditMessage(
y)}if(f.target.closest(".code-toggle")){const h=f.target.closest(".code-toggle"),y=h.closest(".code-\
wrapper");if(!y)return;const v=y.classList.toggle("collapsed");y.setAttribute("data-collapsed",v?"tr\
ue":"false"),h.setAttribute("aria-expanded",v?"false":"true"),h.innerHTML=v?'<i class="fas fa-chevro\
n-down"></i>':'<i class="fas fa-chevron-up"></i>',h.title=v?"\u5C55\u958B":"\u6298\u308A\u305F\u305F\u3080",
h.setAttribute("aria-label",v?"\u5C55\u958B":"\u6298\u308A\u305F\u305F\u3080")}if(f.target.closest("\
.download-btn")){const h=f.target.closest(".download-btn"),y=h.getAttribute("data-code"),v=(h.getAttribute(
"data-lang")||"txt").toLowerCase();if(y)try{const _=decodeURIComponent(y),L=new Blob([_],{type:"text\
/plain"}),E=URL.createObjectURL(L),M=document.createElement("a");M.href=E;let F={python:"py",javascript:"\
js",typescript:"ts",markdown:"md",html:"html",css:"css",json:"json",xml:"xml",sql:"sql",bash:"sh",sh:"\
sh",shell:"sh",zsh:"sh",c:"c",cpp:"cpp",csharp:"cs",cs:"cs",java:"java",kotlin:"kt",swift:"swift",go:"\
go",rust:"rs",ruby:"rb",php:"php",perl:"pl",lua:"lua",r:"r",matlab:"m",yaml:"yaml",yml:"yaml",toml:"\
toml",ini:"ini",plaintext:"txt",text:"txt"}[v]||v;(v.length>8||/[^a-z0-9]/.test(v))&&(F="txt");let D=`\
code.${F}`;v==="dockerfile"&&(D="Dockerfile"),v==="makefile"&&(D="Makefile"),M.download=D,document.body.
appendChild(M),M.click(),document.body.removeChild(M),URL.revokeObjectURL(E)}catch(_){console.error(
"Download failed",_)}}if(f.target.closest(".coding-target-btn")&&selectCodingTargetFromButton(f.target.
closest(".coding-target-btn")),f.target.closest(".copy-btn")){const h=f.target.closest(".copy-btn"),
y=h.getAttribute("data-code");y&&window.copyCode(h,y)}if(f.target.closest(".html-preview-btn")){const y=f.
target.closest(".html-preview-btn").getAttribute("data-code");y&&openHtmlCodePreview(y)}if(f.target.
closest(".canvas-preview-btn")){const h=f.target.closest(".canvas-preview-btn");previewCanvasCodeFromButton(
h)}}),document.querySelectorAll(".modal-overlay").forEach(f=>{f.addEventListener("click",h=>{h.target===
f&&hi(f.id)})}),currentThreadId?loadMessages(currentThreadId):schedulePromptTokenEstimate(!0)});function updateFilePreview(){
const e=get("file-preview"),t=get("file-name"),n=get("upload-total-progress"),i=get("upload-total-pr\
ogress-bar"),a=get("file-preview-thumbs"),o=get("upload-modal-status-text"),r=get("upload-modal-tota\
l-progress"),c=get("upload-modal-total-progress-bar");if(!e||!t)return;if(a){const C=document.querySelectorAll(
"#upload-list .upload-row");a.innerHTML="",C.forEach((A,O)=>{const N=A.getAttribute("data-local-url"),
U=A.getAttribute("data-filename"),P=A.querySelector("img.upload-preview")!==null;let j;if(P){let T=N;
if(!T&&U){const I=U.replace(/^\d+\//,"");T=buildAttachmentPreviewUrl(I)}T&&(j=document.createElement(
"img"),j.src=T,j.className="thumb-item shadow-sm",j.dataset.viewerSrc=T,j.dataset.viewerFilename=U||
T.split("/").pop(),j.uploadRow=A,j.onclick=function(I){I.preventDefault(),openImageViewer(this.dataset.
viewerSrc,".thumb-item",this)},j.onerror=function(){this.parentElement.replaceChild(d("ERR"),this)})}
j||(j=d("FILE")),j.style.animationDelay=`${O*32}ms`,a.appendChild(j)}),C.length>0?a.classList.remove(
"hidden"):a.classList.add("hidden")}function d(C){const A=document.createElement("div");return A.className=
"thumb-item bg-gray-800 flex items-center justify-center text-gray-500 text-[9px] shadow-sm font-bol\
d",A.innerText=C,A}l(d,"createFileThumb");const u=collectImageUrlsForSend(),m=uploadProgressState.total,
g=uploadProgressState.completed,b=uploadProgressState.active;m===0&&(e.classList.add("hidden"),n&&n.
classList.add("hidden"),r&&r.classList.add("hidden"),a&&a.classList.add("hidden"));const w=get("send\
-btn"),x=get("mic-btn"),k=get("mask-btn"),S=isStopMode;if(b>0?(w&&(w.disabled=!0),x&&(x.disabled=!0),
k&&(k.disabled=!0)):S||(w&&(w.disabled=!1),x&&(x.disabled=!1),k&&(k.disabled=!1)),b>0){const C=`Prep\
aring... (${g}/${m})`;e.classList.remove("hidden"),t.innerText=C,o&&(o.innerText=`(${g}/${m})`);let A=g*
100,O=0;for(let P in uploadProgressState.perFilePct)A+=uploadProgressState.perFilePct[P],O++;const N=m>
0?A/(m*100)*100:0,U=`${Math.min(100,N)}%`;n&&i&&(n.classList.remove("hidden"),i.style.width=U),r&&c&&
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
o<=1)return;const r=(n-a)/2,c=(i-o)/2,d=a*markerView.scale,u=o*markerView.scale,m=Math.min(n*.45,Math.
max(24,n*.12)),g=Math.min(i*.45,Math.max(24,i*.12)),b=m-r-d,w=n-m-r,x=g-c-u,k=i-g-c,S=l((C,A,O)=>Number.
isFinite(C)?A>O?(A+O)/2:Math.min(O,Math.max(A,C)):0,"clampOffset");markerView.offsetX=S(markerView.offsetX,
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
height);const n=l((r,c,d=null,u=!1)=>{if(!r)return;const m=Math.max(0,r.x),g=Math.max(0,r.y),b=Math.
max(1,r.w),w=Math.max(1,r.h);d&&(t.fillStyle=d,t.fillRect(m,g,b,w)),t.save(),u&&t.setLineDash([6,4]),
t.strokeStyle=c,t.lineWidth=2,t.strokeRect(m+.5,g+.5,Math.max(1,b-1),Math.max(1,w-1)),t.restore()},"\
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
o),u=normalizeAttachmentDisplayName(r)||getAttachmentNameForPath(c),m=t.get(c);if(m===void 0){const w=e.
length;t.set(c,w),e.push({path:c,source:d,name:u});return}const g=e[m];if(!g)return;const b=normalizeAttachmentSource(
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
max(1,Math.floor(o.clientWidth)),m=Math.max(1,Math.floor(o.clientHeight));r.width=u,r.height=m,r.style.
width=`${u}px`,r.style.height=`${m}px`,r.style.left="0px",r.style.top="0px",c&&(c.width=u,c.height=m,
c.style.width=`${u}px`,c.style.height=`${m}px`,c.style.left="0px",c.style.top="0px"),markerState.naturalWidth=
o.naturalWidth||u,markerState.naturalHeight=o.naturalHeight||m;const g=r.getContext("2d");g&&g.clearRect(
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
"gif"].includes(r),d=buildFileUrl(e),u=c?buildAttachmentPreviewUrl(e):d,m=`lib_${Date.now()}_${Math.
random().toString(36).slice(2,8)}`,g=document.createElement("div");g.className="upload-row ui-enter \
bg-gray-900/60 rounded p-2",g.dataset.uploadId=m,g.setAttribute("data-filename",e),g.dataset.fileSource=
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
g)||o));const C=g.querySelector(".upload-send-name");C&&(C.onclick=()=>promptRowAttachmentName(g));const A=g.
querySelector(".upload-remove");A&&(A.onclick=()=>{uploadCancelTokens.add(m),browserFastLocalFiles.delete(
m),waifu2xLocalFiles.delete(m),decrementUploadTotal(m);const U=g.getAttribute("data-filename");U&&(currentImageUrls=
currentImageUrls.filter(P=>P!==U)),setRowMarkerState(g,!1),g.remove(),updateFilePreview(),i.children.
length===0&&(i.innerHTML='<div class="text-xs text-gray-500">\u307E\u3060\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u304C\u3042\u308A\u307E\u305B\u3093\u3002</div>')});
const O=g.querySelector(".upload-marker");O&&(O.onclick=()=>openMarkerModalForRow(g));const N=g.querySelector(
".upload-denoise");return N&&(N.onclick=()=>openAnimeDenoiseForRow(g)),setAttachmentSourceForPath(e,
n),setAttachmentNameForPath(e,o),i.appendChild(g),{row:g,bar:g.querySelector(".upload-progress > div"),
status:g.querySelector(".upload-status"),uploadId:m}}l(addStoredUploadRow,"addStoredUploadRow");function addUploadRow(e){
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
"";let m="";r?(m=URL.createObjectURL(e),c=`<img src="${m}" class="upload-preview w-12 h-12 object-co\
ver rounded border border-gray-700 cursor-pointer" alt="${o}">`):(m=URL.createObjectURL(e),c='<div c\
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
            `,m&&i.setAttribute("data-local-url",m);const g=i.querySelector(".upload-preview");g&&(g.
onclick=()=>{const S=i.getAttribute("data-filename"),C=S?buildFileUrl(S):i.getAttribute("data-local-\
url"),A=normalizeAttachmentDisplayName(i.dataset.displayName)||e.name||S||"";openFileViewer(C,A)});const b=i.
querySelector(".upload-remove");b&&(b.onclick=()=>{uploadCancelTokens.add(n),browserFastLocalFiles.delete(
n),waifu2xLocalFiles.delete(n),decrementUploadTotal(n);const S=i.getAttribute("data-local-url");S&&URL.
revokeObjectURL(S);const C=i.getAttribute("data-filename");C&&(currentImageUrls=currentImageUrls.filter(
A=>A!==C)),setRowMarkerState(i,!1),i.remove(),updateFilePreview(),t.children.length===0&&(t.innerHTML=
'<div class="text-xs text-gray-500">\u307E\u3060\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u304C\u3042\u308A\u307E\u305B\u3093\u3002</div>')});
const w=i.querySelector(".upload-marker");w&&(w.onclick=()=>openMarkerModalForRow(i));const x=i.querySelector(
".upload-denoise");x&&(x.onclick=()=>openAnimeDenoiseForRow(i));const k=i.querySelector(".upload-sen\
d-name");return k&&(k.onclick=()=>promptRowAttachmentName(i)),t.appendChild(i),{uploadId:n,row:i,status:i.
querySelector(".upload-status"),bar:i.querySelector(".upload-progress > div")}}l(addUploadRow,"addUp\
loadRow");const CHUNK_THRESHOLD_BYTES=20*1024*1024;async function uploadFileChunked(e,t){if(isUploadCancelled(
t)||!e)return!1;let n=!1;window.ConnectionMonitor&&(window.ConnectionMonitor.operationStarted(),n=!0);
try{const i=await apiFetch("/upload/init",{method:"POST",headers:{"Content-Type":"application/json",
"X-CSRF-Token":csrfToken},body:JSON.stringify({filename:e.name,size:e.size})}),a=await i.json();if(!i.
ok){const g=a&&a.error?a.error:"\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u306B\u5931\u6557\u3057\u307E\u3057\u305F";
return t&&t.status&&(t.status.textContent="\u5931\u6557"),showToast(g,"error",!0),!1}const o=a.upload_id,
r=a.chunk_size||10*1024*1024,c=Math.ceil(e.size/r);for(let g=0;g<c;g++){const b=g*r,w=Math.min(e.size,
b+r),x=e.slice(b,w);if(!await new Promise(S=>{const C=new XMLHttpRequest;C.open("POST","/upload/chun\
k",!0),C.setRequestHeader("X-CSRF-Token",csrfToken),C.upload.onprogress=O=>{if(O.lengthComputable&&t&&
t.bar){const N=b+O.loaded,U=Math.min(100,Math.floor(N/e.size*100));t.bar.style.width=`${U}%`,t.status&&
(t.status.textContent=`${U}%`),t.uploadId&&updateGlobalUploadProgress(t.uploadId,U)}window.ConnectionMonitor&&
window.ConnectionMonitor.reportActivity()},C.onload=()=>{C.status>=200&&C.status<300?S(!0):S(!1)},C.
onerror=()=>S(!1);const A=new FormData;A.append("upload_id",o),A.append("index",String(g)),A.append(
"total",String(c)),A.append("chunk",x,e.name),C.send(A)}))return t&&t.status&&(t.status.textContent=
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
filenames)&&u.filenames.length?u.filenames:[u.filename]).forEach(w=>addLibraryFileFromPath(w)),!0}const m=u&&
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
o),c=l((u,m)=>{for(let g=0;g<m.length;g++)r.setUint8(u+g,m.charCodeAt(g))},"writeString");c(0,"RIFF"),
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
m&&(m.outerHTML=u);const g=e.row.querySelector(".upload-preview");g&&(g.onclick=()=>{const x=e.row.getAttribute(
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
r=markerView.scale,c={x:0,y:0},d={x:0,y:0},u=[],m=16,g="",b=null,w=null,x=null,k=null,S=null,C=!1,A=null;
const O=l(Z=>{const ie=e.getBoundingClientRect(),le=(Z.clientX-ie.left)*(e.width/ie.width),xe=(Z.clientY-
ie.top)*(e.height/ie.height);return{x:le,y:xe}},"getPoint"),N=l((Z,ie)=>({x:(Z.x+ie.x)/2,y:(Z.y+ie.y)/
2}),"getMid"),U=l((Z,ie)=>Math.hypot(Z.x-ie.x,Z.y-ie.y),"getDist");let P=!1;const j=l(()=>{w||(w=document.
createElement("canvas"),x=w.getContext("2d")),k||(k=document.createElement("canvas"),S=k.getContext(
"2d")),(w.width!==e.width||w.height!==e.height)&&(w.width=e.width,w.height=e.height),(k.width!==e.width||
k.height!==e.height)&&(k.width=e.width,k.height=e.height)},"ensureDrawBuffers"),T=l(()=>{if(!t||!w||
!k)return;const Z=markerState.maskMode?1:Math.max(MARKER_OPACITY_MIN_ALPHA,Math.min(1,Number(markerState.
opacity)||.6));t.clearRect(0,0,e.width,e.height),t.drawImage(w,0,0),t.save(),t.globalAlpha=Z,t.drawImage(
k,0,0),t.restore()},"renderDrawPreview"),I=l(()=>{S&&(S.strokeStyle=g,S.fillStyle=g,S.lineWidth=m,S.
lineCap="round",S.lineJoin="round")},"applyMarkerBrush"),B=l(Z=>{if(!Z)return!1;if(u.length===0)return u.
push(Z),!0;const ie=u[u.length-1],le=Z.x-ie.x,xe=Z.y-ie.y,fe=Math.hypot(le,xe),ue=Math.max(.35,m*.04);
if(fe<ue)return!1;const oe=Math.max(1,m*.25),ge=Math.max(1,Math.ceil(fe/oe));for(let ye=1;ye<=ge;ye++){
const me=ye/ge;u.push({x:ie.x+le*me,y:ie.y+xe*me})}return!0},"appendStrokePoint"),H=l(()=>{if(S&&(S.
clearRect(0,0,k.width,k.height),u.length!==0)){if(I(),u.length===1){const Z=u[0];S.beginPath(),S.arc(
Z.x,Z.y,m/2,0,Math.PI*2),S.fill();return}if(S.beginPath(),S.moveTo(u[0].x,u[0].y),u.length===2)S.lineTo(
u[1].x,u[1].y);else{for(let le=1;le<u.length-2;le++){const xe=u[le],fe=u[le+1],ue=N(xe,fe);S.quadraticCurveTo(
xe.x,xe.y,ue.x,ue.y)}const Z=u[u.length-2],ie=u[u.length-1];S.quadraticCurveTo(Z.x,Z.y,ie.x,ie.y)}S.
stroke()}},"renderStrokeLayer"),q=l((Z,ie)=>{if(!Z||!ie)return null;const le=Math.min(Z.x,ie.x),xe=Math.
min(Z.y,ie.y),fe=Math.abs(Z.x-ie.x),ue=Math.abs(Z.y-ie.y);return{x:le,y:xe,w:fe,h:ue}},"normalizeMos\
aicRect"),R=l(Z=>{const ie=n?Number(n.value||16):16,le=Math.max(6,Math.floor(ie)),xe=Math.floor(le/2);
return{x:Z.x-xe,y:Z.y-xe,w:le,h:le}},"buildMosaicRectFromPoint"),G=l(()=>{const Z=document.createElement(
"canvas");Z.width=e.width,Z.height=e.height;const ie=Z.getContext("2d");if(!ie)return null;markerState.
baseCanvas&&ie.drawImage(markerState.baseCanvas,0,0),ie.drawImage(e,0,0);try{return ie.getImageData(
0,0,e.width,e.height)}catch{return null}},"getMosaicSourceImageData"),J=l(Z=>{if(!t||!Z)return!1;const ie=G();
if(!ie)return!1;const le=n?Number(n.value||16):16,xe=Math.max(4,Math.floor(le/2)),fe=Math.max(0,Math.
floor(Z.x)),ue=Math.max(0,Math.floor(Z.y)),oe=Math.min(e.width,Math.ceil(Z.x+Z.w)),ge=Math.min(e.height,
Math.ceil(Z.y+Z.h));if(oe<=fe||ge<=ue)return!1;for(let ye=ue;ye<ge;ye+=xe)for(let me=fe;me<oe;me+=xe){
const He=Math.min(xe,oe-me),Be=Math.min(xe,ge-ye),je=Math.min(e.width-1,Math.max(0,me+Math.floor(He/
2))),ce=(Math.min(e.height-1,Math.max(0,ye+Math.floor(Be/2)))*e.width+je)*4,ke=ie.data[ce],Ne=ie.data[ce+
1],Je=ie.data[ce+2];t.fillStyle=`rgb(${ke},${Ne},${Je})`,t.fillRect(me,ye,He,Be)}return!0},"applyMos\
aicRect"),W=l(Z=>{if(!t)return;if(i.set(Z.pointerId,{x:Z.clientX,y:Z.clientY}),i.size>=2){const le=Array.
from(i.values()),xe=le[0],fe=le[1];a=!0,P=!1,u=[],C=!1,A=null,b=null,markerState.mosaicPreviewRect=null,
o=U(xe,fe)||1,r=markerView.scale,c={x:markerView.offsetX,y:markerView.offsetY},d=N(xe,fe),renderCropOverlay(),
e.setPointerCapture&&e.setPointerCapture(Z.pointerId),Z.preventDefault();return}if(a||markerState.mode===
"crop")return;P=!0;const ie=O(Z);if(markerState.mode==="auto"&&markerState.maskMode)b=ie;else if(markerState.
mode==="mosaic")C=!0,A=ie,markerState.mosaicPreviewRect=R(ie),renderCropOverlay();else{if(j(),!x||!S)
return;x.clearRect(0,0,w.width,w.height),x.drawImage(e,0,0),S.clearRect(0,0,k.width,k.height),m=n?Number(
n.value||16):16,g=markerState.maskMode?"#ffffff":normalizeMarkerHexColor(markerState.colorHex),u=[],
B(ie),H(),markerState.hasStroke=!0,T()}e.setPointerCapture&&e.setPointerCapture(Z.pointerId),Z.preventDefault()},
"start"),K=l(Z=>{if(i.has(Z.pointerId)&&i.set(Z.pointerId,{x:Z.clientX,y:Z.clientY}),a&&i.size>=2){const le=Array.
from(i.values()),xe=le[0],fe=le[1],ue=N(xe,fe),oe=U(xe,fe)||1,ge=r*(oe/o);markerView.scale=Math.min(
markerView.maxScale,Math.max(markerView.minScale,ge)),markerView.offsetX=c.x+(ue.x-d.x),markerView.offsetY=
c.y+(ue.y-d.y),applyMarkerTransform(),Z.preventDefault();return}if(!P||!t)return;if(markerState.mode===
"auto"&&markerState.maskMode){Z.preventDefault();return}const ie=O(Z);if(markerState.mode==="mosaic"){
if(!C||!A)return;markerState.mosaicPreviewRect=q(A,ie)||R(ie),renderCropOverlay()}else B(ie)&&(H(),T());
Z.preventDefault()},"move"),ae=l(Z=>{const ie=P;if(i.delete(Z.pointerId),i.size<2&&(a=!1),i.size===0){
P=!1;const le=ie&&Z.type!=="pointercancel"&&markerState.mode==="auto"&&markerState.maskMode&&b?fillMaskSimilarRegion(
b):!1;if(b=null,ie&&t&&markerState.mode==="draw"&&u.length>0&&(H(),T()),ie&&markerState.mode==="mosa\
ic"&&A){const xe=O(Z);let fe=q(A,xe);(!fe||fe.w<2||fe.h<2)&&(fe=R(A)),J(fe)&&(markerState.hasStroke=
!0,markerState.mosaicRects.push(fe))}u=[],C=!1,A=null,markerState.mosaicPreviewRect=null,renderCropOverlay(),
ie&&(markerState.mode!=="auto"||le)&&saveMarkerHistory()}e.releasePointerCapture&&e.releasePointerCapture(
Z.pointerId),Z.preventDefault()},"end");e.addEventListener("pointerdown",W),e.addEventListener("poin\
termove",K),e.addEventListener("pointerup",ae),e.addEventListener("pointercancel",ae)}l(initMarkerCanvas,
"initMarkerCanvas");function fillMaskSimilarRegion(e){var P;const t=get("marker-canvas"),n=markerState.
baseImageData;if(!t||!n)return showToast("\u753B\u50CF\u306E\u8272\u3092\u8AAD\u307F\u53D6\u308C\u307E\u305B\u3093\u3067\u3057\u305F",
"error",!0),!1;const i=n.width,a=n.height,o=Math.floor(e.x),r=Math.floor(e.y);if(o<0||r<0||o>=i||r>=
a)return!1;const c=n.data,d=r*i+o,u=d*4;if(c[u+3]<16)return!1;const m=c[u],g=c[u+1],b=c[u+2],w=Number(
((P=get("marker-auto-tolerance"))==null?void 0:P.value)||32),x=new Uint8Array(i*a),k=[d],S=[],C=25e4,
A=l(j=>{const T=j*4;return c[T+3]>=16&&Math.max(Math.abs(c[T]-m),Math.abs(c[T+1]-g),Math.abs(c[T+2]-
b))<=w},"matches");for(x[d]=1;k.length;){const j=k.pop();if(x[j]===2||!A(j))continue;const T=Math.floor(
j/i);let I=j%i,B=I;for(;I>0&&x[T*i+I-1]!==2&&A(T*i+I-1);)I--;for(;B+1<i&&x[T*i+B+1]!==2&&A(T*i+B+1);)
B++;for(let H=I;H<=B;H++)x[T*i+H]=2;if(S.push(T,I,B+1),S.length/3>C)return showToast("\u7BC4\u56F2\u304C\u8907\u96D1\u3067\u3059\u3002\u8A31\u5BB9\u5DEE\u3092\u4E0B\u3052\
\u3066\u304F\u3060\u3055\u3044","error",!0),!1;for(const H of[T-1,T+1]){if(H<0||H>=a)continue;let q=I;
for(;q<=B;){const R=H*i+q;if(x[R]===0&&A(R))for(x[R]=1,k.push(R);q+1<=B&&x[H*i+q+1]===0&&A(H*i+q+1);)
q++,x[H*i+q]=1;q++}}}if(!S.length)return!1;const O=t.getContext("2d");if(!O)return!1;const N=O.getImageData(
0,0,i,a),U=N.data;for(let j=0;j<S.length;j+=3){const T=S[j]*i+S[j+1],I=S[j]*i+S[j+2];for(let B=T;B<I;B++){
const H=B*4;U[H]=U[H+1]=U[H+2]=U[H+3]=255}}return O.putImageData(N,0,0),markerState.hasStroke=!0,!0}
l(fillMaskSimilarRegion,"fillMaskSimilarRegion");function initCropCanvas(){const e=get("marker-crop-\
canvas");if(!e)return;const t=e.getContext("2d"),n=new Map;let i=!1,a=null,o=null,r=null,c=!1,d=0,u=markerView.
scale,m={x:0,y:0},g={x:0,y:0};const b=8,w=14,x=l((j,T,I)=>Math.min(I,Math.max(T,j)),"clamp"),k=l(j=>{
const T=e.getBoundingClientRect(),I=(j.clientX-T.left)*(e.width/T.width),B=(j.clientY-T.top)*(e.height/
T.height);return{x:I,y:B}},"getPoint"),S=l((j,T)=>({x:(j.x+T.x)/2,y:(j.y+T.y)/2}),"getMid"),C=l((j,T)=>Math.
hypot(j.x-T.x,j.y-T.y),"getDist"),A=l(()=>(markerState.cropRect||resetCropRectToFull(),markerState.cropRect),
"ensureCropRect"),O=l((j,T)=>{if(!T)return"move";const I=T.x,B=T.y,H=T.x+T.w,q=T.y+T.h,R=Math.abs(j.
x-I)<=w,G=Math.abs(j.x-H)<=w,J=Math.abs(j.y-B)<=w,W=Math.abs(j.y-q)<=w;if(R&&J)return"nw";if(G&&J)return"\
ne";if(R&&W)return"sw";if(G&&W)return"se";if(J)return"n";if(W)return"s";if(R)return"w";if(G)return"e";
if(j.x>I+w&&j.x<H-w&&j.y>B+w&&j.y<q-w)return"move";const ae=j.x<I?"left":j.x>H?"right":null,Z=j.y<B?
"top":j.y>q?"bottom":null;if(ae&&Z){if(ae==="left"&&Z==="top")return"nw";if(ae==="right"&&Z==="top")
return"ne";if(ae==="left"&&Z==="bottom")return"sw";if(ae==="right"&&Z==="bottom")return"se"}return ae?
ae==="left"?"w":"e":Z?Z==="top"?"n":"s":"move"},"hitTest"),N=l(j=>{if(markerState.mode!=="crop")return;
if(n.set(j.pointerId,{x:j.clientX,y:j.clientY}),n.size>=2){const B=Array.from(n.values()),H=B[0],q=B[1];
c=!0,i=!1,d=C(H,q)||1,u=markerView.scale,m={x:markerView.offsetX,y:markerView.offsetY},g=S(H,q),e.setPointerCapture&&
e.setPointerCapture(j.pointerId),j.preventDefault();return}if(c)return;i=!0;const T=k(j),I=A();o=O(T,
I),a=T,r=I?{x:I.x,y:I.y,w:I.w,h:I.h}:null,renderCropOverlay(),e.setPointerCapture&&e.setPointerCapture(
j.pointerId),j.preventDefault()},"start"),U=l(j=>{if(markerState.mode!=="crop")return;if(n.has(j.pointerId)&&
n.set(j.pointerId,{x:j.clientX,y:j.clientY}),c&&n.size>=2){const ae=Array.from(n.values()),Z=ae[0],ie=ae[1],
le=S(Z,ie),xe=C(Z,ie)||1,fe=u*(xe/d);markerView.scale=Math.min(markerView.maxScale,Math.max(markerView.
minScale,fe)),markerView.offsetX=m.x+(le.x-g.x),markerView.offsetY=m.y+(le.y-g.y),applyMarkerTransform(),
renderCropOverlay(),j.preventDefault();return}if(!i||!a||!r)return;const T=k(j),I=e.width,B=e.height,
H={x:r.x,y:r.y,w:r.w,h:r.h},q=r.x+r.w,R=r.y+r.h,G=l(()=>{const ae=x(T.x,0,q-b);H.x=ae,H.w=q-ae},"app\
lyW"),J=l(()=>{H.w=x(T.x-r.x,b,I-r.x)},"applyE"),W=l(()=>{const ae=x(T.y,0,R-b);H.y=ae,H.h=R-ae},"ap\
plyN"),K=l(()=>{H.h=x(T.y-r.y,b,B-r.y)},"applyS");switch(o){case"move":{const ae=T.x-a.x,Z=T.y-a.y;H.
x=x(r.x+ae,0,I-r.w),H.y=x(r.y+Z,0,B-r.h);break}case"w":G();break;case"e":J();break;case"n":W();break;case"\
s":K();break;case"nw":W(),G();break;case"ne":W(),J();break;case"sw":K(),G();break;case"se":K(),J();break;default:
break}H.x=x(H.x,0,I-H.w),H.y=x(H.y,0,B-H.h),markerState.cropRect=H,renderCropOverlay(),j.preventDefault()},
"move"),P=l(j=>{n.delete(j.pointerId),n.size<2&&(c=!1),n.size===0&&(renderCropOverlay(),i=!1,a=null,
o=null,r=null),e.releasePointerCapture&&e.releasePointerCapture(j.pointerId),j.preventDefault()},"en\
d");e.addEventListener("pointerdown",N),e.addEventListener("pointermove",U),e.addEventListener("poin\
terup",P),e.addEventListener("pointercancel",P),e.addEventListener("pointerleave",P)}l(initCropCanvas,
"initCropCanvas");async function saveMarkerToRow(){const e=markerState.row,t=get("marker-image"),n=get(
"marker-canvas");if(!e||!t||!n)return;const i=get("marker-attach-original");i&&(e.dataset.attachOriginal=
i.checked?"1":"");let a=document.createElement("canvas");const o=markerState.naturalWidth||t.naturalWidth||
n.width,r=markerState.naturalHeight||t.naturalHeight||n.height;if(markerState.maskMode){if(!markerState.
hasStroke){showToast("\u524A\u9664\u3059\u308B\u7BC4\u56F2\u3092\u767D\u304F\u5857\u3063\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}const S=document.createElement("canvas");S.width=o,S.height=r;const C=S.getContext(
"2d");if(!C)return;C.fillStyle="#000000",C.fillRect(0,0,o,r),C.drawImage(n,0,0,o,r);const A=await new Promise(
U=>S.toBlob(U,"image/png"));if(!A){showToast("\u30DE\u30B9\u30AF\u753B\u50CF\u306E\u751F\u6210\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0);return}const O=(markerState.filename||"image").replace(/\.[^/.]+$/,"");await uploadMaskFile(
new File([A],`${O}_mask.png`,{type:"image/png"}))&&(window.closeMarkerModal(),markerState.row=null,markerState.
maskMode=!1);return}a.width=o,a.height=r;const c=a.getContext("2d");if(!c)return;if(c.drawImage(t,0,
0,o,r),c.drawImage(n,0,0,o,r),markerState.cropRect){const S=o/n.width,C=r/n.height,A=Math.max(0,Math.
floor(markerState.cropRect.x*S)),O=Math.max(0,Math.floor(markerState.cropRect.y*C)),N=Math.min(o,Math.
max(1,Math.floor(markerState.cropRect.w*S))),U=Math.min(r,Math.max(1,Math.floor(markerState.cropRect.
h*C))),P=document.createElement("canvas");P.width=N,P.height=U;const j=P.getContext("2d");j&&(j.drawImage(
a,A,O,N,U,0,0,N,U),a=P)}const d=await new Promise(S=>a.toBlob(S,"image/png",.92));if(!d){showToast("\
\u7DE8\u96C6\u753B\u50CF\u306E\u751F\u6210\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",!0);return}
const m=(markerState.filename||"marked.png").replace(/\.[^/.]+$/,""),g=new File([d],`${m}_marked.png`,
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
i.src=URL.createObjectURL(e);let a=null,o=null,r=null,c=null,d=[],u=null;const m=l(()=>{u&&clearTimeout(
u);try{URL.revokeObjectURL(i.src)}catch{}try{i.remove()}catch{}if(a&&a.getTracks().forEach(b=>b.stop()),
r)try{r.disconnect()}catch{}if(c)try{c.disconnect()}catch{}if(o)try{o.close()}catch{}},"cleanup"),g=l(
()=>{m(),n(null)},"fail");i.onloadedmetadata=async()=>{try{a=i.captureStream();const b=a.getAudioTracks();
if(!b||!b.length)return g();o=new(window.AudioContext||window.webkitAudioContext)({sampleRate:16e3}),
c=o.createMediaStreamSource(new MediaStream(b)),r=o.createScriptProcessor(4096,1,1),r.onaudioprocess=
x=>{const k=x.inputBuffer.getChannelData(0);d.push(new Float32Array(k))},c.connect(r),r.connect(o.destination);
const w=isFinite(i.duration)?Math.max(1,Math.ceil(i.duration*1e3)):0;w>0&&(u=setTimeout(()=>{const x=(e.
name||"video").replace(/\.[^/.]+$/,""),k=encodeWav(d,o.sampleRate),S=new File([k],`${x}.audio.wav`,{
type:"audio/wav"});m(),n(S)},w+250)),await i.play(),i.onended=()=>{const x=(e.name||"video").replace(
/\.[^/.]+$/,""),k=encodeWav(d,o.sampleRate),S=new File([k],`${x}.audio.wav`,{type:"audio/wav"});m(),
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
const C=Array.from(browserFastLocalFiles.values()).reduce((A,O)=>A+Number(O.file&&O.file.size||0),0);
return browserFastLocalFiles.size>=BROWSER_FAST_MAX_IMAGES||C+k.size>BROWSER_FAST_MAX_BYTES?(x&&x.status&&
(x.status.textContent="\u4E0A\u9650\u8D85\u904E"),x&&x.row&&x.row.remove(),showToast("\u9AD8\u901F\u30E2\u30FC\u30C9\u306E\u753B\u50CF\u306F4\u679A\u30FB\u5408\u8A08\
12MB\u307E\u3067\u3067\u3059","error",!0),!1):(browserFastLocalFiles.set(x.uploadId,{file:k,rowObj:x}),
x.status&&(x.status.textContent="\u30ED\u30FC\u30AB\u30EB\u4FDD\u6301\uFF08\u672A\u4FDD\u5B58\uFF09"),
x.bar&&(x.bar.style.width="100%"),x.row&&(x.row.dataset.browserFastLocal="1"),!0)}const S=await uploadFileWithProgress(
k,x,t);if(!S&&t.cameraCapture&&!isUploadCancelled(x)){const C=document.createElement("button");C.className=
"text-xs border border-gray-700 rounded px-2 py-1",C.textContent="\u518D\u8A66\u884C",C.onclick=()=>{
if(isUploadCancelled(x))return;C.disabled=!0;const A=x.row.getAttribute("data-local-url");A&&URL.revokeObjectURL(
A),x.row.remove(),handleFiles([k],{...t,openModal:!0,skipCompression:!0})},x.row.appendChild(C)}return S}finally{
a===uploadGeneration&&(w&&uploadProgressState.perFilePct.hasOwnProperty(w)&&(delete uploadProgressState.
perFilePct[w],uploadProgressState.completed++,uploadProgressState.active--),uploadProgressState.active<=
0&&(uploadProgressState.total=0,uploadProgressState.completed=0,uploadProgressState.active=0,uploadProgressState.
perFilePct={}),updateFilePreview())}},"processOne"),d=new Array(i.length).fill(!1);let u=0;const m=Math.
min(UPLOAD_CONCURRENCY,i.length),g=Array.from({length:m}).map(async()=>{for(;;){const b=u++;if(b>=i.
length)break;d[b]=await c(i[b])}});return await Promise.all(g),d}l(handleFiles,"handleFiles"),get("c\
lear-file-btn").onclick=e=>{e.stopPropagation(),resetUploadState()},get("clear-mask-btn")&&(get("cle\
ar-mask-btn").onclick=()=>{currentMaskImage=null,updateMaskPreview()}),get("mask-btn")&&get("mask-in\
put")&&(get("mask-btn").onclick=()=>{if(isIdeogramObjectRemoval()||isNanoBanana3MaskEnabled()){const e=Array.
from(document.querySelectorAll("#upload-list .upload-row")).find(t=>getRowImageSource(t));if(!e){showToast(
"\u5148\u306B\u30DE\u30B9\u30AF\u5BFE\u8C61\u306E\u753B\u50CF\u3092\u6DFB\u4ED8\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}openMarkerModalForRow(e,!0);return}get("mask-input").click()},get("mask-input").addEventListener(
"change",async e=>{const t=e.target.files&&e.target.files[0];t&&(await uploadMaskFile(t),e.target.value=
"")}));function extractMarkdownFootnotes(e){const t=String(e||"").split(/\r?\n/),n=new Map,i=[];let a=null;
for(let m=0;m<t.length;m++){const g=t[m];if(a){i.push(g);const x=g.trimStart();x.startsWith(a)&&x.trimEnd().
split("").every(k=>k===a[0])&&(a=null);continue}const b=g.match(/^\s*(`{3,}|~{3,})(.*)$/);if(b&&!(b[1][0]===
"`"&&b[2].includes("`"))){a=b[1],i.push(g);continue}const w=g.match(/^ {0,3}\[\^([^\s\]]+)\]:[ \t]*(.*)$/);
if(w){const x=w[1],k=[w[2]];for(;m+1<t.length;){const S=t[m+1];if(/^(?: {2,}|\t)\S/.test(S))k.push(S.
replace(/^(?: {2,4}|\t)/,"")),m++;else if(S.trim()===""&&m+2<t.length&&/^(?: {2,}|\t)\S/.test(t[m+2]))
k.push(""),m++;else break}n.has(x)||n.set(x,k.join(`
`).trim());continue}i.push(g)}if(n.size===0)return{text:e,footnotes:[]};const o=new Map,r=l(m=>n.has(
m)?(o.has(m)||o.set(m,o.size+1),o.get(m)):null,"assignNumber"),c=[];let d=null;for(const m of i){if(d){
c.push(m);const x=m.trimStart();x.startsWith(d)&&x.trimEnd().split("").every(k=>k===d[0])&&(d=null);
continue}const g=m.match(/^\s*(`{3,}|~{3,})(.*)$/);if(g&&!(g[1][0]==="`"&&g[2].includes("`"))){d=g[1],
c.push(m);continue}let b="",w=0;for(;w<m.length;){if(m[w]==="\\"&&w+1<m.length){b+=m.slice(w,w+2),w+=
2;continue}if(m[w]==="`"){let x=0;for(;w+x<m.length&&m[w+x]==="`";)x++;const k="`".repeat(x),S=m.indexOf(
k,w+x);if(S>=0){b+=m.slice(w,S+x),w=S+x;continue}b+=k,w+=x;continue}if(m[w]==="["&&m[w+1]==="^"){const x=m.
slice(w).match(/^\[\^([^\s\]]+)\]/);if(x&&n.has(x[1])&&m[w+x[0].length]!==":"){const k=r(x[1]);b+=`<\
sup class="footnote-ref">[${k}]</sup>`,w+=x[0].length;continue}}b+=m[w],w++}c.push(b)}for(const m of n.
keys())r(m);const u=Array.from(o.entries()).sort((m,g)=>m[1]-g[1]).map(([m,g])=>({id:m,num:g,text:n.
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
