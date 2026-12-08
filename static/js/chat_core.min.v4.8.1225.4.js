function estimateConversationCost(e,t=costPricing,n=e){var c,d,m,g,b;const i={low:0,high:0,priced:0,
unpriced:0,inferred:0,long:0,requests:0,items:[]},a=r((y,w,x,k,S)=>{const C={low:i.low,high:i.high,priced:i.
priced,unpriced:i.unpriced,long:i.long};addRequestCost(i,y,t,w,k,S),i.items.push(describeRequestCost(
i,C,y,w,t,!!k,!!S,!!x))},"capture"),o=new Map((n||[]).filter(Boolean).map(y=>[String(y.id),y])),l=new Set;
for(const y of e||[]){if(!y||y.role!=="assistant"||l.has(String(y.id)))continue;l.add(String(y.id));
let w=null;try{w=typeof y.thought_data=="string"?JSON.parse(y.thought_data):y.thought_data}catch{}!w&&
Array.isArray(y.pricing_calls)&&(w={pricing_calls:y.pricing_calls});const x=((c=/^\d{4}-\d{2}-\d{2}/.
exec(y.created_at||""))==null?void 0:c[0])||(t==null?void 0:t.checked_at),k=((d=y.batch_job)==null?void 0:
d.state)==="JOB_STATE_SUCCEEDED"||y.batch===!0,S=(o.get(String(y.parent_id))||y).prompt_options||y.prompt_options||
{},C=S&&S.gemini_flex===!0||y.flex===!0;if(Array.isArray(w==null?void 0:w.pricing_calls)){w.pricing_calls.
length||i.priced++;for(const L of w.pricing_calls){if(!L||typeof L!="object"){i.unpriced++;continue}
const O=((m=/^\d{4}-\d{2}-\d{2}/.exec(L.created_at||""))==null?void 0:m[0])||x,F=costRate(t,L.model,
O),R=(F==null?void 0:F.image_selector)==="speed"&&!L.speed&&L.model===y.model?{...L,speed:legacyImageRequest(
y,o).speed}:L;a(R,O,!1,k,C)}continue}const $=costRate(t,y.model,x);if(($==null?void 0:$.unit)==="ima\
ge"){a(legacyImageRequest(y,o),x,!1,!1,C);continue}if($!=null&&$.unit&&$.unit!=="token"){a(legacyUnitRequest(
y,o,$),x,!0,!1,C);continue}const j=costTokenNumber(y.tokens_out);if(j===null&&!y.content&&!y.tokens)
continue;if(j===null){i.unpriced++;continue}let U=(g=costTokenNumber(w==null?void 0:w.pricing_input_tokens))!=
null?g:costTokenNumber(y.tokens_in),W=!1,q=!1;if(U===null){i.inferred++,q=!0,U=0;let L=y.parent_id;const O=new Set(
[String(y.id)]);for(L==null&&(W=!0);L!=null;){const F=String(L);if(O.has(F)||!o.has(F)){W=!0;break}O.
add(F);const R=o.get(F),K=R.role==="user"?costTokenNumber(R.tokens_in):(b=costTokenNumber(R.tokens_content))!=
null?b:costTokenNumber(R.tokens_out)===null?null:Math.max(0,Number(R.tokens_out)-(costTokenNumber(R.
tokens_thought)||0));K===null?W=!0:U+=K,L=R.parent_id}}const I={model:y.model,input_tokens:U,output_tokens:j,
complete:!W};if($!=null&&$.image_per_image){let L=y.image_url;try{typeof L=="string"&&(L=JSON.parse(
L))}catch{L=L?[L]:[]}const O=Array.isArray(L)&&L.length?L.length:/!\[Image\]\(/i.test(String(y.content||
""))?1:0;O&&(I.images=O)}a(I,x,q,k,C)}return i}r(estimateConversationCost,"estimateConversationCost");
function costMoneyText(e){const t=Number(e||0);return t>0&&t<1e-6?"<$0.000001":`$${t.toFixed(6)}`}r(
costMoneyText,"costMoneyText");function costAmountText(e){return!e||!e.priced?"\u7B97\u51FA\u4E0D\u53EF":
e.lowerBound?`${costMoneyText(e.low)}\u4EE5\u4E0A`:e.high-e.low>1e-12?`${costMoneyText(e.low)}\u301C${costMoneyText(
e.high)}`:costMoneyText(e.low)}r(costAmountText,"costAmountText");function describeRequestCost(e,t,n,i,a,o,l,c){
const d=r(x=>costTokenNumber(x),"count");let m=d(n.cache_write_tokens)||0;for(const x of["5m","1h","\
30m","12h"])m=Math.max(m,d(n[`cache_write_${x}_tokens`])||0);const g=["5m","1h","30m","12h"].reduce(
(x,k)=>x+(d(n[`cache_write_${k}_tokens`])||0),0),b=["web_search_calls","file_search_calls","groundin\
g_queries","code_execution_calls"].reduce((x,k)=>x+(d(n[k])||0),0),y=e.priced>t.priced,w=y?e.unpriced>
t.unpriced?"\u4E00\u90E8\u672A\u7B97\u5165":"":costRate(a,n.model,i)?"\u4F7F\u7528\u91CF\u672A\u53D6\u5F97":
"\u5358\u4FA1\u672A\u767B\u9332";return{model:String(n.model||""),date:i,input:d(n.input_tokens),output:d(
n.output_tokens),cache_read:d(n.cache_read_tokens),cache_write:Math.max(m,g)||null,images:d(n.images),
pages:d(n.pages),characters:d(n.characters),songs:d(n.songs),duration_ms:d(n.duration_ms),tools:b,low:e.
low-t.low,high:e.high-t.high,priced:y,reason:w,inferred:!!c,long:e.long>t.long,batch:!!o,flex:!!l,api_key_id:String(
n.api_key_id||""),api_key_label:String(n.api_key_label||""),api_key_inferred:!!n.api_key_inferred}}r(
describeRequestCost,"describeRequestCost");function costItemTokenText(e){var n,i;const t=[];return e.
images!==null&&e.images!==void 0&&t.push(`${e.images}\u679A`),e.songs!==null&&e.songs!==void 0&&t.push(
`${e.songs}\u66F2`),e.pages!==null&&e.pages!==void 0&&t.push(`${e.pages}\u30DA\u30FC\u30B8`),e.characters!==
null&&e.characters!==void 0&&t.push(`${e.characters}\u6587\u5B57`),e.duration_ms!==null&&e.duration_ms!==
void 0&&t.push(`${(e.duration_ms/1e3).toFixed(1)}\u79D2`),(e.input!==null||e.output!==null)&&t.push(
`\u5165 ${(n=e.input)!=null?n:"-"} / \u51FA ${(i=e.output)!=null?i:"-"}`),(e.cache_read||e.cache_write)&&
t.push(`\u30AD\u30E3\u30C3\u30B7\u30E5 \u8AAD\u8FBC ${e.cache_read||0} / \u66F8\u8FBC ${e.cache_write||
0}`),e.tools&&t.push(`\u30C4\u30FC\u30EB ${e.tools}\u56DE`),t.join(" \xB7 ")}r(costItemTokenText,"co\
stItemTokenText");function costItemJpyText(e,t){if(!t||!e.priced)return"";const n=jpyMoneyText(e.low*
t.rate);return e.high-e.low>1e-12?`\u7D04${n}\u301C${jpyMoneyText(e.high*t.rate)}`:`\u7D04${n}`}r(costItemJpyText,
"costItemJpyText");function appendCostItemList(e,t){const n=document.createElement("div");n.className=
"text-[11px]",n.style.cssText="max-height:16rem;overflow-y:auto;margin-top:0.5rem;",t.forEach((i,a)=>{
const o=document.createElement("div");o.style.cssText="border-top:1px solid rgba(107,114,128,0.4);pa\
dding:0.25rem 0;";const l=document.createElement("div");l.className="flex justify-between";const c=document.
createElement("span");c.className="font-mono",c.textContent=`${a+1}. ${i.model||"\u30E2\u30C7\u30EB\u4E0D\u660E"}`;
const d=document.createElement("span");d.className="font-mono",d.textContent=costAmountText(i),l.append(
c,d),o.appendChild(l);const m=document.createElement("div");m.className="text-gray-400";const g=[];i.
inferred&&g.push("\u5C65\u6B74\u304B\u3089\u63A8\u5B9A"),i.long&&g.push("\u9577\u6587\u6599\u91D1"),
i.batch&&g.push("Batch"),i.flex&&g.push("Flex"),i.reason&&g.push(i.reason);const b=costItemJpyText(i,
costJpyRate),y=[costItemTokenText(i),i.date,g.join(" / "),b].filter(Boolean);y.length&&(m.textContent=
y.join(" \xB7 ")),y.length&&o.appendChild(m),n.appendChild(o)}),e.appendChild(n)}r(appendCostItemList,
"appendCostItemList");function costEstimateLabel(e,t="\u8CBB\u7528\u4E88\u60F3"){return!e||!e.priced?
`${t}: \u7B97\u51FA\u4E0D\u53EF`:`${t}: ${costAmountText(e)}${e.unpriced?"\uFF08\u4E00\u90E8\u672A\u7B97\u5165\uFF09":
""}`}r(costEstimateLabel,"costEstimateLabel");const COST_JPY_RATE_STORAGE_KEY="cost_jpy_rate_v1",COST_JPY_RATE_TTL_MS=720*
60*1e3,COST_JPY_RATE_NOTE="\u7121\u6599\u306E\u516C\u958B\u70BA\u66FF\u30EC\u30FC\u30C8\uFF08\u6B27\u5DDE\u4E2D\u592E\u9280\u884C\u306E\u53C2\u8003\u30EC\u30FC\u30C8\u306A\u3069\uFF09\u3067\u30C9\u30EB\u304B\u3089\u5186\u3078\u63DB\u7B97\u3057\u305F\u6982\u7B97\u3067\u3059\u3002\u5B9F\u969B\u306E\u8ACB\u6C42\u6642\u306E\u30EC\u30FC\u30C8\u3068\u306F\u7570\u306A\u308A\u307E\u3059\u3002",
COST_JPY_RATE_SOURCES=[{name:"ECB",url:"https://api.frankfurter.dev/v2/rates?base=USD&quotes=JPY",read:r(
e=>{const t=Array.isArray(e)?e.find(n=>n&&n.quote==="JPY"):null;return{rate:Number(t==null?void 0:t.
rate),date:t==null?void 0:t.date}},"read")},{name:"currency-api",url:"https://cdn.jsdelivr.net/npm/@\
fawazahmed0/currency-api@latest/v1/currencies/usd.json",read:r(e=>{var t;return{rate:Number((t=e==null?
void 0:e.usd)==null?void 0:t.jpy),date:e==null?void 0:e.date}},"read")}];let costJpyRate=null,costJpyRateFailed=!1,
costJpyRateFailedAt=0,costJpyRatePromise=null;function normalizeJpyRate(e){const t=Number(e==null?void 0:
e.rate);return!Number.isFinite(t)||t<50||t>500?null:{rate:t,date:typeof e.date=="string"?e.date.slice(
0,10):"",source:e.source||""}}r(normalizeJpyRate,"normalizeJpyRate");function readCachedJpyRate(){try{
const e=JSON.parse(localStorage.getItem(COST_JPY_RATE_STORAGE_KEY)||"null");return!e||!(Date.now()-Number(
e.saved)<COST_JPY_RATE_TTL_MS)?null:normalizeJpyRate(e)}catch{return null}}r(readCachedJpyRate,"read\
CachedJpyRate");function loadJpyRate(){if(costJpyRate)return Promise.resolve(costJpyRate);if(costJpyRateFailed&&
Date.now()-costJpyRateFailedAt<6e4)return Promise.resolve(null);if(costJpyRatePromise)return costJpyRatePromise;
costJpyRateFailed=!1;const e=readCachedJpyRate();return e?(costJpyRate=e,Promise.resolve(e)):(costJpyRatePromise=
(async()=>{for(const t of COST_JPY_RATE_SOURCES){let n=null;try{const i=new AbortController;n=setTimeout(
()=>i.abort(),6e3);const a=await fetch(t.url,{signal:i.signal,credentials:"omit"});if(!a.ok)continue;
const o=normalizeJpyRate({...t.read(await a.json()),source:t.name});if(!o)continue;costJpyRate=o;try{
localStorage.setItem(COST_JPY_RATE_STORAGE_KEY,JSON.stringify({...o,saved:Date.now()}))}catch{}return o}catch{}finally{
clearTimeout(n)}}return costJpyRateFailed=!0,costJpyRateFailedAt=Date.now(),null})().finally(()=>{costJpyRatePromise=
null}),costJpyRatePromise)}r(loadJpyRate,"loadJpyRate");function jpyMoneyText(e){return e>0?e<.01?"0\
.01\u5186\u672A\u6E80":e<1e3?`${e.toFixed(2)}\u5186`:`${Math.round(e).toLocaleString("ja-JP")}\u5186`:
"0\u5186"}r(jpyMoneyText,"jpyMoneyText");function costEstimateJpyLabel(e,t){if(!e||!e.priced||!t)return"\
\u65E5\u672C\u5186\u63DB\u7B97: \u7B97\u51FA\u4E0D\u53EF";const n=jpyMoneyText(e.low*t.rate),i=e.lowerBound?
n.endsWith("\u672A\u6E80")?n:`${n}\u4EE5\u4E0A`:e.high-e.low>1e-12?`${n}\u301C${jpyMoneyText(e.high*
t.rate)}`:n,a=e.unpriced?"\uFF08\u4E00\u90E8\u672A\u7B97\u5165\uFF09":"",o=t.date?`\u30FB${t.date}`:
"";return`\u65E5\u672C\u5186\u63DB\u7B97: \u7D04${i}${a}\uFF08\u53C2\u8003\u30EC\u30FC\u30C8 1\u30C9\u30EB=${t.
rate.toFixed(2)}\u5186${o}\uFF09`}r(costEstimateJpyLabel,"costEstimateJpyLabel");function fillCostEstimateJpy(e,t){
if(e){if(!t||!t.priced){e.textContent=`\u65E5\u672C\u5186\u63DB\u7B97: ${!costPricing&&!costPricingFailed?
"\u63DB\u7B97\u4E2D\u2026":"\u7B97\u51FA\u4E0D\u53EF"}`;return}if(e.title=COST_JPY_RATE_NOTE,e.textContent=
"\u65E5\u672C\u5186\u63DB\u7B97: \u63DB\u7B97\u4E2D\u2026",costJpyRate){e.textContent=costEstimateJpyLabel(
t,costJpyRate);return}loadJpyRate().then(n=>{e.textContent=n?costEstimateJpyLabel(t,n):"\u65E5\u672C\u5186\u63DB\u7B97: \u70BA\u66FF\u30EC\u30FC\u30C8\
\u3092\u53D6\u5F97\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F"})}}r(fillCostEstimateJpy,"fillCo\
stEstimateJpy");function refreshCostBar(e=costBarPath){costBarReady=!0,costBarPath=e;const t=get("to\
tal-cost-estimate");if(!t)return;const n=e.some(a=>a&&a.role==="assistant"&&(a.content||Number(a.tokens_out)>
0));t.classList.toggle("hidden",!n);const i=estimateConversationCost(e,costPricing,e);t.textContent=
costPricing?costEstimateLabel(i,"\u8CBB\u7528\u4E88\u60F3"):`\u8CBB\u7528\u4E88\u60F3: ${costPricingFailed?
"\u7B97\u51FA\u4E0D\u53EF":"\u6599\u91D1\u3092\u8AAD\u307F\u8FBC\u307F\u4E2D\u2026"}`,t.title=COST_ESTIMATE_NOTE,
messageMeta.__total__&&(messageMeta.__total__.cost_estimate=costPricing?i:null),t.onclick=()=>openTokenDetail(
"__total__"),typeof document!="undefined"&&typeof document.querySelectorAll=="function"&&document.querySelectorAll(
".msg-cost-estimate-btn[data-msg-id]").forEach(a=>{const o=a.dataset.msgId,l=e.find(d=>d&&String(d.id)===
String(o));if(!l)return;const c=costPricing?estimateConversationCost([l],costPricing,e):null;messageMeta[o]&&
(messageMeta[o].cost_estimate=c),a.textContent=costPricing?costEstimateLabel(c,"\u8CBB\u7528\u4E88\u60F3"):
`\u8CBB\u7528\u4E88\u60F3: ${costPricingFailed?"\u7B97\u51FA\u4E0D\u53EF":"\u6599\u91D1\u3092\u8AAD\u307F\u8FBC\u307F\u4E2D\u2026"}`,
a.title=COST_ESTIMATE_NOTE})}r(refreshCostBar,"refreshCostBar"),fetch("/static/model_pricing.json?ch\
ecked=2026-11-28",{credentials:"same-origin"}).then(e=>{if(!e.ok)throw new Error("pricing_unavailabl\
e");return e.json()}).then(e=>{costPricing=e,costBarReady&&refreshCostBar(),usageCostPendingData&&renderUsageCostSummary(
usageCostPendingData)}).catch(()=>{costPricingFailed=!0,costBarReady&&refreshCostBar(),usageCostPendingData&&
setUsageCostStatus("\u8CBB\u7528\u4E88\u60F3: \u7B97\u51FA\u4E0D\u53EF")});function legacyUnitRequest(e,t,n){
const i=t.get(String(e.parent_id));if(n.unit==="song")return{model:e.model,songs:1,complete:!0};if(n.
unit==="page"){const a=/合計処理ページ数:\s*(\d+)/.exec(String(e.content||""));return{model:e.
model,pages:a?Number(a[1]):1,complete:!!a}}if(n.unit==="character"){const a=i!=null&&i.content?String(
i.content).length:null;return{model:e.model,characters:a,complete:a!==null}}if(n.unit==="video"){const a=(i==
null?void 0:i.prompt_options)||{},o=String(e.model||"").startsWith("grok-")?a.grok_video_duration:a.
gemini_video_duration,l=costTokenNumber(o),c=String((String(e.model||"").startsWith("grok-")?a.grok_video_resolution:
a.gemini_video_resolution)||"").toLowerCase();return{model:e.model,duration_ms:l?l*1e3:null,resolution:c||
null,complete:!1}}return{model:e.model,complete:!1}}r(legacyUnitRequest,"legacyUnitRequest");function requestImageUnitCost(e,t,n,i,a){
var k,S,C,$,j,U,W;const o=a?.5:1,l=i&&(k=n.batch_multiplier)!=null?k:1,c=costTokenNumber(t.input_tokens),
d=costTokenNumber(t.output_tokens);if((c!==null||d!==null)&&(n.image_output!=null||n.output!=null)){
const q=requestTokenCost(t,n,!1,i,a);e.low+=q.low,e.high+=q.high,q.lowerBound&&(e.lowerBound=!0),e.priced++,
(t.complete===!1||q.incomplete)&&e.unpriced++;return}const m=costTokenNumber(t.images);if(m===null){
e.unpriced++;return}let g=null,b=null,y=!1,w=!1;if(n.per_image_rates){const q=n.per_image_rates,I=t.
quality&&t.quality!=="auto"?q[t.quality]:null,L=t.size&&t.size!=="auto"?t.size:null,O=[];I?L&&I[L]!=
null?O.push(I[L]):Object.values(I).forEach(F=>{typeof F=="number"&&O.push(F)}):Object.values(q).forEach(
F=>Object.entries(F).forEach(([R,K])=>{(!L||R===L)&&typeof K=="number"&&O.push(K)})),O.length&&(g=m*
Math.min(...O)*l*o,b=m*Math.max(...O)*l*o,O.length>1&&(w=!0))}if(g===null&&n.resolution_rates&&t.resolution&&
n.resolution_rates[t.resolution]!=null){const q=n.resolution_rates[t.resolution],I=typeof q=="number"?
q:(C=(S=q[t.quality])!=null?S:q.low)!=null?C:Object.values(q)[0];Number.isFinite(I)&&(g=m*I,b=m*I)}if(g===
null){const q=(U=($=n.image_rates)==null?void 0:$[t.operation])!=null?U:(j=n.image_rates)==null?void 0:
j.generate,I=q==null?void 0:q[n.image_selector==="speed"?t.speed:t.quality],L=String(t.resolution||"").
toLowerCase(),O=I&&typeof I=="object"&&L&&typeof I[L]=="number"?I[L]:null;if(typeof q=="number"||typeof I==
"number"||typeof O=="number"){const F=typeof q=="number"?q:typeof I=="number"?I:O;g=m*F*o,b=m*F*o}else{
const F=I&&typeof I=="object"?Object.entries(I).filter(([R,K])=>R!=="minimum"&&typeof K=="number").map(
([,R])=>R):[];if(F.length)g=m*Math.min(...F)*o,b=m*Math.max(...F)*o,Math.min(...F)!==Math.max(...F)&&
(w=!0);else{const R=(W=I==null?void 0:I.minimum)!=null?W:q==null?void 0:q.minimum;if(y=Number.isFinite(
R),!Number.isFinite(R)){e.unpriced++;return}g=m*R*o,b=m*R*o}}}const x=(costTokenNumber(t.input_images)||
0)*(n.input_image_rate||0);e.low+=g+x,e.high+=b+x,e.priced++,y&&(e.lowerBound=!0),(t.complete===!1||
y||w)&&e.unpriced++}r(requestImageUnitCost,"requestImageUnitCost");function requestUnitCost(e,t,n,i=!1,a=!1){
var b,y,w,x;if(n.unit==="image"){requestImageUnitCost(e,t,n,i,a);return}const o=i&&(b=n.batch_multiplier)!=
null?b:1,l=a?.5:1;let c=0,d=0,m=t.complete===!1,g=!1;if(n.unit==="song")c=d=((y=costTokenNumber(t.songs))!=
null?y:1)*(n.song_rate||0);else if(n.unit==="page"){const k=costTokenNumber(t.pages);if(k===null){e.
unpriced++;return}c=d=k*(n.page_rate||0)*o}else if(n.unit==="character"){const k=costTokenNumber(t.characters);
if(k===null){e.unpriced++;return}c=d=k*(n.character_rate||0)/1e6}else if(n.unit==="duration"){const k=costTokenNumber(
t.duration_ms),S=(costTokenNumber(t.audio_in_ms)||0)+(costTokenNumber(t.audio_out_ms)||0),C=k!==null?
k/6e4:t.audio_in_ms!=null||t.audio_out_ms!=null?S/6e4:null;if(C===null&&n.duration_rate_per_minute>0)
c=n.duration_rate_per_minute/60,d=n.duration_rate_per_minute,m=!0;else{const $=(C||0)*(n.duration_rate_per_minute||
0),j=(costTokenNumber(t.standby_ms)||0)/6e4*(n.standby_rate_per_minute||0),U=(costTokenNumber(t.text_turns)||
0)*(n.text_turn_rate||0);c=d=$+j+U}}else if(n.unit==="video"){const k=costTokenNumber(t.input_tokens),
S=costTokenNumber(t.video_output_tokens);if(n.video_output!=null&&k!==null&&S!==null){const C=costTokenNumber(
t.output_tokens)||S,$=Math.max(0,C-S);c=d=(k*(n.input||0)+$*(n.output||0)+S*n.video_output)/1e6}else{
const C=t.duration_ms!=null?costTokenNumber(t.duration_ms)/1e3:costTokenNumber(t.duration_seconds),$=t.
without_audio&&n.video_only_rates?n.video_only_rates:n.video_rates||{},j=String(t.resolution||"").toLowerCase(),
U=j&&$[j]!=null?$[j]:null,W=Object.values($).filter(q=>typeof q=="number");if(C!==null){const q=(w=U!=
null?U:$.default)!=null?w:W.length?Math.min(...W):0,I=(x=U!=null?U:$.default)!=null?x:W.length?Math.
max(...W):0,L=(costTokenNumber(t.input_images)||0)*(n.input_image_rate||0);c=C*q+L,d=C*I+L,U==null&&
W.length>1&&(m=!0)}else if(W.length){const q=String(t.model||"").startsWith("grok-")?5:8;c=q*Math.min(
...W),d=q*Math.max(...W),m=!0}else{e.unpriced++;return}}}else{e.unpriced++;return}e.low+=c*l,e.high+=
d*l,e.priced++,g&&(e.lowerBound=!0),m&&e.unpriced++}r(requestUnitCost,"requestUnitCost");function requestTokenCost(e,t,n,i,a=!1){
var he,ye,me,oe,Je,et,yt,Tt,Re,st,Ve,Lt,jt,Mt,Fe,dt,He,vt,nt,ut,zt,Ot,At,Vt,$t,Pt,Nt,Wt,Ft,Z,be,Ne,De,
Qe,pt,mt,at;const o=costTokenNumber(e.input_tokens),l=costTokenNumber(e.output_tokens);let c=o||0,d=l||
0,m=!1;const g=costTokenNumber(e.audio_input_tokens),b=costTokenNumber(e.text_input_tokens),y=costTokenNumber(
e.image_input_tokens),w=costTokenNumber(e.audio_output_tokens),x=costTokenNumber(e.image_output_tokens);
let k=null,S=null;t.audio_tokens_per_second&&(o===null&&(e.audio_in_ms!=null||e.duration_ms!=null)&&
(k=(costTokenNumber((he=e.audio_in_ms)!=null?he:e.duration_ms)||0)/1e3*t.audio_tokens_per_second,m=!0),
l===null&&e.audio_out_ms!=null&&t.audio_output!=null&&(S=(costTokenNumber(e.audio_out_ms)||0)/1e3*t.
audio_tokens_per_second,m=!0));const C=costTokenNumber(e.cache_read_tokens)||0,$=costTokenNumber(e.cache_write_tokens)||
0,j=["5m","1h","30m","12h"],U=j.map(Me=>costTokenNumber(e[`cache_write_${Me}_tokens`])||0),W=Math.max(
$,U.reduce((Me,$e)=>Me+$e,0)),q=Math.max(0,c-C-W),I=n?t.long_input:(ye=t.text_input)!=null?ye:t.input,
L=n?t.long_output:t.output,O=n&&(me=t.long_cached_input)!=null?me:t.cached_input,F=t.cache_write_multipliers||
{},R=i&&(oe=t.batch_multiplier)!=null?oe:1,K=i?(Je=t.batch_cached_multiplier)!=null?Je:R:1,P=O!=null&&
R>0?K/R:1,H=Math.max(0,W-U.reduce((Me,$e)=>Me+$e,0)),V=Object.values(F);let D=!!e.pricing_incomplete||
!!t.pricing_unlisted||C+W>c||!!e.explicit_cache;C&&O==null&&(D=!0);let G=0,se=0;if(g!==null||b!==null||
y!==null){const Me=costTokenNumber(e.cached_text_tokens),$e=costTokenNumber(e.cached_image_tokens),Ue=costTokenNumber(
e.cached_audio_tokens),it=Me!==null||$e!==null||Ue!==null,kt=Math.max(0,(b||0)-(Me||0)),Et=Math.max(
0,(y||0)-($e||0)),It=Math.max(0,(g||0)-(Ue||0)),wt=Math.max(0,q-kt-Et-It);G=kt*I+Et*((et=t.image_input)!=
null?et:I)+It*((yt=t.audio_input)!=null?yt:I)+wt*I,se=kt*((Tt=t.max_input)!=null?Tt:I)+Et*((Re=t.image_input)!=
null?Re:I)+It*((st=t.audio_input)!=null?st:I)+wt*((Ve=t.max_input)!=null?Ve:I),it?(G+=((Me||0)*(O!=null?
O:I)+($e||0)*((Mt=(jt=(Lt=t.cached_image_input)!=null?Lt:O)!=null?jt:t.image_input)!=null?Mt:I)+(Ue||
0)*((He=(dt=(Fe=t.cached_audio_input)!=null?Fe:O)!=null?dt:t.audio_input)!=null?He:I))*P,se+=((Me||0)*
(O!=null?O:I)+($e||0)*((ut=(nt=(vt=t.cached_image_input)!=null?vt:O)!=null?nt:t.image_input)!=null?ut:
I)+(Ue||0)*((At=(Ot=(zt=t.cached_audio_input)!=null?zt:O)!=null?Ot:t.audio_input)!=null?At:I))*P):(G+=
C*(O!=null?O:I)*P,se+=C*(($t=(Vt=t.max_cached_input)!=null?Vt:O)!=null?$t:I)*P)}else if(k!==null)G=k*
((Pt=t.audio_input)!=null?Pt:I),se=G;else{const Me=Math.max((Nt=t.max_input)!=null?Nt:I,...t.unit===
"image"&&t.image_input!=null?[t.image_input]:[]);G=q*I+C*(O!=null?O:I)*P,se=q*(n?I:Me)+C*(n?O!=null?
O:I:(Ft=(Wt=t.max_cached_input)!=null?Wt:O)!=null?Ft:I)*P}for(let Me=0;Me<j.length;Me++){const $e=F[j[Me]];
U[Me]&&$e==null&&(D=!0),G+=U[Me]*I*($e!=null?$e:1),se+=U[Me]*(n?I:(Z=t.max_input)!=null?Z:I)*($e!=null?
$e:1)}H&&(D=!0,G+=H*I*(V.length?Math.min(...V):1),se+=H*(n?I:(be=t.max_input)!=null?be:I)*(V.length?
Math.max(...V):1));let X=0,de=0,ue=0;if(x!==null&&t.image_output!=null){const Me=Math.max(0,d-x);X=Me*
L+x*t.image_output,de=Me*((Ne=t.max_output)!=null?Ne:L)+x*t.image_output}else if(w!==null&&t.audio_output!=
null){const Me=Math.max(0,d-w);X=Me*L+w*t.audio_output,de=Me*((De=t.max_output)!=null?De:L)+w*t.audio_output}else if(S!==
null&&t.audio_output!=null)X=S*t.audio_output,de=X;else if(t.image_per_image&&e.images!=null){const Me=costTokenNumber(
e.images)||0,$e=String(e.resolution||"").toLowerCase(),Ue=t.image_per_image,it=(Qe=Ue[$e])!=null?Qe:
Ue.default,kt=Object.values(Ue).filter(wt=>typeof wt=="number"),Et=it!=null?it:kt.length?Math.min(...kt):
0,It=it!=null?it:kt.length?Math.max(...kt):0;if(Me>0){m=!0,ue=Me*Et;const wt=x!==null?Math.max(0,d-x):
l!==null&&t.image_output!=null?0:d;X=wt*L,de=wt*((pt=t.max_output)!=null?pt:L)+Me*Math.max(0,It-Et)*
1e6}}else t.image_output!=null&&d>0?(X=d*L,de=d*t.image_output,D=!0):(X=d*L,de=d*((mt=t.max_output)!=
null?mt:L));const ne=R*(a?.5:1);let pe=((G+X)/1e6+ue)*ne,Q=((se+de)/1e6+ue)*ne,Ce=!1;const xe=t.tool_rates||
{},_e=r((Me,$e)=>{if(Me){if(xe[$e]==null){D=!0;return}pe+=Me*xe[$e],Q+=Me*xe[$e]}},"add"),Ie=costTokenNumber(
e.web_search_calls)||0;_e(Ie,e.search_preview?"web_search_preview":"web_search"),Ie&&!e.search_preview&&
t.search_content_tokens&&(pe+=Ie*t.search_content_tokens*I/1e6,Q+=Ie*t.search_content_tokens*I/1e6),
_e(costTokenNumber(e.file_search_calls),"file_search");const ke=costTokenNumber(e.grounding_queries)||
0;_e(xe.grounding_prompt!=null?Math.min(1,ke):ke,xe.grounding_prompt!=null?"grounding_prompt":"groun\
ding_query");const lt=costTokenNumber(e.code_execution_calls)||0;return lt&&!e.code_execution_free&&
(t.provider==="openai"?(_e(((at=costTokenNumber(e.container_sessions))!=null?at:1)*(costTokenNumber(
e.container_memory_gb)||1),"container_session"),D=!0):t.provider==="anthropic"?(_e(1,"code_execution\
_minimum"),D=!0,Ce=!0):_e(lt,"code_execution")),{low:pe,high:Q,incomplete:D,lowerBound:Ce,derived:m}}
r(requestTokenCost,"requestTokenCost");const USAGE_COST_PERIODS=[{id:"1d",label:"1\u65E5\u4EE5\u5185"},
{id:"7d",label:"7\u65E5\u4EE5\u5185"},{id:"14d",label:"2\u9031\u9593\u4EE5\u5185"},{id:"1m",label:"1\
\u304B\u6708\u4EE5\u5185"},{id:"3m",label:"3\u304B\u6708\u4EE5\u5185"},{id:"1y",label:"1\u5E74\u9593"}];
let usageCostPeriod="1m",usageCostLoadedPeriod=null,usageCostRequest=0,usageCostPendingData=null;function usageCostElements(){
return{panel:get("tab-usage"),status:get("usage-cost-status"),total:get("usage-cost-total"),jpy:get(
"usage-cost-jpy"),meta:get("usage-cost-meta"),breakdown:get("usage-cost-breakdown"),note:get("usage-\
cost-note")}}r(usageCostElements,"usageCostElements");function markUsageCostPeriod(e){document.querySelectorAll(
"#usage-period-buttons [data-period]").forEach(t=>{const n=t.dataset.period===e;t.classList.toggle("\
is-active",n),t.setAttribute("aria-pressed",n?"true":"false")})}r(markUsageCostPeriod,"markUsageCost\
Period");function setUsageCostStatus(e){const t=usageCostElements().status;t&&(t.textContent=e)}r(setUsageCostStatus,
"setUsageCostStatus");function usageCostModelRows(e){const t=new Map;for(const n of e||[]){if(!n)continue;
const i=n.model||"\u30E2\u30C7\u30EB\u4E0D\u660E";let a=t.get(i);a||(a={model:i,low:0,high:0,priced:0,
unpriced:0,requests:0},t.set(i,a)),a.low+=Number(n.low)||0,a.high+=Number(n.high)||0,a.requests++,n.
priced?a.priced++:a.unpriced++}return[...t.values()].sort((n,i)=>i.high-n.high||i.low-n.low)}r(usageCostModelRows,
"usageCostModelRows");function usageCostKeyRows(e){const t=new Map;for(const n of e||[]){if(!n)continue;
const i=n.api_key_id||"unknown",a=n.api_key_label||"\u672A\u8A18\u9332\uFF08\u30AD\u30FC\u672A\u8A2D\u5B9A\uFF09";
let o=t.get(i);o||(o={key:i,label:a,low:0,high:0,priced:0,unpriced:0,requests:0,inferred:0},t.set(i,
o)),o.low+=Number(n.low)||0,o.high+=Number(n.high)||0,o.requests++,n.priced?o.priced++:o.unpriced++,
n.api_key_inferred&&o.inferred++}return[...t.values()].sort((n,i)=>i.high-n.high||i.low-n.low)}r(usageCostKeyRows,
"usageCostKeyRows");function appendUsageCostBreakdownSection(e,t,n,i,a){if(!n.length)return;const o=document.
createElement("div");o.className="text-[11px] font-bold text-gray-400 mt-3",o.textContent=t,e.appendChild(
o),n.forEach(l=>{const c=document.createElement("div");c.className="border-t border-gray-700/60 py-1\
.5";const d=document.createElement("div");d.className="flex justify-between gap-3";const m=document.
createElement("span");m.className="font-mono text-[11px] break-all",m.textContent=i(l);const g=document.
createElement("span");g.className="font-mono text-[11px] shrink-0",g.textContent=costAmountText(l)+(l.
unpriced?"\uFF08\u4E00\u90E8\u672A\u7B97\u5165\uFF09":""),d.append(m,g),c.appendChild(d);const b=document.
createElement("div");b.className="text-[10px] text-gray-400",b.textContent=a(l),c.appendChild(b),e.appendChild(
c)})}r(appendUsageCostBreakdownSection,"appendUsageCostBreakdownSection");function renderUsageCostBreakdown(e,t=[]){
const n=usageCostElements().breakdown;n&&(n.replaceChildren(),appendUsageCostBreakdownSection(n,"API\
\u30AD\u30FC\u5225",t,i=>i.label,i=>`API ${i.requests}\u56DE \xB7 \u7B97\u5B9A ${i.priced}\u56DE`+(i.
unpriced?` \xB7 \u672A\u7B97\u5165 ${i.unpriced}\u56DE`:"")+(i.inferred?" \xB7 \u4E00\u90E8\u73FE\u5728\u306E\u8A2D\u5B9A\u304B\u3089\u63A8\u5B9A":
"")),appendUsageCostBreakdownSection(n,"\u30E2\u30C7\u30EB\u5225",e,i=>i.model,i=>`API ${i.requests}\
\u56DE \xB7 \u7B97\u5B9A ${i.priced}\u56DE`+(i.unpriced?` \xB7 \u672A\u7B97\u5165 ${i.unpriced}\u56DE`:
"")))}r(renderUsageCostBreakdown,"renderUsageCostBreakdown");function renderUsageCostSummary(e){const t=usageCostElements();
if(!t.panel||!e)return;if(!costPricing){usageCostPendingData=costPricingFailed?null:e,setUsageCostStatus(
`\u8CBB\u7528\u4E88\u60F3: ${costPricingFailed?"\u7B97\u51FA\u4E0D\u53EF":"\u6599\u91D1\u3092\u8AAD\u307F\u8FBC\u307F\u4E2D\u2026"}`);
return}usageCostPendingData=null;const n=Array.isArray(e.messages)?e.messages:[],i=estimateConversationCost(
n,costPricing,n);if(t.total&&(t.textContent=costAmountText(i)+(i.unpriced?"\uFF08\u4E00\u90E8\u672A\u7B97\u5165\uFF09":
""),t.title=COST_ESTIMATE_NOTE),t.jpy&&fillCostEstimateJpy(t.jpy,i),t.meta){const a=[`\u56DE\u7B54 ${e.
answers}\u4EF6`,`API\u547C\u3073\u51FA\u3057 ${i.requests}\u56DE`];i.inferred&&a.push(`\u5C65\u6B74\u304B\u3089\u63A8\u5B9A ${i.
inferred}\u4EF6`),i.unpriced&&a.push(`\u4E00\u90E8\u672A\u7B97\u5165 ${i.unpriced}\u4EF6`),e.unreadable&&
a.push(`\u4F7F\u7528\u91CF\u672A\u53D6\u5F97 ${e.unreadable}\u4EF6`),e.truncated&&a.push("\u4EF6\u6570\u304C\u591A\u3044\u305F\u3081\u76F4\u8FD1\u5206\
\u306E\u307F"),t.meta.textContent=a.join(" \xB7 ")}renderUsageCostBreakdown(usageCostModelRows(i.items),
usageCostKeyRows(i.items)),setUsageCostStatus(""),t.note&&t.note.classList.remove("hidden")}r(renderUsageCostSummary,
"renderUsageCostSummary");function loadUsageCostSummary(e=usageCostPeriod){const t=usageCostElements();
if(!t.panel||(usageCostPeriod=USAGE_COST_PERIODS.some(i=>i.id===e)?e:"1m",markUsageCostPeriod(usageCostPeriod),
usageCostLoadedPeriod===usageCostPeriod&&t.total&&t.total.textContent&&!costPricingFailed))return;const n=++usageCostRequest;
setUsageCostStatus("\u96C6\u8A08\u4E2D\u2026"),fetch(`/api/usage/costs?period=${encodeURIComponent(usageCostPeriod)}`,
{credentials:"same-origin",headers:{Accept:"application/json"}}).then(i=>{if(!i.ok)throw new Error("\
usage_unavailable");return i.json()}).then(i=>{n===usageCostRequest&&(usageCostLoadedPeriod=usageCostPeriod,
renderUsageCostSummary(i))}).catch(()=>{n===usageCostRequest&&setUsageCostStatus("\u96C6\u8A08\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F\u3002\u6642\u9593\u3092\u304A\u3044\u3066\u518D\
\u5EA6\u304A\u8A66\u3057\u304F\u3060\u3055\u3044\u3002")})}r(loadUsageCostSummary,"loadUsageCostSumm\
ary");function refreshUsageCostSummary(){usageCostLoadedPeriod=null,loadUsageCostSummary(usageCostPeriod)}
r(refreshUsageCostSummary,"refreshUsageCostSummary");function selectUsageCostPeriod(e){if(usageCostPeriod===
e&&usageCostLoadedPeriod===e){markUsageCostPeriod(e);return}usageCostLoadedPeriod=null,loadUsageCostSummary(
e)}r(selectUsageCostPeriod,"selectUsageCostPeriod");const MATH_STEPS_HEADING_RE=/^\s{0,3}#{1,6}\s*(?:ステップ|Step)\s*(\d+)\s*(.*)$/i,
MATH_STEPS_DEFAULT_CONFIG=Object.freeze({basics:!1,level:"easy",step_size:"normal",diagrams:"auto",animation:!0}),
MATH_STEPS_PROGRESS_ROUTE="/api/math_steps/progress",MATH_STEPS_SIMPLIFY_ROUTE="/api/math_steps/simp\
lify",MATH_STEPS_SVG_MAX_CHARS=3e5,MATH_STEPS_MAX_EXPANDED_PER_STEP=8,MATH_STEPS_MAX_DISPLAY_STEPS=50,
mathStepsUiState={master:!1,enabled:!1,config:Object.assign({},MATH_STEPS_DEFAULT_CONFIG),loaded:!1,
modalBusy:!1},mathStepsRootState=new WeakMap,mathStepsTextByRoot=new WeakMap,mathStepsProgressTimers=new WeakMap,
mathStepsProgressInFlight=new WeakSet;function clampMathStepsIndex(e,t){const n=Math.floor(Number(e));
if(!Number.isFinite(n)||n<0)return 0;const i=Math.max(0,Number(t)||0);return Math.min(n,i)}r(clampMathStepsIndex,
"clampMathStepsIndex");function normalizeMathStepsConfig(e){let t=e;if(typeof t=="string")try{t=JSON.
parse(t)}catch{t=null}const n=t&&typeof t=="object"?t:{},i=["easy","normal","detailed"].includes(String(
n.level||""))?String(n.level):MATH_STEPS_DEFAULT_CONFIG.level,a=["small","normal","large"].includes(
String(n.step_size||""))?String(n.step_size):MATH_STEPS_DEFAULT_CONFIG.step_size,o=["auto","off"].includes(
String(n.diagrams||""))?String(n.diagrams):MATH_STEPS_DEFAULT_CONFIG.diagrams;return{basics:n.basics===
!0,level:i,step_size:a,diagrams:o,animation:n.animation!==!1}}r(normalizeMathStepsConfig,"normalizeM\
athStepsConfig");function normalizeMathStepsExpanded(e){const t={};return!e||typeof e!="object"||Array.
isArray(e)||Object.keys(e).forEach(n=>{if(!/^\d{1,4}$/.test(String(n)))return;const i=e[n];if(!Array.
isArray(i))return;const a=[];i.slice(0,MATH_STEPS_MAX_EXPANDED_PER_STEP).forEach(o=>{if(!o||typeof o!=
"object")return;const l=typeof o.body=="string"?o.body:"";if(!l.trim())return;const c=typeof o.title==
"string"?o.title:"";a.push({title:c.trim(),body:l})}),a.length&&(t[String(n)]=a)}),t}r(normalizeMathStepsExpanded,
"normalizeMathStepsExpanded");function normalizeMathStepsMessageState(e){let t=e;if(typeof t=="strin\
g")try{t=JSON.parse(t)}catch{t=null}const n=t&&typeof t=="object"&&!Array.isArray(t)?t:{},i={};return n.
simplified&&typeof n.simplified=="object"&&!Array.isArray(n.simplified)&&Object.keys(n.simplified).forEach(
a=>{const o=n.simplified[a];typeof o=="string"&&o.trim()&&(i[String(a)]=o)}),{current:clampMathStepsIndex(
n.current,50),max_reached:clampMathStepsIndex(n.max_reached,50),simplified:i,expanded:normalizeMathStepsExpanded(
n.expanded)}}r(normalizeMathStepsMessageState,"normalizeMathStepsMessageState");function buildMathStepsDisplaySteps(e,t){
const n=[],i=Array.isArray(e)?e:[],a=t&&typeof t=="object"?t:{};return i.forEach(o=>{const l=a[String(
o.index)];if(Array.isArray(l)&&l.length){l.forEach((c,d)=>{n.push({index:n.length,sourceIndex:o.index,
partIndex:d,expanded:!0,title:String(c.title||o.title||""),body:String(c.body||"")})});return}n.push(
{index:n.length,sourceIndex:o.index,partIndex:null,expanded:!1,title:o.title||"",body:o.body||""})}),
n.length>MATH_STEPS_MAX_DISPLAY_STEPS&&(n.length=MATH_STEPS_MAX_DISPLAY_STEPS),n}r(buildMathStepsDisplaySteps,
"buildMathStepsDisplaySteps");function parseMathSteps(e){const t=String(e||"").replace(/\r\n?/g,`
`),n=[],i=[];let a=null,o=null;const l=t.split(`
`);for(const m of l){if(o){const g=m.trim();g.length>=o.length&&g[0]===o[0]&&/^(`+|~+)$/.test(g)&&(o=
null)}else{const g=m.match(/^\s{0,3}(`{3,}|~{3,})(.*)$/);if(g&&!(g[1][0]==="`"&&g[2].includes("`"))){
o=g[1],(a?a.body:i).push(m);continue}const b=m.match(MATH_STEPS_HEADING_RE);if(b){a&&n.push(a),a={index:n.
length,number:Number(b[1])||n.length+1,title:String(b[2]||"").trim(),body:[]};continue}}(a?a.body:i).
push(m)}a&&n.push(a);const c=n.map((m,g)=>({index:g,number:m.number,title:m.title,body:m.body.join(`\

`).replace(/^\s*\n+/,"").replace(/\n+\s*$/,"")})),d=i.join(`
`).trim();return c.length&&d&&(c[0].body=`${d}

${c[0].body}`.trim()),{steps:c,preamble:d,hasSteps:c.length>0}}r(parseMathSteps,"parseMathSteps"),window.
parseMathSteps=parseMathSteps;function mathStepsReducedMotion(){try{return!!(window.matchMedia&&window.
matchMedia("(prefers-reduced-motion: reduce)").matches)}catch{return!1}}r(mathStepsReducedMotion,"ma\
thStepsReducedMotion");function renderMathStepsBodyHtml(e){const t=String(e||"").trim();return t?sanitizeMarkdownHtml(
t):'<div class="math-steps-empty">\u3053\u306E\u30B9\u30C6\u30C3\u30D7\u306E\u672C\u6587\u3092\u6E96\u5099\u3057\u3066\u3044\u307E\u3059\u2026</div>'}
r(renderMathStepsBodyHtml,"renderMathStepsBodyHtml");function sanitizeMathSvgMarkup(e){const t=String(
e||"").trim();if(!t||t.length>MATH_STEPS_SVG_MAX_CHARS||!/^<svg[\s>]/i.test(t.replace(/^(?:<\?xml[\s\S]*?\?>\s*|<!--[\s\S]*?-->\s*|<!DOCTYPE[^>]*>\s*)*/i,
"")))return"";let n=null;try{n=new DOMParser().parseFromString(t,"image/svg+xml")}catch{return""}if(!n||
!n.documentElement||n.querySelector("parsererror"))return"";const i=n.documentElement;if(String(i.nodeName||
"").toLowerCase()!=="svg")return"";const a=mathStepsReducedMotion()||mathStepsUiState.config.animation===
!1,o=new Set(["script","foreignobject","iframe","object","embed","image","video","audio"]),l=new Set(
["animate","animatetransform","animatemotion","set","discard"]),c=r(m=>{!m||!m.childNodes||Array.from(
m.childNodes).forEach(g=>{if(g.nodeType===1){const b=String(g.nodeName||"").toLowerCase();if(o.has(b)||
a&&l.has(b)){g.remove();return}if(b==="style"){const y=g.textContent||"";if(/@import|url\(\s*["']?\s*(?:https?:)?\/\//i.
test(y)){g.remove();return}if(a&&/@keyframes|animation/i.test(y)){g.remove();return}}Array.from(g.attributes||
[]).forEach(y=>{const w=String(y.name||"").toLowerCase(),x=String(y.value||"");if(w.startsWith("on")){
g.removeAttribute(y.name);return}(w==="href"||w==="xlink:href")&&!/^#/.test(x.trim())&&g.removeAttribute(
y.name),a&&/animation(-name|-duration|-iteration-count)?$/.test(w)&&g.removeAttribute(y.name),w==="s\
tyle"&&/url\(\s*["']?\s*(?:https?:)?\/\//i.test(x)&&g.removeAttribute(y.name)}),c(g)}})},"walk");c(i);
let d="";try{d=new XMLSerializer().serializeToString(i)}catch{return""}return/^<svg[\s>]/i.test(d)?d:
""}r(sanitizeMathSvgMarkup,"sanitizeMathSvgMarkup");function buildMathSvgRenderHtml(e){const t=sanitizeMathSvgMarkup(
e);if(!t)return"";let n=t.replace(/<svg\b([^>]*)>/i,(o,l)=>{let c=l;return/\sxmlns\s*=/i.test(c)||(c=
` xmlns="http://www.w3.org/2000/svg"${c}`),/\bxlink:/i.test(t)&&!/\sxmlns:xlink\s*=/i.test(c)&&(c=` \
xmlns:xlink="http://www.w3.org/1999/xlink"${c}`),`<svg${c}>`});const i=`data:image/svg+xml;charset=u\
tf-8,${encodeURIComponent(n)}`,a=hashString(t);return`<span class="mathsvg-render" data-svg-key="${escapeHtml(
a)}"><img src="${i}" alt="\u56F3" loading="lazy" decoding="async"></span>`}r(buildMathSvgRenderHtml,
"buildMathSvgRenderHtml"),window.buildMathSvgRenderHtml=buildMathSvgRenderHtml;function mathStepsStateAttr(e){
try{return escapeHtml(JSON.stringify(e||{}))}catch{return""}}r(mathStepsStateAttr,"mathStepsStateAtt\
r");function mathStepsStepMarkdown(e,t){const n=e.steps[t];if(!n)return"";if(n.expanded)return n.body;
const i=e.simplified?e.simplified[String(n.sourceIndex)]:"",a=e.showOriginal&&e.showOriginal.has(t);
return i&&!a?i:n.body}r(mathStepsStepMarkdown,"mathStepsStepMarkdown");function mathStepsCanRestore(e,t){
const n=e.steps[t];return n?n.expanded?!0:!!((e.simplified?e.simplified[String(n.sourceIndex)]:"")&&
!e.showOriginal.has(t)):!1}r(mathStepsCanRestore,"mathStepsCanRestore");function mathStepsTotalLabel(e){
const t=e.steps.length;return`${e.current+1} / ${t}${e.streaming?"+":""}`}r(mathStepsTotalLabel,"mat\
hStepsTotalLabel");function mathStepsPendingNext(e){return!!e.streaming&&e.current>=e.steps.length-1}
r(mathStepsPendingNext,"mathStepsPendingNext");function buildMathStepsHtml(e,t={}){const n=parseMathSteps(
e);if(!n.steps.length)return"";const i=normalizeMathStepsMessageState(t.state||{}),a=n.steps,o=buildMathStepsDisplaySteps(
a,i.expanded),l={originalSteps:a,expanded:Object.assign({},i.expanded),steps:o,current:clampMathStepsIndex(
t.current!==void 0?t.current:i.current,o.length-1),maxReached:Math.max(i.max_reached,i.current),simplified:Object.
assign({},i.simplified),showOriginal:new Set,streaming:!!t.streaming},c=l.steps[l.current],d=mathStepsStepMarkdown(
l,l.current),m=mathStepsCanRestore(l,l.current),g=mathStepsPendingNext(l),b=l.current>=l.steps.length-
1,y=b&&!g?"\u5B8C\u4E86":g?"\u6B21\u306E\u30B9\u30C6\u30C3\u30D7\u3092\u6E96\u5099\u4E2D\u2026":"\u308F\u304B\u3063\
\u305F\u3001\u6B21\u3078",w=g||b&&!g,x=t.messageId!==void 0&&t.messageId!==null?String(t.messageId):
"",k=t.jobId!==void 0&&t.jobId!==null?String(t.jobId):"";return`<div class="math-steps content-area"\
 role="group" aria-label="\u6570\u5B66\u30B9\u30C6\u30C3\u30D7\u89E3\u8AAC" ${['data-math-steps-root\
="1"',`data-current="${l.current}"`,`data-max-reached="${l.maxReached}"`,`data-total="${l.steps.length}\
"`,`data-streaming="${l.streaming?"1":"0"}"`,x?`data-message-id="${escapeHtml(x)}"`:"",k?`data-job-i\
d="${escapeHtml(k)}"`:"",`data-math-steps-state="${mathStepsStateAttr({current:i.current,max_reached:i.
max_reached,simplified:i.simplified,expanded:i.expanded})}"`].filter(Boolean).join(" ")}><div class=\
"math-steps-header"><span class="math-steps-counter">\u30B9\u30C6\u30C3\u30D7 ${mathStepsTotalLabel(
l)}</span><span class="math-steps-title">${escapeHtml(c.title||"")}</span></div><div class="math-ste\
ps-body" data-step-index="${l.current}" aria-live="polite"><div class="prose prose-invert text-sm br\
eak-words math-steps-prose">${renderMathStepsBodyHtml(d)}</div>`+(m?'<button type="button" class="ma\
th-steps-restore" data-math-steps-action="restore">\u5143\u306E\u8AAC\u660E\u306B\u623B\u3059</button>':
"")+`</div><div class="math-steps-actions"><button type="button" class="math-steps-next" data-math-s\
teps-action="next"${w?' disabled aria-disabled="true"':""}>${escapeHtml(y)}</button><div class="math\
-steps-sub-actions"><button type="button" class="math-steps-prev" data-math-steps-action="prev"${l.current<=
0?' disabled aria-disabled="true"':""}>\u524D\u3078</button><button type="button" class="math-steps-restart" d\
ata-math-steps-action="restart"${l.current<=0?' disabled aria-disabled="true"':""}>\u6700\u521D\u304B\u3089</button><but\
ton type="button" class="math-steps-simplify" data-math-steps-action="simplify"${l.streaming?' disab\
led aria-disabled="true"':""} title="\u3053\u306E\u30B9\u30C6\u30C3\u30D7\u3092\u3001\u3084\u3055\u3057\u3044\u8907\u6570\u306E\u30B9\u30C6\u30C3\u30D7\u306B\u5206\u3051\u307E\u3059"><i class="fas fa-wand-magic-sparkles"\
 aria-hidden="true"></i>\u3082\u3063\u3068\u3084\u3055\u3057\u304F</button></div></div><div class="math-steps-status" role="status" ari\
a-live="polite"></div></div>`}r(buildMathStepsHtml,"buildMathStepsHtml"),window.buildMathStepsHtml=buildMathStepsHtml;
function buildMathStepsBubbleHtml(e,t={}){if(!parseMathSteps(e).steps.length)return"";const i=t.mathSteps||
{};return buildMathStepsHtml(e,{state:i.state,messageId:i.messageId,jobId:i.jobId,streaming:!!i.streaming})}
r(buildMathStepsBubbleHtml,"buildMathStepsBubbleHtml"),window.buildMathStepsBubbleHtml=buildMathStepsBubbleHtml;
function mathStepsRootCounterEl(e){return e?e.querySelector(".math-steps-counter"):null}r(mathStepsRootCounterEl,
"mathStepsRootCounterEl");function mathStepsStatus(e,t){const n=e?e.querySelector(".math-steps-statu\
s"):null;n&&(n.textContent=String(t||""))}r(mathStepsStatus,"mathStepsStatus");function getMathStepsRootState(e){
if(!e)return null;let t=mathStepsRootState.get(e);if(t)return t;const n=e.getAttribute("data-message\
-id")||"";let i=mathStepsTextByRoot.get(e)||"";!i&&n&&typeof messageStore=="object"&&messageStore&&(i=
messageStore[n]||"");const a=parseMathSteps(i);if(!a.steps.length)return null;const o=normalizeMathStepsMessageState(
e.getAttribute("data-math-steps-state")||""),l=a.steps,c=buildMathStepsDisplaySteps(l,o.expanded);return t=
{originalSteps:l,expanded:Object.assign({},o.expanded),steps:c,current:clampMathStepsIndex(e.getAttribute(
"data-current"),c.length-1),maxReached:Math.max(o.max_reached,clampMathStepsIndex(e.getAttribute("da\
ta-max-reached"),c.length-1)),simplified:Object.assign({},o.simplified),showOriginal:new Set,streaming:e.
getAttribute("data-streaming")==="1"},mathStepsRootState.set(e,t),t}r(getMathStepsRootState,"getMath\
StepsRootState");function paintMathStepsRoot(e){const t=getMathStepsRootState(e);if(!e||!t||!t.steps.
length)return;t.current=clampMathStepsIndex(t.current,t.steps.length-1);const n=t.steps[t.current],i=mathStepsRootCounterEl(
e);i&&(i.textContent=`\u30B9\u30C6\u30C3\u30D7 ${mathStepsTotalLabel(t)}`);const a=e.querySelector("\
.math-steps-title");a&&(a.textContent=n.title||"");const o=e.querySelector(".math-steps-body"),l=mathStepsStepMarkdown(
t,t.current),c=mathStepsCanRestore(t,t.current);if(o){const x=new Map;o.querySelectorAll(".mathsvg-r\
ender[data-svg-key]").forEach(k=>{const S=k.getAttribute("data-svg-key");S&&!x.has(S)&&x.set(S,k)}),
o.setAttribute("data-step-index",String(t.current)),o.innerHTML=`<div class="prose prose-invert text\
-sm break-words math-steps-prose">${renderMathStepsBodyHtml(l)}</div>`+(c?'<button type="button" cla\
ss="math-steps-restore" data-math-steps-action="restore">\u5143\u306E\u8AAC\u660E\u306B\u623B\u3059</button>':
""),o.querySelectorAll(".mathsvg-render[data-svg-key]").forEach(k=>{const S=x.get(k.getAttribute("da\
ta-svg-key"));S&&k.replaceWith(S)});try{queueMessageDecorations(o,l)}catch{}}const d=mathStepsPendingNext(
t),m=t.current>=t.steps.length-1,g=e.querySelector(".math-steps-next");if(g){g.textContent=m&&!d?"\u5B8C\u4E86":
d?"\u6B21\u306E\u30B9\u30C6\u30C3\u30D7\u3092\u6E96\u5099\u4E2D\u2026":"\u308F\u304B\u3063\u305F\u3001\u6B21\u3078";
const x=d||m&&!d;g.disabled=x,g.setAttribute("aria-disabled",x?"true":"false")}const b=e.querySelector(
".math-steps-prev");if(b){const x=t.current<=0;b.disabled=x,b.setAttribute("aria-disabled",x?"true":
"false")}const y=e.querySelector(".math-steps-restart");if(y){const x=t.current<=0;y.disabled=x,y.setAttribute(
"aria-disabled",x?"true":"false")}const w=e.querySelector(".math-steps-simplify");w&&!w.dataset.busy&&
(w.disabled=!!t.streaming,w.setAttribute("aria-disabled",t.streaming?"true":"false")),e.setAttribute(
"data-current",String(t.current)),e.setAttribute("data-max-reached",String(t.maxReached)),e.setAttribute(
"data-total",String(t.steps.length)),e.setAttribute("data-streaming",t.streaming?"1":"0"),t.renderedStep=
t.current,t.renderedMarkdown=l}r(paintMathStepsRoot,"paintMathStepsRoot");function renderMathStepsInto(e,t,n={}){
if(!e)return!1;const i=parseMathSteps(t);if(!i.steps.length)return!1;const a=e.querySelector(".math-\
steps"),o=a?getMathStepsRootState(a):null,l=normalizeMathStepsMessageState(n.state||{}),c=o||{originalSteps:i.
steps,expanded:Object.assign({},l.expanded),steps:buildMathStepsDisplaySteps(i.steps,l.expanded),current:l.
current,maxReached:l.max_reached,simplified:Object.assign({},l.simplified),showOriginal:new Set,streaming:!!n.
streaming};c.originalSteps=i.steps,c.expanded=c.expanded||{},c.steps=buildMathStepsDisplaySteps(c.originalSteps,
c.expanded),c.streaming=n.streaming===!0,c.current=clampMathStepsIndex(c.current,c.steps.length-1),c.
maxReached=Math.max(c.maxReached,c.current);const d=a&&o&&o.renderedStep===c.current?o.renderedMarkdown:
null,m=mathStepsStepMarkdown(c,c.current),g=a?a.querySelector(".math-steps-body"):null,b=!!g&&d!==null&&
d===m,y=buildMathStepsHtml(t,{state:{current:c.current,max_reached:c.maxReached,simplified:c.simplified,
expanded:c.expanded},messageId:n.mathSteps&&n.mathSteps.messageId!==void 0?n.mathSteps.messageId:void 0,
jobId:n.mathSteps&&n.mathSteps.jobId!==void 0?n.mathSteps.jobId:void 0,streaming:c.streaming});if(!y)
return!1;e.innerHTML=y;const w=e.querySelector(".math-steps");if(!w)return!1;mathStepsRootState.set(
w,c),mathStepsTextByRoot.set(w,String(t||"")),c.renderedStep=c.current,c.renderedMarkdown=m;const x=w.
querySelector(".math-steps-body");if(b&&g&&x){const k=new Map;g.querySelectorAll(".mathsvg-render[da\
ta-svg-key]").forEach(S=>{const C=S.getAttribute("data-svg-key");C&&!k.has(C)&&k.set(C,S)}),x.querySelectorAll(
".mathsvg-render[data-svg-key]").forEach(S=>{const C=k.get(S.getAttribute("data-svg-key"));C&&S.replaceWith(
C)}),x.replaceWith(g)}else if(x)try{queueMessageDecorations(x,m)}catch{}return!0}r(renderMathStepsInto,
"renderMathStepsInto"),window.renderMathStepsInto=renderMathStepsInto;function mathStepsRootTargets(e){
if(!e)return null;const t=e.getAttribute("data-message-id"),n=e.getAttribute("data-job-id");return t&&
/^\d+$/.test(String(t))?{message_id:Number(t)}:n?{job_id:String(n)}:null}r(mathStepsRootTargets,"mat\
hStepsRootTargets");function postMathStepsProgress(e,t=0){const n=getMathStepsRootState(e),i=mathStepsRootTargets(
e);if(!n||!i||mathStepsProgressInFlight.has(e))return;const a=Object.assign({},i,{current:n.current,
max_reached:n.maxReached});return mathStepsProgressInFlight.add(e),apiFetch(MATH_STEPS_PROGRESS_ROUTE,
{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(a)}).then(o=>{if(!(o&&
o.ok))throw new Error(`progress ${o?o.status:"failed"}`)}).catch(()=>{t<4&&window.setTimeout(()=>postMathStepsProgress(
e,t+1),1200*(t+1))}).finally(()=>{mathStepsProgressInFlight.delete(e)})}r(postMathStepsProgress,"pos\
tMathStepsProgress");function bindMathStepsMessageId(e,t){if(!(!e||t===void 0||t===null))return e.setAttribute(
"data-message-id",String(t)),postMathStepsProgress(e)}r(bindMathStepsMessageId,"bindMathStepsMessage\
Id"),window.bindMathStepsMessageId=bindMathStepsMessageId;function scheduleMathStepsProgress(e){if(!e)
return;const t=mathStepsProgressTimers.get(e);t&&window.clearTimeout(t),mathStepsProgressTimers.set(
e,window.setTimeout(()=>{mathStepsProgressTimers.delete(e),postMathStepsProgress(e)},450))}r(scheduleMathStepsProgress,
"scheduleMathStepsProgress");function forgetMathStepsVariants(e,t){const n=mathStepsRootTargets(e),i=getMathStepsRootState(
e);!n||!i||apiFetch(MATH_STEPS_PROGRESS_ROUTE,{method:"POST",headers:{"Content-Type":"application/js\
on"},body:JSON.stringify(Object.assign({},n,{current:i.current,max_reached:i.maxReached,remove_simplified:[
t],remove_expanded:[t]}))}).catch(()=>{})}r(forgetMathStepsVariants,"forgetMathStepsVariants");function requestMathStepsSimplify(e,t){
const n=getMathStepsRootState(e),i=mathStepsRootTargets(e);if(!n||!i)return;if(!i.message_id){showToast(
"\u56DE\u7B54\u304C\u4FDD\u5B58\u3055\u308C\u305F\u5F8C\u306B\u300C\u3082\u3063\u3068\u3084\u3055\u3057\u304F\u300D\u3092\u4F7F\u3048\u307E\u3059",
"info",!1);return}if(n.streaming){showToast("\u56DE\u7B54\u306E\u751F\u6210\u304C\u7D42\u308F\u3063\u3066\u304B\u3089\u4F7F\u3048\u307E\u3059",
"info",!1);return}const a=n.steps[n.current];if(!a)return;const o={message_id:i.message_id,step_index:a.
sourceIndex};a.partIndex!==null&&a.partIndex!==void 0&&(o.part_index=a.partIndex),t&&(t.dataset.busy=
"1",t.disabled=!0,t.innerHTML='<i class="fas fa-circle-notch fa-spin" aria-hidden="true"></i>\u3084\u3055\u3057\u304F\u3057\u3066\u3044\
\u307E\u3059\u2026'),mathStepsStatus(e,"\u3053\u306E\u30B9\u30C6\u30C3\u30D7\u3092\u3001\u3084\u3055\u3057\u3044\u8907\u6570\u306E\u30B9\u30C6\u30C3\u30D7\u306B\u5206\u3051\u3066\u3044\u307E\u3059\u2026"),
apiFetch(MATH_STEPS_SIMPLIFY_ROUTE,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.
stringify(o)}).then(async l=>{const c=await l.json().catch(()=>({}));let d=c&&Array.isArray(c.steps)?
c.steps:[];if(!d.length&&c&&typeof c.text=="string"&&c.text.trim()&&(d=[{title:a.title,body:c.text}]),
!l.ok||!c||c.status!=="ok"||!d.length){const b=l.status===409?"\u3053\u308C\u4EE5\u4E0A\u30B9\u30C6\u30C3\u30D7\u3092\u5897\u3084\u305B\u307E\u305B\u3093":
c&&c.error?c.error:"\u3084\u3055\u3057\u3044\u8AAC\u660E\u3092\u4F5C\u308C\u307E\u305B\u3093\u3067\u3057\u305F";
throw new Error(b)}const m=normalizeMathStepsExpanded({[String(a.sourceIndex)]:d})[String(a.sourceIndex)];
if(!m||!m.length)throw new Error("\u3084\u3055\u3057\u3044\u8AAC\u660E\u3092\u4F5C\u308C\u307E\u305B\u3093\u3067\u3057\u305F");
const g=normalizeMathStepsMessageState(c.math_steps_state||{});n.simplified=Object.assign({},g.simplified),
n.expanded=Object.assign({},n.expanded,g.expanded,{[String(a.sourceIndex)]:m}),n.steps=buildMathStepsDisplaySteps(
n.originalSteps,n.expanded),n.current=clampMathStepsIndex(n.current,n.steps.length-1),n.showOriginal.
delete(n.current),t&&(delete t.dataset.busy,t.disabled=!1,t.innerHTML='<i class="fas fa-wand-magic-s\
parkles" aria-hidden="true"></i>\u3082\u3063\u3068\u3084\u3055\u3057\u304F'),mathStepsStatus(e,`\u3084\u3055\u3057\u3044\
\u8AAC\u660E\u306B\u5206\u3051\u307E\u3057\u305F\uFF08${m.length}\u30B9\u30C6\u30C3\u30D7\uFF09`),paintMathStepsRoot(
e)}).catch(l=>{mathStepsStatus(e,""),showToast(l&&l.message?l.message:"\u3084\u3055\u3057\u3044\u8AAC\u660E\u3092\u4F5C\u308C\u307E\u305B\u3093\u3067\u3057\u305F",
"error",!0),t&&(delete t.dataset.busy,t.disabled=!1,t.innerHTML='<i class="fas fa-wand-magic-sparkle\
s" aria-hidden="true"></i>\u3082\u3063\u3068\u3084\u3055\u3057\u304F')})}r(requestMathStepsSimplify,
"requestMathStepsSimplify");function handleMathStepsAction(e){const t=e.target&&e.target.closest?e.target.
closest("[data-math-steps-action]"):null;if(!t)return;const n=t.closest(".math-steps");if(!n)return;
const i=getMathStepsRootState(n);if(!i)return;const a=t.getAttribute("data-math-steps-action");if(a===
"simplify"){e.preventDefault(),requestMathStepsSimplify(n,t);return}if(e.preventDefault(),a==="resto\
re"){const o=i.steps[i.current];if(!o)return;if(o.expanded){const l=i.steps.findIndex(c=>c.sourceIndex===
o.sourceIndex);delete i.expanded[String(o.sourceIndex)],delete i.simplified[String(o.sourceIndex)],i.
steps=buildMathStepsDisplaySteps(i.originalSteps,i.expanded),i.current=clampMathStepsIndex(l>=0?l:0,
i.steps.length-1),i.maxReached=clampMathStepsIndex(i.maxReached,i.steps.length-1),i.showOriginal.delete(
i.current)}else i.showOriginal.add(i.current),delete i.simplified[String(o.sourceIndex)];forgetMathStepsVariants(
n,o.sourceIndex),mathStepsStatus(n,"\u5143\u306E\u8AAC\u660E\u306B\u623B\u3057\u307E\u3057\u305F"),scheduleMathStepsProgress(
n)}else if(a==="next"){if(i.current>=i.steps.length-1)return;i.current=clampMathStepsIndex(i.current+
1,i.steps.length-1),i.maxReached=Math.max(i.maxReached,i.current),i.showOriginal.delete(i.current),mathStepsStatus(
n,`\u30B9\u30C6\u30C3\u30D7 ${i.current+1} \u3092\u8868\u793A\u3057\u3066\u3044\u307E\u3059`),scheduleMathStepsProgress(
n)}else if(a==="prev"){if(i.current<=0)return;i.current=clampMathStepsIndex(i.current-1,i.steps.length-
1),i.showOriginal.delete(i.current),mathStepsStatus(n,`\u30B9\u30C6\u30C3\u30D7 ${i.current+1} \u306B\u623B\u308A\u307E\u3057\
\u305F`),scheduleMathStepsProgress(n)}else if(a==="restart")i.current=0,i.showOriginal.clear(),mathStepsStatus(
n,"\u6700\u521D\u306E\u30B9\u30C6\u30C3\u30D7\u306B\u623B\u308A\u307E\u3057\u305F"),scheduleMathStepsProgress(
n);else return;paintMathStepsRoot(n)}r(handleMathStepsAction,"handleMathStepsAction");function mathStepsChip(){
return get("enable-math-steps")}r(mathStepsChip,"mathStepsChip");function setMathStepsEnabled(e,t={}){
const n=!!e&&mathStepsUiState.master;mathStepsUiState.enabled=n;const i=mathStepsChip();return i&&i.
checked!==n&&(i.checked=n),n}r(setMathStepsEnabled,"setMathStepsEnabled"),window.setMathStepsEnabled=
setMathStepsEnabled;function applyMathStepsMaster(e){mathStepsUiState.master=!!e;const t=get("math-s\
teps-container");t&&t.classList.toggle("hidden",!mathStepsUiState.master),mathStepsUiState.master||setMathStepsEnabled(
!1,{persist:!1})}r(applyMathStepsMaster,"applyMathStepsMaster");function applyMathStepsSettings(e){!e||
typeof e!="object"||(mathStepsUiState.config=normalizeMathStepsConfig(Object.prototype.hasOwnProperty.
call(e,"math_steps_config")?e.math_steps_config:mathStepsUiState.config),Object.prototype.hasOwnProperty.
call(e,"math_steps_enabled")&&applyMathStepsMaster(e.math_steps_enabled===!0),mathStepsUiState.loaded=
!0)}r(applyMathStepsSettings,"applyMathStepsSettings"),window.applyMathStepsSettings=applyMathStepsSettings;
function applyMathStepsChatDefaults(e,t){if(!e||typeof e!="object")return;if(applyMathStepsSettings(
e),!mathStepsUiState.master){setMathStepsEnabled(!1,{persist:!1});return}const n=Object.prototype.hasOwnProperty.
call(e,"last_math_steps")?e.last_math_steps:void 0,i=Object.prototype.hasOwnProperty.call(e,"default\
_math_steps")?e.default_math_steps:!1;if(t&&n!==void 0&&n!==null){setMathStepsEnabled(n===!0,{persist:!1});
return}setMathStepsEnabled(i===!0,{persist:!1})}r(applyMathStepsChatDefaults,"applyMathStepsChatDefa\
ults"),window.applyMathStepsChatDefaults=applyMathStepsChatDefaults;function collectMathStepsSendOption(){
return!!(mathStepsUiState.master&&mathStepsUiState.enabled)}r(collectMathStepsSendOption,"collectMat\
hStepsSendOption"),window.collectMathStepsSendOption=collectMathStepsSendOption;function openMathStepsModal(){
const e=get("math-steps-config-modal");if(!e)return;const t=normalizeMathStepsConfig(mathStepsUiState.
config);get("math-steps-cfg-basics")&&(get("math-steps-cfg-basics").checked=t.basics),get("math-step\
s-cfg-level")&&(get("math-steps-cfg-level").value=t.level),get("math-steps-cfg-step-size")&&(get("ma\
th-steps-cfg-step-size").value=t.step_size),get("math-steps-cfg-diagrams")&&(get("math-steps-cfg-dia\
grams").value=t.diagrams),get("math-steps-cfg-animation")&&(get("math-steps-cfg-animation").checked=
t.animation);const n=get("math-steps-config-status");if(n&&(n.textContent=""),typeof showModal=="fun\
ction"?showModal("math-steps-config-modal"):e.classList.remove("hidden"),location.pathname!=="/math-\
steps")try{history.pushState({modal:"math-steps"},"","/math-steps")}catch{}}r(openMathStepsModal,"op\
enMathStepsModal"),window.openMathStepsModal=openMathStepsModal;function closeMathStepsModal(e=!1){const t=get(
"math-steps-config-modal");if(t&&(typeof hideModal=="function"?hideModal("math-steps-config-modal"):
t.classList.add("hidden")),!e&&location.pathname==="/math-steps")try{history.back()}catch{}}r(closeMathStepsModal,
"closeMathStepsModal"),window.closeMathStepsModal=closeMathStepsModal;async function saveMathStepsConfig(){
if(mathStepsUiState.modalBusy)return;const e=normalizeMathStepsConfig({basics:!!(get("math-steps-cfg\
-basics")&&get("math-steps-cfg-basics").checked),level:get("math-steps-cfg-level")?get("math-steps-c\
fg-level").value:void 0,step_size:get("math-steps-cfg-step-size")?get("math-steps-cfg-step-size").value:
void 0,diagrams:get("math-steps-cfg-diagrams")?get("math-steps-cfg-diagrams").value:void 0,animation:!!(get(
"math-steps-cfg-animation")&&get("math-steps-cfg-animation").checked)});mathStepsUiState.modalBusy=!0;
const t=get("math-steps-config-save");t&&(t.disabled=!0);const n=get("math-steps-config-status");n&&
(n.textContent="\u4FDD\u5B58\u3057\u3066\u3044\u307E\u3059\u2026");try{if(!(await apiFetch(CHAT_CONFIG.
urls.handleSettings,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({
math_steps_config:e})})).ok)throw new Error("\u8A2D\u5B9A\u3092\u4FDD\u5B58\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F");
mathStepsUiState.config=e,typeof userSettingsSnapshot=="object"&&userSettingsSnapshot&&(userSettingsSnapshot.
math_steps_config=e);try{browserFastBootstrap=null}catch{}n&&(n.textContent="\u4FDD\u5B58\u3057\u307E\u3057\u305F"),
showToast("\u6570\u5B66\u30B9\u30C6\u30C3\u30D7\u306E\u8A2D\u5B9A\u3092\u4FDD\u5B58\u3057\u307E\u3057\u305F",
"success",!1),closeMathStepsModal()}catch(i){n&&(n.textContent=""),showToast(i&&i.message?i.message:
"\u8A2D\u5B9A\u3092\u4FDD\u5B58\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F","error",!0)}finally{
mathStepsUiState.modalBusy=!1,t&&(t.disabled=!1)}}r(saveMathStepsConfig,"saveMathStepsConfig"),window.
saveMathStepsConfig=saveMathStepsConfig;function buildMathStepsPdfHtml(e,t){const n=parseMathSteps(e);
if(!n.steps.length)return"";const i=normalizeMathStepsMessageState(t);return buildMathStepsDisplaySteps(
n.steps,i.expanded).map(o=>{const l=o.expanded?"":i.simplified[String(o.sourceIndex)],c=o.expanded?o.
body:l&&l.trim()?l:o.body;return`<div class="math-steps-pdf-step"><h3 class="math-steps-pdf-heading"\
>\u30B9\u30C6\u30C3\u30D7 ${o.index+1}${o.title?` ${pdfEscapeAttr(o.title)}`:""}</h3><div class="mat\
h-steps-pdf-body">${sanitizeMarkdownHtml(c)}</div>`+(o.expanded||l&&l.trim()?'<div class="math-steps\
-pdf-note">\uFF08\u3084\u3055\u3057\u3044\u8AAC\u660E\uFF09</div>':"")+"</div>"}).join("")}r(buildMathStepsPdfHtml,
"buildMathStepsPdfHtml"),window.buildMathStepsPdfHtml=buildMathStepsPdfHtml;function prepareMathStepsCopyText(e){
const t=String(e||"");if(!t)return t;const n=r(o=>String(o||"").replace(/(`{3,}|~{3,})mathsvg[^\n]*\n[\s\S]*?\n\1[ \t]*(?=\n|$)/gi,
`\uFF3B\u56F3\uFF3D
`),"withoutMathSvg"),i=parseMathSteps(t);if(!i.steps.length)return n(t);const a=[];return i.steps.forEach(
o=>{const l=o.title?` ${o.title}`:"";a.push(`## \u30B9\u30C6\u30C3\u30D7 ${o.index+1}${l}`),a.push(""),
a.push(n(o.body).trim()),a.push("")}),a.join(`
`).replace(/\n{3,}/g,`

`).trim()}r(prepareMathStepsCopyText,"prepareMathStepsCopyText"),window.prepareMathStepsCopyText=prepareMathStepsCopyText;
function initMathSteps(){const e=mathStepsChip();e&&e.addEventListener("change",()=>{const t=!!e.checked;
if(t){const n=[];if(typeof canvasModeEnabled!="undefined"&&canvasModeEnabled){try{syncCanvasModeUi(!1)}catch{}
n.push("Canvas")}if(typeof codingModeEnabled!="undefined"&&codingModeEnabled){try{syncCodingModeUi(!1)}catch{}
n.push("Coding")}n.length&&showToast(`${n.join("\u3068")}\u3092\u30AA\u30D5\u306B\u3057\u307E\u3057\u305F`,
"info",!1)}setMathStepsEnabled(t,{persist:!0})}),["enable-canvas-mode","enable-coding-mode"].forEach(
t=>{const n=get(t);n&&n.addEventListener("change",()=>{!n.checked||!mathStepsUiState.enabled||(setMathStepsEnabled(
!1,{persist:!1}),showToast("\u6570\u5B66\u30B9\u30C6\u30C3\u30D7\u3092\u30AA\u30D5\u306B\u3057\u307E\u3057\u305F",
"info",!1))})}),document.addEventListener("click",t=>{try{handleMathStepsAction(t)}catch(n){console.
error(n)}}),ensureUserSettingsSnapshot().then(t=>{if(!t||(applyMathStepsSettings(t),!mathStepsUiState.
master))return;if(!!t.use_last_chat_settings){const i=Object.prototype.hasOwnProperty.call(t,"last_m\
ath_steps")?t.last_math_steps:null;if(i!=null){setMathStepsEnabled(i===!0,{persist:!1});return}}setMathStepsEnabled(
t.default_math_steps===!0,{persist:!1})}).catch(()=>{}),document.addEventListener("keydown",t=>{var n;
t.key==="Escape"&&((n=get("math-steps-config-modal"))!=null&&n.classList.contains("modal-open"))&&closeMathStepsModal()})}
r(initMathSteps,"initMathSteps"),window.initMathSteps=initMathSteps,document.addEventListener("DOMCo\
ntentLoaded",()=>{try{initMathSteps()}catch(e){console.error("math steps init failed",e)}},{once:!0}),
r((function(){const t={projects:[],activeProjectUuid:null,activeProjectName:"",viewingProjectUuid:null,
viewingProjectDetail:null,editingProjectUuid:null,movingThreadId:null,projectThreadsPage:1,projectThreadsHasNext:!1,
projectThreadsQuery:"",projectThreadsReqSeq:0,projectViewHideTimer:null,searchTimer:null},n=r(L=>document.
getElementById(L),"byId");function i(L,O){return String(L||"").replace("/0","/"+encodeURIComponent(String(
O||"")))}r(i,"projectUrl");function a(L,O){return(window.CHAT_CONFIG&&window.CHAT_CONFIG.urls&&window.
CHAT_CONFIG.urls.handleProjectFileItem||"/api/projects/0/files/0").replace("/projects/0/","/projects\
/"+encodeURIComponent(String(L||""))+"/").replace(/\/files\/0$/,"/files/"+encodeURIComponent(String(
O||"")))}r(a,"projectFileItemUrl");function o(L){const O=Number(L||0);return O<1024?`${O} B`:O<1024*
1024?`${(O/1024).toFixed(1)} KB`:`${(O/(1024*1024)).toFixed(1)} MB`}r(o,"formatBytes");function l(L){
return typeof escapeHtml=="function"?escapeHtml(L==null?"":String(L)):String(L==null?"":L).replace(/&/g,
"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;").replace(/'/g,"&#39;")}r(l,
"esc");function c(){const L=[];try{typeof MODELS!="undefined"&&Array.isArray(MODELS)&&MODELS.forEach(
O=>{(O.items||[]).forEach(F=>{const R=String(F.id||""),K=R.toLowerCase();R&&(/(image|video|tts|audio|live|embedding|ocr|transcribe|lyria|veo|sora|ideogram|dall-e|imagen|search)/.
test(K)||(K.startsWith("gemini-")||K.startsWith("gpt-")||K.startsWith("o1-")||K.startsWith("o3-")||K.
startsWith("claude-")||K.startsWith("grok-")||K.startsWith("glm-"))&&L.push({id:R,name:F.name||R,group:O.
group||""}))})})}catch{}return L}r(c,"listVisionCapableModels");function d(L,O,F){if(!L)return;const R=String(
O||"").trim(),K=F?`\u30E6\u30FC\u30B6\u30FC\u8A2D\u5B9A\u306E\u65E2\u5B9A\u5024\u3092\u4F7F\u3046 (${F}\
)`:"\u30E6\u30FC\u30B6\u30FC\u8A2D\u5B9A\u306E\u65E2\u5B9A\u5024\u3092\u4F7F\u3046",P=c();let H=`<op\
tion value="">${l(K)}</option>`,V=!R;P.forEach(D=>{D.id===R&&(V=!0),H+=`<option value="${l(D.id)}">${l(
D.name)}</option>`}),R&&!V&&(H+=`<option value="${l(R)}">${l(R)}</option>`),L.innerHTML=H,L.value=R}
r(d,"populateVisionModelSelect");function m(){try{const L=n("set-default-vision-model");if(L&&L.value)
return L.value;if(typeof currentVisionModel=="string"&&currentVisionModel)return currentVisionModel}catch{}
return"gemini-3-flash-preview"}r(m,"getDefaultVisionModelFromSettings");function g(){const L=n("proj\
ect-chat-banner"),O=n("project-chat-banner-name"),F=n("project-chat-banner-meta");if(!L)return;const R=n(
"project-view"),K=!!(R&&!R.classList.contains("hidden"));if(!t.activeProjectUuid||K){L.classList.add(
"hidden");return}const P=t.projects.find(V=>V.uuid===t.activeProjectUuid),H=t.activeProjectName||P&&
P.name||"Project";if(O&&(O.textContent=H),F){const V=P?Number(P.file_count||0):0;F.textContent=V>0?`\
\u5171\u6709\u30D5\u30A1\u30A4\u30EB ${V}\u4EF6`:""}L.classList.remove("hidden")}r(g,"updateProjectC\
hatBanner");function b(){const L=n("project-list");if(L){if(!t.projects.length){L.innerHTML='<div cl\
ass="px-2 py-1 text-[11px] text-gray-500">\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8\u306A\u3057</div>';return}
L.innerHTML="",t.projects.forEach(O=>{const F=t.viewingProjectUuid===O.uuid||t.activeProjectUuid===O.
uuid,R=document.createElement("div");R.className=`px-2 py-1.5 rounded hover:bg-gray-700 cursor-point\
er text-xs text-gray-300 flex items-center justify-between gap-1 group ${F?"bg-gray-700/60 border-l-\
2 border-amber-400":""}`,R.dataset.projectUuid=O.uuid;const K=Number(O.thread_count||0);R.innerHTML=
`
                        <div class="flex items-center gap-1.5 min-w-0 flex-1">
                            <i class="fas fa-folder text-amber-300/90 text-[11px] shrink-0"></i>
                            <span class="truncate">${l(O.name)}</span>
                        </div>
                        <div class="flex items-center gap-1 shrink-0">
                            <span class="text-[10px] text-gray-500">${K}</span>
                            <button type="button" class="text-gray-500 hover:text-white px-1 opacity\
-100 md:opacity-0 md:group-hover:opacity-100 transition" data-project-edit="${l(O.uuid)}" title="\u30D7\u30ED\u30B8\
\u30A7\u30AF\u30C8\u3092\u7DE8\u96C6">
                                <i class="fas fa-pen text-[10px]"></i>
                            </button>
                        </div>
                    `,R.onclick=P=>{if(P.target&&P.target.closest?P.target.closest("[data-project-ed\
it]"):null){P.stopPropagation(),window.openProjectModal(O.uuid);return}window.openProjectView(O.uuid)},
L.appendChild(R)})}}r(b,"renderSidebarProjects");async function y(){try{const L=window.CHAT_CONFIG&&
window.CHAT_CONFIG.urls&&window.CHAT_CONFIG.urls.handleProjects||"/api/projects",O=await apiFetch(L);
if(!O.ok)return t.projects;const F=await O.json();Array.isArray(F)&&(t.projects=F,b(),g())}catch(L){
console.error("Failed to load projects:",L)}return t.projects}r(y,"loadProjects");function w(L){const O=n(
"project-view-file-list"),F=n("project-view-file-count");if(!O)return;const R=L&&Array.isArray(L.files)?
L.files:[];if(F&&(F.textContent=`(${R.length})`),!R.length){O.innerHTML='<div class="text-xs text-gr\
ay-500 py-3 text-center">\u5171\u6709\u30D5\u30A1\u30A4\u30EB\u306F\u307E\u3060\u3042\u308A\u307E\u305B\u3093\u3002\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u307E\u305F\u306F\u30E9\u30A4\u30D6\u30E9\u30EA\u304B\u3089\u8FFD\u52A0\u3067\u304D\u307E\u3059\u3002</div>';
return}O.innerHTML="",R.forEach(K=>{const P=document.createElement("div");P.className="flex items-ce\
nter justify-between gap-2 rounded-lg border border-gray-700/70 bg-gray-900/70 px-2.5 py-2 text-xs";
const H=K.is_image?"fa-image text-purple-300":"fa-file-lines text-blue-300",V=K.note?`<div class="te\
xt-[10px] text-gray-400 truncate">${l(K.note)}</div>`:"";P.innerHTML=`
                        <div class="flex items-center gap-2 min-w-0 flex-1">
                            <i class="fas ${H} shrink-0"></i>
                            <div class="min-w-0 flex-1">
                                <div class="text-gray-200 truncate" title="${l(K.filename)}">${l(K.filename)}\
</div>
                                ${V}
                                <div class="text-[10px] text-gray-500">${l(o(K.size))}${K.is_image?"\
 \xB7 \u753B\u50CF":""}</div>
                            </div>
                        </div>
                        <div class="flex items-center gap-1 shrink-0">
                            <button type="button" class="text-gray-400 hover:text-blue-300 p-1" data\
-pf-note="${K.id}" title="\u30E1\u30E2\u3092\u7DE8\u96C6"><i class="fas fa-note-sticky text-[11px]"></i></button>
                            <button type="button" class="text-gray-400 hover:text-red-400 p-1" data-\
pf-remove="${K.id}" title="\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8\u304B\u3089\u5916\u3059"><i class="fas fa-times text-[11px]"></i></button>
                        </div>
                    `,P.onclick=async D=>{if(D.target&&D.target.closest?D.target.closest("[data-pf-n\
ote]"):null){D.stopPropagation();const J=prompt("\u3053\u306E\u30D5\u30A1\u30A4\u30EB\u306E\u77ED\u3044\u8AAC\u660E\u30FB\u30E1\u30E2\uFF08\u30E2\u30C7\u30EB\u304C\u53C2\u7167\u5224\u65AD\u306B\u4F7F\u3044\u307E\u3059\uFF09:",
K.note||"");if(J===null)return;try{(await apiFetch(a(L.uuid,K.id),{method:"PUT",headers:{"Content-Ty\
pe":"application/json"},body:JSON.stringify({note:J})})).ok?(await j(),showToast("\u30D5\u30A1\u30A4\u30EB\u306E\u30E1\u30E2\u3092\u66F4\u65B0\u3057\u307E\u3057\u305F",
"success")):showToast("\u30E1\u30E2\u306E\u66F4\u65B0\u306B\u5931\u6557\u3057\u307E\u3057\u305F","er\
ror",!0)}catch{showToast("\u30E1\u30E2\u306E\u66F4\u65B0\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}return}if(D.target&&D.target.closest?D.target.closest("[data-pf-remove]"):null){if(D.stopPropagation(),
!confirm(`\u300C${K.filename}\u300D\u3092\u3053\u306E\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8\u304B\u3089\u5916\u3057\u307E\u3059\u304B\uFF1F
\uFF08\u30D5\u30A1\u30A4\u30EB\u30E9\u30A4\u30D6\u30E9\u30EA\u306E\u5B9F\u4F53\u306F\u6B8B\u308A\u307E\u3059\uFF09`))
return;try{(await apiFetch(a(L.uuid,K.id),{method:"DELETE"})).ok?(await j(),await y(),showToast("\u30D7\u30ED\u30B8\
\u30A7\u30AF\u30C8\u304B\u3089\u30D5\u30A1\u30A4\u30EB\u3092\u5916\u3057\u307E\u3057\u305F","success")):
showToast("\u30D5\u30A1\u30A4\u30EB\u306E\u89E3\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F","er\
ror",!0)}catch{showToast("\u30D5\u30A1\u30A4\u30EB\u306E\u89E3\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}}},O.appendChild(P)})}r(w,"renderProjectFiles");function x(L){const O=n("project-view-vi\
sion-toggle"),F=n("project-view-vision-model-wrap"),R=n("project-view-vision-model-select"),K=n("pro\
ject-view-vision-hint");if(!O)return;const P=!!(L&&L.use_vision_for_images);O.checked=P,F&&F.classList.
toggle("hidden",!P),R&&d(R,L?L.vision_model:"",m()),K&&(K.textContent=P?`ON: \u5171\u6709\u753B\u50CF\u304C\u53C2\u7167\u3055\u308C\u305F\u3068\u304D ${L.
effective_vision_model||m()} \u3067\u30C6\u30AD\u30B9\u30C8\u89E3\u6790\u3057\u307E\u3059\u3002`:"OF\
F\u306E\u3068\u304D\u306F\u5171\u6709\u753B\u50CF\u306E\u4E2D\u8EAB\u3092\u8AAD\u307E\u305A\u3001\u30E1\u30BF\u60C5\u5831\u3068\u6848\u5185\u306E\u307F\u8FD4\u3057\u307E\u3059\u3002")}
r(x,"renderProjectVisionBar");function k(L,O=5){if(!L)return;const F=["62%","48%","74%","55%","68%"];
let R='<div class="space-y-1.5" aria-busy="true" aria-label="\u30C1\u30E3\u30C3\u30C8\u4E00\u89A7\u3092\u8AAD\u307F\u8FBC\u307F\u4E2D">';
for(let K=0;K<O;K++){const P=F[K%F.length];R+=`<div class="project-thread-skeleton-row"><div class="\
project-thread-skeleton-left"><div class="project-thread-skeleton-star project-thread-skeleton-shimm\
er"></div><div class="project-thread-skeleton-title project-thread-skeleton-shimmer" style="width:${P}\
"></div></div><div class="project-thread-skeleton-actions"><div class="project-thread-skeleton-dot p\
roject-thread-skeleton-shimmer"></div><div class="project-thread-skeleton-dot project-thread-skeleto\
n-shimmer"></div></div></div>`}R+="</div>",L.innerHTML=R}r(k,"renderProjectThreadsSkeleton");function S(){
const L=n("project-view");if(L){if(t.projectViewHideTimer&&(clearTimeout(t.projectViewHideTimer),t.projectViewHideTimer=
null),L.classList.remove("project-view-enter","project-view-leave"),typeof window.showModal=="functi\
on"){window.showModal("project-view");return}L.classList.remove("hidden"),L.style.display="flex"}}r(
S,"showProjectViewAnimated");function C(){const L=n("project-view");if(!(!L||L.classList.contains("h\
idden"))){if(t.projectViewHideTimer&&(clearTimeout(t.projectViewHideTimer),t.projectViewHideTimer=null),
L.classList.remove("project-view-enter","project-view-leave"),typeof window.hideModal=="function"){window.
hideModal("project-view");return}L.classList.add("hidden"),L.style.display="none"}}r(C,"hideProjectV\
iewAnimated");async function $(L,O=!1){var V,D;const F=n("project-view-thread-list"),R=n("project-vi\
ew-thread-more-btn");if(!F||!L)return;const K=++t.projectThreadsReqSeq;O||(t.projectThreadsPage=1,t.
projectThreadsHasNext=!1,R&&R.classList.add("hidden"),k(F,5));const H=`${i(((D=(V=window.CHAT_CONFIG)==
null?void 0:V.urls)==null?void 0:D.handleProjectThreads)||"/api/projects/0/threads",L)}?q=${encodeURIComponent(
t.projectThreadsQuery||"")}&page=${t.projectThreadsPage}`;try{const G=await apiFetch(H);if(K!==t.projectThreadsReqSeq)
return;if(!G.ok){O||(F.innerHTML='<div class="text-xs text-red-400 py-4 text-center">\u30C1\u30E3\u30C3\u30C8\u306E\u8AAD\u307F\u8FBC\u307F\u306B\u5931\u6557\u3057\u307E\u3057\
\u305F\u3002</div>');return}const se=await G.json();if(K!==t.projectThreadsReqSeq)return;const J=Array.
isArray(se.threads)?se.threads:[];O||(F.innerHTML=""),!O&&!J.length?F.innerHTML='<div class="text-xs\
 text-gray-500 py-4 text-center">\u3053\u306E\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8\u306B\u306F\u307E\u3060\u30C1\u30E3\u30C3\u30C8\u304C\u3042\u308A\u307E\u305B\u3093\u3002\u300C\u65B0\u898F\u30C1\u30E3\u30C3\u30C8\u300D\u307E\u305F\u306F\u300C\u65E2\u5B58\u30C1\u30E3\u30C3\u30C8\u3092\u8FFD\u52A0\u300D\u304B\u3089\u8FFD\u52A0\u3067\u304D\u307E\u3059\u3002</div>':
J.forEach(X=>{const de=String(X.id),ue=document.createElement("div"),ne=X.is_bookmarked?"text-yellow\
-400":"text-gray-500",pe=X.is_temporary?'<span class="text-[9px] text-amber-300 border border-amber-\
500/50 rounded px-1">\u4E00\u6642</span>':"";ue.className="p-2 rounded-lg hover:bg-gray-700/70 curso\
r-pointer text-xs text-gray-200 flex items-center justify-between gap-2 group border border-transpar\
ent hover:border-gray-700",ue.innerHTML=`
                                <div class="flex items-center gap-1.5 min-w-0 flex-1">
                                    <button type="button" class="${ne} hover:text-yellow-400 px-1" d\
ata-pt-star="${l(de)}"><i class="fas fa-star text-[10px]"></i></button>
                                    <span class="truncate">${l(X.title||"New Chat")}</span>
                                    ${pe}
                                </div>
                                <div class="flex items-center gap-1 shrink-0 opacity-100 md:opacity-\
0 md:group-hover:opacity-100 transition">
                                    <button type="button" class="text-gray-400 hover:text-amber-300 \
px-1" data-pt-move="${l(de)}" title="\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8\u79FB\u52D5\u30FB\u89E3\u9664"><i class="fas fa-folder-open text-[11px]"></i></bu\
tton>
                                    <button type="button" class="text-gray-400 hover:text-white px-1\
" data-pt-rename="${l(de)}" title="\u540D\u524D\u5909\u66F4"><i class="fas fa-pen text-[11px]"></i></button>
                                    <button type="button" class="text-gray-400 hover:text-red-400 px\
-1" data-pt-delete="${l(de)}" title="\u524A\u9664"><i class="fas fa-trash text-[11px]"></i></button>
                                </div>
                            `,ue.onclick=async Q=>{var ke,lt,he,ye,me,oe,Je,et;if((lt=(ke=Q.target)==
null?void 0:ke.closest)==null?void 0:lt.call(ke,"[data-pt-star]")){Q.stopPropagation(),typeof toggleBookmark==
"function"&&await toggleBookmark(Q,de),await $(L,!1);return}if((ye=(he=Q.target)==null?void 0:he.closest)==
null?void 0:ye.call(he,"[data-pt-move]")){Q.stopPropagation(),window.openMoveThreadProjectModal(Q,de,
X.title||"New Chat",L);return}if((oe=(me=Q.target)==null?void 0:me.closest)==null?void 0:oe.call(me,
"[data-pt-rename]")){Q.stopPropagation(),typeof renameThread=="function"&&await renameThread(Q,de),setTimeout(
()=>$(L,!1),300);return}if((et=(Je=Q.target)==null?void 0:Je.closest)==null?void 0:et.call(Je,"[data\
-pt-delete]")){Q.stopPropagation(),typeof deleteThread=="function"&&await deleteThread(Q,de),setTimeout(
()=>{$(L,!1),y()},300);return}window.hideProjectViewForChat(),typeof loadMessages=="function"&&loadMessages(
de)},F.appendChild(ue)}),t.projectThreadsHasNext=!!se.has_next,t.projectThreadsHasNext&&t.projectThreadsPage++,
R&&R.classList.toggle("hidden",!t.projectThreadsHasNext)}catch(G){console.error("Failed to load proj\
ect threads:",G)}}r($,"loadProjectThreads");async function j(){var P,H;if(!t.viewingProjectUuid)return null;
const L=i(((H=(P=window.CHAT_CONFIG)==null?void 0:P.urls)==null?void 0:H.handleProjectItem)||"/api/p\
rojects/0",t.viewingProjectUuid),O=await apiFetch(L);if(!O.ok)return null;const F=await O.json();t.viewingProjectDetail=
F,t.activeProjectUuid=F.uuid,t.activeProjectName=F.name,n("project-view-name")&&(n("project-view-nam\
e").textContent=F.name||"");const R=n("project-view-desc");R&&(R.textContent=F.description||"",R.classList.
toggle("hidden",!F.description));const K=n("project-view-instruction-preview");return K&&(K.textContent=
F.instruction&&String(F.instruction).trim()?F.instruction:"\uFF08\u672A\u8A2D\u5B9A\uFF09"),x(F),w(F),
F}r(j,"refreshViewingProject"),window.openProjectView=async(L,O={})=>{if(!L)return;t.viewingProjectUuid=
String(L),t.activeProjectUuid=String(L);const F=t.projects.find(R=>R.uuid===t.viewingProjectUuid);if(F&&
(t.activeProjectName=F.name,n("project-view-name")&&(n("project-view-name").textContent=F.name||"")),
S(),n("welcome-screen")&&n("welcome-screen").classList.add("hidden"),g(),b(),!O.skipHistory){const R="\
/p/"+encodeURIComponent(t.viewingProjectUuid);location.pathname!==R&&history.pushState({projectUuid:t.
viewingProjectUuid},"",R)}if(window.innerWidth<768&&n("overlay"))try{n("overlay").click()}catch{}t.projectThreadsQuery=
"",n("project-view-thread-search")&&(n("project-view-thread-search").value=""),await Promise.all([j(),
$(t.viewingProjectUuid,!1)])},window.refreshViewingProjectThreads=()=>{t.viewingProjectUuid&&$(t.viewingProjectUuid,
!1)},window.isProjectViewOpen=()=>{const L=n("project-view");return!!(t.viewingProjectUuid||L&&!L.classList.
contains("hidden"))},window.hideProjectViewForChat=()=>{C(),t.viewingProjectUuid=null,g(),b()},window.
closeProjectView=(L={})=>{C(),t.viewingProjectUuid=null,t.viewingProjectDetail=null,L.keepContext||(t.
activeProjectUuid=null,t.activeProjectName=""),g(),b(),!L.skipHistory&&location.pathname.startsWith(
"/p/")&&history.pushState({},"","/"),!L.keepWelcome&&!currentThreadId&&n("welcome-screen")&&n("welco\
me-screen").classList.remove("hidden")},window.setActiveProjectContext=(L,O)=>{t.activeProjectUuid=L?
String(L):null,t.activeProjectName=O?String(O):"",g(),b()},window.getActiveProjectId=()=>t.activeProjectUuid||
null,window.openProjectModal=async(L=null)=>{var se,J;t.editingProjectUuid=L?String(L):null;const O=n(
"project-modal-title"),F=n("project-name-input"),R=n("project-desc-input"),K=n("project-inst-input"),
P=n("project-use-vision-toggle"),H=n("project-vision-model-wrap"),V=n("project-vision-model-select");
let D=null;if(t.editingProjectUuid&&(D=t.viewingProjectDetail&&t.viewingProjectDetail.uuid===t.editingProjectUuid?
t.viewingProjectDetail:t.projects.find(X=>X.uuid===t.editingProjectUuid),!D))try{const X=await apiFetch(
i(((J=(se=window.CHAT_CONFIG)==null?void 0:se.urls)==null?void 0:J.handleProjectItem)||"/api/project\
s/0",t.editingProjectUuid));X.ok&&(D=await X.json())}catch{}O&&(O.textContent=D?"Edit Project":"Crea\
te New Project"),F&&(F.value=D&&D.name||""),R&&(R.value=D&&D.description||""),K&&(K.value=D&&D.instruction||
"");const G=!!(D&&D.use_vision_for_images);P&&(P.checked=G),H&&H.classList.toggle("hidden",!G),V&&d(
V,D?D.vision_model:"",m()),showModal("project-modal"),F&&setTimeout(()=>F.focus(),50)},window.closeProjectModal=
(L=!1)=>{hideModal("project-modal"),t.editingProjectUuid=null,!L&&location.pathname==="/project"&&history.
back()},window.openMoveThreadProjectModal=async(L,O,F,R=null)=>{L&&typeof L.stopPropagation=="functi\
on"&&L.stopPropagation(),t.movingThreadId=String(O||""),t.projects.length||await y();const K=n("move\
-thread-project-chat-name");K&&(K.textContent=F||"\u30C1\u30E3\u30C3\u30C8");const P=n("move-thread-\
project-select");if(P){let H='<option value="">\uFF08\u672A\u6240\u5C5E / \u901A\u5E38\u306E\u5C65\u6B74\u3078\u623B\u3059\uFF09</option>';
t.projects.forEach(V=>{H+=`<option value="${l(V.uuid)}">${l(V.name)}</option>`}),P.innerHTML=H,P.value=
R?String(R):""}showModal("move-thread-project-modal")},window.closeMoveThreadProjectModal=()=>{hideModal(
"move-thread-project-modal"),t.movingThreadId=null},window.syncThreadProjectSettingsModal=L=>{const O=n(
"thread-project-select"),F=n("thread-project-instruction-controls"),R=n("thread-include-project-inst\
ruction"),K=n("thread-project-instruction-preview"),P=n("thread-open-project-btn");if(!O)return;let H='\
<option value="">\uFF08\u672A\u6240\u5C5E\uFF09</option>';t.projects.forEach(G=>{H+=`<option value="${l(
G.uuid)}">${l(G.name)}</option>`});const V=L&&L.project_id?String(L.project_id):"";V&&!t.projects.some(
G=>G.uuid===V)&&(H+=`<option value="${l(V)}">${l(L.project_name||V)}</option>`),O.innerHTML=H,O.value=
V,R&&(R.checked=L?L.include_project_instruction!==!1:!0);const D=r(()=>{const G=O.value||"";if(F&&F.
classList.toggle("hidden",!G),K)if(G&&L&&G===String(L.project_id||""))K.value=L.project_instruction||
"";else if(G){const se=t.projects.find(J=>J.uuid===G);K.value=se&&se.instruction||""}else K.value="";
P&&(P.onclick=()=>{O.value&&(typeof window.closeThreadModal=="function"&&window.closeThreadModal(!0),
window.openProjectView(O.value))})},"updateControls");O.onchange=D,D()};async function U(){var K,P;if(!t.
viewingProjectUuid)return;const L=n("project-view-vision-toggle"),O=n("project-view-vision-model-sel\
ect"),F=!!(L&&L.checked),R=O&&O.value||"";try{const H=i(((P=(K=window.CHAT_CONFIG)==null?void 0:K.urls)==
null?void 0:P.handleProjectItem)||"/api/projects/0",t.viewingProjectUuid),V=await apiFetch(H,{method:"\
PUT",headers:{"Content-Type":"application/json"},body:JSON.stringify({use_vision_for_images:F,vision_model:R})});
if(V.ok){const D=await V.json();t.viewingProjectDetail=D,x(D),await y(),showToast("\u753B\u50CF\u306EVision\u30E2\u30C7\u30EB\u8A2D\u5B9A\u3092\u4FDD\u5B58\
\u3057\u307E\u3057\u305F","success")}else showToast("Vision\u30E2\u30C7\u30EB\u8A2D\u5B9A\u306E\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}catch{showToast("Vision\u30E2\u30C7\u30EB\u8A2D\u5B9A\u306E\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}}r(U,"saveProjectVisionInline");async function W(L){var F,R;if(!t.viewingProjectUuid||!Array.
isArray(L)||!L.length)return;const O=i(((R=(F=window.CHAT_CONFIG)==null?void 0:F.urls)==null?void 0:
R.handleProjectFiles)||"/api/projects/0/files",t.viewingProjectUuid);try{const K=await apiFetch(O,{method:"\
POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({filepaths:L})}),P=await K.json().
catch(()=>({}));if(!K.ok){showToast(P.error==="project_file_limit_exceeded"?"\u5171\u6709\u30D5\u30A1\u30A4\u30EB\u306E\u4E0A\u9650\uFF0850\u4EF6\uFF09\u306B\u9054\u3057\u3066\u3044\u307E\u3059":
"\u30D5\u30A1\u30A4\u30EB\u306E\u8FFD\u52A0\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",!0);return}
const H=Array.isArray(P.added)?P.added.length:0;await j(),await y(),H>0?showToast(`\u5171\u6709\u30D5\u30A1\u30A4\u30EB\u3092 ${H}\
 \u4EF6\u8FFD\u52A0\u3057\u307E\u3057\u305F`,"success"):showToast("\u9078\u629E\u3057\u305F\u30D5\u30A1\u30A4\u30EB\u306F\u65E2\u306B\u8FFD\u52A0\u6E08\u307F\u3067\u3059",
"info")}catch{showToast("\u30D5\u30A1\u30A4\u30EB\u306E\u8FFD\u52A0\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}}r(W,"attachFilepathsToViewingProject");async function q(L){if(!t.viewingProjectUuid||!L||
!L.length)return;const O=window.CHAT_CONFIG&&window.CHAT_CONFIG.urls&&window.CHAT_CONFIG.urls.upload||
"/upload",F=[];for(const R of Array.from(L)){const K=new FormData;K.append("file",R);try{const P=await apiFetch(
O,{method:"POST",body:K}),H=await P.json().catch(()=>({})),V=H.filepath||H.path||H.url;P.ok&&V?F.push(
V):showToast(`\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u5931\u6557: ${R.name}`,"error",!0)}catch{showToast(
`\u30A2\u30C3\u30D7\u30ED\u30FC\u30C9\u5931\u6557: ${R.name}`,"error",!0)}}F.length&&await W(F)}r(q,
"uploadFilesForViewingProject");function I(){n("add-project-btn")&&(n("add-project-btn").onclick=()=>window.
openProjectModal(null)),n("project-use-vision-toggle")&&(n("project-use-vision-toggle").onchange=()=>{
const L=n("project-vision-model-wrap");L&&L.classList.toggle("hidden",!n("project-use-vision-toggle").
checked)}),n("save-project-btn")&&(n("save-project-btn").onclick=async()=>{var V,D,G,se,J,X,de,ue,ne;
const L=(((V=n("project-name-input"))==null?void 0:V.value)||"").trim(),O=(((D=n("project-desc-input"))==
null?void 0:D.value)||"").trim(),F=((G=n("project-inst-input"))==null?void 0:G.value)||"",R=!!((se=n(
"project-use-vision-toggle"))!=null&&se.checked),K=((J=n("project-vision-model-select"))==null?void 0:
J.value)||"";if(!L){showToast("\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8\u540D\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
"error",!0);return}const P=!!t.editingProjectUuid,H=P?i(((de=(X=window.CHAT_CONFIG)==null?void 0:X.urls)==
null?void 0:de.handleProjectItem)||"/api/projects/0",t.editingProjectUuid):((ne=(ue=window.CHAT_CONFIG)==
null?void 0:ue.urls)==null?void 0:ne.handleProjects)||"/api/projects";try{const pe=await apiFetch(H,
{method:P?"PUT":"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({name:L,description:O,
instruction:F,use_vision_for_images:R,vision_model:K})}),Q=await pe.json().catch(()=>({}));if(!pe.ok){
showToast(Q.error==="name_taken"?"\u540C\u3058\u540D\u524D\u306E\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8\u304C\u65E2\u306B\u3042\u308A\u307E\u3059":
"\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8\u306E\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F","\
error",!0);return}window.closeProjectModal(!0),await y(),P&&t.viewingProjectUuid===Q.uuid?await j():
!P&&Q.uuid&&await window.openProjectView(Q.uuid),showToast(P?"\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8\u3092\u66F4\u65B0\u3057\u307E\u3057\u305F":
"\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8\u3092\u4F5C\u6210\u3057\u307E\u3057\u305F","success")}catch{showToast(
"\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8\u306E\u4FDD\u5B58\u306B\u5931\u6557\u3057\u307E\u3057\u305F","\
error",!0)}}),n("save-move-thread-project-btn")&&(n("save-move-thread-project-btn").onclick=async()=>{
var O;if(!t.movingThreadId)return;const L=((O=n("move-thread-project-select"))==null?void 0:O.value)||
null;try{const F=await apiFetch(`/api/threads/${encodeURIComponent(t.movingThreadId)}/settings`,{method:"\
PUT",headers:{"Content-Type":"application/json"},body:JSON.stringify({project_id:L})});if(!F.ok){showToast(
"\u30C1\u30E3\u30C3\u30C8\u306E\u79FB\u52D5\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",!0);return}
const R=await F.json().catch(()=>({}));String(currentThreadId||"")===t.movingThreadId&&window.setActiveProjectContext(
R.project_id||null,R.project_name||""),window.closeMoveThreadProjectModal(),await y(),typeof loadThreads==
"function"&&loadThreads(),t.viewingProjectUuid&&await $(t.viewingProjectUuid,!1),showToast("\u30C1\u30E3\u30C3\u30C8\u306E\u6240\u5C5E\u30D7\
\u30ED\u30B8\u30A7\u30AF\u30C8\u3092\u66F4\u65B0\u3057\u307E\u3057\u305F","success")}catch{showToast(
"\u30C1\u30E3\u30C3\u30C8\u306E\u79FB\u52D5\u306B\u5931\u6557\u3057\u307E\u3057\u305F","error",!0)}}),
n("project-chat-banner-open")&&(n("project-chat-banner-open").onclick=()=>{t.activeProjectUuid&&window.
openProjectView(t.activeProjectUuid)}),n("project-view")&&n("project-view").addEventListener("click",
L=>{L.target===n("project-view")&&window.closeProjectView()}),n("project-view-back-btn")&&(n("projec\
t-view-back-btn").onclick=()=>{window.closeProjectView()}),n("project-view-new-chat-btn")&&(n("proje\
ct-view-new-chat-btn").onclick=()=>{const L=t.viewingProjectUuid,O=t.viewingProjectDetail&&t.viewingProjectDetail.
name||t.activeProjectName;window.hideProjectViewForChat(),typeof startNewChat=="function"&&startNewChat(
{preserveProject:!0,projectId:L,projectName:O}),window.setActiveProjectContext(L,O);const F=n("promp\
t-input");F&&F.focus()}),n("project-view-edit-btn")&&(n("project-view-edit-btn").onclick=()=>{t.viewingProjectUuid&&
window.openProjectModal(t.viewingProjectUuid)}),n("project-view-edit-inst-btn")&&(n("project-view-ed\
it-inst-btn").onclick=()=>{t.viewingProjectUuid&&window.openProjectModal(t.viewingProjectUuid)}),n("\
project-view-delete-btn")&&(n("project-view-delete-btn").onclick=async()=>{var O,F;const L=t.viewingProjectDetail;
if(L&&confirm(`\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8\u300C${L.name}\u300D\u3092\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F
\u6240\u5C5E\u3057\u3066\u3044\u305F\u30C1\u30E3\u30C3\u30C8\u306F\u524A\u9664\u3055\u308C\u305A\u3001\u901A\u5E38\u306E\u5C65\u6B74\uFF08\u672A\u6240\u5C5E\uFF09\u3078\u623B\u308A\u307E\u3059\u3002`))
try{const R=i(((F=(O=window.CHAT_CONFIG)==null?void 0:O.urls)==null?void 0:F.handleProjectItem)||"/a\
pi/projects/0",L.uuid);if(!(await apiFetch(R,{method:"DELETE"})).ok){showToast("\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8\u306E\u524A\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0);return}window.closeProjectView(),await y(),typeof loadThreads=="function"&&loadThreads(),
showToast("\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8\u3092\u524A\u9664\u3057\u307E\u3057\u305F\uFF08\u6240\u5C5E\u30C1\u30E3\u30C3\u30C8\u306F\u672A\u6240\u5C5E\u3078\u79FB\u52D5\u3057\u307E\u3057\u305F\uFF09",
"success")}catch{showToast("\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8\u306E\u524A\u9664\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0)}}),n("project-view-vision-toggle")&&(n("project-view-vision-toggle").onchange=()=>{const L=n(
"project-view-vision-model-wrap");L&&L.classList.toggle("hidden",!n("project-view-vision-toggle").checked),
U()}),n("project-view-vision-model-select")&&(n("project-view-vision-model-select").onchange=()=>U()),
n("project-view-upload-file-btn")&&n("project-view-file-input")&&(n("project-view-upload-file-btn").
onclick=()=>{const L=n("project-view-file-input");L&&(L.value="",L.click())},n("project-view-file-in\
put").onchange=L=>{const O=L.target&&L.target.files;O&&O.length&&q(O)}),n("project-view-lib-file-btn")&&
(n("project-view-lib-file-btn").onclick=()=>{t.viewingProjectUuid&&(window.__libProjectAttachCallback=
async L=>{window.__libProjectAttachCallback=null,typeof window.closeLibModal=="function"&&window.closeLibModal(
!0),await W(L)},typeof openLibModal=="function"&&openLibModal(!0))}),n("project-view-thread-search")&&
(n("project-view-thread-search").oninput=L=>{t.projectThreadsQuery=(L.target&&L.target.value||"").trim(),
t.searchTimer&&clearTimeout(t.searchTimer),t.searchTimer=setTimeout(()=>{t.viewingProjectUuid&&$(t.viewingProjectUuid,
!1)},250)}),n("project-view-thread-more-btn")&&(n("project-view-thread-more-btn").onclick=()=>{t.viewingProjectUuid&&
t.projectThreadsHasNext&&$(t.viewingProjectUuid,!0)})}r(I,"bindProjectsUi"),window.loadProjects=y,window.
getViewingProjectId=()=>t.viewingProjectUuid||null,window.getViewingProjectDetail=()=>t.viewingProjectDetail||
null,window.getActiveProjectName=()=>t.activeProjectName||"",window.loadProjectThreads=$,window.refreshViewingProjectIfOpen=
()=>{t.viewingProjectUuid&&(j(),$(t.viewingProjectUuid,!1))},document.addEventListener("DOMContentLo\
aded",()=>{try{I(),y().then(()=>{const L=window.CHAT_CONFIG&&window.CHAT_CONFIG.initialProjectId;L&&
window.openProjectView(L,{skipHistory:!0})})}catch(L){console.error("projects init failed",L)}},{once:!0})}),
"initProjectsModule")(),r((function(){const t={addChatItems:[],addChatSelectedIds:new Set,addChatSelectedTitles:new Map,
addChatPage:1,addChatHasNext:!1,addChatQuery:"",addChatSearchTimer:null,addChatLoading:!1,addChatSubmitting:!1,
addChatReqSeq:0};function n(c){if(!c)return{key:"unknown",label:"\u65E5\u4ED8\u4E0D\u660E",timeText:""};
const d=new Date(c);if(Number.isNaN(d.getTime()))return{key:"unknown",label:"\u65E5\u4ED8\u4E0D\u660E",
timeText:""};const m=d.getFullYear(),g=d.getMonth()+1,b=d.getDate(),y=r(U=>String(U).padStart(2,"0"),
"pad"),w=`${m}-${y(g)}-${y(b)}`,x=`${y(d.getHours())}:${y(d.getMinutes())}`,k=new Date,S=new Date(k.
getFullYear(),k.getMonth(),k.getDate()),C=Math.round((S.getTime()-new Date(m,d.getMonth(),b).getTime())/
864e5),$=["\u65E5","\u6708","\u706B","\u6C34","\u6728","\u91D1","\u571F"][d.getDay()]||"";let j=`${m}\
\u5E74${g}\u6708${b}\u65E5 (${$})`;return C===0?j=`\u4ECA\u65E5 (${m}/${y(g)}/${y(b)})`:C===1&&(j=`\u6628\
\u65E5 (${m}/${y(g)}/${y(b)})`),{key:w,label:j,timeText:x}}r(n,"formatAddChatDateGroup");function i(){
const c=get("confirm-add-project-chat-btn"),d=get("add-project-chat-status"),m=get("clear-add-projec\
t-chat-selection-btn"),g=t.addChatSelectedIds.size;if(c&&(c.disabled=g===0||t.addChatSubmitting,c.textContent=
t.addChatSubmitting?"\u8FFD\u52A0\u4E2D...":g>0?`${g}\u4EF6\u3092\u8FFD\u52A0`:"\u8FFD\u52A0"),m&&m.
classList.toggle("hidden",g===0||t.addChatSubmitting),d)if(g===1){const b=Array.from(t.addChatSelectedIds)[0],
y=t.addChatSelectedTitles.get(b)||"New Chat";d.textContent=`\u9078\u629E\u4E2D: 1\u4EF6\uFF08${y}\uFF09`}else
g>1?d.textContent=`\u9078\u629E\u4E2D: ${g}\u4EF6`:d.textContent=t.addChatLoading&&!t.addChatItems.length?
"\u30C1\u30E3\u30C3\u30C8\u3092\u8AAD\u307F\u8FBC\u307F\u4E2D...":"\u8FFD\u52A0\u3059\u308B\u30C1\u30E3\u30C3\u30C8\u3092\u9078\u629E\u3057\u3066\u304F\u3060\u3055\u3044\uFF08\u8907\u6570\u9078\u629E\u53EF\uFF09"}
r(i,"updateAddProjectChatSelectionUi");function a(){const c=get("add-project-chat-list"),d=get("add-\
project-chat-more-btn");if(!c)return;if(t.addChatLoading&&!t.addChatItems.length){const b=["66%","52\
%","74%","58%"];let y='<div class="space-y-1.5" aria-busy="true">';b.forEach(w=>{y+=`<div class="pro\
ject-thread-skeleton-row"><div class="project-thread-skeleton-left"><div class="project-thread-skele\
ton-dot project-thread-skeleton-shimmer"></div><div class="project-thread-skeleton-title project-thr\
ead-skeleton-shimmer" style="width:${w}"></div></div><div class="project-thread-skeleton-dot project\
-thread-skeleton-shimmer"></div></div>`}),y+="</div>",c.innerHTML=y,d&&d.classList.add("hidden"),i();
return}if(!t.addChatItems.length){const b=t.addChatQuery?"\u691C\u7D22\u6761\u4EF6\u306B\u4E00\u81F4\u3059\u308B\u30C1\u30E3\u30C3\u30C8\u304C\u3042\u308A\u307E\u305B\u3093\u3002":
"\u8FFD\u52A0\u3067\u304D\u308B\u65E2\u5B58\u306E\u30C1\u30E3\u30C3\u30C8\u304C\u3042\u308A\u307E\u305B\u3093\u3002";
c.innerHTML=`<div class="text-xs text-gray-500 py-6 text-center">${escapeHtml(b)}</div>`,d&&d.classList.
add("hidden"),i();return}const m=new Map;t.addChatItems.forEach(b=>{const y=n(b.updated_at);m.has(y.
key)||m.set(y.key,{label:y.label,items:[]}),m.get(y.key).items.push({item:b,timeText:y.timeText})});
let g="";m.forEach(b=>{g+=`<div class="space-y-1.5"><div class="flex items-center justify-between te\
xt-[11px] font-semibold text-gray-400 px-1 pt-1 border-b border-gray-700/70 pb-1"><span class="inlin\
e-flex items-center gap-1.5"><i class="fas fa-calendar-day text-[10px] text-blue-400/80"></i><span>${escapeHtml(
b.label)}</span></span><span class="text-[10px] text-gray-500 font-normal">${b.items.length}\u4EF6</span>\
</div><div class="space-y-1">`,b.items.forEach(({item:y,timeText:w})=>{const x=String(y.id),k=t.addChatSelectedIds.
has(x),S=y.is_bookmarked?'<i class="fas fa-star text-yellow-400 text-[10px] shrink-0"></i>':"",C=y.is_temporary?
'<span class="text-[9px] text-amber-300 border border-amber-500/50 rounded px-1 shrink-0">\u4E00\u6642</span>':
"",$=y.project_name?`<span class="text-[10px] text-amber-300/90 bg-amber-900/30 border border-amber-\
700/40 rounded px-1.5 py-0.5 truncate max-w-[10rem]" title="\u73FE\u5728\u306E\u6240\u5C5E: ${escapeHtml(
y.project_name)}">${escapeHtml(y.project_name)}</span>`:"",j=w?`<span class="text-[10px] text-gray-5\
00 shrink-0 tabular-nums">${escapeHtml(w)}</span>`:"";g+=`<label class="flex items-center gap-2.5 p-\
2 rounded-lg border cursor-pointer transition text-xs ${k?"border-blue-500/80 bg-blue-900/25 text-wh\
ite":"border-gray-700/70 bg-gray-900/60 hover:bg-gray-800/80 text-gray-200"}"><input type="checkbox"\
 name="add-project-chat-check" value="${escapeHtml(x)}" class="accent-blue-500 w-3.5 h-3.5 shrink-0"\
 ${k?"checked":""}><div class="flex items-center gap-1.5 min-w-0 flex-1">${S}<span class="truncate">${escapeHtml(
y.title||"New Chat")}</span>${C}</div><div class="flex items-center gap-1.5 shrink-0">${$}${j}</div>\
</label>`}),g+="</div></div>"}),c.innerHTML=g,d&&(d.classList.toggle("hidden",!t.addChatHasNext),d.disabled=
t.addChatLoading),i()}r(a,"renderAddProjectChatCandidates");async function o(c=!1){const d=typeof window.
getViewingProjectId=="function"?window.getViewingProjectId():null;if(!d)return;c||(t.addChatPage=1,t.
addChatHasNext=!1,t.addChatItems=[]);const m=++t.addChatReqSeq;t.addChatLoading=!0,a();const g=window.
CHAT_CONFIG&&window.CHAT_CONFIG.urls&&window.CHAT_CONFIG.urls.handleThreads||"/api/threads",b=new URLSearchParams(
{page:String(t.addChatPage),q:t.addChatQuery||"",exclude_project_id:d,sort:"updated_desc"});try{const y=await apiFetch(
`${g}?${b.toString()}`);if(m!==t.addChatReqSeq)return;if(!y.ok){t.addChatLoading=!1,a();return}const w=await y.
json();if(m!==t.addChatReqSeq)return;const x=Array.isArray(w.threads)?w.threads:[];if(c){const k=new Set(
t.addChatItems.map(S=>String(S.id)));x.forEach(S=>{const C=String(S.id);k.has(C)||(k.add(C),t.addChatItems.
push(S))})}else t.addChatItems=x;t.addChatHasNext=!!w.has_next,t.addChatHasNext&&(t.addChatPage=Number(
w.next_page||t.addChatPage+1))}catch(y){console.error("Failed to load chat candidates for project:",
y)}finally{m===t.addChatReqSeq&&(t.addChatLoading=!1,a())}}r(o,"loadAddProjectChatCandidates"),window.
openAddProjectChatModal=()=>{if(!(typeof window.getViewingProjectId=="function"?window.getViewingProjectId():
null))return;t.addChatSelectedIds.clear(),t.addChatSelectedTitles.clear(),t.addChatSubmitting=!1,t.addChatQuery=
"",t.addChatItems=[],t.addChatPage=1,t.addChatHasNext=!1;const d=get("add-project-chat-search");d&&(d.
value="");const m=get("add-project-chat-subtitle"),g=typeof window.getViewingProjectDetail=="functio\
n"?window.getViewingProjectDetail():null,b=typeof window.getActiveProjectName=="function"?window.getActiveProjectName():
"",y=g&&g.name||b||"";m&&(m.textContent=y?`\u300C${y}\u300D\u3078\u8FFD\u52A0\u3059\u308B\u30C1\u30E3\u30C3\u30C8\u3092\u9078\u629E\uFF08\u8907\u6570\u9078\u629E\u53EF\uFF09`:
"\u8FFD\u52A0\u3059\u308B\u30C1\u30E3\u30C3\u30C8\u3092\u691C\u7D22\u3057\u3066\u9078\u629E\uFF08\u8907\u6570\u9078\u629E\u53EF\uFF09"),
showModal("add-project-chat-modal"),o(!1),d&&setTimeout(()=>d.focus(),50)},window.closeAddProjectChatModal=
()=>{hideModal("add-project-chat-modal"),t.addChatSearchTimer&&(clearTimeout(t.addChatSearchTimer),t.
addChatSearchTimer=null),t.addChatSelectedIds.clear(),t.addChatSelectedTitles.clear(),t.addChatSubmitting=
!1};function l(){const c=get("project-view-add-chat-btn");c&&(c.onclick=()=>window.openAddProjectChatModal());
const d=get("clear-add-project-chat-selection-btn");d&&(d.onclick=()=>{t.addChatSelectedIds.clear(),
t.addChatSelectedTitles.clear(),a()});const m=get("add-project-chat-list");m&&(m.onchange=w=>{const x=w.
target;if(x&&x.name==="add-project-chat-check"){const k=String(x.value||"");if(!k)return;if(x.checked){
t.addChatSelectedIds.add(k);const S=t.addChatItems.find(C=>String(C.id)===k);t.addChatSelectedTitles.
set(k,S&&S.title||"New Chat")}else t.addChatSelectedIds.delete(k),t.addChatSelectedTitles.delete(k);
a()}});const g=get("add-project-chat-search");g&&(g.oninput=w=>{t.addChatQuery=(w.target&&w.target.value||
"").trim(),t.addChatSearchTimer&&clearTimeout(t.addChatSearchTimer),t.addChatSearchTimer=setTimeout(
()=>o(!1),250)});const b=get("add-project-chat-more-btn");b&&(b.onclick=()=>{t.addChatHasNext&&!t.addChatLoading&&
o(!0)});const y=get("confirm-add-project-chat-btn");y&&(y.onclick=async()=>{const w=Array.from(t.addChatSelectedIds),
x=typeof window.getViewingProjectId=="function"?window.getViewingProjectId():null;if(!w.length||!x||
t.addChatSubmitting)return;t.addChatSubmitting=!0,i();let k=0,S=0,C="";try{for(const $ of w)try{const j=await apiFetch(
`/api/threads/${encodeURIComponent($)}/settings`,{method:"PUT",headers:{"Content-Type":"application/\
json"},body:JSON.stringify({project_id:x})});if(!j.ok){S++;continue}k++;const U=await j.json().catch(
()=>({}));if(U.project_name&&(C=U.project_name),String(currentThreadId||"")===String($)){const W=typeof window.
getActiveProjectName=="function"?window.getActiveProjectName():"";window.setActiveProjectContext(U.project_id||
x,U.project_name||W||"")}}catch{S++}if(k>0)if(window.closeAddProjectChatModal(),typeof window.loadProjects==
"function"&&await window.loadProjects(),typeof loadThreads=="function"&&loadThreads(),typeof window.
loadProjectThreads=="function"&&await window.loadProjectThreads(x,!1),S>0)showToast(`${k}\u4EF6\u306E\u30C1\u30E3\u30C3\u30C8\u3092\u8FFD\u52A0\u3057\u307E\
\u3057\u305F\uFF08${S}\u4EF6\u5931\u6557\uFF09`,"warning",!0);else{const $=k===1?"\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8\u306B\u30C1\u30E3\u30C3\u30C8\u3092\u8FFD\u52A0\u3057\u307E\u3057\u305F":
`${k}\u4EF6\u306E\u30C1\u30E3\u30C3\u30C8\u3092\u30D7\u30ED\u30B8\u30A7\u30AF\u30C8${C?`\u300C${C}\u300D`:
""}\u306B\u8FFD\u52A0\u3057\u307E\u3057\u305F`;showToast($,"success")}else showToast("\u30C1\u30E3\u30C3\u30C8\u306E\u8FFD\u52A0\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0),t.addChatSubmitting=!1,i()}catch{showToast("\u30C1\u30E3\u30C3\u30C8\u306E\u8FFD\u52A0\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0),t.addChatSubmitting=!1,i()}})}r(l,"bindAddProjectChatUi"),document.addEventListener("DOM\
ContentLoaded",()=>{try{l()}catch(c){console.error("projects add chat init failed",c)}},{once:!0})}),
"initProjectsAddChatModule")();let viewerImages=[],viewerIndex=0,s=null,p=null,z=1,vX=0,vY=0,suppressViewerCloseClick=!1,
viewerClosing=!1,viewerAnimToken=0,viewerHiddenSourceEl=null;function isViewerReducedMotion(){return!!(window.
matchMedia&&window.matchMedia("(prefers-reduced-motion: reduce)").matches)}r(isViewerReducedMotion,"\
isViewerReducedMotion");function setViewerHiddenSource(e){if(viewerHiddenSourceEl&&viewerHiddenSourceEl!==
e){try{viewerHiddenSourceEl.style.visibility=""}catch{}viewerHiddenSourceEl=null}if(e&&e.isConnected)
try{e.style.visibility="hidden",viewerHiddenSourceEl=e}catch{}}r(setViewerHiddenSource,"setViewerHid\
denSource");function getViewerSourceRect(e){if(!e||!e.isConnected)return null;const t=e.getBoundingClientRect();
return!t||t.width<4||t.height<4||t.bottom<=0||t.top>=window.innerHeight||t.right<=0||t.left>=window.
innerWidth?null:t}r(getViewerSourceRect,"getViewerSourceRect");function getViewerTargetRect(e,t){const n=document.
querySelector(".viewer-content"),i=n?n.getBoundingClientRect():{left:0,top:0,width:window.innerWidth,
height:window.innerHeight};let a=e?e.offsetWidth:0,o=e?e.offsetHeight:0;if(!(a>0&&o>0)){const l=e&&e.
naturalWidth||t&&t.naturalWidth||0,c=e&&e.naturalHeight||t&&t.naturalHeight||0;if(l>0&&c>0){const d=Math.
min(i.width||window.innerWidth,window.innerWidth*.96),m=Math.min(i.height||window.innerHeight,window.
innerHeight*.85),g=Math.min(d/l,m/c,1);a=l*g,o=c*g}}return a>0&&o>0?{left:i.left+i.width/2-a/2,top:i.
top+i.height/2-o/2,width:a,height:o}:null}r(getViewerTargetRect,"getViewerTargetRect");function isViewerSourceCover(e){
if(!e||!window.getComputedStyle)return!1;try{return window.getComputedStyle(e).objectFit==="cover"}catch{
return!1}}r(isViewerSourceCover,"isViewerSourceCover");function getViewerSourceCorners(e,t){const n={
tl:0,tr:0,br:0,bl:0};if(!e||!t||!window.getComputedStyle)return n;const i=r(l=>{try{const c=window.getComputedStyle(
l);return{tl:parseFloat(c.borderTopLeftRadius)||0,tr:parseFloat(c.borderTopRightRadius)||0,br:parseFloat(
c.borderBottomRightRadius)||0,bl:parseFloat(c.borderBottomLeftRadius)||0,overflow:c.overflow||""}}catch{
return{tl:0,tr:0,br:0,bl:0,overflow:""}}},"readRadii"),a=i(e);n.tl=a.tl,n.tr=a.tr,n.br=a.br,n.bl=a.bl;
let o=e.parentElement;for(let l=0;o&&l<3;l+=1,o=o.parentElement){const c=o.getBoundingClientRect?o.getBoundingClientRect():
null;if(!c||c.width<=0||c.height<=0)continue;const d=i(o);if(!/(hidden|clip)/.test(d.overflow))continue;
const m=2.5,g=Math.abs(t.top-c.top)<=m,b=Math.abs(t.right-c.right)<=m,y=Math.abs(t.bottom-c.bottom)<=
m,w=Math.abs(t.left-c.left)<=m;g&&w&&(n.tl=Math.max(n.tl,d.tl)),g&&b&&(n.tr=Math.max(n.tr,d.tr)),y&&
b&&(n.br=Math.max(n.br,d.br)),y&&w&&(n.bl=Math.max(n.bl,d.bl))}return n}r(getViewerSourceCorners,"ge\
tViewerSourceCorners");function computeViewerFlipForMode(e,t,n,i=null){if(!e||!t||t.width<=0||t.height<=
0)return null;const a=e.left+e.width/2,o=e.top+e.height/2,l=t.left+t.width/2,c=t.top+t.height/2,d=e.
width/t.width,m=e.height/t.height,g=n?Math.max(d,m):Math.min(d,m),b=Math.max(.05,Math.min(2,g)),y=n&&
b>0?Math.max(0,(t.width-e.width/b)/2):0,w=n&&b>0?Math.max(0,(t.height-e.height/b)/2):0,x=i||{tl:0,tr:0,
br:0,bl:0},k=x.tl>.5||x.tr>.5||x.br>.5||x.bl>.5;let S="inset(0px 0px 0px 0px round 12px 12px 12px 12\
px)";if(y>.5||w>.5||k){const C=(x.tl/b).toFixed(2),$=(x.tr/b).toFixed(2),j=(x.br/b).toFixed(2),U=(x.
bl/b).toFixed(2);S=`inset(${w.toFixed(2)}px ${y.toFixed(2)}px ${w.toFixed(2)}px ${y.toFixed(2)}px ro\
und ${C}px ${$}px ${j}px ${U}px)`}return{dx:a-l,dy:o-c,scale:b,clipPath:S}}r(computeViewerFlipForMode,
"computeViewerFlipForMode");function computeViewerFlipTransform(e,t){return computeViewerFlipForMode(
e,t,!1)}r(computeViewerFlipTransform,"computeViewerFlipTransform");function applyViewerTransform(){const e=get(
"image-viewer-img");e&&(e.style.transform=`translate(${vX}px, ${vY}px) scale(${z})`)}r(applyViewerTransform,
"applyViewerTransform");function resetViewerTransform(){p=null,z=1,vX=vY=0}r(resetViewerTransform,"r\
esetViewerTransform");function resetViewerDragVisuals(e){e&&(e.classList.remove("viewer-dragging"),e.
style.removeProperty("--viewer-drag-bg-alpha"),e.style.removeProperty("--viewer-drag-chrome-opacity"),
e.style.background="",e.style.transition="")}r(resetViewerDragVisuals,"resetViewerDragVisuals");function computeViewerSwipeDismissMetrics(e,t){
const n=Math.max(t||window.innerHeight||600,1),i=Math.min(Math.abs(e)/(n*.45),1);return{progress:i,scale:1-
i*.16,backdropAlpha:.96*(1-i*.72),chromeOpacity:Math.max(0,1-i*2.5)}}r(computeViewerSwipeDismissMetrics,
"computeViewerSwipeDismissMetrics");function shouldViewerSwipeDismiss(e,t,n){const i=Math.max(n||window.
innerHeight||600,1),a=Math.max(72,Math.min(i*.16,140));return Math.abs(e)>=a?!0:Math.abs(t)>=.55&&Math.
abs(e)>=24&&Math.sign(t)===Math.sign(e)}r(shouldViewerSwipeDismiss,"shouldViewerSwipeDismiss");function openImageViewer(e,t="\
.chat-image",n=null){const a=Array.from(document.querySelectorAll(t)).map(l=>({url:l.dataset.viewerSrc||
l.currentSrc||l.src,filename:l.dataset.viewerFilename||l.title||(l.dataset.viewerSrc||l.currentSrc||
l.src).split("/").pop(),element:l}));let o=n?a.findIndex(l=>l.element===n):-1;if(o===-1&&(o=a.findIndex(
l=>l.url===e)),o===-1)return openViewerWithItems([{url:e,filename:e.split("/").pop(),element:n||null}],
0);openViewerWithItems(a,o)}r(openImageViewer,"openImageViewer");function openViewerWithItems(e,t){const n=get(
"image-viewer");if(!n)return;viewerAnimToken+=1,viewerClosing=!1,n.classList.remove("closing","viewe\
r-shared-open"),resetViewerDragVisuals(n),setViewerHiddenSource(null),viewerImages=e,viewerIndex=t>=
0&&t<e.length?t:0,resetViewerTransform(),clearViewerAdjacent();const i=viewerImages[viewerIndex],a=i&&
i.element?i.element:null,o=isViewerReducedMotion()?null:getViewerSourceRect(a);o&&n.classList.add("v\
iewer-shared-open"),n.classList.add("visible"),o?updateViewerState({fade:!1,sourceEl:a,sourceRect:o}):
updateViewerState(),document.addEventListener("keydown",handleViewerKeydown)}r(openViewerWithItems,"\
openViewerWithItems");function finalizeCloseViewer(e){if(e!==viewerAnimToken)return;const t=get("ima\
ge-viewer"),n=get("image-viewer-img"),i=!!(t&&t.classList.contains("closing"));viewerClosing=!1,t&&(i&&
(t.style.transition="none"),t.classList.remove("visible","closing","viewer-shared-open","viewer-drag\
ging"),t.style.removeProperty("--viewer-drag-bg-alpha"),t.style.removeProperty("--viewer-drag-chrome\
-opacity"),t.style.background="",i&&(t.offsetWidth,t.style.transition="")),document.removeEventListener(
"keydown",handleViewerKeydown),clearViewerAdjacent(),setViewerHiddenSource(null),n&&(n.onload=n.onerror=
null,n.style.transition=n.style.transform=n.style.opacity=n.style.clipPath=""),viewerImages=[],viewerIndex=
0,s=null,resetViewerTransform()}r(finalizeCloseViewer,"finalizeCloseViewer");function closeImageViewer(e){
const t=get("image-viewer");if(!t||!t.classList.contains("visible"))return;const n=!!(e&&e.immediate)||
isViewerReducedMotion();if(viewerClosing&&!n)return;const i=viewerImages[viewerIndex],a=i&&i.element?
i.element:null,o=n?null:getViewerSourceRect(a),l=get("image-viewer-img"),c=o&&l?getViewerTargetRect(
l,a):null,d=o&&c?computeViewerFlipForMode(o,c,isViewerSourceCover(a),getViewerSourceCorners(a,o)):null,
m=!!(e&&e.fromSwipeDismiss),g=++viewerAnimToken;if(!n&&(d||m)&&l){if(viewerClosing=!0,setViewerHiddenSource(
a),clearViewerAdjacent(),document.removeEventListener("keydown",handleViewerKeydown),t.classList.remove(
"viewer-shared-open"),t.classList.contains("viewer-dragging")){const x=typeof(e&&e.backdropAlpha)=="\
number"?e.backdropAlpha:.96;t.style.transition="none",t.style.background=`rgba(2,6,16,${x.toFixed(3)}\
)`,t.classList.remove("viewer-dragging"),t.style.removeProperty("--viewer-drag-bg-alpha"),t.style.removeProperty(
"--viewer-drag-chrome-opacity"),t.offsetWidth,t.style.transition=""}if(t.classList.add("closing"),t.
style.background="",d)l.style.clipPath="inset(0px 0px 0px 0px round 12px 12px 12px 12px)",l.offsetWidth,
l.style.transition="transform 0.26s var(--ease-out), opacity 0.24s var(--ease-out), clip-path 0.26s \
var(--ease-out)",l.style.transform=`translate(${d.dx}px, ${d.dy}px) scale(${d.scale})`,l.style.clipPath=
d.clipPath,l.style.opacity="1";else{const x=document.querySelector(".viewer-content"),k=x?x.clientHeight:
window.innerHeight,S=(e&&e.swipeDir)>=0?1:-1,C=typeof(e&&e.dragX)=="number"?e.dragX:0;l.offsetWidth,
l.style.transition="transform 0.22s var(--ease-out), opacity 0.22s var(--ease-out)",l.style.transform=
`translate(${C.toFixed(1)}px, ${(S*k*.75).toFixed(1)}px) scale(0.8)`,l.style.opacity="0"}let b=!1;const y=r(
()=>{b||(b=!0,finalizeCloseViewer(g))},"done"),w=r(x=>{(!x||x.target===l&&x.propertyName==="transfor\
m")&&(l.removeEventListener("transitionend",w),y())},"onEnd");l.addEventListener("transitionend",w),
setTimeout(y,d?290:250);return}finalizeCloseViewer(g)}r(closeImageViewer,"closeImageViewer");function clearViewerAdjacent(){
const e=document.querySelector(".viewer-adjacent");e&&e.remove()}r(clearViewerAdjacent,"clearViewerA\
djacent");function renderViewerChrome(){if(!viewerImages.length)return;const e=get("image-viewer-met\
a"),t=document.querySelector(".viewer-nav.prev"),n=document.querySelector(".viewer-nav.next"),i=viewerImages[viewerIndex],
a=get("viewer-edit-image");a&&(a.style.display=getViewerAttachmentRow(i)?"flex":"none");const o=get(
"viewer-denoise-image");if(o){const l=!!(i&&isDenoisableStaticImageUrl(i.url,i.filename));o.style.display=
l?"flex":"none"}if(e.innerText=`${viewerIndex+1} / ${viewerImages.length} \u2022 ${i.filename}`,viewerIndex<
viewerImages.length-1){const l=new Image;l.src=viewerImages[viewerIndex+1].url}t.style.display=viewerImages.
length>1?"flex":"none",n.style.display=viewerImages.length>1?"flex":"none",t.style.opacity=viewerIndex>
0?"1":"0.3",n.style.opacity=viewerIndex<viewerImages.length-1?"1":"0.3",t.style.pointerEvents=viewerIndex>
0?"auto":"none",n.style.pointerEvents=viewerIndex<viewerImages.length-1?"auto":"none"}r(renderViewerChrome,
"renderViewerChrome");function getViewerAttachmentRow(e){const t=e&&e.element&&e.element.uploadRow;return t&&
t.isConnected&&t.querySelector(".upload-marker")?t:null}r(getViewerAttachmentRow,"getViewerAttachmen\
tRow");function editCurrentAttachmentImage(){const e=getViewerAttachmentRow(viewerImages[viewerIndex]);
e&&(closeImageViewer({immediate:!0}),openMarkerModalForRow(e))}r(editCurrentAttachmentImage,"editCur\
rentAttachmentImage");async function openAnimeDenoiseForRow(e){if(!e||!e.isConnected)return;const t=e.
dataset.uploadId,n=t&&typeof browserFastLocalFiles!="undefined"?browserFastLocalFiles.get(t):null,i=e.
getAttribute("data-filename"),o=e.getAttribute("data-local-url")||(i?buildFileUrl(i):""),l=(typeof getRowAttachmentName==
"function"?getRowAttachmentName(e):"")||e.dataset.displayName||"image.png";try{await(await ensureAnimeDenoiseLoaded()).
openForAttachmentRow({row:e,blob:n&&n.file?n.file:null,url:o,filename:l,onApplyAttachment:r(async(d,m)=>{
const g=new File([d],m,{type:"image/png"}),b={row:e,uploadId:t,status:e.querySelector(".upload-statu\
s"),bar:e.querySelector(".upload-progress > div")};if(b.status&&(b.status.textContent="\u30CE\u30A4\u30BA\u9664\u53BB\u53CD\u6620\u4E2D..."),
updateUploadRowFile(b,g),browserFastModeEnabled&&t&&typeof browserFastLocalFiles!="undefined"){browserFastLocalFiles.
set(t,{file:g,name:m}),b.status&&(b.status.textContent="\u30CE\u30A4\u30BA\u9664\u53BB\u6E08\u307F"),
updateFilePreview(),showToast("\u6DFB\u4ED8\u753B\u50CF\u3092\u30CE\u30A4\u30BA\u9664\u53BB\u5F8C\u306E\u753B\u50CF\u306B\u66F4\u65B0\u3057\u307E\u3057\u305F",
"success");return}const y=e.getAttribute("data-filename"),w=getRowAttachmentSource(e);y&&!e.dataset.
originalFilename&&(e.dataset.originalFilename=y,e.dataset.originalSource=w,setAttachmentSourceForPath(
y,w)),await uploadFileWithProgress(g,b)?(y&&(currentImageUrls=currentImageUrls.filter(k=>k!==y)),setRowAttachmentSource(
e,"upload"),setRowMarkerState(e,!0),showToast("\u6DFB\u4ED8\u753B\u50CF\u3092\u30CE\u30A4\u30BA\u9664\u53BB\u5F8C\u306E\u753B\u50CF\u306B\u66F4\u65B0\u3057\u307E\u3057\u305F",
"success")):showToast("\u30CE\u30A4\u30BA\u9664\u53BB\u5F8C\u306E\u753B\u50CF\u306E\u53CD\u6620\u306B\u5931\u6557\u3057\u307E\u3057\u305F",
"error",!0),updateFilePreview()},"onApplyAttachment")})}catch(c){showToast(c&&c.message||"\u30CE\u30A4\u30BA\u9664\u53BB\u3092\u8D77\u52D5\u3067\u304D\
\u307E\u305B\u3093\u3067\u3057\u305F","error",!0)}}r(openAnimeDenoiseForRow,"openAnimeDenoiseForRow");
function denoiseCurrentViewerImage(){if(!viewerImages.length)return;const e=viewerImages[viewerIndex];
if(!e||!isDenoisableStaticImageUrl(e.url,e.filename))return;const t=e.element&&e.element.uploadRow&&
e.element.uploadRow.isConnected?e.element.uploadRow:null;if(closeImageViewer({immediate:!0}),t){openAnimeDenoiseForRow(
t);return}const n=e.element&&e.element.tagName==="IMG"?e.element:null;openAnimeDenoiseForMessageImage(
n,e.url,e.filename)}r(denoiseCurrentViewerImage,"denoiseCurrentViewerImage");function updateViewerState(e){
if(!viewerImages.length)return;const t=get("image-viewer-img");if(!t)return;const n=viewerImages[viewerIndex],
i=!e||e.fade!==!1,a=e&&e.sourceRect?e.sourceRect:null,o=e&&e.sourceEl||n&&n.element||null,l=viewerAnimToken;
if(resetViewerTransform(),renderViewerChrome(),a){const d=!!(o&&o.tagName==="IMG"&&o.complete&&o.naturalWidth>
0),m=d?o.currentSrc||o.src:"",g=!!(m&&m!==n.url);t.onload=t.onerror=null,t.src=g?m:n.url;const b=r(()=>{
if(l!==viewerAnimToken||viewerClosing)return;const y=getViewerTargetRect(t,o),w=computeViewerFlipForMode(
a,y,isViewerSourceCover(o),getViewerSourceCorners(o,a));if(!w){t.style.transition="transform 0.28s v\
ar(--ease-out), opacity 0.28s var(--ease-out)",t.style.opacity="1",t.style.transform="scale(1)",t.style.
clipPath="";return}setViewerHiddenSource(o),t.style.transition="none",t.style.opacity="1",t.style.transform=
`translate(${w.dx}px, ${w.dy}px) scale(${w.scale})`,t.style.clipPath=w.clipPath,t.offsetWidth,requestAnimationFrame(
()=>{l!==viewerAnimToken||viewerClosing||(t.style.transition="transform 0.3s var(--ease-out), opacit\
y 0.24s var(--ease-out), clip-path 0.3s var(--ease-out)",t.style.transform="translate(0px, 0px) scal\
e(1)",t.style.clipPath="inset(0px 0px 0px 0px round 12px 12px 12px 12px)",setTimeout(()=>{if(l!==viewerAnimToken||
viewerClosing)return;const x=get("image-viewer");x&&x.classList.remove("viewer-shared-open"),t.style.
transition="",t.style.clipPath=""},320))})},"startOpenFlip");if(t.complete&&t.naturalWidth||d?b():(t.
style.transition="none",t.style.opacity="0",t.onload=t.onerror=b),g){const y=new Image;y.onload=()=>{
l===viewerAnimToken&&!viewerClosing&&viewerImages[viewerIndex]===n&&(t.src=n.url)},y.src=n.url}return}
setViewerHiddenSource(o),t.style.transition="none",t.style.transform=i?"scale(0.96)":"translate(0, 0\
) scale(1)",t.style.opacity=i?"0.35":"0";const c=r(()=>{l!==viewerAnimToken||viewerClosing||(t.style.
transition=i?"transform 0.28s var(--ease-out), opacity 0.28s var(--ease-out)":"none",t.style.opacity=
"1",t.style.transform="scale(1)",i||clearViewerAdjacent())},"reveal");i?setTimeout(()=>{l!==viewerAnimToken||
viewerClosing||s&&s.active||(t.src=n.url,t.onload=c,t.onerror=c,t.complete&&t.naturalWidth&&c())},140):
(t.src=n.url,t.onload=c,t.onerror=c,t.complete&&t.naturalWidth&&c())}r(updateViewerState,"updateView\
erState");function navImage(e){const t=viewerIndex+e;t>=0&&t<viewerImages.length&&(clearViewerAdjacent(),
viewerIndex=t,updateViewerState())}r(navImage,"navImage");function getViewerAdjacent(e){const t=document.
querySelector(".viewer-content");if(!t)return null;const n=viewerIndex+e;if(n<0||n>=viewerImages.length)
return null;let i=t.querySelector(".viewer-adjacent");return i||(i=document.createElement("img"),i.className=
"viewer-adjacent",i.alt="",t.appendChild(i)),i.src=viewerImages[n].url,i.dataset.dir=String(e),i}r(getViewerAdjacent,
"getViewerAdjacent");function onViewerTouchStart(e){if(!viewerImages.length||viewerClosing)return;if(e.
touches.length>=2){s&&s.mode==="dismiss"&&resetViewerDragVisuals(get("image-viewer"));const n=e.touches[0],
i=e.touches[1];p={d:Math.hypot(n.clientX-i.clientX,n.clientY-i.clientY)||1,s:z,mx:(n.clientX+i.clientX)/
2,my:(n.clientY+i.clientY)/2,x:vX,y:vY},s=null,e.preventDefault();return}if(e.touches.length!==1)return;
const t=e.touches[0];if(z>1){s={startX:t.clientX,startY:t.clientY,dx:vX,dy:vY};return}s={startX:t.clientX,
startY:t.clientY,lastX:t.clientX,lastY:t.clientY,dx:0,dy:0,vx:0,vy:0,dir:0,mode:null,active:!1,resist:!1,
adjacent:null,lastTime:Date.now()}}r(onViewerTouchStart,"onViewerTouchStart");function onViewerTouchMove(e){
if(viewerClosing)return;if(e.touches.length>=2){if(!p){s&&s.mode==="dismiss"&&resetViewerDragVisuals(
get("image-viewer"));const j=e.touches[0],U=e.touches[1];p={d:Math.hypot(j.clientX-U.clientX,j.clientY-
U.clientY)||1,s:z,mx:(j.clientX+U.clientX)/2,my:(j.clientY+U.clientY)/2,x:vX,y:vY},s=null}const w=e.
touches[0],x=e.touches[1],k=Math.hypot(w.clientX-x.clientX,w.clientY-x.clientY)||1,S=(w.clientX+x.clientX)/
2,C=(w.clientY+x.clientY)/2;z=Math.min(6,Math.max(1,p.s*k/p.d)),z<=1.0001?(z=1,vX=0,vY=0):(vX=p.x+S-
p.mx,vY=p.y+C-p.my);const $=get("image-viewer-img");if(!$)return;e.preventDefault(),$.style.transition=
"none",applyViewerTransform();return}if(p)return;if(z>1&&s&&!s.active){const w=e.touches[0];if(!w)return;
e.preventDefault(),vX=s.dx+w.clientX-s.startX,vY=s.dy+w.clientY-s.startY,applyViewerTransform();return}
if(!s)return;const t=e.touches[0];if(!t)return;const n=t.clientX-s.startX,i=t.clientY-s.startY,a=Date.
now(),o=Math.max(a-s.lastTime,1),l=(t.clientX-s.lastX)/o,c=(t.clientY-s.lastY)/o;if(s.vx=l*.6+s.vx*.4,
s.vy=c*.6+s.vy*.4,s.lastX=t.clientX,s.lastY=t.clientY,s.lastTime=a,s.dx=n,s.dy=i,!s.active){if(Math.
abs(n)<10&&Math.abs(i)<10)return;Math.abs(n)<Math.abs(i)*1.15?(s.active=!0,s.mode="dismiss",clearViewerAdjacent()):
(s.active=!0,s.mode="nav",s.dir=n>0?-1:1,s.adjacent=getViewerAdjacent(s.dir),s.adjacent||(s.resist=!0))}
e.preventDefault();const d=get("image-viewer-img");if(!d)return;const m=document.querySelector(".vie\
wer-content");if(s.mode==="dismiss"){const w=get("image-viewer"),x=m?m.clientHeight:window.innerHeight,
k=computeViewerSwipeDismissMetrics(i,x),S=n*.25;w&&(w.classList.add("viewer-dragging"),w.style.setProperty(
"--viewer-drag-bg-alpha",k.backdropAlpha.toFixed(3)),w.style.setProperty("--viewer-drag-chrome-opaci\
ty",k.chromeOpacity.toFixed(3))),d.style.transition="none",d.style.transform=`translate(${S.toFixed(
1)}px, ${i.toFixed(1)}px) scale(${k.scale.toFixed(4)})`,d.style.opacity="1";return}const g=m?m.clientWidth:
window.innerWidth,b=s.resist?n*.3:n;d.style.transition="none",d.style.transform=`translateX(${b}px) \
scale(${1-Math.min(Math.abs(b)/(g*4),.04)})`,d.style.opacity=String(Math.max(1-Math.min(Math.abs(b)/
(g*.45),.55),.4));const y=s.adjacent;if(y){const w=Number(y.dataset.dir)||0;y.style.transition="none",
y.style.transform=`translate(-50%, -50%) translateX(${w*g+n}px) scale(0.97)`,y.style.opacity=String(
Math.min(Math.abs(n)/(g*.3),1))}}r(onViewerTouchMove,"onViewerTouchMove");function onViewerTouchEnd(){
if(p){p=null,s=null;return}if(!s)return;const e=s;if(s=null,!e.active)return;suppressViewerCloseClick=
!0,setTimeout(()=>{suppressViewerCloseClick=!1},120);const t=get("image-viewer-img");if(!t)return;const n=document.
querySelector(".viewer-content");if(e.mode==="dismiss"){const g=n?n.clientHeight:window.innerHeight,
b=computeViewerSwipeDismissMetrics(e.dy,g),y=e.dx*.25;if(shouldViewerSwipeDismiss(e.dy,e.vy,g)){closeImageViewer(
{fromSwipeDismiss:!0,swipeDir:e.dy>=0?1:-1,dragX:y,backdropAlpha:b.backdropAlpha});return}const w=get(
"image-viewer"),x=viewerAnimToken;w&&(w.style.transition="none",w.style.background=`rgba(2,6,16,${b.
backdropAlpha.toFixed(3)})`,w.classList.remove("viewer-dragging"),w.style.removeProperty("--viewer-d\
rag-bg-alpha"),w.style.removeProperty("--viewer-drag-chrome-opacity"),w.offsetWidth,w.style.transition=
"background 0.24s var(--ease-out)",w.style.background="",setTimeout(()=>{x===viewerAnimToken&&!viewerClosing&&
(w.style.transition="")},260)),t.style.transition="transform 0.26s var(--ease-out), opacity 0.26s va\
r(--ease-out)",t.style.transform="translate(0px, 0px) scale(1)",t.style.opacity="1",setTimeout(()=>{
x===viewerAnimToken&&!viewerClosing&&!s&&(t.style.transition="")},280);return}const i=n?n.clientWidth:
window.innerWidth,a=i*.22,o=e.dir||(e.dx>0?-1:1),l=window.matchMedia&&window.matchMedia("(prefers-re\
duced-motion: reduce)").matches,c=!e.resist&&(Math.abs(e.dx)>a||Math.abs(e.vx)>.45&&Math.sign(e.dx)===
o),d=e.adjacent;if(!c){if(t.style.transition="transform 0.32s var(--ease-out), opacity 0.32s var(--e\
ase-out)",t.style.transform="translateX(0) scale(1)",t.style.opacity="1",d){const g=d;d.style.transition=
"transform 0.32s var(--ease-out), opacity 0.32s var(--ease-out)",d.style.transform=`translate(-50%, \
-50%) translateX(${o*i}px) scale(0.97)`,d.style.opacity="0",setTimeout(()=>{g.isConnected&&g.remove()},
340)}return}if(l){finishSwipeNav(o);return}const m=o*i;t.style.transition="transform 0.3s var(--ease\
-out), opacity 0.3s var(--ease-out)",t.style.transform=`translateX(${m}px) scale(0.96)`,t.style.opacity=
"0.2",d&&(d.style.transition="transform 0.3s var(--ease-out), opacity 0.3s var(--ease-out)",d.style.
transform="translate(-50%, -50%) translateX(0) scale(1)",d.style.opacity="1"),setTimeout(()=>finishSwipeNav(
o),300)}r(onViewerTouchEnd,"onViewerTouchEnd");function finishSwipeNav(e){if(!viewerImages.length||s&&
s.active)return;const t=get("image-viewer");if(!t||!t.classList.contains("visible")){clearViewerAdjacent();
return}const n=viewerIndex+e;n<0||n>=viewerImages.length||(viewerIndex=n,updateViewerState({fade:!1}))}
r(finishSwipeNav,"finishSwipeNav");function handleViewerKeydown(e){e.key==="ArrowLeft"&&navImage(-1),
e.key==="ArrowRight"&&navImage(1),e.key==="Escape"&&closeImageViewer()}r(handleViewerKeydown,"handle\
ViewerKeydown");function downloadCurrentImage(){if(!viewerImages.length)return;const e=viewerImages[viewerIndex],
t=document.createElement("a");t.href=e.url,t.download=e.filename,document.body.appendChild(t),t.click(),
document.body.removeChild(t)}r(downloadCurrentImage,"downloadCurrentImage");function copyCurrentImageUrl(){
if(!viewerImages.length)return;const e=viewerImages[viewerIndex].url,t=new URL(e,window.location.origin).
href;copyToClipboard(t,()=>showToast("\u753B\u50CFURL\u3092\u30B3\u30D4\u30FC\u3057\u307E\u3057\u305F",
"success"),()=>showToast("\u30B3\u30D4\u30FC\u306B\u5931\u6557\u3057\u307E\u3057\u305F"))}r(copyCurrentImageUrl,
"copyCurrentImageUrl");function reuseCurrentImage(){if(!viewerImages.length)return;const e=viewerImages[viewerIndex];
let t=e.url;try{const n=new URL(t,window.location.origin);n.pathname.startsWith("/files/")&&(t=decodeURIComponent(
n.pathname.replace("/files/","")))}catch{}t&&(currentImageUrls.includes(t)?showToast("\u3053\u306E\u753B\u50CF\u306F\u65E2\u306B\u6DFB\u4ED8\u3055\u308C\u3066\u3044\u307E\
\u3059","info"):(currentImageUrls.push(t),setAttachmentNameForPath(t,e.filename||""),updateFilePreview(),
showToast("\u753B\u50CF\u3092\u6DFB\u4ED8\u30D5\u30A1\u30A4\u30EB\u306B\u8FFD\u52A0\u3057\u307E\u3057\u305F",
"success"),closeImageViewer()))}r(reuseCurrentImage,"reuseCurrentImage");const PROMPT_PRESET_MAX_COUNT=24,
PROMPT_PRESET_NAME_MAX_LEN=40,promptPresetModalState={presets:[],busy:!1,editingId:null,editName:"",
editOverwrite:!1,confirmingDeleteId:null,eventsBound:!1},fetchPromptPresets=r(async()=>{const e=await fetch(
"/api/prompt-presets");if(!e.ok)throw new Error("\u30D7\u30EA\u30BB\u30C3\u30C8\u3092\u8AAD\u307F\u8FBC\u3081\u307E\u305B\u3093\u3067\u3057\u305F");
const t=await e.json();return Array.isArray(t&&t.presets)?t.presets:[]},"fetchPromptPresets"),savePromptPresets=r(
async e=>{const t=await fetch("/api/prompt-presets",{method:"PUT",headers:{"Content-Type":"applicati\
on/json","X-CSRF-Token":csrfToken},body:JSON.stringify({presets:e})});if(!t.ok)throw new Error("\u30D7\u30EA\u30BB\u30C3\
\u30C8\u3092\u4FDD\u5B58\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F");const n=await t.json().catch(
()=>({})),i=Array.isArray(n&&n.presets)?n.presets:e;return promptPresetModalState.presets=i,renderWelcomeQuickStart(),
i},"savePromptPresets"),applyPresetObject=r(e=>{e&&(modelChosenManually=!1,restorePromptOptionsForEdit(
{model:e.model,prompt_options:e.options||{}}),modelChosenManually=!0,typeof showToast=="function"&&showToast(
`\u30D7\u30EA\u30BB\u30C3\u30C8\u300C${e.name||""}\u300D\u3092\u9069\u7528\u3057\u307E\u3057\u305F`,
"success"))},"applyPresetObject");window.applyPromptPreset=async e=>{try{const t=(await fetchPromptPresets()).
find(n=>n.id===e);if(!t)return;applyPresetObject(t)}catch(t){showToast(t.message||"\u30D7\u30EA\u30BB\u30C3\u30C8\u3092\u9069\u7528\u3067\u304D\u307E\u305B\u3093\u3067\u3057\u305F",
"error")}};const setPromptPresetStatus=r((e,t=!1)=>{const n=get("prompt-preset-status");n&&(n.textContent=
e||"",n.className=t?"text-[11px] text-red-400 min-h-[1em]":"text-[11px] text-sky-300 min-h-[1em]")},
"setPromptPresetStatus"),renderPromptPresetModal=r(()=>{const e=get("prompt-preset-list"),t=get("pro\
mpt-preset-count"),n=get("prompt-preset-current-model"),i=get("prompt-preset-new-name"),a=get("promp\
t-preset-create-btn"),o=get("prompt-preset-limit-note");if(!e)return;const l=Array.isArray(promptPresetModalState.
presets)?promptPresetModalState.presets:[],c=l.length>=PROMPT_PRESET_MAX_COUNT,d=!!promptPresetModalState.
busy;if(t&&(t.textContent=`${l.length} / ${PROMPT_PRESET_MAX_COUNT}`),n){const m=get("model-select"),
g=m?String(m.value||""):"",b=g?getModelNameById(g):"";n.textContent=b?`\u73FE\u5728\u306E\u30E2\u30C7\u30EB: ${b}`:
""}if(i&&(i.disabled=d||c),a&&(a.disabled=d||c),o&&o.classList.toggle("hidden",!c),!l.length){e.innerHTML=
'<div class="text-xs text-gray-400 bg-gray-900/40 border border-dashed border-gray-700 rounded-xl p-\
4 text-center">\u4FDD\u5B58\u3055\u308C\u305F\u30D7\u30EA\u30BB\u30C3\u30C8\u306F\u307E\u3060\u3042\u308A\u307E\u305B\u3093\u3002\u4E0A\u306E\u5165\u529B\u6B04\u304B\u3089\u73FE\u5728\u306E\u8A2D\u5B9A\u3092\u4FDD\u5B58\u3067\u304D\u307E\u3059\u3002</div>';
return}e.innerHTML=l.map((m,g)=>{const b=escapeHtml(String(m.id||"")),y=escapeHtml(String(m.name||"")),
w=escapeHtml(getModelNameById(m.model)),x=promptPresetModalState.editingId===m.id,k=promptPresetModalState.
confirmingDeleteId===m.id,S=d?"disabled":"";if(x){const j=escapeHtml(String(promptPresetModalState.editName||
"")),U=promptPresetModalState.editOverwrite?"checked":"";return`<div class="bg-gray-900/80 border bo\
rder-sky-500/50 rounded-xl p-3 space-y-2.5" data-preset-row="${b}">
                        <input type="text" data-preset-edit-name="${b}" maxlength="${PROMPT_PRESET_NAME_MAX_LEN}\
" value="${j}" placeholder="\u30D7\u30EA\u30BB\u30C3\u30C8\u540D" class="w-full bg-gray-950 border border-gray-600 rounded-lg px-3\
 py-1.5 text-sm text-white" ${S}>
                        <label class="flex items-center gap-2 text-xs text-gray-300 cursor-pointer s\
elect-none">
                            <input type="checkbox" data-preset-edit-overwrite="${b}" class="accent-s\
ky-400 w-4 h-4" ${U} ${S}>
                            <span>\u73FE\u5728\u306E\u30E2\u30C7\u30EB\u30FB\u30AA\u30D7\u30B7\u30E7\u30F3\u3067\u4E0A\u66F8\u304D\u3059\u308B</span>
                        </label>
                        <div class="flex items-center justify-end gap-2">
                            <button type="button" data-preset-action="cancel-edit" data-preset-id="${b}\
" data-progress-no-spinner="true" class="app-modal-btn app-modal-btn--ghost text-xs px-3 py-1.5" ${S}\
>\u30AD\u30E3\u30F3\u30BB\u30EB</button>
                            <button type="button" data-preset-action="save-edit" data-preset-id="${b}\
" data-progress-no-spinner="true" class="app-modal-btn app-modal-btn--primary text-xs px-3 py-1.5" ${S}\
>\u4FDD\u5B58</button>
                        </div>
                    </div>`}if(k)return`<div class="bg-red-950/30 border border-red-500/40 rounded-x\
l p-3 flex flex-wrap items-center justify-between gap-2" data-preset-row="${b}">
                        <div class="text-xs text-red-200">\u300C${y}\u300D\u3092\u524A\u9664\u3057\u307E\u3059\u304B\uFF1F</div>
                        <div class="flex items-center gap-2">
                            <button type="button" data-preset-action="cancel-delete" data-preset-id=\
"${b}" data-progress-no-spinner="true" class="app-modal-btn app-modal-btn--ghost text-xs px-3 py-1.5\
" ${S}>\u30AD\u30E3\u30F3\u30BB\u30EB</button>
                            <button type="button" data-preset-action="confirm-delete" data-preset-id\
="${b}" data-progress-no-spinner="true" class="px-3 py-1.5 rounded-lg text-xs font-semibold bg-red-6\
00 hover:bg-red-500 text-white transition" ${S}>\u524A\u9664\u3059\u308B</button>
                        </div>
                    </div>`;const C=d||g===0?"disabled":"",$=d||g===l.length-1?"disabled":"";return`\
<div class="bg-gray-900/60 border border-gray-700/70 rounded-xl p-3 flex flex-wrap items-center just\
ify-between gap-2" data-preset-row="${b}">
                    <div class="min-w-0 flex-1">
                        <div class="text-sm font-medium text-white truncate">\u2699 ${y}</div>
                        <div class="text-[11px] text-gray-400 truncate mt-0.5">${w}</div>
                    </div>
                    <div class="flex items-center gap-1.5 shrink-0">
                        <button type="button" data-preset-action="apply" data-preset-id="${b}" data-\
progress-no-spinner="true" title="\u3053\u306E\u30D7\u30EA\u30BB\u30C3\u30C8\u3092\u9069\u7528" class="px-2.5 py-1.5 rounded-lg text-xs font-medium bg\
-sky-600/20 hover:bg-sky-600/35 text-sky-200 border border-sky-500/30 transition" ${S}><i class="fas\
 fa-play mr-1"></i>\u9069\u7528</button>
                        <button type="button" data-preset-action="up" data-preset-id="${b}" data-pro\
gress-no-spinner="true" title="\u4E0A\u3078\u79FB\u52D5" aria-label="\u4E0A\u3078\u79FB\u52D5" class="w-8 h-8 rounded-lg text-xs bg-gray-800\
 hover:bg-gray-700 text-gray-200 border border-gray-700 disabled:opacity-40 transition flex items-ce\
nter justify-center" ${C}><i class="fas fa-arrow-up"></i></button>
                        <button type="button" data-preset-action="down" data-preset-id="${b}" data-p\
rogress-no-spinner="true" title="\u4E0B\u3078\u79FB\u52D5" aria-label="\u4E0B\u3078\u79FB\u52D5" class="w-8 h-8 rounded-lg text-xs bg-gray-8\
00 hover:bg-gray-700 text-gray-200 border border-gray-700 disabled:opacity-40 transition flex items-\
center justify-center" ${$}><i class="fas fa-arrow-down"></i></button>
                        <button type="button" data-preset-action="edit" data-preset-id="${b}" data-p\
rogress-no-spinner="true" title="\u7DE8\u96C6" aria-label="\u7DE8\u96C6" class="w-8 h-8 rounded-lg text-xs bg-gray-800 h\
over:bg-gray-700 text-gray-200 border border-gray-700 disabled:opacity-40 transition flex items-cent\
er justify-center" ${S}><i class="fas fa-pen"></i></button>
                        <button type="button" data-preset-action="delete" data-preset-id="${b}" data\
-progress-no-spinner="true" title="\u524A\u9664" aria-label="\u524A\u9664" class="w-8 h-8 rounded-lg text-xs bg-gray-800\
 hover:bg-red-900/60 text-red-300 border border-gray-700 hover:border-red-500/50 disabled:opacity-40\
 transition flex items-center justify-center" ${S}><i class="fas fa-trash"></i></button>
                    </div>
                </div>`}).join("")},"renderPromptPresetModal"),runPromptPresetMutation=r(async(e,t)=>{
if(promptPresetModalState.busy)return!1;promptPresetModalState.busy=!0,setPromptPresetStatus("\u4FDD\u5B58\u4E2D..."),
renderPromptPresetModal();try{return await savePromptPresets(e),promptPresetModalState.editingId=null,
promptPresetModalState.confirmingDeleteId=null,setPromptPresetStatus(t||"\u8A2D\u5B9A\u30D7\u30EA\u30BB\u30C3\u30C8\u3092\u4FDD\u5B58\u3057\u307E\u3057\u305F"),
typeof showToast=="function"&&showToast(t||"\u8A2D\u5B9A\u30D7\u30EA\u30BB\u30C3\u30C8\u3092\u4FDD\u5B58\u3057\u307E\u3057\u305F",
"success"),!0}catch(n){const i=n&&n.message||"\u64CD\u4F5C\u306B\u5931\u6557\u3057\u307E\u3057\u305F";
return setPromptPresetStatus(i,!0),typeof showToast=="function"&&showToast(i,"error"),!1}finally{promptPresetModalState.
busy=!1,renderPromptPresetModal()}},"runPromptPresetMutation"),createPromptPresetFromModal=r(async()=>{
const e=get("prompt-preset-new-name"),t=e?String(e.value||"").trim().slice(0,PROMPT_PRESET_NAME_MAX_LEN):
"";if(!t){setPromptPresetStatus("\u30D7\u30EA\u30BB\u30C3\u30C8\u540D\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
!0),e&&e.focus();return}if(promptPresetModalState.presets.length>=PROMPT_PRESET_MAX_COUNT){setPromptPresetStatus(
`\u30D7\u30EA\u30BB\u30C3\u30C8\u306F\u6700\u5927${PROMPT_PRESET_MAX_COUNT}\u4EF6\u307E\u3067\u4FDD\u5B58\u3067\u304D\u307E\u3059`,
!0);return}const n=capturePromptSettingsBeforeEdit(),i=[...promptPresetModalState.presets,{id:typeof crypto!=
"undefined"&&typeof crypto.randomUUID=="function"?crypto.randomUUID():`preset-${Date.now()}`,name:t,
model:n.model,options:n.prompt_options}];await runPromptPresetMutation(i,"\u8A2D\u5B9A\u30D7\u30EA\u30BB\u30C3\u30C8\u3092\u4FDD\u5B58\u3057\u307E\u3057\u305F")&&
e&&(e.value="")},"createPromptPresetFromModal"),bindPromptPresetModalEvents=r(()=>{if(promptPresetModalState.
eventsBound)return;const e=get("prompt-preset-modal"),t=get("prompt-preset-list"),n=get("prompt-pres\
et-create-btn"),i=get("prompt-preset-new-name");!e||!t||(promptPresetModalState.eventsBound=!0,e.addEventListener(
"click",a=>{a.target===e&&closePromptPresetModal()}),n&&n.addEventListener("click",()=>{createPromptPresetFromModal()}),
i&&i.addEventListener("keydown",a=>{a.key==="Enter"&&!a.isComposing&&(a.preventDefault(),createPromptPresetFromModal())}),
t.addEventListener("input",a=>{const o=a.target;o&&o.dataset&&o.dataset.presetEditName&&(promptPresetModalState.
editName=String(o.value||""))}),t.addEventListener("change",a=>{const o=a.target;o&&o.dataset&&o.dataset.
presetEditOverwrite&&(promptPresetModalState.editOverwrite=!!o.checked)}),t.addEventListener("keydow\
n",a=>{const o=a.target;if(o&&o.dataset&&o.dataset.presetEditName&&a.key==="Enter"&&!a.isComposing){
a.preventDefault();const l=o.dataset.presetEditName,c=Array.from(t.querySelectorAll('[data-preset-ac\
tion="save-edit"]')).find(d=>d.dataset.presetId===l);c&&c.click()}}),t.addEventListener("click",async a=>{
const o=a.target&&a.target.closest?a.target.closest("[data-preset-action]"):null;if(!o||promptPresetModalState.
busy)return;const l=o.dataset.presetAction,c=o.dataset.presetId,d=promptPresetModalState.presets,m=d.
findIndex(g=>g.id===c);if(!(m<0)){if(l==="apply")applyPresetObject(d[m]),closePromptPresetModal();else if(l===
"up"&&m>0){const g=[...d];[g[m-1],g[m]]=[g[m],g[m-1]],await runPromptPresetMutation(g,"\u4E26\u3073\u9806\u3092\u4FDD\u5B58\u3057\u307E\u3057\u305F")}else if(l===
"down"&&m<d.length-1){const g=[...d];[g[m],g[m+1]]=[g[m+1],g[m]],await runPromptPresetMutation(g,"\u4E26\u3073\
\u9806\u3092\u4FDD\u5B58\u3057\u307E\u3057\u305F")}else if(l==="edit"){promptPresetModalState.editingId=
c,promptPresetModalState.editName=String(d[m].name||""),promptPresetModalState.editOverwrite=!1,promptPresetModalState.
confirmingDeleteId=null,setPromptPresetStatus(""),renderPromptPresetModal();const g=Array.from(t.querySelectorAll(
"[data-preset-edit-name]")).find(b=>b.dataset.presetEditName===c);g&&g.focus()}else if(l==="cancel-e\
dit")promptPresetModalState.editingId=null,setPromptPresetStatus(""),renderPromptPresetModal();else if(l===
"save-edit"){const g=String(promptPresetModalState.editName||"").trim().slice(0,PROMPT_PRESET_NAME_MAX_LEN);
if(!g){setPromptPresetStatus("\u30D7\u30EA\u30BB\u30C3\u30C8\u540D\u3092\u5165\u529B\u3057\u3066\u304F\u3060\u3055\u3044",
!0);return}const b=[...d];if(promptPresetModalState.editOverwrite){const y=capturePromptSettingsBeforeEdit();
b[m]={...b[m],name:g,model:y.model,options:y.prompt_options}}else b[m]={...b[m],name:g};await runPromptPresetMutation(
b,"\u8A2D\u5B9A\u30D7\u30EA\u30BB\u30C3\u30C8\u3092\u66F4\u65B0\u3057\u307E\u3057\u305F")}else if(l===
"delete")promptPresetModalState.confirmingDeleteId=c,promptPresetModalState.editingId=null,setPromptPresetStatus(
""),renderPromptPresetModal();else if(l==="cancel-delete")promptPresetModalState.confirmingDeleteId=
null,renderPromptPresetModal();else if(l==="confirm-delete"){const g=d.filter(b=>b.id!==c);await runPromptPresetMutation(
g,"\u8A2D\u5B9A\u30D7\u30EA\u30BB\u30C3\u30C8\u3092\u524A\u9664\u3057\u307E\u3057\u305F")}}}))},"bin\
dPromptPresetModalEvents"),closePromptPresetModal=r(()=>{promptPresetModalState.editingId=null,promptPresetModalState.
confirmingDeleteId=null;const e=get("prompt-preset-modal");e&&(typeof hideModal=="function"?hideModal(
"prompt-preset-modal"):e.classList.add("hidden"))},"closePromptPresetModal");window.closePromptPresetModal=
closePromptPresetModal;const openPromptPresetModal=r(async()=>{const e=get("prompt-preset-modal");if(!e)
return;bindPromptPresetModalEvents(),promptPresetModalState.editingId=null,promptPresetModalState.confirmingDeleteId=
null;const t=get("prompt-preset-new-name");t&&(t.value=""),setPromptPresetStatus("\u8AAD\u307F\u8FBC\u307F\u4E2D..."),
typeof showModal=="function"?showModal("prompt-preset-modal"):e.classList.remove("hidden");try{promptPresetModalState.
presets=await fetchPromptPresets(),setPromptPresetStatus("")}catch(n){promptPresetModalState.presets=
[],setPromptPresetStatus(n&&n.message||"\u30D7\u30EA\u30BB\u30C3\u30C8\u3092\u8AAD\u307F\u8FBC\u3081\u307E\u305B\u3093\u3067\u3057\u305F",
!0)}renderPromptPresetModal()},"openPromptPresetModal");window.openPromptPresetModal=openPromptPresetModal,
window.managePromptPresets=openPromptPresetModal;
